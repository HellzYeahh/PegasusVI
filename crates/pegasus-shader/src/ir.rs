//! One-to-one SSA form of a native program (decision 0003, step 1).
//!
//! Every machine instruction becomes one [`Inst`], except scheduling-only
//! ones (`s_nop`, `s_waitcnt*`, `s_inst_prefetch`...), which are dropped.
//! Each register dword is a variable: a read names the [`Value`] it sees, a
//! write defines a new one, and [`Phi`]s merge values where control flow
//! joins. Nothing is raised: an instruction keeps its opcode and decoded
//! fields, so its exact semantics stay with it.
//!
//! Implicit operands are explicit: SCC, M0, and EXEC, which every vector
//! instruction reads. A write to a VGPR also reads the register's old value,
//! because lanes disabled in EXEC keep it.
//!
//! M0-relative VGPR access (`v_movrels/d/sd_b32`, `v_swaprel_b32`) names its
//! operand's whole possible range: from the encoded register up to the
//! program's VGPR count, all read (and all written, for a destination).

use std::cmp::Ordering;
use std::ops::Deref;

use crate::ShaderError;
use crate::gfx10::{self, Fields, Flow, Instruction, Operand};

/// One register dword. Scalar codes as in [`Operand::Scalar`]: 0-105 SGPRs,
/// 106/107 VCC, 108-123 trap temporaries, 124 M0, 126/127 EXEC. Codes from
/// [`PARKED`] up are scalars the compiler parked in VGPR lanes (`unspill`):
/// no machine instruction names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Reg {
    S(u8),
    Scc,
    V(u8),
}

pub const VCC: u8 = 106;
pub const M0: u8 = 124;
pub const EXEC: u8 = 126;
/// The first scalar code past the machine's (0-127): see [`Reg`].
pub const PARKED: u8 = 128;

/// An SSA value: the content of one register dword (SCC: one bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Value(pub u32);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    pub wave64: bool,
    /// VGPRs v0 up to this exist; bounds M0-relative access.
    pub vgprs: u16,
    /// In code order, then copies made to give every loop one entry; block 0
    /// is the entry.
    pub blocks: Vec<Block>,
    /// Registers read before any write, with their value on entry: what the
    /// hardware or a called fetch routine set up (user SGPRs, system values,
    /// vertex inputs).
    pub inputs: Vec<(Reg, Value)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// Byte offset of the block's first machine instruction (shared by a
    /// block and its copies).
    pub offset: usize,
    pub preds: Vec<usize>,
    pub phis: Vec<Phi>,
    pub insts: Vec<Inst>,
    pub exit: Exit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    Jump(usize),
    /// `s_cbranch_*`, the block's last instruction.
    Branch {
        taken: usize,
        not_taken: usize,
    },
    /// `s_endpgm` and its variants.
    End,
    /// `s_setpc_b64` to an address held in registers, e.g. the handover to
    /// the next half of a merged hardware stage.
    Indirect,
}

/// Fixed-capacity inline list of a block's CFG successors (0, 1, or 2 edges).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSuccessors {
    // 0..=2 inline CFG edge targets
    edges: [usize; 2],
    head: u8,
    tail: u8,
}

impl BlockSuccessors {
    // inline edge constructors
    #[inline]
    fn empty() -> Self {
        Self {
            edges: [0, 0],
            head: 0,
            tail: 0,
        }
    }

    #[inline]
    fn single(target: usize) -> Self {
        Self {
            edges: [target, 0],
            head: 0,
            tail: 1,
        }
    }

    #[inline]
    fn pair(first: usize, second: usize) -> Self {
        Self {
            edges: [first, second],
            head: 0,
            tail: 2,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[usize] {
        &self.edges[usize::from(self.head)..usize::from(self.tail)]
    }
}

impl Deref for BlockSuccessors {
    type Target = [usize];

    #[inline]
    fn deref(&self) -> &[usize] {
        self.as_slice()
    }
}

impl Iterator for BlockSuccessors {
    type Item = usize; // successor block index

    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.head < self.tail {
            let edge = self.edges[usize::from(self.head)];
            self.head += 1;
            Some(edge)
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = usize::from(self.tail - self.head);
        (rem, Some(rem))
    }
}

impl Exit {
    #[inline]
    pub fn successors(&self) -> BlockSuccessors {
        match *self {
            Exit::Jump(target) => BlockSuccessors::single(target),
            Exit::Branch { taken, not_taken } => BlockSuccessors::pair(taken, not_taken),
            Exit::End | Exit::Indirect => BlockSuccessors::empty(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Phi {
    pub reg: Reg,
    pub value: Value,
    /// One per predecessor, in [`Block::preds`] order.
    pub args: Vec<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inst {
    pub machine: Instruction,
    pub fields: Fields,
    /// Every register dword read, with the value it holds.
    pub reads: Vec<(Reg, Value)>,
    /// Every register dword written, with the value it receives.
    pub writes: Vec<(Reg, Value)>,
}

impl Inst {
    pub fn name(&self) -> &'static str {
        self.machine.name().unwrap_or("")
    }

    /// The value `reg` holds when this instruction reads it.
    pub fn read(&self, reg: Reg) -> Option<Value> {
        self.reads.iter().find(|r| r.0 == reg).map(|r| r.1)
    }

    /// The value this instruction writes to `reg`.
    pub fn write(&self, reg: Reg) -> Option<Value> {
        self.writes.iter().find(|w| w.0 == reg).map(|w| w.1)
    }
}

/// Decodes `code` and builds its SSA form; `vgprs` is the program's VGPR
/// count. Fails on instructions the IR cannot express yet
/// ([`ShaderError::Unsupported`]).
pub fn build(code: &[u8], wave64: bool, vgprs: u16) -> Result<Program, ShaderError> {
    let mut list = gfx10::decode(code)?;
    let lanes = 1 + u8::from(wave64);
    let isa = |offset, reason| ShaderError::Isa { offset, reason };

    let mut flows = Vec::with_capacity(list.len());
    let mut leaders = vec![0];
    for (i, inst) in list.iter().enumerate() {
        let flow = gfx10::control(inst, code.len(), |at| {
            list[..list.partition_point(|i| i.offset < at)].last()
        })?;
        if let Flow::Jump(t) | Flow::Branch(t) = flow {
            leaders.push(t);
        }
        if flow != Flow::Next
            && let Some(next) = list.get(i + 1)
        {
            leaders.push(next.offset);
        }
        flows.push(flow);
    }
    leaders.sort_unstable();
    leaders.dedup();
    let parked = unspill(&mut list, &leaders, wave64, lanes, vgprs);
    let block_at = |offset: usize| {
        leaders
            .binary_search(&offset)
            .map_err(|_| isa(offset, "jump into a block"))
    };

    let mut blocks: Vec<Block> = leaders
        .iter()
        .map(|&offset| Block {
            offset,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: Vec::new(),
            exit: Exit::End,
        })
        .collect();
    let next_offsets: Vec<Option<usize>> = (0..list.len())
        .map(|i| list.get(i + 1).map(|n| n.offset))
        .collect();
    for (n, ((machine, flow), next)) in list.into_iter().zip(flows).zip(next_offsets).enumerate() {
        let b = leaders.partition_point(|&l| l <= machine.offset) - 1;
        let name = machine.name().ok_or(ShaderError::Unsupported {
            offset: machine.offset,
            what: "unknown opcode",
        })?;
        let mut fields = machine.fields(wave64);
        // A move to or from a scalar parked in a VGPR lane (`unspill`): its register
        // codes may be ones the machine word cannot hold.
        if let Ok(k) = parked.binary_search_by_key(&n, |m| m.0)
            && let Fields::Sop {
                dst: Some(Operand::Scalar { code: to, .. }),
                src,
                ..
            } = &mut fields
            && let Some(Operand::Scalar { code: from, .. }) = src.first_mut()
        {
            (*to, *from) = (parked[k].1, parked[k].2);
        }
        let fallthrough = || block_at(next.ok_or(isa(machine.offset, "falls off the code"))?);
        let ends = flow != Flow::Next || next.is_none_or(|n| leaders.binary_search(&n).is_ok());
        if ends {
            blocks[b].exit = match flow {
                Flow::Next => Exit::Jump(fallthrough()?),
                Flow::Jump(t) => Exit::Jump(block_at(t)?),
                Flow::Branch(t) => Exit::Branch {
                    taken: block_at(t)?,
                    not_taken: fallthrough()?,
                },
                Flow::Stop if name == "s_setpc_b64" => Exit::Indirect,
                Flow::Stop => Exit::End,
            };
        }
        if let Some((mut reads, writes)) = effects(&machine, &fields, name, lanes, vgprs)? {
            // Lanes disabled in EXEC keep the old value.
            for w in writes.iter().filter(|w| matches!(w, Reg::V(_))) {
                if !reads.contains(w) {
                    reads.push(*w);
                }
            }
            let unset = |regs: Vec<Reg>| regs.into_iter().map(|r| (r, NONE)).collect();
            blocks[b].insts.push(Inst {
                machine,
                fields,
                reads: unset(reads),
                writes: unset(writes),
            });
        }
    }
    link(&mut blocks);
    if !blocks[0].preds.is_empty() {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "a branch to the program entry",
        });
    }
    split_irreducible(&mut blocks)?;

    Ok(rename(blocks, wave64, vgprs))
}

/// Scalar registers the compiler parked in lanes of a VGPR, as scalar moves.
///
/// When it runs out of SGPRs the console compiler saves one in a lane of a
/// spare VGPR (`v_writelane_b32 vN, sX, K`) and takes it back later
/// (`v_readlane_b32 sX, vN, K`). A VGPR whose every use in the program is one
/// of those two forms with a constant lane is such a store: lane K of it is a
/// scalar register by another name. Each (VGPR, lane) gets a register code
/// the program does not use (the trap temporaries first, then SGPRs it never
/// names, then codes from [`PARKED`] up, which no machine word can hold), and
/// the save and the restore become `s_mov_b32` to and from it. Returns those
/// moves (index in `list`, destination code, source code) in order, for
/// `build` to put the codes into the decoded fields. They are then copies for
/// every later stage: a parked descriptor is traced to its load, and nothing
/// is left of a cross-lane operation, which a console wave run as two host
/// waves could not do where not every lane runs (the lane may be in the other
/// wave, or not running).
/// A register pair parked in two neighbouring lanes (a lane mask, a 64-bit
/// address) moves as a pair (`s_mov_b64`) when every save and every restore
/// of the two lanes come together so lane-mask semantics stay intact;
/// otherwise each half is restored as an independent 32-bit scalar.
fn unspill(
    list: &mut [gfx10::Instruction],
    leaders: &[usize],
    wave64: bool,
    lanes: u8,
    vgprs: u16,
) -> Vec<(usize, u8, u8)> {
    /// `v_writelane_b32 vN, sX, K` / `v_readlane_b32 sX, vN, K`: (save, N, X, K).
    fn parked(inst: &gfx10::Instruction, fields: &Fields) -> Option<(bool, u8, u8, u32)> {
        let Fields::Valu(v) = fields else { return None };
        if v.abs != 0
            || v.neg != 0
            || v.opsel != 0
            || v.clamp
            || v.omod != 0
            || v.sdwa.is_some()
            || v.dpp.is_some()
        {
            return None;
        }
        let lane = |op: &Operand| match *op {
            Operand::Const(c @ 128..=191) => Some(u32::from(c) - 128),
            _ => None,
        };
        match (inst.name()?, v.dst?, v.src.as_slice()) {
            ("v_writelane_b32", Operand::Vector { reg, .. }, [Operand::Scalar { code, .. }, k])
                if *code < 105 =>
            {
                Some((true, reg, *code, lane(k)?))
            }
            ("v_readlane_b32", Operand::Scalar { code, .. }, [Operand::Vector { reg, .. }, k])
                if code < 105 =>
            {
                Some((false, *reg, code, lane(k)?))
            }
            _ => None,
        }
    }
    // Skip decoding operand fields and register effects when the program has no
    // lane-spill instructions (`v_writelane_b32` / `v_readlane_b32`).
    let has_lane_ops = list
        .iter()
        .any(|op| matches!(op.name(), Some("v_writelane_b32") | Some("v_readlane_b32")));
    if !has_lane_ops {
        return Vec::new();
    }
    // VGPRs used by parking alone, the scalar codes the program uses, and
    // per instruction the scalar codes it writes.
    let mut stores = [false; 256];
    let mut other = [false; 256];
    let mut used = [false; 128];
    let mut parks: Vec<Option<(bool, u8, u8, u32)>> = Vec::with_capacity(list.len());
    let mut written: Vec<Vec<u8>> = Vec::with_capacity(list.len());
    let mut read: Vec<Vec<u8>> = Vec::with_capacity(list.len());
    for inst in list.iter() {
        let Some(name) = inst.name() else {
            return Vec::new();
        };
        let fields = inst.fields(wave64);
        let park = parked(inst, &fields);
        let Ok(effects) = effects(inst, &fields, name, lanes, vgprs) else {
            return Vec::new();
        };
        let mut codes = Vec::new();
        let mut from = Vec::new();
        if let Some((reads, writes)) = effects {
            for &reg in &writes {
                if let Reg::S(c) = reg {
                    codes.push(c);
                }
            }
            for &reg in &reads {
                if let Reg::S(c) = reg {
                    from.push(c);
                }
            }
            // An M0-relative read (`v_movrels_b32`) names every VGPR from its
            // base up; the compiler indexes a small array with it, never the
            // lanes it parks scalars in, so it does not make those VGPRs
            // ordinary ones. (Relative writes still do.)
            let relative = name == "v_movrels_b32";
            let n_reads = reads.len();
            for (k, reg) in reads.into_iter().chain(writes).enumerate() {
                if relative && k < n_reads && matches!(reg, Reg::V(_)) {
                    continue;
                }
                match reg {
                    Reg::S(c) => used[usize::from(c)] = true,
                    Reg::V(r) if park.is_some_and(|p| p.1 == r) => stores[usize::from(r)] = true,
                    Reg::V(r) => other[usize::from(r)] = true,
                    Reg::Scc => {}
                }
            }
        }
        parks.push(park);
        written.push(codes);
        read.push(from);
    }
    for (i, park) in parks.iter_mut().enumerate() {
        if park.is_some_and(|p| other[usize::from(p.1)]) {
            *park = None;
        }
        let _ = i;
    }
    if parks.iter().all(Option::is_none) {
        return Vec::new();
    }
    let leader = |i: usize| leaders.binary_search(&list[i].offset).is_ok();
    // Lane pairs (register, lower lane) that always move together: each
    // save of the lower lane is followed, in the same block and before its
    // register changes, by the save of the next register into the next
    // lane; each restore of the lower lane is followed at once by the
    // restore of the next lane into the next register.
    // The second save may come any number of instructions after the first (the
    // compiler puts loads and constants between the two: five instructions later
    // in the ped mesh programs). Only wave64 programs have pairs: a wave32 mask
    // is one dword, and a pair move of it with its neighbour would hide it.
    let mut slots: Vec<(u8, u32)> = parks.iter().flatten().map(|p| (p.1, p.3)).collect();
    slots.sort_unstable();
    slots.dedup();
    // instruction -> the instruction that completes its pair
    let partner = |i: usize| -> Option<usize> {
        let (save, reg, code, lane) = parks[i]?;
        if save {
            let mut j = i + 1;
            while j < list.len() && !leader(j) {
                if parks[j] == Some((true, reg, code + 1, lane + 1)) {
                    return Some(j);
                }
                if parks[j].is_some_and(|p| p.1 == reg && (p.3 == lane || p.3 == lane + 1))
                    || written[j].contains(&code)
                    || written[j].contains(&(code + 1))
                {
                    return None;
                }
                j += 1;
            }
            None
        } else {
            // The second restore may come a few instructions later (the
            // compiler schedules other work between the two): the pair is
            // restored at the first, so nothing between may read or write
            // the second register, write the first, or save into the lanes.
            let mut j = i + 1;
            while j < list.len() && !leader(j) {
                if parks[j] == Some((false, reg, code + 1, lane + 1)) {
                    return Some(j);
                }
                if parks[j].is_some_and(|p| p.0 && p.1 == reg && (p.3 == lane || p.3 == lane + 1))
                    || written[j].contains(&code)
                    || written[j].contains(&(code + 1))
                    || read[j].contains(&(code + 1))
                {
                    return None;
                }
                j += 1;
            }
            None
        }
    };
    let mut pairs: Vec<(u8, u32)> = Vec::new();
    for &(reg, lane) in &slots {
        if !wave64
            || pairs.iter().any(|&(r, l)| r == reg && l + 1 == lane)
            || !slots.contains(&(reg, lane + 1))
        {
            continue;
        }
        let lower: Vec<usize> = (0..list.len())
            .filter(|&i| parks[i].is_some_and(|p| (p.1, p.3) == (reg, lane)))
            .collect();
        let upper = parks
            .iter()
            .flatten()
            .filter(|p| (p.1, p.3) == (reg, lane + 1))
            .count();
        let mut matched_partners = std::collections::HashSet::with_capacity(lower.len());
        let fully_paired = lower
            .iter()
            .all(|&idx| partner(idx).is_some_and(|p_idx| matched_partners.insert(p_idx)));
        if fully_paired && matched_partners.len() == upper {
            pairs.push((reg, lane));
        }
    }
    // Codes for the parked scalars: the trap temporaries (108..=123), then
    // user SGPRs the program never names, from the top, then the codes past
    // the machine's (`PARKED`..=254; 255 stays unused so that the code after a
    // parked one always exists). A material resolve program parks up to 63
    // scalars and leaves about 20 machine codes unused.
    let past = usize::from(PARKED);
    let mut free = [false; 256];
    for c in (0..105).chain(108..=123) {
        free[c] = !used[c];
    }
    free[past..255].fill(true);
    let mut codes: Vec<((u8, u32), u8)> = Vec::new();
    for &(reg, lane) in &pairs {
        let at = (108..123)
            .chain((0..104).rev())
            .chain(past..254)
            .find(|&c| free[c] && free[c + 1]);
        // Not enough spare codes: leave the program as it is.
        let Some(c) = at else { return Vec::new() };
        (free[c], free[c + 1]) = (false, false);
        codes.push(((reg, lane), c as u8));
        codes.push(((reg, lane + 1), c as u8 + 1));
    }
    for &slot in &slots {
        if codes.iter().any(|c| c.0 == slot) {
            continue;
        }
        let Some(c) = (108..=123)
            .chain((0..105).rev())
            .chain(past..255)
            .find(|&c| free[c])
        else {
            return Vec::new();
        };
        free[c] = false;
        codes.push((slot, c as u8));
    }
    let code_of = |reg: u8, lane: u32| codes.iter().find(|c| c.0 == (reg, lane)).map(|c| c.1);
    let put = |list: &mut [gfx10::Instruction], i: usize, encoding, opcode: u16, word: u32| {
        list[i] = gfx10::Instruction {
            offset: list[i].offset,
            encoding,
            opcode,
            words: vec![word],
        };
    };
    // `s_mov_b32` / `s_mov_b64 dst, src` (SOP1, opcodes 3 and 4); `s_nop`. A code
    // from `PARKED` up does not fit the word: s0 stands in for it there.
    let field = |code: u8| if code < PARKED { u32::from(code) } else { 0 };
    let mov = |wide: bool, dst: u8, src: u8| {
        0xBE80_0000 | field(dst) << 16 | (3 + u32::from(wide)) << 8 | field(src)
    };
    const NOP: u32 = 0xBF80_0000;
    let mut edits: Vec<(usize, Option<(bool, u8, u8)>)> = Vec::new();
    for i in 0..list.len() {
        let Some((save, reg, code, lane)) = parks[i] else {
            continue;
        };
        let Some(slot) = code_of(reg, lane) else {
            return Vec::new();
        };
        let is_pair_start = |r: u8, l: u32| pairs.iter().any(|&(pr, pl)| pr == r && pl == l);
        if is_pair_start(reg, lane) {
            let Some(j) = partner(i) else {
                return Vec::new();
            };
            // A save moves the pair where its second half is saved; a
            // restore where its first half is restored.
            let (at, gone) = if save { (j, i) } else { (i, j) };
            let (dst, src) = if save { (slot, code) } else { (code, slot) };
            edits.push((at, Some((true, dst, src))));
            edits.push((gone, None));
        } else if lane != 0 && is_pair_start(reg, lane - 1) {
            // the upper half of a pair: moved with the lower
        } else {
            let (dst, src) = if save { (slot, code) } else { (code, slot) };
            edits.push((i, Some((false, dst, src))));
        }
    }
    let mut moves = Vec::new();
    for (i, edit) in edits {
        match edit {
            Some((wide, dst, src)) => {
                put(
                    list,
                    i,
                    gfx10::Encoding::Sop1,
                    3 + u16::from(wide),
                    mov(wide, dst, src),
                );
                moves.push((i, dst, src));
            }
            None => put(list, i, gfx10::Encoding::Sopp, 0, NOP),
        }
    }
    moves.sort_unstable();
    moves
}

/// Rename register reads and writes after changing edges in a reducible graph.
fn rename(mut blocks: Vec<Block>, wave64: bool, vgprs: u16) -> Program {
    let order = reverse_postorder(&blocks);
    let (live_in, live_out) = liveness(&blocks, &order);
    let mut values = 0u32;
    let mut new_value = || {
        values += 1;
        Value(values - 1)
    };
    let mut inputs = Vec::new();
    let mut outs: Vec<Vec<(Reg, Value)>> = vec![Vec::new(); blocks.len()];
    let mut current = [NONE; REGS];
    for &b in &order {
        current.fill(NONE);
        let block = &mut blocks[b];
        for reg in members(&live_in[b]) {
            current[index(reg)] = match block.preds[..] {
                [] => {
                    let v = new_value();
                    inputs.push((reg, v));
                    v
                }
                // A single predecessor comes earlier in reverse postorder.
                [p] => lookup(&outs[p], reg),
                _ => {
                    let value = new_value();
                    block.phis.push(Phi {
                        reg,
                        value,
                        args: Vec::new(),
                    });
                    value
                }
            };
        }
        for inst in &mut block.insts {
            for (reg, v) in &mut inst.reads {
                *v = current[index(*reg)];
                debug_assert_ne!(*v, NONE, "{reg:?} read at {:#x}", inst.machine.offset);
            }
            for (reg, v) in &mut inst.writes {
                *v = new_value();
                current[index(*reg)] = *v;
            }
        }
        outs[b] = members(&live_out[b])
            .map(|reg| (reg, current[index(reg)]))
            .collect();
    }
    for block in &mut blocks {
        for phi in &mut block.phis {
            phi.args = block
                .preds
                .iter()
                .map(|&p| lookup(&outs[p], phi.reg))
                .collect();
            debug_assert!(!phi.args.contains(&NONE), "{phi:?}");
        }
    }
    remove_trivial_phis(&mut blocks, values);
    Program {
        wave64,
        vgprs,
        blocks,
        inputs,
    }
}

/// Reconstructs SSA form after `mutate` edits a phi-stripped clone of `program`'s blocks.
/// Predecessors are relinked and any newly introduced irreducible loops are split before renaming.
pub(crate) fn rebuilt<F: FnOnce(&mut Vec<Block>) -> Result<(), &'static str>>(
    program: &Program,
    mutate: F,
) -> Result<Program, ShaderError> {
    let mut cfg = program.blocks.clone();
    for blk in &mut cfg {
        blk.phis.clear();
    }
    if let Err(reason) = mutate(&mut cfg) {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: reason,
        });
    }
    link(&mut cfg);
    split_irreducible(&mut cfg)?;
    Ok(rename(cfg, program.wave64, program.vgprs))
}

/// Lowers a single decoded GFX10 instruction into an un-renamed IR [`Inst`], returning
/// `Ok(None)` when the opcode is dropped as a non-semantic scheduling/hint operation.
pub(crate) fn inst_of(
    op: Instruction,
    wave64: bool,
    vgprs: u16,
) -> Result<Option<Inst>, ShaderError> {
    let mask_dwords = 1 + u8::from(wave64);
    let mnemonic = op.name().ok_or(ShaderError::Unsupported {
        offset: op.offset,
        what: "unknown opcode",
    })?;
    let decoded_fields = op.fields(wave64);
    let Some((mut reg_reads, reg_writes)) =
        effects(&op, &decoded_fields, mnemonic, mask_dwords, vgprs)?
    else {
        return Ok(None);
    };
    for &written in &reg_writes {
        if matches!(written, Reg::V(_)) && !reg_reads.contains(&written) {
            reg_reads.push(written);
        }
    }
    let placeholder = |regs: Vec<Reg>| regs.into_iter().map(|reg| (reg, NONE)).collect();
    let built = Inst {
        machine: op,
        fields: decoded_fields,
        reads: placeholder(reg_reads),
        writes: placeholder(reg_writes),
    };
    Ok(Some(built))
}

/// Duplicate a join for each proven (predecessor, join, destination) edge.
/// The instructions still execute on that path and define fresh SSA values.
pub(crate) fn thread_edges(
    p: &Program,
    edges: &[(usize, usize, usize)],
) -> Result<Program, ShaderError> {
    let mut blocks = p.blocks.clone();
    for block in &mut blocks {
        block.phis.clear();
    }
    for &(pred, join, dest) in edges {
        let mut copy = blocks[join].clone();
        copy.exit = Exit::Jump(dest);
        let target = blocks.len();
        match &mut blocks[pred].exit {
            Exit::Jump(t) => *t = target,
            Exit::Branch { taken, not_taken } => {
                if *taken == join {
                    *taken = target;
                }
                if *not_taken == join {
                    *not_taken = target;
                }
            }
            _ => unreachable!("threading an incoming edge"),
        }
        blocks.push(copy);
    }
    link(&mut blocks);
    split_irreducible(&mut blocks)?;
    Ok(rename(blocks, p.wave64, p.vgprs))
}

/// The program without its early-outs: an `s_cbranch_execz` to a block that
/// only ends the program (`if (!inBounds) return;`, the outermost branch of
/// most compute programs) is left out, so the lanes that would have left
/// Removes early-exit `s_cbranch_execz` branches targeting trivial `s_endpgm` blocks so
/// all lanes walk the shader body uniformly (required when emulating Wave64 as paired
/// host Wave32 groups across barriers and LDS).
///
/// While vector ops are naturally EXEC-masked, scalar loads and loop tests are not; when
/// [`empty_waves_tracked`] is active, stripped branches remain as sentinel instructions at block end
/// ([`left`]) so lowering can suppress scalar memory/loop hazards for empty waves via
/// [`ways`]. Branches whose post-branch region fails dominance or acyclicity checks are
/// restored automatically. Returns `None` if no branch can be stripped.
pub(crate) fn without_early_outs(p: &Program) -> Option<Program> {
    let is_end_only = |blk_idx: usize| {
        let blk = &p.blocks[blk_idx];
        blk.exit == Exit::End
            && blk
                .insts
                .iter()
                .all(|ins| matches!(ins.fields, crate::gfx10::Fields::Sopp { .. }))
    };
    let candidates: Vec<usize> = (0..p.blocks.len())
        .filter(|&blk_idx| {
            let Exit::Branch { taken, .. } = p.blocks[blk_idx].exit else {
                return false;
            };
            is_end_only(taken)
                && p.blocks[blk_idx]
                    .insts
                    .last()
                    .is_some_and(|ins| ins.name() == "s_cbranch_execz")
        })
        .collect();
    strip_execz_branches(p, candidates)
}

/// Converts every `s_cbranch_execz` block in `candidates` into an unconditional jump to
/// its fallthrough successor, iteratively restoring any site rejected by
/// [`reject_unsafe_stripped`] when empty-wave tracking ([`empty_waves_tracked`]) is enabled.
fn strip_execz_branches(p: &Program, mut candidates: Vec<usize>) -> Option<Program> {
    let keep_sentinels = empty_waves_tracked();
    while !candidates.is_empty() {
        let mut cfg = p.blocks.clone();
        for &blk_idx in &candidates {
            if let Exit::Branch { not_taken, .. } = cfg[blk_idx].exit {
                cfg[blk_idx].exit = Exit::Jump(not_taken);
                if !keep_sentinels {
                    cfg[blk_idx].insts.pop();
                }
            }
        }
        for blk in &mut cfg {
            blk.phis.clear();
        }
        link(&mut cfg);
        split_irreducible(&mut cfg).ok()?;
        let candidate_ir = rename(cfg, p.wave64, p.vgprs);
        if !keep_sentinels {
            return Some(candidate_ir);
        }
        let rejected_offsets = reject_unsafe_stripped(&candidate_ir);
        if rejected_offsets.is_empty() {
            return Some(candidate_ir);
        }
        let prev_count = candidates.len();
        candidates.retain(|&blk_idx| {
            let off = p.blocks[blk_idx].insts.last().map(|ins| ins.machine.offset);
            off.is_none_or(|addr| !rejected_offsets.contains(&addr))
        });
        if candidates.len() == prev_count {
            return None;
        }
    }
    None
}

/// Reports whether the active thread preserves stripped `s_cbranch_execz` instructions as
/// empty-wave guard markers (controlled by [`with_gone`] for hashes in
/// `emit::by_hash::STRIPPED_GONE`).
#[inline]
pub(crate) fn empty_waves_tracked() -> bool {
    TRACK_STRIPPED.get()
}

thread_local! {
    /// Per-thread toggle queried by [`empty_waves_tracked`].
    static TRACK_STRIPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Executes `body` with [`empty_waves_tracked`] temporarily set to `enabled` on the current thread.
pub(crate) fn with_gone<R>(enabled: bool, body: impl FnOnce() -> R) -> R {
    let prior = TRACK_STRIPPED.replace(enabled);
    let result = body();
    TRACK_STRIPPED.set(prior);
    result
}

/// A reducible natural loop identified by its header block and membership bitmask.
struct NaturalLoop {
    entry_block: usize,
    members: Vec<bool>,
    member_count: usize,
}

/// Collects every natural loop in a reducible CFG from back edges in reverse postorder.
fn find_natural_loops(blocks: &[Block], rpo: &[usize], rpo_idx: &[usize]) -> Vec<NaturalLoop> {
    let block_count = blocks.len();
    let mut found: Vec<NaturalLoop> = Vec::new();
    for &src in rpo {
        for dst in blocks[src].exit.successors() {
            if rpo_idx[dst] > rpo_idx[src] {
                continue;
            }
            let pos = if let Some(existing) = found.iter().position(|lp| lp.entry_block == dst) {
                existing
            } else {
                let mut members = vec![false; block_count];
                members[dst] = true;
                found.push(NaturalLoop {
                    entry_block: dst,
                    members,
                    member_count: 1,
                });
                found.len() - 1
            };
            let lp = &mut found[pos];
            let mut worklist = vec![src];
            while let Some(cur) = worklist.pop() {
                if lp.members[cur] || rpo_idx[cur] == usize::MAX {
                    continue;
                }
                lp.members[cur] = true;
                lp.member_count += 1;
                worklist.extend(blocks[cur].preds.iter().copied());
            }
        }
    }
    found
}

/// Escape direction out of a natural loop for a wave that had no active lanes at an
/// earlier stripped `s_cbranch_execz` ([`ways`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BranchWay {
    // loop escape route
    /// Target successor block leading out of the loop.
    pub to: usize, // chosen loop-exit successor
    /// Header block of the innermost enclosing loop.
    pub header: usize, // innermost enclosing loop header
    /// Set when a lane-mask branch only escapes the loop along the active-lane edge.
    pub against: bool, // true when exiting opposite the empty-mask side
}

/// Computes, for each conditional branch inside a loop, the successor an empty wave must
/// follow to exit every loop behind a stripped [`left`] branch without repeating a back edge.
pub(crate) fn ways(program: &Program) -> Vec<Option<BranchWay>> {
    let block_count = program.blocks.len();
    let rpo = reverse_postorder(&program.blocks);
    let mut rpo_idx = vec![usize::MAX; block_count];
    for (pos, &blk) in rpo.iter().enumerate() {
        rpo_idx[blk] = pos;
    }
    let nat_loops = find_natural_loops(&program.blocks, &rpo, &rpo_idx);
    // Map each block to its tightest enclosing loop (first minimum breaks ties deterministically).
    let mut innermost: Vec<Option<usize>> = vec![None; block_count];
    for (blk, slot) in innermost.iter_mut().enumerate() {
        *slot = nat_loops
            .iter()
            .enumerate()
            .filter(|(_, lp)| lp.members[blk])
            .min_by_key(|(_, lp)| lp.member_count)
            .map(|(id, _)| id);
    }

    const INF_DIST: usize = usize::MAX;
    let mut escape_map = vec![None; block_count];
    for (loop_id, lp) in nat_loops.iter().enumerate() {
        let mut exit_dist = vec![INF_DIST; block_count];
        let edge_dist = |dist: &[usize], src: usize, dst: usize| -> usize {
            if !lp.members[dst] {
                0
            } else if rpo_idx[dst] <= rpo_idx[src] {
                INF_DIST
            } else {
                dist[dst]
            }
        };
        for &blk in rpo.iter().rev() {
            if !lp.members[blk] {
                continue;
            }
            let best = program.blocks[blk]
                .exit
                .successors()
                .map(|succ| edge_dist(&exit_dist, blk, succ))
                .min();
            exit_dist[blk] = best.map_or(INF_DIST, |hops| hops.saturating_add(1));
        }

        for blk in 0..block_count {
            if innermost[blk] != Some(loop_id) {
                continue;
            }
            let Exit::Branch { taken, not_taken } = program.blocks[blk].exit else {
                continue;
            };
            let dist_taken = edge_dist(&exit_dist, blk, taken);
            let dist_fall = edge_dist(&exit_dist, blk, not_taken);
            let make_way = |dst: usize, inverted: bool| {
                Some(BranchWay {
                    to: dst,
                    header: lp.entry_block,
                    against: inverted,
                })
            };
            let mask_polarity = match program.blocks[blk].insts.last().map(Inst::name) {
                Some("s_cbranch_execz") | Some("s_cbranch_vccz") => {
                    Some(((taken, dist_taken), (not_taken, dist_fall)))
                }
                Some("s_cbranch_execnz") | Some("s_cbranch_vccnz") => {
                    Some(((not_taken, dist_fall), (taken, dist_taken)))
                }
                _ => None,
            };
            escape_map[blk] = match mask_polarity {
                Some(((empty_edge, d_empty), _)) if d_empty != INF_DIST => {
                    make_way(empty_edge, false)
                }
                Some((_, (active_edge, d_active))) if d_active != INF_DIST => {
                    make_way(active_edge, true)
                }
                Some(_) => None,
                None => match dist_taken.cmp(&dist_fall) {
                    Ordering::Less => make_way(taken, false),
                    Ordering::Greater => make_way(not_taken, false),
                    Ordering::Equal => None,
                },
            };
        }
    }
    escape_map
}

/// Identifies stripped [`left`] sites whose post-branch region either is not fully
/// dominated by the stripped branch block or retains a cycle under empty-wave [`ways`]
/// routing; returns their closing instruction offsets so [`strip_execz_branches`] restores them.
fn reject_unsafe_stripped(program: &Program) -> Vec<usize> {
    let block_count = program.blocks.len();
    let stripped_sites = left(program);
    if stripped_sites.is_empty() {
        return Vec::new();
    }
    let rpo = reverse_postorder(&program.blocks);
    let mut rpo_idx = vec![usize::MAX; block_count];
    for (pos, &blk) in rpo.iter().enumerate() {
        rpo_idx[blk] = pos;
    }
    let dom = idoms(&program.blocks, &rpo, &rpo_idx);
    let escape_ways = ways(program);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Visit {
        Unseen,
        OnStack,
        Finished,
    }

    let mut rejected = Vec::new();
    for site in &stripped_sites {
        let strictly_dominated = (0..block_count)
            .filter(|&blk| site.region[blk])
            .all(|mut cur| {
                loop {
                    if cur == site.block {
                        return true;
                    }
                    let parent = dom[cur];
                    if parent == cur || parent == usize::MAX {
                        return false;
                    }
                    cur = parent;
                }
            });

        let mut marks = vec![Visit::Unseen; block_count];
        let mut has_cycle = false;
        for entry in 0..block_count {
            if !site.region[entry] || marks[entry] != Visit::Unseen {
                continue;
            }
            let mut frames: Vec<(usize, usize)> = vec![(entry, 0)];
            marks[entry] = Visit::OnStack;
            while let Some(frame) = frames.last_mut() {
                let (node, edge_idx) = *frame;
                frame.1 += 1;
                let outgoing = match escape_ways[node] {
                    Some(way) if site.region[way.header] => BlockSuccessors::single(way.to),
                    _ => program.blocks[node].exit.successors(),
                };
                let next_in_region = outgoing.filter(|&succ| site.region[succ]).nth(edge_idx);
                match next_in_region {
                    Some(succ) if marks[succ] == Visit::OnStack => {
                        has_cycle = true;
                    }
                    Some(succ) if marks[succ] == Visit::Unseen => {
                        marks[succ] = Visit::OnStack;
                        frames.push((succ, 0));
                    }
                    Some(_) => {}
                    None => {
                        marks[node] = Visit::Finished;
                        frames.pop();
                    }
                }
            }
        }

        if (!strictly_dominated || has_cycle)
            && let Some(sentinel) = program.blocks[site.block].insts.last()
        {
            rejected.push(sentinel.machine.offset);
        }
    }
    rejected
}

/// As [`without_early_outs`], and also without the branches that only skip a
/// region when no lane is left for it: an `s_cbranch_execz` whose target is
/// where the skipped code ends up anyway (`if (c) { ... }` with nothing
/// else leaving the region). Every lane then walks the region with EXEC
/// clear for those that would have skipped it, and LDS accesses and
/// exchanges inside it are in code every lane runs.
/// The console takes such a branch only when no lane of the wave is left,
/// and then its scalar code does not run: a branch is kept if the code
/// after it could see that (a scalar register or SCC that the region
/// changes and the join merges with the value from before; EXEC aside
/// (empty on both paths). Preserved sentinel instructions ([`left`]) allow
/// lowering to guard empty waves through the skipped body. Returns `None` if
/// no branch is stripped.
///
/// `deep` looks closer at what the code after the branch can see. A scalar the region moves
/// away and back (the compiler parks scalars in VGPR lanes around a branch and takes them
/// back before the join, `unspill`) is the value it copies; a join nothing reads shows no
/// one the difference (a restore of EXEC that the next one overwrites reads nothing); and
/// the join may have other ways in (an inner branch that ends together with an outer one).
/// That leaves out most of the skips of the title's large lighting programs, whose bodies
/// are then code every lane runs.
pub(crate) fn without_skips(p: &Program, deep: bool) -> Option<Program> {
    let n = p.blocks.len();
    let ends = |b: usize| {
        p.blocks[b].exit == Exit::End
            && p.blocks[b]
                .insts
                .iter()
                .all(|i| matches!(i.fields, crate::gfx10::Fields::Sopp { .. }))
    };
    // Scalars moved from register to register (a scalar the compiler parked in a VGPR lane
    // comes back by such a move, `unspill`) are the value they copy.
    let mut copy: std::collections::HashMap<Value, Value> = Default::default();
    // Values something reads, directly or through joins. A scalar operation none of whose
    // results is read reads nothing either (the compiler restores EXEC from a saved mask
    // and overwrites it at once where two branches end together).
    let mut live: std::collections::HashSet<Value> = Default::default();
    let idle = |inst: &Inst, live: &std::collections::HashSet<Value>| {
        let name = inst.name();
        matches!(inst.fields, crate::gfx10::Fields::Sop { .. })
            && !(name.starts_with("s_setpc")
                || name.starts_with("s_swappc")
                || name.starts_with("s_call")
                || name.starts_with("s_rfe")
                || name.starts_with("s_movrel")
                || name.starts_with("s_subvector"))
            && inst.writes.iter().all(|w| !live.contains(&w.1))
    };
    for block in &p.blocks {
        for inst in &block.insts {
            if matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst.reads.len() == inst.writes.len()
                && inst
                    .reads
                    .iter()
                    .chain(&inst.writes)
                    .all(|r| matches!(r.0, Reg::S(_)))
            {
                copy.extend(inst.writes.iter().zip(&inst.reads).map(|(w, r)| (w.1, r.1)));
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for block in &p.blocks {
            for inst in &block.insts {
                if !idle(inst, &live) {
                    for r in &inst.reads {
                        changed |= live.insert(r.1);
                    }
                }
            }
            for phi in &block.phis {
                if live.contains(&phi.value) {
                    for &a in &phi.args {
                        changed |= live.insert(a);
                    }
                }
            }
        }
    }
    let root = |mut v: Value| {
        while deep && let Some(&c) = copy.get(&v) {
            v = c;
        }
        v
    };
    // Preserve `s_cbranch_execz` skips whose skipped region can hang under an empty EXEC
    // mask (either via a deterministic empty-wave cycle or a loop reading per-lane values
    // via `v_readfirstlane`/`v_readlane`), avoiding GPU watchdog aborts on tiled water
    // volumetric shaders.
    // The region a skip of `b` to `target` leaves out, if it is a pure skip.
    let skipped = |b: usize, target: usize, first: usize| -> Option<Vec<bool>> {
        let mut inside = vec![false; n];
        let mut stack = vec![first];
        while let Some(x) = stack.pop() {
            if x == target || inside[x] {
                continue;
            }
            if x == b {
                return None; // a loop back to the branch
            }
            inside[x] = true;
            match p.blocks[x].exit {
                Exit::End | Exit::Indirect => return None,
                exit => stack.extend(exit.successors()),
            }
        }
        // entered only through the branch
        for x in (0..n).filter(|&x| inside[x]) {
            if p.blocks[x].preds.iter().any(|&q| q != b && !inside[q]) {
                return None;
            }
        }
        // the join sees no scalar the region changed
        let join = &p.blocks[target];
        for phi in &join.phis {
            let scalar = match phi.reg {
                Reg::S(c) => c != 126 && c != 127,
                Reg::Scc => true,
                Reg::V(_) => false,
            };
            // (a join nothing reads shows no one the difference)
            if !scalar || deep && !live.contains(&phi.value) {
                continue;
            }
            let before: Vec<Value> = join
                .preds
                .iter()
                .zip(&phi.args)
                .filter(|(q, _)| **q == b)
                .map(|(_, a)| root(*a))
                .collect();
            let within = join
                .preds
                .iter()
                .zip(&phi.args)
                .filter(|(q, _)| inside[**q])
                .map(|(_, a)| root(*a));
            if within.into_iter().any(|a| !before.contains(&a)) {
                return None;
            }
        }
        // Other ways into the join than the branch and the region (an inner branch that ends
        // together with an outer one) change nothing in that: the lanes that would have
        // skipped arrive from the region instead, with the same scalars.
        if !deep && join.preds.iter().any(|&q| q != b && !inside[q]) {
            return None;
        }
        let analyzer = EmptyWaveLoopAnalyzer {
            prog: p,
            branch_blk: b,
            join_blk: target,
            fallthrough_blk: first,
            region_mask: &inside,
        };
        if analyzer.can_hang_empty_wave() {
            return None;
        }
        Some(inside)
    };
    let candidates: Vec<usize> = (0..n)
        .filter(|&blk_idx| {
            let Exit::Branch { taken, not_taken } = p.blocks[blk_idx].exit else {
                return false;
            };
            let is_execz = p.blocks[blk_idx]
                .insts
                .last()
                .is_some_and(|ins| ins.name() == "s_cbranch_execz");
            is_execz && (ends(taken) || skipped(blk_idx, taken, not_taken).is_some())
        })
        .collect();
    strip_execz_branches(p, candidates)
}

/// Metadata for an `s_cbranch_execz` removed by [`without_early_outs`] or [`without_skips`],
/// whose closing instruction remains in place while the block unconditionally falls through.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Left {
    // stripped execz site
    /// Block index owning the stripped branch sentinel.
    pub block: usize, // sentinel block index
    /// Membership mask of blocks strictly behind the branch up to its original target.
    pub region: Vec<bool>, // skipped or guarded CFG region
    /// True when the stripped branch originally targeted an `Exit::End` block.
    pub ends: bool, // early-out vs. rejoin skip
    /// First block matching the branch's original byte target, if present.
    pub to: Option<usize>, // target block index
}

/// Scans `program` in block order for blocks ending in a sentinel `s_cbranch_execz` whose
/// exit was rewritten to an unconditional fallthrough jump.
pub(crate) fn left(program: &Program) -> Vec<Left> {
    let block_count = program.blocks.len();
    let mut found_sites = Vec::new();
    for (blk_idx, blk) in program.blocks.iter().enumerate() {
        let Exit::Jump(fallthrough) = blk.exit else {
            continue;
        };
        let Some(sentinel) = blk.insts.last() else {
            continue;
        };
        if sentinel.name() != "s_cbranch_execz" {
            continue;
        }
        let next_pc = sentinel.machine.offset as i64 + (sentinel.machine.words.len() as i64) * 4;
        let disp = i64::from(sentinel.machine.words[0] as u16 as i16) * 4;
        let target_pc = next_pc + disp;
        let matches_target = |idx: usize| program.blocks[idx].offset as i64 == target_pc;

        let mut region = vec![false; block_count];
        let mut worklist = vec![fallthrough];
        while let Some(cur) = worklist.pop() {
            if matches_target(cur) || region[cur] {
                continue;
            }
            region[cur] = true;
            worklist.extend(program.blocks[cur].exit.successors());
        }
        let ends = (0..block_count)
            .any(|idx| matches_target(idx) && program.blocks[idx].exit == Exit::End);
        let to = (0..block_count).find(|&idx| matches_target(idx));
        found_sites.push(Left {
            block: blk_idx,
            region,
            ends,
            to,
        });
    }
    found_sites
}

/// Sentinel SSA value used before register renaming assigns real IDs.
pub(crate) const NONE: Value = Value(!0u32);
/// Scalar codes 0-255 (from [`PARKED`] up: parked scalars), SCC, VGPRs 0-255.
const REGS: usize = 256 + 1 + 256;
type RegSet = [u64; REGS.div_ceil(64)];

fn index(reg: Reg) -> usize {
    match reg {
        Reg::S(c) => usize::from(c),
        Reg::Scc => 256,
        Reg::V(r) => 257 + usize::from(r),
    }
}

fn reg_at(i: usize) -> Reg {
    match i {
        0..256 => Reg::S(i as u8),
        256 => Reg::Scc,
        _ => Reg::V((i - 257) as u8),
    }
}

fn insert(set: &mut RegSet, reg: Reg) {
    let i = index(reg);
    set[i / 64] |= 1 << (i % 64);
}

fn contains(set: &RegSet, reg: Reg) -> bool {
    let i = index(reg);
    set[i / 64] >> (i % 64) & 1 != 0
}

/// In [`Reg`] order, which is also index order.
fn members(set: &RegSet) -> impl Iterator<Item = Reg> + '_ {
    (0..REGS)
        .filter(|&i| set[i / 64] >> (i % 64) & 1 != 0)
        .map(reg_at)
}

/// `outs` is sorted by register, and holds every register live out.
fn lookup(outs: &[(Reg, Value)], reg: Reg) -> Value {
    outs.binary_search_by_key(&reg, |&(r, _)| r)
        .map_or(NONE, |i| outs[i].1)
}

pub(crate) fn reverse_postorder(blocks: &[Block]) -> Vec<usize> {
    let mut seen = vec![false; blocks.len()];
    let mut post = Vec::with_capacity(blocks.len());
    let mut stack = vec![(0, 0)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        let (b, i) = *top;
        top.1 += 1;
        match blocks[b].exit.successors().get(i) {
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
    post
}

/// Recomputes every block's predecessors from the exits.
fn link(blocks: &mut [Block]) {
    for block in blocks.iter_mut() {
        block.preds.clear();
    }
    for b in 0..blocks.len() {
        for s in blocks[b].exit.successors() {
            blocks[s].preds.push(b);
        }
    }
}

/// An edge to an earlier block in reverse postorder whose target does not
/// dominate its source, if any: there the control flow is irreducible.
/// `index` is each block's position in `order`.
pub(crate) fn irreducible_edge(
    blocks: &[Block],
    order: &[usize],
    index: &[usize],
) -> Option<(usize, usize)> {
    let &entry = order.first()?;
    let idom = idoms(blocks, order, index);
    for &b in order {
        for s in blocks[b].exit.successors() {
            if index[s] > index[b] {
                continue;
            }
            let mut d = b;
            while d != s && d != entry {
                d = idom[d];
            }
            if d != s {
                return Some((b, s));
            }
        }
    }
    None
}

/// Each block's immediate dominator (the entry's is itself, unreachable
/// blocks' `usize::MAX`); `order` is reverse postorder, `index` each
/// block's position in it.
pub(crate) fn idoms(blocks: &[Block], order: &[usize], index: &[usize]) -> Vec<usize> {
    let mut idom = vec![usize::MAX; blocks.len()];
    let Some(&entry) = order.first() else {
        return idom;
    };
    idom[entry] = entry;
    let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
        while a != b {
            while index[a] > index[b] {
                a = idom[a];
            }
            while index[b] > index[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let mut new = usize::MAX;
            for &q in blocks[b].preds.iter().filter(|&&q| idom[q] != usize::MAX) {
                new = if new == usize::MAX {
                    q
                } else {
                    intersect(&idom, q, new)
                };
            }
            if idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

/// Node splitting, before SSA. While a loop is entered at several blocks
/// (a compiler-rotated loop whose peeled first test jumps into its body),
/// the entry first in reverse postorder stays the header, and another
/// entry's outside predecessors move to a copy of everything that entry
/// reaches in the loop before the header. The copies run the same
/// instructions, so behaviour is unchanged.
fn split_irreducible(blocks: &mut Vec<Block>) -> Result<(), ShaderError> {
    let limit = 4 * blocks.len() + 64;
    loop {
        let order = reverse_postorder(blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        let Some((from, _)) = irreducible_edge(blocks, &order, &index) else {
            return Ok(());
        };
        let found = multi_entry_loop(blocks, &vec![true; blocks.len()]);
        let Some((region, mut entries)) = found.filter(|_| blocks.len() < limit) else {
            return Err(ShaderError::Unsupported {
                offset: blocks[from].offset,
                what: "irreducible control flow",
            });
        };
        entries.sort_by_key(|&e| index[e]);
        let (header, entry) = (entries[0], entries[1]);

        // What `entry` reaches in the loop before the header, and its copies.
        let mut copy = vec![usize::MAX; blocks.len()];
        let mut copied = Vec::new();
        let mut stack = vec![entry];
        while let Some(b) = stack.pop() {
            if copy[b] != usize::MAX {
                continue;
            }
            copy[b] = blocks.len() + copied.len();
            copied.push(b);
            for s in blocks[b].exit.successors() {
                if region[s] && s != header {
                    stack.push(s);
                }
            }
        }
        let retarget = |exit: &mut Exit, to: &dyn Fn(usize) -> usize| match exit {
            Exit::Jump(s) => *s = to(*s),
            Exit::Branch { taken, not_taken } => {
                *taken = to(*taken);
                *not_taken = to(*not_taken);
            }
            Exit::End | Exit::Indirect => {}
        };
        for &b in &copied {
            let mut block = blocks[b].clone();
            retarget(&mut block.exit, &|s| {
                if copy[s] == usize::MAX { s } else { copy[s] }
            });
            blocks.push(block);
        }
        let outside: Vec<usize> = blocks[entry]
            .preds
            .iter()
            .copied()
            .filter(|&p| !region[p])
            .collect();
        for p in outside {
            retarget(&mut blocks[p].exit, &|s| {
                if s == entry { copy[entry] } else { s }
            });
        }
        link(blocks);
    }
}

/// A loop among the `inside` blocks entered at more than one block, with
/// its entries. Loops nested in a single-entry loop are searched with its
/// header removed, so one is found whenever the control flow is irreducible.
fn multi_entry_loop(blocks: &[Block], inside: &[bool]) -> Option<(Vec<bool>, Vec<usize>)> {
    let reach = |from: usize, forward: bool| {
        let mut seen = vec![false; blocks.len()];
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            let out_edges = blocks[b].exit.successors();
            let neighbors: &[usize] = if forward {
                &out_edges
            } else {
                &blocks[b].preds
            };
            for &nbr in neighbors {
                if inside[nbr] && !seen[nbr] {
                    seen[nbr] = true;
                    stack.push(nbr);
                }
            }
        }
        seen
    };
    let mut done = vec![false; blocks.len()];
    for v in (0..blocks.len()).filter(|&v| inside[v]) {
        if done[v] {
            continue;
        }
        // Blocks on a cycle through `v`; `v` itself only if there is one.
        let (ahead, behind) = (reach(v, true), reach(v, false));
        let region: Vec<bool> = ahead.iter().zip(&behind).map(|(a, b)| a & b).collect();
        if !region[v] {
            continue;
        }
        let members = (0..blocks.len()).filter(|&b| region[b]);
        for b in members.clone() {
            done[b] = true;
        }
        let entries: Vec<usize> = members
            .filter(|&b| blocks[b].preds.iter().any(|&p| !region[p]))
            .collect();
        match entries[..] {
            [] => {}
            [header] => {
                let mut nested = region;
                nested[header] = false;
                if let Some(found) = multi_entry_loop(blocks, &nested) {
                    return Some(found);
                }
            }
            _ => return Some((region, entries)),
        }
    }
    None
}

/// Registers live into and out of each block.
fn liveness(blocks: &[Block], order: &[usize]) -> (Vec<RegSet>, Vec<RegSet>) {
    let empty = [0; REGS.div_ceil(64)];
    let mut uses = vec![empty; blocks.len()];
    let mut defs = vec![empty; blocks.len()];
    for (b, block) in blocks.iter().enumerate() {
        for inst in &block.insts {
            for &(reg, _) in &inst.reads {
                if !contains(&defs[b], reg) {
                    insert(&mut uses[b], reg);
                }
            }
            for &(reg, _) in &inst.writes {
                insert(&mut defs[b], reg);
            }
        }
    }
    let mut live_in = vec![empty; blocks.len()];
    let mut live_out = vec![empty; blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().rev() {
            let mut out = empty;
            for s in blocks[b].exit.successors() {
                for (o, i) in out.iter_mut().zip(&live_in[s]) {
                    *o |= i;
                }
            }
            let mut inn = empty;
            for w in 0..inn.len() {
                inn[w] = uses[b][w] | out[w] & !defs[b][w];
            }
            if inn != live_in[b] || out != live_out[b] {
                (live_in[b], live_out[b]) = (inn, out);
                changed = true;
            }
        }
    }
    (live_in, live_out)
}

/// Phis are placed for every live register at every join; those whose
/// arguments are all one value (or the phi itself) are replaced by it.
fn remove_trivial_phis(blocks: &mut [Block], values: u32) {
    let mut replaced: Vec<Value> = (0..values).map(Value).collect();
    let find = |replaced: &[Value], mut v: Value| {
        while replaced[v.0 as usize] != v {
            v = replaced[v.0 as usize];
        }
        v
    };
    let mut changed = true;
    while changed {
        changed = false;
        for block in blocks.iter_mut() {
            block.phis.retain(|phi| {
                let mut only = None;
                for &a in &phi.args {
                    let a = find(&replaced, a);
                    if a == phi.value || Some(a) == only {
                        continue;
                    }
                    if only.is_some() {
                        return true;
                    }
                    only = Some(a);
                }
                let Some(v) = only else { return true };
                replaced[phi.value.0 as usize] = v;
                changed = true;
                false
            });
        }
    }
    for block in blocks {
        for phi in &mut block.phis {
            for a in &mut phi.args {
                *a = find(&replaced, *a);
            }
        }
        for inst in &mut block.insts {
            for (_, v) in &mut inst.reads {
                *v = find(&replaced, *v);
            }
        }
    }
}

/// Scheduling hints, performance counters and tracing: no effect on results.
const DROPPED: &[&str] = &[
    "s_nop",
    "s_waitcnt",
    "s_waitcnt_vscnt",
    "s_waitcnt_vmcnt",
    "s_waitcnt_expcnt",
    "s_waitcnt_lgkmcnt",
    "s_waitcnt_depctr",
    "s_wait_idle",
    "s_inst_prefetch",
    "s_clause",
    "s_setprio",
    "s_sleep",
    "s_ttracedata",
    "s_ttracedata_imm",
    "s_incperflevel",
    "s_decperflevel",
    "v_nop",
    "v_pipeflush",
    "v_clrexcp",
];

/// Registers read, registers written.
type Effects = (Vec<Reg>, Vec<Reg>);

/// The registers `inst` of `p` reads as operands: its reads without the old
/// value of a VGPR it only writes.
pub(crate) fn operand_reads(p: &Program, inst: &Inst) -> Vec<Reg> {
    let lane_words = 1 + u8::from(p.wave64);
    if let Some(synth) = crate::emit::sites::Synthetic::of(&inst.machine) {
        return synth.operand_reads(lane_words);
    }
    effects(
        &inst.machine,
        &inst.fields,
        inst.name(),
        lane_words,
        p.vgprs,
    )
    .ok()
    .flatten()
    .map_or_else(Vec::new, |e| e.0)
}

/// Registers an instruction reads and writes, one per dword, or `None` if
/// the IR drops it.
fn effects(
    inst: &Instruction,
    fields: &Fields,
    name: &'static str,
    lanes: u8,
    vgprs: u16,
) -> Result<Option<Effects>, ShaderError> {
    if DROPPED.contains(&name) {
        return Ok(None);
    }
    let unsupported = || ShaderError::Unsupported {
        offset: inst.offset,
        what: name,
    };
    let mask = |code: u8| (0..lanes).map(move |i| Reg::S(code + i));
    let (mut r, mut w) = (Vec::new(), Vec::new());
    let regs = |op: &Operand, out: &mut Vec<Reg>| {
        add_regs(op, lanes, out).map_err(|_| ShaderError::Isa {
            offset: inst.offset,
            reason: "register range out of bounds",
        })
    };
    let vector = !matches!(
        fields,
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
    );
    match fields {
        Fields::Sop { dst, src, .. } => {
            if name.starts_with("s_movrel")
                || name.starts_with("s_subvector_loop")
                || matches!(name, "s_call_b64" | "s_rfe_b64")
            {
                return Err(unsupported());
            }
            for s in src {
                regs(s, &mut r)?;
            }
            if let Some(d) = dst {
                regs(d, &mut w)?;
                // These change (or may keep) the destination's old value.
                if name.starts_with("s_bitset")
                    || name.starts_with("s_cmov")
                    || matches!(name, "s_addk_i32" | "s_mulk_i32")
                {
                    regs(d, &mut r)?;
                }
            }
            if matches!(name, "s_addc_u32" | "s_subb_u32" | "s_cmovk_i32")
                || name.starts_with("s_cselect_")
                || name.starts_with("s_cmov_")
            {
                r.push(Reg::Scc);
            }
            if name.contains("saveexec") || name.contains("wrexec") {
                r.extend(mask(EXEC));
                w.extend(mask(EXEC));
            }
            if writes_scc(inst.encoding, name) {
                w.push(Reg::Scc);
            }
        }
        Fields::Sopp { .. } => match name {
            "s_cbranch_scc0" | "s_cbranch_scc1" => r.push(Reg::Scc),
            "s_cbranch_vccz" | "s_cbranch_vccnz" => r.extend(mask(VCC)),
            "s_cbranch_execz" | "s_cbranch_execnz" => r.extend(mask(EXEC)),
            "s_sendmsg" | "s_sendmsghalt" => r.push(Reg::S(M0)),
            "s_endpgm"
            | "s_endpgm_saved"
            | "s_endpgm_ordered_ps_done"
            | "s_code_end"
            | "s_branch"
            | "s_barrier"
            | "s_icache_inv"
            | "s_wakeup"
            | "s_round_mode"
            | "s_denorm_mode" => {}
            _ => return Err(unsupported()),
        },
        Fields::Smem {
            data,
            base,
            soffset,
            ..
        } => match name {
            "s_memtime" | "s_memrealtime" | "s_get_waveid_in_workgroup" => {
                regs(data.as_ref().ok_or_else(unsupported)?, &mut w)?;
            }
            "s_gl1_inv" | "s_dcache_inv" | "s_dcache_wb" => {}
            _ if name.contains("_load_") || name.contains("_store_") => {
                regs(base, &mut r)?;
                regs(soffset, &mut r)?;
                let data = data.as_ref().ok_or_else(unsupported)?;
                regs(
                    data,
                    if name.contains("_load_") {
                        &mut w
                    } else {
                        &mut r
                    },
                )?;
            }
            _ => return Err(unsupported()),
        },
        Fields::Valu(v) => {
            let (src_indexed, dst_indexed) = match name {
                "v_movrels_b32" => (true, false),
                "v_movreld_b32" => (false, true),
                "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32" => (true, true),
                _ => (false, false),
            };
            // v[reg + M0] for any M0 that stays inside the program's VGPRs.
            let indexed = |op: &Operand, out: &mut Vec<Reg>| match *op {
                Operand::Vector { reg, .. } if u16::from(reg) < vgprs => {
                    out.extend((u16::from(reg)..vgprs).map(|r| Reg::V(r as u8)));
                    Ok(())
                }
                _ => Err(ShaderError::Isa {
                    offset: inst.offset,
                    reason: "relative VGPR base outside the program's VGPRs",
                }),
            };
            for (i, s) in v.src.iter().enumerate() {
                if i == 0 && src_indexed {
                    indexed(s, &mut r)?;
                } else {
                    regs(s, &mut r)?;
                }
            }
            // GFX10 compares into EXEC write nothing else.
            if name.starts_with("v_cmpx") {
                w.extend(mask(EXEC));
            } else if let Some(d) = &v.dst {
                if dst_indexed {
                    indexed(d, &mut w)?;
                } else {
                    regs(d, &mut w)?;
                }
            }
            if let Some(c) = &v.carry {
                regs(c, &mut w)?;
            }
            match name {
                "v_swap_b32" => {
                    regs(&v.src[0], &mut w)?;
                    if let Some(d) = &v.dst {
                        regs(d, &mut r)?;
                    }
                }
                "v_swaprel_b32" => {
                    indexed(&v.src[0], &mut w)?;
                    if let Some(d) = &v.dst {
                        indexed(d, &mut r)?;
                    }
                }
                "v_div_fmas_f32" | "v_div_fmas_f64" => r.extend(mask(VCC)),
                _ => {}
            }
            if name.starts_with("v_interp_") || src_indexed || dst_indexed {
                r.push(Reg::S(M0));
            }
        }
        Fields::Vintrp { dst, src, .. } => {
            regs(src, &mut r)?;
            r.push(Reg::S(M0));
            regs(dst, &mut w)?;
        }
        Fields::Ds {
            dst,
            addr,
            data,
            gds,
            ..
        } => {
            for o in addr.iter().chain(data) {
                regs(o, &mut r)?;
            }
            if let Some(d) = dst {
                regs(d, &mut w)?;
            }
            if *gds
                || name.starts_with("ds_gws")
                || name.contains("addtid")
                || matches!(name, "ds_ordered_count" | "ds_append" | "ds_consume")
            {
                r.push(Reg::S(M0));
            }
        }
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            offen,
            idxen,
            lds,
            cache,
            ..
        } => {
            if *offen || *idxen {
                regs(addr, &mut r)?;
            }
            regs(rsrc, &mut r)?;
            regs(soffset, &mut r)?;
            if *lds {
                r.push(Reg::S(M0));
            }
            if let Some(d) = data {
                if name.contains("_load_") {
                    if !lds {
                        regs(d, &mut w)?;
                    }
                } else if name.contains("_store_") {
                    regs(d, &mut r)?;
                } else if name.contains("_atomic_") {
                    regs(d, &mut r)?;
                    if cache.glc {
                        regs(&atomic_result(d, name), &mut w)?;
                    }
                } else {
                    return Err(unsupported());
                }
            }
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            cache,
            ..
        } => {
            for a in addr.iter().chain([rsrc]).chain(sampler) {
                regs(a, &mut r)?;
            }
            if name.contains("_store") {
                regs(data, &mut r)?;
            } else if name.contains("_atomic_") {
                regs(data, &mut r)?;
                if cache.glc {
                    regs(&atomic_result(data, name), &mut w)?;
                }
            } else {
                regs(data, &mut w)?;
            }
        }
        Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            ..
        } => {
            for o in [addr, data, saddr].into_iter().flatten() {
                regs(o, &mut r)?;
            }
            if let Some(d) = dst {
                regs(d, &mut w)?;
            }
        }
        Fields::Exp { src, .. } => {
            for s in src.iter().flatten() {
                regs(s, &mut r)?;
            }
        }
    }
    if vector {
        r.extend(mask(EXEC));
    }
    let mut seen = Vec::with_capacity(r.len());
    r.retain(|reg| {
        let new = !seen.contains(reg);
        seen.push(*reg);
        new
    });
    Ok(Some((r, w)))
}

/// Scalar ALU opcodes that set SCC (carry, overflow, comparison, or "result
/// is not zero").
fn writes_scc(encoding: gfx10::Encoding, name: &str) -> bool {
    use gfx10::Encoding::*;
    match encoding {
        Sopc => true,
        Sopk => name.starts_with("s_cmpk_") || name == "s_addk_i32",
        _ => {
            let stem = name.split('_').nth(1).unwrap_or("");
            name.contains("saveexec")
                || name.contains("wrexec")
                || matches!(
                    stem,
                    "add"
                        | "sub"
                        | "addc"
                        | "subb"
                        | "min"
                        | "max"
                        | "and"
                        | "or"
                        | "xor"
                        | "andn2"
                        | "orn2"
                        | "nand"
                        | "nor"
                        | "xnor"
                        | "lshl"
                        | "lshr"
                        | "ashr"
                        | "bfe"
                        | "absdiff"
                        | "lshl1"
                        | "lshl2"
                        | "lshl3"
                        | "lshl4"
                        | "not"
                        | "wqm"
                        | "bcnt0"
                        | "bcnt1"
                        | "quadmask"
                        | "abs"
                )
        }
    }
}

/// What an atomic with `glc` returns: the old value (for compare-and-swap,
/// half the data operand).
fn atomic_result(data: &Operand, name: &str) -> Operand {
    match *data {
        Operand::Vector { reg, dwords } if name.contains("cmpswap") => Operand::Vector {
            reg,
            dwords: dwords / 2,
        },
        op => op,
    }
}

/// Appends the register dwords an operand names; reading `vccz`, `execz`,
/// `scc` or `lds_direct` reads the register behind it.
fn add_regs(op: &Operand, lanes: u8, out: &mut Vec<Reg>) -> Result<(), ()> {
    match *op {
        Operand::Scalar { code, .. } if code == gfx10::NULL => {}
        Operand::Scalar { code, dwords } => {
            let end = u16::from(code) + u16::from(dwords);
            // A machine operand ends within the machine's codes, a parked
            // scalar (`unspill`) within those past them.
            let limit = if code < PARKED { 128 } else { 256 };
            if end > limit {
                return Err(());
            }
            out.extend((u16::from(code)..end).map(|c| Reg::S(c as u8)));
        }
        Operand::Vector { reg, dwords } => {
            if u16::from(reg) + u16::from(dwords) > 256 {
                return Err(());
            }
            out.extend((0..dwords).map(|i| Reg::V(reg + i)));
        }
        Operand::Const(251) => out.extend((0..lanes).map(|i| Reg::S(VCC + i))),
        Operand::Const(252) => out.extend((0..lanes).map(|i| Reg::S(EXEC + i))),
        Operand::Const(253) => out.push(Reg::Scc),
        Operand::Const(254) => out.push(Reg::S(M0)),
        Operand::Const(_) | Operand::Literal(_) | Operand::Attr { .. } => {}
    }
    Ok(())
}

/// Clean-room abstract-interpretation pass verifying whether dropping an `s_cbranch_execz`
/// skip could trap an empty-EXEC wave inside a non-terminating loop.
///
/// Tracks two sound facts along CFG paths inside the skipped region starting from `EXEC == 0`:
/// 1. Which SSA scalar dwords are provably zero (starting with the EXEC mask tested by the
///    branch, propagated across scalar moves, narrowing `*saveexec*` ops, and empty-EXEC `v_cmp*`).
/// 2. Known `SCC` boolean outcomes produced by narrowing `*saveexec*` instructions under `EXEC == 0`.
struct EmptyWaveLoopAnalyzer<'a> {
    prog: &'a Program,
    branch_blk: usize,
    join_blk: usize,
    fallthrough_blk: usize,
    region_mask: &'a [bool],
}

#[derive(Clone, Default, PartialEq, Eq, Hash)]
struct EmptyExecFactSet {
    zero_dwords: std::collections::BTreeSet<Value>,
    known_scc: std::collections::BTreeMap<Value, bool>,
}

impl EmptyExecFactSet {
    #[inline]
    fn is_exec_reg(reg: Reg) -> bool {
        matches!(reg, Reg::S(code) if code == EXEC || code == EXEC + 1)
    }

    fn assign(&mut self, val: Value, is_zero: bool, scc: Option<bool>) {
        if is_zero {
            self.zero_dwords.insert(val);
        } else {
            self.zero_dwords.remove(&val);
        }
        match scc {
            Some(flag) => {
                self.known_scc.insert(val, flag);
            }
            None => {
                self.known_scc.remove(&val);
            }
        }
    }

    fn is_pair_zero(&self, inst: &Inst, base_sgpr: u8) -> bool {
        let mut saw_any = false;
        for &(reg, val) in &inst.reads {
            if matches!(reg, Reg::S(code) if code == base_sgpr || code == base_sgpr + 1) {
                saw_any = true;
                if !self.zero_dwords.contains(&val) {
                    return false;
                }
            }
        }
        saw_any
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct TraversalNode {
    block: usize,
    pred: usize,
    facts: EmptyExecFactSet,
}

enum StepOutcome {
    Determined(Option<TraversalNode>),
    Branching(Vec<TraversalNode>),
}

impl EmptyWaveLoopAnalyzer<'_> {
    const STEP_BUDGET: u32 = 20_000;

    fn can_hang_empty_wave(&self) -> bool {
        let Some(entry_facts) = self.seed_entry_facts() else {
            return false;
        };
        let start = TraversalNode {
            block: self.fallthrough_blk,
            pred: self.branch_blk,
            facts: entry_facts,
        };
        if self.has_deterministic_cycle(start.clone()) {
            return true;
        }
        self.region_uses_lane_extract() && self.has_any_reachable_cycle(start)
    }

    fn seed_entry_facts(&self) -> Option<EmptyExecFactSet> {
        let branch_inst = self.prog.blocks[self.branch_blk].insts.last()?;
        let mut facts = EmptyExecFactSet::default();
        for &(reg, val) in &branch_inst.reads {
            if EmptyExecFactSet::is_exec_reg(reg) {
                facts.zero_dwords.insert(val);
            }
        }
        (!facts.zero_dwords.is_empty()).then_some(facts)
    }

    fn region_uses_lane_extract(&self) -> bool {
        self.prog
            .blocks
            .iter()
            .enumerate()
            .filter(|&(idx, _)| self.region_mask[idx])
            .any(|(_, blk)| {
                blk.insts.iter().any(|inst| {
                    let op = inst.name();
                    op.starts_with("v_readfirstlane") || op.starts_with("v_readlane")
                })
            })
    }

    fn enter_successor(
        &self,
        from_blk: usize,
        dst_blk: usize,
        facts: EmptyExecFactSet,
    ) -> Option<TraversalNode> {
        (dst_blk != self.join_blk && self.region_mask[dst_blk]).then_some(TraversalNode {
            block: dst_blk,
            pred: from_blk,
            facts,
        })
    }

    fn transfer_block(&self, node: TraversalNode) -> StepOutcome {
        let blk = &self.prog.blocks[node.block];
        let mut facts = node.facts;

        // Snapshot incoming phi values simultaneously along `node.pred -> node.block`.
        let pred_slot = blk.preds.iter().position(|&p| p == node.pred);
        let phi_updates: Vec<(Value, bool, Option<bool>)> = blk
            .phis
            .iter()
            .map(|phi| match pred_slot.and_then(|slot| phi.args.get(slot)) {
                Some(&incoming) => (
                    phi.value,
                    facts.zero_dwords.contains(&incoming),
                    facts.known_scc.get(&incoming).copied(),
                ),
                None => (phi.value, false, None),
            })
            .collect();
        for (val, is_zero, scc) in phi_updates {
            facts.assign(val, is_zero, scc);
        }

        // Abstractly interpret instructions inside the block under current empty-EXEC facts.
        for inst in &blk.insts {
            let op = inst.name();
            let exec_empty = facts.is_pair_zero(inst, EXEC);
            let mut out_zero = vec![false; inst.writes.len()];
            let mut out_scc: Option<bool> = None;

            let is_scalar_copy = matches!(op, "s_mov_b32" | "s_mov_b64")
                && inst.reads.len() == inst.writes.len()
                && inst
                    .reads
                    .iter()
                    .chain(&inst.writes)
                    .all(|&(reg, _)| matches!(reg, Reg::S(_)));

            if is_scalar_copy {
                for (dst_zero, &(_, src_val)) in out_zero.iter_mut().zip(&inst.reads) {
                    *dst_zero = facts.zero_dwords.contains(&src_val);
                }
            } else if exec_empty && op.contains("saveexec") {
                let narrows_exec =
                    op.starts_with("s_and_saveexec") || op.starts_with("s_andn1_saveexec");
                for (dst_zero, &(reg, _)) in out_zero.iter_mut().zip(&inst.writes) {
                    *dst_zero = match reg {
                        r if EmptyExecFactSet::is_exec_reg(r) => narrows_exec,
                        Reg::S(_) => true,
                        _ => false,
                    };
                }
                out_scc = narrows_exec.then_some(false);
            } else if exec_empty && op.starts_with("v_cmp") {
                out_zero.fill(true);
            }

            for (is_zero, &(reg, val)) in out_zero.into_iter().zip(&inst.writes) {
                let scc = if reg == Reg::Scc { out_scc } else { None };
                facts.assign(val, is_zero, scc);
            }
        }

        match blk.exit {
            Exit::Jump(dst) => {
                StepOutcome::Determined(self.enter_successor(node.block, dst, facts))
            }
            Exit::Branch { taken, not_taken } => {
                let resolved = blk.insts.last().and_then(|term| match term.name() {
                    "s_cbranch_execz" => facts.is_pair_zero(term, EXEC).then_some(taken),
                    "s_cbranch_execnz" => facts.is_pair_zero(term, EXEC).then_some(not_taken),
                    "s_cbranch_vccz" => facts.is_pair_zero(term, VCC).then_some(taken),
                    "s_cbranch_vccnz" => facts.is_pair_zero(term, VCC).then_some(not_taken),
                    name @ ("s_cbranch_scc0" | "s_cbranch_scc1") => term
                        .read(Reg::Scc)
                        .and_then(|v| facts.known_scc.get(&v).copied())
                        .map(|flag| {
                            if flag == (name == "s_cbranch_scc1") {
                                taken
                            } else {
                                not_taken
                            }
                        }),
                    _ => None,
                });
                match resolved {
                    Some(dst) => {
                        StepOutcome::Determined(self.enter_successor(node.block, dst, facts))
                    }
                    None => {
                        let mut nexts = Vec::with_capacity(2);
                        if let Some(n) = self.enter_successor(node.block, taken, facts.clone()) {
                            nexts.push(n);
                        }
                        if let Some(n) = self.enter_successor(node.block, not_taken, facts) {
                            nexts.push(n);
                        }
                        StepOutcome::Branching(nexts)
                    }
                }
            }
            Exit::End | Exit::Indirect => StepOutcome::Branching(Vec::new()),
        }
    }

    /// Follows statically determined chains; returns `true` iff any deterministic chain closes
    /// into a cycle inside the skipped region.
    fn has_deterministic_cycle(&self, start: TraversalNode) -> bool {
        use std::collections::HashSet;

        let mut visited: HashSet<TraversalNode> = HashSet::new();
        let mut seeds = vec![start];
        let mut budget = Self::STEP_BUDGET;

        while let Some(seed) = seeds.pop() {
            if !visited.insert(seed.clone()) {
                continue;
            }
            let mut active_chain: HashSet<TraversalNode> = HashSet::new();
            active_chain.insert(seed.clone());
            let mut cur = seed;
            loop {
                if budget == 0 {
                    return false;
                }
                budget -= 1;
                match self.transfer_block(cur) {
                    StepOutcome::Branching(nexts) => {
                        seeds.extend(nexts);
                        break;
                    }
                    StepOutcome::Determined(None) => break,
                    StepOutcome::Determined(Some(next)) => {
                        if active_chain.contains(&next) {
                            return true;
                        }
                        if !visited.insert(next.clone()) {
                            break;
                        }
                        active_chain.insert(next.clone());
                        cur = next;
                    }
                }
            }
        }
        false
    }

    /// Three-color iterative DFS detecting whether any reachable empty-EXEC path forms a cycle
    /// inside the skipped region (conservative `true` on budget exhaustion).
    fn has_any_reachable_cycle(&self, start: TraversalNode) -> bool {
        use std::collections::HashSet;

        let mut on_stack: HashSet<TraversalNode> = HashSet::new();
        let mut completed: HashSet<TraversalNode> = HashSet::new();
        let mut stack: Vec<(bool, TraversalNode)> = vec![(false, start)];
        let mut budget = Self::STEP_BUDGET;

        while let Some((exiting, node)) = stack.pop() {
            if exiting {
                on_stack.remove(&node);
                completed.insert(node);
                continue;
            }
            if completed.contains(&node) {
                continue;
            }
            if budget == 0 || !on_stack.insert(node.clone()) {
                return true;
            }
            budget -= 1;
            let nexts = match self.transfer_block(node.clone()) {
                StepOutcome::Determined(opt) => opt.into_iter().collect(),
                StepOutcome::Branching(list) => list,
            };
            stack.push((true, node));
            for next in nexts {
                stack.push((false, next));
            }
        }
        false
    }
}

#[cfg(test)]
mod empty_wave_skip_tests {
    use super::*;

    fn encode_words(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    const fn sopp(op: u32, simm16: i16) -> u32 {
        (0x17F << 23) | (op << 16) | (simm16 as u16 as u32)
    }

    const fn sop1(op: u32, dst: u8, src0: u8) -> u32 {
        (0x17D << 23) | ((dst as u32) << 16) | (op << 8) | (src0 as u32)
    }

    const fn vop1(op: u32, dst: u8, src0: u16) -> u32 {
        (0x3F << 25) | ((dst as u32) << 17) | (op << 9) | ((src0 as u32) & 0x1FF)
    }

    const fn vopc(op: u32, src0: u16, vsrc1: u8) -> u32 {
        (0x3E << 25) | (op << 17) | ((vsrc1 as u32) << 9) | ((src0 as u32) & 0x1FF)
    }

    const fn sopc_cmp_eq(src0: u8, src1: u8) -> u32 {
        (0x17E << 23) | (0x06 << 16) | ((src1 as u32) << 8) | (src0 as u32)
    }

    const S_ENDPGM: u32 = sopp(0x01, 0);
    const S_BRANCH: u32 = 0x02;
    const S_CBRANCH_SCC0: u32 = 0x04;
    const S_CBRANCH_VCCZ: u32 = 0x06;
    const S_CBRANCH_EXECZ: u32 = 0x08;
    const S_AND_SAVEEXEC_B64: u32 = 0x24;
    const S_MOV_B64: u32 = 0x04;
    const V_MOV_B32: u32 = 0x01;
    const V_READFIRSTLANE_B32: u32 = 0x02;
    const V_CMP_LT_U32: u32 = 0xC1;

    fn has_live_execz_branch(p: &Program) -> bool {
        p.blocks.iter().any(|blk| {
            matches!(blk.exit, Exit::Branch { .. })
                && blk
                    .insts
                    .last()
                    .is_some_and(|i| i.name() == "s_cbranch_execz")
        })
    }

    #[test]
    fn without_skips_strips_pure_acyclic_execz_skip() {
        // s_cbranch_execz -> join (+1 word); join executes a vector op before s_endpgm
        // so `ends(taken)` is false and the pure-skip analyzer decides.
        let code = encode_words(&[
            sopp(S_CBRANCH_EXECZ, 1),
            vop1(V_MOV_B32, 0, 0x80),
            vop1(V_MOV_B32, 1, 0x81),
            S_ENDPGM,
        ]);
        let prog = build(&code, true, 4).expect("ir::build");
        let stripped = without_skips(&prog, false).expect("acyclic skip should be stripped");
        assert!(
            !has_live_execz_branch(&stripped),
            "pure acyclic execz skip must be converted to fallthrough"
        );
    }

    #[test]
    fn without_skips_preserves_execz_guarding_deterministic_vccz_empty_wave_loop() {
        // s_cbranch_execz -> join (+2 words)
        // loop:
        //   v_cmp_lt_u32 vcc, 0, v0  (under EXEC==0, sets vcc = 0)
        //   s_cbranch_vccz loop      (under EXEC==0, always branches back -> infinite hang!)
        // join:
        //   v_mov_b32 v1, 1
        //   s_endpgm
        let code = encode_words(&[
            sopp(S_CBRANCH_EXECZ, 2),
            vopc(V_CMP_LT_U32, 0x80, 0),
            sopp(S_CBRANCH_VCCZ, -2),
            vop1(V_MOV_B32, 1, 0x81),
            S_ENDPGM,
        ]);
        let prog = build(&code, true, 4).expect("ir::build");
        assert!(
            without_skips(&prog, false).is_none(),
            "execz guarding deterministic empty-EXEC vccz loop MUST be preserved"
        );
    }

    #[test]
    fn without_skips_preserves_execz_guarding_saveexec_scc0_empty_wave_loop() {
        // s_cbranch_execz -> join (+3 words)
        // loop:
        //   s_and_saveexec_b64 s[0:1], s[2:3]  (under EXEC==0: EXEC stays 0, SCC=0)
        //   s_mov_b64 exec, s[0:1]             (restores 0)
        //   s_cbranch_scc0 loop                (always taken under EXEC==0!)
        // join:
        //   v_mov_b32 v1, 1
        //   s_endpgm
        let code = encode_words(&[
            sopp(S_CBRANCH_EXECZ, 3),
            sop1(S_AND_SAVEEXEC_B64, 0, 2),
            sop1(S_MOV_B64, EXEC, 0),
            sopp(S_CBRANCH_SCC0, -3),
            vop1(V_MOV_B32, 1, 0x81),
            S_ENDPGM,
        ]);
        let prog = build(&code, true, 4).expect("ir::build");
        assert!(
            without_skips(&prog, false).is_none(),
            "execz guarding empty-EXEC saveexec/scc0 loop MUST be preserved"
        );
    }

    #[test]
    fn without_skips_preserves_execz_guarding_readfirstlane_loop() {
        // s_cbranch_execz -> join (+4 words)
        // loop:
        //   v_readfirstlane_b32 s0, v0  (undefined lane read when EXEC==0)
        //   s_cmp_eq_u32 s0, 0          (undecided scalar compare)
        //   s_cbranch_scc0 loop         (backedge)
        //   s_branch join
        // join:
        //   v_mov_b32 v1, 1
        //   s_endpgm
        let code = encode_words(&[
            sopp(S_CBRANCH_EXECZ, 4),
            vop1(V_READFIRSTLANE_B32, 0, 256),
            sopc_cmp_eq(0, 0x80),
            sopp(S_CBRANCH_SCC0, -3),
            sopp(S_BRANCH, 0),
            vop1(V_MOV_B32, 1, 0x81),
            S_ENDPGM,
        ]);
        let prog = build(&code, true, 4).expect("ir::build");
        assert!(
            without_skips(&prog, true).is_none(),
            "execz guarding v_readfirstlane loop MUST be preserved"
        );
    }
}
