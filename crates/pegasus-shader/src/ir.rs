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
    /// Active inline ray-query substitution descriptors attached by `emit::sites`.
    pub(crate) ray_sites: Option<std::sync::Arc<crate::emit::sites::ActiveSites>>,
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
        self.reads
            .iter()
            .find_map(|&(r, v)| (r == reg).then_some(v))
    }

    /// The value this instruction writes to `reg`.
    pub fn write(&self, reg: Reg) -> Option<Value> {
        self.writes
            .iter()
            .find_map(|&(r, v)| (r == reg).then_some(v))
    }
}

/// Decodes `code` and builds its SSA form; `vgprs` is the program's VGPR
/// count. Fails on instructions the IR cannot express yet
/// ([`ShaderError::Unsupported`]).
pub fn build(code: &[u8], wave64: bool, vgprs: u16) -> Result<Program, ShaderError> {
    let mut decoded = gfx10::decode(code)?;
    // Resolve far transfers against the original words. Only transfers need a
    // record, and their indices survive the lane-to-scalar substitutions.
    let mut leaders = vec![0];
    let mut transfers = Vec::new();
    let before = |pc| {
        let end = decoded.partition_point(|op| op.offset < pc);
        decoded[..end].last()
    };
    for (i, op) in decoded.iter().enumerate() {
        let flow = gfx10::control(op, code.len(), before)?;
        match flow {
            Flow::Next => continue,
            Flow::Jump(pc) | Flow::Branch(pc) => leaders.push(pc),
            Flow::Stop => {}
        }
        transfers.push((i, flow));
        if let Some(after) = decoded.get(i + 1) {
            leaders.push(after.offset);
        }
    }
    leaders.sort_unstable();
    leaders.dedup();
    let lanes = 1 + u8::from(wave64);
    let mut parked = unspill(&mut decoded, &leaders, wave64, lanes, vgprs)
        .into_iter()
        .peekable();
    let target = |offset| {
        leaders
            .binary_search(&offset)
            .map_err(|_| ShaderError::Isa {
                offset,
                reason: "jump into a block",
            })
    };
    let mut blocks: Vec<_> = leaders
        .iter()
        .map(|&offset| Block {
            offset,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: Vec::new(),
            exit: Exit::End,
        })
        .collect();

    // Leaders, edits and transfers are all in code order. Advance each cursor
    // once, even over dropped instructions and gaps between reachable ranges.
    let mut transfers = transfers.into_iter().peekable();
    let mut ops = decoded.into_iter().enumerate().peekable();
    let mut b = 0;
    while let Some((i, machine)) = ops.next() {
        let offset = machine.offset;
        // Closing blocks in code order preserves the order of phi arguments.
        while leaders.get(b + 1).is_some_and(|&pc| pc <= offset) {
            link_exit(&mut blocks, b);
            b += 1;
        }
        let name = machine.name().ok_or(ShaderError::Unsupported {
            offset,
            what: "unknown opcode",
        })?;
        let mut fields = machine.fields(wave64);
        if let Some((_, dst, source)) = parked.next_if(|m| m.0 == i)
            && let Fields::Sop {
                dst: Some(Operand::Scalar { code: to, .. }),
                src,
                ..
            } = &mut fields
            && let Some(Operand::Scalar { code: from, .. }) = src.first_mut()
        {
            *to = dst;
            *from = source;
        }

        let next = ops.peek().map(|(_, op)| op.offset);
        let fallthrough = || match next {
            Some(pc) if leaders.get(b + 1) == Some(&pc) => Ok(b + 1),
            Some(pc) => target(pc),
            None => Err(ShaderError::Isa {
                offset,
                reason: "falls off the code",
            }),
        };
        let block = &mut blocks[b];
        match transfers.next_if(|t| t.0 == i).map(|t| t.1) {
            Some(Flow::Branch(pc)) => {
                block.exit = Exit::Branch {
                    taken: target(pc)?,
                    not_taken: fallthrough()?,
                }
            }
            Some(Flow::Jump(pc)) => block.exit = Exit::Jump(target(pc)?),
            Some(Flow::Stop) if name == "s_setpc_b64" => block.exit = Exit::Indirect,
            Some(Flow::Stop) => {}
            _ if next.is_none() || next == leaders.get(b + 1).copied() => {
                block.exit = Exit::Jump(fallthrough()?);
            }
            _ => {}
        }
        let Some((reads, writes)) = register_effects(&machine, &fields, name, lanes, vgprs, true)?
        else {
            continue;
        };
        let pending = |r| (r, NONE);
        block.insts.push(Inst {
            machine,
            fields,
            reads: reads.into_iter().map(pending).collect(),
            writes: writes.into_iter().map(pending).collect(),
        });
    }
    link_exit(&mut blocks, b);
    // Diagnose entry edges only after validating every instruction.
    if !blocks[0].preds.is_empty() {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "a branch to the program entry",
        });
    }
    split_irreducible(&mut blocks)?;

    Ok(rename(blocks, wave64, vgprs))
}

/// Treat lanes used exclusively for compiler spills as temporary scalars.
/// Saves and restores become ordinary moves so later passes can follow the
/// original scalar even when a host wave cannot access the parked lane.
/// Return (instruction index, destination, source) in instruction order.
/// Codes outside the hardware range travel here rather than in the word.
/// Use a 64-bit move only when the corresponding saves and restores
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
        let slot = |k: &Operand| {
            let Operand::Const(c @ 128..=191) = *k else {
                return None;
            };
            Some(u32::from(c - 128))
        };
        match (inst.name()?, v.dst?, v.src.as_slice()) {
            ("v_writelane_b32", Operand::Vector { reg, .. }, [Operand::Scalar { code, .. }, k])
                if *code < 105 =>
            {
                Some((true, reg, *code, slot(k)?))
            }
            ("v_readlane_b32", Operand::Scalar { code, .. }, [Operand::Vector { reg, .. }, k])
                if code < 105 =>
            {
                Some((false, *reg, code, slot(k)?))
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
    // Before substitution all scalar codes fit in a single 128-bit mask.
    let mut used = 0u128;
    let mut ordinary = [false; 256];
    let mut accesses = Vec::with_capacity(list.len());
    let mut parks = Vec::with_capacity(list.len());
    for inst in list.iter() {
        let Some(name) = inst.name() else {
            return Vec::new();
        };
        let fields = inst.fields(wave64);
        let park = parked(inst, &fields);
        let Ok(io) = effects(inst, &fields, name, lanes, vgprs) else {
            return Vec::new();
        };
        let mut scan = |regs: &[Reg], relative_read: bool| {
            let mut mask = 0u128;
            for &r in regs {
                match r {
                    Reg::S(c) => mask |= 1u128 << c,
                    Reg::V(v) if !relative_read && park.is_none_or(|p| p.1 != v) => {
                        ordinary[usize::from(v)] = true;
                    }
                    _ => {}
                }
            }
            used |= mask;
            mask
        };
        // The conservative M0 source range can overlap a spill store.
        // Relative writes count as ordinary uses.
        accesses.push(io.map_or((0, 0), |(r, w)| {
            (scan(&r, name == "v_movrels_b32"), scan(&w, false))
        }));
        parks.push(park);
    }
    let mut slots = Vec::new();
    for park in &mut parks {
        if let Some((_, v, _, k)) = *park {
            if ordinary[usize::from(v)] {
                *park = None;
            } else {
                slots.push((v, k));
            }
        }
    }
    if slots.is_empty() {
        return Vec::new();
    }
    slots.sort_unstable();
    slots.dedup();

    // Saving late or restoring early cannot cross a block boundary or
    // invalidate a use of either half. A restore can pass another restore
    // from the same slots, provided it targets unrelated registers.
    let partner = |i: usize| {
        let (save, v, low, k) = parks[i]?;
        let high = low + 1;
        let expected = (save, v, high, k + 1);
        for j in i + 1..parks.len() {
            if leaders.binary_search(&list[j].offset).is_ok() {
                break;
            }
            if parks[j] == Some(expected) {
                return Some(j);
            }
            let (reads, writes) = accesses[j];
            let conflicts = parks[j].is_some_and(|(store, r, _, lane)| {
                (save || store) && r == v && (k..=k + 1).contains(&lane)
            });
            if conflicts || writes & (3 << low) != 0 || (!save && reads & (1 << high) != 0) {
                break;
            }
        }
        None
    };
    let mut pairs = Vec::new();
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
    // Reserve adjacent codes before placing individual dwords. Slot order
    // fixes the allocation order independently of instruction scheduling.
    let past = usize::from(PARKED);
    let mut free = [false; 256];
    for c in (0..105).chain(108..124) {
        free[c] = used & (1 << c) == 0;
    }
    free[past..255].fill(true);
    let mut codes = vec![None; slots.len()];
    for &(reg, lane) in &pairs {
        let at = (108..123)
            .chain((0..104).rev())
            .chain(past..254)
            .find(|&c| free[c] && free[c + 1]);
        let Some(c) = at else { return Vec::new() };
        let Ok(pos) = slots.binary_search(&(reg, lane)) else {
            return Vec::new();
        };
        free[c..=c + 1].fill(false);
        codes[pos] = Some(c as u8);
        codes[pos + 1] = Some((c + 1) as u8);
    }
    for code in codes.iter_mut().filter(|c| c.is_none()) {
        let Some(c) = (108..=123)
            .chain((0..105).rev())
            .chain(past..255)
            .find(|&c| free[c])
        else {
            return Vec::new();
        };
        *code = Some(c as u8);
        free[c] = false;
    }
    let code_of = |reg, lane| {
        slots
            .binary_search(&(reg, lane))
            .ok()
            .and_then(|i| codes[i])
    };
    let put = |ops: &mut [Instruction], i: usize, encoding, opcode, word| {
        let op = &mut ops[i];
        op.encoding = encoding;
        op.opcode = opcode;
        op.words.clear();
        op.words.push(word);
    };
    // Codes beyond the ISA's range are patched back into the decoded fields.
    let field = |code: u8| u32::from(if code >= PARKED { 0 } else { code });
    let mov = |wide: bool, dst: u8, src: u8| {
        0xBE80_0000 | field(dst) << 16 | (3 + u32::from(wide)) << 8 | field(src)
    };
    const NOP: u32 = 0xBF80_0000;
    let mut edits = Vec::new();
    for (i, &park) in parks.iter().enumerate() {
        let Some((save, reg, code, lane)) = park else {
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
            let (dst, src) = if save { (slot, code) } else { (code, slot) };
            let pair = Some((true, dst, src));
            edits.push((i, if save { None } else { pair }));
            edits.push((j, if save { pair } else { None }));
        } else if lane != 0 && is_pair_start(reg, lane - 1) {
            continue;
        } else {
            let (dst, src) = if save { (slot, code) } else { (code, slot) };
            edits.push((i, Some((false, dst, src))));
        }
    }
    // No instruction changes until every slot and pairing has been validated.
    edits.sort_unstable_by_key(|e| e.0);
    let mut moves = Vec::with_capacity(edits.len());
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
    moves
}

/// Number definitions in traversal order, reserving a value even for joins
/// that will later collapse. Resolve incoming edges after all backedges exist.
fn rename(mut blocks: Vec<Block>, wave64: bool, vgprs: u16) -> Program {
    let order = reverse_postorder(&blocks);
    let live = liveness(&blocks, &order);
    let mut inputs = Vec::new();
    let mut exits: Vec<Vec<(Reg, Value)>> = vec![Vec::new(); blocks.len()];
    let mut names = [NONE; REGS];
    let mut count = 0;
    let mut define = || {
        let id = Value(count);
        count += 1;
        id
    };
    for b in order {
        let block = &mut blocks[b];
        match block.preds.as_slice() {
            [parent] => {
                // Live-in is a subset of the parent's live-out. Copy the
                // sparse snapshot directly, including any sibling's inputs.
                for &(reg, value) in &exits[*parent] {
                    names[index(reg)] = value;
                }
            }
            preds => {
                for reg in live[b].incoming.members() {
                    let value = define();
                    names[index(reg)] = value;
                    if preds.is_empty() {
                        inputs.push((reg, value));
                    } else {
                        block.phis.push(Phi {
                            reg,
                            value,
                            args: Vec::with_capacity(preds.len()),
                        });
                    }
                }
            }
        }
        for inst in &mut block.insts {
            for (reg, use_id) in &mut inst.reads {
                *use_id = names[index(*reg)];
                debug_assert_ne!(*use_id, NONE, "{reg:?} read at {:#x}", inst.machine.offset);
            }
            for (reg, def_id) in &mut inst.writes {
                *def_id = define();
                names[index(*reg)] = *def_id;
            }
        }
        exits[b] = live[b]
            .outgoing
            .members()
            .map(|r| (r, names[index(r)]))
            .collect();
    }
    for block in &mut blocks {
        if block.phis.is_empty() {
            continue;
        }
        // Both lists are in register order. Walk each predecessor once,
        // retaining duplicate edges in their original order.
        for &pred in &block.preds {
            let mut values = exits[pred].iter();
            for phi in &mut block.phis {
                let arg = values.find(|v| v.0 == phi.reg).map_or(NONE, |v| v.1);
                debug_assert_ne!(arg, NONE, "{phi:?}");
                phi.args.push(arg);
            }
        }
    }
    remove_trivial_phis(&mut blocks, count);
    Program {
        blocks,
        inputs,
        wave64,
        vgprs,
        ray_sites: None,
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
    let mut out = rename(cfg, program.wave64, program.vgprs);
    out.ray_sites = program.ray_sites.clone();
    Ok(out)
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
    // Edges and SSA are rebuilt below. Copy just the instructions and exits,
    // leaving room for one additional block per threaded edge.
    let mut blocks = Vec::with_capacity(p.blocks.len() + edges.len());
    blocks.extend(p.blocks.iter().map(|block| Block {
        offset: block.offset,
        preds: Vec::new(),
        phis: Vec::new(),
        insts: block.insts.clone(),
        exit: block.exit,
    }));
    for &(pred, join, dest) in edges {
        let target = blocks.len();
        let mut duplicate = blocks[join].clone();
        duplicate.exit = Exit::Jump(dest);
        let exit = &mut blocks[pred].exit;
        match exit {
            Exit::Jump(_) => *exit = Exit::Jump(target),
            Exit::Branch { .. } => redirect(exit, |s| if s == join { target } else { s }),
            _ => unreachable!("threading an incoming edge"),
        }
        blocks.push(duplicate);
    }
    for from in 0..blocks.len() {
        link_exit(&mut blocks, from);
    }
    split_irreducible(&mut blocks)?;
    let mut out = rename(blocks, p.wave64, p.vgprs);
    out.ray_sites = p.ray_sites.clone();
    Ok(out)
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
        let mut candidate_ir = rename(cfg, p.wave64, p.vgprs);
        candidate_ir.ray_sites = p.ray_sites.clone();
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

/// Let every lane execute a region skipped only by an empty EXEC. A
/// fallthrough path must rejoin the taken arm without exposing different
/// scalar state. Keep a skip if later code observes a scalar or SCC that the body
/// changes and the join merges with the value from before; EXEC aside
/// (empty on both paths). Preserved sentinel instructions ([`left`]) allow
/// lowering to guard empty waves through the skipped body. Returns `None` if
/// no branch is stripped.
///
/// In deep mode, trace parked scalars through moves and ignore dead
/// scalar results when comparing the values at a join.
pub(crate) fn without_skips(p: &Program, deep: bool) -> Option<Program> {
    let n = p.blocks.len();
    let ends = |b: usize| {
        p.blocks[b].exit == Exit::End
            && p.blocks[b]
                .insts
                .iter()
                .all(|i| matches!(i.fields, crate::gfx10::Fields::Sopp { .. }))
    };
    let mut copy = std::collections::HashMap::new();
    let mut live = std::collections::HashSet::new();
    if deep {
        for inst in p.blocks.iter().flat_map(|b| &b.insts) {
            if matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst.reads.len() == inst.writes.len()
                && inst
                    .reads
                    .iter()
                    .chain(&inst.writes)
                    .all(|r| matches!(r.0, Reg::S(_)))
            {
                for (dst, src) in inst.writes.iter().zip(&inst.reads) {
                    copy.insert(dst.1, src.1);
                }
            }
        }
        // Pure scalar instructions only demand their inputs when at least
        // one result is observed. Walk backwards to settle chains in one pass.
        let pure = |i: &Inst| {
            matches!(i.fields, Fields::Sop { .. })
                && ![
                    "s_setpc",
                    "s_swappc",
                    "s_call",
                    "s_rfe",
                    "s_movrel",
                    "s_subvector",
                ]
                .iter()
                .any(|prefix| i.name().starts_with(prefix))
        };
        loop {
            let initial = live.len();
            for block in p.blocks.iter().rev() {
                for inst in block.insts.iter().rev() {
                    if !pure(inst) || inst.writes.iter().any(|w| live.contains(&w.1)) {
                        live.extend(inst.reads.iter().map(|r| r.1));
                    }
                }
                for phi in &block.phis {
                    if live.contains(&phi.value) {
                        live.extend(phi.args.iter().copied());
                    }
                }
            }
            if live.len() == initial {
                break;
            }
        }
    }
    let root = |mut value| {
        while deep && let Some(&src) = copy.get(&value) {
            value = src;
        }
        value
    };
    // Preserve `s_cbranch_execz` skips whose skipped region can hang under an empty EXEC
    // mask (either via a deterministic empty-wave cycle or a loop reading per-lane values
    // via `v_readfirstlane`/`v_readlane`), avoiding GPU watchdog aborts on tiled water
    // volumetric shaders.
    let skipped = |b: usize, target: usize, first: usize| -> Option<Vec<bool>> {
        let mut inside = vec![false; n];
        let mut pending = vec![first];
        while let Some(node) = pending.pop() {
            if node == target || inside[node] {
                continue;
            }
            let edges = p.blocks[node].exit.successors();
            if node == b || edges.is_empty() {
                return None;
            }
            inside[node] = true;
            pending.extend(edges);
        }
        if p.blocks
            .iter()
            .enumerate()
            .any(|(x, block)| inside[x] && block.preds.iter().any(|&q| q != b && !inside[q]))
        {
            return None;
        }
        let join = &p.blocks[target];
        for phi in &join.phis {
            if matches!(phi.reg, Reg::V(_) | Reg::S(EXEC | 127))
                || (deep && !live.contains(&phi.value))
            {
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
            if within.into_iter().any(|arg| !before.contains(&arg)) {
                return None;
            }
        }
        if !deep && !join.preds.iter().all(|&pred| pred == b || inside[pred]) {
            return None;
        }
        let analyzer = EmptyWaveLoopAnalyzer {
            prog: p,
            branch_blk: b,
            join_blk: target,
            fallthrough_blk: first,
            region_mask: &inside,
        };
        (!analyzer.can_hang_empty_wave()).then_some(inside)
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
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct RegSet([u64; REGS.div_ceil(64)]);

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

impl RegSet {
    fn insert(&mut self, reg: Reg) -> bool {
        let i = index(reg);
        let word = &mut self.0[i / 64];
        let bit = 1 << (i % 64);
        let fresh = *word & bit == 0;
        *word |= bit;
        fresh
    }

    fn remove(&mut self, reg: Reg) {
        let i = index(reg);
        self.0[i / 64] &= !(1 << (i % 64));
    }

    /// Iterate only populated bits, in scalar, SCC, vector order.
    fn members(&self) -> impl Iterator<Item = Reg> + '_ {
        self.0.iter().enumerate().flat_map(|(word, &bits)| {
            let mut rest = bits;
            std::iter::from_fn(move || {
                if rest == 0 {
                    return None;
                }
                let bit = rest.trailing_zeros() as usize;
                rest &= rest - 1;
                Some(reg_at(64 * word + bit))
            })
        })
    }
}

pub(crate) fn reverse_postorder(blocks: &[Block]) -> Vec<usize> {
    // Suspend each successor iterator while visiting its child. Marking both
    // arms up front would change the order when one arm reaches the other.
    let mut seen = vec![false; blocks.len()];
    let mut result = Vec::with_capacity(blocks.len());
    let mut stack = vec![(0, blocks[0].exit.successors())];
    seen[0] = true;
    while let Some((b, edges)) = stack.last_mut() {
        if let Some(child) = edges.find(|&s| !seen[s]) {
            seen[child] = true;
            stack.push((child, blocks[child].exit.successors()));
        } else {
            result.push(*b);
            stack.pop();
        }
    }
    result.reverse();
    result
}

fn link_exit(blocks: &mut [Block], from: usize) {
    // A taken edge and fallthrough can contribute two arguments to one phi.
    for to in blocks[from].exit.successors() {
        blocks[to].preds.push(from);
    }
}

fn link(blocks: &mut [Block]) {
    for block in &mut *blocks {
        block.preds.clear();
    }
    for from in 0..blocks.len() {
        link_exit(blocks, from);
    }
}

/// The first backward edge in traversal order that bypasses a loop header.
pub(crate) fn irreducible_edge(
    blocks: &[Block],
    order: &[usize],
    index: &[usize],
) -> Option<(usize, usize)> {
    let mut tree = None;
    order.iter().find_map(|&from| {
        let to = blocks[from].exit.successors().find(|&to| {
            if index[from] <= index[to] {
                return false;
            }
            let parents = tree.get_or_insert_with(|| idoms(blocks, order, index));
            let mut ancestor = parents[from];
            while index[ancestor] > index[to] {
                ancestor = parents[ancestor];
            }
            ancestor != to
        })?;
        Some((from, to))
    })
}

/// Immediate dominators in the reachable subgraph. The root points to
/// itself, and blocks outside the traversal keep the sentinel.
pub(crate) fn idoms(blocks: &[Block], order: &[usize], index: &[usize]) -> Vec<usize> {
    let mut parent = vec![usize::MAX; blocks.len()];
    let Some((&root, rest)) = order.split_first() else {
        return parent;
    };
    parent[root] = root;
    loop {
        let mut stable = true;
        for &node in rest {
            // Intersect the known paths to the root, always moving the
            // later endpoint upwards. Backedges participate on later passes.
            let common = blocks[node]
                .preds
                .iter()
                .copied()
                .filter(|&p| parent[p] != usize::MAX)
                .reduce(|mut left, mut right| {
                    while left != right {
                        if index[left] < index[right] {
                            right = parent[right];
                        } else {
                            left = parent[left];
                        }
                    }
                    left
                })
                .unwrap_or(usize::MAX);
            stable &= parent[node] == common;
            parent[node] = common;
        }
        if stable {
            return parent;
        }
    }
}

fn redirect(exit: &mut Exit, map: impl Fn(usize) -> usize) {
    match exit {
        Exit::Jump(to) => *to = map(*to),
        Exit::Branch { taken, not_taken } => {
            *taken = map(*taken);
            *not_taken = map(*not_taken);
        }
        Exit::End | Exit::Indirect => {}
    }
}

/// Keep the earliest loop entry. Peel the paths from the second entry
/// up to the header, then recompute dominance on the enlarged graph.
fn split_irreducible(blocks: &mut Vec<Block>) -> Result<(), ShaderError> {
    let limit = blocks.len() * 4 + 64;
    loop {
        let order = reverse_postorder(blocks);
        let mut rank = vec![usize::MAX; blocks.len()];
        for (position, &node) in order.iter().enumerate() {
            rank[node] = position;
        }
        let Some((from, _)) = irreducible_edge(blocks, &order, &rank) else {
            return Ok(());
        };
        let failure = ShaderError::Unsupported {
            offset: blocks[from].offset,
            what: "irreducible control flow",
        };
        if blocks.len() >= limit {
            return Err(failure);
        }
        let (region, mut entries) =
            multi_entry_loop(blocks, &vec![true; blocks.len()]).ok_or(failure)?;
        entries.select_nth_unstable_by_key(1, |&b| (rank[b], b));
        let header = entries[0];
        let entry = entries[1];

        // Append on first visit in LIFO order. Resolve edges in a second
        // pass so cycles and shared tails point to the same new blocks.
        let start = blocks.len();
        let mut copies = vec![None; start];
        let mut pending = vec![entry];
        while let Some(b) = pending.pop() {
            if copies[b].is_some() {
                continue;
            }
            let src = &blocks[b];
            pending.extend(src.exit.successors().filter(|&s| s != header && region[s]));
            copies[b] = Some(blocks.len());
            blocks.push(Block {
                offset: src.offset,
                insts: src.insts.clone(),
                phis: src.phis.clone(),
                preds: Vec::new(),
                exit: src.exit,
            });
        }
        for block in &mut blocks[start..] {
            redirect(&mut block.exit, |s| copies[s].unwrap_or(s));
        }
        for pred in std::mem::take(&mut blocks[entry].preds) {
            if !region[pred] {
                redirect(
                    &mut blocks[pred].exit,
                    |s| if s == entry { start } else { s },
                );
            }
        }
        link(blocks);
    }
}

/// Choose the first cyclic component in block order. Descend through a
/// single entry by excluding its header from the next search.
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

    let mut remaining = inside.to_vec();
    for seed in 0..blocks.len() {
        if !remaining[seed] {
            continue;
        }
        let mut region = reach(seed, true);
        if !region[seed] {
            continue;
        }
        let reverse = reach(seed, false);
        for (b, member) in region.iter_mut().enumerate() {
            *member &= reverse[b];
            remaining[b] &= !*member;
        }
        let mut entries = Vec::new();
        for (b, block) in blocks.iter().enumerate() {
            if region[b] && block.preds.iter().any(|&p| !region[p]) {
                entries.push(b);
            }
        }
        if entries.len() > 1 {
            return Some((region, entries));
        }
        if let Some(&header) = entries.first() {
            region[header] = false;
            if let Some(nested) = multi_entry_loop(blocks, &region) {
                return Some(nested);
            }
        }
    }
    None
}

#[derive(Clone, Default)]
struct Live {
    incoming: RegSet,
    outgoing: RegSet,
}

fn liveness(blocks: &[Block], order: &[usize]) -> Vec<Live> {
    let mut live = vec![Live::default(); blocks.len()];
    let mut killed = vec![RegSet::default(); blocks.len()];
    // Seed live-in with uses that precede a local definition. Each step
    // backwards kills writes before generating the same instruction's reads.
    for &b in order {
        for inst in blocks[b].insts.iter().rev() {
            for &(reg, _) in &inst.writes {
                killed[b].insert(reg);
                live[b].incoming.remove(reg);
            }
            for &(reg, _) in &inst.reads {
                live[b].incoming.insert(reg);
            }
        }
    }

    // Propagate new bits only. Blocks outside the traversal stay excluded.
    let mut pending = order.to_vec();
    // Unreachable predecessors never leave the queued state.
    let mut queued = vec![true; blocks.len()];
    while let Some(b) = pending.pop() {
        queued[b] = false;
        let needed = live[b].incoming;
        for &pred in &blocks[b].preds {
            let state = &mut live[pred];
            let mut changed = false;
            for (w, bits) in needed.0.iter().enumerate() {
                let new = bits & !state.outgoing.0[w];
                state.outgoing.0[w] |= new;
                let through = new & !killed[pred].0[w] & !state.incoming.0[w];
                state.incoming.0[w] |= through;
                changed |= through != 0;
            }
            if changed && !queued[pred] {
                queued[pred] = true;
                pending.push(pred);
            }
        }
    }
    live
}

/// Follow eliminated definitions and shorten their chains in place.
fn canonical(aliases: &mut [Value], mut v: Value) -> Value {
    while aliases[v.0 as usize] != v {
        let parent = aliases[v.0 as usize];
        aliases[v.0 as usize] = aliases[parent.0 as usize];
        v = aliases[v.0 as usize];
    }
    v
}

fn remove_trivial_phis(blocks: &mut [Block], values: u32) {
    if blocks.iter().all(|b| b.phis.is_empty()) {
        return;
    }
    let mut aliases: Vec<_> = (0..values).map(Value).collect();
    let mut eliminated = false;
    loop {
        let mut changed = false;
        for block in &mut *blocks {
            block.phis.retain(|phi| {
                let mut sources = phi
                    .args
                    .iter()
                    .map(|&a| canonical(&mut aliases, a))
                    .filter(|&a| a != phi.value);
                let Some(first) = sources.next() else {
                    return true;
                };
                if sources.any(|a| a != first) {
                    return true;
                }
                aliases[phi.value.0 as usize] = first;
                changed = true;
                false
            });
        }
        if !changed {
            break;
        }
        eliminated = true;
    }
    if eliminated {
        for block in blocks {
            let args = block.phis.iter_mut().flat_map(|phi| &mut phi.args);
            let reads = block
                .insts
                .iter_mut()
                .flat_map(|i| i.reads.iter_mut().map(|r| &mut r.1));
            for usage in args.chain(reads) {
                *usage = canonical(&mut aliases, *usage);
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
        return synth.operand_reads_in(p.ray_sites.as_deref(), lane_words);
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

/// Collect register dwords in operand order. All ranges are checked before
/// expansion, including explicit destinations that alias implicit operands.
struct RegisterList {
    regs: Vec<Reg>,
    offset: usize,
    lanes: u8,
    vgprs: u16,
}

impl RegisterList {
    fn mask(&mut self, base: u8) {
        self.regs.extend((base..base + self.lanes).map(Reg::S));
    }

    fn add(&mut self, op: &Operand) -> Result<(), ShaderError> {
        let (base, width, limit, vector) = match *op {
            Operand::Vector { reg, dwords } => (reg, dwords, 256, true),
            Operand::Scalar { code, dwords } if code != gfx10::NULL => {
                let end = if code < PARKED {
                    u16::from(PARKED)
                } else {
                    256
                };
                (code, dwords, end, false)
            }
            _ => {
                match op {
                    Operand::Const(251) => self.mask(VCC),
                    Operand::Const(252) => self.mask(EXEC),
                    Operand::Const(253) => self.regs.push(Reg::Scc),
                    Operand::Const(254) => self.regs.push(Reg::S(M0)),
                    _ => {}
                }
                return Ok(());
            }
        };
        if u16::from(base) + u16::from(width) > limit {
            return Err(ShaderError::Isa {
                offset: self.offset,
                reason: "register range out of bounds",
            });
        }
        let range = (0..width).map(|i| base + i);
        if vector {
            self.regs.extend(range.map(Reg::V));
        } else {
            self.regs.extend(range.map(Reg::S));
        }
        Ok(())
    }

    fn append<'a>(
        &mut self,
        ops: impl IntoIterator<Item = &'a Operand>,
    ) -> Result<(), ShaderError> {
        ops.into_iter().try_for_each(|op| self.add(op))
    }

    fn valu(&mut self, op: &Operand, relative: bool) -> Result<(), ShaderError> {
        if !relative {
            return self.add(op);
        }
        if let Operand::Vector { reg, .. } = *op
            && u16::from(reg) < self.vgprs
        {
            self.regs
                .extend((u16::from(reg)..self.vgprs).map(|i| Reg::V(i as u8)));
            return Ok(());
        }
        Err(ShaderError::Isa {
            offset: self.offset,
            reason: "relative VGPR base outside the program's VGPRs",
        })
    }
}

/// Buffers and images use the same data operand for the argument and
/// (with GLC) the old value. Compare-and-swap takes two values and returns one.
fn atomic(
    data: &Operand,
    name: &str,
    glc: bool,
    reads: &mut RegisterList,
    writes: &mut RegisterList,
) -> Result<(), ShaderError> {
    reads.add(data)?;
    if glc {
        let mut result = *data;
        if name.contains("cmpswap")
            && let Operand::Vector { dwords, .. } = &mut result
        {
            *dwords /= 2;
        }
        writes.add(&result)?;
    }
    Ok(())
}

fn effects(
    inst: &Instruction,
    fields: &Fields,
    name: &'static str,
    lanes: u8,
    vgprs: u16,
) -> Result<Option<Effects>, ShaderError> {
    register_effects(inst, fields, name, lanes, vgprs, false)
}

fn register_effects(
    inst: &Instruction,
    fields: &Fields,
    name: &'static str,
    lanes: u8,
    vgprs: u16,
    keep_inactive: bool,
) -> Result<Option<Effects>, ShaderError> {
    if DROPPED.contains(&name) {
        return Ok(None);
    }
    let unsupported = || ShaderError::Unsupported {
        offset: inst.offset,
        what: name,
    };
    let list = || RegisterList {
        regs: Vec::new(),
        offset: inst.offset,
        lanes,
        vgprs,
    };
    let mut read = list();
    let mut write = list();
    let mut uses_m0 = false;
    match fields {
        Fields::Sop { dst, src, .. } => {
            if matches!(name, "s_call_b64" | "s_rfe_b64")
                || name.starts_with("s_movrel")
                || name.starts_with("s_subvector_loop")
            {
                return Err(unsupported());
            }
            read.append(src)?;
            write.append(dst)?;
            // Decode the implicit operands together. The operation follows
            // the scalar prefix, and an EXEC modifier overrides the ordinary
            // logical operation even for the andn1 and orn1 variants.
            let mut parts = name.split('_');
            let op = parts.nth(1).unwrap_or_default();
            use gfx10::Encoding::{Sop1, Sop2, Sopc, Sopk};
            match (inst.encoding, op) {
                (Sop1, _) if matches!(parts.next(), Some("saveexec" | "wrexec")) => {
                    read.mask(EXEC);
                    write.mask(EXEC);
                    write.regs.push(Reg::Scc);
                }
                (Sop1, "cmov") | (Sopk, "cmovk") => {
                    read.append(dst)?;
                    read.regs.push(Reg::Scc);
                }
                (Sop1, "bitset0" | "bitset1") | (Sopk, "mulk") => read.append(dst)?,
                (Sopk, "addk") => {
                    read.append(dst)?;
                    write.regs.push(Reg::Scc);
                }
                (Sop2, "cselect") => read.regs.push(Reg::Scc),
                (Sop2, "addc" | "subb") => {
                    read.regs.push(Reg::Scc);
                    write.regs.push(Reg::Scc);
                }
                (Sopc, _)
                | (Sopk, "cmpk")
                | (Sop1, "not" | "wqm" | "bcnt0" | "bcnt1" | "quadmask" | "abs")
                | (
                    Sop2,
                    "add" | "sub" | "min" | "max" | "absdiff" | "and" | "or" | "xor" | "andn2"
                    | "orn2" | "nand" | "nor" | "xnor" | "lshl" | "lshr" | "ashr" | "bfe" | "lshl1"
                    | "lshl2" | "lshl3" | "lshl4",
                ) => write.regs.push(Reg::Scc),
                _ => {}
            }
        }
        Fields::Sopp { .. } => match name {
            "s_sendmsg" | "s_sendmsghalt" => uses_m0 = true,
            "s_cbranch_execz" | "s_cbranch_execnz" => read.mask(EXEC),
            "s_cbranch_vccz" | "s_cbranch_vccnz" => read.mask(VCC),
            "s_cbranch_scc0" | "s_cbranch_scc1" => read.regs.push(Reg::Scc),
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
            base,
            data,
            soffset,
            ..
        } => {
            let data = || data.as_ref().ok_or_else(unsupported);
            match name {
                "s_gl1_inv" | "s_dcache_inv" | "s_dcache_wb" => {}
                "s_memtime" | "s_memrealtime" | "s_get_waveid_in_workgroup" => write.add(data()?)?,
                _ if name.contains("_load_") || name.contains("_store_") => {
                    read.append([base, soffset])?;
                    if name.contains("_load_") {
                        write.add(data()?)?;
                    } else {
                        read.add(data()?)?;
                    }
                }
                _ => return Err(unsupported()),
            }
        }
        Fields::Valu(v) => {
            let both = matches!(
                name,
                "v_swaprel_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32"
            );
            let src_rel = both || name == "v_movrels_b32";
            let dst_rel = both || name == "v_movreld_b32";
            uses_m0 = src_rel || dst_rel || name.starts_with("v_interp_");

            if let Some((first, rest)) = v.src.split_first() {
                read.valu(first, src_rel)?;
                read.append(rest)?;
            }
            if name.starts_with("v_cmpx") {
                write.mask(EXEC);
            } else if let Some(dst) = &v.dst {
                write.valu(dst, dst_rel)?;
            }
            write.append(&v.carry)?;
            match name {
                "v_swap_b32" | "v_swaprel_b32" => {
                    write.valu(&v.src[0], src_rel)?;
                    if let Some(dst) = &v.dst {
                        read.valu(dst, dst_rel)?;
                    }
                }
                "v_div_fmas_f32" | "v_div_fmas_f64" => read.mask(VCC),
                _ => {}
            }
        }
        Fields::Vintrp { dst, src, .. } => {
            read.add(src)?;
            write.add(dst)?;
            uses_m0 = true;
        }
        Fields::Ds {
            addr,
            data,
            dst,
            gds,
            ..
        } => {
            read.append(addr.iter().chain(data))?;
            write.append(dst)?;
            uses_m0 = *gds
                || matches!(name, "ds_ordered_count" | "ds_append" | "ds_consume")
                || name.contains("addtid")
                || name.starts_with("ds_gws");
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
            if *idxen || *offen {
                read.add(addr)?;
            }
            read.append([rsrc, soffset])?;
            // LDS addressing precedes store data in the operand list.
            if *lds {
                read.regs.push(Reg::S(M0));
            }
            if let Some(data) = data {
                match name {
                    n if n.contains("_load_") => {
                        if !lds {
                            write.add(data)?;
                        }
                    }
                    n if n.contains("_store_") => read.add(data)?,
                    n if n.contains("_atomic_") => {
                        atomic(data, name, cache.glc, &mut read, &mut write)?
                    }
                    _ => return Err(unsupported()),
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
            read.append(addr)?;
            read.add(rsrc)?;
            read.append(sampler)?;
            if name.contains("_store") {
                read.add(data)?;
            } else if name.contains("_atomic_") {
                atomic(data, name, cache.glc, &mut read, &mut write)?;
            } else {
                write.add(data)?;
            }
        }
        Fields::Flat {
            addr,
            data,
            saddr,
            dst,
            ..
        } => {
            read.append(addr.iter().chain(data).chain(saddr))?;
            write.append(dst)?;
        }
        Fields::Exp { src, .. } => read.append(src.iter().flatten())?,
    }
    if uses_m0 {
        read.regs.push(Reg::S(M0));
    }
    if !matches!(
        fields,
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
    ) {
        read.mask(EXEC);
    }
    // Inactive lanes retain the old contents of each vector destination.
    if keep_inactive {
        read.regs.extend(
            write
                .regs
                .iter()
                .copied()
                .filter(|r| matches!(r, Reg::V(_))),
        );
    }
    // Keep first-use order. Repeated destinations still define distinct values.
    let mut seen = RegSet::default();
    read.regs.retain(|&reg| seen.insert(reg));
    Ok(Some((read.regs, write.regs)))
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
                    *dst_zero = if EmptyExecFactSet::is_exec_reg(reg) {
                        narrows_exec
                    } else {
                        matches!(reg, Reg::S(_))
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
            stack.extend(nexts.into_iter().map(|succ| (false, succ)));
        }
        let detected = false;
        detected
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
