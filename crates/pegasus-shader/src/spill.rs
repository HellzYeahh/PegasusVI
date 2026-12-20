//! The spilled user-data table of a compute program.
//!
//! A compute program has as many user SGPRs as `COMPUTE_PGM_RSRC2` says. A
//! root signature that needs more dwords than that keeps none of its
//! parameters in registers: user-data dwords 0 and 1 then hold the 40-bit
//! address of a table in memory (`s0`, and `s1 & 0xff` as bits 32-39), and
//! the parameter the layout declares at user-data index N (16 or above) is
//! at byte `4 * (N - 16)` of that table. The code reads it with
//! `s_load_dword*` through that pointer. (Every compute program of the
//! console's ray-tracing structure builder, `XboxBvhBuilder.dll`, is of this
//! kind; measured there: 118 of 118 such loads land on a declared parameter.)
//!
//! [`user_data`] rewrites those loads away: each dword they read becomes the
//! entry value of the SGPR its user-data index names, as if the parameter
//! had arrived in a register. Resource tracking and lowering then treat a
//! spilled parameter like any other (the host binds user data by root slot
//! and dword, not by register).

use std::collections::{HashMap, HashSet};

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{self, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, StageIo};

/// The user-data index of the table's first dword.
const FIRST: u32 = 16;

/// [`ir::build`] of `native`'s code as the hardware runs it, with the loads
/// of a spilled user-data table rewritten ([`user_data`]).
pub fn build(native: &NativeProgram) -> Result<Program, ShaderError> {
    let _span = pegasus_tracy::zone!("pegasus::shader::spill_ir_build");
    let mut p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    user_data(&mut p, native);
    Ok(p)
}

// Retain the actual dword ranges, including holes and overlapping entries.
// Testing for a spill in the lowering hot path needs no allocation.
fn spilled(native: &NativeProgram) -> Option<impl Clone + Iterator<Item = (u32, u32)> + '_> {
    let (HwStage::Cs, StageIo::Cs(cs)) = (native.stage, &native.io) else {
        return None;
    };
    let registers = cs.user_sgprs();
    if registers < 2 || u32::from(registers) > FIRST {
        return None;
    }
    let ranges = native
        .layout
        .iter()
        .filter(move |e| e.sgprs != 0 && e.user_data >= registers)
        .map(|e| (u32::from(e.user_data), e.sgprs));
    (ranges.clone().map(|(base, _)| base).min() == Some(FIRST)).then_some(ranges)
}

/// Whether `native` reads its root parameters from a spilled user-data
/// table. (In the title exactly the compute programs of the
/// console's ray-tracing structure builder do.)
pub fn is_spilled(native: &NativeProgram) -> bool {
    spilled(native).is_some()
}

// A scalar copy preserves either half. Only the first mask of the raw
// upper dword produces the high half of the 40-bit pointer.
fn pointer_step(inst: &ir::Inst) -> Option<(Value, Value, bool)> {
    let Fields::Sop {
        dst: Some(Operand::Scalar { code: dst, .. }),
        src,
        ..
    } = &inst.fields
    else {
        return None;
    };
    let (source, mask) = match (inst.name(), &src[..]) {
        ("s_mov_b32", [s]) => (s, false),
        ("s_and_b32", [s, Operand::Literal(255)] | [Operand::Literal(255), s]) => (s, true),
        _ => return None,
    };
    let Operand::Scalar { code, .. } = *source else {
        return None;
    };
    if code == NULL {
        return None;
    }
    Some((inst.read(Reg::S(code))?, inst.write(Reg::S(*dst))?, mask))
}

/// Rewrites the loads of `native`'s spilled user-data table in `p`; returns
/// how many loads it replaced. Nothing changes unless the program is a
/// compute program whose layout has entries past its user SGPRs, the first
/// at index 16. A load is left alone (and resource tracking then refuses it
/// as before) when its offset is not a constant on a dword, or when a dword
/// it reads and the program uses is in no layout entry.
pub fn user_data(p: &mut Program, native: &NativeProgram) -> usize {
    let Some(spilled) = spilled(native) else {
        return 0;
    };
    let entry = |reg| p.inputs.iter().find(|i| i.0 == Reg::S(reg)).map(|i| i.1);
    let (Some(low), Some(high)) = (entry(0), entry(1)) else {
        return 0;
    };

    let mut uses: HashMap<Value, usize> = HashMap::new();
    let mut last = p.inputs.iter().map(|i| i.1).max().unwrap_or(Value(0));
    let mut steps = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            last = last.max(phi.value);
            for &arg in &phi.args {
                *uses.entry(arg).or_default() += 1;
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, value) in &inst.reads {
                *uses.entry(value).or_default() += 1;
            }
            for &(_, value) in &inst.writes {
                last = last.max(value);
            }
            if let Some(step) = pointer_step(inst) {
                steps.push(((b, i), step));
            }
        }
    }

    // Block order need not be definition order. Keep unresolved edges
    // for another pass without rescanning the rest of the shader.
    let mut lows = HashSet::from([low]);
    let mut raw = HashSet::from([high]);
    // No upper word is usable until a reachable mask establishes it.
    let mut highs: Option<HashSet<Value>> = None;
    let mut forming = Vec::new();
    let mut progress = true;
    while progress && !steps.is_empty() {
        progress = false;
        steps.retain(|&(site, (src, dst, mask))| {
            if raw.contains(&src) {
                if mask {
                    highs.get_or_insert_with(HashSet::new).insert(dst);
                } else {
                    raw.insert(dst);
                }
            } else if !mask && lows.contains(&src) {
                lows.insert(dst);
            } else if !mask && let Some(masked) = highs.as_mut().filter(|set| set.contains(&src)) {
                masked.insert(dst);
            } else {
                return true;
            }
            forming.push(site);
            progress = true;
            false
        });
    }

    let Some(highs) = highs else { return 0 };
    let mut replaced = HashMap::new();
    let mut gone = HashSet::new();
    // Stage only new inputs. Failed loads and exhausted SSA IDs leave
    // the original input order and allocation untouched.
    let mut added = Vec::new();
    let mut dwords = Vec::new();
    for (site, inst) in p.instruction_sites() {
        let Fields::Smem {
            data: Some(Operand::Scalar { code: first, .. }),
            base: Operand::Scalar { code: base, .. },
            offset,
            soffset,
            ..
        } = inst.fields
        else {
            continue;
        };
        if !inst.name().starts_with("s_load_dword")
            || !matches!(
                soffset,
                Operand::Scalar { code: NULL, .. } | Operand::Const(128)
            )
            || offset < 0
            || offset % 4 != 0
        {
            continue;
        }
        let Some(upper) = base.checked_add(1) else {
            continue;
        };
        let Some((lo, hi)) = inst.read(Reg::S(base)).zip(inst.read(Reg::S(upper))) else {
            continue;
        };
        if !lows.contains(&lo) || !highs.contains(&hi) {
            continue;
        }
        // Validate the whole load before allocating any entry values.
        // An unused lane may be padding, even beyond the last SGPR.
        dwords.clear();
        let start = FIRST + offset as u32 / 4;
        let valid = inst.writes.iter().all(|&(reg, value)| {
            let Reg::S(code) = reg else { return false };
            let Some(lane) = code.checked_sub(first) else {
                return false;
            };
            let index = start + u32::from(lane);
            if !spilled.clone().any(|(at, n)| index >= at && index - at < n) {
                return !uses.contains_key(&value);
            }
            if index > 105 {
                return false;
            }
            dwords.push((Reg::S(index as u8), value));
            true
        });
        if !valid {
            continue;
        }
        for &(reg, value) in &dwords {
            let input = match p.inputs.iter().chain(&added).find(|e| e.0 == reg) {
                Some(&(_, id)) => id,
                None => {
                    let Some(next) = last.0.checked_add(1) else {
                        return 0;
                    };
                    last = Value(next);
                    added.push((reg, last));
                    last
                }
            };
            replaced.insert(value, input);
        }
        gone.insert(site);
    }
    let loads = gone.len();
    if loads == 0 {
        return 0;
    }

    // Replacement values are never pointer halves. Subtract the removed
    // reads in reverse dependency order. Keep a mask if its SCC is live.
    let discard = |(b, i): (usize, usize), uses: &mut HashMap<Value, usize>| {
        for &(_, read) in &p.blocks[b].insts[i].reads {
            if let Some(n) = uses.get_mut(&read) {
                *n -= 1;
                if *n == 0 {
                    uses.remove(&read);
                }
            }
        }
    };
    for &site in &gone {
        discard(site, &mut uses);
    }
    for (b, i) in forming.into_iter().rev() {
        if p.blocks[b].insts[i]
            .writes
            .iter()
            .all(|w| !uses.contains_key(&w.1))
        {
            gone.insert((b, i));
            discard((b, i), &mut uses);
        }
    }

    p.inputs
        .retain(|&(reg, v)| !matches!(reg, Reg::S(0 | 1)) || uses.contains_key(&v));
    p.inputs.extend(added);
    let rename = |v: &mut Value| {
        if let Some(&new) = replaced.get(v) {
            *v = new;
        }
    };
    for (b, block) in p.blocks.iter_mut().enumerate() {
        block
            .phis
            .iter_mut()
            .flat_map(|phi| &mut phi.args)
            .for_each(rename);
        let mut index = 0;
        block.insts.retain_mut(|inst| {
            let site = (b, index);
            index += 1;
            if gone.contains(&site) {
                return false;
            }
            for (_, v) in &mut inst.reads {
                rename(v);
            }
            true
        });
    }
    loads
}

#[test]
fn partial_spill_load_is_atomic() {
    use crate::native::{ComputeIo, RootParam, RootType};
    // Copy the low half, mask the high half, load s[4:5], consume s5.
    let code = [
        0xbe82_0300u32,
        0x8703_ff01,
        255,
        0xf404_0101,
        0xfa00_0000,
        0xbe86_0305,
        0xbf81_0000,
    ];
    let mut native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 16,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 4,
            threads: [1; 3],
        }),
        code: code.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let mut p = ir::build(&native.code, false, 8).unwrap();
    let original = p.clone();
    assert_eq!(user_data(&mut p, &native), 0);
    assert_eq!(p, original);
    native.layout[0].sgprs = 2;
    assert_eq!(user_data(&mut p, &native), 1);
    let value = p.inputs.iter().find(|i| i.0 == Reg::S(17)).unwrap().1;
    assert_eq!(p.blocks[0].insts[0].read(Reg::S(5)), Some(value));
    assert!(!p.inputs.iter().any(|i| matches!(i.0, Reg::S(0 | 1))));

    let mut exhausted = original.clone();
    exhausted.inputs.push((Reg::V(7), Value(u32::MAX - 1)));
    let before = exhausted.clone();
    assert_eq!(user_data(&mut exhausted, &native), 0);
    assert_eq!(exhausted, before);
    // The range end need not be representable in a u32.
    native.layout[0].sgprs = u32::MAX;
    let mut wide = original;
    assert_eq!(user_data(&mut wide, &native), 1);
    assert_eq!(wide, p);
}
