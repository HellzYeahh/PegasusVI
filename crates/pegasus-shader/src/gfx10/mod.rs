//! GFX10 machine code: instruction boundaries, encodings and opcodes.
//!
//! Instructions are found by following control flow from offset 0, not by a
//! linear sweep: compilers place data (constant tables) in the code region
//! after the end of the program. [`Instruction::fields`] decodes the operand
//! fields and [`Instruction::text`] prints them in AMD's SP3 syntax.
//!
//! Encodings by the top bits of the first dword:
//!
//! ```text
//! 0xxxxxxx  VOP2; 0111111 VOP1; 0111110 VOPC
//! 10        SOP2; 1011 SOPK; 101111101 SOP1; 101111110 SOPC; 101111111 SOPP
//! 110010 VINTRP  110011 VOP3P  110101 VOP3  110110 DS  110111 FLAT/GLOBAL/SCRATCH
//! 111000 MUBUF   111010 MTBUF  111100 MIMG  111101 SMEM  111110 EXP
//! ```

mod fields;
mod opcodes;
mod sp3;

pub use fields::{Cache, Dpp, Fields, NULL, Operand, Sdwa, Valu};

use std::num::NonZeroU32;

use crate::ShaderError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Encoding {
    Sop2,
    Sopk,
    Sop1,
    Sopc,
    Sopp,
    Smem,
    Vop2,
    Vop1,
    Vopc,
    Vop3,
    Vop3p,
    Vintrp,
    Ds,
    Mubuf,
    Mtbuf,
    Mimg,
    Exp,
    Flat,
    Global,
    Scratch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instruction {
    /// Byte offset in the program.
    pub offset: usize,
    pub encoding: Encoding,
    pub opcode: u16,
    /// Every dword of the instruction, including literals and extra dwords.
    pub words: Vec<u32>,
}

impl Instruction {
    /// AMD's name for the opcode, if it is in our table.
    pub fn name(&self) -> Option<&'static str> {
        name(self.encoding, self.opcode)
    }
}

/// Dense dword-indexed map of already-decoded instructions during CFG traversal.
struct DisasmIndex {
    /// 1-based index into `decoded` for each 4-byte code slot (`None` if unvisited).
    by_dword: Vec<Option<NonZeroU32>>,
    decoded: Vec<Instruction>,
}

impl DisasmIndex {
    fn new(code_bytes: usize) -> Self {
        let dword_count = code_bytes / 4;
        Self {
            by_dword: vec![None; dword_count],
            decoded: Vec::with_capacity((dword_count / 2).min(4096)),
        }
    }

    #[inline]
    fn visited(&self, byte_off: usize) -> bool {
        self.by_dword.get(byte_off / 4).copied().flatten().is_some()
    }

    #[inline]
    fn record(&mut self, byte_off: usize, inst: Instruction) {
        let idx =
            NonZeroU32::new((self.decoded.len() + 1) as u32).expect("instruction count fits u32");
        self.by_dword[byte_off / 4] = Some(idx);
        self.decoded.push(inst);
    }

    fn nearest_before(&self, byte_off: usize) -> Option<&Instruction> {
        let upper = byte_off.div_ceil(4).min(self.by_dword.len());
        self.by_dword[..upper]
            .iter()
            .rev()
            .find_map(|slot| slot.map(|nz| &self.decoded[nz.get() as usize - 1]))
    }

    fn finish(mut self) -> Result<Vec<Instruction>, ShaderError> {
        self.decoded
            .sort_unstable_by(|a, b| a.offset.cmp(&b.offset));
        if let Some(w) = self
            .decoded
            .windows(2)
            .find(|w| w[0].offset + 4 * w[0].words.len() > w[1].offset)
        {
            return Err(isa(w[1].offset, "a branch lands inside an instruction"));
        }
        Ok(self.decoded)
    }
}

/// Decodes every instruction reachable from offset 0, sorted by offset.
pub fn decode(code: &[u8]) -> Result<Vec<Instruction>, ShaderError> {
    if !code.len().is_multiple_of(4) {
        return Err(isa(code.len(), "code size is not a multiple of 4"));
    }
    let mut index = DisasmIndex::new(code.len());
    let mut pending = vec![0usize];
    while let Some(mut offset) = pending.pop() {
        while offset >= code.len() || !index.visited(offset) {
            let inst = instruction(code, offset)?;
            let next = offset + 4 * inst.words.len();
            let flow = control(&inst, code.len(), |at| index.nearest_before(at))?;
            index.record(offset, inst);
            match flow {
                Flow::Next => offset = next,
                Flow::Stop => break,
                Flow::Jump(target) => offset = target,
                Flow::Branch(target) => {
                    pending.push(target);
                    offset = next;
                }
            }
        }
    }
    index.finish()
}

/// Where execution goes after an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flow {
    Next,
    /// End of the program, or an indirect jump that is not a far jump.
    Stop,
    Jump(usize),
    /// Conditional: to the target or the next instruction.
    Branch(usize),
}

/// Control flow after `inst`, resolving far jumps. `before(at)` returns the
/// decoded instruction with the highest offset below `at`, if any.
pub(crate) fn control<'a>(
    inst: &Instruction,
    len: usize,
    before: impl Fn(usize) -> Option<&'a Instruction>,
) -> Result<Flow, ShaderError> {
    Ok(match flow(inst, inst.offset + 4 * inst.words.len(), len)? {
        Flow::Stop if inst.name() == Some("s_setpc_b64") => {
            far_jump(before, inst, len)?.map_or(Flow::Stop, Flow::Jump)
        }
        flow => flow,
    })
}

fn flow(inst: &Instruction, next: usize, len: usize) -> Result<Flow, ShaderError> {
    let target = || {
        let delta = 4 * i64::from(inst.words[0] as u16 as i16);
        usize::try_from(next as i64 + delta)
            .ok()
            .filter(|&t| t < len)
            .ok_or(isa(inst.offset, "branch target outside the code"))
    };
    Ok(match (inst.encoding, inst.name().unwrap_or("")) {
        (
            Encoding::Sopp,
            "s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done" | "s_code_end",
        ) => Flow::Stop,
        (Encoding::Sopp, "s_branch") => Flow::Jump(target()?),
        (Encoding::Sopp, name) if name.starts_with("s_cbranch_") => Flow::Branch(target()?),
        (Encoding::Sopk, "s_call_b64") => Flow::Branch(target()?),
        // Indirect jump; `decode` resolves the compiler's far-jump form.
        (Encoding::Sop1, "s_setpc_b64") => Flow::Stop,
        _ => Flow::Next,
    })
}

/// Resolves the far jump compilers emit beyond the reach of a branch offset:
/// `s_getpc_b64 s[n:n+1]`, `s_add_u32|s_sub_u32 sn, sn, literal`, a carry
/// into s(n+1), `s_setpc_b64 s[n:n+1]`, looking back over the straight-line
/// run just decoded. Any other `s_setpc_b64` (e.g. a handover to the next
/// merged stage through registers) gives `None`.
fn far_jump<'a>(
    before: impl Fn(usize) -> Option<&'a Instruction>,
    setpc: &Instruction,
    len: usize,
) -> Result<Option<usize>, ShaderError> {
    let n = setpc.words[0] & 0xFF;
    let mut delta = None;
    let mut at = setpc.offset;
    for _ in 0..4 {
        let Some(prev) = before(at) else {
            break;
        };
        if prev.offset + 4 * prev.words.len() != at {
            break;
        }
        let w = prev.words[0];
        let (sdst, ssrc0, ssrc1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
        match (prev.encoding, prev.name()) {
            (Encoding::Sop2, Some(op @ ("s_add_u32" | "s_sub_u32")))
                if sdst == n && ssrc0 == n && ssrc1 == 0xFF && delta.is_none() =>
            {
                // The low dword of a signed 64-bit offset: a backward jump
                // adds a negative one (its high dword is -1).
                let literal = i64::from(prev.words[1] as i32);
                delta = Some(if op == "s_add_u32" { literal } else { -literal });
            }
            (Encoding::Sop1, Some("s_getpc_b64")) if sdst == n => {
                let Some(delta) = delta else { break };
                // s_getpc_b64 yields the address of the instruction after it.
                return usize::try_from(prev.offset as i64 + 4 + delta)
                    .ok()
                    .filter(|&t| t < len)
                    .map(Some)
                    .ok_or(isa(setpc.offset, "far jump target outside the code"));
            }
            _ => {}
        }
        at = prev.offset;
    }
    Ok(None)
}

fn instruction(code: &[u8], offset: usize) -> Result<Instruction, ShaderError> {
    let word = |i: usize| {
        code.get(offset + 4 * i..offset + 4 * i + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or(isa(offset, "instruction runs past the end of the code"))
    };
    let w = word(0)?;
    let (encoding, opcode, len) = if w >> 31 == 0 {
        let src0 = w & 0x1FF;
        // Literal constant, SDWA, DPP16, DPP8, DPP8 with fetch-inactive.
        let extra = usize::from(matches!(src0, 0xFF | 0xF9 | 0xFA | 0xE9 | 0xEA));
        match w >> 25 {
            0x3F => (Encoding::Vop1, (w >> 9) & 0xFF, 1 + extra),
            0x3E => (Encoding::Vopc, (w >> 17) & 0xFF, 1 + extra),
            op => {
                let mk_ak = name(Encoding::Vop2, op as u16).is_some_and(|n| {
                    matches!(
                        n,
                        "v_madmk_f32"
                            | "v_madak_f32"
                            | "v_fmamk_f32"
                            | "v_fmaak_f32"
                            | "v_madmk_f16"
                            | "v_madak_f16"
                            | "v_fmamk_f16"
                            | "v_fmaak_f16"
                    )
                });
                (Encoding::Vop2, op, 1 + extra.max(usize::from(mk_ak)))
            }
        }
    } else if w >> 30 == 0b10 {
        let literal = |srcs: &[u32]| 1 + usize::from(srcs.contains(&0xFF));
        match w >> 23 {
            0x17D => (Encoding::Sop1, (w >> 8) & 0xFF, literal(&[w & 0xFF])),
            0x17E => (
                Encoding::Sopc,
                (w >> 16) & 0x7F,
                literal(&[w & 0xFF, (w >> 8) & 0xFF]),
            ),
            0x17F => (Encoding::Sopp, (w >> 16) & 0x7F, 1),
            _ if w >> 28 == 0b1011 => {
                let op = (w >> 23) & 0x1F;
                let imm32 = name(Encoding::Sopk, op as u16) == Some("s_setreg_imm32_b32");
                (Encoding::Sopk, op, 1 + usize::from(imm32))
            }
            _ => (
                Encoding::Sop2,
                (w >> 23) & 0x7F,
                literal(&[w & 0xFF, (w >> 8) & 0xFF]),
            ),
        }
    } else {
        let vop3 =
            |w1: u32| 2 + usize::from([w1, w1 >> 9, w1 >> 18].iter().any(|s| s & 0x1FF == 0xFF));
        match w >> 26 {
            0x32 => (Encoding::Vintrp, (w >> 16) & 0x3, 1),
            0x33 => (Encoding::Vop3p, (w >> 16) & 0x7F, vop3(word(1)?)),
            0x35 => (Encoding::Vop3, (w >> 16) & 0x3FF, vop3(word(1)?)),
            0x36 => (Encoding::Ds, (w >> 18) & 0xFF, 2),
            0x37 => {
                let encoding = match (w >> 14) & 3 {
                    0 => Encoding::Flat,
                    1 => Encoding::Scratch,
                    2 => Encoding::Global,
                    _ => return Err(isa(offset, "reserved FLAT segment")),
                };
                (encoding, (w >> 18) & 0x7F, 2)
            }
            0x38 => (Encoding::Mubuf, (w >> 18) & 0x7F | (w >> 25 & 1) << 7, 2),
            0x3A => (
                Encoding::Mtbuf,
                (w >> 16) & 0x7 | (word(1)? >> 21 & 1) << 3,
                2,
            ),
            // Bits 2:1 count extra dwords of non-sequential address registers.
            0x3C => (
                Encoding::Mimg,
                (w >> 18) & 0x7F | (w & 1) << 7,
                2 + (w as usize >> 1 & 3),
            ),
            0x3D => (Encoding::Smem, (w >> 18) & 0xFF, 2),
            0x3E => (Encoding::Exp, 0, 2),
            _ => return Err(isa(offset, "unknown encoding")),
        }
    };
    Ok(Instruction {
        offset,
        encoding,
        opcode: opcode as u16,
        words: (0..len).map(word).collect::<Result<_, _>>()?,
    })
}

/// Compile-time O(1) opcode mnemonic tables partitioned by GFX10 encoding class.
struct OpcodeTables {
    sop2: [Option<&'static str>; 64],
    sopk: [Option<&'static str>; 32],
    sop1: [Option<&'static str>; 80],
    sopc: [Option<&'static str>; 24],
    sopp: [Option<&'static str>; 48],
    smem: [Option<&'static str>; 176],
    vop2: [Option<&'static str>; 64],
    vop1: [Option<&'static str>; 112],
    vopc: [Option<&'static str>; 256],
    vop3: [Option<&'static str>; 900],
    vop3p: [Option<&'static str>; 40],
    vintrp: [Option<&'static str>; 4],
    ds: [Option<&'static str>; 256],
    mubuf: [Option<&'static str>; 144],
    mtbuf: [Option<&'static str>; 16],
    mimg: [Option<&'static str>; 240],
    flat: [Option<&'static str>; 104],
    global: [Option<&'static str>; 104],
    scratch: [Option<&'static str>; 40],
}

impl OpcodeTables {
    const fn pack<const CAP: usize>(pairs: &[(u16, &'static str)]) -> [Option<&'static str>; CAP] {
        let mut table = [None; CAP];
        let mut slot = 0usize;
        while slot < pairs.len() {
            let entry = pairs[slot];
            assert!(
                (entry.0 as usize) < CAP,
                "opcode exceeds dense table capacity"
            );
            table[entry.0 as usize] = Some(entry.1);
            slot += 1;
        }
        table
    }

    const fn build() -> Self {
        Self {
            sop2: Self::pack(opcodes::SOP2),
            sopk: Self::pack(opcodes::SOPK),
            sop1: Self::pack(opcodes::SOP1),
            sopc: Self::pack(opcodes::SOPC),
            sopp: Self::pack(opcodes::SOPP),
            smem: Self::pack(opcodes::SMEM),
            vop2: Self::pack(opcodes::VOP2),
            vop1: Self::pack(opcodes::VOP1),
            vopc: Self::pack(opcodes::VOPC),
            vop3: Self::pack(opcodes::VOP3),
            vop3p: Self::pack(opcodes::VOP3P),
            vintrp: Self::pack(opcodes::VINTRP),
            ds: Self::pack(opcodes::DS),
            mubuf: Self::pack(opcodes::MUBUF),
            mtbuf: Self::pack(opcodes::MTBUF),
            mimg: Self::pack(opcodes::MIMG),
            flat: Self::pack(opcodes::FLAT),
            global: Self::pack(opcodes::GLOBAL),
            scratch: Self::pack(opcodes::SCRATCH),
        }
    }

    #[inline]
    fn resolve(&self, enc: Encoding, op: u16) -> Option<&'static str> {
        let (slice, idx): (&[Option<&'static str>], usize) = match enc {
            Encoding::Sop2 => (&self.sop2, op as usize),
            Encoding::Sopk => (&self.sopk, op as usize),
            Encoding::Sop1 => (&self.sop1, op as usize),
            Encoding::Sopc => (&self.sopc, op as usize),
            Encoding::Sopp => (&self.sopp, op as usize),
            Encoding::Smem => (&self.smem, op as usize),
            Encoding::Vop2 => (&self.vop2, op as usize),
            Encoding::Vop1 => (&self.vop1, op as usize),
            Encoding::Vopc => (&self.vopc, op as usize),
            // VOP3 aliases VOPC (0x000..0x100), VOP2 (0x100..0x140), and VOP1 (0x180..0x200).
            Encoding::Vop3 => match op {
                0x000..=0x0FF => (&self.vopc, op as usize),
                0x100..=0x13F => (&self.vop2, (op - 0x100) as usize),
                0x180..=0x1FF => (&self.vop1, (op - 0x180) as usize),
                _ => (&self.vop3, op as usize),
            },
            Encoding::Vop3p => (&self.vop3p, op as usize),
            Encoding::Vintrp => (&self.vintrp, op as usize),
            Encoding::Ds => (&self.ds, op as usize),
            Encoding::Mubuf => (&self.mubuf, op as usize),
            Encoding::Mtbuf => (&self.mtbuf, op as usize),
            Encoding::Mimg => (&self.mimg, op as usize),
            Encoding::Exp => return Some("exp"),
            Encoding::Flat => (&self.flat, op as usize),
            Encoding::Global => (&self.global, op as usize),
            Encoding::Scratch => (&self.scratch, op as usize),
        };
        slice.get(idx).copied().flatten()
    }
}

const OPCODE_TABLES: OpcodeTables = OpcodeTables::build();

#[inline]
fn name(encoding: Encoding, opcode: u16) -> Option<&'static str> {
    OPCODE_TABLES.resolve(encoding, opcode)
}

fn isa(offset: usize, reason: &'static str) -> ShaderError {
    ShaderError::Isa { offset, reason }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bsearch_mnemonic(entries: &[(u16, &'static str)], key: u16) -> Option<&'static str> {
        entries
            .binary_search_by_key(&key, |&(op, _)| op)
            .ok()
            .map(|pos| entries[pos].1)
    }

    #[test]
    fn opcode_table_agrees_with_a_sorted_search() {
        let suites: &[(Encoding, &[(u16, &'static str)], u16)] = &[
            (Encoding::Sop2, opcodes::SOP2, 0x40),
            (Encoding::Sopk, opcodes::SOPK, 0x20),
            (Encoding::Sop1, opcodes::SOP1, 0x50),
            (Encoding::Sopc, opcodes::SOPC, 0x18),
            (Encoding::Sopp, opcodes::SOPP, 0x30),
            (Encoding::Smem, opcodes::SMEM, 0xb0),
            (Encoding::Vop2, opcodes::VOP2, 0x40),
            (Encoding::Vop1, opcodes::VOP1, 0x70),
            (Encoding::Vopc, opcodes::VOPC, 0x100),
            (Encoding::Vop3p, opcodes::VOP3P, 0x28),
            (Encoding::Vintrp, opcodes::VINTRP, 0x04),
            (Encoding::Ds, opcodes::DS, 0x100),
            (Encoding::Mubuf, opcodes::MUBUF, 0x90),
            (Encoding::Mtbuf, opcodes::MTBUF, 0x10),
            (Encoding::Mimg, opcodes::MIMG, 0xf0),
            (Encoding::Flat, opcodes::FLAT, 0x68),
            (Encoding::Global, opcodes::GLOBAL, 0x68),
            (Encoding::Scratch, opcodes::SCRATCH, 0x28),
        ];
        for &(enc, entries, upper) in suites {
            for opcode in 0..=upper {
                let oracle = bsearch_mnemonic(entries, opcode);
                assert_eq!(
                    name(enc, opcode),
                    oracle,
                    "table mismatch {enc:?} @ {opcode:#x}"
                );
            }
        }
        for opcode in 0..=0x390u16 {
            let oracle = match opcode {
                0x000..=0x0FF => bsearch_mnemonic(opcodes::VOPC, opcode),
                0x100..=0x13F => bsearch_mnemonic(opcodes::VOP2, opcode - 0x100),
                0x180..=0x1FF => bsearch_mnemonic(opcodes::VOP1, opcode - 0x180),
                _ => bsearch_mnemonic(opcodes::VOP3, opcode),
            };
            assert_eq!(
                name(Encoding::Vop3, opcode),
                oracle,
                "VOP3 mismatch @ {opcode:#x}"
            );
        }
        for exp_op in [0u16, 7] {
            assert_eq!(name(Encoding::Exp, exp_op), Some("exp"));
        }
    }

    #[test]
    fn valu_sizes_agree_with_the_split_tables() {
        let valu_tables: &[&[(u16, &'static str)]] = &[
            opcodes::VOP1,
            opcodes::VOP2,
            opcodes::VOPC,
            opcodes::VOP3,
            opcodes::VOP3P,
        ];
        for table in valu_tables {
            for &(_, mnemonic) in *table {
                let actual = fields::valu_dwords(mnemonic);
                let tokens: Vec<&str> = mnemonic.split('_').collect();
                let oracle = match mnemonic {
                    "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => (2, [1, 2, 2]),
                    "v_ldexp_f64" | "v_trig_preop_f64" | "v_cmp_class_f64" | "v_cmpx_class_f64" => {
                        (2, [2, 1, 2])
                    }
                    "v_mad_u64_u32" | "v_mad_i64_i32" => (2, [1, 1, 2]),
                    "v_qsad_pk_u16_u8" | "v_mqsad_pk_u16_u8" => (2, [2, 1, 2]),
                    "v_mqsad_u32_u8" => (4, [2, 1, 4]),
                    "v_frexp_exp_i32_f64" => (1, [2; 3]),
                    _ if tokens.len() == 4 && tokens[1] == "cvt" => (
                        fields::type_dwords(tokens[2]),
                        [fields::type_dwords(tokens[3]); 3],
                    ),
                    _ => {
                        let w = fields::type_dwords(tokens.last().copied().unwrap_or(""));
                        (w, [w; 3])
                    }
                };
                assert_eq!(actual, oracle, "dword width mismatch for {mnemonic}");
            }
        }
    }

    #[test]
    fn decoded_branches_come_out_in_offset_order() {
        // Branch over v_add_f32 + s_endpgm to v_mul_f32 + s_endpgm.
        let program_words = [
            0xBF85_0002u32, // 0x00: s_cbranch_scc1 +2 -> 0x0C
            0x0600_0200u32, // 0x04: v_add_f32 v0, v0, v1
            0xBF81_0000u32, // 0x08: s_endpgm
            0x1000_0200u32, // 0x0C: v_mul_f32 v0, v0, v1
            0xBF81_0000u32, // 0x10: s_endpgm
        ];
        let code: Vec<u8> = program_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let decoded = decode(&code).expect("synthetic branch decode failed");
        let addrs: Vec<usize> = decoded.iter().map(|ins| ins.offset).collect();
        assert_eq!(addrs, [0, 4, 8, 12, 16]);
        assert_eq!(decoded[0].name(), Some("s_cbranch_scc1"));
        assert_eq!(decoded[1].name(), Some("v_add_f32"));
        assert_eq!(decoded[2].name(), Some("s_endpgm"));
        assert_eq!(decoded[3].name(), Some("v_mul_f32"));
        assert_eq!(decoded[4].name(), Some("s_endpgm"));
    }

    #[test]
    #[ignore = "benchmark"]
    fn time_decoding_and_building_ir() {
        use std::time::Instant;
        let inst_count = 2_000usize;
        let mut encoded = Vec::with_capacity(inst_count + 1);
        for step in 0..inst_count {
            let vd = (step & 31) as u32;
            let vs1 = ((step + 1) & 31) as u32;
            let vs0 = 256 + ((step + 2) & 31) as u32;
            let dword = match step % 3 {
                0 => (0x03u32 << 25) | (vd << 17) | (vs1 << 9) | vs0,
                1 => (0x07u32 << 25) | (vd << 17) | (vs1 << 9) | vs0,
                _ => (0x3Fu32 << 25) | (vd << 17) | (0x06u32 << 9) | vs0,
            };
            encoded.push(dword);
        }
        encoded.push(0xBF81_0000u32);
        let bytes: Vec<u8> = encoded.iter().flat_map(|w| w.to_le_bytes()).collect();

        let runs = 200usize;
        let started = Instant::now();
        let mut total_insts = 0usize;
        for _ in 0..runs {
            let prog = crate::ir::build(&bytes, false, 64).expect("ir::build failed");
            total_insts += prog.blocks[0].insts.len();
        }
        let elapsed = started.elapsed();
        std::hint::black_box(total_insts);
        eprintln!(
            "decode + ir::build ({runs} x {inst_count} ops): {:.2} ms ({:.2} us/iter)",
            elapsed.as_secs_f64() * 1e3,
            elapsed.as_secs_f64() * 1e6 / runs as f64,
        );
    }
}
