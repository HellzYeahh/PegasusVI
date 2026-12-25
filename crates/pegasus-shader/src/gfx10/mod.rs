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
pub use opcodes::IsaFlags;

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
    #[inline]
    pub fn name(&self) -> Option<&'static str> {
        name(self.encoding, self.opcode)
    }

    /// Compile-time classification bitflags for this instruction.
    #[inline]
    pub fn isa_flags(&self) -> IsaFlags {
        isa_flags(self.encoding, self.opcode)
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
        self.decoded.sort_unstable_by_key(|a| a.offset);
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
    // Follow one path directly. Only a distinct taken edge needs stack space.
    // Fallthrough first, then LIFO, determines both far-jump history and errors.
    let mut deferred = Vec::new();
    let mut cursor = Some(0);
    while let Some(offset) = cursor.take().or_else(|| deferred.pop()) {
        if index.visited(offset) {
            continue;
        }
        let inst = instruction(code, offset)?;
        let next = offset + 4 * inst.words.len();
        let flow = control(&inst, code.len(), |at| index.nearest_before(at))?;
        index.record(offset, inst);
        cursor = match flow {
            Flow::Stop => None,
            Flow::Jump(target) => Some(target),
            Flow::Next => Some(next),
            Flow::Branch(target) => {
                if target != next {
                    deferred.push(target);
                }
                Some(next)
            }
        };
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
    // Only scalar instructions redirect control. Resolve a relative
    // displacement only after identifying a direct transfer.
    let branch = match inst.encoding {
        Encoding::Sopp => match inst.name() {
            Some("s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done" | "s_code_end") => {
                return Ok(Flow::Stop);
            }
            Some("s_branch") => Flow::Jump,
            Some(op) if op.starts_with("s_cbranch_") => Flow::Branch,
            _ => return Ok(Flow::Next),
        },
        Encoding::Sopk if inst.name() == Some("s_call_b64") => Flow::Branch,
        Encoding::Sop1 if inst.name() == Some("s_setpc_b64") => {
            return Ok(far_jump(before, inst, len)?.map_or(Flow::Stop, Flow::Jump));
        }
        _ => return Ok(Flow::Next),
    };
    let displacement = isize::from(inst.words[0] as i16) * 4;
    inst.offset
        .checked_add(inst.words.len() * 4)
        .and_then(|pc| pc.checked_add_signed(displacement))
        .filter(|&pc| pc < len)
        .map(branch)
        .ok_or(isa(inst.offset, "branch target outside the code"))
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
    let pair = setpc.words[0] & 0xff;
    let mut at = setpc.offset;
    let contiguous = std::iter::from_fn(|| {
        let prev = before(at)?;
        if at.checked_sub(prev.words.len() * 4) != Some(prev.offset) {
            return None;
        }
        at = prev.offset;
        Some(prev)
    });
    let mut delta = None;
    for prev in contiguous.take(4) {
        let word = prev.words[0];
        if (word >> 16) & 0x7f != pair {
            continue;
        }
        if prev.encoding == Encoding::Sop1 && prev.name() == Some("s_getpc_b64") {
            let Some(bytes) = delta else { break };
            // GETPC returns the address immediately after itself.
            let target = prev.offset as i64 + 4 + bytes;
            return usize::try_from(target)
                .ok()
                .filter(|&pc| pc < len)
                .map(Some)
                .ok_or(isa(setpc.offset, "far jump target outside the code"));
        }
        if delta.is_none() && prev.encoding == Encoding::Sop2 && word & 0xffff == (0xff00 | pair) {
            // The closest adjustment of the low half supplies the signed displacement.
            let imm = i64::from(prev.words[1] as i32);
            delta = match prev.name() {
                Some("s_add_u32") => Some(imm),
                Some("s_sub_u32") => Some(-imm),
                _ => None,
            };
        }
    }
    Ok(None)
}

// Short ALU forms may consume one extension dword. Multiple literal
// selectors in one operation still refer to the same word.
fn scalar(w: u32) -> (Encoding, u32, usize) {
    let literal = w as u8 == 0xff;
    let pair = literal || (w >> 8) as u8 == 0xff;
    let (encoding, op, extra) = match w >> 23 {
        0x17f => (Encoding::Sopp, w >> 16 & 127, false),
        0x17e => (Encoding::Sopc, w >> 16 & 127, pair),
        0x17d => (Encoding::Sop1, w >> 8 & 255, literal),
        0x160.. => {
            let op = w >> 23 & 31;
            let extra = name(Encoding::Sopk, op as u16) == Some("s_setreg_imm32_b32");
            (Encoding::Sopk, op, extra)
        }
        _ => (Encoding::Sop2, w >> 23 & 127, pair),
    };
    (encoding, op, 1 + usize::from(extra))
}

fn vector(w: u32) -> (Encoding, u32, usize) {
    let (encoding, op) = match w >> 25 {
        0x3f => (Encoding::Vop1, w >> 9 & 255),
        0x3e => (Encoding::Vopc, w >> 17 & 255),
        op => (Encoding::Vop2, op),
    };
    // SDWA, DPP16, DPP8 (including fetch-inactive), and literal.
    let extended = matches!(w & 0x1ff, 0xf9 | 0xfa | 0xe9 | 0xea | 0xff)
        || (encoding == Encoding::Vop2
            && matches!(
                name(encoding, op as u16),
                Some(
                    "v_madmk_f32"
                        | "v_madak_f32"
                        | "v_fmamk_f32"
                        | "v_fmaak_f32"
                        | "v_madmk_f16"
                        | "v_madak_f16"
                        | "v_fmamk_f16"
                        | "v_fmaak_f16"
                )
            ));
    (encoding, op, 1 + usize::from(extended))
}

fn instruction(code: &[u8], offset: usize) -> Result<Instruction, ShaderError> {
    let truncated = || isa(offset, "instruction runs past the end of the code");
    let (available, _) = code.get(offset..).ok_or_else(truncated)?.as_chunks::<4>();
    let w = u32::from_le_bytes(*available.first().ok_or_else(truncated)?);
    let second = || {
        available
            .get(1)
            .copied()
            .map(u32::from_le_bytes)
            .ok_or_else(truncated)
    };
    let op = (w >> 18) & 0x7f;
    let (encoding, opcode, len) = match w >> 26 {
        0..=0x1f => vector(w),
        0x20..=0x2f => scalar(w),
        0x32 => (Encoding::Vintrp, w >> 16 & 3, 1),
        0x33 | 0x35 => {
            let src = second()?;
            let literal = (0..3).any(|i| (src >> (9 * i)) & 0x1ff == 0xff);
            let len = 2 + usize::from(literal);
            if w >> 26 == 0x33 {
                (Encoding::Vop3p, w >> 16 & 0x7f, len)
            } else {
                (Encoding::Vop3, w >> 16 & 0x3ff, len)
            }
        }
        0x36 => (Encoding::Ds, w >> 18 & 0xff, 2),
        0x37 => {
            let segment = match w >> 14 & 3 {
                0 => Encoding::Flat,
                1 => Encoding::Scratch,
                2 => Encoding::Global,
                _ => return Err(isa(offset, "reserved FLAT segment")),
            };
            (segment, op, 2)
        }
        0x38 => (Encoding::Mubuf, w >> 18 & 0xff, 2),
        0x3a => (Encoding::Mtbuf, (w >> 16 & 7) | (second()? >> 18 & 8), 2),
        0x3c => {
            let address_words = (w >> 1) & 3;
            (
                Encoding::Mimg,
                op | ((w & 1) << 7),
                2 + address_words as usize,
            )
        }
        0x3d => (Encoding::Smem, w >> 18 & 0xff, 2),
        0x3e => (Encoding::Exp, 0, 2),
        _ => return Err(isa(offset, "unknown encoding")),
    };
    // Reject short payloads before allocating or decoding their operands.
    let words = available.get(..len).ok_or_else(truncated)?;
    Ok(Instruction {
        offset,
        encoding,
        opcode: opcode as u16,
        words: words.iter().copied().map(u32::from_le_bytes).collect(),
    })
}

/// Resolves the AMD RDNA 2 / GFX10 mnemonic for `(encoding, opcode)` in O(1).
#[inline]
pub fn name(encoding: Encoding, opcode: u16) -> Option<&'static str> {
    opcodes::lookup_name(encoding, opcode)
}

/// Returns compile-time [`IsaFlags`] for `(encoding, opcode)` in O(1).
#[inline]
pub fn isa_flags(encoding: Encoding, opcode: u16) -> IsaFlags {
    opcodes::lookup_flags(encoding, opcode)
}

fn isa(offset: usize, reason: &'static str) -> ShaderError {
    ShaderError::Isa { offset, reason }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_ENCODINGS: [Encoding; 20] = [
        Encoding::Sop2,
        Encoding::Sopk,
        Encoding::Sop1,
        Encoding::Sopc,
        Encoding::Sopp,
        Encoding::Smem,
        Encoding::Vop2,
        Encoding::Vop1,
        Encoding::Vopc,
        Encoding::Vop3,
        Encoding::Vop3p,
        Encoding::Vintrp,
        Encoding::Ds,
        Encoding::Mubuf,
        Encoding::Mtbuf,
        Encoding::Mimg,
        Encoding::Exp,
        Encoding::Flat,
        Encoding::Global,
        Encoding::Scratch,
    ];

    /// Exhaustive golden parity proof across all 20 encodings and opcodes `0..=0x3FF`.
    #[test]
    fn opcode_catalog_matches_golden_baseline_digest() {
        const GOLDEN_HITS: usize = 2_577;
        const GOLDEN_FNV1A64: u64 = 0x7088_C6F8_0DCA_9608;

        let mut fnv = 0xcbf2_9ce4_8422_2325u64;
        let mut hits = 0usize;
        for (eid, &enc) in ALL_ENCODINGS.iter().enumerate() {
            for opcode in 0..=0x3FFu16 {
                if let Some(mnemonic) = name(enc, opcode) {
                    hits += 1;
                    let rec = format!("{eid}:{opcode:03x}:{mnemonic}\n");
                    for byte in rec.as_bytes() {
                        fnv ^= u64::from(*byte);
                        fnv = fnv.wrapping_mul(0x0100_0000_01b3);
                    }
                    assert!(
                        !isa_flags(enc, opcode).is_empty(),
                        "mapped opcode {enc:?} {opcode:#x} ({mnemonic}) must have non-empty IsaFlags"
                    );
                } else {
                    assert_eq!(
                        isa_flags(enc, opcode),
                        IsaFlags::NONE,
                        "unmapped opcode {enc:?} {opcode:#x} must have IsaFlags::NONE"
                    );
                }
            }
        }
        assert_eq!(hits, GOLDEN_HITS, "mapped opcode count drifted");
        assert_eq!(fnv, GOLDEN_FNV1A64, "golden opcode FNV-1a digest mismatch");
        assert_eq!(opcodes::POOL_LEN, 18_241);
        assert_eq!(opcodes::CATALOG_SLOTS, 1_911);

        // Verify VOP3 aliasing mirrors VOPC/VOP2/VOP1 identically for names and flags.
        for op in 0..=0x0FFu16 {
            assert_eq!(name(Encoding::Vop3, op), name(Encoding::Vopc, op));
            assert_eq!(isa_flags(Encoding::Vop3, op), isa_flags(Encoding::Vopc, op));
        }
        for op in 0..0x40u16 {
            assert_eq!(name(Encoding::Vop3, 0x100 + op), name(Encoding::Vop2, op));
            assert_eq!(
                isa_flags(Encoding::Vop3, 0x100 + op),
                isa_flags(Encoding::Vop2, op)
            );
        }
        for op in 0..0x80u16 {
            assert_eq!(name(Encoding::Vop3, 0x180 + op), name(Encoding::Vop1, op));
            assert_eq!(
                isa_flags(Encoding::Vop3, 0x180 + op),
                isa_flags(Encoding::Vop1, op)
            );
        }
    }

    #[test]
    fn isa_flags_classify_key_rdna2_instructions() {
        // Ray-tracing BVH intersection (MIMG 0x0e6, 0x0e7)
        assert_eq!(name(Encoding::Mimg, 0x0e6), Some("image_bvh_intersect_ray"));
        assert_eq!(
            isa_flags(Encoding::Mimg, 0x0e6),
            IsaFlags::MEMORY | IsaFlags::RT_BVH
        );
        assert_eq!(
            isa_flags(Encoding::Mimg, 0x0e7),
            IsaFlags::MEMORY | IsaFlags::RT_BVH
        );

        // LDS & wave-lane cross-lane ops
        assert_eq!(name(Encoding::Ds, 0x036), Some("ds_read_b32"));
        assert_eq!(isa_flags(Encoding::Ds, 0x036), IsaFlags::LDS);
        assert_eq!(name(Encoding::Ds, 0x035), Some("ds_swizzle_b32"));
        assert_eq!(
            isa_flags(Encoding::Ds, 0x035),
            IsaFlags::LDS | IsaFlags::WAVE_LANE
        );
        assert_eq!(name(Encoding::Ds, 0x01d), Some("ds_gws_barrier"));
        assert_eq!(
            isa_flags(Encoding::Ds, 0x01d),
            IsaFlags::LDS | IsaFlags::WAIT_SYNC
        );

        // Sync & control flow
        assert_eq!(name(Encoding::Sopp, 0x00c), Some("s_waitcnt"));
        assert_eq!(isa_flags(Encoding::Sopp, 0x00c), IsaFlags::WAIT_SYNC);
        assert_eq!(name(Encoding::Sopk, 0x017), Some("s_waitcnt_vscnt"));
        assert_eq!(isa_flags(Encoding::Sopk, 0x017), IsaFlags::WAIT_SYNC);
        assert_eq!(name(Encoding::Sopp, 0x004), Some("s_cbranch_scc0"));
        assert_eq!(isa_flags(Encoding::Sopp, 0x004), IsaFlags::CONTROL_FLOW);
        assert_eq!(name(Encoding::Sopp, 0x001), Some("s_endpgm"));
        assert_eq!(isa_flags(Encoding::Sopp, 0x001), IsaFlags::CONTROL_FLOW);
        assert_eq!(name(Encoding::Sop1, 0x020), Some("s_setpc_b64"));
        assert_eq!(isa_flags(Encoding::Sop1, 0x020), IsaFlags::CONTROL_FLOW);

        // Scalar ALU, wave-mask ops, FP16 / packed vector ops
        assert_eq!(name(Encoding::Sop2, 0x000), Some("s_add_u32"));
        assert_eq!(isa_flags(Encoding::Sop2, 0x000), IsaFlags::SCALAR_ALU);
        assert_eq!(name(Encoding::Sop1, 0x024), Some("s_and_saveexec_b64"));
        assert_eq!(
            isa_flags(Encoding::Sop1, 0x024),
            IsaFlags::SCALAR_ALU | IsaFlags::WAVE_LANE
        );
        assert_eq!(name(Encoding::Vop3, 0x34b), Some("v_fma_f16"));
        assert_eq!(
            isa_flags(Encoding::Vop3, 0x34b),
            IsaFlags::VECTOR_ALU | IsaFlags::FP16_PACKED
        );
        assert_eq!(name(Encoding::Vop3p, 0x00e), Some("v_pk_fma_f16"));
        assert_eq!(
            isa_flags(Encoding::Vop3p, 0x00e),
            IsaFlags::VECTOR_ALU | IsaFlags::FP16_PACKED
        );
        assert_eq!(name(Encoding::Vop3, 0x377), Some("v_permlane16_b32"));
        assert_eq!(
            isa_flags(Encoding::Vop3, 0x377),
            IsaFlags::VECTOR_ALU | IsaFlags::WAVE_LANE
        );
        assert_eq!(name(Encoding::Exp, 0), Some("exp"));
        assert_eq!(isa_flags(Encoding::Exp, 0), IsaFlags::MEMORY);
    }

    #[test]
    fn valu_sizes_agree_with_the_split_tables() {
        for enc in [
            Encoding::Vop1,
            Encoding::Vop2,
            Encoding::Vopc,
            Encoding::Vop3,
            Encoding::Vop3p,
        ] {
            for opcode in 0..=0x3FFu16 {
                let Some(mnemonic) = name(enc, opcode) else {
                    continue;
                };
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
    fn branch_errors_follow_fallthrough_then_newest_target() {
        // The outer target precedes the inner one in memory. Turn each
        // failing path into a self-loop to force resumption of the next.
        let mut words = [0xbf85_0002, 0xbf85_0002, u32::MAX, u32::MAX, u32::MAX];
        for slot in [2, 4, 3] {
            let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            assert_eq!(decode(&bytes), Err(isa(slot * 4, "unknown encoding")));
            words[slot] = 0xbf82_ffff;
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

#[test]
fn instruction_boundaries_and_far_targets() {
    let decode_words = |words: &[u32]| {
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        decode(&bytes)
    };
    let end = 0xbf81_0000;
    let load = [0xf000_0007, 1, 2, 3, 4, end];
    for n in 0..5 {
        assert_eq!(
            decode_words(&load[..n]),
            Err(isa(0, "instruction runs past the end of the code"))
        );
    }
    let decoded = decode_words(&load).unwrap();
    assert_eq!(decoded[0].words, load[..5]);
    assert_eq!(decoded[0].opcode, 128);
    assert_eq!(
        decode_words(&[0xbf85_0001, 0xbe80_03ff, end, end]),
        Err(isa(8, "a branch lands inside an instruction"))
    );
    // GETPC s[2:3], ADD s2, s2, literal, SETPC s[2:3].
    let mut jump = [0xbe82_1f00, 0x8002_ff02, 16, 0xbe80_2002, 0xffff_ffff, end];
    let forward = decode_words(&jump).unwrap();
    assert_eq!(forward.last().unwrap().offset, 20);
    assert_eq!(forward[1].text(false), "s_add_u32 s2, s2, lit(0x00000010)");
    // Only the four preceding instructions are eligible, regardless of
    // instruction word counts. A fifth GETPC leaves the transfer indirect.
    for padding in [2, 3] {
        let mut words = vec![jump[0], jump[1], 16 + padding * 4];
        words.extend(std::iter::repeat_n(0xbf80_0000, padding as usize));
        words.extend_from_slice(&jump[3..]);
        let decoded = decode_words(&words).unwrap();
        assert_eq!(
            decoded.last().unwrap().name() == Some("s_endpgm"),
            padding == 2
        );
    }
    jump[2] = (-4i32) as u32;
    assert_eq!(decode_words(&jump).unwrap().len(), 3);
    jump[2] = 20;
    assert_eq!(
        decode_words(&jump),
        Err(isa(12, "far jump target outside the code"))
    );
}
