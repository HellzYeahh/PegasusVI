//! Operand fields of GFX10 instructions, by encoding.
//!
//! Layouts follow AMD's RDNA ISA reference. Register ranges carry their size
//! in dwords, which depends on the opcode (read from its name) and, for lane
//! masks (VCC, EXEC, compare results), on the wave size.

use super::{Encoding, Instruction};

/// A source or destination of an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operand {
    /// Scalar registers by operand code: 0-105 `s0`-`s105`, 106/107
    /// `vcc_lo`/`vcc_hi`, 108-123 `ttmp0`-`ttmp15`, 124 `m0`, 125 `null`,
    /// 126/127 `exec_lo`/`exec_hi`. The decoder gives no code above 127; the
    /// IR names scalars parked in VGPR lanes by the codes from 128 up
    /// (`crate::ir::PARKED`).
    Scalar {
        code: u8,
        dwords: u8,
    },
    Vector {
        reg: u8,
        dwords: u8,
    },
    /// Inline constant or read-only special source, by operand code
    /// (128-192: 0-64, 193-208: -1 to -16, 240-248: floats, 251-254: vccz,
    /// execz, scc, lds_direct).
    Const(u8),
    /// The 32-bit literal that follows the instruction.
    Literal(u32),
    /// Interpolation attribute and channel (0-3 = x-w); `high` selects the
    /// upper f16 half.
    Attr {
        index: u8,
        chan: u8,
        high: bool,
    },
}

/// Operand code of `null` (no register; reads as 0).
pub const NULL: u8 = 125;
const VCC: u8 = 106;
const EXEC: u8 = 126;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Cache {
    pub glc: bool,
    pub slc: bool,
    pub dlc: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fields {
    /// SOP1, SOP2, SOPC, SOPK; `imm` is SOPK's 16-bit immediate.
    Sop {
        dst: Option<Operand>,
        src: Vec<Operand>,
        imm: Option<u16>,
    },
    /// The 16-bit immediate: branch offset in dwords, wait counts, message...
    Sopp {
        imm: u16,
    },
    Smem {
        data: Option<Operand>,
        base: Operand,
        /// Signed byte offset, added to `soffset`.
        offset: i32,
        soffset: Operand,
        cache: Cache,
    },
    Valu(Valu),
    Vintrp {
        dst: Operand,
        /// The i/j VGPR, or for `v_interp_mov_f32` the parameter (0 `p10`,
        /// 1 `p20`, 2 `p0`) as [`Operand::Const`].
        src: Operand,
        attr: Operand,
    },
    Ds {
        dst: Option<Operand>,
        addr: Option<Operand>,
        data: Vec<Operand>,
        offset0: u8,
        offset1: u8,
        gds: bool,
    },
    /// MUBUF, and MTBUF with `format` set.
    Buffer {
        /// Loaded, stored, or the atomic operand (and result with `glc`).
        data: Option<Operand>,
        addr: Operand,
        rsrc: Operand,
        soffset: Operand,
        offset: u16,
        offen: bool,
        idxen: bool,
        format: Option<u8>,
        lds: bool,
        tfe: bool,
        cache: Cache,
    },
    Image {
        data: Operand,
        /// One range, or one VGPR per address with the NSA form.
        addr: Vec<Operand>,
        rsrc: Operand,
        sampler: Option<Operand>,
        dmask: u8,
        dim: u8,
        unorm: bool,
        r128: bool,
        a16: bool,
        d16: bool,
        tfe: bool,
        lwe: bool,
        cache: Cache,
    },
    /// FLAT, GLOBAL and SCRATCH.
    Flat {
        dst: Option<Operand>,
        addr: Option<Operand>,
        data: Option<Operand>,
        saddr: Option<Operand>,
        offset: i16,
        lds: bool,
        cache: Cache,
    },
    Exp {
        target: u8,
        /// Per channel; `None` when disabled.
        src: [Option<Operand>; 4],
        compr: bool,
        done: bool,
        vm: bool,
    },
}

/// VOP1, VOP2, VOPC, VOP3 and VOP3P, with their SDWA and DPP forms.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Valu {
    /// A VGPR range, an SGPR (`v_readlane_b32`...) or a lane mask (compares).
    pub dst: Option<Operand>,
    /// Carry-out or the second result of VOP3B (`v_add_co_u32`, `v_div_scale_f32`...).
    pub carry: Option<Operand>,
    /// In operand order, including the implicit VCC of VOP2 `v_cndmask_b32`
    /// and carry-in, and the literal of `v_madmk`/`v_madak` forms.
    pub src: Vec<Operand>,
    /// Bit i applies to `src[i]`. For VOP3P, `neg` is the low half's.
    pub neg: u8,
    pub abs: u8,
    /// VOP3P: negate the high half (`v_fma_mix*`: absolute value).
    pub neg_hi: u8,
    /// VOP3: bit 3 is the destination. VOP3P with `opsel_hi`: the halves used.
    pub opsel: u8,
    pub opsel_hi: u8,
    pub clamp: bool,
    /// Output modifier: 1 ×2, 2 ×4, 3 ÷2.
    pub omod: u8,
    pub sdwa: Option<Sdwa>,
    pub dpp: Option<Dpp>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sdwa {
    /// Selects: 0-3 byte, 4-5 word, 6 dword. Compares have no `dst_sel`.
    pub dst_sel: u8,
    /// 0 pad with zeros, 1 sign-extend, 2 preserve.
    pub dst_unused: u8,
    pub src_sel: [u8; 2],
    /// Bit i sign-extends `src[i]`.
    pub sext: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dpp {
    /// DPP16: `ctrl` is the 9-bit permutation (quad_perm, row shifts...).
    Row {
        ctrl: u16,
        row_mask: u8,
        bank_mask: u8,
        bound_ctrl: bool,
        fi: bool,
    },
    /// DPP8: eight 3-bit lane selects.
    Lanes { sel: u32, fi: bool },
}

/// Field offsets count from the low bit of a dword. Keep register numbers
/// byte-sized and sign extend displacements before using the segment width.
#[derive(Clone, Copy)]
struct Word(u32);

impl Word {
    fn bits(self, start: u32, width: u32) -> u8 {
        ((self.0 >> start) & ((1 << width) - 1)) as u8
    }

    fn has(self, bit: u32) -> bool {
        self.0 & (1 << bit) != 0
    }

    fn pair(self, first: u32, second: u32) -> u8 {
        self.bits(first, 1) | (self.bits(second, 1) << 1)
    }

    fn signed_low(self, width: u32) -> i32 {
        let shift = 32 - width;
        ((self.0 << shift) as i32) >> shift
    }

    fn descriptor(self, start: u32, width: u8) -> Operand {
        scalar(4 * self.bits(start, 5), width)
    }
}

impl Instruction {
    /// Decodes the operand fields. `wave64` sizes lane masks.
    pub fn fields(&self, wave64: bool) -> Fields {
        self.fields_for(self.name().unwrap_or_default(), wave64)
    }

    pub(crate) fn fields_for(&self, name: &str, wave64: bool) -> Fields {
        use Encoding::*;
        // Partial instructions constructed outside the disassembler read zero
        // for absent words, including missing literals and NSA registers.
        let lo = Word(self.words.first().copied().unwrap_or_default());
        let hi = Word(self.words.get(1).copied().unwrap_or_default());
        let tail = self.words.get(2..).unwrap_or_default();
        let mask = if wave64 { 2 } else { 1 };
        match self.encoding {
            Sop1 | Sop2 | Sopc | Sopk => sop(self.encoding, name, lo, hi.0),
            Sopp => Fields::Sopp { imm: lo.0 as u16 },
            Smem => smem(name, lo, hi),
            Vop1 | Vop2 | Vopc | Vop3 | Vop3p => Fields::Valu(match name {
                // These instructions can carry non-operand shader metadata.
                "v_nop" | "v_pipeflush" | "v_clrexcp" => Valu::default(),
                _ if matches!(self.encoding, Vop3 | Vop3p) => {
                    let literal = tail.first().copied().unwrap_or_default();
                    self.wide_valu(name, mask, lo, hi, literal)
                }
                _ => compact_valu(self.encoding, name, mask, lo, hi),
            }),
            Vintrp => {
                let parameter = lo.0 as u8;
                Fields::Vintrp {
                    dst: vector(lo.bits(18, 8), 1),
                    src: match name {
                        "v_interp_mov_f32" => Operand::Const(parameter),
                        _ => vector(parameter, 1),
                    },
                    attr: Operand::Attr {
                        index: lo.bits(10, 6),
                        chan: lo.bits(8, 2),
                        high: false,
                    },
                }
            }
            Ds => ds(name, lo, hi),
            Mtbuf | Mubuf => buffer(name, self.encoding == Mtbuf, lo, hi),
            Mimg => image(name, lo, hi, tail),
            Flat | Scratch | Global => flat(self.encoding, name, lo, hi),
            Exp => {
                let registers = hi.0.to_le_bytes();
                let compr = lo.has(10);
                let mut src = [None; 4];
                for (channel, slot) in src.iter_mut().enumerate() {
                    if lo.has(channel as u32) {
                        let word = if compr { channel / 2 } else { channel };
                        *slot = Some(vector(registers[word], 1));
                    }
                }
                Fields::Exp {
                    target: lo.bits(4, 6),
                    src,
                    compr,
                    done: lo.has(11),
                    vm: lo.has(12),
                }
            }
        }
    }

    fn wide_valu(&self, name: &str, mask: u8, lo: Word, hi: Word, literal: u32) -> Valu {
        let packed = self.encoding == Encoding::Vop3p;
        let (width, mut widths) = valu_dwords(name);
        let uses_mask = mask_input(name);
        if uses_mask {
            widths[2] = mask;
        }
        // VOP3 aliases retain the source count of their short form. Only
        // the extended form supplies an explicit carry or condition input.
        let count = match (packed, self.opcode) {
            (true, _) => match name.strip_prefix("v_pk_") {
                Some(op) if !op.starts_with("fma_") && !op.starts_with("mad_") => 2,
                _ => 3,
            },
            (false, 0..=0xff) => 2,
            (false, 0x100..=0x13f) => 2 + usize::from(uses_mask),
            (false, 0x180..=0x1ff) => 1,
            _ if VOP3_TWO_SOURCES.contains(&name) => 2,
            _ => 3,
        };
        let mut src = Vec::with_capacity(count);
        let mut codes = hi.0;
        for &size in &widths[..count] {
            src.push(source(codes & 511, size, literal));
            codes >>= 9;
        }
        if name.starts_with("v_interp_") {
            src[0] = Operand::Attr {
                index: hi.bits(0, 6),
                chan: hi.bits(6, 2),
                high: hi.has(8),
            };
        }

        let dst = if !packed && self.opcode < 0x100 {
            scalar(lo.0 as u8, mask)
        } else {
            valu_dst(name, lo.0 as u8, width)
        };
        let mut v = Valu {
            dst: Some(dst),
            src,
            clamp: lo.has(15),
            neg: hi.bits(29, 3),
            ..Valu::default()
        };
        // Bits 8..14 have three mutually exclusive layouts.
        let modifier = hi.bits(27, 2);
        if packed {
            v.opsel_hi = modifier | (lo.bits(14, 1) << 2);
            v.opsel = lo.bits(11, 3);
            v.neg_hi = lo.bits(8, 3);
        } else if VOP3B.contains(&name) {
            v.carry = Some(scalar(lo.bits(8, 7), mask));
            v.omod = modifier;
        } else {
            v.abs = lo.bits(8, 3);
            v.opsel = lo.bits(11, 4);
            v.omod = modifier;
        }
        v
    }
}

#[test]
fn export_masks_select_packed_and_unpacked_sources() {
    for compressed in [false, true] {
        for mask in 0..16 {
            let op = Instruction {
                encoding: Encoding::Exp,
                opcode: 0,
                offset: 0,
                words: vec![mask | (u32::from(compressed) << 10), 0x0403_0201],
            };
            let Fields::Exp { src, .. } = op.fields(false) else {
                unreachable!()
            };
            let expected = if compressed {
                [1, 1, 2, 2]
            } else {
                [1, 2, 3, 4]
            };
            for (i, reg) in expected.into_iter().enumerate() {
                assert_eq!(src[i], (mask & (1 << i) != 0).then_some(vector(reg, 1)));
            }
        }
    }
}

fn sop(enc: Encoding, name: &str, word: Word, literal: u32) -> Fields {
    let [x, y, dest, _] = word.0.to_le_bytes();
    let reg = |size| scalar(dest & 127, size);
    let imm = (enc == Encoding::Sopk).then_some(word.0 as u16);
    let (dst, src) = if imm.is_some() {
        // SOPK reuses the destination slot as an input for compares, waits
        // and writes to a hardware register.
        match name {
            "s_version" => (None, Vec::new()),
            "s_setreg_imm32_b32" => (None, vec![Operand::Literal(literal)]),
            "s_call_b64" => (Some(reg(2)), Vec::new()),
            "s_setreg_b32" => (None, vec![reg(1)]),
            _ if name.starts_with("s_cmpk_") || name.starts_with("s_waitcnt_") => {
                (None, vec![reg(1)])
            }
            _ => (Some(reg(1)), Vec::new()),
        }
    } else {
        let (d, a, b) = salu_dwords(name);
        let writes = enc != Encoding::Sopc && !matches!(name, "s_setpc_b64" | "s_rfe_b64");
        let first = source(x.into(), a, literal);
        let inputs = match enc {
            Encoding::Sop1 if name == "s_getpc_b64" => Vec::new(),
            Encoding::Sop1 => vec![first],
            _ => vec![first, source(y.into(), b, literal)],
        };
        (writes.then_some(reg(d)), inputs)
    };
    Fields::Sop { dst, src, imm }
}

fn mask_input(name: &str) -> bool {
    name == "v_cndmask_b32" || name.ends_with("_co_ci_u32")
}

fn compact_valu(enc: Encoding, name: &str, mask: u8, lo: Word, ext: Word) -> Valu {
    let (width, [a, b, _]) = valu_dwords(name);
    let compare = enc == Encoding::Vopc;
    let dest = lo.bits(17, 8);
    let dst = match enc {
        Encoding::Vopc if name.starts_with("v_cmpx") => scalar(EXEC, mask),
        Encoding::Vopc => scalar(VCC, mask),
        Encoding::Vop1 => valu_dst(name, dest, width),
        _ => vector(dest, width),
    };
    let mut v = Valu {
        dst: Some(dst),
        ..Valu::default()
    };
    let second = lo.bits(9, 8);
    let mut rhs = vector(second, b);
    let lhs = match lo.0 & 511 {
        0xf9 => {
            // SDWA keeps source selectors even on compares, but replaces
            // output modifiers with an optional scalar mask destination.
            let mut sdwa = Sdwa {
                dst_sel: 6,
                dst_unused: 0,
                src_sel: [ext.bits(16, 3), ext.bits(24, 3)],
                sext: ext.pair(19, 27),
            };
            if compare {
                if ext.has(15) {
                    v.dst = Some(scalar(ext.bits(8, 7), mask));
                }
            } else {
                sdwa.dst_sel = ext.bits(8, 3);
                sdwa.dst_unused = ext.bits(11, 2);
                v.clamp = ext.has(13);
                v.omod = ext.bits(14, 2);
            }
            v.sdwa = Some(sdwa);
            v.neg = ext.pair(20, 28);
            v.abs = ext.pair(21, 29);
            if ext.has(31) {
                rhs = source(second.into(), b, ext.0);
            }
            if ext.has(23) {
                source(ext.0 & 255, a, ext.0)
            } else {
                vector(ext.0 as u8, a)
            }
        }
        0xfa => {
            v.dpp = Some(Dpp::Row {
                ctrl: ((ext.0 >> 8) & 511) as u16,
                row_mask: ext.bits(28, 4),
                bank_mask: ext.bits(24, 4),
                bound_ctrl: ext.has(19),
                fi: ext.has(18),
            });
            v.neg = ext.pair(20, 22);
            v.abs = ext.pair(21, 23);
            vector(ext.0 as u8, a)
        }
        code @ (0xe9 | 0xea) => {
            v.dpp = Some(Dpp::Lanes {
                sel: ext.0 >> 8,
                fi: code == 0xea,
            });
            vector(ext.0 as u8, a)
        }
        code => source(code, a, ext.0),
    };

    let k = Operand::Literal(ext.0);
    v.src = match enc {
        Encoding::Vop1 => vec![lhs],
        Encoding::Vop2 if mask_input(name) => {
            let vcc = scalar(VCC, mask);
            v.carry = (name != "v_cndmask_b32").then_some(vcc);
            vec![lhs, rhs, vcc]
        }
        Encoding::Vop2 if name.ends_with("mk_f32") || name.ends_with("mk_f16") => vec![lhs, k, rhs],
        Encoding::Vop2 if name.ends_with("ak_f32") || name.ends_with("ak_f16") => vec![lhs, rhs, k],
        _ => vec![lhs, rhs],
    };
    v
}

fn smem(name: &str, lo: Word, hi: Word) -> Fields {
    let data = |width| Some(scalar(lo.bits(6, 7), width));
    Fields::Smem {
        data: match name {
            "s_memtime" | "s_memrealtime" => data(2),
            "s_gl1_inv" | "s_dcache_inv" | "s_dcache_wb" => None,
            _ if name.starts_with("s_dcache_discard") => None,
            _ => data(data_dwords(name)),
        },
        base: scalar(
            lo.bits(0, 6) * 2,
            if name.starts_with("s_buffer_") { 4 } else { 2 },
        ),
        offset: hi.signed_low(21),
        soffset: scalar(hi.bits(25, 7), 1),
        cache: Cache {
            glc: lo.has(16),
            slc: false,
            dlc: lo.has(14),
        },
    }
}

fn ds(name: &str, lo: Word, hi: Word) -> Fields {
    let [address, x, y, result] = hi.0.to_le_bytes();
    let width = data_dwords(name);
    let pair = ds_pair(name);
    // Result, address, and number of data slots. SRC2 gets the other
    // operand from LDS, while CMPST and MSKOR take two registers.
    let (returns, addressed, inputs) = match name {
        "ds_nop" | "ds_gws_sema_p" | "ds_gws_sema_v" | "ds_gws_sema_release_all" => {
            (false, false, 0)
        }
        "ds_append" | "ds_consume" => (true, false, 0),
        "ds_swizzle_b32" | "ds_ordered_count" => (true, true, 0),
        "ds_permute_b32" | "ds_bpermute_b32" => (true, true, 1),
        _ if name.starts_with("ds_read") => (true, !name.contains("addtid"), 0),
        _ if name.starts_with("ds_gws") || name.contains("addtid") => (false, false, 1),
        _ if name.contains("src2") => (name.contains("_rtn"), true, 0),
        _ => {
            let two = pair || name.contains("cmpst") || name.contains("mskor");
            (name.contains("_rtn"), true, if two { 2 } else { 1 })
        }
    };
    Fields::Ds {
        dst: returns.then_some(vector(result, if pair { 2 * width } else { width })),
        addr: addressed.then_some(vector(address, 1)),
        data: match inputs {
            0 => Vec::new(),
            1 => vec![vector(x, width)],
            _ => vec![vector(x, width), vector(y, width)],
        },
        offset0: lo.0 as u8,
        offset1: lo.bits(8, 8),
        gds: lo.has(17),
    }
}

fn buffer(name: &str, typed: bool, lo: Word, hi: Word) -> Fields {
    let [address, data, _, offset] = hi.0.to_le_bytes();
    let tfe = hi.has(23);
    let mode = lo.bits(12, 2);
    Fields::Buffer {
        data: (!name.ends_with("_inv")).then(|| vector(data, data_dwords(name) + u8::from(tfe))),
        addr: vector(address, if mode == 3 { 2 } else { 1 }),
        rsrc: hi.descriptor(16, 4),
        soffset: source(offset.into(), 1, 0),
        offset: lo.0 as u16 & 0xfff,
        offen: lo.has(12),
        idxen: lo.has(13),
        format: typed.then_some(lo.bits(19, 7)),
        lds: !typed && lo.has(16),
        tfe,
        cache: Cache {
            glc: lo.has(14),
            slc: hi.has(22),
            dlc: lo.has(15),
        },
    }
}

fn image(name: &str, lo: Word, hi: Word, tail: &[u32]) -> Fields {
    let dim = lo.bits(3, 3);
    let dmask = lo.bits(8, 4);
    let a16 = hi.has(30);
    let d16 = hi.has(31);
    let r128 = lo.has(15);
    let tfe = lo.has(16);
    let lwe = lo.has(17);
    let gather = name.starts_with("image_gather4");
    let sampled = gather || name.starts_with("image_sample") || name.starts_with("image_get_lod");
    let components = if gather {
        4
    } else {
        dmask.count_ones().max(1) as u8
    };
    // TFE and LWE share a single status dword after any D16 packing.
    let width = packed_width(components, d16) + u8::from(tfe || lwe);
    let count = image_addr_dwords(name, dim, a16);
    let first = hi.0 as u8;
    let addr = if lo.bits(1, 2) == 0 {
        vec![vector(first, count)]
    } else {
        // NSA continues with four register numbers per extra word.
        let mut extra = tail.iter().flat_map(|word| word.to_le_bytes());
        let mut regs = Vec::with_capacity(count.into());
        regs.push(vector(first, 1));
        for _ in 1..count {
            regs.push(vector(extra.next().unwrap_or_default(), 1));
        }
        regs
    };
    Fields::Image {
        data: vector(hi.bits(8, 8), width),
        addr,
        rsrc: hi.descriptor(16, if r128 { 4 } else { 8 }),
        sampler: sampled.then(|| hi.descriptor(21, 4)),
        dmask,
        dim,
        unorm: lo.has(12),
        r128,
        a16,
        d16,
        tfe,
        lwe,
        cache: Cache {
            glc: lo.has(13),
            slc: lo.has(25),
            dlc: lo.has(7),
        },
    }
}

fn flat(segment: Encoding, name: &str, lo: Word, hi: Word) -> Fields {
    let [address, data, base, dst] = hi.0.to_le_bytes();
    let base = base & 127;
    let signed = lo.signed_low(12) as i16;
    // FLAT has a full vector pointer and unsigned displacement. GLOBAL
    // and SCRATCH use the null scalar code to select vector addressing.
    let (addr, saddr, offset) = match segment {
        Encoding::Flat => (Some(vector(address, 2)), None, lo.0 as i16 & 0x7ff),
        Encoding::Global => (
            Some(vector(address, if base == NULL { 2 } else { 1 })),
            Some(scalar(base, 2)),
            signed,
        ),
        Encoding::Scratch => (
            (base == NULL).then_some(vector(address, 1)),
            Some(scalar(base, 1)),
            signed,
        ),
        _ => unreachable!(),
    };
    let width = data_dwords(name);
    let glc = lo.has(16);
    let (dst, data) = if name.contains("_load_") {
        (Some(vector(dst, width)), None)
    } else {
        let result = (glc && name.contains("_atomic_")).then(|| {
            vector(
                dst,
                if name.contains("cmpswap") {
                    width / 2
                } else {
                    width
                },
            )
        });
        (result, Some(vector(data, width)))
    };
    Fields::Flat {
        dst,
        addr,
        data,
        saddr,
        offset,
        lds: lo.has(13),
        cache: Cache {
            glc,
            slc: lo.has(17),
            dlc: lo.has(12),
        },
    }
}

/// VOP3-only opcodes that take two sources (the rest take three).
const VOP3_TWO_SOURCES: &[&str] = &[
    "v_add_f64",
    "v_mul_f64",
    "v_min_f64",
    "v_max_f64",
    "v_ldexp_f64",
    "v_mul_lo_u32",
    "v_mul_hi_u32",
    "v_mul_lo_i32",
    "v_mul_hi_i32",
    "v_trig_preop_f64",
    "v_lshlrev_b64",
    "v_lshrrev_b64",
    "v_ashrrev_i64",
    "v_add_nc_u16",
    "v_sub_nc_u16",
    "v_mul_lo_u16",
    "v_lshrrev_b16",
    "v_ashrrev_i16",
    "v_max_u16",
    "v_max_i16",
    "v_min_u16",
    "v_min_i16",
    "v_add_nc_i16",
    "v_sub_nc_i16",
    "v_add_co_u32",
    "v_sub_co_u32",
    "v_subrev_co_u32",
    "v_pack_b32_f16",
    "v_cvt_pknorm_i16_f16",
    "v_cvt_pknorm_u16_f16",
    "v_lshlrev_b16",
    "v_interp_p1ll_f16",
    "v_readlane_b32",
    "v_writelane_b32",
    "v_ldexp_f32",
    "v_bfm_b32",
    "v_bcnt_u32_b32",
    "v_mbcnt_lo_u32_b32",
    "v_mbcnt_hi_u32_b32",
    "v_cvt_pknorm_i16_f32",
    "v_cvt_pknorm_u16_f32",
    "v_cvt_pk_u16_u32",
    "v_cvt_pk_i16_i32",
    "v_sub_nc_i32",
    "v_add_nc_i32",
];

/// VOP3 opcodes whose bits 14:8 hold a scalar destination instead of `abs`/`opsel`.
const VOP3B: &[&str] = &[
    "v_add_co_u32",
    "v_sub_co_u32",
    "v_subrev_co_u32",
    "v_add_co_ci_u32",
    "v_sub_co_ci_u32",
    "v_subrev_co_ci_u32",
    "v_div_scale_f32",
    "v_div_scale_f64",
    "v_mad_u64_u32",
    "v_mad_i64_i32",
];

fn scalar(code: u8, dwords: u8) -> Operand {
    Operand::Scalar { code, dwords }
}

fn vector(reg: u8, dwords: u8) -> Operand {
    Operand::Vector { reg, dwords }
}

/// A vector source has the ninth bit set. Otherwise the low byte is a
/// scalar code, including the escape for the trailing literal.
fn source(code: u32, dwords: u8, literal: u32) -> Operand {
    let index = code as u8;
    if code & 256 != 0 {
        return vector(index, dwords);
    }
    match index {
        255 => Operand::Literal(literal),
        128.. => Operand::Const(index),
        _ => scalar(index, dwords),
    }
}

fn valu_dst(name: &str, reg: u8, width: u8) -> Operand {
    match name {
        "v_readlane_b32" | "v_readfirstlane_b32" => scalar(reg, 1),
        _ => vector(reg, width),
    }
}

/// Paired DS operations encode independent byte offsets.
pub(super) fn ds_pair(name: &str) -> bool {
    name.starts_with("ds_read2") || name.starts_with("ds_write2") || name.starts_with("ds_wrxchg2")
}

/// Register count in dwords for an ISA type suffix (`b64`/`u64`/`i64`/`f64` -> 2, else 1).
pub(super) fn type_dwords(suffix: &str) -> u8 {
    if matches!(suffix, "b64" | "u64" | "i64" | "f64") {
        2
    } else {
        1
    }
}

/// (sdst, ssrc0, ssrc1) dwords of a scalar ALU opcode.
fn salu_dwords(name: &str) -> (u8, u8, u8) {
    if name == "s_bitreplicate_b64_b32" {
        return (2, 1, 1);
    }
    if !name.ends_with("64") {
        return (1, 1, 1);
    }
    match name.strip_prefix("s_").and_then(|s| s.split_once('_')) {
        Some(("bfm" | "bitset0" | "bitset1", _)) => (2, 1, 1),
        Some(("bcnt0" | "bcnt1" | "ff0" | "ff1" | "flbit", _)) => (1, 2, 2),
        Some(("lshl" | "lshr" | "ashr" | "bfe" | "bitcmp0" | "bitcmp1", _)) => (2, 2, 1),
        _ => (2, 2, 2),
    }
}

/// Returns `(dst_dwords, [src0, src1, src2])` register widths for a VALU mnemonic.
pub(super) fn valu_dwords(mnemonic: &str) -> (u8, [u8; 3]) {
    match mnemonic {
        "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => (2, [1, 2, 2]),
        "v_ldexp_f64" | "v_trig_preop_f64" | "v_cmp_class_f64" | "v_cmpx_class_f64" => {
            (2, [2, 1, 2])
        }
        "v_mad_u64_u32" | "v_mad_i64_i32" => (2, [1, 1, 2]),
        "v_qsad_pk_u16_u8" | "v_mqsad_pk_u16_u8" => (2, [2, 1, 2]),
        "v_mqsad_u32_u8" => (4, [2, 1, 4]),
        "v_frexp_exp_i32_f64" => (1, [2; 3]),
        _ => {
            // Four-segment conversion mnemonics (`<prefix>_cvt_<dst>_<src>`) use distinct widths.
            if let Some((_, tail)) = mnemonic.split_once('_')
                && let Some(cvt_args) = tail.strip_prefix("cvt_")
                && let Some((dst_ty, src_ty)) = cvt_args.split_once('_')
                && !src_ty.contains('_')
            {
                let dst_w = type_dwords(dst_ty);
                let src_w = type_dwords(src_ty);
                return (dst_w, [src_w; 3]);
            }
            let width = type_dwords(mnemonic.rsplit('_').next().unwrap_or(""));
            (width, [width; 3])
        }
    }
}

fn packed_width(count: u8, half: bool) -> u8 {
    if half { count.div_ceil(2) } else { count }
}

/// The rightmost size token describes a transfer. Compare-and-swap supplies
/// both values in one range. D16 packs components into register pairs.
fn data_dwords(name: &str) -> u8 {
    let count = name
        .rsplit('_')
        .find_map(|token| match token {
            "dwordx16" => Some(16),
            "dwordx8" => Some(8),
            "dwordx4" | "xyzw" | "b128" => Some(4),
            "dwordx3" | "xyz" | "b96" => Some(3),
            "dwordx2" | "x2" | "xy" | "b64" | "u64" | "i64" | "f64" => Some(2),
            _ => None,
        })
        .unwrap_or(1);
    let values = if name.contains("cmpswap") { 2 } else { 1 };
    packed_width(count * values, name.contains("format_d16"))
}

/// Address dwords of an image opcode: offset, bias, compare, derivatives,
/// coordinates, then LOD/clamp/mip, packed in pairs with `a16`.
fn image_addr_dwords(name: &str, dim: u8, a16: bool) -> u8 {
    // (coordinates, derivatives per direction) for 1D 2D 3D CUBE 1D_ARRAY
    // 2D_ARRAY 2D_MSAA 2D_MSAA_ARRAY.
    const DIMS: [(u8, u8); 8] = [
        (1, 1),
        (2, 2),
        (3, 3),
        (3, 2),
        (2, 1),
        (3, 2),
        (3, 2),
        (4, 2),
    ];
    let (coords, grads) = DIMS[usize::from(dim & 7)];
    match name {
        "image_get_resinfo" => 1,
        "image_bvh_intersect_ray" | "image_bvh64_intersect_ray" => {
            let pointer = if name.starts_with("image_bvh64") {
                2
            } else {
                1
            };
            pointer + if a16 { 7 } else { 10 }
        }
        _ => {
            // A16 packs each derivative direction independently. Coordinates
            // and trailing LOD share a group, separate from whole-word inputs.
            let mut whole = 0;
            let mut trailing = coords;
            let mut gradients = 0;
            if name.starts_with("image_sample") || name.starts_with("image_gather4") {
                for arg in name.split('_').skip(2) {
                    match arg {
                        "c" | "b" | "o" => whole += 1,
                        "l" | "cl" => trailing += 1,
                        "cd" | "d" => gradients = 2 * packed_width(grads, a16),
                        _ => {}
                    }
                }
            } else {
                trailing += u8::from(name.contains("_mip"));
            }
            whole + gradients + packed_width(trailing, a16)
        }
    }
}
