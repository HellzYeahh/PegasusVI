//! Instruction text in AMD's SP3 assembly syntax.

use std::fmt::{self, Display, Write};

use super::fields::{Cache, Dpp, Fields, NULL, Operand, Valu};
use super::{Encoding, Instruction};

impl Instruction {
    /// The instruction in SP3 syntax, e.g. `v_add_f32 v1, 0.5, v8`.
    /// Branch targets are written `label_<byte offset>`.
    pub fn text(&self, wave64: bool) -> String {
        let (name, fields) = match self.name() {
            Some(op) => (op, self.fields_for(op, wave64)),
            None => ("?", self.fields_for("", wave64)),
        };
        let mut line = String::with_capacity(name.len() + 48);
        line.push_str(name);
        line.push(' ');
        self.write_fields(&mut line, name, &fields)
            .expect("formatting into a String cannot fail");
        if line.len() == name.len() + 1 {
            line.pop();
        }
        line
    }

    fn write_fields(&self, out: &mut String, name: &str, fields: &Fields) -> fmt::Result {
        match fields {
            Fields::Sop { dst, src, imm } => {
                let regs = dst.iter().chain(src);
                if let Some(k) = imm
                    && matches!(name, "s_setreg_b32" | "s_setreg_imm32_b32")
                {
                    hwreg(out, *k)?;
                    out.push_str(", ");
                    return registers(out, regs);
                }
                registers(out, regs)?;
                if let Some(k) = imm {
                    if dst.is_some() || !src.is_empty() {
                        out.push_str(", ");
                    }
                    match name {
                        "s_getreg_b32" => hwreg(out, *k)?,
                        "s_call_b64" => self.label(out, *k)?,
                        _ => write!(out, "0x{k:04x}")?,
                    }
                }
            }
            Fields::Sopp { imm } => match name {
                "s_barrier"
                | "s_code_end"
                | "s_endpgm"
                | "s_endpgm_saved"
                | "s_endpgm_ordered_ps_done"
                | "s_icache_inv"
                | "s_ttracedata"
                | "s_wakeup" => {}
                "s_waitcnt" => waitcnt(out, *imm)?,
                "s_sendmsg" | "s_sendmsghalt" => sendmsg(out, *imm)?,
                _ if name == "s_branch" || name.starts_with("s_cbranch_") => {
                    self.label(out, *imm)?
                }
                _ => write!(out, "0x{imm:04x}")?,
            },
            Fields::Smem {
                data,
                base,
                offset,
                soffset,
                cache,
            } => {
                if let Some(data) = data {
                    write!(out, "{data}, {base}, ")?;
                    if *offset == 0 {
                        write!(out, "{soffset}")?;
                    } else {
                        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
                            write!(out, "{soffset} offset:")?;
                        }
                        write!(out, "0x{:06x}", offset & 0x1f_ffff)?;
                    }
                }
                cache_flags(out, *cache, false);
            }
            Fields::Valu(v) => valu(out, name, v, self.encoding)?,
            Fields::Vintrp { dst, src, attr } => {
                write!(out, "{dst}, ")?;
                if let Operand::Const(param) = *src {
                    out.push_str(match param {
                        0 => "p10",
                        1 => "p20",
                        2 => "p0",
                        _ => "p?",
                    });
                } else {
                    write!(out, "{src}")?;
                }
                write!(out, ", {attr}")?;
            }
            Fields::Ds {
                dst,
                addr,
                data,
                offset0,
                offset1,
                gds,
            } => {
                registers(out, dst.iter().chain(addr).chain(data))?;
                if super::fields::ds_pair(name) {
                    displacement(out, "offset0", *offset0 as i32)?;
                    displacement(out, "offset1", *offset1 as i32)?;
                } else {
                    displacement(
                        out,
                        "offset",
                        u16::from_le_bytes([*offset0, *offset1]) as i32,
                    )?;
                }
                flag(out, *gds, " gds");
            }
            Fields::Buffer {
                data,
                addr,
                rsrc,
                soffset,
                offset,
                offen,
                idxen,
                format,
                lds,
                tfe,
                cache,
            } => {
                if let Some(data) = data {
                    write!(out, "{data}, {addr}, {rsrc}, {soffset}")?;
                    flag(out, *idxen, " idxen");
                    flag(out, *offen, " offen");
                    displacement(out, "offset", i32::from(*offset))?;
                    if let Some(fmt) = format {
                        buffer_format(out, *fmt)?;
                    }
                }
                cache_flags(out, *cache, false);
                flag(out, *lds, " lds");
                flag(out, *tfe, " tfe");
            }
            Fields::Image {
                data,
                addr,
                rsrc,
                sampler,
                dmask,
                dim,
                unorm,
                r128,
                a16,
                d16,
                tfe,
                lwe,
                cache,
            } => {
                write!(out, "{data}, ")?;
                if let [single] = addr.as_slice() {
                    write!(out, "{single}")?;
                } else {
                    out.push('[');
                    for (i, operand) in addr.iter().enumerate() {
                        if i != 0 {
                            out.push(',');
                        }
                        write!(out, "{operand}")?;
                    }
                    out.push(']');
                }
                write!(out, ", {rsrc}")?;
                if let Some(sampler) = sampler {
                    write!(out, ", {sampler}")?;
                }
                if *dmask != 1 {
                    write!(out, " dmask:0x{dmask:x}")?;
                }
                const DIMS: [&str; 8] = [
                    "1D",
                    "2D",
                    "3D",
                    "CUBE",
                    "1D_ARRAY",
                    "2D_ARRAY",
                    "2D_MSAA",
                    "2D_MSAA_ARRAY",
                ];
                out.push_str(" dim:SQ_RSRC_IMG_");
                out.push_str(DIMS[usize::from(*dim & 7)]);
                flag(out, *r128, " r128");
                flag(out, *unorm, " unorm");
                cache_flags(out, *cache, true);
                flag(out, *a16, " a16");
                flag(out, *d16, " d16");
                flag(out, *tfe, " tfe");
                flag(out, *lwe, " lwe");
            }
            Fields::Flat {
                dst,
                addr,
                data,
                saddr,
                offset,
                lds,
                cache,
            } => {
                if let Some(dst) = dst {
                    write!(out, "{dst}, ")?;
                }
                register_or_off(out, *addr)?;
                for operand in data.iter().chain(saddr) {
                    write!(out, ", {operand}")?;
                }
                displacement(out, "inst_offset", i32::from(*offset))?;
                cache_flags(out, *cache, false);
                flag(out, *lds, " lds");
            }
            Fields::Exp {
                target,
                src,
                compr,
                done,
                vm,
            } => {
                match *target {
                    0..=7 => write!(out, "mrt{target}")?,
                    8 => out.push_str("mrtz"),
                    9 => out.push_str("null"),
                    12..=15 => write!(out, "pos{}", target - 12)?,
                    20 => out.push_str("prim"),
                    32..=63 => write!(out, "param{}", target - 32)?,
                    _ => write!(out, "<target {target}>")?,
                }
                for channel in src {
                    out.push_str(", ");
                    register_or_off(out, *channel)?;
                }
                flag(out, *done, " done");
                flag(out, *compr, " compr");
                flag(out, *vm, " vm");
            }
        }
        Ok(())
    }

    fn label(&self, out: &mut String, imm: u16) -> fmt::Result {
        let next = self.offset as i64 + 4 * self.words.len() as i64;
        write!(out, "label_{:04X}", next + i64::from(imm as i16) * 4)
    }
}

impl Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Scalar { code, dwords } => match code {
                0..=105 => scalar_register(f, "s", code, dwords),
                106 if dwords == 2 => f.write_str("vcc"),
                106 => f.write_str("vcc_lo"),
                107 => f.write_str("vcc_hi"),
                108..=123 => scalar_register(f, "ttmp", code - 108, dwords),
                124 => f.write_str("m0"),
                NULL => f.write_str("null"),
                126 if dwords == 2 => f.write_str("exec"),
                126 => f.write_str("exec_lo"),
                _ => f.write_str("exec_hi"),
            },
            Self::Vector { reg, dwords: 1 } => write!(f, "v{reg}"),
            Self::Vector { reg, dwords } => {
                let last = u32::from(reg) + u32::from(dwords) - 1;
                write!(f, "v[{reg}:{last}]")
            }
            Self::Const(code) => inline_constant(f, code),
            Self::Literal(bits) => write!(f, "lit(0x{bits:08x})"),
            Self::Attr { index, chan, .. } => {
                let channel = b"xyzw"[usize::from(chan & 3)] as char;
                write!(f, "attr{index}.{channel}")
            }
        }
    }
}

fn scalar_register(f: &mut fmt::Formatter<'_>, bank: &str, first: u8, width: u8) -> fmt::Result {
    if width == 1 {
        write!(f, "{bank}{first}")
    } else {
        write!(f, "{bank}[{first}:{}]", first + width - 1)
    }
}

fn inline_constant(f: &mut fmt::Formatter<'_>, code: u8) -> fmt::Result {
    const FLOATS: [&str; 9] = [
        "0.5",
        "-0.5",
        "1.0",
        "-1.0",
        "2.0",
        "-2.0",
        "4.0",
        "-4.0",
        "0.15915494",
    ];
    f.write_str(match code {
        128..=192 => return write!(f, "{}", code - 128),
        193..=208 => return write!(f, "-{}", code - 192),
        235 => "src_shared_base",
        236 => "src_shared_limit",
        237 => "src_private_base",
        238 => "src_private_limit",
        239 => "src_pops_exiting_wave_id",
        240..=248 => FLOATS[usize::from(code - 240)],
        251 => "src_vccz",
        252 => "src_execz",
        253 => "src_scc",
        254 => "src_lds_direct",
        _ => return write!(f, "<src {code}>"),
    })
}

fn registers<'a>(out: &mut String, ops: impl Iterator<Item = &'a Operand>) -> fmt::Result {
    for (i, reg) in ops.enumerate() {
        if i != 0 {
            out.push_str(", ");
        }
        write!(out, "{reg}")?;
    }
    Ok(())
}

fn register_or_off(out: &mut String, reg: Option<Operand>) -> fmt::Result {
    if let Some(reg) = reg {
        write!(out, "{reg}")?;
    } else {
        out.push_str("off");
    }
    Ok(())
}

fn displacement(out: &mut String, name: &str, value: i32) -> fmt::Result {
    if value != 0 {
        write!(out, " {name}:{value}")?;
    }
    Ok(())
}

fn flag(out: &mut String, enabled: bool, text: &str) {
    if enabled {
        out.push_str(text);
    }
}

fn cache_flags(out: &mut String, cache: Cache, image: bool) {
    // A cache operation can have flags without any register operands.
    let Cache { glc, slc, dlc } = cache;
    if (glc || slc || dlc) && out.ends_with(' ') {
        out.pop();
    }
    flag(out, image && dlc, " dlc");
    flag(out, glc, " glc");
    flag(out, slc, " slc");
    flag(out, !image && dlc, " dlc");
}

fn hwreg(out: &mut String, imm: u16) -> fmt::Result {
    out.push_str("hwreg(");
    match imm & 63 {
        1 => out.push_str("HW_REG_MODE"),
        20 => out.push_str("HW_REG_SHADER_FLAT_SCRATCH_LO"),
        21 => out.push_str("HW_REG_SHADER_FLAT_SCRATCH_HI"),
        25 => out.push_str("HW_REG_POPS_PACKER"),
        id => write!(out, "{id}")?,
    }
    let first = (imm >> 6) & 31;
    let count = 1 + (imm >> 11);
    if (first, count) != (0, 32) {
        write!(out, ", {first}, {count}")?;
    }
    out.push(')');
    Ok(())
}

fn waitcnt(out: &mut String, imm: u16) -> fmt::Result {
    // The high two bits of vmcnt live above lgkmcnt.
    let counters = [
        ("vmcnt", (imm & 15) | ((imm >> 10) & 48), 63),
        ("expcnt", (imm >> 4) & 7, 7),
        ("lgkmcnt", (imm >> 8) & 63, 63),
    ];
    let mut active = counters.into_iter().filter(|&(_, value, max)| value != max);
    match (active.next(), active.next(), active.next()) {
        (Some((a, x, _)), Some((b, y, _)), None) => write!(out, "{a}({x}) & {b}({y})"),
        (Some((a, x, _)), None, _) => write!(out, "{a}({x})"),
        _ => write!(out, "0x{imm:04x}"),
    }
}

fn sendmsg(out: &mut String, imm: u16) -> fmt::Result {
    let message = imm & 15;
    let op = (imm >> 4) & 7;
    out.push_str("sendmsg(");
    match message {
        2 => out.push_str("MSG_GS"),
        3 => out.push_str("MSG_GS_DONE"),
        7 => out.push_str("MSG_ORDERED_PS_DONE"),
        9 => out.push_str("MSG_GS_ALLOC_REQ"),
        _ => write!(out, "{message}")?,
    }
    out.push_str(", ");
    match op {
        0 => out.push_str("GS_OP_NOP"),
        1 => out.push_str("GS_OP_CUT"),
        2 => out.push_str("GS_OP_EMIT"),
        3 => out.push_str("GS_OP_EMIT_CUT"),
        _ => write!(out, "{op}")?,
    }
    if (message, op) != (3, 0) {
        write!(out, ", {}", (imm >> 8) & 3)?;
    }
    out.push(')');
    Ok(())
}

fn buffer_format(out: &mut String, format: u8) -> fmt::Result {
    const NAMES: [&str; 78] = [
        "INVALID",
        "8_UNORM",
        "8_SNORM",
        "8_USCALED",
        "8_SSCALED",
        "8_UINT",
        "8_SINT",
        "16_UNORM",
        "16_SNORM",
        "16_USCALED",
        "16_SSCALED",
        "16_UINT",
        "16_SINT",
        "16_FLOAT",
        "8_8_UNORM",
        "8_8_SNORM",
        "8_8_USCALED",
        "8_8_SSCALED",
        "8_8_UINT",
        "8_8_SINT",
        "32_UINT",
        "32_SINT",
        "32_FLOAT",
        "16_16_UNORM",
        "16_16_SNORM",
        "16_16_USCALED",
        "16_16_SSCALED",
        "16_16_UINT",
        "16_16_SINT",
        "16_16_FLOAT",
        "10_11_11_UNORM",
        "10_11_11_SNORM",
        "10_11_11_USCALED",
        "10_11_11_SSCALED",
        "10_11_11_UINT",
        "10_11_11_SINT",
        "10_11_11_FLOAT",
        "11_11_10_UNORM",
        "11_11_10_SNORM",
        "11_11_10_USCALED",
        "11_11_10_SSCALED",
        "11_11_10_UINT",
        "11_11_10_SINT",
        "11_11_10_FLOAT",
        "10_10_10_2_UNORM",
        "10_10_10_2_SNORM",
        "10_10_10_2_USCALED",
        "10_10_10_2_SSCALED",
        "10_10_10_2_UINT",
        "10_10_10_2_SINT",
        "2_10_10_10_UNORM",
        "2_10_10_10_SNORM",
        "2_10_10_10_USCALED",
        "2_10_10_10_SSCALED",
        "2_10_10_10_UINT",
        "2_10_10_10_SINT",
        "8_8_8_8_UNORM",
        "8_8_8_8_SNORM",
        "8_8_8_8_USCALED",
        "8_8_8_8_SSCALED",
        "8_8_8_8_UINT",
        "8_8_8_8_SINT",
        "32_32_UINT",
        "32_32_SINT",
        "32_32_FLOAT",
        "16_16_16_16_UNORM",
        "16_16_16_16_SNORM",
        "16_16_16_16_USCALED",
        "16_16_16_16_SSCALED",
        "16_16_16_16_UINT",
        "16_16_16_16_SINT",
        "16_16_16_16_FLOAT",
        "32_32_32_UINT",
        "32_32_32_SINT",
        "32_32_32_FLOAT",
        "32_32_32_32_UINT",
        "32_32_32_32_SINT",
        "32_32_32_32_FLOAT",
    ];
    match NAMES.get(usize::from(format)) {
        Some(name) => write!(out, " format:[BUF_FMT_{name}]"),
        None => write!(out, " format:[{format}]"),
    }
}

fn valu(out: &mut String, name: &str, v: &Valu, encoding: Encoding) -> fmt::Result {
    registers(out, v.dst.iter().chain(&v.carry))?;
    let permute = name.starts_with("v_permlane");
    let mix = name.starts_with("v_fma_mix");
    // Interpolation prints the parameter before the attribute. Modifier
    // bits still index encoded slots, including the optional third input.
    let swap = name.starts_with("v_interp_") && v.src.len() > 1;
    for position in 0..v.src.len() {
        let slot = if swap && position < 2 {
            1 - position
        } else {
            position
        };
        let selected = |bits: u8| bits & (1 << slot) != 0;
        let low = selected(v.opsel);
        let high = selected(v.opsel_hi);
        let neg = selected(v.neg);
        let upper = selected(v.neg_hi);
        out.push_str(", ");

        // Write from the outermost modifier inward. Packed arithmetic
        // selects a pair of halves, whereas MIX selects one before abs.
        let mut close = 0;
        if encoding == Encoding::Vop3p && mix {
            flag(out, neg, "-");
            if upper {
                out.push_str("abs(");
                close += 1;
            }
            if high {
                out.push_str(if low { "sel_hi(" } else { "sel_lo(" });
                close += 1;
            }
        } else {
            let packed = encoding == Encoding::Vop3p;
            let selector = if packed {
                match (low, high) {
                    (false, true) => None,
                    (false, false) => Some("sel_lo("),
                    (true, true) => Some("sel_hi("),
                    (true, false) => Some("sel_hi_lo("),
                }
            } else {
                (low && !permute).then_some("sel_hi(")
            };
            if let Some(prefix) = selector {
                out.push_str(prefix);
                close += 1;
            }
            flag(out, neg && (!packed || upper), "-");
            if selected(v.abs) {
                out.push_str("abs(");
                close += 1;
            }
        }
        if v.sdwa.is_some_and(|s| selected(s.sext)) {
            out.push_str("sext(");
            close += 1;
        }
        write!(out, "{}", v.src[slot])?;
        for _ in 0..close {
            out.push(')');
        }
    }

    flag(
        out,
        matches!(v.src.first(), Some(Operand::Attr { high: true, .. })),
        " high",
    );
    if permute {
        flag(out, v.opsel & 1 != 0, " fi:1");
        flag(out, v.opsel & 2 != 0, " bound_ctrl:1");
    }
    // SDWA puts clamp before the output scale.
    flag(out, v.sdwa.is_some() && v.clamp, " clamp");
    out.push_str(["", " mul:2", " mul:4", " div:2"][usize::from(v.omod & 3)]);
    if let Some(s) = v.sdwa {
        let select = |code: u8| {
            [
                "BYTE_0", "BYTE_1", "BYTE_2", "BYTE_3", "WORD_0", "WORD_1", "DWORD", "?",
            ][usize::from(code & 7)]
        };
        if s.dst_sel != 6 {
            write!(out, " dst_sel:{}", select(s.dst_sel))?;
        }
        if s.dst_unused != 0 {
            let mode = ["UNUSED_PAD", "UNUSED_SEXT", "UNUSED_PRESERVE", "?"]
                [usize::from(s.dst_unused & 3)];
            write!(out, " dst_unused:{mode}")?;
        }
        for (slot, code) in s.src_sel.into_iter().enumerate() {
            if code != 6 {
                write!(out, " src{slot}_sel:{}", select(code))?;
            }
        }
    } else {
        flag(out, v.clamp, " clamp");
    }
    if let Some(dpp) = v.dpp {
        permutation(out, dpp)?;
    }
    Ok(())
}

fn permutation(out: &mut String, dpp: Dpp) -> fmt::Result {
    let fi = match dpp {
        Dpp::Lanes { sel, fi } => {
            out.push_str(" dpp8:");
            lane_list(out, sel, 3, 8);
            fi
        }
        Dpp::Row {
            ctrl,
            row_mask,
            bank_mask,
            bound_ctrl,
            fi,
        } => {
            let amount = ctrl & 15;
            match ctrl {
                0..=255 => {
                    out.push_str(" quad_perm:");
                    lane_list(out, ctrl.into(), 2, 4);
                }
                0x101..=0x10f => write!(out, " row_shl:{amount}")?,
                0x111..=0x11f => write!(out, " row_shr:{amount}")?,
                0x121..=0x12f => write!(out, " row_ror:{amount}")?,
                0x140 => out.push_str(" row_mirror"),
                0x141 => out.push_str(" row_half_mirror"),
                0x150..=0x15f => write!(out, " row_share:{amount}")?,
                0x160..=0x16f => write!(out, " row_xmask:{amount}")?,
                _ => write!(out, " dpp_ctrl:0x{ctrl:x}")?,
            }
            if row_mask != 15 {
                write!(out, " row_mask:0x{row_mask:x}")?;
            }
            if bank_mask != 15 {
                write!(out, " bank_mask:0x{bank_mask:x}")?;
            }
            flag(out, bound_ctrl, " bound_ctrl:1");
            fi
        }
    };
    flag(out, fi, " fi:1");
    Ok(())
}

fn lane_list(out: &mut String, mut bits: u32, width: u32, count: u8) {
    let mask = (1 << width) - 1;
    out.push('[');
    for lane in 0..count {
        if lane != 0 {
            out.push(',');
        }
        out.push(char::from(b'0' + (bits & mask) as u8));
        bits >>= width;
    }
    out.push(']');
}

#[cfg(test)]
mod tests {
    use super::super::instruction;
    use super::*;
    use Operand::{Literal, Scalar, Vector};

    fn decode(words: &[u32]) -> Instruction {
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let inst = instruction(&bytes, 0).unwrap();
        assert_eq!(inst.words, words);
        inst
    }

    fn vgpr(reg: u8) -> Operand {
        Vector { reg, dwords: 1 }
    }

    #[test]
    fn carry_and_condition_registers_follow_the_wave_size() {
        let short = decode(&[0x500c_1303]);
        let wide = decode(&[0xd528_1006, 0x103 | (255 << 9) | (18 << 18), 0x1234]);
        let cmpx = decode(&[0x7c24_1303]);
        for (wave64, dwords) in [(false, 1), (true, 2)] {
            let mask = |code| Scalar { code, dwords };
            let expected = |dst, carry, src| {
                Fields::Valu(Valu {
                    dst: Some(dst),
                    carry,
                    src,
                    ..Valu::default()
                })
            };
            assert_eq!(
                short.fields(wave64),
                expected(vgpr(6), Some(mask(106)), vec![vgpr(3), vgpr(9), mask(106)])
            );
            assert_eq!(
                wide.fields(wave64),
                expected(
                    vgpr(6),
                    Some(mask(16)),
                    vec![vgpr(3), Literal(0x1234), mask(18)]
                )
            );
            assert_eq!(
                cmpx.fields(wave64),
                expected(mask(126), None, vec![vgpr(3), vgpr(9)])
            );
        }
        assert_eq!(
            short.text(false),
            "v_add_co_ci_u32 v6, vcc_lo, v3, v9, vcc_lo"
        );
        assert_eq!(short.text(true), "v_add_co_ci_u32 v6, vcc, v3, v9, vcc");
        assert_eq!(
            wide.text(false),
            "v_add_co_ci_u32 v6, s16, v3, lit(0x00001234), s18"
        );
        assert_eq!(
            wide.text(true),
            "v_add_co_ci_u32 v6, s[16:17], v3, lit(0x00001234), s[18:19]"
        );
        assert_eq!(cmpx.text(false), "v_cmpx_eq_f32 exec_lo, v3, v9");
        assert_eq!(cmpx.text(true), "v_cmpx_eq_f32 exec, v3, v9");
    }

    #[test]
    fn sdwa_compare_overrides_exec_and_keeps_source_modifiers() {
        let cmp = decode(&[0x7c24_12f9, 0x368e_8c05]);
        for (wave64, dwords, text) in [
            (false, 1, "v_cmpx_eq_f32 s12, sext(s5), -abs(v9)"),
            (true, 2, "v_cmpx_eq_f32 s[12:13], sext(s5), -abs(v9)"),
        ] {
            let Fields::Valu(v) = cmp.fields(wave64) else {
                panic!()
            };
            assert_eq!(v.dst, Some(Scalar { code: 12, dwords }));
            assert_eq!(v.src, [Scalar { code: 5, dwords: 1 }, vgpr(9)]);
            assert_eq!(cmp.text(wave64), text);
        }
    }

    #[test]
    fn literal_slots_and_lane_controls_keep_sp3_order() {
        for (word, text) in [
            (0x400c_1303, "v_madmk_f32 v6, v3, lit(0xdeadbeef), v9"),
            (0x420c_1303, "v_madak_f32 v6, v3, v9, lit(0xdeadbeef)"),
        ] {
            assert_eq!(decode(&[word, 0xdead_beef]).text(false), text);
        }
        assert_eq!(
            decode(&[0x060c_12ea, 0xfac6_8803]).text(false),
            "v_add_f32 v6, v3, v9 dpp8:[0,1,2,3,4,5,6,7] fi:1"
        );
        assert_eq!(
            decode(&[0x060c_12fa, 0x5a0c_e403]).text(true),
            "v_add_f32 v6, v3, v9 quad_perm:[0,1,2,3] row_mask:0x5 bank_mask:0xa bound_ctrl:1 fi:1"
        );
        assert_eq!(
            decode(&[0xcc20_1104, 0x3c0a_0300]).text(false),
            "v_fma_mix_f32 v4, -abs(sel_lo(v0)), sel_hi(v1), v2"
        );
        assert_eq!(
            decode(&[0xd75a_0004, 0x185 | (0x102 << 9) | (0x103 << 18)]).text(true),
            "v_interp_p2_f16 v4, v2, attr5.z, v3 high"
        );
    }

    #[test]
    fn image_packing_and_segment_offsets_keep_their_distinct_widths() {
        let image = decode(&[0xf2ef_bf94, 0xc082_0507, 0x0b0a_0908, 0x000e_0d0c]);
        assert_eq!(
            image.text(false),
            concat!(
                "image_sample_c_d_cl_o v[5:7], [v7,v8,v9,v10,v11,v12,v13,v14], ",
                "s[8:11], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_3D r128 unorm dlc glc slc a16 d16 tfe lwe"
            )
        );
        let atomic = decode(&[0xdd45_8ffc, 0x047d_0801]);
        assert_eq!(
            atomic.text(true),
            "global_atomic_cmpswap_x2 v[4:5], v[1:2], v[8:11], null inst_offset:-4 glc"
        );
    }

    #[test]
    fn control_immediates_use_split_counters_and_signed_branch_targets() {
        assert_eq!(
            decode(&[0xbf8c_8f7f]).text(true),
            "s_waitcnt vmcnt(47) & lgkmcnt(15)"
        );
        assert_eq!(
            decode(&[0xbf82_fffe]).text(false),
            "s_branch label_FFFFFFFFFFFFFFFC"
        );
    }
}
