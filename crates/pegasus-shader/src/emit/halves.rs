//! Detection of descriptor-table buffer views accessed strictly as raw 16-bit
//! half-word payloads.
//!
//! GFX10 typed buffer loads/stores with `_d16_` pack two 16-bit elements per
//! VGPR, and full-width `buffer_load_format_{x,xy,xyz,xyzw}` results consumed
//! exclusively by FP16-unpacking VALU operations (`v_cvt_f32_f16` or
//! `v_fma_mix*` with `opsel_hi` set) carry raw 16-bit channels rather than
//! format-converted f32 values. Lowering such views through unsigned integer
//! handles and reporting their `(root_slot, table_dword)` entries via
//! [`super::super::HostShader::half_views`] allows the host to alias 16-bit
//! float/signed views to their unsigned counterparts without conversion loss.

use std::collections::BTreeSet;
use std::collections::HashSet;

use super::{Fields, Inst, Lower, Operand, Readers};
use super::{Reg, Role, RootType, Source};
use crate::ir;

/// Returns the channel count for a non-d16 typed `buffer_load_format_*` opcode.
fn typed_format_load_channels(mnemonic: &str) -> Option<u8> {
    match mnemonic.strip_prefix("buffer_load_format_")? {
        "x" => Some(1),
        "xy" => Some(2),
        "xyz" => Some(3),
        "xyzw" => Some(4),
        _ => None,
    }
}

/// Checks whether `inst` consumes `val` solely as a 16-bit float half operand.
fn consumes_value_as_half(inst: &Inst, val: ir::Value, active_reads: &[Reg]) -> bool {
    let Fields::Valu(ref valu) = inst.fields else {
        return false;
    };
    match inst.name() {
        "v_cvt_f32_f16" => true,
        "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
            !valu.src.iter().enumerate().any(|(slot, op)| {
                let Operand::Vector { reg, .. } = *op else {
                    return false;
                };
                let vreg = Reg::V(reg);
                let carries_val = active_reads.contains(&vreg)
                    && inst.reads.iter().any(|&(r, v)| r == vreg && v == val);
                let reads_full_f32 = (valu.opsel_hi >> slot) & 1 == 0;
                carries_val && reads_full_f32
            })
        }
        _ => false,
    }
}

/// Traverses SSA uses (including phis) of `root` using prebuilt `readers` and
/// returns `true` iff `root` has at least one operand read and every such read
/// interprets the register solely as a 16-bit half-float payload.
pub(in crate::emit::lower) fn read_only_as_halves_with(
    program: &ir::Program,
    readers: &Readers,
    root: ir::Value,
) -> bool {
    let mut saw_operand_read = false;
    let mut visited = HashSet::from([root]);
    let mut stack = vec![root];

    while let Some(cur) = stack.pop() {
        if let Some(downstream_phis) = readers.phis.get(&cur) {
            for &phi_result in downstream_phis {
                if visited.insert(phi_result) {
                    stack.push(phi_result);
                }
            }
        }

        let Some(use_sites) = readers.insts.get(&cur) else {
            continue;
        };
        let mut last_site: Option<(usize, usize)> = None;
        for &(blk_idx, inst_idx) in use_sites {
            let site = (blk_idx, inst_idx);
            if last_site == Some(site) {
                continue;
            }
            last_site = Some(site);

            let inst = &program.blocks[blk_idx].insts[inst_idx];
            let active_reads = crate::ir::operand_reads(program, inst);
            let is_operand = inst
                .reads
                .iter()
                .any(|&(r, v)| v == cur && active_reads.contains(&r));
            if !is_operand {
                continue;
            }

            saw_operand_read = true;
            if !consumes_value_as_half(inst, cur, &active_reads) {
                return false;
            }
        }
    }

    saw_operand_read
}

/// Aggregates fixed table descriptor slots and disqualifies any slot also
/// accessed in non-half mode or residing in a dynamically indexed table.
#[derive(Default)]
struct HalfTableAccumulator {
    half_only: BTreeSet<(u8, u32)>,
    mixed_or_full: BTreeSet<(u8, u32)>,
    dynamic_tables: HashSet<u8>,
}

impl HalfTableAccumulator {
    fn mark_dynamic_table(&mut self, root_slot: u8) {
        self.dynamic_tables.insert(root_slot);
    }

    fn record_slot(&mut self, place: (u8, u32), is_half_access: bool) {
        if is_half_access {
            self.half_only.insert(place);
        } else {
            self.mixed_or_full.insert(place);
        }
    }

    fn into_verified(mut self) -> BTreeSet<(u8, u32)> {
        self.half_only.retain(|entry| {
            !self.mixed_or_full.contains(entry) && !self.dynamic_tables.contains(&entry.0)
        });
        self.half_only
    }
}

impl<'a> Lower<'a> {
    /// Resolves a statically addressed descriptor-table load to
    /// `(root_param_slot, table_dword)`. Returns `None` for dynamic indexing,
    /// non-table roots, or control-flow-merged descriptors.
    pub(in crate::emit::lower) fn table_place(&self, source: &Source) -> Option<(u8, u32)> {
        let Source::Loaded { load, first } = source else {
            return None;
        };
        let addr = self.scalar.get(load)?;
        let param = self.x.native.layout.get(addr.param)?;
        if param.root != RootType::Table || addr.dynamic.is_some() {
            return None;
        }
        Some((param.slot, addr.offset / 4 + u32::from(*first)))
    }

    /// Returns whether all operand uses of `ssa_val` consume it as a 16-bit half.
    pub(in crate::emit::lower) fn read_only_as_halves(&self, ssa_val: ir::Value) -> bool {
        read_only_as_halves_with(self.x.p, self.readers, ssa_val)
    }

    /// Returns whether `instr` is a non-d16 typed `buffer_load_format_*` whose
    /// every written destination channel is read exclusively as 16-bit halves.
    pub(in crate::emit::lower) fn format_load_read_as_halves(&self, instr: &Inst) -> bool {
        let Fields::Buffer {
            data: Some(Operand::Vector { reg: base_v, .. }),
            ..
        } = instr.fields
        else {
            return false;
        };
        let Some(channels) = typed_format_load_channels(instr.name()) else {
            return false;
        };
        (0..channels).all(|lane| {
            instr
                .write(Reg::V(base_v + lane))
                .is_some_and(|val| self.read_only_as_halves(val))
        })
    }

    /// Returns whether `instr` transfers 16-bit half payloads through its view.
    pub(in crate::emit::lower) fn moves_halves(&self, instr: &Inst) -> bool {
        let mnemonic = instr.name();
        let is_d16_typed = mnemonic.starts_with("buffer_") && mnemonic.contains("_format_d16_");
        is_d16_typed || self.format_load_read_as_halves(instr)
    }

    /// Identifies all fixed descriptor-table slots exclusively accessed via
    /// 16-bit half transfers across the program.
    pub(in crate::emit::lower) fn places_read_as_halves(&self) -> BTreeSet<(u8, u32)> {
        let mut acc = HalfTableAccumulator::default();
        for desc in &self.x.res.descriptors {
            if desc.role == Role::Sampler {
                continue;
            }
            let site_inst = self
                .x
                .p
                .blocks
                .get(desc.site.0)
                .and_then(|blk| blk.insts.get(desc.site.1));
            let direct_half_use = matches!(desc.source, Source::Loaded { .. })
                && site_inst.is_some_and(|inst| self.moves_halves(inst));

            for leaf in desc.source.leaves() {
                let Source::Loaded { load: site_key, .. } = leaf else {
                    continue;
                };
                let Some(addr) = self.scalar.get(site_key) else {
                    continue;
                };
                if addr.dynamic.is_some() {
                    if let Some(param) = self.x.native.layout.get(addr.param)
                        && param.root == RootType::Table
                    {
                        acc.mark_dynamic_table(param.slot);
                    }
                    continue;
                }
                if let Some(slot_entry) = self.table_place(leaf) {
                    acc.record_slot(slot_entry, direct_half_use);
                }
            }
        }
        acc.into_verified()
    }

    /// Returns the verified half-only table slot for `(source, instr)` if eligible.
    pub(in crate::emit::lower) fn half_place(
        &self,
        source: &Source,
        instr: &Inst,
    ) -> Option<(u8, u32)> {
        let place = self.table_place(source)?;
        if self.halves_only.contains(&place) && self.moves_halves(instr) {
            Some(place)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::lower::computed_with_readers;

    fn scan_halves_bruteforce(prog: &ir::Program, target: ir::Value) -> bool {
        let mut any_read = false;
        let mut seen = HashSet::from([target]);
        let mut pending = vec![target];
        while let Some(cur) = pending.pop() {
            for blk in &prog.blocks {
                for phi in &blk.phis {
                    if phi.args.contains(&cur) && seen.insert(phi.value) {
                        pending.push(phi.value);
                    }
                }
                for inst in &blk.insts {
                    if !inst.reads.iter().any(|&(_, v)| v == cur) {
                        continue;
                    }
                    let op_regs = crate::ir::operand_reads(prog, inst);
                    let used_as_op = inst
                        .reads
                        .iter()
                        .any(|&(r, v)| v == cur && op_regs.contains(&r));
                    if !used_as_op {
                        continue;
                    }
                    any_read = true;
                    if !consumes_value_as_half(inst, cur, &op_regs) {
                        return false;
                    }
                }
            }
        }
        any_read
    }

    fn scan_computed_bruteforce(prog: &ir::Program, target: ir::Value, budget: u32) -> bool {
        const PASS_THROUGH: &[&str] = &[
            "s_mov_b32",
            "s_mov_b64",
            "v_mov_b32",
            "v_readfirstlane_b32",
            "v_readlane_b32",
            "v_writelane_b32",
            "v_cndmask_b32",
        ];
        for blk in &prog.blocks {
            for inst in &blk.insts {
                if !inst.reads.iter().any(|&(_, v)| v == target) {
                    continue;
                }
                let mn = inst.name();
                let is_scalar_or_valu = matches!(inst.fields, Fields::Sop { .. } | Fields::Valu(_));
                if !is_scalar_or_valu {
                    continue;
                }
                if PASS_THROUGH.contains(&mn) {
                    if budget > 0
                        && inst
                            .writes
                            .iter()
                            .any(|&(_, w)| scan_computed_bruteforce(prog, w, budget - 1))
                    {
                        return true;
                    }
                } else if !mn.starts_with("v_cmp") && !mn.starts_with("s_cmp") {
                    return true;
                }
            }
        }
        false
    }

    fn build_mixed_valu_program(chunks: usize) -> ir::Program {
        let mut isa = Vec::with_capacity(chunks * 6 + 1);
        for idx in 0..chunks {
            let base = ((idx * 3) % 28) as u32;
            let vsrc = 256 + base;
            // Three pairs: half-only conversion, float arithmetic, and vector compare.
            isa.push((0x3F << 25) | (base << 17) | (0x01 << 9));
            isa.push((0x3F << 25) | ((base + 1) << 17) | (0x0B << 9) | vsrc);
            isa.push((0x3F << 25) | (base << 17) | (0x01 << 9) | 1);
            isa.push((0x03 << 25) | ((base + 2) << 17) | (base << 9) | vsrc);
            isa.push((0x3F << 25) | (base << 17) | (0x01 << 9) | 2);
            isa.push((0x3E << 25) | (0x82 << 17) | (base << 9) | vsrc);
        }
        isa.push(0xBF81_0000);
        let bytes: Vec<u8> = isa.into_iter().flat_map(u32::to_le_bytes).collect();
        crate::ir::build(&bytes, false, 64).expect("synthetic IR build")
    }

    #[test]
    fn indexed_reader_lookups_agree_with_a_linear_scan() {
        let prog = build_mixed_valu_program(24);
        let index = Readers::from_program(&prog);
        let (mut half_t, mut half_f, mut comp_t, mut comp_f) = (false, false, false, false);

        for blk in &prog.blocks {
            for inst in &blk.insts {
                for &(_, val) in &inst.writes {
                    let ref_h = scan_halves_bruteforce(&prog, val);
                    let fast_h = read_only_as_halves_with(&prog, &index, val);
                    assert_eq!(fast_h, ref_h);
                    half_t |= fast_h;
                    half_f |= !fast_h;

                    let ref_c = scan_computed_bruteforce(&prog, val, 6);
                    let fast_c = computed_with_readers(&prog, &index, val, 6);
                    assert_eq!(fast_c, ref_c);
                    comp_t |= fast_c;
                    comp_f |= !fast_c;
                }
            }
        }
        assert!(half_t && half_f && comp_t && comp_f);
    }

    #[test]
    #[ignore = "benchmark"]
    fn time_indexed_reader_lookups() {
        use std::time::Instant;

        let prog = build_mixed_valu_program(340);
        let index = Readers::from_program(&prog);
        let probe_vals: Vec<ir::Value> = prog.blocks[0]
            .insts
            .iter()
            .filter_map(|inst| inst.writes.first().map(|&(_, v)| v))
            .take(256)
            .collect();

        let t_ref_h = Instant::now();
        let ref_h_hits: usize = probe_vals
            .iter()
            .filter(|&&v| scan_halves_bruteforce(&prog, v))
            .count();
        let dur_ref_h = t_ref_h.elapsed();

        let t_idx_h = Instant::now();
        let idx_h_hits: usize = probe_vals
            .iter()
            .filter(|&&v| read_only_as_halves_with(&prog, &index, v))
            .count();
        let dur_idx_h = t_idx_h.elapsed();
        assert_eq!(ref_h_hits, idx_h_hits);

        let t_ref_c = Instant::now();
        let ref_c_hits: usize = probe_vals
            .iter()
            .filter(|&&v| scan_computed_bruteforce(&prog, v, 6))
            .count();
        let dur_ref_c = t_ref_c.elapsed();

        let t_idx_c = Instant::now();
        let idx_c_hits: usize = probe_vals
            .iter()
            .filter(|&&v| computed_with_readers(&prog, &index, v, 6))
            .count();
        let dur_idx_c = t_idx_c.elapsed();
        assert_eq!(ref_c_hits, idx_c_hits);

        eprintln!(
            "halves ({} vals): scan={:.2}ms indexed={:.2}ms ({:.1}x) | computed ({} vals): scan={:.2}ms indexed={:.2}ms ({:.1}x)",
            probe_vals.len(),
            dur_ref_h.as_secs_f64() * 1e3,
            dur_idx_h.as_secs_f64() * 1e3,
            dur_ref_h.as_secs_f64() / dur_idx_h.as_secs_f64(),
            probe_vals.len(),
            dur_ref_c.as_secs_f64() * 1e3,
            dur_idx_c.as_secs_f64() * 1e3,
            dur_ref_c.as_secs_f64() / dur_idx_c.as_secs_f64(),
        );
    }
}
