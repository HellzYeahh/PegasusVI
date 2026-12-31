//! Clean-room PegasusVI Per-Shader Algorithmic Tunings & Retail Shader Corrections (`tunings`).
//!
//! Every tuning is:
//! - **Structurally matched** (with optional retail hash scoping for known RAGE shader families),
//! - **Bit-exact** (or exact broadphase/wave-parallel algebraic equivalence),
//! - **Wave32 + Wave64 portable** (dynamically querying `dx.op.waveGetLaneCount` / `waveGetLaneIndex`),
//! - **Occupancy-guarded** (`estimate_peak_vgprs <= MAX_TUNING_VGPRS = 144`), and
//! - **Individually toggleable** via `PEGASUS_TUNING_MASK` (`TUNING_*`) and
//!   `PEGASUS_CORRECTIONS_MASK` (`FIX_*`) for surgical A/B benchmarking.

pub mod corrections;
pub mod hair_search;
pub mod hair_shapes;
pub mod micro_passes;
pub mod ray_jobs;
pub mod step_reads;
pub mod sun_march;

use super::bitcode::compiler61::C61Dom;
use super::bitcode::{Module, Op, Term, successors};
use super::shader::Shader;
use crate::emit::{
    TUNING_EARLY_READS, TUNING_HAIR_SEARCH, TUNING_HAIR_SHAPES, TUNING_ONE_FILL, TUNING_ONE_LEVEL,
    TUNING_ONE_TEXEL, TUNING_RAY_JOBS, TUNING_STEP_READS, TUNING_SUN_MARCH,
};

/// Hardware VGPR occupancy cliff threshold enforced by all latency-hiding tunings
/// (matches RDNA2/Blackwell 144-VGPR wave-occupancy knee).
pub const MAX_TUNING_VGPRS: usize = 144;

/// Summary of which per-shader tunings fired on a shader module.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TuningReport {
    pub sun_march: bool,
    pub step_reads: bool,
    pub ray_jobs: bool,
    pub hair_search: bool,
    pub hair_shapes: bool,
    pub early_reads: bool,
    pub one_fill: bool,
    pub one_level: bool,
    pub one_texel: bool,
}

impl TuningReport {
    #[inline]
    pub fn any(self) -> bool {
        self.sun_march
            || self.step_reads
            || self.ray_jobs
            || self.hair_search
            || self.hair_shapes
            || self.early_reads
            || self.one_fill
            || self.one_level
            || self.one_texel
    }
}

/// Natural loop descriptor shared across tuning passes.
pub(crate) struct NaturalLoop {
    pub header: usize,
    pub preheader: Option<usize>,
    pub latches: Vec<usize>,
    pub exit_blocks: Vec<usize>,
    pub members: Vec<bool>,
}

/// Discovers all natural single-header loops in `m` ordered from outermost to innermost.
pub(crate) fn find_natural_loops(m: &Module) -> Vec<NaturalLoop> {
    let nb = m.blocks.len();
    if nb == 0 {
        return Vec::new();
    }
    let dl = C61Dom::build(m);
    if dl.order.is_empty() {
        return Vec::new();
    }
    let mut by_hdr: Vec<(usize, Vec<usize>, Vec<bool>)> = Vec::new();
    for &latch in &dl.order {
        for &hdr in successors(m.blocks[latch].term).iter() {
            if dl.dominates(hdr, latch) {
                let mut members = vec![false; nb];
                members[hdr] = true;
                let mut work = Vec::new();
                if !members[latch] {
                    members[latch] = true;
                    work.push(latch);
                }
                while let Some(u) = work.pop() {
                    for &p in &dl.preds[u] {
                        if !members[p] {
                            members[p] = true;
                            work.push(p);
                        }
                    }
                }
                if let Some((_, latches, existing)) = by_hdr.iter_mut().find(|(h, _, _)| *h == hdr)
                {
                    if !latches.contains(&latch) {
                        latches.push(latch);
                    }
                    for (e, mem) in existing.iter_mut().zip(members) {
                        *e |= mem;
                    }
                } else {
                    by_hdr.push((hdr, vec![latch], members));
                }
            }
        }
    }
    by_hdr.sort_by_key(|(hdr, _, _)| dl.depth[*hdr]);

    let mut out = Vec::with_capacity(by_hdr.len());
    for (header, latches, members) in by_hdr {
        let outside_preds: Vec<usize> = dl.preds[header]
            .iter()
            .copied()
            .filter(|&p| !members[p])
            .collect();
        let preheader = (outside_preds.len() == 1
            && matches!(m.blocks[outside_preds[0]].term, Some(Term::Br(dst)) if dst == header))
        .then_some(outside_preds[0]);

        let mut exit_blocks = Vec::new();
        for (bi, &in_l) in members.iter().enumerate() {
            if !in_l {
                continue;
            }
            for &succ in successors(m.blocks[bi].term).iter() {
                if !members[succ] && !exit_blocks.contains(&succ) {
                    exit_blocks.push(succ);
                }
            }
        }
        out.push(NaturalLoop {
            header,
            preheader,
            latches,
            exit_blocks,
            members,
        });
    }
    out
}

/// Checks if instruction `id` is a read-only texture sample or load (`sampleLevel`/`textureLoad`).
#[inline]
pub(crate) fn is_readonly_tex_fetch(m: &Module, id: u32) -> bool {
    let Op::Call(fid, _) = m.insts[id as usize].op else {
        return false;
    };
    let name = m.funcs[fid as usize].name.as_str();
    name.starts_with("dx.op.sampleLevel.")
        || name.starts_with("dx.op.textureLoad.")
        || name.starts_with("dx.op.sampleGrad.")
}

/// Checks whether a hash matches a known target table (or `prog_hash == 0` for structural
/// synthetic / hash-agnostic invocation).
#[inline]
pub(crate) fn hash_in_scope(prog_hash: u64, known_hashes: &[u64]) -> bool {
    prog_hash == 0 || known_hashes.contains(&prog_hash)
}

/// Collects all `V::Inst` instruction IDs defined inside `members` blocks.
pub(crate) fn loop_defined_insts(m: &Module, members: &[bool]) -> Vec<bool> {
    let mut def = vec![false; m.insts.len()];
    for (bi, &in_l) in members.iter().enumerate() {
        if !in_l {
            continue;
        }
        for &id in m.blocks[bi].phis.iter().chain(&m.blocks[bi].body) {
            def[id as usize] = true;
        }
    }
    def
}

/// Runs all enabled per-shader algorithmic tunings on `shader` (each individually gated by
/// `shader.m.opt_tuning_mask` and VGPR occupancy guard `<= MAX_TUNING_VGPRS`).
pub(crate) fn apply_tunings(shader: &mut Shader) -> TuningReport {
    let mask = shader.m.opt_tuning_mask;
    if mask == 0 {
        return TuningReport::default();
    }
    let prog_hash = shader.prog_hash;
    let mut report = TuningReport::default();

    if mask & TUNING_SUN_MARCH != 0 {
        report.sun_march = sun_march::apply(shader, prog_hash);
    }
    if mask & TUNING_STEP_READS != 0 {
        report.step_reads = step_reads::apply(shader, prog_hash);
    }
    if mask & TUNING_RAY_JOBS != 0 {
        report.ray_jobs = ray_jobs::apply(shader, prog_hash);
    }
    if mask & TUNING_HAIR_SEARCH != 0 {
        report.hair_search = hair_search::apply(shader, prog_hash);
    }
    if mask & TUNING_HAIR_SHAPES != 0 {
        report.hair_shapes = hair_shapes::apply(shader, prog_hash);
    }
    if mask & TUNING_ONE_FILL != 0 {
        report.one_fill = micro_passes::apply_one_fill(shader, prog_hash);
    }
    if mask & TUNING_ONE_LEVEL != 0 {
        report.one_level = micro_passes::apply_one_level(shader, prog_hash);
    }
    if mask & TUNING_ONE_TEXEL != 0 {
        report.one_texel = micro_passes::apply_one_texel(shader, prog_hash);
    }
    if mask & TUNING_EARLY_READS != 0 {
        report.early_reads = micro_passes::apply_early_reads(shader, prog_hash);
    }
    report
}
