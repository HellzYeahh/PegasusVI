//! The root signature of a host pipeline, laid out from what its stages'
//! translated programs bind: per stage, a block of root constants for its
//! user data, then its root constant views, shader resource views and
//! unordered access views in the program's order, then its static
//! samplers. Heaps are indexed directly by the shaders.
//!
//! The layout is decided first as plain entries; the D3D12 description,
//! whose tables point at their ranges, is only built to be serialized.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, PoisonError, RwLock};

use pegasus_shader::emit::{
    MAX_PROMOTED_CBVS, MAX_PROMOTED_GFX_RAW_CBVS, MAX_PROMOTED_VIEWS, PROMOTED_SPACE,
    PromotedBinding, PromotedKind, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_FAULTS, SLOT_TABLES,
    StaticSampler, USER_DATA_SPACE, sites,
};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, Result};

use super::{BindPlan, Lined, PromotedTablePlan, Shader, Stage, is_mesh_paired_stage, translation};

/// Maximum D3D12 root signature size in 32-bit DWORDs.
pub(super) const MAX_ROOT_DWORDS: u32 = 64;

/// One root parameter as the layout decides it.
#[derive(Clone, Copy)]
enum Entry {
    /// A stage's user data: this many root constants.
    UserData(u32),
    /// A root descriptor of this type at `(register, space)`.
    Root(D3D12_ROOT_PARAMETER_TYPE, u32, u32),
    /// A table of one view of this kind at `(register, space)`.
    OneView(D3D12_DESCRIPTOR_RANGE_TYPE, u32, u32),
    /// A compact multi-range promoted `space2` descriptor table pointing into
    /// `Layout::promoted_ranges[first_range..first_range + range_count]`.
    PromotedTable {
        first_range: usize,
        range_count: usize,
    },
}

/// A root signature's parameters, each with the stages that see it, and
/// its static samplers.
pub(super) struct Layout {
    entries: Vec<(Entry, D3D12_SHADER_VISIBILITY)>,
    promoted_ranges: Vec<D3D12_DESCRIPTOR_RANGE1>,
    samplers: Vec<D3D12_STATIC_SAMPLER_DESC>,
}

/// How a program's root view at `register` is bound. A table of one view
/// for the title's UAVs (a view of the buffer's host copy, whose size
/// bounds the shader's writes) and for our table lists (`SLOT_TABLES`,
/// bounded by the view of the scratch chunk). A root descriptor for
/// everything else: the title's root SRVs and constant views, at their
/// bytes in the host copy (`crate::draw`), and ours (the tables of strides
/// and of raw view shifts, the directory of title memory by address and
/// its fault notes, ray tracing's counts and position views).
fn entry_for(kind: D3D12_ROOT_PARAMETER_TYPE, register: u8) -> Entry {
    let ours_at_root = |register: u8| {
        register == SLOT_FAULTS
            || register == sites::SLOT_RT_COUNTS
            || crate::rt::is_positions_slot(register)
    };
    match kind {
        D3D12_ROOT_PARAMETER_TYPE_UAV if !ours_at_root(register) => Entry::OneView(
            D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            register.into(),
            ROOT_CBV_SPACE,
        ),
        D3D12_ROOT_PARAMETER_TYPE_SRV if register == SLOT_TABLES => Entry::OneView(
            D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            register.into(),
            ROOT_CBV_SPACE,
        ),
        _ => Entry::Root(kind, register.into(), ROOT_CBV_SPACE),
    }
}

fn entry_dwords(entry: Entry) -> u32 {
    match entry {
        Entry::UserData(dwords) => dwords,
        Entry::Root(..) => 2,
        Entry::OneView(..) | Entry::PromotedTable { .. } => 1,
    }
}

fn visibility_mask(seen_by: D3D12_SHADER_VISIBILITY) -> u8 {
    match seen_by {
        D3D12_SHADER_VISIBILITY_ALL => 0xFF,
        D3D12_SHADER_VISIBILITY_VERTEX => 0x01,
        D3D12_SHADER_VISIBILITY_HULL => 0x02,
        D3D12_SHADER_VISIBILITY_DOMAIN => 0x04,
        D3D12_SHADER_VISIBILITY_GEOMETRY => 0x08,
        D3D12_SHADER_VISIBILITY_PIXEL => 0x10,
        D3D12_SHADER_VISIBILITY_AMPLIFICATION => 0x20,
        D3D12_SHADER_VISIBILITY_MESH => 0x40,
        _ => 0xFF,
    }
}

fn promoted_range_type(kind: PromotedKind) -> D3D12_DESCRIPTOR_RANGE_TYPE {
    match kind {
        PromotedKind::Cbv => D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
        PromotedKind::Srv | PromotedKind::RawCbvSrv => D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        PromotedKind::Uav => D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
    }
}

fn promoted_table_sig_hash(seen_by: D3D12_SHADER_VISIBILITY, entries: &[PromotedBinding]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(seen_by.0 as u32 as u64);
    mix(entries.len() as u64);
    for b in entries {
        mix(u64::from(b.table_slot));
        mix(u64::from(b.table_dword));
        mix(b.kind as u64);
        mix(u64::from(b.register));
        mix(u64::from(b.dxil_shape));
        mix(u64::from(b.comp_ty));
        mix(u64::from(b.cbv_bytes));
    }
    h
}

/// Partitioned per-stage promoted bindings validated before cross-stage 64-DW arbitration.
struct StagePromoted {
    cbvs: Vec<PromotedBinding>,
    /// Graphics Direct Iron Root-Only `ByteAddressBuffer` SRVs (`t<reg>, space2`, never demoted).
    raw_cbv_srvs: Vec<PromotedBinding>,
    srvs: Vec<PromotedBinding>,
    uavs: Vec<PromotedBinding>,
}

impl StagePromoted {
    fn from_bindings(bindings: &[PromotedBinding]) -> Option<Self> {
        let mut cbvs = Vec::new();
        let mut raw_cbv_srvs = Vec::new();
        let mut srvs = Vec::new();
        let mut uavs = Vec::new();
        for &b in bindings {
            if b.table_dword % 8 != 0 {
                return None;
            }
            match b.kind {
                PromotedKind::Cbv => cbvs.push(b),
                PromotedKind::RawCbvSrv => raw_cbv_srvs.push(b),
                PromotedKind::Srv => srvs.push(b),
                PromotedKind::Uav => uavs.push(b),
            }
        }
        cbvs.sort_by_key(|b| b.register);
        raw_cbv_srvs.sort_by_key(|b| b.register);
        srvs.sort_by_key(|b| b.register);
        uavs.sort_by_key(|b| b.register);
        if cbvs.len() > MAX_PROMOTED_CBVS
            || raw_cbv_srvs.len() > MAX_PROMOTED_GFX_RAW_CBVS
            || srvs.len() + uavs.len() > MAX_PROMOTED_VIEWS
        {
            return None;
        }
        let has_dup =
            |slice: &[PromotedBinding]| slice.windows(2).any(|w| w[0].register == w[1].register);
        if has_dup(&cbvs) || has_dup(&raw_cbv_srvs) || has_dup(&srvs) || has_dup(&uavs) {
            return None;
        }
        // `RawCbvSrv` and texture `Srv` share `t<reg>, space2` — verify strict disjointness.
        if raw_cbv_srvs.iter().any(|r| {
            srvs.binary_search_by_key(&r.register, |s| s.register)
                .is_ok()
        }) {
            return None;
        }
        Some(Self {
            cbvs,
            raw_cbv_srvs,
            srvs,
            uavs,
        })
    }
}

/// Cross-stage 64-DW CBV demotion arbitration: returns the bitmask of kept
/// Tier-1 Direct Root CBVs (bit `i` set => kept as 2-DW Root CBV; cleared =>
/// demoted into that stage's 1-DW Tier-2 compact descriptor table), or `None`
/// if even demoting every CBV exceeds `MAX_ROOT_DWORDS` (64 DW).
fn arbitrate_promoted_cbvs(baseline_dwords: u32, stages: &[StagePromoted]) -> Option<u32> {
    if baseline_dwords > MAX_ROOT_DWORDS {
        return None;
    }
    let total_cbvs: usize = stages.iter().map(|s| s.cbvs.len()).sum();
    if total_cbvs > 16 {
        return None;
    }
    let mask_count = 1u32 << total_cbvs;
    let mut best: Option<((u32, u32, u32, u32), u32)> = None;

    for keep_mask in 0..mask_count {
        let mut extra_dw = 0u32;
        let mut kept_total = 0u32;
        let mut table_descs_total = 0u32;
        let mut priority_bits = 0u32;
        let mut bit_idx = 0usize;

        for st in stages {
            let mut r_s = 0u32;
            let mut d_s = 0u32;
            for _ in &st.cbvs {
                if ((keep_mask >> bit_idx) & 1) != 0 {
                    r_s += 1;
                    priority_bits |= 1u32 << (total_cbvs - 1 - bit_idx);
                } else {
                    d_s += 1;
                }
                bit_idx += 1;
            }
            let view_count = (st.srvs.len() + st.uavs.len()) as u32;
            let has_table = view_count > 0 || d_s > 0;
            extra_dw = extra_dw.saturating_add(2 * r_s + u32::from(has_table));
            kept_total += r_s;
            table_descs_total += view_count + d_s;
        }

        let total_dw = baseline_dwords.saturating_add(extra_dw);
        if total_dw > MAX_ROOT_DWORDS {
            continue;
        }
        let score = (
            kept_total,
            u32::MAX - table_descs_total,
            u32::MAX - total_dw,
            priority_bits,
        );
        if best.is_none_or(|(best_score, _)| score > best_score) {
            best = Some((score, keep_mask));
        }
    }

    best.map(|(_, mask)| mask)
}

/// A program's static sampler as the root signature holds it, at
/// register `register` for the stages `seen_by`.
fn static_sampler(
    sampler: &StaticSampler,
    register: u32,
    seen_by: D3D12_SHADER_VISIBILITY,
) -> D3D12_STATIC_SAMPLER_DESC {
    let [u, v, w] = sampler
        .address
        .map(|mode| D3D12_TEXTURE_ADDRESS_MODE(mode as i32));
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(sampler.filter as i32),
        AddressU: u,
        AddressV: v,
        AddressW: w,
        MipLODBias: sampler.mip_lod_bias,
        MaxAnisotropy: sampler.max_anisotropy,
        ComparisonFunc: D3D12_COMPARISON_FUNC(sampler.comparison as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(sampler.border as i32),
        MinLOD: sampler.min_lod,
        MaxLOD: sampler.max_lod,
        ShaderRegister: register,
        RegisterSpace: SAMPLER_SPACE,
        ShaderVisibility: seen_by,
    }
}

impl Layout {
    /// The layout of the stages' bindings, in their order, and each stage
    /// with where its bindings went. `None` if a stage is not translated or
    /// promoted bindings cannot fit within D3D12's 64-DW root budget.
    #[cfg(test)]
    pub(super) fn of(lineup: &[Lined]) -> Option<(Layout, Vec<Stage>)> {
        Self::of_mode(lineup, false)
    }

    /// Like [`Layout::of`], optionally forcing baseline (`space0`/`space1`)
    /// translation and layout.
    pub(super) fn of_mode(lineup: &[Lined], force_baseline: bool) -> Option<(Layout, Vec<Stage>)> {
        let mut layout = Layout {
            entries: Vec::new(),
            promoted_ranges: Vec::new(),
            samplers: Vec::new(),
        };
        let mut stages = Vec::with_capacity(lineup.len());
        let mut per_stage_promoted = Vec::with_capacity(lineup.len());
        let mut any_promoted = false;
        let mut baseline_dwords = 0u32;

        for &(shader, vis, quad) in lineup {
            let mesh_paired = is_mesh_paired_stage(lineup, vis);
            let runs = translation(shader, quad, force_baseline, mesh_paired)?;
            let program = &runs.host;
            let user_dw = program.user_data_dwords();
            baseline_dwords = baseline_dwords.saturating_add(user_dw);
            baseline_dwords = baseline_dwords.saturating_add(2 * program.root_cbvs.len() as u32);
            for &reg in &program.root_srvs {
                baseline_dwords = baseline_dwords
                    .saturating_add(entry_dwords(entry_for(D3D12_ROOT_PARAMETER_TYPE_SRV, reg)));
            }
            for &reg in &program.root_uavs {
                baseline_dwords = baseline_dwords
                    .saturating_add(entry_dwords(entry_for(D3D12_ROOT_PARAMETER_TYPE_UAV, reg)));
            }
            if !program.promoted.is_empty()
                && (force_baseline || quad || runs.from_override || !program.valid_promotions())
            {
                return None;
            }
            if !force_baseline && !program.promoted.is_empty() {
                any_promoted = true;
                per_stage_promoted.push(StagePromoted::from_bindings(&program.promoted)?);
            } else {
                per_stage_promoted.push(StagePromoted {
                    cbvs: Vec::new(),
                    raw_cbv_srvs: Vec::new(),
                    srvs: Vec::new(),
                    uavs: Vec::new(),
                });
            }
        }

        if !any_promoted {
            for &(shader, seen_by, quad) in lineup {
                let mesh_paired = is_mesh_paired_stage(lineup, seen_by);
                stages.push(layout.bind_baseline(
                    shader,
                    seen_by,
                    quad,
                    force_baseline,
                    mesh_paired,
                )?);
            }
            return Some((layout, stages));
        }

        // Graphics Direct Iron `RawCbvSrv` bindings are strictly Root-Only (2 DW each,
        // never demoted into a `PromotedTable`). If `baseline + raw_srv_dwords > 64`,
        // `arbitrate_promoted_cbvs` returns `None` and the caller falls back cleanly to baseline.
        let raw_srv_dwords: u32 = per_stage_promoted.iter().fold(0u32, |acc, st| {
            acc.saturating_add(2 * st.raw_cbv_srvs.len() as u32)
        });
        let keep_mask = arbitrate_promoted_cbvs(
            baseline_dwords.saturating_add(raw_srv_dwords),
            &per_stage_promoted,
        )?;
        let mut bit_idx = 0usize;
        let mut expected_promoted_count = 0usize;

        for (&(shader, seen_by, quad), sp) in lineup.iter().zip(per_stage_promoted.iter()) {
            let mesh_paired = is_mesh_paired_stage(lineup, seen_by);
            let mut stage = layout.bind_baseline(shader, seen_by, quad, false, mesh_paired)?;
            expected_promoted_count +=
                sp.cbvs.len() + sp.raw_cbv_srvs.len() + sp.srvs.len() + sp.uavs.len();

            for &raw_srv in &sp.raw_cbv_srvs {
                let param = layout.add(
                    Entry::Root(
                        D3D12_ROOT_PARAMETER_TYPE_SRV,
                        raw_srv.register,
                        PROMOTED_SPACE,
                    ),
                    seen_by,
                );
                stage.promoted_cbvs.push((raw_srv, param));
            }

            let mut demoted_cbvs = Vec::new();
            for &cbv in &sp.cbvs {
                let keep_root = ((keep_mask >> bit_idx) & 1) != 0;
                bit_idx += 1;
                if keep_root {
                    let param = layout.add(
                        Entry::Root(D3D12_ROOT_PARAMETER_TYPE_CBV, cbv.register, PROMOTED_SPACE),
                        seen_by,
                    );
                    stage.promoted_cbvs.push((cbv, param));
                } else {
                    demoted_cbvs.push(cbv);
                }
            }

            if !sp.srvs.is_empty() || !sp.uavs.is_empty() || !demoted_cbvs.is_empty() {
                let mut entries =
                    Vec::with_capacity(sp.srvs.len() + sp.uavs.len() + demoted_cbvs.len());
                entries.extend_from_slice(&sp.srvs);
                entries.extend_from_slice(&sp.uavs);
                entries.extend_from_slice(&demoted_cbvs);

                let first_range = layout.promoted_ranges.len();
                let mut idx = 0usize;
                while idx < entries.len() {
                    let head = entries[idx];
                    let mut run_len = 1u32;
                    while idx + (run_len as usize) < entries.len() {
                        let next = entries[idx + (run_len as usize)];
                        if next.kind == head.kind
                            && next.register == head.register.saturating_add(run_len)
                        {
                            run_len += 1;
                        } else {
                            break;
                        }
                    }
                    layout.promoted_ranges.push(D3D12_DESCRIPTOR_RANGE1 {
                        RangeType: promoted_range_type(head.kind),
                        NumDescriptors: run_len,
                        BaseShaderRegister: head.register,
                        RegisterSpace: PROMOTED_SPACE,
                        OffsetInDescriptorsFromTableStart: idx as u32,
                        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                            | D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE,
                    });
                    idx += run_len as usize;
                }
                let range_count = layout.promoted_ranges.len() - first_range;
                let param = layout.add(
                    Entry::PromotedTable {
                        first_range,
                        range_count,
                    },
                    seen_by,
                );
                let sig_hash = promoted_table_sig_hash(seen_by, &entries);
                let source_range =
                    crate::native_desc::ContiguousTableResolver::analyze_promoted_entries(&entries);
                stage.promoted_table = Some(PromotedTablePlan {
                    param,
                    entries,
                    source_range,
                    sig_hash,
                });
            }

            stages.push(stage);
        }

        // Strict self-verification: exact <= 64 DW budget, zero register overlap
        // across visible stages, and exact coverage of every reflected binding.
        let covered: usize = stages
            .iter()
            .map(|st| {
                st.promoted_cbvs.len()
                    + st.promoted_table
                        .as_ref()
                        .map_or(0, |plan| plan.entries.len())
            })
            .sum();
        if covered != expected_promoted_count
            || layout.total_dwords() > MAX_ROOT_DWORDS
            || !layout.verify_disjoint_registers()
        {
            return None;
        }

        Some((layout, stages))
    }

    /// Total root signature cost in 32-bit DWORDs (`<= 64` for valid D3D12 signatures).
    pub(super) fn total_dwords(&self) -> u32 {
        self.entries.iter().fold(0u32, |acc, &(entry, _)| {
            acc.saturating_add(entry_dwords(entry))
        })
    }

    /// Verifies that no two root parameters or descriptor ranges overlap on the
    /// same `(resource_class, space, register)` for any shared shader visibility.
    pub(super) fn verify_disjoint_registers(&self) -> bool {
        let mut occupied: HashMap<(u8, u32, u32), u8> = HashMap::new();
        let mut claim = |mask: u8, class: u8, space: u32, reg: u32| -> bool {
            let slot = occupied.entry((class, space, reg)).or_insert(0);
            if (*slot & mask) != 0 {
                return false;
            }
            *slot |= mask;
            true
        };

        for &(entry, seen_by) in &self.entries {
            let mask = visibility_mask(seen_by);
            match entry {
                Entry::UserData(_) => {
                    if !claim(mask, 0, USER_DATA_SPACE, 0) {
                        return false;
                    }
                }
                Entry::Root(kind, reg, space) => {
                    let class = match kind {
                        D3D12_ROOT_PARAMETER_TYPE_CBV => 0,
                        D3D12_ROOT_PARAMETER_TYPE_SRV => 1,
                        D3D12_ROOT_PARAMETER_TYPE_UAV => 2,
                        _ => return false,
                    };
                    if !claim(mask, class, space, reg) {
                        return false;
                    }
                }
                Entry::OneView(kind, reg, space) => {
                    let class = match kind {
                        D3D12_DESCRIPTOR_RANGE_TYPE_CBV => 0,
                        D3D12_DESCRIPTOR_RANGE_TYPE_SRV => 1,
                        D3D12_DESCRIPTOR_RANGE_TYPE_UAV => 2,
                        _ => return false,
                    };
                    if !claim(mask, class, space, reg) {
                        return false;
                    }
                }
                Entry::PromotedTable {
                    first_range,
                    range_count,
                } => {
                    let Some(ranges) = self
                        .promoted_ranges
                        .get(first_range..first_range + range_count)
                    else {
                        return false;
                    };
                    for r in ranges {
                        let class = match r.RangeType {
                            D3D12_DESCRIPTOR_RANGE_TYPE_CBV => 0,
                            D3D12_DESCRIPTOR_RANGE_TYPE_SRV => 1,
                            D3D12_DESCRIPTOR_RANGE_TYPE_UAV => 2,
                            _ => return false,
                        };
                        for offset in 0..r.NumDescriptors {
                            let Some(reg) = r.BaseShaderRegister.checked_add(offset) else {
                                return false;
                            };
                            if !claim(mask, class, r.RegisterSpace, reg) {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        true
    }

    /// How many root parameters and static samplers it has.
    #[cfg(test)]
    pub(super) fn counts(&self) -> (usize, usize) {
        let Layout {
            entries, samplers, ..
        } = self;
        (entries.len(), samplers.len())
    }

    /// Exposed promoted descriptor ranges for unit tests verifying sparse range splitting.
    #[cfg(test)]
    pub(super) fn promoted_ranges(&self) -> &[D3D12_DESCRIPTOR_RANGE1] {
        &self.promoted_ranges
    }

    /// Adds a parameter; its index.
    fn add(&mut self, entry: Entry, seen_by: D3D12_SHADER_VISIBILITY) -> u32 {
        self.entries.push((entry, seen_by));
        self.entries.len() as u32 - 1
    }

    fn bind_baseline(
        &mut self,
        shader: &Arc<Shader>,
        seen_by: D3D12_SHADER_VISIBILITY,
        quad_variant: bool,
        force_baseline: bool,
        mesh_paired: bool,
    ) -> Option<Stage> {
        let runs = translation(shader, quad_variant, force_baseline, mesh_paired)?;
        let program = &runs.host;
        let hash = shader.hash.as_str();
        let binds_structure = program
            .root_srvs
            .iter()
            .any(|&slot| sites::is_rtas_slot(slot));
        let in_sites_table = u64::from_str_radix(hash, 16).is_ok_and(sites::listed);
        let mut stage = Stage {
            shader: Arc::clone(shader),
            masked: quad_variant,
            baseline: force_baseline,
            mesh_paired,
            walks_by_sites: in_sites_table && !binds_structure,
            heap_holds_structures: program.uses_heap_rtas
                || crate::shader_replace::heap_structures(hash),
            bind_plan: BindPlan::of(runs),
            user_data: None,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            promoted_cbvs: Vec::new(),
            promoted_table: None,
        };
        let user_dwords = program.user_data_dwords();
        if user_dwords != 0 {
            let at = self.add(Entry::UserData(user_dwords), seen_by);
            stage.user_data = Some((at, user_dwords));
        }
        let views = [
            (
                D3D12_ROOT_PARAMETER_TYPE_CBV,
                &program.root_cbvs,
                &mut stage.root_cbvs,
            ),
            (
                D3D12_ROOT_PARAMETER_TYPE_SRV,
                &program.root_srvs,
                &mut stage.root_srvs,
            ),
            (
                D3D12_ROOT_PARAMETER_TYPE_UAV,
                &program.root_uavs,
                &mut stage.root_uavs,
            ),
        ];
        for (kind, registers, placed) in views {
            for &register in registers {
                placed.push((register, self.add(entry_for(kind, register), seen_by)));
            }
        }
        let samplers = program.static_samplers.iter().enumerate();
        self.samplers
            .extend(samplers.map(|(n, sampler)| static_sampler(sampler, n as u32, seen_by)));
        Some(stage)
    }

    /// The serialized root signature: input assembly allowed unless
    /// `compute`, both heaps indexed directly.
    pub(super) fn serialize(&self, compute: bool) -> Result<Vec<u8>> {
        // Every single-view range first, so that the tables can point into them.
        let ranges: Vec<D3D12_DESCRIPTOR_RANGE1> = self
            .entries
            .iter()
            .filter_map(|&(entry, _)| match entry {
                Entry::OneView(view_kind, register, space) => Some(D3D12_DESCRIPTOR_RANGE1 {
                    RangeType: view_kind,
                    NumDescriptors: 1,
                    BaseShaderRegister: register,
                    RegisterSpace: space,
                    OffsetInDescriptorsFromTableStart: 0,
                    Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                        | D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE,
                }),
                _ => None,
            })
            .collect();
        let mut tables = ranges.iter();
        let parameters: Vec<D3D12_ROOT_PARAMETER1> = self
            .entries
            .iter()
            .map(|&(entry, seen_by)| {
                let (kind, value) = match entry {
                    Entry::UserData(dwords) => (
                        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                        D3D12_ROOT_PARAMETER1_0 {
                            Constants: D3D12_ROOT_CONSTANTS {
                                Num32BitValues: dwords,
                                RegisterSpace: USER_DATA_SPACE,
                                ShaderRegister: 0,
                            },
                        },
                    ),
                    Entry::Root(kind, register, space) => (
                        kind,
                        D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                                RegisterSpace: space,
                                ShaderRegister: register,
                            },
                        },
                    ),
                    Entry::OneView(..) => (
                        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                        D3D12_ROOT_PARAMETER1_0 {
                            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                pDescriptorRanges: tables.next().map_or(std::ptr::null(), |r| r),
                                NumDescriptorRanges: 1,
                            },
                        },
                    ),
                    Entry::PromotedTable {
                        first_range,
                        range_count,
                    } => (
                        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                        D3D12_ROOT_PARAMETER1_0 {
                            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                pDescriptorRanges: self.promoted_ranges[first_range..].as_ptr(),
                                NumDescriptorRanges: range_count as u32,
                            },
                        },
                    ),
                };
                D3D12_ROOT_PARAMETER1 {
                    ParameterType: kind,
                    Anonymous: value,
                    ShaderVisibility: seen_by,
                }
            })
            .collect();
        let assembler = match compute {
            true => D3D12_ROOT_SIGNATURE_FLAG_NONE,
            false => D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        };
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    pParameters: parameters.as_ptr(),
                    NumParameters: parameters.len() as u32,
                    pStaticSamplers: self.samplers.as_ptr(),
                    NumStaticSamplers: self.samplers.len() as u32,
                    Flags: assembler
                        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
                        | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
                },
            },
        };
        let mut serialized: Option<ID3DBlob> = None;
        let mut complaint: Option<ID3DBlob> = None;
        // SAFETY: the description points at the parameters, ranges and
        // samplers, all alive for the call.
        let result = unsafe {
            D3D12SerializeVersionedRootSignature(&desc, &mut serialized, Some(&mut complaint))
        };
        if let Err(error) = result {
            if let Some(text) = complaint.as_ref().map(blob_bytes) {
                let text = String::from_utf8_lossy(text);
                tracing::warn!("host root signature: not serialized: {text}");
            }
            return Err(error);
        }
        let serialized = serialized.ok_or_else(windows::core::Error::empty)?;
        Ok(blob_bytes(&serialized).to_vec())
    }

    /// The root signature on `device`, with its serialized bytes.
    pub(super) fn make(
        &self,
        device: &ID3D12Device,
        compute: bool,
    ) -> Result<(ID3D12RootSignature, Vec<u8>)> {
        let bytes = self.serialize(compute)?;
        Ok((shared(device, &bytes)?, bytes))
    }
}

/// The bytes of a blob, borrowed from it.
fn blob_bytes(blob: &ID3DBlob) -> &[u8] {
    // SAFETY: the blob's own buffer, alive as long as the blob.
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    }
}

/// Root signatures made so far: by the device's address, then by their
/// serialized bytes.
type Made = HashMap<usize, HashMap<Box<[u8]>, ID3D12RootSignature>>;

/// The root signature `device` makes of `serialized`, made once per device
/// and serialized form and shared from then on: many title pipelines
/// translate to the same few root signatures, which the host would
/// otherwise make again each time. A failure is not kept.
///
/// Root signatures are free-threaded and never change once made (as
/// `make`'s `Pending` relies on); the binding marks the interface
/// `Send + Sync`. Keying by the device's address is sound although nothing
/// here holds the device: each root signature kept under an address is a
/// child of that device, and a device child holds a reference on its
/// device (`ID3D12DeviceChild::GetDevice` hands it back). Nothing is ever
/// removed, so a device with an entry lives as long as the process and its
/// address cannot pass to another device. The host itself makes one device
/// for the run (`crate::host::host`); a second one is a test's.
pub(super) fn shared(device: &ID3D12Device, serialized: &[u8]) -> Result<ID3D12RootSignature> {
    static MADE: LazyLock<RwLock<Made>> = LazyLock::new(|| RwLock::new(HashMap::new()));
    let device_key = device.as_raw() as usize;
    let table = MADE.read().unwrap_or_else(PoisonError::into_inner);
    let known = table
        .get(&device_key)
        .and_then(|by_bytes| by_bytes.get(serialized))
        .cloned();
    drop(table);
    if let Some(root) = known {
        return Ok(root);
    }
    // Made without the lock held: the driver may take its time.
    let seh_on = super::super::seh_guard::is_guard_enabled_for(
        crate::host::host_if_made().is_some_and(|h| h.is_nvidia()),
    );
    let root = super::super::seh_guard::create_root_signature_guarded(
        "CreateRootSignature(shared)",
        seh_on,
        || {
            // SAFETY: `serialized` is a whole serialized root signature.
            unsafe { device.CreateRootSignature(0, serialized) }
        },
    )?;
    let mut made = MADE.write().unwrap_or_else(PoisonError::into_inner);
    // Should another thread have made the same one meanwhile, the one kept
    // first is everyone's.
    let kept = made
        .entry(device_key)
        .or_default()
        .entry(Box::from(serialized))
        .or_insert(root);
    Ok(kept.clone())
}
