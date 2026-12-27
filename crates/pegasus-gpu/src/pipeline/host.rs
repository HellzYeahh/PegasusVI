//! Host D3D12 pipeline construction combining translated shaders, root
//! signatures (`root`), subobject streams (`stream`), disk PSO blob caching
//! (`blobs`), SEH driver-compiler guarding (`seh_guard`), `space2` promoted
//! descriptor plans + asynchronous baseline fallbacks, and Phase 4
//! `MegaIndirect` opaque draw metadata classification.

use std::ffi::{CStr, CString};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR};

use super::{Shader, Translated, blobs};
use crate::host::{Host, host};

mod root;
mod stream;

/// Owned snapshot of graphics subobjects decoded from a console pipeline stream.
/// Omitted subobjects inherit canonical D3D12 defaults.
pub(crate) struct TitleGraphics {
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
    sample_mask: u32,
    depth_bounds: bool,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    blend: D3D12_BLEND_DESC,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    /// Input element descriptors whose `SemanticName` pointers borrow `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
}

// SAFETY: `inputs` borrows immutable heap buffers owned by `names`; read-only after creation.
unsafe impl Send for TitleGraphics {}
// SAFETY: Shared read-only after creation.
unsafe impl Sync for TitleGraphics {}

impl Default for TitleGraphics {
    fn default() -> Self {
        let rt_blend = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };

        let stencil_nop = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };

        let depth = D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: true.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
            DepthFunc: D3D12_COMPARISON_FUNC_LESS,
            StencilReadMask: u8::MAX,
            StencilWriteMask: u8::MAX,
            FrontFace: stencil_nop,
            BackFace: stencil_nop,
            ..Default::default()
        };

        let rasterizer = D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_BACK,
            DepthClipEnable: true.into(),
            ..Default::default()
        };

        let blend = D3D12_BLEND_DESC {
            RenderTarget: [rt_blend; 8],
            ..Default::default()
        };

        let mut g = Self {
            blend,
            rasterizer,
            depth,
            sample_mask: u32::MAX,
            depth_bounds: false,
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            inputs: Vec::new(),
            names: Vec::new(),
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC::default(),
        };
        g.samples.Count = 1;
        g
    }
}

/// Returns `true` for integer render target DXGI formats that forbid D3D12 blending.
fn integer_format(fmt: DXGI_FORMAT) -> bool {
    // Unsigned integer formats (8, 16, 32, 10-10-10-2 bpc) and signed integer formats (8, 16, 32 bpc).
    const UINT_RT_FORMATS: [DXGI_FORMAT; 11] = [
        DXGI_FORMAT_R8_UINT,
        DXGI_FORMAT_R8G8_UINT,
        DXGI_FORMAT_R8G8B8A8_UINT,
        DXGI_FORMAT_R10G10B10A2_UINT,
        DXGI_FORMAT_R16_UINT,
        DXGI_FORMAT_R16G16_UINT,
        DXGI_FORMAT_R16G16B16A16_UINT,
        DXGI_FORMAT_R32_UINT,
        DXGI_FORMAT_R32G32_UINT,
        DXGI_FORMAT_R32G32B32_UINT,
        DXGI_FORMAT_R32G32B32A32_UINT,
    ];
    const SINT_RT_FORMATS: [DXGI_FORMAT; 10] = [
        DXGI_FORMAT_R8_SINT,
        DXGI_FORMAT_R8G8_SINT,
        DXGI_FORMAT_R8G8B8A8_SINT,
        DXGI_FORMAT_R16_SINT,
        DXGI_FORMAT_R16G16_SINT,
        DXGI_FORMAT_R16G16B16A16_SINT,
        DXGI_FORMAT_R32_SINT,
        DXGI_FORMAT_R32G32_SINT,
        DXGI_FORMAT_R32G32B32_SINT,
        DXGI_FORMAT_R32G32B32A32_SINT,
    ];
    UINT_RT_FORMATS.contains(&fmt) || SINT_RT_FORMATS.contains(&fmt)
}

/// Strips color blending from integer render target slots (ignored on console,
/// rejected with `E_INVALIDARG` on host D3D12 / vkd3d-proton).
fn host_blend(src: &D3D12_BLEND_DESC, formats: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let rt_count = (formats.NumRenderTargets as usize).min(8);
    let uniform = !src.IndependentBlendEnable.as_bool();
    let needs_patch = (0..rt_count).any(|i| {
        let slot = if uniform { 0 } else { i };
        integer_format(formats.RTFormats[i]) && src.RenderTarget[slot].BlendEnable.as_bool()
    });
    let mut out = *src;
    if needs_patch {
        if uniform {
            out.IndependentBlendEnable = true.into();
            out.RenderTarget = [src.RenderTarget[0]; 8];
        }
        for i in 0..rt_count {
            if integer_format(formats.RTFormats[i]) {
                out.RenderTarget[i].BlendEnable = false.into();
            }
        }
    }
    out
}

#[inline]
fn map_host_format(console_fmt: u32) -> DXGI_FORMAT {
    DXGI_FORMAT(crate::resource::pc_format(console_fmt) as i32)
}

const SUB_BLEND: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND.0 as u32;
const SUB_SAMPLE_MASK: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK.0 as u32;
const SUB_RASTERIZER: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER.0 as u32;
const SUB_DEPTH: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL.0 as u32;
const SUB_INPUT_LAYOUT: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0 as u32;
const SUB_STRIP_CUT: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE.0 as u32;
const SUB_TOPOLOGY: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY.0 as u32;
const SUB_TARGETS: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS.0 as u32;
const SUB_DEPTH_FMT: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT.0 as u32;
const SUB_SAMPLES: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC.0 as u32;
const SUB_DEPTH1: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32;

impl TitleGraphics {
    /// Decodes one graphics subobject from a title pipeline state stream.
    ///
    /// # Safety
    /// `raw_sub` must point to a complete subobject matching `sub_type`.
    pub(crate) unsafe fn read(&mut self, sub_type: u32, raw_sub: *const u8) -> bool {
        // SAFETY: Caller verified full subobject footprint for `sub_type`.
        unsafe {
            let body = raw_sub.add(4);
            match sub_type {
                SUB_BLEND => self.blend = body.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                SUB_SAMPLE_MASK => self.sample_mask = body.cast::<u32>().read_unaligned(),
                SUB_RASTERIZER => {
                    self.rasterizer = body.cast::<D3D12_RASTERIZER_DESC>().read_unaligned()
                }
                SUB_DEPTH => {
                    self.depth = body.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                SUB_DEPTH1 => {
                    let ext = body.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = ext.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: ext.DepthEnable,
                        DepthWriteMask: ext.DepthWriteMask,
                        DepthFunc: ext.DepthFunc,
                        StencilEnable: ext.StencilEnable,
                        StencilReadMask: ext.StencilReadMask,
                        StencilWriteMask: ext.StencilWriteMask,
                        FrontFace: ext.FrontFace,
                        BackFace: ext.BackFace,
                    };
                }
                SUB_INPUT_LAYOUT => {
                    let il_ptr = raw_sub.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>();
                    let il = il_ptr.read_unaligned();
                    if il.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elems =
                        std::slice::from_raw_parts(il.pInputElementDescs, il.NumElements as usize);
                    let mut names = Vec::with_capacity(elems.len());
                    let mut rows = Vec::with_capacity(elems.len());
                    for el in elems {
                        names.push(CStr::from_ptr(el.SemanticName.0.cast()).to_owned());
                        rows.push([
                            el.SemanticIndex,
                            el.Format.0 as u32,
                            el.InputSlot,
                            el.AlignedByteOffset,
                            el.InputSlotClass.0 as u32,
                            el.InstanceDataStepRate,
                        ]);
                    }
                    self.lay_out_inputs(names, rows);
                }
                SUB_STRIP_CUT => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(body.cast::<i32>().read_unaligned());
                }
                SUB_TOPOLOGY => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(body.cast::<i32>().read_unaligned());
                }
                SUB_TARGETS => {
                    let mut arr = body.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for rt in &mut arr.RTFormats {
                        let mapped =
                            crate::resource::target_format(crate::resource::pc_format(rt.0 as u32));
                        *rt = DXGI_FORMAT(mapped as i32);
                    }
                    self.targets = arr;
                }
                SUB_DEPTH_FMT => {
                    self.depth_format = map_host_format(body.cast::<u32>().read_unaligned());
                }
                SUB_SAMPLES => self.samples = body.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    /// Populates `inputs` and owns `semantics` so `SemanticName` pointers stay valid.
    pub(crate) fn lay_out_inputs(
        &mut self,
        semantics: Vec<CString>,
        rows: impl IntoIterator<Item = [u32; 6]>,
    ) {
        self.inputs = semantics
            .iter()
            .zip(rows)
            .map(
                |(name, [sem_idx, fmt, slot, off, cls, step])| D3D12_INPUT_ELEMENT_DESC {
                    SemanticName: PCSTR(name.as_ptr().cast()),
                    SemanticIndex: sem_idx,
                    Format: map_host_format(fmt),
                    InputSlot: slot,
                    AlignedByteOffset: off,
                    InputSlotClass: D3D12_INPUT_CLASSIFICATION(cls as i32),
                    InstanceDataStepRate: step,
                },
            )
            .collect();
        self.names = semantics;
    }

    /// Canonical textual serialization of graphics state used in PSO disk keys.
    /// Format is pinned across runs by `creation_pins` and `pinned_tests`.
    pub(crate) fn describe(&self) -> String {
        let elem_strs: Vec<String> = self
            .names
            .iter()
            .zip(&self.inputs)
            .map(|(sem, el)| {
                format!(
                    "{sem:?} {} {} {} {} {} {}",
                    el.SemanticIndex,
                    el.Format.0,
                    el.InputSlot,
                    el.AlignedByteOffset,
                    el.InputSlotClass.0,
                    el.InstanceDataStepRate,
                )
            })
            .collect();
        let mut out = format!(
            "{:?} {} {:?} {:?}",
            self.blend, self.sample_mask, self.rasterizer, self.depth
        );
        if self.depth_bounds {
            out.push_str(" depth-bounds");
        }
        let _ = write!(
            out,
            " {elem_strs:?} {} {} {:?} {} {:?}",
            self.strip_cut.0, self.topology.0, self.targets, self.depth_format.0, self.samples
        );
        out
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthBoundsTestEnable: self.depth_bounds.into(),
            DepthEnable: self.depth.DepthEnable,
            DepthWriteMask: self.depth.DepthWriteMask,
            DepthFunc: self.depth.DepthFunc,
            StencilEnable: self.depth.StencilEnable,
            StencilReadMask: self.depth.StencilReadMask,
            StencilWriteMask: self.depth.StencilWriteMask,
            FrontFace: self.depth.FrontFace,
            BackFace: self.depth.BackFace,
        }
    }

    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0u32, |mask, el| mask | (1u32 << el.InputSlot.min(31)))
    }

    fn elements(&self) -> Vec<Input> {
        let mut cursor = [0u32; 32];
        let mut out = Vec::with_capacity(self.inputs.len());
        for el in &self.inputs {
            let slot = el.InputSlot.min(31);
            let fmt = el.Format.0 as u32;
            let offset = if el.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                cursor[slot as usize]
            } else {
                el.AlignedByteOffset
            };
            let stride = crate::resource::element(fmt).map_or(0, |(b, _)| b as u32);
            cursor[slot as usize] = offset + stride;
            out.push(Input {
                per_instance: el.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                format: fmt,
                offset,
                slot,
            });
        }
        out
    }

    fn clone_state(&self) -> Self {
        let names = self.names.clone();
        let inputs = self
            .inputs
            .iter()
            .zip(&names)
            .map(|(el, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                ..*el
            })
            .collect();
        Self {
            topology: self.topology,
            targets: self.targets,
            depth_format: self.depth_format,
            samples: self.samples,
            sample_mask: self.sample_mask,
            depth_bounds: self.depth_bounds,
            strip_cut: self.strip_cut,
            blend: self.blend,
            rasterizer: self.rasterizer,
            depth: self.depth,
            inputs,
            names,
        }
    }
}

/// Decoded vertex input attribute binding for draw-time vertex buffer sync.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Input {
    pub(crate) per_instance: bool,
    pub(crate) format: u32,
    pub(crate) offset: u32,
    pub(crate) slot: u32,
}

const CONSOLE_TOPO_RECTS: i32 = 19;
const CONSOLE_TOPO_QUADS: i32 = 32;

/// Per-stage compact Tier-2 promoted `space2` descriptor table plan.
pub(crate) struct PromotedTablePlan {
    pub(crate) param: u32,
    pub(crate) entries: Vec<pegasus_shader::emit::PromotedBinding>,
    pub(crate) sig_hash: u64,
}

/// One bound shader stage inside a host pipeline.
pub(crate) struct Stage {
    pub(crate) bind_plan: BindPlan,
    pub(crate) shader: Arc<Shader>,
    pub(crate) masked: bool,
    pub(crate) baseline: bool,
    pub(crate) mesh_paired: bool,
    pub(crate) walks_by_sites: bool,
    pub(crate) heap_holds_structures: bool,
    pub(crate) user_data: Option<(u32, u32)>,
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    pub(crate) root_uavs: Vec<(u8, u32)>,
    pub(crate) promoted_cbvs: Vec<(pegasus_shader::emit::PromotedBinding, u32)>,
    pub(crate) promoted_table: Option<PromotedTablePlan>,
}

/// Precomputed per-stage binding plan used on hot draw/dispatch paths.
pub(crate) struct BindPlan {
    pub(crate) tables_by_list: bool,
    pub(crate) reads_memory: bool,
    pub(crate) traces_structures: bool,
    pub(crate) bias_bits: [u64; 4],
    pub(crate) structure_user:
        [Option<(u8, u32)>; pegasus_shader::emit::sites::RTAS_VIEWS as usize],
    pub(crate) table_entries: Vec<pegasus_shader::UsedResource>,
    pub(crate) table_plans: Vec<TableBinds>,
}

/// Precomputed binding metadata for one title descriptor table root parameter.
pub(crate) struct TableBinds {
    pub(crate) table_slot: u8,
    pub(crate) used: Vec<pegasus_shader::UsedResource>,
    pub(crate) entry_kinds: Vec<Option<pegasus_shader::ResourceType>>,
    pub(crate) named_mask: Vec<u64>,
    pub(crate) root_picked: Vec<pegasus_shader::resource::RootIndexedView>,
    pub(crate) half_entries: Vec<u32>,
    pub(crate) half_entry_dwords: Vec<u32>,
    pub(crate) slot_only_mask: Vec<u64>,
    pub(crate) all_slot_only: bool,
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_view_reads: Vec<(u32, u32, u32)>,
}

fn mark_bit(words: &mut Vec<u64>, idx: usize) {
    let w = idx / 64;
    if words.len() <= w {
        words.resize(w + 1, 0);
    }
    words[w] |= 1u64 << (idx % 64);
}

impl TableBinds {
    fn of(
        slot: u8,
        program: &pegasus_shader::emit::HostShader,
        table_used: &[pegasus_shader::UsedResource],
    ) -> Self {
        use pegasus_shader::ResourceType;
        use pegasus_shader::emit::{EVERY_ENTRY, PromotedKind};

        let used: Vec<_> = table_used
            .iter()
            .filter(|e| e.slot == slot)
            .copied()
            .collect();

        let mut entry_kinds: Vec<Option<ResourceType>> = Vec::new();
        for u in &used {
            let idx = (u.table_offset_dwords / 8) as usize;
            if idx >= entry_kinds.len() {
                entry_kinds.resize(idx + 1, None);
            }
            entry_kinds[idx].get_or_insert(u.kind);
        }
        // Keep promoted `space2` bindings visible in `table_lists` for transitions & staleness checks.
        for b in &program.promoted {
            if b.table_slot != slot {
                continue;
            }
            let idx = (b.table_dword / 8) as usize;
            if idx >= entry_kinds.len() {
                entry_kinds.resize(idx + 1, None);
            }
            let kind = match b.kind {
                PromotedKind::Cbv | PromotedKind::RawCbvSrv => ResourceType::Cbv,
                PromotedKind::Srv => ResourceType::Srv,
                PromotedKind::Uav => ResourceType::Uav,
            };
            entry_kinds[idx].get_or_insert(kind);
        }

        let mut named_mask = vec![0u64; entry_kinds.len().div_ceil(64)];
        for (idx, kind) in entry_kinds.iter().enumerate() {
            if kind.is_some() {
                mark_bit(&mut named_mask, idx);
            }
        }

        let half_entry_dwords: Vec<u32> = program
            .half_views
            .iter()
            .filter_map(|&(tbl, dw)| (tbl == slot).then_some(dw))
            .collect();
        let half_entries: Vec<u32> = half_entry_dwords
            .iter()
            .map(|&dw| dw / 8)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();

        let mut slot_only_mask = Vec::new();
        let mut all_slot_only = false;
        for &(tbl, entry) in &program.slot_views {
            if tbl == slot {
                if entry == EVERY_ENTRY {
                    all_slot_only = true;
                } else {
                    mark_bit(&mut slot_only_mask, entry as usize);
                }
            }
        }

        let root_picked = program
            .root_indexed_views
            .iter()
            .filter(|v| v.table_slot == slot)
            .copied()
            .collect();

        #[cfg(feature = "diagnostics")]
        let constant_view_reads = program
            .constant_reads
            .iter()
            .filter_map(|&(tbl, view, end, comp)| (tbl == slot).then_some((view, end, comp)))
            .collect();

        Self {
            table_slot: slot,
            used,
            entry_kinds,
            named_mask,
            root_picked,
            half_entries,
            half_entry_dwords,
            slot_only_mask,
            all_slot_only,
            #[cfg(feature = "diagnostics")]
            constant_view_reads,
        }
    }
}

impl BindPlan {
    fn of(tr: &Translated) -> Self {
        use pegasus_shader::RootType;
        use pegasus_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};

        let prog = &tr.host;
        let mut bias_bits = [0u64; 4];
        let mut structure_user: [Option<(u8, u32)>; sites::RTAS_VIEWS as usize] =
            Default::default();

        for ud in &prog.user_data {
            let RootType::Other(tag) = ud.root else {
                continue;
            };
            if tag == USER_VIEW_BIAS {
                bias_bits[usize::from(ud.slot / 64)] |= 1u64 << (ud.slot % 64);
            }
            let rtas_idx = tag.wrapping_sub(sites::USER_RTAS) as usize;
            if let Some(slot_ref) = structure_user.get_mut(rtas_idx)
                && slot_ref.is_none()
            {
                *slot_ref = Some((ud.slot, ud.dword));
            }
        }

        let table_entries: Vec<_> = tr
            .used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .copied()
            .collect();

        let mut slots: Vec<u8> = prog
            .user_data
            .iter()
            .filter(|ud| ud.root == RootType::Table)
            .map(|ud| ud.slot)
            .chain(table_entries.iter().map(|u| u.slot))
            .chain(prog.promoted.iter().map(|p| p.table_slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();

        let table_plans = slots
            .into_iter()
            .map(|s| TableBinds::of(s, prog, &table_entries))
            .collect();

        Self {
            tables_by_list: prog.root_srvs.contains(&SLOT_TABLES) || !prog.promoted.is_empty(),
            reads_memory: prog.root_srvs.contains(&SLOT_MEMORY),
            traces_structures: prog.root_srvs.iter().copied().any(sites::is_rtas_slot),
            bias_bits,
            structure_user,
            table_entries,
            table_plans,
        }
    }

    #[inline]
    pub(crate) fn slot_biased(&self, slot: u8) -> bool {
        ((self.bias_bits[usize::from(slot / 64)] >> (slot % 64)) & 1) != 0
    }
}

impl Stage {
    #[inline(always)]
    pub(crate) fn translated(&self) -> &Translated {
        self.shader
            .translated_for(self.masked, self.baseline, self.mesh_paired)
            .expect("host pipelines are built exclusively from translated shaders")
    }
}

struct FallbackRecipe {
    shaders: Vec<Arc<Shader>>,
    graphics: Option<TitleGraphics>,
    quad: bool,
}

/// Opaque / write-hazard metadata derived once at PSO creation for Phase 4 `MegaIndirect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PipelineDrawMeta {
    pub(crate) any_blend_enable: bool,
    pub(crate) depth_write: bool,
    pub(crate) depth_func_monotonic: bool,
    pub(crate) stencil_enable: bool,
    pub(crate) stencil_write: bool,
    pub(crate) depth_biased: bool,
    pub(crate) has_uav_write: bool,
}

impl PipelineDrawMeta {
    #[inline]
    pub(crate) const fn is_strictly_opaque_reorderable(self) -> bool {
        !self.any_blend_enable
            && self.depth_write
            && self.depth_func_monotonic
            && !self.stencil_write
            && !self.depth_biased
            && !self.has_uav_write
    }
}

/// Classifies effective blend, depth/stencil, raster bias, and UAV write hazards.
pub(crate) fn classify_title_graphics(g: &TitleGraphics, has_uav_write: bool) -> PipelineDrawMeta {
    let eff = host_blend(&g.blend, &g.targets);
    let rt_n = (g.targets.NumRenderTargets as usize).min(8);
    let any_blend_enable = if rt_n == 0 {
        false
    } else if eff.IndependentBlendEnable.as_bool() {
        (0..rt_n).any(|i| {
            eff.RenderTarget[i].BlendEnable.as_bool() || eff.RenderTarget[i].LogicOpEnable.as_bool()
        })
    } else {
        eff.RenderTarget[0].BlendEnable.as_bool() || eff.RenderTarget[0].LogicOpEnable.as_bool()
    };

    let has_dsv = g.depth_format != DXGI_FORMAT_UNKNOWN;
    let depth_write = has_dsv
        && g.depth.DepthEnable.as_bool()
        && g.depth.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL;
    let depth_func_monotonic = matches!(
        g.depth.DepthFunc,
        D3D12_COMPARISON_FUNC_LESS
            | D3D12_COMPARISON_FUNC_LESS_EQUAL
            | D3D12_COMPARISON_FUNC_GREATER
            | D3D12_COMPARISON_FUNC_GREATER_EQUAL
    );
    let stencil_enable = has_dsv && g.depth.StencilEnable.as_bool();
    let stencil_write = stencil_enable && g.depth.StencilWriteMask != 0;
    let depth_biased = g.rasterizer.DepthBias != 0 || g.rasterizer.SlopeScaledDepthBias != 0.0;

    PipelineDrawMeta {
        any_blend_enable,
        depth_write,
        depth_func_monotonic,
        stencil_enable,
        stencil_write,
        depth_biased,
        has_uav_write,
    }
}

/// Pure per-stage Phase 3 DAG hazard classification separating true opaque writes
/// (`SLOT_MEMORY` write-by-address, `ResourceHeap` dynamic UAV writes, unresolved/override writes)
/// from statically-enumerated UAV writes and pure read-only `SLOT_STRIDES` (`t255`) SRV reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StageFgHazardClass {
    pub(crate) hard_opaque_write: bool,
    pub(crate) dag_opaque_write: bool,
    pub(crate) has_writes: bool,
    pub(crate) reads_opaque: bool,
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_stage_fg_hazards(
    reads_memory: bool,
    traces_structures: bool,
    walks_by_sites: bool,
    heap_holds_structures: bool,
    uses_slot_strides: bool,
    writes_buffers: bool,
    writes_by_address: bool,
    writes_images: bool,
    writes_resource_heap: bool,
    from_override: bool,
    has_enumerated_uav: bool,
) -> StageFgHazardClass {
    let has_writes = writes_buffers || writes_images;
    let raw_addr_write = reads_memory && writes_buffers && writes_by_address;
    let heap_pick_write = writes_resource_heap && has_writes;
    let hard_opaque_write = raw_addr_write || heap_pick_write;
    let unresolved_write = has_writes && (from_override || !has_enumerated_uav);
    let dag_opaque_write = hard_opaque_write || unresolved_write;
    let reads_opaque = reads_memory
        || traces_structures
        || walks_by_sites
        || heap_holds_structures
        || uses_slot_strides
        || from_override;
    StageFgHazardClass {
        hard_opaque_write,
        dag_opaque_write,
        has_writes,
        reads_opaque,
    }
}

/// Static Phase 3/3C framegraph hazard summary precomputed once per [`HostPipeline`],
/// eliminating per-draw/per-dispatch stage iteration, shader hash matching, and table scans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FgPipelineStaticHazards {
    pub(crate) tag: pegasus_framegraph::tags::FgPassTag,
    pub(crate) hard_opaque_write: bool,
    pub(crate) dag_opaque_write: bool,
    pub(crate) has_writes: bool,
    pub(crate) reads_opaque: bool,
}

impl FgPipelineStaticHazards {
    pub(crate) fn from_stages(stages: &[Stage]) -> Self {
        let mut tag = pegasus_framegraph::tags::FgPassTag::Unknown;
        let mut hard_opaque_write = false;
        let mut dag_opaque_write = false;
        let mut has_writes = false;
        let mut reads_opaque = false;
        for stage in stages {
            let code = stage.translated();
            if tag == pegasus_framegraph::tags::FgPassTag::Unknown {
                tag = pegasus_framegraph::tags::classify_shader_hash(&stage.shader.hash);
            }
            let has_enumerated_uav = !stage.root_uavs.is_empty()
                || stage
                    .bind_plan
                    .table_entries
                    .iter()
                    .any(|u| u.kind == pegasus_shader::ResourceType::Uav);
            let cls = classify_stage_fg_hazards(
                stage.bind_plan.reads_memory,
                stage.bind_plan.traces_structures,
                stage.walks_by_sites,
                stage.heap_holds_structures,
                code.host
                    .root_srvs
                    .contains(&pegasus_shader::emit::SLOT_STRIDES),
                code.writes,
                code.writes_by_address,
                code.writes_images,
                code.host.writes_resource_heap,
                code.from_override,
                has_enumerated_uav,
            );
            hard_opaque_write |= cls.hard_opaque_write;
            dag_opaque_write |= cls.dag_opaque_write;
            has_writes |= cls.has_writes;
            reads_opaque |= cls.reads_opaque;
        }
        Self {
            tag,
            hard_opaque_write,
            dag_opaque_write,
            has_writes,
            reads_opaque,
        }
    }
}

/// Compiled host D3D12 PSO, root signature, stage plans, and metadata.
pub(crate) struct HostPipeline {
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    pub(crate) name: Arc<str>,
    pub(crate) stages: Vec<Stage>,
    pub(crate) inputs: Vec<Input>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    pub(crate) zone_name: OnceLock<&'static str>,
    pub(crate) slots: u32,
    pub(crate) title_samples: u32,
    pub(crate) title_sample_mask: u32,
    pub(crate) compute: bool,
    pub(crate) mesh: bool,
    pub(crate) rects: bool,
    pub(crate) pixel_stage_added: bool,
    pub(crate) has_promoted: bool,
    pub(crate) any_blend_enable: bool,
    pub(crate) depth_write: bool,
    pub(crate) depth_func_monotonic: bool,
    pub(crate) stencil_enable: bool,
    pub(crate) stencil_write: bool,
    pub(crate) depth_biased: bool,
    pub(crate) has_uav_write: bool,
    /// Precomputed static Phase 3/3C framegraph hazards (computed once at PSO creation).
    pub(crate) fg_static_hazards: FgPipelineStaticHazards,
    /// Precomputed `(root_param, dword_index)` for compute `USER_GROUP_BASE` (avoids per-dispatch scan).
    pub(crate) compute_group_base: Option<(u32, u32)>,
    /// Precomputed `crate::indirect::bounded` match for compute stage 0 hash.
    pub(crate) indirect_count_bound: Option<crate::indirect::CountBound>,
    /// Precomputed per-PSO compute-hook presence flags (single bool test skips string matching on ~99% of dispatches).
    pub(crate) has_rr_hook: bool,
    pub(crate) has_shadow_atlas_hook: bool,
    pub(crate) has_rt_plugin_hook: bool,
    /// Precomputed `inputs.iter().any(|i| !i.per_instance)` (avoids per-indirect-draw scan).
    pub(crate) has_per_vertex_inputs: bool,
    baseline_recipe: Option<Box<FallbackRecipe>>,
    baseline_fallback: Arc<OnceLock<Option<HostPipeline>>>,
    baseline_started: AtomicBool,
}

fn reject_once(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static REPORTED: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut guard = REPORTED.lock().unwrap_or_else(|e| e.into_inner());
    if !guard.contains(&reason) {
        guard.push(reason);
        tracing::warn!(shaders = ?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

#[inline]
fn is_mesh_paired_stage(lineup: &[Lined<'_>], vis: D3D12_SHADER_VISIBILITY) -> bool {
    vis == D3D12_SHADER_VISIBILITY_PIXEL
        && lineup
            .iter()
            .any(|&(_, v, _)| v == D3D12_SHADER_VISIBILITY_MESH)
}

fn translation(
    shader: &Shader,
    quad: bool,
    force_baseline: bool,
    mesh_paired: bool,
) -> Option<&Translated> {
    shader.translated_for(quad, force_baseline, mesh_paired)
}

type Lined<'a> = (&'a Arc<Shader>, D3D12_SHADER_VISIBILITY, bool);

fn dxil_slice(tr: Option<&Translated>) -> &[u8] {
    tr.map_or(&[], |t| t.host.dxil.as_slice())
}

fn make_bytecode(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    }
}

struct PipelineBuilder<'a> {
    shaders: &'a [Arc<Shader>],
    label: String,
    host: &'static Host,
    lineup: Vec<Lined<'a>>,
    force_baseline: bool,
    root: ID3D12RootSignature,
    root_key: Vec<u8>,
    stages: Vec<Stage>,
    synthesized_pixel: bool,
}

impl PipelineBuilder<'_> {
    fn stage_dxil(&self, idx: usize) -> &[u8] {
        let tr = self.lineup.get(idx).and_then(|&(sh, vis, quad)| {
            let mesh_paired = is_mesh_paired_stage(&self.lineup, vis);
            translation(sh, quad, self.force_baseline, mesh_paired)
        });
        dxil_slice(tr)
    }

    fn stage_bytecode(&self, idx: usize) -> D3D12_SHADER_BYTECODE {
        match self.lineup.get(idx).and_then(|&(sh, vis, quad)| {
            let mesh_paired = is_mesh_paired_stage(&self.lineup, vis);
            translation(sh, quad, self.force_baseline, mesh_paired)
        }) {
            Some(tr) => make_bytecode(&tr.host.dxil),
            None => D3D12_SHADER_BYTECODE::default(),
        }
    }

    fn log_refusal(&self, label: &str, err: &windows::core::Error) {
        tracing::warn!(error = %err, shaders = ?self.shaders, "{label}: refused");
        self.host.log_messages();
    }

    fn log_creating(&self) {
        tracing::trace!(shaders = ?self.shaders, "host pipeline: creating");
    }

    fn kind_tag(&self) -> &'static str {
        match self.lineup.first() {
            Some(&(_, D3D12_SHADER_VISIBILITY_MESH, _)) => "host mesh pipeline",
            _ => "host pipeline",
        }
    }

    fn finalize(self, pso: ID3D12PipelineState, gfx: Option<&TitleGraphics>) -> HostPipeline {
        tracing::trace!(shaders = ?self.shaders, "{}: made", self.kind_tag());
        crate::host::name(&pso, || self.label.clone());

        let (title_samples, title_sample_mask) = match gfx {
            Some(g) => (g.samples.Count.max(1), g.sample_mask),
            None => (1, u32::MAX),
        };
        let has_promoted = self
            .stages
            .iter()
            .any(|st| !st.promoted_cbvs.is_empty() || st.promoted_table.is_some());
        let uav_writes = self.stages.iter().any(|st| {
            let tr = st.translated();
            tr.writes || tr.writes_images
        });
        let meta = match gfx {
            Some(g) => classify_title_graphics(g, uav_writes),
            None => PipelineDrawMeta {
                any_blend_enable: false,
                depth_write: false,
                depth_func_monotonic: false,
                stencil_enable: false,
                stencil_write: false,
                depth_biased: false,
                has_uav_write: uav_writes,
            },
        };

        let fg_static_hazards = FgPipelineStaticHazards::from_stages(&self.stages);
        let is_compute = gfx.is_none();
        let compute_group_base = if is_compute {
            self.stages.first().and_then(|stage| {
                let (param, _) = stage.user_data?;
                let wanted = pegasus_shader::RootType::Other(pegasus_shader::emit::USER_GROUP_BASE);
                let slot = stage
                    .translated()
                    .host
                    .user_data
                    .iter()
                    .find(|word| word.root == wanted)?;
                Some((param, slot.index))
            })
        } else {
            None
        };
        let compute_hash = if is_compute {
            self.stages.first().map(|stage| stage.shader.hash.as_str())
        } else {
            None
        };
        let indirect_count_bound = compute_hash.and_then(crate::indirect::bounded);
        let has_rr_hook = compute_hash.is_some_and(crate::rr::any_compute_hook);
        let has_shadow_atlas_hook = compute_hash.is_some_and(crate::shadow_atlas::any_compute_hook);
        let has_rt_plugin_hook =
            compute_hash.is_some_and(crate::omnissiah_rt_plugins::touches_shader);

        HostPipeline {
            pso,
            root: self.root,
            name: Arc::from(self.label.as_str()),
            stages: self.stages,
            inputs: Vec::new(),
            state: String::new(),
            zone_name: OnceLock::new(),
            slots: 0,
            title_samples,
            title_sample_mask,
            compute: is_compute,
            mesh: false,
            rects: false,
            pixel_stage_added: self.synthesized_pixel,
            has_promoted,
            any_blend_enable: meta.any_blend_enable,
            depth_write: meta.depth_write,
            depth_func_monotonic: meta.depth_func_monotonic,
            stencil_enable: meta.stencil_enable,
            stencil_write: meta.stencil_write,
            depth_biased: meta.depth_biased,
            has_uav_write: meta.has_uav_write,
            fg_static_hazards,
            compute_group_base,
            indirect_count_bound,
            has_rr_hook,
            has_shadow_atlas_hook,
            has_rt_plugin_hook,
            has_per_vertex_inputs: false,
            baseline_recipe: None,
            baseline_fallback: Arc::new(OnceLock::new()),
            baseline_started: AtomicBool::new(false),
        }
    }

    fn build_compute(self) -> Option<HostPipeline> {
        let desc = compute_desc(&self.root, self.stage_bytecode(0));
        let key = blobs::name("compute", &self.root_key, &[self.stage_dxil(0)], "");
        self.log_creating();
        let outcome = {
            let hash = &self.lineup[0].0.hash;
            let _ctx = pegasus_core::crash_context::ContextGuard::enter_fmt(format_args!(
                "compiling compute pipeline {hash}"
            ));
            let dev = &self.host.device;
            let seh_on = super::seh_guard::is_guard_enabled_for(self.host.is_nvidia());
            blobs::pipeline(&key, "compute", |blob| {
                super::seh_guard::create_pso_guarded_with_quarantine(
                    &key,
                    "compute",
                    seh_on,
                    blob.is_none(),
                    || {
                        // SAFETY: Descriptor and cached blob stay live through creation.
                        unsafe { dev.CreateComputePipelineState(&*desc.holding(blob)) }
                    },
                )
            })
        };
        match outcome {
            Ok(pso) => Some(self.finalize(pso, None)),
            Err(err) => {
                self.log_refusal("host pipeline", &err);
                None
            }
        }
    }

    fn build_mesh(
        self,
        g: &TitleGraphics,
        sample_mask: u32,
        depth_bounds: bool,
        state_key: &str,
    ) -> Option<HostPipeline> {
        let codes = [self.stage_dxil(0), self.stage_dxil(1)];
        let key = blobs::name("mesh triangles", &self.root_key, &codes, state_key);
        self.log_creating();
        let outcome = {
            let label = &self.label;
            let _ctx = pegasus_core::crash_context::ContextGuard::enter_fmt(format_args!(
                "compiling mesh pipeline {label}"
            ));
            let stream_obj = stream::mesh(
                &self.root,
                self.stage_bytecode(0),
                self.stage_bytecode(1),
                g,
                sample_mask,
                depth_bounds,
            );
            let seh_on = super::seh_guard::is_guard_enabled_for(self.host.is_nvidia());
            stream_obj.make(&self.host.device, &key, "mesh", seh_on)
        };
        match outcome {
            Ok(pso) => {
                let mut built = self.finalize(pso, Some(g));
                built.mesh = true;
                Some(built)
            }
            Err(err) => {
                if !blobs::warm_skipped() {
                    self.log_refusal("host mesh pipeline", &err);
                }
                None
            }
        }
    }

    fn build_graphics(
        self,
        g: &TitleGraphics,
        sample_mask: u32,
        depth_bounds: bool,
        state_key: &str,
    ) -> Option<HostPipeline> {
        let shaders = self.shaders;
        let mut rect_gs: Option<Vec<u8>> = None;
        if g.topology.0 == CONSOLE_TOPO_RECTS {
            let vs_dxil = &translation(self.lineup[0].0, false, self.force_baseline, false)?
                .host
                .dxil;
            let ps_dxil = self
                .lineup
                .get(1)
                .and_then(|&(sh, vis, quad)| {
                    let mesh_paired = is_mesh_paired_stage(&self.lineup, vis);
                    translation(sh, quad, self.force_baseline, mesh_paired)
                })
                .map(|tr| tr.host.dxil.as_slice());
            match pegasus_shader::emit::rect_list_gs(vs_dxil, ps_dxil) {
                Ok(gs) => rect_gs = Some(gs),
                Err(err) => tracing::warn!(
                    error = %err,
                    ?shaders,
                    "rectangle geometry stage: not made, the draws fall back"
                ),
            }
        }

        let mut desc = graphics_desc(
            &self.root,
            self.stage_bytecode(0),
            self.stage_bytecode(1),
            rect_gs.as_ref(),
            g,
            sample_mask,
        );

        let key_for = |gs_opt: Option<&Vec<u8>>| {
            let (vs, ps) = (self.stage_dxil(0), self.stage_dxil(1));
            match gs_opt {
                None => blobs::name("graphics", &self.root_key, &[vs, ps], state_key),
                Some(gs) => blobs::name(
                    "graphics rectangles",
                    &self.root_key,
                    &[vs, ps, gs.as_slice()],
                    state_key,
                ),
            }
        };

        let dev = &self.host.device;
        let seh_on = super::seh_guard::is_guard_enabled_for(self.host.is_nvidia());
        let create_once = |d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, key: &str| {
            if depth_bounds {
                return stream::depth_bounds(&self.root, d, g.depth1())
                    .make(dev, key, "graphics", seh_on);
            }
            blobs::pipeline(key, "graphics", |blob| {
                super::seh_guard::create_pso_guarded_with_quarantine(
                    key,
                    "graphics",
                    seh_on,
                    blob.is_none(),
                    || {
                        // SAFETY: Descriptor and cached blob stay live through creation.
                        unsafe { dev.CreateGraphicsPipelineState(&*d.holding(blob)) }
                    },
                )
            })
        };

        self.log_creating();
        let label = &self.label;
        let ctx_guard = pegasus_core::crash_context::ContextGuard::enter_fmt(format_args!(
            "compiling graphics pipeline {label}"
        ));
        let outcome = match create_once(&desc, &key_for(rect_gs.as_ref())) {
            Err(_) if blobs::warm_skipped() => return None,
            Err(_) if rect_gs.is_some() => {
                tracing::warn!(
                    ?shaders,
                    "host pipeline: refused with the rectangle geometry stage, made again without it"
                );
                self.host.log_messages();
                rect_gs = None;
                desc.GS = D3D12_SHADER_BYTECODE::default();
                create_once(&desc, &key_for(None))
            }
            res => res,
        };
        drop(ctx_guard);

        let pso = match outcome {
            Ok(p) => p,
            Err(err) => {
                self.log_refusal("host pipeline", &err);
                return None;
            }
        };

        let mut built = self.finalize(pso, Some(g));
        let rtv_slice = &g.targets.RTFormats[..(g.targets.NumRenderTargets as usize).min(8)];
        let dsv_fmt = g.depth_format.0;
        let cull_mode = g.rasterizer.CullMode.0;
        tracing::trace!(
            ?shaders,
            dsv = dsv_fmt,
            cull = cull_mode,
            depth_bounds,
            targets = ?rtv_slice,
            blend0 = ?g.blend.RenderTarget[0],
            depth_state = ?g.depth,
            "host pipeline: title graphics state taken"
        );
        built.slots = g.slots();
        built.inputs = g.elements();
        built.has_per_vertex_inputs = built.inputs.iter().any(|input| !input.per_instance);
        built.rects = rect_gs.is_some();
        built.state = listing(g, depth_bounds);
        Some(built)
    }
}

fn enable_depth_bounds(requested: bool, host_ref: &Host) -> bool {
    if !requested {
        return false;
    }
    if host_ref.depth_bounds() {
        return true;
    }
    static WARNED_COUNT: AtomicU64 = AtomicU64::new(0);
    if WARNED_COUNT.fetch_add(1, Ordering::Relaxed) < 4 {
        tracing::warn!(
            "depth bounds test: a pipeline enables it and the host GPU does not support it, \
             its draws pass at every depth"
        );
    }
    false
}

impl HostPipeline {
    #[inline]
    pub(crate) fn is_strictly_opaque_reorderable(&self) -> bool {
        !self.compute
            && PipelineDrawMeta {
                any_blend_enable: self.any_blend_enable,
                depth_write: self.depth_write,
                depth_func_monotonic: self.depth_func_monotonic,
                stencil_enable: self.stencil_enable,
                stencil_write: self.stencil_write,
                depth_biased: self.depth_biased,
                has_uav_write: self.has_uav_write,
            }
            .is_strictly_opaque_reorderable()
    }

    /// Returns the paired baseline (`space0`/`space1`) fallback PSO once ready,
    /// spawning an asynchronous compile thread on first draw-time fallback.
    pub(crate) fn baseline_fallback(&self) -> Option<&HostPipeline> {
        if let Some(ready) = self.baseline_fallback.get() {
            return ready.as_ref();
        }
        let recipe = self.baseline_recipe.as_deref()?;
        if !self.baseline_started.swap(true, Ordering::AcqRel) {
            let slot = Arc::clone(&self.baseline_fallback);
            let shaders = recipe.shaders.clone();
            let graphics = recipe.graphics.as_ref().map(TitleGraphics::clone_state);
            let quad = recipe.quad;
            let _ = std::thread::Builder::new()
                .name(String::from("pegasus-space2-fallback"))
                .stack_size(8 * 1024 * 1024)
                .spawn(move || {
                    let _inq = pegasus_core::inquisitor::span(
                        pegasus_core::inquisitor::SpanKind::PsoCompile,
                        "space2_baseline_fallback",
                        shaders.len() as u64,
                    );
                    let t0 = pegasus_core::inquisitor::is_enabled().then(std::time::Instant::now);
                    let built = Self::build_with_mode(&shaders, graphics.as_ref(), quad, true);
                    if let Some(start) = t0 {
                        let lbl = format!("{shaders:?}");
                        let kind_tag = if graphics.is_none() {
                            "compute"
                        } else {
                            "graphics"
                        };
                        crate::inquisitor_bridge::record_pso_miss_runtime(
                            &lbl,
                            &lbl,
                            kind_tag,
                            "space2_to_baseline_fallback",
                            start.elapsed().as_secs_f32() * 1000.0,
                            true,
                        );
                    }
                    let _ = slot.set(built);
                });
        }
        None
    }

    /// Builds an ephemeral compute `HostPipeline` in memory without touching
    /// `blobs`, `created`, or `warm-manifest`.
    pub(crate) fn build_ephemeral_compute(
        shader: Arc<Shader>,
        label: &str,
    ) -> Option<HostPipeline> {
        let host_ref = host()?;
        let device = &host_ref.device;
        let shaders = [shader];
        let lineup: Vec<Lined> = vec![(&shaders[0], D3D12_SHADER_VISIBILITY_ALL, false)];
        let tr = translation(&shaders[0], false, false, false)?;
        let (layout, stages) = root::Layout::of_mode(&lineup, false)?;
        let (root_sig, root_key) = match layout.make(device, true) {
            Ok(pair) => pair,
            Err(err) => {
                tracing::warn!(error = %err, label, "omnissiah ephemeral compute root signature refused");
                return None;
            }
        };
        let desc = compute_desc(&root_sig, make_bytecode(&tr.host.dxil));
        let seh_on = super::seh_guard::is_guard_enabled_for(host_ref.is_nvidia());
        let pso_t0 = pegasus_core::inquisitor::is_enabled().then(std::time::Instant::now);
        let _inq_pso = pegasus_core::inquisitor::span(
            pegasus_core::inquisitor::SpanKind::PsoCompile,
            "build_ephemeral_compute",
            0,
        );
        let pso =
            match super::seh_guard::create_pso_guarded(label, "compute-plugin", seh_on, || {
                // SAFETY: Borrowed root signature and DXIL slice stay valid during PSO creation.
                unsafe { device.CreateComputePipelineState(&desc) }
            }) {
                Ok(p) => p,
                Err(err) => {
                    tracing::warn!(error = %err, label, "omnissiah ephemeral compute PSO refused");
                    host_ref.log_messages();
                    return None;
                }
            };
        if let Some(start) = pso_t0 {
            crate::inquisitor_bridge::record_pso_miss_runtime(
                &shaders[0].hash,
                label,
                "compute-plugin",
                "dynamic_rt_variant",
                start.elapsed().as_secs_f32() * 1000.0,
                false,
            );
        }

        let builder = PipelineBuilder {
            shaders: &shaders,
            label: label.to_owned(),
            host: host_ref,
            lineup,
            force_baseline: false,
            root: root_sig,
            root_key,
            stages,
            synthesized_pixel: false,
        };
        Some(builder.finalize(pso, None))
    }

    /// Builds a host compute, mesh, or graphics pipeline for `shaders` and optional `gfx`.
    pub(crate) fn build(
        shaders: &[Arc<Shader>],
        gfx: Option<&TitleGraphics>,
        quad: bool,
    ) -> Option<HostPipeline> {
        if let Some(mut built) = Self::build_with_mode(shaders, gfx, quad, false) {
            if built.has_promoted {
                built.baseline_recipe = Some(Box::new(FallbackRecipe {
                    shaders: shaders.to_vec(),
                    graphics: gfx.map(TitleGraphics::clone_state),
                    quad,
                }));
            }
            return Some(built);
        }
        if blobs::warm_skipped() {
            return None;
        }
        let has_mesh = shaders.iter().any(|sh| sh.stage == "mesh");
        let had_promoted = shaders.iter().any(|sh| {
            sh.translated_for(false, false, has_mesh && sh.stage == "pixel")
                .is_some_and(|tr| !tr.host.promoted.is_empty())
        });
        if had_promoted {
            tracing::debug!(
                ?shaders,
                "space2: promoted pipeline layout or compilation fell back to baseline"
            );
            return Self::build_with_mode(shaders, gfx, quad, true);
        }
        None
    }

    fn build_with_mode(
        shaders: &[Arc<Shader>],
        gfx: Option<&TitleGraphics>,
        quad: bool,
        force_baseline: bool,
    ) -> Option<HostPipeline> {
        let _zone = pegasus_tracy::zone!("host pipeline", "{shaders:?}");
        let label = format!("{shaders:?}");
        blobs::label(label.clone());

        let is_compute = matches!(shaders, [only] if only.stage == "compute");
        let supported_gfx = |sh: &Arc<Shader>| matches!(sh.stage, "vertex" | "mesh" | "pixel");
        if !is_compute && !shaders.iter().all(supported_gfx) {
            return reject_once(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        if is_compute && quad {
            return reject_once("a quad mask variant of a compute pipeline", shaders);
        }

        let find_stage = |name: &str| shaders.iter().find(|sh| sh.stage == name);
        let front_sh = find_stage("mesh").or_else(|| find_stage("vertex"));
        let pixel_sh = find_stage("pixel");
        let synthesized_ps = if quad && pixel_sh.is_none() {
            match front_sh {
                Some(front) => Some(super::quad_mask_stage(front)?),
                None => None,
            }
        } else {
            None
        };

        let mut lineup: Vec<Lined> = Vec::with_capacity(2);
        if is_compute {
            lineup.push((&shaders[0], D3D12_SHADER_VISIBILITY_ALL, false));
        } else {
            let Some(front) = front_sh else {
                return reject_once("no vertex or mesh shader", shaders);
            };
            let front_vis = if front.stage == "mesh" {
                D3D12_SHADER_VISIBILITY_MESH
            } else {
                D3D12_SHADER_VISIBILITY_VERTEX
            };
            lineup.push((front, front_vis, false));
            if let Some(ps) = pixel_sh {
                lineup.push((ps, D3D12_SHADER_VISIBILITY_PIXEL, quad));
            } else if let Some(synth) = synthesized_ps.as_ref() {
                lineup.push((synth, D3D12_SHADER_VISIBILITY_PIXEL, false));
            }
        }

        let is_mesh = lineup[0].1 == D3D12_SHADER_VISIBILITY_MESH;
        let host_ref = host()?;
        if is_mesh && !host_ref.mesh_shaders() {
            return reject_once(
                "the host GPU has no mesh shaders (or no shader model 6.6)",
                shaders,
            );
        }

        for &(sh, vis, use_quad) in &lineup {
            let mesh_paired = is_mesh_paired_stage(&lineup, vis);
            translation(sh, use_quad, force_baseline, mesh_paired)?;
        }

        let device = &host_ref.device;
        let (layout, stages) = root::Layout::of_mode(&lineup, force_baseline)?;

        let mut sampler_meta = Vec::new();
        for &(sh, vis, use_quad) in &lineup {
            let mesh_paired = is_mesh_paired_stage(&lineup, vis);
            let prog = &translation(sh, use_quad, force_baseline, mesh_paired)?.host;
            sampler_meta.extend(super::samplers::places(device, &prog.static_samplers));
        }

        let (root_sig, mut root_key) = match layout.make(device, is_compute) {
            Ok(pair) => pair,
            Err(err) => {
                tracing::warn!(error = %err, ?shaders, "host root signature: refused");
                return None;
            }
        };
        root_key.append(&mut sampler_meta);

        let builder = PipelineBuilder {
            shaders,
            label,
            host: host_ref,
            lineup,
            force_baseline,
            root: root_sig,
            root_key,
            stages,
            synthesized_pixel: synthesized_ps.is_some(),
        };

        if is_compute {
            return builder.build_compute();
        }
        let Some(g) = gfx else {
            return reject_once("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = enable_depth_bounds(g.depth_bounds, host_ref);
        let (sample_mask, state_key) = if quad {
            (u32::MAX, format!("{} quad mask", g.describe()))
        } else {
            (g.sample_mask, g.describe())
        };
        if is_mesh {
            builder.build_mesh(g, sample_mask, depth_bounds, &state_key)
        } else {
            builder.build_graphics(g, sample_mask, depth_bounds, &state_key)
        }
    }
}

/// Helper trait attaching a transient cached PSO blob to a D3D12 pipeline descriptor
/// without dropping its borrowed root signature pointer.
trait TakesBlob: Sized {
    fn cached_slot(&mut self) -> &mut D3D12_CACHED_PIPELINE_STATE;

    fn holding(&self, blob: Option<&[u8]>) -> std::mem::ManuallyDrop<Self> {
        // SAFETY: Plain bitwise clone wrapped in `ManuallyDrop` so borrowed COM pointers never release.
        let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(self) });
        *copy.cached_slot() = cached_blob(blob);
        copy
    }
}

impl TakesBlob for D3D12_COMPUTE_PIPELINE_STATE_DESC {
    fn cached_slot(&mut self) -> &mut D3D12_CACHED_PIPELINE_STATE {
        &mut self.CachedPSO
    }
}

impl TakesBlob for D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    fn cached_slot(&mut self) -> &mut D3D12_CACHED_PIPELINE_STATE {
        &mut self.CachedPSO
    }
}

fn cached_blob(blob: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    let mut cached = D3D12_CACHED_PIPELINE_STATE::default();
    if let Some(bytes) = blob {
        cached.pCachedBlob = bytes.as_ptr().cast();
        cached.CachedBlobSizeInBytes = bytes.len();
    }
    cached
}

fn non_owning_root(
    root: &ID3D12RootSignature,
) -> std::mem::ManuallyDrop<Option<ID3D12RootSignature>> {
    // SAFETY: Non-owning raw COM pointer copy; never released because wrapped in `ManuallyDrop`.
    std::mem::ManuallyDrop::new(Some(unsafe {
        ID3D12RootSignature::from_raw(root.as_raw())
    }))
}

fn compute_desc(
    root: &ID3D12RootSignature,
    cs: D3D12_SHADER_BYTECODE,
) -> D3D12_COMPUTE_PIPELINE_STATE_DESC {
    D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: non_owning_root(root),
        CS: cs,
        ..Default::default()
    }
}

fn graphics_desc(
    root: &ID3D12RootSignature,
    vs: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    rect_gs: Option<&Vec<u8>>,
    g: &TitleGraphics,
    mask: u32,
) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    let topology = match g.topology.0 {
        CONSOLE_TOPO_RECTS | CONSOLE_TOPO_QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        _ => g.topology,
    };
    D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: non_owning_root(root),
        VS: vs,
        PS: ps,
        GS: rect_gs.map_or_else(D3D12_SHADER_BYTECODE::default, |gs| make_bytecode(gs)),
        BlendState: host_blend(&g.blend, &g.targets),
        SampleMask: mask,
        RasterizerState: g.rasterizer,
        DepthStencilState: g.depth,
        InputLayout: D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: g.inputs.as_ptr(),
            NumElements: g.inputs.len() as u32,
        },
        IBStripCutValue: g.strip_cut,
        PrimitiveTopologyType: topology,
        NumRenderTargets: g.targets.NumRenderTargets,
        RTVFormats: g.targets.RTFormats,
        DSVFormat: g.depth_format,
        SampleDesc: g.samples,
        ..Default::default()
    }
}

/// Concise text summary of depth/stencil/cull/blend state pinned by `creation_pins`.
fn listing(g: &TitleGraphics, depth_bounds: bool) -> String {
    let d = &g.depth;
    let rt0 = &g.blend.RenderTarget[0];
    let fmt_face = |op: &D3D12_DEPTH_STENCILOP_DESC| {
        format!(
            "fail {} depth-fail {} pass {} func {}",
            op.StencilFailOp.0, op.StencilDepthFailOp.0, op.StencilPassOp.0, op.StencilFunc.0
        )
    };
    let mut s = format!(
        "depth {} write {} func {}",
        d.DepthEnable.as_bool(),
        d.DepthWriteMask.0,
        d.DepthFunc.0
    );
    if depth_bounds {
        s.push_str(" bounds true");
    }
    let _ = write!(
        s,
        "; stencil {} read {:#x} write {:#x} front [{}] back [{}]",
        d.StencilEnable.as_bool(),
        d.StencilReadMask,
        d.StencilWriteMask,
        fmt_face(&d.FrontFace),
        fmt_face(&d.BackFace)
    );
    let _ = write!(
        s,
        "; cull {} front-ccw {}",
        g.rasterizer.CullMode.0,
        g.rasterizer.FrontCounterClockwise.as_bool()
    );
    let _ = write!(
        s,
        "; blend {} src {} dst {} op {} mask {:#x}",
        rt0.BlendEnable.as_bool(),
        rt0.SrcBlend.0,
        rt0.DestBlend.0,
        rt0.BlendOp.0,
        rt0.RenderTargetWriteMask
    );
    s
}

#[cfg(test)]
#[path = "host/pinned_tests.rs"]
mod pinned_tests;

#[cfg(test)]
#[path = "host/creation_pins.rs"]
mod creation_pins;

#[cfg(test)]
#[path = "host/device_tests.rs"]
mod device_tests;

// Blob-name borrowing parity, per-device caching, and MegaIndirect draw metadata tests.
#[cfg(test)]
mod host_unit_tests {
    use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_11_0, ID3DBlob};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    use windows::core::Interface;

    use super::{
        TitleGraphics, blobs, classify_title_graphics, dxil_slice, make_bytecode, root, stream,
    };

    fn copy_via_bytecode(code: Option<&[u8]>) -> Vec<u8> {
        let bc = code.map(make_bytecode).unwrap_or_default();
        if bc.pShaderBytecode.is_null() {
            return Vec::new();
        }
        // SAFETY: `bc` borrows `code` which stays live during this copy.
        unsafe {
            std::slice::from_raw_parts(bc.pShaderBytecode.cast::<u8>(), bc.BytecodeLength).to_vec()
        }
    }

    #[test]
    fn borrowed_code_blob_keys_match_copied_code_keys() {
        let a: Vec<u8> = (0..4096u32).map(|n| (n * 31 % 251) as u8).collect();
        let b: Vec<u8> = (0..777u32).map(|n| (n * 7 % 13) as u8).collect();
        let root_bytes = [9u8, 8, 7];
        let gs_bytes = [5u8; 33];

        let scenarios: [(&str, Vec<Option<&[u8]>>, &str); 4] = [
            ("compute", vec![Some(&a)], ""),
            ("graphics", vec![Some(&a), Some(&b)], "state"),
            ("graphics", vec![Some(&a), None], "state"),
            ("mesh triangles", vec![Some(&b), Some(&a)], "mesh state"),
        ];

        for (kind, stages, state) in scenarios {
            let owned: Vec<Vec<u8>> = stages.iter().map(|&c| copy_via_bytecode(c)).collect();
            let mut copied: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
            let mut borrowed: Vec<&[u8]> = stages.iter().map(|c| c.unwrap_or_default()).collect();
            assert_eq!(
                blobs::name(kind, &root_bytes, &borrowed, state),
                blobs::name(kind, &root_bytes, &copied, state),
                "{kind}"
            );
            borrowed.push(&gs_bytes);
            copied.push(&gs_bytes);
            assert_eq!(
                blobs::name(kind, &root_bytes, &borrowed, state),
                blobs::name(kind, &root_bytes, &copied, state),
                "{kind} + gs"
            );
        }
        assert_eq!(dxil_slice(None), &[] as &[u8]);
    }

    fn serialize_root_constants(count: u32) -> Vec<u8> {
        let param = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    Num32BitValues: count,
                    ..Default::default()
                },
            },
        };
        let params = [param];
        let desc1 = D3D12_ROOT_SIGNATURE_DESC1 {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            ..Default::default()
        };
        let versioned = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: desc1 },
        };
        let mut blob: Option<ID3DBlob> = None;
        // SAFETY: `params` stays live across serialization; bytes copied before drop.
        unsafe {
            D3D12SerializeVersionedRootSignature(&versioned, &mut blob, None).expect("serialize");
            let b = blob.expect("blob");
            std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
                .to_vec()
        }
    }

    fn create_test_device(adapter: Option<&windows::core::IUnknown>) -> ID3D12Device {
        let mut dev: Option<ID3D12Device> = None;
        // SAFETY: Standard D3D12 FL11_0 device creation for test verification.
        unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut dev) }.expect("device");
        dev.expect("device")
    }

    #[test]
    #[ignore = "needs a hardware D3D12 adapter as well as WARP"]
    fn root_signatures_and_device2_cache_isolate_per_device() {
        let hw = create_test_device(None);
        // SAFETY: Standard DXGI WARP adapter enumeration.
        let warp_adapter: IDXGIAdapter = unsafe {
            CreateDXGIFactory1::<IDXGIFactory4>()
                .expect("factory")
                .EnumWarpAdapter()
        }
        .expect("warp");
        let warp = create_test_device(Some(&warp_adapter.cast().expect("IUnknown")));
        assert_ne!(warp.as_raw(), hw.as_raw());

        let four = serialize_root_constants(4);
        let eight = serialize_root_constants(8);
        let r1 = root::shared(&hw, &four).expect("r1");
        let r2 = root::shared(&hw, &four).expect("r2");
        assert_eq!(r1.as_raw(), r2.as_raw());
        let r3 = root::shared(&hw, &eight).expect("r3");
        assert_ne!(r1.as_raw(), r3.as_raw());
        let rw1 = root::shared(&warp, &four).expect("rw1");
        assert_ne!(r1.as_raw(), rw1.as_raw());
        let rw2 = root::shared(&warp, &four).expect("rw2");
        assert_eq!(rw1.as_raw(), rw2.as_raw());

        for _ in 0..2 {
            assert!(root::shared(&hw, b"not a root signature").is_err());
        }

        let d2a = stream::kept_device2(&hw).expect("ID3D12Device2");
        let d2b = stream::kept_device2(&hw).expect("cached");
        assert!(std::ptr::eq(d2a, d2b));
        assert!(stream::kept_device2(&warp).is_none());
    }

    fn make_opaque_gbuffer() -> TitleGraphics {
        let mut g = TitleGraphics::default();
        g.targets.NumRenderTargets = 4;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.targets.RTFormats[1] = DXGI_FORMAT_R10G10B10A2_UNORM;
        g.targets.RTFormats[2] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.targets.RTFormats[3] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        g.depth.DepthEnable = true.into();
        g.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        g.depth.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
        g
    }

    #[test]
    fn opaque_gbuffer_shadow_and_integer_rt_passes_allow_reordering() {
        let g = make_opaque_gbuffer();
        let meta = classify_title_graphics(&g, false);
        assert!(!meta.any_blend_enable);
        assert!(meta.depth_write);
        assert!(meta.depth_func_monotonic);
        assert!(!meta.stencil_write);
        assert!(!meta.depth_biased);
        assert!(!meta.has_uav_write);
        assert!(meta.is_strictly_opaque_reorderable());

        let mut depth_only = make_opaque_gbuffer();
        depth_only.targets.NumRenderTargets = 0;
        depth_only.blend.RenderTarget[0].BlendEnable = true.into();
        let shadow_meta = classify_title_graphics(&depth_only, false);
        assert!(!shadow_meta.any_blend_enable);
        assert!(shadow_meta.depth_write);
        assert!(shadow_meta.is_strictly_opaque_reorderable());

        let mut int_target = make_opaque_gbuffer();
        int_target.targets.NumRenderTargets = 1;
        int_target.targets.RTFormats[0] = DXGI_FORMAT_R8_UINT;
        int_target.blend.RenderTarget[0].BlendEnable = true.into();
        let int_meta = classify_title_graphics(&int_target, false);
        assert!(!int_meta.any_blend_enable);
        assert!(int_meta.is_strictly_opaque_reorderable());
    }

    #[test]
    fn hazardous_blend_depth_stencil_bias_or_uav_passes_block_reordering() {
        let mut no_dsv = TitleGraphics::default();
        no_dsv.targets.NumRenderTargets = 1;
        no_dsv.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        assert!(!classify_title_graphics(&no_dsv, false).depth_write);
        assert!(!classify_title_graphics(&no_dsv, false).is_strictly_opaque_reorderable());

        let mut always = make_opaque_gbuffer();
        always.depth.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        let always_m = classify_title_graphics(&always, false);
        assert!(always_m.depth_write);
        assert!(!always_m.depth_func_monotonic);
        assert!(!always_m.is_strictly_opaque_reorderable());

        let mut blend0 = make_opaque_gbuffer();
        blend0.blend.RenderTarget[0].BlendEnable = true.into();
        assert!(classify_title_graphics(&blend0, false).any_blend_enable);
        assert!(!classify_title_graphics(&blend0, false).is_strictly_opaque_reorderable());

        let mut indep = make_opaque_gbuffer();
        indep.blend.IndependentBlendEnable = true.into();
        indep.blend.RenderTarget[2].BlendEnable = true.into();
        assert!(classify_title_graphics(&indep, false).any_blend_enable);
        assert!(!classify_title_graphics(&indep, false).is_strictly_opaque_reorderable());

        let mut logic = make_opaque_gbuffer();
        logic.blend.RenderTarget[0].LogicOpEnable = true.into();
        assert!(classify_title_graphics(&logic, false).any_blend_enable);
        assert!(!classify_title_graphics(&logic, false).is_strictly_opaque_reorderable());

        let mut stencil = make_opaque_gbuffer();
        stencil.depth.StencilEnable = true.into();
        stencil.depth.StencilWriteMask = 0xFF;
        assert!(classify_title_graphics(&stencil, false).stencil_write);
        assert!(!classify_title_graphics(&stencil, false).is_strictly_opaque_reorderable());

        let mut bias = make_opaque_gbuffer();
        bias.rasterizer.DepthBias = -4;
        assert!(classify_title_graphics(&bias, false).depth_biased);
        assert!(!classify_title_graphics(&bias, false).is_strictly_opaque_reorderable());

        let mut slope = make_opaque_gbuffer();
        slope.rasterizer.SlopeScaledDepthBias = 1.0;
        assert!(classify_title_graphics(&slope, false).depth_biased);
        assert!(!classify_title_graphics(&slope, false).is_strictly_opaque_reorderable());

        let uav_m = classify_title_graphics(&make_opaque_gbuffer(), true);
        assert!(uav_m.has_uav_write);
        assert!(!uav_m.is_strictly_opaque_reorderable());
    }
}
