//! Host pipelines for the title's pipelines (decision 0007, step 3).
//!
//! A host pipeline joins the title's graphics state with the translated
//! shaders, under a root signature of ours built from what the translated
//! shaders bind (`pegasus_shader::emit`): one block of root constants per
//! stage for its user data, root views where the title had root views,
//! static samplers for its immediate samplers, and heaps indexed directly.

use std::{
    ffi::{CStr, CString},
    fmt::Write as _,
    mem::ManuallyDrop,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

use windows::{
    Win32::Graphics::{Direct3D12::*, Dxgi::Common::*},
    core::{Interface, PCSTR},
};

use super::{Shader, Translated, blobs};
use crate::host::host;

mod root;
mod stream;

/// The graphics state of a creation's stream, kept as our own copy: the
/// title's stream is only alive during its call. Whatever the stream leaves
/// out stays at D3D12's default.
pub(crate) struct TitleGraphics {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    /// Whether the depth state came with the bounds test on (only the
    /// second depth subobject can say so).
    depth_bounds: bool,
    /// The input elements; each `SemanticName` points into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
}

// SAFETY: the only pointers inside are the input elements' names, which
// point at the heap buffers of the `CString`s the state owns; once built
// the state is only read.
unsafe impl Send for TitleGraphics {}
// SAFETY: see `Send`.
unsafe impl Sync for TitleGraphics {}

impl Default for TitleGraphics {
    /// D3D12's defaults for every subobject a stream may leave out.
    fn default() -> Self {
        let opaque = D3D12_RENDER_TARGET_BLEND_DESC {
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            SrcBlend: D3D12_BLEND_ONE,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            ..Default::default()
        };
        let untouched = D3D12_DEPTH_STENCILOP_DESC {
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
        };
        let depth = D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: true.into(),
            DepthFunc: D3D12_COMPARISON_FUNC_LESS,
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
            StencilReadMask: u8::MAX,
            StencilWriteMask: u8::MAX,
            FrontFace: untouched,
            BackFace: untouched,
            ..Default::default()
        };
        let rasterizer = D3D12_RASTERIZER_DESC {
            CullMode: D3D12_CULL_MODE_BACK,
            FillMode: D3D12_FILL_MODE_SOLID,
            DepthClipEnable: true.into(),
            ..Default::default()
        };
        Self {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [opaque; 8],
                ..Default::default()
            },
            sample_mask: !0,
            rasterizer,
            depth,
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: Default::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Render target formats of integers, which D3D12 cannot blend into.
const INTEGER_TARGETS: [DXGI_FORMAT; 21] = [
    DXGI_FORMAT_R32G32B32A32_UINT,
    DXGI_FORMAT_R32G32B32A32_SINT,
    DXGI_FORMAT_R32G32B32_UINT,
    DXGI_FORMAT_R32G32B32_SINT,
    DXGI_FORMAT_R16G16B16A16_UINT,
    DXGI_FORMAT_R16G16B16A16_SINT,
    DXGI_FORMAT_R32G32_UINT,
    DXGI_FORMAT_R32G32_SINT,
    DXGI_FORMAT_R10G10B10A2_UINT,
    DXGI_FORMAT_R8G8B8A8_UINT,
    DXGI_FORMAT_R8G8B8A8_SINT,
    DXGI_FORMAT_R16G16_UINT,
    DXGI_FORMAT_R16G16_SINT,
    DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_R32_SINT,
    DXGI_FORMAT_R8G8_UINT,
    DXGI_FORMAT_R8G8_SINT,
    DXGI_FORMAT_R16_UINT,
    DXGI_FORMAT_R16_SINT,
    DXGI_FORMAT_R8_UINT,
    DXGI_FORMAT_R8_SINT,
];

fn integer_format(format: DXGI_FORMAT) -> bool {
    INTEGER_TARGETS.contains(&format)
}

/// The blend state the host is given for the title's: no blending into an
/// integer render target. The console ignores blending on those and the
/// title leaves it on (the world does, on an `R8_UINT` target), but D3D12
/// forbids it: vkd3d-proton fails such a pipeline with `E_INVALIDARG`
/// ("using integer format is not supported") and its draws are lost. A
/// description shared by every target is first copied to each, so only the
/// integer ones lose their blending.
fn host_blend(title: &D3D12_BLEND_DESC, formats: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let bound = (formats.NumRenderTargets as usize).min(8);
    let shared = !title.IndependentBlendEnable.as_bool();
    let blends_at = |target: usize| {
        let source = if shared { 0 } else { target };
        title.RenderTarget[source].BlendEnable.as_bool()
    };
    let integer = |target: usize| integer_format(formats.RTFormats[target]);
    let mut host_side = *title;
    if (0..bound).any(|target| integer(target) && blends_at(target)) {
        if shared {
            host_side.IndependentBlendEnable = true.into();
            host_side.RenderTarget = [title.RenderTarget[0]; 8];
        }
        (0..bound)
            .filter(|&target| integer(target))
            .for_each(|target| host_side.RenderTarget[target].BlendEnable = false.into());
    }
    host_side
}

/// Stream subobject types the state takes, by their D3D12 number.
mod kind {
    use windows::Win32::Graphics::Direct3D12::*;
    pub(super) const BLEND: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND.0 as u32;
    pub(super) const SAMPLE_MASK: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK.0 as u32;
    pub(super) const RASTERIZER: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER.0 as u32;
    pub(super) const DEPTH: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL.0 as u32;
    pub(super) const INPUT_LAYOUT: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0 as u32;
    pub(super) const STRIP_CUT: u32 =
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE.0 as u32;
    pub(super) const TOPOLOGY: u32 =
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY.0 as u32;
    pub(super) const TARGETS: u32 =
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS.0 as u32;
    pub(super) const DEPTH_FORMAT: u32 =
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT.0 as u32;
    pub(super) const SAMPLES: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC.0 as u32;
    pub(super) const DEPTH1: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32;
}

/// A console format as the host's.
fn host_format(console: u32) -> DXGI_FORMAT {
    DXGI_FORMAT(crate::resource::pc_format(console) as i32)
}

impl TitleGraphics {
    /// Takes in one subobject of a stream: its type, then its data 4 bytes
    /// in (8 for one holding pointers). False for a type the state does not
    /// keep, or an input layout without elements.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `type_id`.
    pub(crate) unsafe fn read(&mut self, type_id: u32, at: *const u8) -> bool {
        // SAFETY: the caller's whole subobject; its data follows the type,
        // and each read below is of that type's own data.
        unsafe {
            let data = at.add(4);
            match type_id {
                kind::BLEND => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                kind::SAMPLE_MASK => self.sample_mask = data.cast::<u32>().read_unaligned(),
                kind::RASTERIZER => {
                    self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned()
                }
                kind::DEPTH => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                kind::DEPTH1 => {
                    let both = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = both.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        StencilEnable: both.StencilEnable,
                        StencilReadMask: both.StencilReadMask,
                        StencilWriteMask: both.StencilWriteMask,
                        FrontFace: both.FrontFace,
                        BackFace: both.BackFace,
                        DepthEnable: both.DepthEnable,
                        DepthWriteMask: both.DepthWriteMask,
                        DepthFunc: both.DepthFunc,
                    };
                }
                kind::INPUT_LAYOUT => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return false;
                    }
                    let given = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    let semantics = given
                        .iter()
                        .map(|element| CStr::from_ptr(element.SemanticName.0.cast()).to_owned())
                        .collect();
                    let fields: Vec<[u32; 6]> = given
                        .iter()
                        .map(|element| {
                            [
                                element.SemanticIndex,
                                element.Format.0 as u32,
                                element.InputSlot,
                                element.AlignedByteOffset,
                                element.InputSlotClass.0 as u32,
                                element.InstanceDataStepRate,
                            ]
                        })
                        .collect();
                    self.lay_out_inputs(semantics, fields);
                }
                kind::STRIP_CUT => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                kind::TOPOLOGY => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                kind::TARGETS => {
                    let mut targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for format in targets.RTFormats.iter_mut() {
                        *format = DXGI_FORMAT(crate::resource::target_format(
                            crate::resource::pc_format(format.0 as u32),
                        ) as i32);
                    }
                    self.targets = targets;
                }
                kind::DEPTH_FORMAT => {
                    self.depth_format = host_format(data.cast::<u32>().read_unaligned())
                }
                kind::SAMPLES => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    /// Sets the input layout from semantic names and, per element, its
    /// semantic index, format, input slot, byte offset, slot class and step
    /// rate (the fields an input element has besides its name), formats
    /// taken to the host's: what `read` does with an input layout.
    pub(crate) fn lay_out_inputs(
        &mut self,
        semantics: Vec<CString>,
        elements: impl IntoIterator<Item = [u32; 6]>,
    ) {
        let built = semantics.iter().zip(elements).map(
            |(semantic, [index, format, slot, offset, class, step])| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(semantic.as_ptr().cast()),
                SemanticIndex: index,
                Format: host_format(format),
                InputSlot: slot,
                AlignedByteOffset: offset,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(class as i32),
                InstanceDataStepRate: step,
            },
        );
        self.inputs = built.collect();
        // Moving the strings keeps their heap buffers where the names point.
        self.names = semantics;
    }

    /// All the state as text: part of a pipeline's blob name on disk and of
    /// the key a title pipeline keeps across runs, so its form stays fixed.
    pub(crate) fn describe(&self) -> String {
        let element_text = |(semantic, element): (&CString, &D3D12_INPUT_ELEMENT_DESC)| {
            let D3D12_INPUT_ELEMENT_DESC {
                SemanticIndex: index,
                Format: format,
                InputSlot: slot,
                AlignedByteOffset: offset,
                InputSlotClass: class,
                InstanceDataStepRate: step,
                ..
            } = *element;
            let format = format.0;
            format!(
                "{semantic:?} {index} {format} {slot} {offset} {} {step}",
                class.0
            )
        };
        let names = &self.names;
        let elements: Vec<String> = names.iter().zip(&self.inputs).map(element_text).collect();
        let mut text = format!(
            "{:?} {} {:?} {:?}",
            self.blend, self.sample_mask, self.rasterizer, self.depth
        );
        if self.depth_bounds {
            text.push_str(" depth-bounds");
        }
        let _ = write!(
            text,
            " {elements:?} {} {} {:?} {} {:?}",
            self.strip_cut.0, self.topology.0, self.targets, self.depth_format.0, self.samples
        );
        text
    }

    /// The depth state in the second form, which can carry the bounds test.
    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let one = self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthBoundsTestEnable: self.depth_bounds.into(),
            DepthEnable: one.DepthEnable,
            DepthWriteMask: one.DepthWriteMask,
            DepthFunc: one.DepthFunc,
            StencilEnable: one.StencilEnable,
            StencilReadMask: one.StencilReadMask,
            StencilWriteMask: one.StencilWriteMask,
            FrontFace: one.FrontFace,
            BackFace: one.BackFace,
        }
    }

    /// The vertex buffer slots the input layout reads, a bit each (slots
    /// past 31 count as 31).
    fn slots(&self) -> u32 {
        let mut mask = 0u32;
        for element in &self.inputs {
            mask |= 1 << element.InputSlot.min(31);
        }
        mask
    }

    /// The input elements, an appended element placed after the previous
    /// one in its slot.
    fn elements(&self) -> Vec<Input> {
        let mut slot_end = [0u32; 32];
        let mut placed = Vec::with_capacity(self.inputs.len());
        for element in &self.inputs {
            let slot = element.InputSlot.min(31);
            let format = element.Format.0 as u32;
            let end = &mut slot_end[slot as usize];
            let offset = match element.AlignedByteOffset {
                D3D12_APPEND_ALIGNED_ELEMENT => *end,
                given => given,
            };
            let size = crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32);
            *end = offset + size;
            let per_instance =
                element.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
            placed.push(Input {
                slot,
                offset,
                format,
                per_instance,
            });
        }
        placed
    }

    /// Deep-clones the title graphics state with repointed `SemanticName` pointers
    /// so promoted pipelines can lazily construct a paired baseline fallback PSO.
    fn clone_state(&self) -> Self {
        let names = self.names.clone();
        let inputs = self
            .inputs
            .iter()
            .zip(&names)
            .map(|(elem, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                ..*elem
            })
            .collect();
        Self {
            blend: self.blend,
            sample_mask: self.sample_mask,
            rasterizer: self.rasterizer,
            depth: self.depth,
            depth_bounds: self.depth_bounds,
            inputs,
            names,
            strip_cut: self.strip_cut,
            topology: self.topology,
            targets: self.targets,
            depth_format: self.depth_format,
            samples: self.samples,
        }
    }
}

/// An input element as a draw binds it: vertex buffer slot, byte offset,
/// format, and whether it steps per instance.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// Primitive topology types only the console has.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// Per-stage compact Tier-2 promoted `space2` descriptor table plan.
pub(crate) struct PromotedTablePlan {
    /// Root parameter index of the `D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE`.
    pub(crate) param: u32,
    /// Ordered entries written into contiguous dynamic slots `[0..entries.len())`.
    pub(crate) entries: Vec<pegasus_shader::emit::PromotedBinding>,
    /// Deterministic fingerprint of `(visibility, entries)` for per-list table caching.
    pub(crate) sig_hash: u64,
}

/// One stage of a host pipeline, and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// Root parameter of its user data, and how many dwords it holds.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Its root views' root parameters: (the title's, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs, each a table of one view.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// Tier-1 direct promoted `space2` Root CBVs: `(binding, root_param)`.
    pub(crate) promoted_cbvs: Vec<(pegasus_shader::emit::PromotedBinding, u32)>,
    /// Tier-2 compact promoted `space2` descriptor table (SRVs, UAVs, and any demoted CBVs).
    pub(crate) promoted_table: Option<PromotedTablePlan>,
    /// The program walks structures through the sites table
    /// (`pegasus_shader::emit::sites::listed`), with no host structure view
    /// bound; each bind tells `crate::rt::walks_bound`.
    pub(crate) walks_by_sites: bool,
    /// Its replacement takes structures from the view heap
    /// (`crate::shader_replace::heap_structures`); each bind keeps what the
    /// heap's structure slots hold (`crate::rt::heap_structures`).
    pub(crate) heap_holds_structures: bool,
    /// The stage runs the quad mask variant of its program
    /// (`Shader::masked_translated`).
    pub(crate) masked: bool,
    /// The stage runs the forced baseline (`space0`/`space1`) variant of its program
    /// (`Shader::translated_baseline`).
    pub(crate) baseline: bool,
    /// The stage's bind plan ([`BindPlan`]).
    pub(crate) bind_plan: BindPlan,
}

/// What binding a stage needs from its program alone, worked out once when
/// its host pipeline is made (for `crate::draw`'s `bind` and `table_lists`).
pub(crate) struct BindPlan {
    /// Its view tables are read through lists (`t<SLOT_TABLES>`).
    pub(crate) tables_by_list: bool,
    /// It reads title memory by address (`t<SLOT_MEMORY>`).
    pub(crate) reads_memory: bool,
    /// It traces a host structure (a root SRV of a structure view).
    pub(crate) traces_structures: bool,
    /// Root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`): a bit per slot.
    pub(crate) bias_bits: [u64; 4],
    /// Per structure view, where in the user data its title address is: root
    /// parameter and dword.
    pub(crate) structure_user:
        [Option<(u8, u32)>; pegasus_shader::emit::sites::RTAS_VIEWS as usize],
    /// Used-resource entries that are read through tables.
    pub(crate) table_entries: Vec<pegasus_shader::UsedResource>,
    /// Each table whose user-data dword the stage reads or whose entries it
    /// names, in root parameter order.
    pub(crate) table_plans: Vec<TableBinds>,
}

/// A [`BindPlan`]'s view of one table.
pub(crate) struct TableBinds {
    pub(crate) table_slot: u8,
    /// The used-resource entries in it.
    pub(crate) used: Vec<pegasus_shader::UsedResource>,
    /// Per entry up to the highest one named, the kind the stage first
    /// names it as.
    pub(crate) entry_kinds: Vec<Option<pegasus_shader::ResourceType>>,
    /// The named entries as bits (entry k: bit k % 64 of word k / 64), what
    /// a bind tests a list's owed entries against.
    pub(crate) named_mask: Vec<u64>,
    /// Views it picks by a root constant (`root_indexed_views`).
    pub(crate) root_picked: Vec<pegasus_shader::resource::RootIndexedView>,
    /// Entries the shader moves halves through (`half_views`), sorted, no
    /// repeats; then their dwords in the shader's order.
    pub(crate) half_entries: Vec<u32>,
    pub(crate) half_entry_dwords: Vec<u32>,
    /// Entries whose dword the shader takes as a view's slot only
    /// (`slot_views`), as bits like `named_mask`; `all_slot_only`: all of the
    /// table's. Elsewhere a buffer view's bytes may be named by place.
    pub(crate) slot_only_mask: Vec<u64>,
    pub(crate) all_slot_only: bool,
    /// Constant views of the table the shader reads (`constant_reads`):
    /// the view's dword, where its reads at fixed offsets end, and how many
    /// reads are at computed offsets. Diagnostics builds.
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_view_reads: Vec<(u32, u32, u32)>,
}

/// Sets bit `at` of a bit set kept in 64-bit words, growing it as needed.
fn set_bit(words: &mut Vec<u64>, at: usize) {
    let word = at / 64;
    if words.len() <= word {
        words.resize(word + 1, 0);
    }
    words[word] |= 1 << (at % 64);
}

impl TableBinds {
    /// The plan of table `slot`, from the program and its table entries.
    fn of(
        slot: u8,
        program: &pegasus_shader::emit::HostShader,
        table_used: &[pegasus_shader::UsedResource],
    ) -> TableBinds {
        use pegasus_shader::emit::EVERY_ENTRY;
        let used: Vec<_> = table_used
            .iter()
            .filter(|entry| entry.slot == slot)
            .copied()
            .collect();
        let mut named: Vec<Option<pegasus_shader::ResourceType>> = Vec::new();
        for entry in &used {
            let at = (entry.table_offset_dwords / 8) as usize;
            if at >= named.len() {
                named.resize(at + 1, None);
            }
            named[at].get_or_insert(entry.kind);
        }
        // Ensure every promoted `space2` binding is marked as read in its source
        // table so `table_lists` always performs its transitions, refreshes, and
        // `L833-844` stale-descriptor checks.
        for binding in &program.promoted {
            if binding.table_slot != slot {
                continue;
            }
            let at = (binding.table_dword / 8) as usize;
            if at >= named.len() {
                named.resize(at + 1, None);
            }
            let kind = match binding.kind {
                pegasus_shader::emit::PromotedKind::Cbv
                | pegasus_shader::emit::PromotedKind::RawCbvSrv => {
                    pegasus_shader::ResourceType::Cbv
                }
                pegasus_shader::emit::PromotedKind::Srv => pegasus_shader::ResourceType::Srv,
                pegasus_shader::emit::PromotedKind::Uav => pegasus_shader::ResourceType::Uav,
            };
            named[at].get_or_insert(kind);
        }
        // As many words as the highest named entry needs.
        let mut named_words: Vec<u64> = std::iter::repeat_n(0, named.len().div_ceil(64)).collect();
        named
            .iter()
            .enumerate()
            .filter(|(_, kind)| kind.is_some())
            .for_each(|(at, _)| set_bit(&mut named_words, at));
        let dwords: Vec<u32> = program
            .half_views
            .iter()
            .filter(|&&(table, _)| table == slot)
            .map(|&(_, dword)| dword)
            .collect();
        let entries: std::collections::BTreeSet<u32> =
            dwords.iter().map(|dword| dword / 8).collect();
        let mut slot_only_mask = Vec::new();
        let mut all_slot_only = false;
        for &(table, entry) in &program.slot_views {
            match (table == slot, entry == EVERY_ENTRY) {
                (true, true) => all_slot_only = true,
                (true, false) => set_bit(&mut slot_only_mask, entry as usize),
                _ => {}
            }
        }
        let root_picked = program
            .root_indexed_views
            .iter()
            .filter(|view| view.table_slot == slot)
            .copied()
            .collect();
        let first_kinds = named;
        // The table's constant views the shader reads, without the table.
        #[cfg(feature = "diagnostics")]
        let reads = program.constant_reads.iter().filter(|read| read.0 == slot);
        #[cfg(feature = "diagnostics")]
        let reads = reads
            .map(|&(_, view, end, computed)| (view, end, computed))
            .collect();
        Self {
            table_slot: slot,
            used,
            entry_kinds: first_kinds,
            named_mask: named_words,
            root_picked,
            half_entries: entries.into_iter().collect(),
            half_entry_dwords: dwords,
            slot_only_mask,
            all_slot_only,
            #[cfg(feature = "diagnostics")]
            constant_view_reads: reads,
        }
    }
}

impl BindPlan {
    fn of(translated: &Translated) -> BindPlan {
        use pegasus_shader::{
            RootType,
            emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites},
        };
        let program = &translated.host;
        let mut bias_bits = [0u64; 4];
        let mut addresses: [Option<(u8, u32)>; sites::RTAS_VIEWS as usize] = Default::default();
        for entry in &program.user_data {
            let RootType::Other(what) = entry.root else {
                continue;
            };
            if what == USER_VIEW_BIAS {
                bias_bits[usize::from(entry.slot / 64)] |= 1 << (entry.slot % 64);
            }
            // The first entry naming each structure view's address counts.
            let view = what.wrapping_sub(sites::USER_RTAS) as usize;
            if let Some(user @ None) = addresses.get_mut(view) {
                *user = Some((entry.slot, entry.dword));
            }
        }
        let through_tables: Vec<_> = translated
            .used
            .iter()
            .filter(|entry| entry.root == RootType::Table)
            .copied()
            .collect();
        let mut table_slots: Vec<u8> = program
            .user_data
            .iter()
            .filter(|entry| entry.root == RootType::Table)
            .map(|entry| entry.slot)
            .collect();
        table_slots.extend(through_tables.iter().map(|entry| entry.slot));
        table_slots.extend(program.promoted.iter().map(|entry| entry.table_slot));
        table_slots.sort_unstable();
        table_slots.dedup();
        let table_plans = table_slots
            .into_iter()
            .map(|slot| TableBinds::of(slot, program, &through_tables))
            .collect();
        let roots = &program.root_srvs;
        Self {
            tables_by_list: roots.contains(&SLOT_TABLES) || !program.promoted.is_empty(),
            reads_memory: roots.contains(&SLOT_MEMORY),
            traces_structures: roots.iter().copied().any(sites::is_rtas_slot),
            bias_bits,
            structure_user: addresses,
            table_entries: through_tables,
            table_plans,
        }
    }

    /// Whether root SRV `slot`'s raw view has its early bytes added by the
    /// shader.
    pub(crate) fn slot_biased(&self, slot: u8) -> bool {
        (self.bias_bits[usize::from(slot / 64)] >> (slot % 64)) & 1 == 1
    }
}

impl Stage {
    /// The translated program the stage runs: quad mask, forced baseline, or
    /// primary. Inlined into every bind.
    #[inline(always)]
    pub(crate) fn translated(&self) -> &Translated {
        let program = if self.masked {
            self.shader.masked_translated()
        } else if self.baseline {
            self.shader.translated_baseline()
        } else {
            self.shader.translated()
        };
        program.expect("host pipelines are made from translated shaders")
    }
}

/// Inputs retained on promoted pipelines to lazily construct their paired baseline
/// (`space0`/`space1`) fallback PSO on first draw-time validation fallback.
struct BaselineRecipe {
    shaders: Vec<Arc<Shader>>,
    graphics: Option<TitleGraphics>,
    quad: bool,
}

/// Typed opaque vs translucent / write-hazard classification derived once at
/// PSO creation from the effective host blend, depth/stencil, rasterizer, and
/// shader-stage UAV metadata.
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
    /// Conservative draw-reordering predicate for Phase 4 `MegaIndirect`:
    /// returns `true` iff draws write depth monotonically with zero blending,
    /// zero logic ops, zero stencil writes, zero depth bias, and zero shader
    /// UAV/image writes (Z-buffer resolves visibility deterministically).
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

/// Classifies a graphics or mesh pipeline's effective host blend, depth/stencil,
/// rasterizer bias, and UAV-write state for Phase 4 `MegaIndirect` bucketing.
///
/// Uses [`host_blend`] so console blending flags stripped from integer RTVs
/// (e.g. `R8_UINT`) do not falsely classify opaque integer-target passes as
/// blended, and checks `depth_format != DXGI_FORMAT_UNKNOWN` so color-only
/// passes inheriting [`TitleGraphics::default`]'s depth defaults are never
/// misclassified as depth-writing.
pub(crate) fn classify_title_graphics(g: &TitleGraphics, has_uav_write: bool) -> PipelineDrawMeta {
    let effective_blend = host_blend(&g.blend, &g.targets);
    let rt_count = (g.targets.NumRenderTargets as usize).min(8);
    let any_blend_enable = if rt_count == 0 {
        false
    } else if effective_blend.IndependentBlendEnable.as_bool() {
        (0..rt_count).any(|i| {
            effective_blend.RenderTarget[i].BlendEnable.as_bool()
                || effective_blend.RenderTarget[i].LogicOpEnable.as_bool()
        })
    } else {
        effective_blend.RenderTarget[0].BlendEnable.as_bool()
            || effective_blend.RenderTarget[0].LogicOpEnable.as_bool()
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

/// A title pipeline as the host has it.
pub(crate) struct HostPipeline {
    /// A compute pipeline; else graphics.
    pub(crate) compute: bool,
    /// A mesh pipeline: graphics without vertex input.
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// The vertex then the pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// True when at least one stage binds promoted `space2` root CBVs or compact tables.
    pub(crate) has_promoted: bool,
    /// True when any active host render target has color blending or logic ops enabled.
    pub(crate) any_blend_enable: bool,
    /// True when a DSV is bound with depth test enabled and `D3D12_DEPTH_WRITE_MASK_ALL`.
    pub(crate) depth_write: bool,
    /// True when `DepthFunc` is a monotonic Z-order test (`LESS`/`LESS_EQUAL`/`GREATER`/`GREATER_EQUAL`).
    pub(crate) depth_func_monotonic: bool,
    /// True when a DSV is bound with stencil testing enabled (`OMSetStencilRef` observable).
    pub(crate) stencil_enable: bool,
    /// True when a DSV is bound with stencil enabled and a non-zero `StencilWriteMask`.
    pub(crate) stencil_write: bool,
    /// True when rasterizer depth bias or slope-scaled depth bias is non-zero (e.g. coplanar decals).
    pub(crate) depth_biased: bool,
    /// True when any stage in this pipeline writes buffers or images through UAVs/raw memory.
    pub(crate) has_uav_write: bool,
    /// The vertex buffer slots it reads, a bit each.
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// It has the geometry stage that completes the console's rectangles
    /// (`pegasus_shader::emit::rect_list_gs`): its rectangle draws go out as
    /// the title gives them, three vertices to a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports of slow submissions (shared, so list notes
    /// need not allocate).
    pub(crate) name: std::sync::Arc<str>,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing; empty for compute.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// The title's sample count and sample mask for it (1 and all for
    /// compute), against which the quad sample mask is checked
    /// (see `crate::draw::State::quad_class`).
    pub(crate) title_samples: u32,
    pub(crate) title_sample_mask: u32,
    /// A quad mask variant (`super::masked_pipeline`) of a title pipeline that
    /// had no pixel stage and was given one (`super::quad_mask_stage`).
    pub(crate) pixel_stage_added: bool,
    /// The name the card's time in it is counted under
    /// (`crate::cardzones::pipeline`), made at its first mark and kept.
    pub(crate) zone_name: std::sync::OnceLock<&'static str>,
    /// Recipe and non-blocking async cache for the paired baseline fallback
    /// pipeline (populated only when `has_promoted` is true).
    baseline_recipe: Option<Box<BaselineRecipe>>,
    baseline_fallback: Arc<OnceLock<Option<HostPipeline>>>,
    baseline_started: AtomicBool,
}

/// Says that a pipeline gets no host pipeline, once for each reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SAID: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if said.iter().all(|earlier| *earlier != reason) {
        said.push(reason);
        tracing::warn!(shaders = ?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

/// The program a stage runs: quad mask, forced baseline, or plain primary.
fn translation(shader: &Shader, quad: bool, force_baseline: bool) -> Option<&Translated> {
    if quad {
        shader.masked_translated()
    } else if force_baseline {
        shader.translated_baseline()
    } else {
        shader.translated()
    }
}

/// A stage of a pipeline being made: its shader, which stages of the
/// root signature see its bindings, and whether it runs the quad mask
/// variant of its program.
type Lined<'a> = (&'a Arc<Shader>, D3D12_SHADER_VISIBILITY, bool);

/// The code of a stage that may be absent, as bytes (none: empty).
fn stage_code(program: Option<&Translated>) -> &[u8] {
    program.map_or(&[], |translated| translated.host.dxil.as_slice())
}

/// Bytes as a shader for a description.
fn bytecode(code: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        BytecodeLength: code.len(),
        pShaderBytecode: code.as_ptr().cast(),
    }
}

/// Everything a pipeline is made from once its root signature is.
struct Made<'a> {
    shaders: &'a [Arc<Shader>],
    /// The shaders as text: the pipeline's name in reports and tools.
    listed: String,
    host: &'static crate::host::Host,
    lineup: Vec<Lined<'a>>,
    force_baseline: bool,
    root: ID3D12RootSignature,
    /// The serialized root signature and the static samplers' places in
    /// the driver: part of every blob name on disk.
    named_root: Vec<u8>,
    bound: Vec<Stage>,
    /// The pixel stage made for a quad mask variant that had none.
    added_pixel: bool,
}

impl Made<'_> {
    /// Stage `at`'s code, borrowed (a stage's DXIL runs to hundreds of
    /// kilobytes); empty past the last stage.
    fn code(&self, at: usize) -> &[u8] {
        stage_code(
            self.lineup
                .get(at)
                .and_then(|&(shader, _, quad)| translation(shader, quad, self.force_baseline)),
        )
    }

    /// Stage `at` as a description takes it: none past the last stage.
    fn shader(&self, at: usize) -> D3D12_SHADER_BYTECODE {
        match self
            .lineup
            .get(at)
            .and_then(|&(shader, _, quad)| translation(shader, quad, self.force_baseline))
        {
            Some(program) => bytecode(&program.host.dxil),
            None => D3D12_SHADER_BYTECODE::default(),
        }
    }

    /// Logs that the host would not make the pipeline, with the debug
    /// layer's messages.
    fn refused(&self, what: &str, error: &windows::core::Error) {
        let shaders = self.shaders;
        tracing::warn!(%error, ?shaders, "{what}: refused");
        self.host.log_messages();
    }

    /// The pipeline as the host has it, from the made `pso`: what every
    /// kind shares, with the title's sample count and mask from `title`
    /// (one sample, every one enabled, without).
    fn finish(self, pso: ID3D12PipelineState, title: Option<&TitleGraphics>) -> HostPipeline {
        tracing::trace!(shaders = ?self.shaders, "{}: made", self.kind());
        crate::host::name(&pso, || self.listed.clone());
        let (count, mask) = match title {
            Some(g) => (g.samples.Count.max(1), g.sample_mask),
            None => (1, u32::MAX),
        };
        let has_promoted = self
            .bound
            .iter()
            .any(|st| !st.promoted_cbvs.is_empty() || st.promoted_table.is_some());
        let stage_uav_write = self.bound.iter().any(|st| {
            let tr = st.translated();
            tr.writes || tr.writes_images
        });
        let draw_meta = match title {
            Some(g) => classify_title_graphics(g, stage_uav_write),
            None => PipelineDrawMeta {
                any_blend_enable: false,
                depth_write: false,
                depth_func_monotonic: false,
                stencil_enable: false,
                stencil_write: false,
                depth_biased: false,
                has_uav_write: stage_uav_write,
            },
        };
        HostPipeline {
            pso,
            root: self.root,
            stages: self.bound,
            has_promoted,
            any_blend_enable: draw_meta.any_blend_enable,
            depth_write: draw_meta.depth_write,
            depth_func_monotonic: draw_meta.depth_func_monotonic,
            stencil_enable: draw_meta.stencil_enable,
            stencil_write: draw_meta.stencil_write,
            depth_biased: draw_meta.depth_biased,
            has_uav_write: draw_meta.has_uav_write,
            compute: title.is_none(),
            mesh: false,
            name: Arc::from(self.listed.as_str()),
            title_samples: count,
            title_sample_mask: mask,
            pixel_stage_added: self.added_pixel,
            slots: 0,
            inputs: Vec::new(),
            rects: false,
            state: String::new(),
            zone_name: OnceLock::new(),
            baseline_recipe: None,
            baseline_fallback: Arc::new(OnceLock::new()),
            baseline_started: AtomicBool::new(false),
        }
    }

    /// Logged before the driver compiles the pipeline, so that a crash in
    /// its compiler leaves this line with no "made" line after it.
    fn creating(&self) {
        tracing::trace!(shaders = ?self.shaders, "host pipeline: creating");
    }

    /// What the log calls the pipeline.
    fn kind(&self) -> &'static str {
        match self.lineup.first() {
            Some(&(_, D3D12_SHADER_VISIBILITY_MESH, _)) => "host mesh pipeline",
            _ => "host pipeline",
        }
    }

    fn compute(self) -> Option<HostPipeline> {
        let desc = compute_desc(&self.root, self.shader(0));
        let key = blobs::name("compute", &self.named_root, &[self.code(0)], "");
        self.creating();
        let outcome = {
            let hash = &self.lineup[0].0.hash;
            let _compiling = pegasus_core::crash_context::ContextGuard::enter_fmt(format_args!(
                "compiling compute pipeline {hash}"
            ));
            let device = &self.host.device;
            let seh_on = super::seh_guard::is_guard_enabled_for(self.host.is_nvidia());
            blobs::pipeline(&key, "compute", |blob| {
                super::seh_guard::create_pso_guarded(&key, "compute", seh_on, || {
                    // SAFETY: the description and the blob are alive for the call.
                    unsafe { device.CreateComputePipelineState(&*desc.holding(blob)) }
                })
            })
        };
        match outcome {
            Ok(pso) => Some(self.finish(pso, None)),
            Err(error) => {
                self.refused("host pipeline", &error);
                None
            }
        }
    }

    fn mesh(
        self,
        g: &TitleGraphics,
        sample_mask: u32,
        depth_bounds: bool,
        state: &str,
    ) -> Option<HostPipeline> {
        // "triangles": the stream names its topology (`stream::mesh`).
        let codes = [self.code(0), self.code(1)];
        let key = blobs::name("mesh triangles", &self.named_root, &codes, state);
        self.creating();
        let outcome = {
            let listed = &self.listed;
            let _compiling = pegasus_core::crash_context::ContextGuard::enter_fmt(format_args!(
                "compiling mesh pipeline {listed}"
            ));
            let subobjects = stream::mesh(
                &self.root,
                self.shader(0),
                self.shader(1),
                g,
                sample_mask,
                depth_bounds,
            );
            let seh_on = super::seh_guard::is_guard_enabled_for(self.host.is_nvidia());
            subobjects.make(&self.host.device, &key, "mesh", seh_on)
        };
        match outcome {
            Ok(pso) => Some(HostPipeline {
                mesh: true,
                ..self.finish(pso, Some(g))
            }),
            Err(error) => {
                // A pipeline whose blob is on disk is not made now
                // (`blobs::unless_on_disk`), and that is no refusal.
                if !blobs::warm_skipped() {
                    self.refused("host mesh pipeline", &error);
                }
                None
            }
        }
    }

    fn graphics(
        self,
        g: &TitleGraphics,
        sample_mask: u32,
        depth_bounds: bool,
        state: &str,
    ) -> Option<HostPipeline> {
        let shaders = self.shaders;
        // The title's rectangles get a geometry stage that completes each
        // from the three vertices the vertex shader made. When it is not
        // made (here or by the host), `draw` falls back on its own way of
        // drawing rectangles.
        let mut rect_gs: Option<Vec<u8>> = None;
        if g.topology.0 == RECTANGLES {
            let vertex = &translation(self.lineup[0].0, false, self.force_baseline)?
                .host
                .dxil;
            let pixel = self
                .lineup
                .get(1)
                .and_then(|&(shader, _, quad)| translation(shader, quad, self.force_baseline));
            match pegasus_shader::emit::rect_list_gs(vertex, pixel.map(|p| p.host.dxil.as_slice()))
            {
                Ok(code) => rect_gs = Some(code),
                Err(why) => tracing::warn!(
                    error = %why,
                    ?shaders,
                    "rectangle geometry stage: not made, the draws fall back"
                ),
            }
        }
        let mut desc = graphics_desc(
            &self.root,
            self.shader(0),
            self.shader(1),
            rect_gs.as_ref(),
            g,
            sample_mask,
        );
        // With the geometry stage the pipeline is named apart on disk.
        let blob_name = |with_gs: Option<&Vec<u8>>| {
            let (vertex, pixel) = (self.code(0), self.code(1));
            match with_gs {
                None => blobs::name("graphics", &self.named_root, &[vertex, pixel], state),
                Some(code) => blobs::name(
                    "graphics rectangles",
                    &self.named_root,
                    &[vertex, pixel, code.as_slice()],
                    state,
                ),
            }
        };
        let device = &self.host.device;
        let seh_on = super::seh_guard::is_guard_enabled_for(self.host.is_nvidia());
        let attempt = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                // Only a stream can turn the bounds test on.
                return stream::depth_bounds(&self.root, desc, g.depth1())
                    .make(device, name, "graphics", seh_on);
            }
            blobs::pipeline(name, "graphics", |blob| {
                super::seh_guard::create_pso_guarded(name, "graphics", seh_on, || {
                    // SAFETY: the description and the blob are alive for the call.
                    unsafe { device.CreateGraphicsPipelineState(&*desc.holding(blob)) }
                })
            })
        };
        self.creating();
        let listed = &self.listed;
        let compiling = pegasus_core::crash_context::ContextGuard::enter_fmt(format_args!(
            "compiling graphics pipeline {listed}"
        ));
        let outcome = match attempt(&desc, &blob_name(rect_gs.as_ref())) {
            // A pipeline whose blob is on disk is not made now
            // (`blobs::unless_on_disk`).
            Err(_) if blobs::warm_skipped() => return None,
            // The host would not take the geometry stage: once more
            // without it.
            Err(_) if rect_gs.is_some() => {
                tracing::warn!(
                    ?shaders,
                    "host pipeline: refused with the rectangle geometry stage, made again without it"
                );
                self.host.log_messages();
                rect_gs = None;
                desc.GS = D3D12_SHADER_BYTECODE::default();
                attempt(&desc, &blob_name(None))
            }
            first => first,
        };
        drop(compiling);
        let pso = match outcome {
            Ok(pso) => pso,
            Err(error) => {
                self.refused("host pipeline", &error);
                return None;
            }
        };
        let mut pipeline = self.finish(pso, Some(g));
        tracing::trace!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..(g.targets.NumRenderTargets as usize).min(8)],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host pipeline: title graphics state taken"
        );
        pipeline.slots = g.slots();
        pipeline.inputs = g.elements();
        pipeline.rects = rect_gs.is_some();
        pipeline.state = listing(g, depth_bounds);
        Some(pipeline)
    }
}

/// Whether a pipeline that asks for the depth bounds test gets it: not on
/// a host GPU without it, where its draws pass at every depth (said the
/// first few times).
fn bounds_test(asked: bool, host: &crate::host::Host) -> bool {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static UNMET: AtomicU64 = AtomicU64::new(0);
    let unmet = asked && !host.depth_bounds();
    if unmet && UNMET.fetch_add(1, Relaxed) < 4 {
        tracing::warn!(
            "depth bounds test: a pipeline enables it and the host GPU does not support it, \
             its draws pass at every depth"
        );
    }
    asked && !unmet
}

impl HostPipeline {
    /// Conservative Phase 4 `MegaIndirect` cross-PSO reordering gate:
    /// `true` iff this is a graphics/mesh pipeline whose draws write depth
    /// monotonically without blending, logic ops, stencil writes, depth bias,
    /// or shader UAV writes.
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

    /// Returns the paired baseline (`space0`/`space1`-only) fallback pipeline
    /// once built, kicking off an asynchronous background build on first
    /// draw-time fallback so a cold `nvgpucomp64` compile never stalls the live
    /// render thread (preventing RAGE's 25s watchdog crash).
    pub(crate) fn baseline_fallback(&self) -> Option<&HostPipeline> {
        if let Some(cached) = self.baseline_fallback.get() {
            return cached.as_ref();
        }
        let recipe = self.baseline_recipe.as_deref()?;
        if !self.baseline_started.swap(true, Ordering::AcqRel) {
            let slot = Arc::clone(&self.baseline_fallback);
            let shaders = recipe.shaders.clone();
            let graphics = recipe.graphics.as_ref().map(TitleGraphics::clone_state);
            let quad = recipe.quad;
            let _ = std::thread::Builder::new()
                .name("pegasus-space2-fallback".to_owned())
                .stack_size(8 * 1024 * 1024)
                .spawn(move || {
                    let built = Self::build_with_mode(&shaders, graphics.as_ref(), quad, true);
                    let _ = slot.set(built);
                });
        }
        None
    }

    /// Builds an ephemeral in-memory compute `HostPipeline` directly on the
    /// host D3D12 device WITHOUT touching `pipeline::blobs`, `blobs::MADE`,
    /// `created`, or `warm-manifest` (zero disk cache churn).
    ///
    /// Used by Section 4.5 Omnissiah RT plug-ins for their small fixed set of
    /// on-demand compute pipeline variants.
    pub(crate) fn build_ephemeral_compute(
        shader: Arc<Shader>,
        label: &str,
    ) -> Option<HostPipeline> {
        let host = host()?;
        let device = &host.device;
        let shaders = [shader];
        let lineup: Vec<Lined> = vec![(&shaders[0], D3D12_SHADER_VISIBILITY_ALL, false)];
        let translated = translation(&shaders[0], false, false)?;
        let (layout, bound) = root::Layout::of_mode(&lineup, false)?;
        let (root, named_root) = match layout.make(device, true) {
            Ok(signature) => signature,
            Err(error) => {
                tracing::warn!(%error, label, "omnissiah ephemeral compute root signature refused");
                return None;
            }
        };
        let cs_bc = bytecode(&translated.host.dxil);
        let desc = compute_desc(&root, cs_bc);
        let seh_on = super::seh_guard::is_guard_enabled_for(host.is_nvidia());
        let outcome = super::seh_guard::create_pso_guarded(label, "compute-plugin", seh_on, || {
            // SAFETY: `desc` and its borrowed root signature + DXIL slice stay alive for the call.
            unsafe { device.CreateComputePipelineState(&desc) }
        });
        let pso = match outcome {
            Ok(pso) => pso,
            Err(error) => {
                tracing::warn!(%error, label, "omnissiah ephemeral compute PSO refused");
                host.log_messages();
                return None;
            }
        };
        let made = Made {
            shaders: &shaders,
            listed: label.to_owned(),
            host,
            lineup,
            force_baseline: false,
            root,
            named_root,
            bound,
            added_pixel: false,
        };
        Some(made.finish(pso, None))
    }

    /// A host pipeline for vertex (or mesh) and pixel shaders under the
    /// title's graphics state `g`, or for one compute shader; with `quad`,
    /// the graphics one's quad mask variant (`super::masked_pipeline`).
    /// `None` when it cannot be made, said once per reason.
    pub(crate) fn build(
        shaders: &[Arc<Shader>],
        g: Option<&TitleGraphics>,
        quad: bool,
    ) -> Option<HostPipeline> {
        if let Some(mut built) = Self::build_with_mode(shaders, g, quad, false) {
            if built.has_promoted {
                built.baseline_recipe = Some(Box::new(BaselineRecipe {
                    shaders: shaders.to_vec(),
                    graphics: g.map(TitleGraphics::clone_state),
                    quad,
                }));
            }
            return Some(built);
        }
        if blobs::warm_skipped() {
            return None;
        }
        let any_promoted = shaders.iter().any(|sh| {
            sh.translated()
                .is_some_and(|tr| !tr.host.promoted.is_empty())
        });
        if any_promoted {
            tracing::debug!(
                ?shaders,
                "space2: promoted pipeline layout or compilation fell back to baseline"
            );
            return Self::build_with_mode(shaders, g, quad, true);
        }
        None
    }

    fn build_with_mode(
        shaders: &[Arc<Shader>],
        g: Option<&TitleGraphics>,
        quad: bool,
        force_baseline: bool,
    ) -> Option<HostPipeline> {
        let _span = pegasus_tracy::zone!("host pipeline", "{shaders:?}");
        let listed = format!("{shaders:?}");
        // What this thread has on disk from here on, for the report if the
        // host device is removed.
        blobs::label(listed.clone());
        let named = |stage: &str| shaders.iter().find(|shader| shader.stage == stage);
        let compute = matches!(shaders, [only] if only.stage == "compute");
        let known = |shader: &Arc<Shader>| matches!(shader.stage, "vertex" | "mesh" | "pixel");
        let unmade = if !compute && !shaders.iter().all(known) {
            Some("only vertex, mesh, pixel and compute stages are translated")
        } else if compute && quad {
            Some("a quad mask variant of a compute pipeline")
        } else {
            None
        };
        if let Some(reason) = unmade {
            return refuse(reason, shaders);
        }
        let front = named("mesh").or_else(|| named("vertex"));
        let pixel = named("pixel");
        // A quad mask variant of a pipeline with no pixel stage is given
        // one, made from its front stage.
        let added = match (quad, pixel, front) {
            (true, None, Some(front)) => Some(super::quad_mask_stage(front)?),
            _ => None,
        };
        let lineup: Vec<Lined> = if compute {
            vec![(&shaders[0], D3D12_SHADER_VISIBILITY_ALL, false)]
        } else {
            let Some(front) = front else {
                return refuse("no vertex or mesh shader", shaders);
            };
            let seen_by = match front.stage {
                "mesh" => D3D12_SHADER_VISIBILITY_MESH,
                _ => D3D12_SHADER_VISIBILITY_VERTEX,
            };
            let pixels = pixel
                .map(|ps| (ps, true))
                .into_iter()
                .chain(added.as_ref().map(|ps| (ps, false)));
            std::iter::once((front, seen_by, false))
                .chain(pixels.map(|(ps, own)| (ps, D3D12_SHADER_VISIBILITY_PIXEL, own && quad)))
                .collect()
        };
        let mesh = lineup[0].1 == D3D12_SHADER_VISIBILITY_MESH;
        if mesh && !host()?.mesh_shaders() {
            return refuse(
                "the host GPU has no mesh shaders (or no shader model 6.6)",
                shaders,
            );
        }
        // Every stage translated, in order, before anything is made.
        if lineup
            .iter()
            .any(|&(shader, _, quad)| translation(shader, quad, force_baseline).is_none())
        {
            return None;
        }
        let host = host()?;

        let device = &host.device;
        let (layout, bound) = root::Layout::of_mode(&lineup, force_baseline)?;
        // Where the driver keeps each stage's static samplers
        // (`super::samplers`), asked before the root signature is made.
        let mut sampler_places: Vec<u8> = Vec::new();
        for &(shader, _, quad) in &lineup {
            let program = &translation(shader, quad, force_baseline)?.host;
            sampler_places.extend(super::samplers::places(device, &program.static_samplers));
        }
        let (root, mut named_root) = match layout.make(device, compute) {
            Ok(signature) => signature,
            Err(error) => {
                tracing::warn!(%error, ?shaders, "host root signature: refused");
                return None;
            }
        };
        named_root.append(&mut sampler_places);
        let made = Made {
            shaders,
            listed,
            host,
            lineup,
            force_baseline,
            root,
            named_root,
            bound,
            added_pixel: added.is_some(),
        };
        if compute {
            return made.compute();
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = bounds_test(g.depth_bounds, host);
        // The quad mask variant samples with every sample on: the quad mask
        // stands in for the title's sample mask.
        let (sample_mask, state) = match quad {
            true => (u32::MAX, format!("{} quad mask", g.describe())),
            false => (g.sample_mask, g.describe()),
        };
        if mesh {
            made.mesh(g, sample_mask, depth_bounds, &state)
        } else {
            made.graphics(g, sample_mask, depth_bounds, &state)
        }
    }
}

/// A description that can carry a cached pipeline from disk to the driver
/// (see `pipeline::blobs`).
trait TakesBlob: Sized {
    fn blob_field(&mut self) -> &mut D3D12_CACHED_PIPELINE_STATE;

    /// A copy holding `blob` (none: an empty cached pipeline). Bit for
    /// bit, and never dropped: the root signature in it is a borrowed
    /// pointer that neither copy releases.
    fn holding(&self, blob: Option<&[u8]>) -> ManuallyDrop<Self> {
        // SAFETY: plain data and the borrowed pointer above; the copy is
        // never dropped.
        let mut held = ManuallyDrop::new(unsafe { std::ptr::read(self) });
        *held.blob_field() = cached_blob(blob);
        held
    }
}

impl TakesBlob for D3D12_COMPUTE_PIPELINE_STATE_DESC {
    fn blob_field(&mut self) -> &mut D3D12_CACHED_PIPELINE_STATE {
        &mut self.CachedPSO
    }
}

impl TakesBlob for D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    fn blob_field(&mut self) -> &mut D3D12_CACHED_PIPELINE_STATE {
        &mut self.CachedPSO
    }
}

/// A cached pipeline as a description or a stream holds it: `blob`, or
/// none.
fn cached_blob(blob: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    let Some(bytes) = blob else {
        return D3D12_CACHED_PIPELINE_STATE::default();
    };
    let (start, size) = (bytes.as_ptr(), bytes.len());
    D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: start.cast(),
        CachedBlobSizeInBytes: size,
    }
}

/// A borrowed root signature in a description: the pointer copied, no
/// reference taken, so the description must never release it.
fn borrowed_root(root: &ID3D12RootSignature) -> ManuallyDrop<Option<ID3D12RootSignature>> {
    // SAFETY: the same pointer, owned by `root`; the description holding
    // it never drops it.
    ManuallyDrop::new(Some(unsafe {
        ID3D12RootSignature::from_raw(root.as_raw())
    }))
}

/// The compute description of a stage's code.
fn compute_desc(
    root: &ID3D12RootSignature,
    cs: D3D12_SHADER_BYTECODE,
) -> D3D12_COMPUTE_PIPELINE_STATE_DESC {
    D3D12_COMPUTE_PIPELINE_STATE_DESC {
        CS: cs,
        pRootSignature: borrowed_root(root),
        ..Default::default()
    }
}

/// The graphics description of the title's state `g` with the stages'
/// code. The console's rectangle and quad topologies draw as triangles on
/// the host (`draw`); the blend state loses blending into integer targets
/// (`host_blend`).
fn graphics_desc(
    root: &ID3D12RootSignature,
    vs: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    rect_gs: Option<&Vec<u8>>,
    g: &TitleGraphics,
    mask: u32,
) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    let host_side = host_blend(&g.blend, &g.targets);
    let topology = if matches!(g.topology.0, RECTANGLES | QUADS) {
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
    } else {
        g.topology
    };
    let layout = D3D12_INPUT_LAYOUT_DESC {
        NumElements: g.inputs.len() as u32,
        pInputElementDescs: g.inputs.as_ptr(),
    };
    D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: borrowed_root(root),
        VS: vs,
        PS: ps,
        GS: rect_gs.map_or_else(D3D12_SHADER_BYTECODE::default, |code| bytecode(code)),
        BlendState: host_side,
        SampleMask: mask,
        RasterizerState: g.rasterizer,
        DepthStencilState: g.depth,
        InputLayout: layout,
        IBStripCutValue: g.strip_cut,
        PrimitiveTopologyType: topology,
        NumRenderTargets: g.targets.NumRenderTargets,
        RTVFormats: g.targets.RTFormats,
        DSVFormat: g.depth_format,
        SampleDesc: g.samples,
        ..Default::default()
    }
}

/// A graphics pipeline's depth, stencil, cull and blend state in short,
/// for the frame listing.
fn listing(g: &TitleGraphics, depth_bounds: bool) -> String {
    let depth = &g.depth;
    let first = &g.blend.RenderTarget[0];
    let face = |side: &D3D12_DEPTH_STENCILOP_DESC| {
        let (fail, depth_fail, pass) = (
            side.StencilFailOp.0,
            side.StencilDepthFailOp.0,
            side.StencilPassOp.0,
        );
        format!(
            "fail {fail} depth-fail {depth_fail} pass {pass} func {}",
            side.StencilFunc.0
        )
    };
    let mut text = format!(
        "depth {} write {} func {}",
        depth.DepthEnable.as_bool(),
        depth.DepthWriteMask.0,
        depth.DepthFunc.0
    );
    if depth_bounds {
        text += " bounds true";
    }
    let _ = write!(
        text,
        "; stencil {} read {:#x} write {:#x} front [{}] back [{}]",
        depth.StencilEnable.as_bool(),
        depth.StencilReadMask,
        depth.StencilWriteMask,
        face(&depth.FrontFace),
        face(&depth.BackFace)
    );
    let _ = write!(
        text,
        "; cull {} front-ccw {}",
        g.rasterizer.CullMode.0,
        g.rasterizer.FrontCounterClockwise.as_bool()
    );
    let _ = write!(
        text,
        "; blend {} src {} dst {} op {} mask {:#x}",
        first.BlendEnable.as_bool(),
        first.SrcBlend.0,
        first.DestBlend.0,
        first.BlendOp.0,
        first.RenderTargetWriteMask
    );
    text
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

#[cfg(test)]
mod sharing_tests {
    use windows::Win32::Graphics::{
        Direct3D::{D3D_FEATURE_LEVEL_11_0, ID3DBlob},
        Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4},
    };

    use super::*;

    /// Bytes read back through a description pointing at them: what blob
    /// names were made of before they borrowed the code (none for an
    /// absent stage).
    fn read_back(code: Option<&[u8]>) -> Vec<u8> {
        let shader = code.map(bytecode).unwrap_or_default();
        match shader.pShaderBytecode.is_null() {
            true => Vec::new(),
            // SAFETY: the description points at `code`, alive here.
            false => unsafe {
                std::slice::from_raw_parts(
                    shader.pShaderBytecode.cast::<u8>(),
                    shader.BytecodeLength,
                )
                .to_vec()
            },
        }
    }

    #[test]
    fn blob_names_from_borrowed_code_match_those_from_copies() {
        let long: Vec<u8> = (0..4096u32).map(|n| (n * 31 % 251) as u8).collect();
        let short: Vec<u8> = (0..777u32).map(|n| (n * 7 % 13) as u8).collect();
        let (root, extra) = ([9u8, 8, 7], [5u8; 33]);
        let cases: [(&str, Vec<Option<&[u8]>>, &str); 4] = [
            ("compute", vec![Some(&long)], ""),
            ("graphics", vec![Some(&long), Some(&short)], "state"),
            ("graphics", vec![Some(&long), None], "state"),
            (
                "mesh triangles",
                vec![Some(&short), Some(&long)],
                "mesh state",
            ),
        ];
        for (kind, stages, state) in cases {
            let owned: Vec<Vec<u8>> = stages.iter().map(|&code| read_back(code)).collect();
            let mut copied: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
            let mut borrowed: Vec<&[u8]> =
                stages.iter().map(|code| code.unwrap_or_default()).collect();
            let named = |codes: &[&[u8]]| blobs::name(kind, &root, codes, state);
            assert_eq!(named(&borrowed), named(&copied), "{kind}");
            // And with a geometry stage after them.
            borrowed.push(&extra);
            copied.push(&extra);
            assert_eq!(
                named(&borrowed),
                named(&copied),
                "{kind} with a geometry stage"
            );
        }
        assert_eq!(stage_code(None), &[] as &[u8]);
    }

    /// A version 1.1 root signature of one block of `count` root
    /// constants, serialized.
    fn constants_root(count: u32) -> Vec<u8> {
        let block = D3D12_ROOT_PARAMETER1 {
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    Num32BitValues: count,
                    ..Default::default()
                },
            },
        };
        let blocks = [block];
        let one = D3D12_ROOT_SIGNATURE_DESC1 {
            pParameters: blocks.as_ptr(),
            NumParameters: blocks.len() as u32,
            ..Default::default()
        };
        let versioned = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: one },
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        };
        let mut out: Option<ID3DBlob> = None;
        // SAFETY: the description points at `block`, alive for the call;
        // the blob's bytes are copied out while it lives.
        unsafe {
            D3D12SerializeVersionedRootSignature(&versioned, &mut out, None).expect("serialized");
            let out = out.expect("a blob");
            std::slice::from_raw_parts(out.GetBufferPointer().cast::<u8>(), out.GetBufferSize())
                .to_vec()
        }
    }

    /// A D3D12 device on `adapter` (none: the default one).
    fn device_on(adapter: Option<&windows::core::IUnknown>) -> ID3D12Device {
        let mut made: Option<ID3D12Device> = None;
        // SAFETY: an ordinary device creation.
        unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut made) }.expect("a device");
        made.expect("a device")
    }

    #[test]
    #[ignore = "needs a hardware D3D12 adapter as well as WARP"]
    fn each_device_keeps_its_own_root_signatures_and_device2() {
        let hardware = device_on(None);
        // SAFETY: ordinary DXGI calls.
        let warp_adapter: IDXGIAdapter = unsafe {
            CreateDXGIFactory1::<IDXGIFactory4>()
                .expect("a factory")
                .EnumWarpAdapter()
        }
        .expect("the WARP adapter");
        let warp = device_on(Some(&warp_adapter.cast().expect("IUnknown")));
        assert_ne!(warp.as_raw(), hardware.as_raw(), "two devices");
        let address = |root: &ID3D12RootSignature| root.as_raw();

        let (four, eight) = (constants_root(4), constants_root(8));
        let first = root::shared(&hardware, &four).expect("made");
        let again = root::shared(&hardware, &four).expect("kept");
        assert_eq!(
            address(&first),
            address(&again),
            "one root signature per device and bytes"
        );
        let other = root::shared(&hardware, &eight).expect("made");
        assert_ne!(address(&first), address(&other));
        let on_warp = root::shared(&warp, &four).expect("made on WARP");
        assert_ne!(
            address(&first),
            address(&on_warp),
            "another device makes its own"
        );
        let warp_again = root::shared(&warp, &four).expect("kept");
        assert_eq!(address(&on_warp), address(&warp_again));
        for attempt in ["first", "second"] {
            let bad = root::shared(&hardware, b"not a root signature");
            assert!(bad.is_err(), "{attempt}: a failure is not kept");
        }

        let kept = stream::kept_device2(&hardware).expect("ID3D12Device2");
        let kept_again = stream::kept_device2(&hardware).expect("kept");
        assert!(std::ptr::eq(kept, kept_again));
        assert!(
            stream::kept_device2(&warp).is_none(),
            "another device asks afresh"
        );
    }
}

#[cfg(test)]
mod mega_meta_tests {
    use super::*;

    fn opaque_gbuffer() -> TitleGraphics {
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
    fn opaque_gbuffer_and_depth_only_shadow_passes_are_reorderable() {
        let g = opaque_gbuffer();
        let meta = classify_title_graphics(&g, false);
        assert!(!meta.any_blend_enable);
        assert!(meta.depth_write);
        assert!(meta.depth_func_monotonic);
        assert!(!meta.stencil_write);
        assert!(!meta.depth_biased);
        assert!(!meta.has_uav_write);
        assert!(meta.is_strictly_opaque_reorderable());

        // Depth-only shadow pass: NumRenderTargets == 0 ignores stale RT[0] blend bit.
        let mut shadow = opaque_gbuffer();
        shadow.targets.NumRenderTargets = 0;
        shadow.blend.RenderTarget[0].BlendEnable = true.into();
        let shadow_meta = classify_title_graphics(&shadow, false);
        assert!(!shadow_meta.any_blend_enable);
        assert!(shadow_meta.depth_write);
        assert!(shadow_meta.is_strictly_opaque_reorderable());

        // Console blend bit on integer RTV (R8_UINT) is stripped by `host_blend`.
        let mut int_rt = opaque_gbuffer();
        int_rt.targets.NumRenderTargets = 1;
        int_rt.targets.RTFormats[0] = DXGI_FORMAT_R8_UINT;
        int_rt.blend.RenderTarget[0].BlendEnable = true.into();
        let int_meta = classify_title_graphics(&int_rt, false);
        assert!(!int_meta.any_blend_enable);
        assert!(int_meta.is_strictly_opaque_reorderable());
    }

    #[test]
    fn blended_non_depth_biased_stencil_uav_and_always_passes_are_never_reordered() {
        // Color-only pass inheriting default depth struct with DXGI_FORMAT_UNKNOWN.
        let mut color_only = TitleGraphics::default();
        color_only.targets.NumRenderTargets = 1;
        color_only.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        assert!(!classify_title_graphics(&color_only, false).depth_write);
        assert!(!classify_title_graphics(&color_only, false).is_strictly_opaque_reorderable());

        // DepthFunc::ALWAYS overwrites depth unconditionally in draw order.
        let mut always = opaque_gbuffer();
        always.depth.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        let always_meta = classify_title_graphics(&always, false);
        assert!(always_meta.depth_write);
        assert!(!always_meta.depth_func_monotonic);
        assert!(!always_meta.is_strictly_opaque_reorderable());

        // Standard translucent blend on RT0.
        let mut blended = opaque_gbuffer();
        blended.blend.RenderTarget[0].BlendEnable = true.into();
        assert!(classify_title_graphics(&blended, false).any_blend_enable);
        assert!(!classify_title_graphics(&blended, false).is_strictly_opaque_reorderable());

        // Independent blend enabled only on RT2.
        let mut ind = opaque_gbuffer();
        ind.blend.IndependentBlendEnable = true.into();
        ind.blend.RenderTarget[2].BlendEnable = true.into();
        assert!(classify_title_graphics(&ind, false).any_blend_enable);
        assert!(!classify_title_graphics(&ind, false).is_strictly_opaque_reorderable());

        // LogicOp enabled.
        let mut logic = opaque_gbuffer();
        logic.blend.RenderTarget[0].LogicOpEnable = true.into();
        assert!(classify_title_graphics(&logic, false).any_blend_enable);
        assert!(!classify_title_graphics(&logic, false).is_strictly_opaque_reorderable());

        // Stencil write enabled.
        let mut stencil = opaque_gbuffer();
        stencil.depth.StencilEnable = true.into();
        stencil.depth.StencilWriteMask = 0xFF;
        assert!(classify_title_graphics(&stencil, false).stencil_write);
        assert!(!classify_title_graphics(&stencil, false).is_strictly_opaque_reorderable());

        // Depth bias / slope-scaled depth bias (coplanar decals).
        let mut biased = opaque_gbuffer();
        biased.rasterizer.DepthBias = -4;
        assert!(classify_title_graphics(&biased, false).depth_biased);
        assert!(!classify_title_graphics(&biased, false).is_strictly_opaque_reorderable());

        let mut sloped = opaque_gbuffer();
        sloped.rasterizer.SlopeScaledDepthBias = 1.0;
        assert!(classify_title_graphics(&sloped, false).depth_biased);
        assert!(!classify_title_graphics(&sloped, false).is_strictly_opaque_reorderable());

        // Shader UAV/image writes.
        let uav_meta = classify_title_graphics(&opaque_gbuffer(), true);
        assert!(uav_meta.has_uav_write);
        assert!(!uav_meta.is_strictly_opaque_reorderable());
    }
}
