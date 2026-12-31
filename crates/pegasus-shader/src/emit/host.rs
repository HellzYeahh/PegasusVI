//! D3D12 host pipeline verification harness for emitted DXIL modules.

use std::ffi::CString;
#[cfg(test)]
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::{Interface, PCSTR};

use super::HostShader;
use super::container::SigElement;
use crate::dxbc::{Container, FourCC};

pub struct Host {
    pub device: ID3D12Device,
}

/// Global lock guarding WARP/GPU device instantiation during unit tests so
/// parallel test threads do not race inside the software rasterizer.
#[cfg(test)]
pub(crate) static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

/// What the stage declares that a pipeline must match.
fn sig(dxil: &[u8], fourcc: FourCC) -> Result<Vec<SigElement>, String> {
    let container = Container::parse(dxil).map_err(|e| e.to_string())?;
    container.part(fourcc).map_or_else(
        || Ok(Vec::new()),
        |part| super::signature(part.data).map_err(|e| e.to_string()),
    )
}

// Vertex inputs use their declared width. A color target always has four channels.
fn format(comp: u8, cols: u8) -> DXGI_FORMAT {
    match (comp, cols.clamp(1, 4)) {
        (9, 1) => DXGI_FORMAT_R32_FLOAT,
        (9, 2) => DXGI_FORMAT_R32G32_FLOAT,
        (9, 3) => DXGI_FORMAT_R32G32B32_FLOAT,
        (9, _) => DXGI_FORMAT_R32G32B32A32_FLOAT,
        (4, 1) => DXGI_FORMAT_R32_SINT,
        (4, 2) => DXGI_FORMAT_R32G32_SINT,
        (4, 3) => DXGI_FORMAT_R32G32B32_SINT,
        (4, _) => DXGI_FORMAT_R32G32B32A32_SINT,
        (_, 1) => DXGI_FORMAT_R32_UINT,
        (_, 2) => DXGI_FORMAT_R32G32_UINT,
        (_, 3) => DXGI_FORMAT_R32G32B32_UINT,
        (_, _) => DXGI_FORMAT_R32G32B32A32_UINT,
    }
}

#[derive(Default)]
struct PixelState {
    blend: D3D12_BLEND_DESC,
    targets: D3D12_RT_FORMAT_ARRAY,
    depth: D3D12_DEPTH_STENCIL_DESC,
    dsv: DXGI_FORMAT,
}

impl PixelState {
    fn from_outputs(outputs: &[SigElement]) -> Self {
        let mut state = Self::default();
        for target in &mut state.blend.RenderTarget {
            target.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        }
        for output in outputs {
            match output.kind {
                16 => {
                    let row = output.row.unwrap_or(0);
                    state.targets.RTFormats[row as usize] = format(output.comp, 4);
                    state.targets.NumRenderTargets = state.targets.NumRenderTargets.max(row + 1);
                }
                17..=19 => {
                    state.depth.DepthEnable = true.into();
                    state.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
                    state.depth.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
                }
                20 => state.depth.StencilEnable = true.into(),
                _ => {}
            }
        }
        // A stencil output needs a combined format even when it precedes depth.
        state.dsv = if state.depth.StencilEnable.as_bool() {
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        } else if state.depth.DepthEnable.as_bool() {
            DXGI_FORMAT_D32_FLOAT
        } else {
            DXGI_FORMAT_UNKNOWN
        };
        state
    }
}

fn rasterizer() -> D3D12_RASTERIZER_DESC {
    D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE_SOLID,
        CullMode: D3D12_CULL_MODE_NONE,
        DepthClipEnable: true.into(),
        ..Default::default()
    }
}

const SINGLE_SAMPLE: DXGI_SAMPLE_DESC = DXGI_SAMPLE_DESC {
    Count: 1,
    Quality: 0,
};

fn bytecode(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    }
}

/// # Safety
/// Keep the caller's reference live until the synchronous PSO call returns.
/// The descriptor must never release the borrowed interface.
unsafe fn borrowed_root(
    root: &ID3D12RootSignature,
) -> std::mem::ManuallyDrop<Option<ID3D12RootSignature>> {
    // SAFETY: ManuallyDrop suppresses Release on this borrow of the COM pointer.
    std::mem::ManuallyDrop::new(Some(unsafe { std::ptr::read(root) }))
}

fn error_text(code: i32, message: &str) -> String {
    if message.is_empty() {
        format!("HRESULT 0x{code:08X}")
    } else {
        format!("{message} (HRESULT 0x{code:08X})")
    }
}

fn err(e: windows::core::Error) -> String {
    error_text(e.code().0, &e.message())
}

// SAFETY: a successful fill must supply a D3D12_MESSAGE whose description
// remains readable until the next call. The queue is drained once per error.
unsafe fn drain_messages(
    text: &mut String,
    count: u64,
    mut read: impl FnMut(u64, Option<*mut D3D12_MESSAGE>, &mut usize) -> bool,
    clear: impl FnOnce(),
) {
    let mut storage = Vec::<D3D12_MESSAGE>::new();
    let header = size_of::<D3D12_MESSAGE>();
    for index in 0..count {
        let mut size = 0;
        if !read(index, None, &mut size) || size < header {
            continue;
        }
        storage.resize(size.div_ceil(header), Default::default());
        if !read(index, Some(storage.as_mut_ptr()), &mut size) || size < header {
            continue;
        }
        let message = &storage[0];
        if message.pDescription.is_null() || message.DescriptionByteLength == 0 {
            continue;
        }
        // SAFETY: the queue populated the aligned storage above. Omit its trailing NUL.
        let bytes = unsafe {
            std::slice::from_raw_parts(message.pDescription, message.DescriptionByteLength - 1)
        };
        text.push_str(" | ");
        text.push_str(&String::from_utf8_lossy(bytes));
    }
    clear();
}

impl Host {
    /// Creates a D3D12 device on the primary hardware adapter (or WARP when `PEGASUS_WARP=1`).
    pub fn new() -> Result<Host, String> {
        let warp = crate::env_var("PEGASUS_WARP").is_ok_and(|v| v == "1");
        // SAFETY: debug and device out parameters are initialized Options.
        unsafe {
            // `PEGASUS_D3D12_DEBUG`: the debug layer, whose messages a
            // refused pipeline's error then carries.
            if crate::env_var_os("PEGASUS_D3D12_DEBUG").is_some() {
                let mut debug: Option<ID3D12Debug> = None;
                if let (Ok(()), Some(layer)) = (D3D12GetDebugInterface(&mut debug), debug) {
                    layer.EnableDebugLayer();
                }
            }
            let mut device = None;
            let created = if !warp {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)
            } else {
                let factory: IDXGIFactory4 = CreateDXGIFactory2(Default::default()).map_err(err)?;
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
            };
            created.map_err(err)?;
            let device: ID3D12Device = device.ok_or("no device")?;
            // Reject headless machines where the default D3D12 adapter falls back to software/WARP.
            if !warp {
                let factory: IDXGIFactory4 = CreateDXGIFactory2(Default::default()).map_err(err)?;
                let info = factory
                    .EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid())
                    .and_then(|adapter| adapter.GetDesc1());
                if info.is_ok_and(|desc| {
                    desc.Flags & 2 != 0 || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c)
                }) {
                    return Err("the default device is the software adapter".to_owned());
                }
            }
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_SHADER_MODEL,
                    (&raw mut sm).cast(),
                    size_of::<D3D12_FEATURE_DATA_SHADER_MODEL>() as u32,
                )
                .map_err(err)?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(format!(
                    "adapter shader model {:#x} is below required SM 6.6",
                    sm.HighestShaderModel.0
                ));
            }
            Ok(Host { device })
        }
    }

    /// The root signature translated shaders expect: user data per stage
    /// at `b0`, immediate samplers per stage at `s<n>`, heaps directly
    /// indexed.
    pub fn root_signature(
        &self,
        vs: &HostShader,
        ps: &HostShader,
    ) -> Result<ID3D12RootSignature, String> {
        self.root_signature_for(&[
            (vs, D3D12_SHADER_VISIBILITY_VERTEX),
            (ps, D3D12_SHADER_VISIBILITY_PIXEL),
        ])
    }

    /// The root signature for these stages: user data of stage k is root
    /// parameter k, root views follow.
    pub fn root_signature_for(
        &self,
        stages: &[(&HostShader, D3D12_SHADER_VISIBILITY)],
    ) -> Result<ID3D12RootSignature, String> {
        Self::with_root_desc(stages, |desc| {
            let mut blob = None;
            let mut error = None;
            // SAFETY: with_root_desc owns all arrays referenced by desc for this call.
            unsafe {
                D3D12SerializeVersionedRootSignature(desc, &mut blob, Some(&mut error))
                    .map_err(err)?;
                let blob: ID3DBlob = blob.ok_or("no root signature blob")?;
                let bytes = std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast(),
                    blob.GetBufferSize(),
                );
                self.device.CreateRootSignature(0, bytes).map_err(err)
            }
        })
    }

    fn with_root_desc<R>(
        stages: &[(&HostShader, D3D12_SHADER_VISIBILITY)],
        consume: impl FnOnce(&D3D12_VERSIONED_ROOT_SIGNATURE_DESC) -> R,
    ) -> R {
        let mut params = Vec::with_capacity(stages.len());
        let mut views = Vec::new();
        let mut samplers = Vec::new();
        for &(shader, visibility) in stages {
            let constants = D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: super::USER_DATA_SPACE,
                Num32BitValues: shader.user_data_dwords().max(1),
            };
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: constants,
                },
                ShaderVisibility: visibility,
            });
            for (slots, ty) in [
                (&shader.root_cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV),
                (&shader.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV),
                (&shader.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV),
            ] {
                views.extend(slots.iter().map(|&slot| (slot, ty)));
            }
            for (register, sampler) in shader.static_samplers.iter().enumerate() {
                let [u, v, w] = sampler
                    .address
                    .map(|mode| D3D12_TEXTURE_ADDRESS_MODE(mode as i32));
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    ShaderRegister: register as u32,
                    RegisterSpace: super::SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                    Filter: D3D12_FILTER(sampler.filter as i32),
                    AddressU: u,
                    AddressV: v,
                    AddressW: w,
                    MipLODBias: sampler.mip_lod_bias,
                    MinLOD: sampler.min_lod,
                    MaxLOD: sampler.max_lod,
                    MaxAnisotropy: sampler.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(sampler.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(sampler.border as i32),
                });
            }
        }
        // Shared slots follow all stage constants. D3D's parameter types order CBV, SRV, UAV.
        views.sort_unstable_by_key(|&(slot, ty)| (slot, ty.0));
        for group in views.chunk_by(|a, b| a == b) {
            let (slot, ty) = group[0];
            let view = D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: slot.into(),
                RegisterSpace: super::ROOT_CBV_SPACE,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            };
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: ty,
                Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: view },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
        }
        // Compiler 3.0–6.0 direct `space2` promoted CBVs and compact SRV/UAV tables with
        // strict 64-DW root-signature budget arbitration (demoting excess CBVs into each
        // stage's 1-DW `DATA_VOLATILE | DESCRIPTORS_VOLATILE` descriptor table).
        const MAX_ROOT_DWORDS: u32 = 64;
        let baseline_dw: u32 = params
            .iter()
            .map(|p| match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                    // SAFETY: union arm matches `ParameterType`.
                    unsafe { p.Anonymous.Constants.Num32BitValues }
                }
                D3D12_ROOT_PARAMETER_TYPE_CBV
                | D3D12_ROOT_PARAMETER_TYPE_SRV
                | D3D12_ROOT_PARAMETER_TYPE_UAV => 2,
                _ => 1,
            })
            .fold(0u32, u32::saturating_add);

        let mut per_stage_cbvs: Vec<Vec<super::PromotedBinding>> = Vec::with_capacity(stages.len());
        let mut per_stage_raw: Vec<Vec<super::PromotedBinding>> = Vec::with_capacity(stages.len());
        let mut per_stage_views: Vec<Vec<super::PromotedBinding>> =
            Vec::with_capacity(stages.len());
        let mut raw_dw = 0u32;
        for &(s, _) in stages {
            let mut cbvs = Vec::new();
            let mut raws = Vec::new();
            let mut views = Vec::new();
            for &b in &s.promoted {
                match b.kind {
                    super::PromotedKind::Cbv => cbvs.push(b),
                    super::PromotedKind::RawCbvSrv => {
                        raws.push(b);
                        raw_dw = raw_dw.saturating_add(2);
                    }
                    super::PromotedKind::Srv | super::PromotedKind::Uav => views.push(b),
                }
            }
            cbvs.sort_by_key(|b| b.register);
            raws.sort_by_key(|b| b.register);
            views.sort_by_key(|b| (b.kind, b.register));
            per_stage_cbvs.push(cbvs);
            per_stage_raw.push(raws);
            per_stage_views.push(views);
        }

        // Arbitrate Tier-1 Root CBVs vs Tier-2 PromotedTable CBVs within 64 DW.
        let total_cbvs: usize = per_stage_cbvs.iter().map(Vec::len).sum();
        let mut keep_root_mask = if total_cbvs <= 16 {
            let mut best: Option<((u32, u32, u32), u32)> = None;
            for mask in 0..(1u32 << total_cbvs) {
                let mut extra = raw_dw;
                let mut kept = 0u32;
                let mut prio = 0u32;
                let mut bit = 0usize;
                for (cbvs, views) in per_stage_cbvs.iter().zip(&per_stage_views) {
                    let mut r_s = 0u32;
                    let mut d_s = 0u32;
                    for _ in cbvs {
                        if ((mask >> bit) & 1) != 0 {
                            r_s += 1;
                            prio |= 1u32 << (total_cbvs - 1 - bit);
                        } else {
                            d_s += 1;
                        }
                        bit += 1;
                    }
                    let has_tbl = !views.is_empty() || d_s > 0;
                    extra = extra.saturating_add(2 * r_s + u32::from(has_tbl));
                    kept += r_s;
                }
                let total = baseline_dw.saturating_add(extra);
                if total <= MAX_ROOT_DWORDS {
                    let score = (kept, u32::MAX - total, prio);
                    if best.is_none_or(|(bs, _)| score > bs) {
                        best = Some((score, mask));
                    }
                }
            }
            best.map_or(0, |(_, m)| m)
        } else {
            0
        };

        let mut promoted_ranges: Vec<D3D12_DESCRIPTOR_RANGE1> = Vec::new();
        let mut promoted_tables: Vec<(D3D12_SHADER_VISIBILITY, usize, usize)> = Vec::new();
        for (stage_idx, &(_, vis)) in stages.iter().enumerate() {
            for &b in &per_stage_raw[stage_idx] {
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: b.register,
                            RegisterSpace: super::PROMOTED_SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                        },
                    },
                    ShaderVisibility: vis,
                });
            }
            let mut demoted_cbvs = Vec::new();
            for &b in &per_stage_cbvs[stage_idx] {
                let keep_root = (keep_root_mask & 1) != 0;
                keep_root_mask >>= 1;
                if keep_root {
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: b.register,
                                RegisterSpace: super::PROMOTED_SPACE,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: vis,
                    });
                } else {
                    demoted_cbvs.push(b);
                }
            }
            let mut table_entries = per_stage_views[stage_idx].clone();
            table_entries.extend(demoted_cbvs);
            if !table_entries.is_empty() {
                let first_range = promoted_ranges.len();
                let mut idx = 0usize;
                while idx < table_entries.len() {
                    let head = table_entries[idx];
                    let mut run_len = 1u32;
                    while idx + (run_len as usize) < table_entries.len() {
                        let next = table_entries[idx + (run_len as usize)];
                        if next.kind == head.kind
                            && next.register == head.register.saturating_add(run_len)
                        {
                            run_len += 1;
                        } else {
                            break;
                        }
                    }
                    let range_type = match head.kind {
                        super::PromotedKind::Cbv => D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
                        super::PromotedKind::Srv | super::PromotedKind::RawCbvSrv => {
                            D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                        }
                        super::PromotedKind::Uav => D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                    };
                    promoted_ranges.push(D3D12_DESCRIPTOR_RANGE1 {
                        RangeType: range_type,
                        NumDescriptors: run_len,
                        BaseShaderRegister: head.register,
                        RegisterSpace: super::PROMOTED_SPACE,
                        OffsetInDescriptorsFromTableStart: idx as u32,
                        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                            | D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE,
                    });
                    idx += run_len as usize;
                }
                let range_count = promoted_ranges.len() - first_range;
                promoted_tables.push((vis, first_range, range_count));
            }
        }
        for (vis, first_range, range_count) in promoted_tables {
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                        pDescriptorRanges: promoted_ranges[first_range..].as_ptr(),
                        NumDescriptorRanges: range_count as u32,
                    },
                },
                ShaderVisibility: vis,
            });
        }
        let layout = D3D12_ROOT_SIGNATURE_DESC1 {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: samplers.len() as u32,
            pStaticSamplers: samplers.as_ptr(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
        };
        consume(&D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: layout },
        })
    }

    /// A compute pipeline; user data is root parameter 0.
    pub fn compute_pipeline(
        &self,
        cs: &HostShader,
    ) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
        let root = self.root_signature_for(&[(cs, D3D12_SHADER_VISIBILITY_ALL)])?;
        let pso = self.compute_pipeline_with(&root, &cs.dxil)?;
        Ok((root, pso))
    }

    pub fn compute_pipeline_with(
        &self,
        root: &ID3D12RootSignature,
        cs: &[u8],
    ) -> Result<ID3D12PipelineState, String> {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            // SAFETY: root outlives the descriptor and the device call below.
            pRootSignature: unsafe { borrowed_root(root) },
            CS: bytecode(cs),
            ..Default::default()
        };
        let _span = pegasus_tracy::zone!("pegasus::host::create_compute_pso");
        // SAFETY: the description points at live data.
        unsafe { self.device.CreateComputePipelineState(&desc) }.map_err(|e| self.explained(e))
    }

    /// The error with the debug layer's messages since the last call, if
    /// the layer is on (`PEGASUS_D3D12_DEBUG`).
    fn explained(&self, e: windows::core::Error) -> String {
        let mut reason = err(e);
        if let Ok(info) = self.device.cast::<ID3D12InfoQueue>() {
            // SAFETY: GetMessage writes the description into the supplied buffer.
            unsafe {
                drain_messages(
                    &mut reason,
                    info.GetNumStoredMessages(),
                    |index, dst, size| info.GetMessage(index, dst, size).is_ok(),
                    || info.ClearStoredMessages(),
                );
            }
        }
        reason
    }

    /// A graphics pipeline from a vertex and a pixel shader, with float or
    /// integer 32-bit targets as the pixel shader writes them.
    pub fn pipeline(
        &self,
        vs: &HostShader,
        ps: &HostShader,
    ) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
        let root = self.root_signature(vs, ps)?;
        let pso = self.pipeline_with(&root, &vs.dxil, &ps.dxil)?;
        Ok((root, pso))
    }

    /// A graphics pipeline with the given root signature; vertex inputs
    /// packed in register order.
    pub fn pipeline_with(
        &self,
        root: &ID3D12RootSignature,
        vs: &[u8],
        ps: &[u8],
    ) -> Result<ID3D12PipelineState, String> {
        let inputs = sig(vs, FourCC::ISG1)?;
        let mut names = Vec::with_capacity(inputs.len());
        let mut layout = Vec::with_capacity(inputs.len());
        for input in inputs {
            if input.kind != 0 {
                continue;
            }
            let name = CString::new(input.name).unwrap();
            layout.push(D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: input.index,
                Format: format(input.comp, input.cols),
                AlignedByteOffset: D3D12_APPEND_ALIGNED_ELEMENT,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                ..Default::default()
            });
            // PCSTR borrows the string's allocation until pipeline creation completes.
            names.push(name);
        }
        let pixel = PixelState::from_outputs(&sig(ps, FourCC::OSG1)?);
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: root outlives the descriptor and the device call below.
            pRootSignature: unsafe { borrowed_root(root) },
            VS: bytecode(vs),
            PS: bytecode(ps),
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: layout.as_ptr(),
                NumElements: layout.len() as u32,
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            RasterizerState: rasterizer(),
            SampleDesc: SINGLE_SAMPLE,
            SampleMask: u32::MAX,
            BlendState: pixel.blend,
            RTVFormats: pixel.targets.RTFormats,
            NumRenderTargets: pixel.targets.NumRenderTargets,
            DSVFormat: pixel.dsv,
            DepthStencilState: pixel.depth,
            ..Default::default()
        };
        let _span = pegasus_tracy::zone!("pegasus::host::create_graphics_pso");
        // SAFETY: the description points at live data.
        let pso = unsafe { self.device.CreateGraphicsPipelineState(&desc) };
        pso.map_err(|e| self.explained(e))
    }

    /// A mesh pipeline from a mesh and a pixel shader (user data of the mesh
    /// stage is root parameter 0, the pixel stage's 1).
    pub fn mesh_pipeline(
        &self,
        ms: &HostShader,
        ps: &HostShader,
    ) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
        let root = self.root_signature_for(&[
            (ms, D3D12_SHADER_VISIBILITY_MESH),
            (ps, D3D12_SHADER_VISIBILITY_PIXEL),
        ])?;
        let pso = self.mesh_pipeline_with(&root, &ms.dxil, &ps.dxil)?;
        Ok((root, pso))
    }

    /// A mesh pipeline with the given root signature: the pipeline-state
    /// stream form, with the targets [`Host::pipeline_with`] would use.
    pub fn mesh_pipeline_with(
        &self,
        root: &ID3D12RootSignature,
        ms: &[u8],
        ps: &[u8],
    ) -> Result<ID3D12PipelineState, String> {
        /// A stream subobject: its type, then its description, pointer-aligned.
        #[repr(C, align(8))]
        struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);
        #[repr(C)]
        struct Stream {
            root: Sub<*mut std::ffi::c_void>,
            ms: Sub<D3D12_SHADER_BYTECODE>,
            ps: Sub<D3D12_SHADER_BYTECODE>,
            blend: Sub<D3D12_BLEND_DESC>,
            mask: Sub<u32>,
            raster: Sub<D3D12_RASTERIZER_DESC>,
            depth: Sub<D3D12_DEPTH_STENCIL_DESC>,
            targets: Sub<D3D12_RT_FORMAT_ARRAY>,
            dsv: Sub<DXGI_FORMAT>,
            samples: Sub<DXGI_SAMPLE_DESC>,
        }
        let pixel = PixelState::from_outputs(&sig(ps, FourCC::OSG1)?);
        let mut stream = Stream {
            root: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
                root.as_raw(),
            ),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, bytecode(ms)),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, bytecode(ps)),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, pixel.blend),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, u32::MAX),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, rasterizer()),
            depth: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
                pixel.depth,
            ),
            targets: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                pixel.targets,
            ),
            dsv: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                pixel.dsv,
            ),
            samples: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
                SINGLE_SAMPLE,
            ),
        };
        let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
            SizeInBytes: size_of::<Stream>(),
            pPipelineStateSubobjectStream: (&raw mut stream).cast(),
        };
        let device: ID3D12Device2 = self.device.cast().map_err(err)?;
        let _span = pegasus_tracy::zone!("pegasus::host::create_mesh_pso");
        // SAFETY: the stream points at live data and outlives the call.
        unsafe { device.CreatePipelineState(&desc) }.map_err(|e| self.explained(e))
    }
}

fn float_output(name: &str, kind: u8, interp: u8, row: u32) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    }
}

/// A vertex shader that feeds `ps`'s inputs (zeros) and a position.
pub fn stub_vs(ps: &HostShader) -> Result<HostShader, String> {
    let mut outputs = sig(&ps.dxil, FourCC::ISG1)?;
    let mut highest = None;
    let mut positioned = false;
    outputs.retain(|element| {
        if !matches!(element.kind, 0 | 3 | 6 | 7) {
            return false;
        }
        positioned |= element.kind == 3;
        highest = highest.max(element.row);
        true
    });
    if !positioned {
        outputs.push(float_output(
            "SV_Position",
            3,
            4,
            highest.map_or(0, |row| row + 1),
        ));
    }
    Ok(stub(false, outputs))
}

/// A pixel shader that reads nothing and writes target 0.
pub fn stub_ps() -> HostShader {
    stub(true, vec![float_output("SV_Target", 16, 0, 0)])
}

fn stub(pixel: bool, mut outputs: Vec<SigElement>) -> HostShader {
    use super::bitcode::{Attr, Term};
    let mut s = super::shader::Shader::new(pixel);
    for (id, output) in outputs.iter_mut().enumerate() {
        output.usage = output.component_mask();
        if output.cols == 0 {
            continue;
        }
        let (op, zero) = match output.comp {
            9 => ("storeOutput.f32", s.m.f32(0)),
            _ => ("storeOutput.i32", s.m.i32(0)),
        };
        let id = s.m.i32(id as u32);
        let row = s.m.i32(0);
        for col in 0..output.cols {
            let args = [id, row, s.m.i8(col), zero];
            s.op(s.entry, op, Attr::NoUnwind, s.t.void, 5, &args);
        }
    }
    s.outputs = outputs;
    s.m.terminate(s.entry, Term::Ret);
    HostShader {
        stage: if pixel {
            crate::native::HwStage::Ps
        } else {
            crate::native::HwStage::Vs
        },
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::default(),
        half_accesses: 0u32,
        lds_meetings: [0u32; 2],
        constant_reads: Vec::default(),
        slot_views: Vec::default(),
        promoted: Vec::default(),
        writes_resource_heap: false,
        uses_heap_rtas: false,
        #[cfg(test)]
        lds_allocated_bytes: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_codes_survive_missing_and_duplicate_messages() {
        assert_eq!(error_text(-1, ""), "HRESULT 0xFFFFFFFF");
        assert_eq!(error_text(-1, "failed"), "failed (HRESULT 0xFFFFFFFF)");
        assert_ne!(error_text(-1, "failed"), error_text(-2, "failed"));
    }

    #[test]
    fn failed_or_short_queries_never_fill_and_each_batch_clears_once() {
        let mut text = String::from("base");
        let mut fills = Vec::new();
        let mut clears = 0;
        let header = size_of::<D3D12_MESSAGE>();
        for count in [5, 0] {
            // SAFETY: the test fills only the supplied header and points it at static bytes.
            unsafe {
                drain_messages(
                    &mut text,
                    count,
                    |i, out, size| {
                        if let Some(out) = out {
                            fills.push(i);
                            (*out).pDescription = c"detail".as_ptr().cast();
                            (*out).DescriptionByteLength = 7;
                            return i == 4;
                        }
                        *size = [header, 0, header - 1, header, header][i as usize];
                        i != 0
                    },
                    || clears += 1,
                );
            }
        }
        assert_eq!(fills, [3, 4]);
        assert_eq!(clears, 2);
        assert_eq!(text, "base | detail");
    }

    #[test]
    fn stub_position_follows_sparse_retained_rows_unless_already_present() {
        use super::super::container;
        let mut ps = stub_ps();
        let mut inputs = vec![
            float_output("COLOR", 0, 2, 5),
            float_output("SV_Target", 16, 0, 8),
        ];
        for expected in [6, 1] {
            let data = container::signature(&inputs, true);
            ps.dxil = container::build(&[(b"ISG1", &data)]);
            let vs = stub_vs(&ps).unwrap();
            let outputs = sig(&vs.dxil, FourCC::OSG1).unwrap();
            let positions: Vec<_> = outputs
                .iter()
                .filter(|e| e.kind == 3)
                .map(|e| e.row)
                .collect();
            assert_eq!(positions, [Some(expected)]);
            inputs.push(float_output("SV_Position", 3, 4, 1));
        }
    }

    #[test]
    fn sparse_targets_and_stencil_before_depth() {
        let mut last = float_output("SV_Target", 16, 0, 7);
        last.comp = 4;
        last.cols = 1;
        let state = PixelState::from_outputs(&[
            float_output("SV_StencilRef", 20, 0, 0),
            last,
            float_output("SV_Depth", 17, 0, 0),
        ]);
        assert_eq!(state.targets.NumRenderTargets, 8);
        assert_eq!(state.targets.RTFormats[0], DXGI_FORMAT_UNKNOWN);
        assert_eq!(state.targets.RTFormats[7], DXGI_FORMAT_R32G32B32A32_SINT);
        assert_eq!(state.dsv, DXGI_FORMAT_D32_FLOAT_S8X24_UINT);
        assert!(state.depth.StencilEnable.as_bool() && state.depth.DepthEnable.as_bool());
        assert_eq!(state.depth.DepthFunc, D3D12_COMPARISON_FUNC_ALWAYS);
    }

    #[test]
    fn roots_deduplicate_by_slot_and_kind_across_stages() {
        let mut ps = stub_ps();
        let mut vs = stub_vs(&ps).unwrap();
        vs.root_srvs = vec![7, 2, 7];
        ps.root_cbvs = vec![7];
        ps.root_srvs = vec![2];
        ps.root_uavs = vec![7];
        let stages = [
            (&vs, D3D12_SHADER_VISIBILITY_VERTEX),
            (&ps, D3D12_SHADER_VISIBILITY_PIXEL),
        ];
        Host::with_root_desc(&stages, |desc| {
            assert_eq!(desc.Version, D3D_ROOT_SIGNATURE_VERSION_1_1);
            // SAFETY: the 1.1 parameter array lives throughout this callback.
            let params = unsafe {
                let layout = desc.Anonymous.Desc_1_1;
                std::slice::from_raw_parts(layout.pParameters, layout.NumParameters as usize)
            };
            assert_eq!(params.len(), 6);
            for (p, (_, visibility)) in params.iter().zip(stages) {
                assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
                assert_eq!(p.ShaderVisibility, visibility);
                // SAFETY: verified the constants tag above.
                assert_eq!(unsafe { p.Anonymous.Constants.Num32BitValues }, 1);
            }
            let views = [
                (2, D3D12_ROOT_PARAMETER_TYPE_SRV),
                (7, D3D12_ROOT_PARAMETER_TYPE_CBV),
                (7, D3D12_ROOT_PARAMETER_TYPE_SRV),
                (7, D3D12_ROOT_PARAMETER_TYPE_UAV),
            ];
            for (p, (slot, ty)) in params[2..].iter().zip(views) {
                assert_eq!(p.ParameterType, ty);
                assert_eq!(p.ShaderVisibility, D3D12_SHADER_VISIBILITY_ALL);
                // SAFETY: all three view types use the descriptor variant.
                assert_eq!(unsafe { p.Anonymous.Descriptor.ShaderRegister }, slot);
            }
        });
    }

    #[test]
    fn host_root_desc_arbitrates_all_stage_promoted_cbvs_within_64_dwords_and_sets_volatile_flags()
    {
        let cbv = |slot: u8, dw: u32, reg: u32| super::super::PromotedBinding {
            table_slot: slot,
            table_dword: dw,
            kind: super::super::PromotedKind::Cbv,
            register: reg,
            dxil_shape: 13,
            comp_ty: 256,
            cbv_bytes: 256,
        };
        let srv = |slot: u8, dw: u32, reg: u32| super::super::PromotedBinding {
            table_slot: slot,
            table_dword: dw,
            kind: super::super::PromotedKind::Srv,
            register: reg,
            dxil_shape: 2,
            comp_ty: 0x409,
            cbv_bytes: 0,
        };
        let mut ps = stub_ps();
        let mut vs = stub_vs(&ps).unwrap();
        // Push user_data to 28 DW each (= 56 DW baseline).
        for idx in 0..28 {
            vs.user_data.push(super::super::UserData {
                index: idx,
                slot: 0,
                root: crate::native::RootType::Constants,
                dword: idx,
            });
            ps.user_data.push(super::super::UserData {
                index: idx,
                slot: 1,
                root: crate::native::RootType::Constants,
                dword: idx,
            });
        }
        // VS: 2 CBVs + 2 consecutive SRVs; PS: 2 CBVs + 1 SRV.
        // Without demotion: 56 + (4+1) + (4+1) = 66 DW > 64 DW.
        vs.promoted = vec![cbv(0, 0, 0), cbv(0, 8, 1), srv(0, 16, 0), srv(0, 24, 1)];
        ps.promoted = vec![cbv(1, 0, 0), cbv(1, 8, 1), srv(1, 16, 0)];
        let stages = [
            (&vs, D3D12_SHADER_VISIBILITY_VERTEX),
            (&ps, D3D12_SHADER_VISIBILITY_PIXEL),
        ];
        Host::with_root_desc(&stages, |desc| {
            // SAFETY: desc arrays stay live for this callback.
            let params = unsafe {
                let layout = desc.Anonymous.Desc_1_1;
                std::slice::from_raw_parts(layout.pParameters, layout.NumParameters as usize)
            };
            let total_dw: u32 = params
                .iter()
                .map(|p| match p.ParameterType {
                    D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                        // SAFETY: union arm matches ParameterType.
                        unsafe { p.Anonymous.Constants.Num32BitValues }
                    }
                    D3D12_ROOT_PARAMETER_TYPE_CBV
                    | D3D12_ROOT_PARAMETER_TYPE_SRV
                    | D3D12_ROOT_PARAMETER_TYPE_UAV => 2,
                    _ => 1,
                })
                .sum();
            assert_eq!(
                total_dw, 64,
                "all-stage promoted root sig must cap at 64 DW"
            );

            let tables: Vec<_> = params
                .iter()
                .filter(|p| p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
                .collect();
            assert_eq!(
                tables.len(),
                2,
                "both VS and PS emit compact promoted tables"
            );
            for t in tables {
                // SAFETY: verified DescriptorTable parameter type above.
                let dt = unsafe { t.Anonymous.DescriptorTable };
                let ranges = unsafe {
                    std::slice::from_raw_parts(
                        dt.pDescriptorRanges,
                        dt.NumDescriptorRanges as usize,
                    )
                };
                for r in ranges {
                    assert_eq!(r.RegisterSpace, super::super::PROMOTED_SPACE);
                    assert_eq!(
                        r.Flags,
                        D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                            | D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                    );
                }
            }
        });
    }
}
