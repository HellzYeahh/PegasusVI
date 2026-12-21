//! F1 and F5 draw directly from the leased GENERIC_READ upload. No scene
//! sampling, extra texture, descriptor table or GPU wait is needed.
use super::{Rect, SurfaceFormat};
use crate::host;
use std::sync::{Arc, Mutex, OnceLock};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::{
    Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, Direct3D12::*, Dxgi::Common::*,
};
use windows::core::{Result, s};

const SOURCE: &str = include_str!("blend.hlsl");
const CONSTANTS: u32 = 7;

pub(super) struct Pipeline {
    root: ID3D12RootSignature,
    state: ID3D12PipelineState,
    // OMSetRenderTargets consumes a CPU descriptor during recording. Serialize
    // its write and bind only, with no sharing of the host plane RTV slots.
    rtv: Mutex<ID3D12DescriptorHeap>,
}

type Pending = Arc<OnceLock<Option<Arc<Pipeline>>>>;

struct Cache {
    device: ID3D12Device,
    formats: Vec<(DXGI_FORMAT, Pending)>,
}

/// First use compiles off the Present thread. Use the ordinary opaque copy
/// while warming, on contention, or if this device rejects the pipeline.
pub(super) fn pipeline(device: &ID3D12Device, format: DXGI_FORMAT) -> Option<Arc<Pipeline>> {
    static CACHE: Mutex<Option<Cache>> = Mutex::new(None);
    let mut guard = CACHE.try_lock().ok()?;
    if guard.as_ref().is_some_and(|c| c.device != *device) {
        *guard = None;
    }
    let cache = guard.get_or_insert_with(|| Cache {
        device: device.clone(),
        formats: Vec::new(),
    });
    if let Some((_, job)) = cache.formats.iter().find(|(fmt, _)| *fmt == format) {
        return job.get()?.clone();
    }
    let job = Pending::default();
    cache.formats.push((format, job.clone()));
    drop(guard);
    let device = device.clone();
    let result = std::thread::Builder::new()
        .name("menu-blend".into())
        .spawn(move || {
            let built = Pipeline::new(&device, format)
                .inspect_err(
                    |err| tracing::warn!(%err, format = format.0, "Menu blend unavailable"),
                )
                .ok()
                .map(Arc::new);
            let _ = job.set(built);
        });
    if let Err(err) = result {
        tracing::warn!(%err, "Menu blend worker unavailable");
    }
    None
}

impl Pipeline {
    fn new(device: &ID3D12Device, format: DXGI_FORMAT) -> Result<Self> {
        let root = host::root_signature_of(
            device,
            &[
                host::root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
                host::root_constants(0, CONSTANTS),
            ],
        )?;
        let vs = host::compile(SOURCE, s!("vs_panel"), s!("vs_5_1"))?;
        let ps = host::compile(SOURCE, s!("ps_panel"), s!("ps_5_1"))?;
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: D3D12_BLEND_SRC_ALPHA,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
        formats[0] = format;
        let bytes = |code: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        };
        // SAFETY: PSO construction borrows the root and both live shader blobs.
        // The heap is CPU-only, with one slot for the current back buffer.
        unsafe {
            let state =
                device.CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    VS: bytes(&vs),
                    PS: bytes(&ps),
                    BlendState: blend,
                    SampleMask: u32::MAX,
                    RasterizerState: D3D12_RASTERIZER_DESC {
                        FillMode: D3D12_FILL_MODE_SOLID,
                        CullMode: D3D12_CULL_MODE_NONE,
                        DepthClipEnable: true.into(),
                        ..Default::default()
                    },
                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    NumRenderTargets: 1,
                    RTVFormats: formats,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    ..Default::default()
                })?;
            let heap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })?;
            Ok(Self {
                root,
                state,
                rtv: Mutex::new(heap),
            })
        }
    }
}

// The uploads are already encoded for their targets. Match the existing
// plane compositor's blend space, including calibrated BT.2020 PQ for HDR10.
fn parameters(
    fmt: SurfaceFormat,
    rect: Rect,
    pitch: u32,
    percent: u8,
) -> [u32; CONSTANTS as usize] {
    let packing = match fmt {
        SurfaceFormat::Rgba8Unorm => 0,
        SurfaceFormat::Bgra8Unorm => 1,
        SurfaceFormat::Rgb10A2Unorm | SurfaceFormat::Rgb10A2Pq(_) => 2,
        SurfaceFormat::Rgba16Float => 3,
    };
    let gray = |value: f32| {
        let srgb = value / 255.0;
        match fmt {
            SurfaceFormat::Rgb10A2Pq(bits) => crate::hdr_color::pq_encode_nits(
                crate::hdr_color::srgb_to_linear(srgb) * f32::from_bits(bits),
            ),
            SurfaceFormat::Rgba16Float => crate::hdr_color::srgb_to_linear(srgb),
            _ => srgb,
        }
        .to_bits()
    };
    [
        rect.x as u32,
        rect.y as u32,
        pitch,
        packing,
        (f32::from(percent) / 100.0).to_bits(),
        gray(34.0),
        gray(90.0),
    ]
}

/// Called only with a bounded, 1:1 viewport and a matching upload footprint.
/// On success the caller keeps the pipeline AND upload alive until retirement.
#[allow(clippy::too_many_arguments)]
pub(super) fn record(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    upload: &ID3D12Resource,
    footprint: D3D12_SUBRESOURCE_FOOTPRINT,
    fmt: SurfaceFormat,
    rect: Rect,
    percent: u8,
) -> Option<Arc<Pipeline>> {
    if percent == 0 {
        return None;
    }
    // SAFETY: live resources and a recording command list, owned by the caller.
    let (desc, kind, address) = unsafe {
        (
            back.GetDesc(),
            list.GetType(),
            upload.GetGPUVirtualAddress(),
        )
    };
    if kind != D3D12_COMMAND_LIST_TYPE_DIRECT
        || address == 0
        || desc.Format != footprint.Format
        || desc.SampleDesc.Count != 1
        || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.MipLevels != 1
        || !desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
    {
        return None;
    }
    let pipe = pipeline(device, desc.Format)?;
    let heap = pipe.rtv.try_lock().ok()?;
    let params = parameters(fmt, rect, footprint.RowPitch, percent);
    let viewport = D3D12_VIEWPORT {
        TopLeftX: rect.x as f32,
        TopLeftY: rect.y as f32,
        Width: rect.w as f32,
        Height: rect.h as f32,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let clip = RECT {
        left: rect.x,
        top: rect.y,
        right: rect.right(),
        bottom: rect.bottom(),
    };
    let copy = D3D12_RESOURCE_STATE_COPY_DEST;
    let rt = D3D12_RESOURCE_STATE_RENDER_TARGET;
    // SAFETY: all fallible work precedes the first barrier. The scissor bounds
    // every raw load to a pixel of the leased upload (zero footprint offset).
    // Both normal and FG callers resume in COPY_DEST.
    unsafe {
        let handle = heap.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(back, None, handle);
        list.ResourceBarrier(&[host::transition(back, copy, rt)]);
        list.OMSetRenderTargets(1, Some(&handle), false, None);
        drop(heap);
        list.SetPipelineState(&pipe.state);
        list.SetGraphicsRootSignature(&pipe.root);
        list.SetGraphicsRootShaderResourceView(0, address);
        list.SetGraphicsRoot32BitConstants(1, CONSTANTS, params.as_ptr().cast(), 0);
        list.RSSetViewports(&[viewport]);
        list.RSSetScissorRects(&[clip]);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.DrawInstanced(3, 1, 0, 0);
        list.OMSetRenderTargets(0, None, false, None);
        list.ResourceBarrier(&[host::transition(back, rt, copy)]);
    }
    Some(pipe)
}
