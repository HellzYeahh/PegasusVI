//! PegasusVI multi-plane presentation compositor.
//!
//! Draws one or more guest display planes (scene back buffer plus optional
//! premultiplied HUD plane) onto the host swap-chain back buffer with optional
//! HDR10 PQ / SDR-UI-over-HDR color-space mapping, live EV exposure offset,
//! and aspect-preserving letterbox/pillarbox viewports for ultrawide / 16:10 displays.

use std::sync::atomic::{self, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY, ID3DBlob};
use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common as dxgi;
use windows::core::s;

const COMPOSITE_HLSL: &str = r#"
Texture2D<float4> src_plane : register(t0);
SamplerState linear_clamp : register(s0);
cbuffer CompositeParams : register(b0) {
    float exposure_gain;
    float ui_paper_white;
    uint  mode_bits;
};
struct FullscreenVert {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
FullscreenVert vs_fullscreen(uint vid : SV_VertexID) {
    FullscreenVert o;
    o.uv = float2(float(vid & 1u), float(vid >> 1u)) * 2.0;
    o.pos = float4(o.uv.x * 2.0 - 1.0, 1.0 - o.uv.y * 2.0, 0.0, 1.0);
    return o;
}
float3 decode_pq_nits(float3 pq) {
    float3 p = pow(max(pq, 0.0), 1.0 / 78.84375);
    float3 num = max(p - 0.8359375, 0.0);
    float3 den = max(18.8515625 - 18.6875 * p, 1e-6);
    return pow(num / den, 1.0 / 0.1593017578125) * 10000.0;
}
float3 encode_pq_nits(float3 nits) {
    float3 norm = saturate(nits / 10000.0);
    float3 p = pow(norm, 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);
}
float4 ps_composite(FullscreenVert v) : SV_Target {
    float4 rgba = src_plane.Sample(linear_clamp, v.uv);
    // Bit 1: SDR UI overlay composited onto an HDR10 PQ back buffer.
    if ((mode_bits & 2u) != 0u) {
        float3 lin709 = pow(saturate(rgba.rgb), 2.2);
        float3 lin2020 = float3(
            0.6274039 * lin709.r + 0.3292830 * lin709.g + 0.0433131 * lin709.b,
            0.0690973 * lin709.r + 0.9195404 * lin709.g + 0.0113623 * lin709.b,
            0.0163914 * lin709.r + 0.0880133 * lin709.g + 0.8955953 * lin709.b
        );
        rgba.rgb = encode_pq_nits(lin2020 * ui_paper_white);
        return rgba;
    }
    if (exposure_gain != 1.0) {
        if ((mode_bits & 1u) != 0u) {
            rgba.rgb = encode_pq_nits(decode_pq_nits(rgba.rgb) * exposure_gain);
        } else {
            float3 linear_sdr = pow(max(rgba.rgb, 0.0), 2.2) * exposure_gain;
            rgba.rgb = pow(saturate(linear_sdr), 1.0 / 2.2);
        }
    }
    return rgba;
}
"#;

static EXPOSURE_EV_BITS: atomic::AtomicU32 = atomic::AtomicU32::new(0);

/// Sets the live exposure offset in EV (clamped to `-2.0..=2.0`, `0.0` = neutral).
pub fn ask_exposure(ev: f64) {
    let clamped = if ev.is_finite() {
        (ev as f32).clamp(-2.0, 2.0)
    } else {
        0.0
    };
    EXPOSURE_EV_BITS.store(clamped.to_bits(), Ordering::Relaxed);
}

/// Returns the current exposure offset in EV.
pub fn exposure_ev() -> f32 {
    f32::from_bits(EXPOSURE_EV_BITS.load(Ordering::Relaxed))
}

/// Returns whether a non-zero exposure offset is currently active.
pub(crate) fn exposure_active() -> bool {
    exposure_ev().abs() > 1e-4
}

/// Formats the localized status text for the settings overlay.
pub fn exposure_status() -> String {
    let ev = exposure_ev();
    if ev.abs() <= 1e-4 {
        return String::new();
    }
    let sign_ev = format!("{ev:+.2}");
    let gain = format!("{:.2}", ev.exp2());
    pegasus_core::i18n::format("status.exposure_active", &[&sign_ev, &gain])
}

const SRV_RING_SLOTS: u32 = 64;

struct Compositor {
    srv_heap: d3d12::ID3D12DescriptorHeap,
    cpu_base: usize,
    gpu_base: u64,
    srv_stride: u32,
    ring_idx: atomic::AtomicU32,
    root_sig: d3d12::ID3D12RootSignature,
    pso_cache: Mutex<Vec<(i32, bool, Option<d3d12::ID3D12PipelineState>)>>,
}

// SAFETY: D3D12 COM objects and synchronized caches are thread-safe.
unsafe impl Send for Compositor {}
unsafe impl Sync for Compositor {}

fn acquire_compositor(device: &d3d12::ID3D12Device) -> Option<&'static Compositor> {
    static INSTANCE: OnceLock<Option<Compositor>> = OnceLock::new();
    INSTANCE
        .get_or_init(|| match Compositor::create(device) {
            Ok(comp) => Some(comp),
            Err(err) => {
                tracing::warn!(error = %err, "pegasus plane compositor init failed; falling back to single-plane copy");
                None
            }
        })
        .as_ref()
}

impl Compositor {
    fn create(device: &d3d12::ID3D12Device) -> windows::core::Result<Self> {
        let heap_ty = d3d12::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let srv_range = d3d12::D3D12_DESCRIPTOR_RANGE {
            RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0u32,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: d3d12::D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        };
        let root_params = [
            d3d12::D3D12_ROOT_PARAMETER {
                ParameterType: d3d12::D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: d3d12::D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: d3d12::D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &srv_range,
                    },
                },
                ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_PIXEL,
            },
            d3d12::D3D12_ROOT_PARAMETER {
                ParameterType: d3d12::D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: d3d12::D3D12_ROOT_PARAMETER_0 {
                    Constants: d3d12::D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: 3,
                    },
                },
                ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let static_sampler = d3d12::D3D12_STATIC_SAMPLER_DESC {
            Filter: d3d12::D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: d3d12::D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: d3d12::D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: d3d12::D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: d3d12::D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_PIXEL,
            ..Default::default()
        };
        let sig_desc = d3d12::D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: root_params.len() as u32,
            pParameters: root_params.as_ptr(),
            NumStaticSamplers: 1u32,
            pStaticSamplers: &static_sampler,
            Flags: d3d12::D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: valid device and live root-signature descriptor tables.
        unsafe {
            let mut blob: Option<ID3DBlob> = None;
            d3d12::D3D12SerializeRootSignature(
                &sig_desc,
                d3d12::D3D_ROOT_SIGNATURE_VERSION_1,
                &mut blob,
                None,
            )?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let sig_bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root_sig: d3d12::ID3D12RootSignature = device.CreateRootSignature(0, sig_bytes)?;
            let heap_desc = d3d12::D3D12_DESCRIPTOR_HEAP_DESC {
                Type: heap_ty,
                NumDescriptors: SRV_RING_SLOTS,
                Flags: d3d12::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            let srv_heap: d3d12::ID3D12DescriptorHeap = device.CreateDescriptorHeap(&heap_desc)?;
            Ok(Compositor {
                cpu_base: srv_heap.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu_base: srv_heap.GetGPUDescriptorHandleForHeapStart().ptr,
                srv_stride: device.GetDescriptorHandleIncrementSize(heap_ty),
                srv_heap,
                ring_idx: atomic::AtomicU32::new(0),
                root_sig,
                pso_cache: Mutex::new(Vec::new()),
            })
        }
    }

    fn pso_for(
        &self,
        device: &d3d12::ID3D12Device,
        target_fmt: dxgi::DXGI_FORMAT,
        blend_alpha: bool,
    ) -> Option<d3d12::ID3D12PipelineState> {
        let mut cache = self.pso_cache.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((_, _, hit)) = cache
            .iter()
            .find(|item| item.0 == target_fmt.0 && item.1 == blend_alpha)
        {
            return hit.clone();
        }
        let built = match self.compile_pso(device, target_fmt, blend_alpha) {
            Ok(p) => Some(p),
            Err(err) => {
                tracing::warn!(error = %err, format = target_fmt.0, blend = blend_alpha, "pegasus plane PSO build failed");
                None
            }
        };
        cache.push((target_fmt.0, blend_alpha, built.clone()));
        built
    }

    fn compile_pso(
        &self,
        device: &d3d12::ID3D12Device,
        target_fmt: dxgi::DXGI_FORMAT,
        blend_alpha: bool,
    ) -> windows::core::Result<d3d12::ID3D12PipelineState> {
        let vs_bin = crate::host::compile(COMPOSITE_HLSL, s!("vs_fullscreen"), s!("vs_5_1"))?;
        let ps_bin = crate::host::compile(COMPOSITE_HLSL, s!("ps_composite"), s!("ps_5_1"))?;
        let mut blend_state = d3d12::D3D12_BLEND_DESC::default();
        blend_state.RenderTarget[0] = d3d12::D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: blend_alpha.into(),
            SrcBlend: d3d12::D3D12_BLEND_ONE,
            DestBlend: d3d12::D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: d3d12::D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: d3d12::D3D12_BLEND_ONE,
            DestBlendAlpha: d3d12::D3D12_BLEND_INV_SRC_ALPHA,
            BlendOpAlpha: d3d12::D3D12_BLEND_OP_ADD,
            LogicOp: d3d12::D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: d3d12::D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let mut rtv_formats = [dxgi::DXGI_FORMAT_UNKNOWN; 8];
        rtv_formats[0] = target_fmt;
        // SAFETY: live bytecode buffers and root signature during CreateGraphicsPipelineState.
        unsafe {
            let pso_desc = d3d12::D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root_sig),
                VS: d3d12::D3D12_SHADER_BYTECODE {
                    pShaderBytecode: vs_bin.as_ptr().cast(),
                    BytecodeLength: vs_bin.len(),
                },
                PS: d3d12::D3D12_SHADER_BYTECODE {
                    pShaderBytecode: ps_bin.as_ptr().cast(),
                    BytecodeLength: ps_bin.len(),
                },
                BlendState: blend_state,
                SampleMask: u32::MAX,
                RasterizerState: d3d12::D3D12_RASTERIZER_DESC {
                    FillMode: d3d12::D3D12_FILL_MODE_SOLID,
                    CullMode: d3d12::D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: d3d12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: rtv_formats,
                SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            device.CreateGraphicsPipelineState(&pso_desc)
        }
    }
}

fn is_approx_16_9(w: u32, h: u32) -> bool {
    if w == 0 || h == 0 {
        return false;
    }
    let ratio = w as f32 / h as f32;
    let sixteen_nine = 16.0f32 / 9.0;
    (ratio - sixteen_nine).abs() / sixteen_nine < 0.01
}

/// Computes an aspect-preserving letterbox/pillarbox viewport inside `buf` for
/// client area `win` on non-16:9 displays (e.g. 16:10, 21:9, 32:9).
fn aspect_viewport_for(buf: [u32; 2], win: [u32; 2]) -> Option<d3d12::D3D12_VIEWPORT> {
    if buf[0] == 0 || buf[1] == 0 || win[0] < 320 || win[1] < 320 {
        return None;
    }
    let buf_ar = buf[0] as f32 / buf[1] as f32;
    let win_ar = win[0] as f32 / win[1] as f32;
    if (win_ar - 1.0).abs() < 0.02 || (win_ar - buf_ar).abs() / buf_ar < 0.01 {
        return None;
    }
    let (bw, bh) = (buf[0] as f32, buf[1] as f32);
    let (x, y, w, h) = if win_ar < buf_ar {
        let vh = bh * (win_ar / buf_ar);
        (0.0, (bh - vh) * 0.5, bw, vh)
    } else {
        let vw = bw * (buf_ar / win_ar);
        ((bw - vw) * 0.5, 0.0, vw, bh)
    };
    Some(d3d12::D3D12_VIEWPORT {
        TopLeftX: x,
        TopLeftY: y,
        Width: w,
        Height: h,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    })
}

/// Returns the active aspect-preserving viewport for `buf`, unless `PEGASUS_STRETCH=1` or 16:9.
pub(crate) fn aspect_viewport(buf: [u32; 2]) -> Option<d3d12::D3D12_VIEWPORT> {
    static STRETCH_ENABLED: OnceLock<bool> = OnceLock::new();
    if *STRETCH_ENABLED
        .get_or_init(|| pegasus_core::env::var("PEGASUS_STRETCH").is_ok_and(|s| s.trim() == "1"))
    {
        return None;
    }
    if let Some(mon) = crate::host::shown_monitor_size()
        && is_approx_16_9(mon[0], mon[1])
        && is_approx_16_9(buf[0], buf[1])
    {
        return None;
    }
    let client = crate::host::shown_client_size()?;
    aspect_viewport_for(buf, client)
}

/// Composites `plane` onto swap-chain `back` buffer using `cmd_list`.
pub(crate) use record_plane_composite as record;

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_plane_composite(
    host: &crate::host::Host,
    cmd_list: &d3d12::ID3D12GraphicsCommandList,
    back: &d3d12::ID3D12Resource,
    dims: [u32; 2],
    target_fmt: dxgi::DXGI_FORMAT,
    plane: &d3d12::ID3D12Resource,
    plane_srv_fmt: dxgi::DXGI_FORMAT,
    blend_alpha: bool,
) -> bool {
    let Some(comp) = acquire_compositor(&host.device) else {
        return false;
    };
    let Some(pso) = comp.pso_for(&host.device, target_fmt, blend_alpha) else {
        return false;
    };

    let slot = comp.ring_idx.fetch_add(1, Ordering::Relaxed) % SRV_RING_SLOTS;
    let srv_desc = d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: plane_srv_fmt,
        ViewDimension: d3d12::D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: d3d12::D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: d3d12::D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    let cpu_srv = d3d12::D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: comp.cpu_base + (slot * comp.srv_stride) as usize,
    };
    let gpu_srv = d3d12::D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: comp.gpu_base + u64::from(slot * comp.srv_stride),
    };
    let rtv_handle = host.rtv(0, Some(back), None);

    let hdr_on = crate::hdr::hdr_active();
    let gain = if blend_alpha {
        1.0f32
    } else {
        exposure_ev().exp2()
    };
    let paper_white = crate::hdr::paper_white();
    let mode_bits: u32 = match (hdr_on, blend_alpha) {
        (true, true) => 2,
        (true, false) => 1,
        (false, _) => 0,
    };
    let root_consts = [gain.to_bits(), paper_white.to_bits(), mode_bits];
    let letterbox_vp = aspect_viewport(dims);
    let viewport = letterbox_vp.unwrap_or(d3d12::D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: dims[0] as f32,
        Height: dims[1] as f32,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    });
    let scissor = RECT {
        left: 0,
        top: 0,
        right: dims[0] as i32,
        bottom: dims[1] as i32,
    };

    // SAFETY: open command list, live back-buffer RTV and plane SRV, static compositor heap/PSO.
    unsafe {
        host.device
            .CreateShaderResourceView(plane, Some(&srv_desc), cpu_srv);
        crate::shows::wrote(cpu_srv, Some(plane), "pegasus plane composite SRV");
        cmd_list.SetDescriptorHeaps(&[Some(comp.srv_heap.clone())]);
        cmd_list.SetGraphicsRootSignature(&comp.root_sig);
        cmd_list.SetPipelineState(&pso);
        cmd_list.SetGraphicsRootDescriptorTable(0, gpu_srv);
        cmd_list.SetGraphicsRoot32BitConstants(
            1,
            root_consts.len() as u32,
            root_consts.as_ptr().cast(),
            0,
        );
        if !blend_alpha && letterbox_vp.is_some() {
            cmd_list.ClearRenderTargetView(rtv_handle, &[0.0, 0.0, 0.0, 1.0], None);
        }
        cmd_list.OMSetRenderTargets(1, Some(&rtv_handle), false, None);
        cmd_list.RSSetViewports(&[viewport]);
        cmd_list.RSSetScissorRects(&[scissor]);
        cmd_list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
        cmd_list.DrawInstanced(3, 1, 0, 0);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aspect_viewport_matches_16_9_and_letterboxes_16_10_and_21_9() {
        assert!(aspect_viewport_for([3840, 2160], [1920, 1080]).is_none());
        assert!(aspect_viewport_for([3840, 2160], [2560, 1440]).is_none());
        let vp_16_10 = aspect_viewport_for([3840, 2160], [1920, 1200]).unwrap();
        assert_eq!(vp_16_10.TopLeftX, 0.0);
        assert!((vp_16_10.Height - 1944.0).abs() < 0.5);
        assert!((vp_16_10.TopLeftY - 108.0).abs() < 0.5);
        let vp_21_9 = aspect_viewport_for([3840, 2160], [3440, 1440]).unwrap();
        assert_eq!(vp_21_9.TopLeftY, 0.0);
        assert!((vp_21_9.Width - 2857.67).abs() < 1.0);
        let vp_32_9 = aspect_viewport_for([2560, 1440], [5120, 1440]).unwrap();
        assert_eq!(vp_32_9.TopLeftY, 0.0);
        assert!((vp_32_9.Width - 1280.0).abs() < 0.5);
        assert!((vp_32_9.TopLeftX - 640.0).abs() < 0.5);
    }

    #[test]
    fn aspect_viewport_skips_bogus_square_and_tiny_rects() {
        for bogus in [
            [1024, 1024],
            [1440, 1440],
            [1010, 1000],
            [256, 144],
            [319, 600],
            [600, 319],
            [0, 0],
        ] {
            assert!(aspect_viewport_for([2560, 1440], bogus).is_none());
        }
    }

    #[test]
    fn plane_shaders_compile_cleanly_via_d3dcompile() {
        let vs = crate::host::compile(COMPOSITE_HLSL, s!("vs_fullscreen"), s!("vs_5_1"))
            .expect("planes::COMPOSITE_HLSL vs_fullscreen (vs_5_1) must compile cleanly");
        let ps = crate::host::compile(COMPOSITE_HLSL, s!("ps_composite"), s!("ps_5_1"))
            .expect("planes::COMPOSITE_HLSL ps_composite (ps_5_1) must compile cleanly");
        assert!(vs.starts_with(b"DXBC"), "vs bytecode must be DXBC");
        assert!(ps.starts_with(b"DXBC"), "ps bytecode must be DXBC");
        assert!(vs.len() > 64 && ps.len() > 64);
    }
}
