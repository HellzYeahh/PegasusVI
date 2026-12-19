//! PegasusVI two-plane presentation compositor.
//!
//! Draws the title's display planes (the world plane plus its premultiplied UI
//! plane) onto the host swap-chain back buffer. Each plane is converted from the
//! color space the title declared for it in `PresentX`
//! (`D3D12XBOX_PRESENT_PLANE_PARAMETERS::ColorSpace`, see `queue/present.rs`) into
//! the swap chain's: a BT.2020 PQ world plane passes through to HDR10, an sRGB UI
//! plane is placed at the calibrated UI paper white (`hdr::paper_white`) so menus
//! and the HUD never wash out or glare, and a PQ plane shown on an SDR chain is
//! tone-mapped back to SDR. Also applies the live EV exposure offset and
//! aspect-preserving letterbox/pillarbox viewports for ultrawide / 16:10 displays.

use std::sync::atomic::{self, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY, ID3DBlob};
use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common as dxgi;
use windows::core::s;

/// The compositor's HLSL (also validated offline with DXC `vs_6_6` / `ps_6_6`).
const COMPOSITE_HLSL: &str = include_str!("planes_composite.hlsl");

/// `mode_bits` flag: the plane is premultiplied and blended over the world plane.
const FLAG_PREMULTIPLIED: u32 = 16;

/// How a presented plane's pixels are encoded, from its `PresentX` color space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlaneSpace {
    /// Not declared or not one the compositor converts: legacy handling.
    Unknown,
    /// sRGB / gamma 2.2 BT.709 (`RGB_*_G22_NONE_P709`).
    Sdr,
    /// SMPTE ST 2084 BT.2020 (`RGB_*_G2084_NONE_P2020`).
    Pq,
}

impl PlaneSpace {
    /// Classifies a raw `DXGI_COLOR_SPACE_TYPE` value.
    pub(crate) fn from_dxgi(raw: u32) -> Self {
        let Ok(value) = i32::try_from(raw) else {
            return Self::Unknown;
        };
        match dxgi::DXGI_COLOR_SPACE_TYPE(value) {
            dxgi::DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
            | dxgi::DXGI_COLOR_SPACE_RGB_STUDIO_G22_NONE_P709 => Self::Sdr,
            dxgi::DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
            | dxgi::DXGI_COLOR_SPACE_RGB_STUDIO_G2084_NONE_P2020 => Self::Pq,
            _ => Self::Unknown,
        }
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Sdr => "sdr",
            Self::Pq => "pq",
        }
    }
}

/// What the compositor's pixel shader does to one plane (`planes_composite.hlsl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompositeMode {
    SdrPass = 0,
    PqPass = 1,
    SdrToPq = 2,
    PqToSdr = 3,
}

/// Chooses the conversion for a plane: `hdr_out` is the swap chain presenting HDR10,
/// `overlay` a premultiplied plane laid over the world plane.
///
/// An undeclared world plane keeps the legacy rule (PQ on an HDR10 chain, SDR
/// otherwise) and an undeclared UI plane on HDR10 is treated as sRGB, as the console
/// display hardware does; the SDR default path never converts anything.
pub(crate) const fn composite_mode(
    hdr_out: bool,
    overlay: bool,
    space: PlaneSpace,
) -> CompositeMode {
    match (hdr_out, overlay, space) {
        (true, true, PlaneSpace::Pq) => CompositeMode::PqPass,
        (true, true, _) => CompositeMode::SdrToPq,
        (true, false, PlaneSpace::Sdr) => CompositeMode::SdrToPq,
        (true, false, _) => CompositeMode::PqPass,
        (false, _, PlaneSpace::Pq) => CompositeMode::PqToSdr,
        (false, _, _) => CompositeMode::SdrPass,
    }
}

const fn mode_bits(mode: CompositeMode, overlay: bool) -> u32 {
    mode as u32 | if overlay { FLAG_PREMULTIPLIED } else { 0 }
}

const SPACE_UNDECLARED: u32 = u32::MAX;
/// The world plane's (`PresentX` plane 0) declared color space, raw.
static WORLD_SPACE: AtomicU32 = AtomicU32::new(SPACE_UNDECLARED);
/// The UI plane's (`PresentX` plane 1) declared color space, raw.
static UI_SPACE: AtomicU32 = AtomicU32::new(SPACE_UNDECLARED);

/// Records the color spaces the title declared for its world and UI planes this present.
pub(crate) fn note_plane_spaces(world: Option<u32>, ui: Option<u32>) {
    let world = world.unwrap_or(SPACE_UNDECLARED);
    let ui = ui.unwrap_or(SPACE_UNDECLARED);
    let world_was = WORLD_SPACE.swap(world, Ordering::Relaxed);
    let ui_was = UI_SPACE.swap(ui, Ordering::Relaxed);
    if world_was != world || ui_was != ui {
        tracing::info!(
            subsystem = crate::hdr::HDR_IDENTITY,
            world = world as i64,
            ui = ui as i64,
            world_kind = ?space_of(world),
            ui_kind = ?space_of(ui),
            "present: plane color spaces declared by the title"
        );
    }
}

fn space_of(raw: u32) -> PlaneSpace {
    if raw == SPACE_UNDECLARED {
        PlaneSpace::Unknown
    } else {
        PlaneSpace::from_dxgi(raw)
    }
}

fn world_space() -> PlaneSpace {
    space_of(WORLD_SPACE.load(Ordering::Relaxed))
}

fn ui_space() -> PlaneSpace {
    space_of(UI_SPACE.load(Ordering::Relaxed))
}

/// Whether the world plane needs no color conversion, so it may be copied whole.
pub(crate) fn world_copy_ok() -> bool {
    matches!(
        composite_mode(crate::hdr::hdr_active(), false, world_space()),
        CompositeMode::SdrPass | CompositeMode::PqPass
    )
}

/// Whether the world plane's own pixels are encoded as BT.2020 PQ.
pub(crate) fn world_is_pq() -> bool {
    world_is_pq_for(crate::hdr::hdr_active(), world_space())
}

const fn world_is_pq_for(hdr_out: bool, space: PlaneSpace) -> bool {
    matches!(space, PlaneSpace::Pq) || (hdr_out && matches!(space, PlaneSpace::Unknown))
}

/// Telemetry labels `(world_space, ui_space)` for `F10` `state.json`.
pub(crate) fn plane_space_labels() -> (&'static str, &'static str) {
    (world_space().label(), ui_space().label())
}

/// Whether the world plane is BT.2020 PQ in the picture that reaches the back buffer.
pub(crate) fn back_buffer_is_pq() -> bool {
    crate::hdr::hdr_active()
}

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
/// `CompositeParams`: exposure gain, UI paper white, mode bits, peak / paper white.
const ROOT_CONSTANTS: u32 = 4;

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
                        Num32BitValues: ROOT_CONSTANTS,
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

/// Fit an existing picture only when the client has a different aspect.
/// A native picture takes the full viewport, including on non-16:9 displays.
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

/// Returns the viewport for a mismatched client unless `PEGASUS_STRETCH=1`.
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
    record_with_viewport(
        host,
        cmd_list,
        back,
        dims,
        target_fmt,
        plane,
        plane_srv_fmt,
        blend_alpha,
        aspect_viewport(dims),
    )
}

/// Keep the same client fit across all planes of one present, including
/// the copy decision and the F10 readback when the client is resizing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_with_viewport(
    host: &crate::host::Host,
    cmd_list: &d3d12::ID3D12GraphicsCommandList,
    back: &d3d12::ID3D12Resource,
    dims: [u32; 2],
    target_fmt: dxgi::DXGI_FORMAT,
    plane: &d3d12::ID3D12Resource,
    plane_srv_fmt: dxgi::DXGI_FORMAT,
    blend_alpha: bool,
    letterbox_vp: Option<d3d12::D3D12_VIEWPORT>,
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
    let space = if blend_alpha {
        ui_space()
    } else {
        world_space()
    };
    let mode = composite_mode(hdr_on, blend_alpha, space);
    let white_ratio = crate::hdr::peak_nits() / paper_white.max(1.0);
    let root_consts = [
        gain.to_bits(),
        paper_white.to_bits(),
        mode_bits(mode, blend_alpha),
        white_ratio.to_bits(),
    ];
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
    fn native_and_proportionally_fitted_clients_use_the_full_picture() {
        for dims in [
            [1920, 1200],
            [2560, 1600],
            [3840, 2400],
            [2560, 1080],
            [3440, 1440],
            [3840, 1600],
            [5120, 1440],
        ] {
            assert!(aspect_viewport_for(dims, dims).is_none());
            assert!(aspect_viewport_for(dims, [dims[0] / 2, dims[1] / 2]).is_none());
            assert!(aspect_viewport_for(dims, [dims[0], dims[1] - 1]).is_none());
        }
    }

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
    fn plane_spaces_classify_dxgi_color_spaces() {
        assert_eq!(PlaneSpace::from_dxgi(0), PlaneSpace::Sdr); // RGB_FULL_G22_NONE_P709
        assert_eq!(PlaneSpace::from_dxgi(2), PlaneSpace::Sdr); // RGB_STUDIO_G22_NONE_P709
        assert_eq!(PlaneSpace::from_dxgi(12), PlaneSpace::Pq); // RGB_FULL_G2084_NONE_P2020
        assert_eq!(PlaneSpace::from_dxgi(14), PlaneSpace::Pq); // RGB_STUDIO_G2084_NONE_P2020
        assert_eq!(PlaneSpace::from_dxgi(1), PlaneSpace::Unknown); // scRGB is not converted
        assert_eq!(PlaneSpace::from_dxgi(u32::MAX), PlaneSpace::Unknown);
        assert_eq!(space_of(SPACE_UNDECLARED), PlaneSpace::Unknown);
    }

    #[test]
    fn composite_mode_keeps_sdr_untouched_and_separates_world_from_ui() {
        use CompositeMode::*;
        use PlaneSpace::*;
        // SDR swap chain (the Series X default): nothing declared SDR is ever converted.
        for space in [Unknown, Sdr] {
            assert_eq!(composite_mode(false, false, space), SdrPass);
            assert_eq!(composite_mode(false, true, space), SdrPass);
        }
        // HDR10 chain: PQ world passes through, sRGB UI lands at paper white.
        assert_eq!(composite_mode(true, false, Pq), PqPass);
        assert_eq!(composite_mode(true, false, Unknown), PqPass);
        assert_eq!(composite_mode(true, true, Sdr), SdrToPq);
        assert_eq!(composite_mode(true, true, Unknown), SdrToPq);
        // A title UI plane already graded in PQ is not encoded twice.
        assert_eq!(composite_mode(true, true, Pq), PqPass);
        // An SDR world plane on HDR10 (boot movies) is placed at paper white too.
        assert_eq!(composite_mode(true, false, Sdr), SdrToPq);
        // HDR10 rejected by the chain: the PQ world plane is tone-mapped to SDR.
        assert_eq!(composite_mode(false, false, Pq), PqToSdr);
        assert_eq!(composite_mode(false, true, Pq), PqToSdr);
        assert_eq!(mode_bits(SdrToPq, true), 2 | FLAG_PREMULTIPLIED);
        assert_eq!(mode_bits(PqPass, false), 1);
        assert!(!world_is_pq_for(false, Unknown));
        assert!(!world_is_pq_for(false, Sdr));
        assert!(world_is_pq_for(false, Pq));
        assert!(world_is_pq_for(true, Pq));
        assert!(world_is_pq_for(true, Unknown));
        assert!(!world_is_pq_for(true, Sdr));
    }

    #[test]
    fn composite_hlsl_mirrors_the_rust_color_math() {
        use crate::hdr_color as color;
        for (name, value) in [
            ("MODE_SDR_PASS", CompositeMode::SdrPass as u32),
            ("MODE_PQ_PASS", CompositeMode::PqPass as u32),
            ("MODE_SDR_TO_PQ", CompositeMode::SdrToPq as u32),
            ("MODE_PQ_TO_SDR", CompositeMode::PqToSdr as u32),
            ("FLAG_PREMULTIPLIED", FLAG_PREMULTIPLIED),
        ] {
            assert!(
                COMPOSITE_HLSL.contains(&format!("#define {name} {value}u")),
                "{name} = {value} in planes_composite.hlsl"
            );
        }
        let hlsl_number = |name: &str| -> f32 {
            let at = COMPOSITE_HLSL
                .find(&format!("static const float {name} = "))
                .unwrap();
            let rest = &COMPOSITE_HLSL[at..];
            let start = rest.find('=').unwrap() + 1;
            let end = rest.find(';').unwrap();
            rest[start..end].trim().parse().unwrap()
        };
        assert_eq!(hlsl_number("PQ_M1"), color::PQ_M1);
        assert_eq!(hlsl_number("PQ_M2"), color::PQ_M2);
        assert_eq!(hlsl_number("PQ_C1"), color::PQ_C1);
        assert_eq!(hlsl_number("PQ_C2"), color::PQ_C2);
        assert_eq!(hlsl_number("PQ_C3"), color::PQ_C3);
        assert_eq!(hlsl_number("PQ_MAX_NITS"), color::PQ_MAX_NITS);
        assert_eq!(hlsl_number("TONEMAP_KNEE"), color::TONEMAP_KNEE);
        let matrix = |name: &str| -> Vec<f32> {
            let at = COMPOSITE_HLSL
                .find(&format!("float3x3 {name} = {{"))
                .unwrap();
            let rest = &COMPOSITE_HLSL[at..];
            let body = &rest[rest.find('{').unwrap() + 1..rest.find('}').unwrap()];
            body.split(',').map(|n| n.trim().parse().unwrap()).collect()
        };
        for (name, rust) in [
            ("REC709_TO_BT2020", color::REC709_TO_BT2020),
            ("BT2020_TO_REC709", color::BT2020_TO_REC709),
        ] {
            let hlsl = matrix(name);
            assert_eq!(hlsl.len(), 9);
            for (h, r) in hlsl.iter().zip(rust.iter().flatten()) {
                assert!((h - r).abs() < 1e-6, "{name}: {h} vs {r}");
            }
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
