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
/// `mode_bits` flag: the SRV format is concrete `*_SRGB`, so hardware sampling returns linear RGB.
const FLAG_SRC_LINEAR: u32 = 32;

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

/// Logical back-to-front ordering of `PresentX` planes after normalizing Xbox Series X|S
/// hardware overlay ordering:
/// - SDR (`hardware-overlays.md`): plane 0 = scene/world (bottom), plane 1 = UI/HUD (top).
/// - HDR (`hardware-overlays.md`; verified in retail `game_scarlett_master.exe` at `+0x2484864`):
///   plane 0 = UI/HUD (top), plane 1 = HDR scene/world (bottom).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OrderedPlanes<T> {
    /// Bottom/background scene plane (`None` for UI-only frames where the scene plane is empty).
    pub(crate) world: Option<(T, u32)>,
    /// Top/foreground overlay planes (UI/HUD) composited in order over `world`.
    pub(crate) overlays: Vec<(T, u32)>,
    /// `true` when Xbox HDR plane-order reversal was detected and normalized back-to-front.
    pub(crate) hdr_swapped: bool,
}

#[inline]
fn is_hdr_color_space(raw: u32) -> bool {
    PlaneSpace::from_dxgi(raw) == PlaneSpace::Pq
        || raw == dxgi::DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709.0 as u32
}

/// Determines whether a two-plane `PresentX` submission uses Xbox Series X|S HDR ordering
/// (`plane[0] = UI`, `plane[1] = HDR scene`) and must be unswapped into `[world, ui]`.
pub(crate) fn hdr_planes_swapped<T>(
    plane0: (Option<T>, u32),
    plane1: (Option<T>, u32),
    title_hdr_enabled: bool,
) -> bool {
    let p0_hdr = plane0.0.is_some() && is_hdr_color_space(plane0.1);
    let p1_hdr = plane1.0.is_some() && is_hdr_color_space(plane1.1);
    if p1_hdr && !p0_hdr {
        return true;
    }
    if p0_hdr && !p1_hdr {
        return false;
    }
    title_hdr_enabled
}

/// Normalizes raw `PresentX` `(resource, color_space)` entries into logical back-to-front order.
pub(crate) fn classify_planes<T: Copy>(
    raw: &[(Option<T>, u32)],
    title_hdr_enabled: bool,
) -> OrderedPlanes<T> {
    match raw {
        [] => OrderedPlanes {
            world: None,
            overlays: Vec::new(),
            hdr_swapped: false,
        },
        [(res, cs)] => OrderedPlanes {
            world: res.map(|r| (r, *cs)),
            overlays: Vec::new(),
            hdr_swapped: false,
        },
        [p0, p1, rest @ ..] => {
            let hdr_swapped = hdr_planes_swapped(*p0, *p1, title_hdr_enabled);
            let (world_raw, first_overlay_raw) = if hdr_swapped { (*p1, *p0) } else { (*p0, *p1) };
            let mut overlays = Vec::with_capacity(1 + rest.len());
            if let (Some(res), cs) = first_overlay_raw {
                overlays.push((res, cs));
            }
            for &(res, cs) in rest {
                if let Some(res) = res {
                    overlays.push((res, cs));
                }
            }
            OrderedPlanes {
                world: world_raw.0.map(|r| (r, world_raw.1)),
                overlays,
                hdr_swapped,
            }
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
    use CompositeMode as Mode;
    match (hdr_out, overlay, space) {
        (true, true, PlaneSpace::Pq) => Mode::PqPass,
        (true, true, _) => Mode::SdrToPq,
        (true, false, PlaneSpace::Sdr) => Mode::SdrToPq,
        (true, false, _) => Mode::PqPass,
        (false, _, PlaneSpace::Pq) => Mode::PqToSdr,
        (false, _, _) => Mode::SdrPass,
    }
}

const fn is_srgb_format(fmt: dxgi::DXGI_FORMAT) -> bool {
    matches!(
        fmt,
        dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
            | dxgi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
            | dxgi::DXGI_FORMAT_B8G8R8X8_UNORM_SRGB
    )
}

const fn mode_bits(mode: CompositeMode, overlay: bool, src_linear: bool) -> u32 {
    let flag = if overlay { FLAG_PREMULTIPLIED } else { 0 };
    let linear = if src_linear { FLAG_SRC_LINEAR } else { 0 };
    (mode as u32) | flag | linear
}

const SPACE_UNDECLARED: u32 = u32::MAX;
/// The logical world plane's declared color space, raw (normalized from `PresentX`).
static WORLD_SPACE: AtomicU32 = AtomicU32::new(SPACE_UNDECLARED);
/// The logical UI plane's declared color space, raw (normalized from `PresentX`).
static UI_SPACE: AtomicU32 = AtomicU32::new(SPACE_UNDECLARED);

/// Records the color spaces the title declared for its world and UI planes this present.
pub(crate) fn note_plane_spaces(world: Option<u32>, ui: Option<u32>) {
    let world = world.unwrap_or(SPACE_UNDECLARED);
    let ui = ui.unwrap_or(SPACE_UNDECLARED);
    let world_was = WORLD_SPACE.swap(world, Ordering::Relaxed);
    let ui_was = UI_SPACE.swap(ui, Ordering::Relaxed);
    if world_was != world || ui_was != ui {
        let world_kind = space_of(world);
        let ui_kind = space_of(ui);
        tracing::info!(
            subsystem = crate::hdr::HDR_IDENTITY,
            world = world as i64,
            ui = ui as i64,
            ?world_kind,
            ?ui_kind,
            "present: title updated plane color spaces"
        );
    }
}

fn space_of(raw: u32) -> PlaneSpace {
    match raw {
        SPACE_UNDECLARED => PlaneSpace::Unknown,
        code => PlaneSpace::from_dxgi(code),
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

const EXPOSURE_EPSILON: f32 = 1e-4;
const EXPOSURE_MIN_EV: f32 = -2.0;
const EXPOSURE_MAX_EV: f32 = 2.0;
static LIVE_EXPOSURE_BITS: atomic::AtomicU32 = atomic::AtomicU32::new(0);

/// Configures the real-time exposure trim in EV (`-2.0..=2.0`; `0.0` disables trim).
pub fn ask_exposure(ev: f64) {
    let sanitized = if ev.is_finite() {
        (ev as f32).clamp(EXPOSURE_MIN_EV, EXPOSURE_MAX_EV)
    } else {
        0.0
    };
    LIVE_EXPOSURE_BITS.store(sanitized.to_bits(), Ordering::Relaxed);
}

/// Reads the currently active exposure trim in EV.
pub fn exposure_ev() -> f32 {
    let bits = LIVE_EXPOSURE_BITS.load(Ordering::Relaxed);
    f32::from_bits(bits)
}

/// Indicates whether a non-neutral EV trim is applied during compositing.
pub(crate) fn exposure_active() -> bool {
    let ev = exposure_ev();
    ev.abs() > EXPOSURE_EPSILON
}

/// Builds the localized overlay readout describing the active exposure trim.
pub fn exposure_status() -> String {
    let current = exposure_ev();
    if current.abs() <= EXPOSURE_EPSILON {
        return String::new();
    }
    let formatted_ev = format!("{current:+.2}");
    let linear_mult = format!("{:.2}", current.exp2());
    pegasus_core::i18n::format("status.exposure_active", &[&formatted_ev, &linear_mult])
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

/// The compositor and NIS each use one static sampler with a version 1 signature.
///
/// # Safety
/// Each descriptor table in `params` must point to live ranges through serialization.
pub(crate) unsafe fn create_root_signature(
    device: &d3d12::ID3D12Device,
    params: &[d3d12::D3D12_ROOT_PARAMETER],
    sampler: &d3d12::D3D12_STATIC_SAMPLER_DESC,
) -> windows::core::Result<d3d12::ID3D12RootSignature> {
    let desc = d3d12::D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 1,
        pStaticSamplers: sampler,
        Flags: d3d12::D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let mut serialized: Option<ID3DBlob> = None;
    // SAFETY: all tables are live, and the blob owns the bytes until creation returns.
    unsafe {
        d3d12::D3D12SerializeRootSignature(
            &desc,
            d3d12::D3D_ROOT_SIGNATURE_VERSION_1,
            &mut serialized,
            None,
        )?;
        let blob = serialized.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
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
        let srv_table = d3d12::D3D12_ROOT_PARAMETER {
            ParameterType: d3d12::D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_PIXEL,
            Anonymous: d3d12::D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: d3d12::D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &srv_range,
                },
            },
        };
        let push_consts = d3d12::D3D12_ROOT_PARAMETER {
            ParameterType: d3d12::D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_PIXEL,
            Anonymous: d3d12::D3D12_ROOT_PARAMETER_0 {
                Constants: d3d12::D3D12_ROOT_CONSTANTS {
                    Num32BitValues: ROOT_CONSTANTS,
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
        };
        let root_params = [srv_table, push_consts];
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
        // SAFETY: the SRV range and both parameters remain live through serialization.
        unsafe {
            let root_sig = create_root_signature(device, &root_params, &static_sampler)?;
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
        // Cache failures too, so a rejected format only attempts creation once.
        let built = self.compile_pso(device, target_fmt, blend_alpha)
            .inspect_err(|err| {
                tracing::warn!(error = %err, format = target_fmt.0, blend = blend_alpha, "pegasus plane PSO build failed");
            })
            .ok();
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

/// Computes a letterboxed or pillarboxed viewport whenever the window client aspect differs
/// materially from the swap-chain back-buffer aspect; returns `None` for full-frame output.
fn aspect_viewport_for(backbuffer: [u32; 2], client: [u32; 2]) -> Option<d3d12::D3D12_VIEWPORT> {
    const MIN_CLIENT_EDGE: u32 = 320;
    const ASPECT_TOLERANCE: f32 = 0.01;
    const SQUARE_GUARD: f32 = 0.02;

    let [bb_w, bb_h] = backbuffer;
    let [cl_w, cl_h] = client;
    if bb_w == 0 || bb_h == 0 || cl_w < MIN_CLIENT_EDGE || cl_h < MIN_CLIENT_EDGE {
        return None;
    }

    let target_aspect = bb_w as f32 / bb_h as f32;
    let window_aspect = cl_w as f32 / cl_h as f32;
    let near_square = (window_aspect - 1.0).abs() < SQUARE_GUARD;
    let aspect_matches = (window_aspect - target_aspect).abs() / target_aspect < ASPECT_TOLERANCE;
    if near_square || aspect_matches {
        return None;
    }

    let full_w = bb_w as f32;
    let full_h = bb_h as f32;
    let mut vp = d3d12::D3D12_VIEWPORT {
        MinDepth: 0.0,
        MaxDepth: 1.0,
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: full_w,
        Height: full_h,
    };
    if window_aspect < target_aspect {
        let fitted_h = full_h * (window_aspect / target_aspect);
        vp.TopLeftY = (full_h - fitted_h) * 0.5;
        vp.Height = fitted_h;
    } else {
        let fitted_w = full_w * (target_aspect / window_aspect);
        vp.TopLeftX = (full_w - fitted_w) * 0.5;
        vp.Width = fitted_w;
    }
    Some(vp)
}

/// Returns a fitted presentation viewport for mismatched client aspects unless `PEGASUS_STRETCH=1`.
pub(crate) fn aspect_viewport(backbuffer: [u32; 2]) -> Option<d3d12::D3D12_VIEWPORT> {
    static STRETCH_OVERRIDE: OnceLock<bool> = OnceLock::new();
    let stretch = *STRETCH_OVERRIDE.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_STRETCH").is_ok_and(|raw| raw.trim() == "1")
    });
    if stretch {
        return None;
    }
    let mon_is_16_9 = crate::host::shown_monitor_size().is_some_and(|mon| {
        is_approx_16_9(mon[0], mon[1]) && is_approx_16_9(backbuffer[0], backbuffer[1])
    });
    if mon_is_16_9 {
        return None;
    }
    let client_dims = crate::host::shown_client_size()?;
    aspect_viewport_for(backbuffer, client_dims)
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

/// Resolves a D3D12-valid SRV format for `plane`: `CreateShaderResourceView` only permits
/// format reinterpretation within the same family on `*_TYPELESS` resources (D3D12 `#314
/// INVALIDFORMAT`). Concrete textures (such as `R8G8B8A8_UNORM_SRGB` or `B8G8R8A8_UNORM_SRGB`)
/// must use their own concrete format so the SRV never degenerates into a null black descriptor.
fn resolve_plane_srv_format(
    resource_fmt: dxgi::DXGI_FORMAT,
    requested_srv_fmt: dxgi::DXGI_FORMAT,
) -> dxgi::DXGI_FORMAT {
    match resource_fmt {
        dxgi::DXGI_FORMAT_UNKNOWN => requested_srv_fmt,
        dxgi::DXGI_FORMAT_R16G16B16A16_TYPELESS => match requested_srv_fmt {
            dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT
            | dxgi::DXGI_FORMAT_R16G16B16A16_UNORM
            | dxgi::DXGI_FORMAT_R16G16B16A16_SNORM => requested_srv_fmt,
            _ => dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT,
        },
        dxgi::DXGI_FORMAT_R10G10B10A2_TYPELESS => match requested_srv_fmt {
            dxgi::DXGI_FORMAT_R10G10B10A2_UNORM => requested_srv_fmt,
            _ => dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
        },
        dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS => match requested_srv_fmt {
            dxgi::DXGI_FORMAT_R8G8B8A8_UNORM
            | dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
            | dxgi::DXGI_FORMAT_R8G8B8A8_SNORM => requested_srv_fmt,
            _ => dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
        },
        dxgi::DXGI_FORMAT_B8G8R8A8_TYPELESS => match requested_srv_fmt {
            dxgi::DXGI_FORMAT_B8G8R8A8_UNORM | dxgi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => {
                requested_srv_fmt
            }
            _ => dxgi::DXGI_FORMAT_B8G8R8A8_UNORM,
        },
        dxgi::DXGI_FORMAT_B8G8R8X8_TYPELESS => match requested_srv_fmt {
            dxgi::DXGI_FORMAT_B8G8R8X8_UNORM | dxgi::DXGI_FORMAT_B8G8R8X8_UNORM_SRGB => {
                requested_srv_fmt
            }
            _ => dxgi::DXGI_FORMAT_B8G8R8X8_UNORM,
        },
        concrete => concrete,
    }
}

impl Compositor {
    #[allow(clippy::too_many_arguments)]
    fn record_pass(
        &self,
        device: &d3d12::ID3D12Device,
        cmd_list: &d3d12::ID3D12GraphicsCommandList,
        rtv_handle: d3d12::D3D12_CPU_DESCRIPTOR_HANDLE,
        dims: [u32; 2],
        target_fmt: dxgi::DXGI_FORMAT,
        plane: &d3d12::ID3D12Resource,
        plane_srv_fmt: dxgi::DXGI_FORMAT,
        blend_alpha: bool,
        clear_back: bool,
        letterbox_vp: Option<d3d12::D3D12_VIEWPORT>,
        hdr_on: bool,
        gain: f32,
        paper_white: f32,
        peak_nits: f32,
        space: PlaneSpace,
    ) -> bool {
        let Some(pso) = self.pso_for(device, target_fmt, blend_alpha) else {
            return false;
        };

        // SAFETY: `plane` is a live D3D12 resource for the duration of the command recording.
        let res_fmt = unsafe { plane.GetDesc().Format };
        let valid_srv_fmt = resolve_plane_srv_format(res_fmt, plane_srv_fmt);
        let src_linear = is_srgb_format(valid_srv_fmt);

        let slot = self.ring_idx.fetch_add(1, Ordering::Relaxed) % SRV_RING_SLOTS;
        let srv_desc = d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: valid_srv_fmt,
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
            ptr: self.cpu_base + (slot * self.srv_stride) as usize,
        };
        let gpu_srv = d3d12::D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu_base + u64::from(slot * self.srv_stride),
        };

        let mode = composite_mode(hdr_on, blend_alpha, space);
        let white_ratio = peak_nits / paper_white.max(1.0);
        let root_consts = [
            gain.to_bits(),
            paper_white.to_bits(),
            mode_bits(mode, blend_alpha, src_linear),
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

        // SAFETY: open command list, live back-buffer RTV and plane SRV, live compositor heap/PSO.
        unsafe {
            device.CreateShaderResourceView(plane, Some(&srv_desc), cpu_srv);
            crate::shows::wrote(cpu_srv, Some(plane), "pegasus plane composite SRV");
            cmd_list.SetDescriptorHeaps(&[Some(self.srv_heap.clone())]);
            cmd_list.SetGraphicsRootSignature(&self.root_sig);
            cmd_list.SetPipelineState(&pso);
            cmd_list.SetGraphicsRootDescriptorTable(0, gpu_srv);
            cmd_list.SetGraphicsRoot32BitConstants(
                1,
                root_consts.len() as u32,
                root_consts.as_ptr().cast(),
                0,
            );
            if clear_back {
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
    let clear_back = !blend_alpha && letterbox_vp.is_some();
    record_with_viewport_ex(
        host,
        cmd_list,
        back,
        dims,
        target_fmt,
        plane,
        plane_srv_fmt,
        blend_alpha,
        letterbox_vp,
        clear_back,
    )
}

/// Composites `plane` onto `back`, optionally clearing `back` to opaque black before drawing
/// (required for letterbox/pillarbox viewports and UI-only frames without a world plane).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_with_viewport_ex(
    host: &crate::host::Host,
    cmd_list: &d3d12::ID3D12GraphicsCommandList,
    back: &d3d12::ID3D12Resource,
    dims: [u32; 2],
    target_fmt: dxgi::DXGI_FORMAT,
    plane: &d3d12::ID3D12Resource,
    plane_srv_fmt: dxgi::DXGI_FORMAT,
    blend_alpha: bool,
    letterbox_vp: Option<d3d12::D3D12_VIEWPORT>,
    clear_back: bool,
) -> bool {
    let Some(comp) = acquire_compositor(&host.device) else {
        return false;
    };
    let rtv_handle = host.rtv(0, Some(back), None);
    let hdr_on = crate::hdr::hdr_active();
    let gain = if blend_alpha {
        1.0f32
    } else {
        exposure_ev().exp2()
    };
    let paper_white = crate::hdr::paper_white();
    let peak_nits = crate::hdr::peak_nits();
    let space = if blend_alpha {
        ui_space()
    } else {
        world_space()
    };
    comp.record_pass(
        &host.device,
        cmd_list,
        rtv_handle,
        dims,
        target_fmt,
        plane,
        plane_srv_fmt,
        blend_alpha,
        clear_back,
        letterbox_vp,
        hdr_on,
        gain,
        paper_white,
        peak_nits,
        space,
    )
}

// Unit coverage for two-plane color spaces, viewport aspect fitting, and HLSL constants.
#[cfg(test)]
mod plane_compositor_tests {
    use super::{
        COMPOSITE_HLSL, CompositeMode, Compositor, FLAG_PREMULTIPLIED, FLAG_SRC_LINEAR, PlaneSpace,
        SPACE_UNDECLARED, aspect_viewport_for, composite_mode, is_srgb_format, mode_bits, space_of,
        world_is_pq_for,
    };
    use windows::core::s;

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
    fn letterbox_and_pillarbox_viewports_fit_non_16_9_clients() {
        for same_16_9 in [[1920, 1080], [2560, 1440]] {
            assert!(aspect_viewport_for([3840, 2160], same_16_9).is_none());
        }
        let tall_16_10 = aspect_viewport_for([3840, 2160], [1920, 1200]).expect("16:10 letterbox");
        assert_eq!(tall_16_10.TopLeftX, 0.0);
        assert!((tall_16_10.Height - 1944.0).abs() < 0.5);
        assert!((tall_16_10.TopLeftY - 108.0).abs() < 0.5);

        let wide_21_9 = aspect_viewport_for([3840, 2160], [3440, 1440]).expect("21:9 pillarbox");
        assert_eq!(wide_21_9.TopLeftY, 0.0);
        assert!((wide_21_9.Width - 2857.67).abs() < 1.0);

        let superwide_32_9 =
            aspect_viewport_for([2560, 1440], [5120, 1440]).expect("32:9 pillarbox");
        assert_eq!(superwide_32_9.TopLeftY, 0.0);
        assert!((superwide_32_9.Width - 1280.0).abs() < 0.5);
        assert!((superwide_32_9.TopLeftX - 640.0).abs() < 0.5);
    }

    #[test]
    fn aspect_viewport_skips_bogus_square_and_tiny_rects() {
        let invalid_clients = [
            [1024, 1024],
            [1440, 1440],
            [1010, 1000],
            [256, 144],
            [319, 600],
            [600, 319],
            [0, 0],
        ];
        for dims in invalid_clients {
            assert!(aspect_viewport_for([2560, 1440], dims).is_none());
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
        assert_eq!(mode_bits(SdrToPq, true, false), 2 | FLAG_PREMULTIPLIED);
        assert_eq!(
            mode_bits(SdrToPq, true, true),
            2 | FLAG_PREMULTIPLIED | FLAG_SRC_LINEAR
        );
        assert_eq!(mode_bits(SdrPass, false, true), FLAG_SRC_LINEAR);
        assert_eq!(mode_bits(PqPass, false, false), 1);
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
            ("FLAG_SRC_LINEAR", FLAG_SRC_LINEAR),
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

    /// Confirms that the embedded compositor shaders compile cleanly via D3DCompile.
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

    #[test]
    fn plane_srv_format_preserves_concrete_formats_and_specializes_typeless() {
        use super::resolve_plane_srv_format;
        use windows::Win32::Graphics::Dxgi::Common as dxgi;

        // Typeless resources adopt the requested swap-compatible SRV format.
        assert_eq!(
            resolve_plane_srv_format(
                dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS,
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
            ),
            dxgi::DXGI_FORMAT_R8G8B8A8_UNORM
        );
        assert_eq!(
            resolve_plane_srv_format(
                dxgi::DXGI_FORMAT_R10G10B10A2_TYPELESS,
                dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
            ),
            dxgi::DXGI_FORMAT_R10G10B10A2_UNORM
        );
        assert_eq!(
            resolve_plane_srv_format(
                dxgi::DXGI_FORMAT_B8G8R8A8_TYPELESS,
                dxgi::DXGI_FORMAT_B8G8R8A8_UNORM,
            ),
            dxgi::DXGI_FORMAT_B8G8R8A8_UNORM
        );

        // Concrete resources must keep their own concrete format so D3D12 never rejects SRV #314.
        assert_eq!(
            resolve_plane_srv_format(
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
            ),
            dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        );
        assert_eq!(
            resolve_plane_srv_format(
                dxgi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
                dxgi::DXGI_FORMAT_B8G8R8A8_UNORM,
            ),
            dxgi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        );
        assert_eq!(
            resolve_plane_srv_format(
                dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
                dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
            ),
            dxgi::DXGI_FORMAT_R10G10B10A2_UNORM
        );
        // Cross-family requested formats on typeless textures fall back to the texture's own family.
        assert_eq!(
            resolve_plane_srv_format(
                dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS,
                dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
            ),
            dxgi::DXGI_FORMAT_R8G8B8A8_UNORM
        );
        assert_eq!(
            resolve_plane_srv_format(
                dxgi::DXGI_FORMAT_R10G10B10A2_TYPELESS,
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
            ),
            dxgi::DXGI_FORMAT_R10G10B10A2_UNORM
        );
        assert!(is_srgb_format(dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB));
        assert!(is_srgb_format(dxgi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB));
        assert!(!is_srgb_format(dxgi::DXGI_FORMAT_R8G8B8A8_UNORM));
        assert!(!is_srgb_format(dxgi::DXGI_FORMAT_R10G10B10A2_UNORM));
    }

    fn run_warp_ui_compositing_suite(enable_debug_layer: bool) {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12 as d3d12;
        use windows::Win32::Graphics::Dxgi::Common as dxgi;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows::core::Interface;

        // Only enable the process-global D3D12 debug layer in isolated `--ignored` runs so
        // shared-process `Host` devices created by earlier unit tests are never removed.
        let (device, info_queue) = unsafe {
            if enable_debug_layer {
                let mut dbg: Option<d3d12::ID3D12Debug> = None;
                if d3d12::D3D12GetDebugInterface(&mut dbg).is_ok()
                    && let Some(dbg) = dbg
                {
                    dbg.EnableDebugLayer();
                }
            }
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP adapter");
            let mut dev: Option<d3d12::ID3D12Device> = None;
            d3d12::D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev)
                .expect("WARP D3D12 device");
            let dev = dev.expect("WARP device");
            let iq = dev.cast::<d3d12::ID3D12InfoQueue>().ok();
            (dev, iq)
        };
        let comp = Compositor::create(&device).expect("Compositor::create on WARP");

        let queue: d3d12::ID3D12CommandQueue = unsafe {
            device
                .CreateCommandQueue(&d3d12::D3D12_COMMAND_QUEUE_DESC {
                    Type: d3d12::D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("direct queue")
        };
        let alloc: d3d12::ID3D12CommandAllocator = unsafe {
            device
                .CreateCommandAllocator(d3d12::D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("allocator")
        };
        let list: d3d12::ID3D12GraphicsCommandList = unsafe {
            device
                .CreateCommandList(0, d3d12::D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("cmd list")
        };
        unsafe { list.Close().expect("close") };
        let fence: d3d12::ID3D12Fence = unsafe {
            device
                .CreateFence(0, d3d12::D3D12_FENCE_FLAG_NONE)
                .expect("fence")
        };
        let mut fence_val = 0u64;

        let rtv_heap: d3d12::ID3D12DescriptorHeap = unsafe {
            device
                .CreateDescriptorHeap(&d3d12::D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: d3d12::D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .expect("rtv heap")
        };
        let rtv_handle = unsafe { rtv_heap.GetCPUDescriptorHandleForHeapStart() };

        let default_heap = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let upload_heap = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let readback_heap = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };

        let make_tex = |w: u32,
                        h: u32,
                        fmt: dxgi::DXGI_FORMAT,
                        flags: d3d12::D3D12_RESOURCE_FLAGS,
                        state: d3d12::D3D12_RESOURCE_STATES|
         -> d3d12::ID3D12Resource {
            let desc = d3d12::D3D12_RESOURCE_DESC {
                Dimension: d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(w),
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: flags,
                ..Default::default()
            };
            let mut res: Option<d3d12::ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(
                        &default_heap,
                        d3d12::D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut res,
                    )
                    .expect("CreateCommittedResource tex");
            }
            res.unwrap()
        };

        let make_buf = |bytes: u64,
                        heap: &d3d12::D3D12_HEAP_PROPERTIES,
                        state: d3d12::D3D12_RESOURCE_STATES|
         -> d3d12::ID3D12Resource {
            let desc = d3d12::D3D12_RESOURCE_DESC {
                Dimension: d3d12::D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: dxgi::DXGI_FORMAT_UNKNOWN,
                SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: d3d12::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut res: Option<d3d12::ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(
                        heap,
                        d3d12::D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut res,
                    )
                    .expect("CreateCommittedResource buf");
            }
            res.unwrap()
        };

        let make_uploaded_plane = |w: u32,
                                   h: u32,
                                   fmt: dxgi::DXGI_FORMAT,
                                   fill: &dyn Fn(u32, u32) -> [u8; 4]|
         -> (d3d12::ID3D12Resource, d3d12::ID3D12Resource) {
            let tex = make_tex(
                w,
                h,
                fmt,
                d3d12::D3D12_RESOURCE_FLAG_NONE,
                d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let pitch = (w * 4).next_multiple_of(256);
            let total = u64::from(pitch) * u64::from(h);
            let up = make_buf(
                total,
                &upload_heap,
                d3d12::D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            unsafe {
                let mut ptr = std::ptr::null_mut();
                up.Map(0, None, Some(&mut ptr)).expect("map upload");
                let dst = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), total as usize);
                for y in 0..h {
                    let row = &mut dst[(y * pitch) as usize..(y * pitch + w * 4) as usize];
                    for x in 0..w {
                        let px = fill(x, y);
                        let off = (x * 4) as usize;
                        row[off..off + 4].copy_from_slice(&px);
                    }
                }
                up.Unmap(0, None);
            }
            (tex, up)
        };

        let copy_upload = |cmd: &d3d12::ID3D12GraphicsCommandList,
                           tex: &d3d12::ID3D12Resource,
                           up: &d3d12::ID3D12Resource,
                           w: u32,
                           h: u32,
                           fmt: dxgi::DXGI_FORMAT| {
            let pitch = (w * 4).next_multiple_of(256);
            let src = d3d12::D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(up) },
                Type: d3d12::D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: d3d12::D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: d3d12::D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: fmt,
                            Width: w,
                            Height: h,
                            Depth: 1,
                            RowPitch: pitch,
                        },
                    },
                },
            };
            let dst = d3d12::D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(tex) },
                Type: d3d12::D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: d3d12::D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            unsafe {
                cmd.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                cmd.ResourceBarrier(&[crate::host::transition(
                    tex,
                    d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    d3d12::D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
            }
        };

        let sample_pixel = |cmd: &d3d12::ID3D12GraphicsCommandList,
                            back: &d3d12::ID3D12Resource,
                            fmt: dxgi::DXGI_FORMAT,
                            x: u32,
                            y: u32|
         -> d3d12::ID3D12Resource {
            let rb = make_buf(256, &readback_heap, d3d12::D3D12_RESOURCE_STATE_COPY_DEST);
            let src = d3d12::D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(back) },
                Type: d3d12::D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: d3d12::D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let dst = d3d12::D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&rb) },
                Type: d3d12::D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: d3d12::D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: d3d12::D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: fmt,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let box1 = d3d12::D3D12_BOX {
                left: x,
                top: y,
                front: 0,
                right: x + 1,
                bottom: y + 1,
                back: 1,
            };
            unsafe { cmd.CopyTextureRegion(&dst, 0, 0, 0, &src, Some(&box1)) };
            rb
        };

        let read_u32_px = |rb: &d3d12::ID3D12Resource| -> [u8; 4] {
            let mut out = [0u8; 4];
            unsafe {
                let mut ptr = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut ptr)).expect("map rb");
                std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), 4);
                rb.Unmap(0, None);
            }
            out
        };

        let unpack_r10g10b10a2 = |bytes: [u8; 4]| -> [u32; 4] {
            let w = u32::from_le_bytes(bytes);
            [w & 0x3ff, (w >> 10) & 0x3ff, (w >> 20) & 0x3ff, w >> 30]
        };

        let pack_r10g10b10a2 = |r: u32, g: u32, b: u32, a: u32| -> [u8; 4] {
            ((r & 0x3ff) | ((g & 0x3ff) << 10) | ((b & 0x3ff) << 20) | ((a & 0x3) << 30))
                .to_le_bytes()
        };

        let mut submit_and_wait = || unsafe {
            list.Close().expect("close cmd list");
            let lists = [Some(list.cast::<d3d12::ID3D12CommandList>().unwrap())];
            queue.ExecuteCommandLists(&lists);
            fence_val += 1;
            queue.Signal(&fence, fence_val).expect("signal");
            while fence.GetCompletedValue() < fence_val {
                std::thread::yield_now();
            }
            alloc.Reset().expect("reset alloc");
        };

        let assert_no_d3d12_errors = |label: &str| {
            let Some(iq) = &info_queue else { return };
            unsafe {
                let count = iq.GetNumStoredMessages();
                let mut errors = Vec::new();
                for i in 0..count {
                    let mut len = 0usize;
                    if iq.GetMessage(i, None, &mut len).is_ok() && len > 0 {
                        let mut buf = vec![0u8; len];
                        let ptr = buf.as_mut_ptr().cast::<d3d12::D3D12_MESSAGE>();
                        if iq.GetMessage(i, Some(ptr), &mut len).is_ok() {
                            let msg = &*ptr;
                            if msg.Severity == d3d12::D3D12_MESSAGE_SEVERITY_CORRUPTION
                                || msg.Severity == d3d12::D3D12_MESSAGE_SEVERITY_ERROR
                            {
                                let text = std::ffi::CStr::from_ptr(msg.pDescription.cast())
                                    .to_string_lossy()
                                    .into_owned();
                                errors.push(format!("#{}: {text}", msg.ID.0));
                            }
                        }
                    }
                }
                iq.ClearStoredMessages();
                assert!(
                    errors.is_empty(),
                    "D3D12 debug errors in {label}: {errors:?}"
                );
            }
        };

        // Build full-resolution 3840x2160 UI plane (transparent background, opaque gold menu box
        // in the center quarter) and 2560x1440 world planes (SDR dark-blue pause scrim and HDR10 PQ).
        let ui_fill = |x: u32, y: u32| -> [u8; 4] {
            if (960..2880).contains(&x) && (540..1620).contains(&y) {
                [240, 200, 80, 255]
            } else {
                [0, 0, 0, 0]
            }
        };
        let (ui_sdr_tex, ui_sdr_up) =
            make_uploaded_plane(3840, 2160, dxgi::DXGI_FORMAT_R8G8B8A8_UNORM, &ui_fill);
        let (ui_srgb_tex, ui_srgb_up) =
            make_uploaded_plane(3840, 2160, dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, &ui_fill);
        let (world_sdr_tex, world_sdr_up) =
            make_uploaded_plane(2560, 1440, dxgi::DXGI_FORMAT_R8G8B8A8_UNORM, &|_, _| {
                [20, 40, 90, 255]
            });
        // Dark-blue pause scrim in PQ (around R=120, G=180, B=340 in 10-bit PQ, alpha=1.0).
        let pq_world_px = pack_r10g10b10a2(120, 180, 340, 3);
        let (world_pq_tex, world_pq_up) =
            make_uploaded_plane(2560, 1440, dxgi::DXGI_FORMAT_R10G10B10A2_UNORM, &|_, _| {
                pq_world_px
            });

        unsafe { list.Reset(&alloc, None).expect("reset upload") };
        copy_upload(
            &list,
            &ui_sdr_tex,
            &ui_sdr_up,
            3840,
            2160,
            dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        copy_upload(
            &list,
            &ui_srgb_tex,
            &ui_srgb_up,
            3840,
            2160,
            dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        );
        copy_upload(
            &list,
            &world_sdr_tex,
            &world_sdr_up,
            2560,
            1440,
            dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        copy_upload(
            &list,
            &world_pq_tex,
            &world_pq_up,
            2560,
            1440,
            dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
        );
        submit_and_wait();
        assert_no_d3d12_errors("plane uploads");

        // --- Case 1: UI-only frames (world = None, ui = 3840x2160 -> 2560x1440 SDR & HDR10) ---
        for (label, target_fmt, hdr_on, ui_tex, ui_fmt) in [
            (
                "ui-only SDR UNORM 3840x2160->2560x1440",
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
                false,
                &ui_sdr_tex,
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
            ),
            (
                "ui-only SDR SRGB 3840x2160->2560x1440",
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
                false,
                &ui_srgb_tex,
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
            ),
            (
                "ui-only HDR10 UNORM 3840x2160->2560x1440",
                dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
                true,
                &ui_sdr_tex,
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
            ),
            (
                "ui-only HDR10 SRGB 3840x2160->2560x1440",
                dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
                true,
                &ui_srgb_tex,
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
            ),
        ] {
            let back = make_tex(
                2560,
                1440,
                target_fmt,
                d3d12::D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                d3d12::D3D12_RESOURCE_STATE_RENDER_TARGET,
            );
            unsafe {
                device.CreateRenderTargetView(&back, None, rtv_handle);
                list.Reset(&alloc, None).expect("reset ui-only");
                // Pre-fill back buffer with magenta to verify clear_back wipes stale swapchain pixels.
                list.ClearRenderTargetView(rtv_handle, &[0.8, 0.0, 0.8, 1.0], None);
            }
            assert!(
                comp.record_pass(
                    &device,
                    &list,
                    rtv_handle,
                    [2560, 1440],
                    target_fmt,
                    ui_tex,
                    ui_fmt,
                    true,
                    true,
                    None,
                    hdr_on,
                    1.0,
                    200.0,
                    1000.0,
                    PlaneSpace::Sdr,
                ),
                "{label}"
            );
            unsafe {
                list.ResourceBarrier(&[crate::host::transition(
                    &back,
                    d3d12::D3D12_RESOURCE_STATE_RENDER_TARGET,
                    d3d12::D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
            let rb_corner = sample_pixel(&list, &back, target_fmt, 16, 16);
            let rb_center = sample_pixel(&list, &back, target_fmt, 1280, 720);
            submit_and_wait();
            assert_no_d3d12_errors(label);

            let corner = read_u32_px(&rb_corner);
            let center = read_u32_px(&rb_center);
            if hdr_on {
                let c0 = unpack_r10g10b10a2(corner);
                let cc = unpack_r10g10b10a2(center);
                assert_eq!(
                    [c0[0], c0[1], c0[2]],
                    [0, 0, 0],
                    "{label}: transparent corner must clear to black, got {c0:?}"
                );
                assert!(
                    cc[0] > 400 && cc[1] > 350 && cc[2] > 150,
                    "{label}: UI menu center must be brightly visible in PQ, got {cc:?}"
                );
            } else {
                assert_eq!(
                    [corner[0], corner[1], corner[2]],
                    [0, 0, 0],
                    "{label}: transparent corner must clear to black, got {corner:?}"
                );
                // Both UNORM and concrete _SRGB must land close to [240, 200, 80] (no gamma crush!).
                assert!(
                    (i32::from(center[0]) - 240).abs() <= 4
                        && (i32::from(center[1]) - 200).abs() <= 4
                        && (i32::from(center[2]) - 80).abs() <= 4,
                    "{label}: UI menu center must preserve sRGB color [240, 200, 80], got {center:?}"
                );
            }
        }

        // --- Case 2: World (2560x1440) + UI (3840x2160) -> 2560x1440 AND 3840x2160 (SDR & HDR10) ---
        // Also verifies Xbox HDR swapped PresentX order (`plane[0]=UI, plane[1]=PQ world`) unswaps
        // cleanly so the UI menu is composited OVER the dark world pause scrim instead of hidden.
        let hdr_raw = [
            (Some(0x2000usize), 0u32),  // plane[0] = SDR UI
            (Some(0x1000usize), 12u32), // plane[1] = PQ world
        ];
        let hdr_ordered = super::classify_planes(&hdr_raw, true);
        assert!(hdr_ordered.hdr_swapped);
        assert_eq!(hdr_ordered.world, Some((0x1000usize, 12u32)));
        assert_eq!(hdr_ordered.overlays, vec![(0x2000usize, 0u32)]);

        for (label, out_dims, target_fmt, hdr_on, world_tex, world_fmt, world_space, ui_tex) in [
            (
                "world+ui SDR 2560x1440+3840x2160->2560x1440",
                [2560u32, 1440u32],
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
                false,
                &world_sdr_tex,
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
                PlaneSpace::Sdr,
                &ui_sdr_tex,
            ),
            (
                "world+ui SDR 2560x1440+3840x2160->3840x2160",
                [3840u32, 2160u32],
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
                false,
                &world_sdr_tex,
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
                PlaneSpace::Sdr,
                &ui_srgb_tex,
            ),
            (
                "world+ui HDR10 2560x1440+3840x2160->2560x1440",
                [2560u32, 1440u32],
                dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
                true,
                &world_pq_tex,
                dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
                PlaneSpace::Pq,
                &ui_sdr_tex,
            ),
            (
                "world+ui HDR10 concrete _SRGB UI 2560x1440+3840x2160->3840x2160",
                [3840u32, 2160u32],
                dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
                true,
                &world_pq_tex,
                dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
                PlaneSpace::Pq,
                &ui_srgb_tex,
            ),
        ] {
            let back = make_tex(
                out_dims[0],
                out_dims[1],
                target_fmt,
                d3d12::D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                d3d12::D3D12_RESOURCE_STATE_RENDER_TARGET,
            );
            unsafe {
                device.CreateRenderTargetView(&back, None, rtv_handle);
                list.Reset(&alloc, None).expect("reset world+ui");
            }
            assert!(
                comp.record_pass(
                    &device,
                    &list,
                    rtv_handle,
                    out_dims,
                    target_fmt,
                    world_tex,
                    world_fmt,
                    false,
                    false,
                    None,
                    hdr_on,
                    1.0,
                    200.0,
                    1000.0,
                    world_space,
                ),
                "{label} world pass"
            );
            assert!(
                comp.record_pass(
                    &device,
                    &list,
                    rtv_handle,
                    out_dims,
                    target_fmt,
                    ui_tex,
                    dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
                    true,
                    false,
                    None,
                    hdr_on,
                    1.0,
                    200.0,
                    1000.0,
                    PlaneSpace::Sdr,
                ),
                "{label} ui pass"
            );
            unsafe {
                list.ResourceBarrier(&[crate::host::transition(
                    &back,
                    d3d12::D3D12_RESOURCE_STATE_RENDER_TARGET,
                    d3d12::D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
            let rb_world = sample_pixel(&list, &back, target_fmt, 16, 16);
            let rb_ui = sample_pixel(&list, &back, target_fmt, out_dims[0] / 2, out_dims[1] / 2);
            submit_and_wait();
            assert_no_d3d12_errors(label);

            let wp = read_u32_px(&rb_world);
            let up = read_u32_px(&rb_ui);
            if hdr_on {
                let w10 = unpack_r10g10b10a2(wp);
                let u10 = unpack_r10g10b10a2(up);
                assert!(
                    (w10[0] as i32 - 120).abs() <= 4
                        && (w10[1] as i32 - 180).abs() <= 4
                        && (w10[2] as i32 - 340).abs() <= 4,
                    "{label}: world scrim pixel should remain PQ [120, 180, 340], got {w10:?}"
                );
                assert!(
                    u10[0] > 400 && u10[1] > 350 && u10[2] < u10[0],
                    "{label}: UI menu pixel must sit visibly ON TOP of PQ world, got {u10:?}"
                );
            } else {
                assert_eq!(
                    [wp[0], wp[1], wp[2]],
                    [20, 40, 90],
                    "{label}: world pixel mismatch: {wp:?}"
                );
                assert!(
                    (i32::from(up[0]) - 240).abs() <= 4
                        && (i32::from(up[1]) - 200).abs() <= 4
                        && (i32::from(up[2]) - 80).abs() <= 4,
                    "{label}: UI pixel must sit visibly ON TOP of SDR world, got {up:?}"
                );
            }
        }
    }

    #[test]
    fn warp_ui_only_and_world_plus_ui_compositing_sdr_and_hdr10() {
        run_warp_ui_compositing_suite(false);
    }

    #[test]
    #[ignore = "isolated D3D12 WARP device with debug layer, run alone with --ignored"]
    fn warp_ui_only_and_world_plus_ui_compositing_d3d12_debug() {
        run_warp_ui_compositing_suite(true);
    }
} // mod plane_compositor_tests
