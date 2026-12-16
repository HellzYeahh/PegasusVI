//! PegasusVI DLSS Ray Reconstruction G-buffer guide extractor.
//!
//! Unpacks the title's deferred opaque render targets (diffuse albedo, packed
//! smoothness + 24-bit octahedral world normal, encoded specular F0) into the
//! four textures required by NGX Ray Reconstruction (`diffuse`, `specular`,
//! `normal+roughness`, and standalone `roughness`), plus an optional debug
//! inspector (`PEGASUS_RR_SHOW`).

use std::ffi::c_void;
use std::sync::atomic::{self, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common as dxgi;
use windows::core::{Interface, s};

use crate::barriers::{ACCESS_UNORDERED_ACCESS, LAYOUT_COMMON};
use crate::host::HostList;
use crate::resource;

static TRACKING_ENABLED: atomic::AtomicBool = atomic::AtomicBool::new(false);
static GUIDE_PASS_COUNT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static HIT_DIST_BOUND_COUNT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static MISSING_GBUFFER_COUNT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static MISSING_CAMERA_COUNT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static DISABLED_REASON: OnceLock<String> = OnceLock::new();

fn mark_unavailable(reason: String) {
    if DISABLED_REASON.set(reason.clone()).is_ok() {
        tracing::warn!(
            reason,
            "pegasus RR guide pass disabled; falling back to DLSS SR"
        );
    }
}

#[derive(Clone)]
struct CapturedGBuffer {
    fingerprint: u64,
    surfaces: [(usize, Arc<resource::HostTexture>); 3],
    dims: [u32; 2],
    formats: [dxgi::DXGI_FORMAT; 3],
    albedo_is_srgb: bool,
    seen_frame: u64,
}

static GBUFFER_CACHE: Mutex<Vec<CapturedGBuffer>> = Mutex::new(Vec::new());
const MAX_CACHED_GBUFFERS: usize = 4;
const MAX_STALE_FRAMES: u64 = 4;

#[derive(Clone)]
struct CapturedHitDistance {
    guest_ptr: usize,
    surface: Arc<resource::HostTexture>,
    dims: [u32; 2],
    srv_format: dxgi::DXGI_FORMAT,
    seen_frame: u64,
}

static HIT_DIST_CACHE: Mutex<Option<CapturedHitDistance>> = Mutex::new(None);

/// Byte offset inside compute descriptor table 1 where each `RaytraceVBuffer_*`
/// variant stores world-space `CommittedRayT()` (`-1.0f` on miss) into channel `.x`.
pub(crate) fn raytrace_vbuffer_hit_dist_offset(shader_hash: &str) -> Option<u64> {
    match shader_hash {
        "6d7fe7745ab9c6d8" // RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar
        | "41d9434155880e8a" // RaytraceVBuffer_RayBinning_ShaderBinning_Mixed
        | "08e50a381bf0a55d" // RaytraceVBuffer_RayBinning_ShaderBinning_Shared
        | "8e5d070d8d4793ea" // RaytraceVBuffer_RayBinning_ShaderBinning_Shared_WithFar
        => Some(576),
        "0fa0a1fcb90a8d21" // RaytraceVBuffer_ShaderBinning
        | "381ef16494cc782d" // RaytraceVBuffer_ShaderBinning_WithFar
        => Some(544),
        _ => None,
    }
}

/// Maps a 2D float (or typeless float-compatible) hit-distance UAV format to a legal SRV format.
fn hit_dist_srv_format(fmt: dxgi::DXGI_FORMAT) -> Option<dxgi::DXGI_FORMAT> {
    Some(match fmt {
        dxgi::DXGI_FORMAT_R16_FLOAT | dxgi::DXGI_FORMAT_R16_TYPELESS => dxgi::DXGI_FORMAT_R16_FLOAT,
        dxgi::DXGI_FORMAT_R32_FLOAT | dxgi::DXGI_FORMAT_R32_TYPELESS => dxgi::DXGI_FORMAT_R32_FLOAT,
        dxgi::DXGI_FORMAT_R16G16_FLOAT | dxgi::DXGI_FORMAT_R16G16_TYPELESS => {
            dxgi::DXGI_FORMAT_R16G16_FLOAT
        }
        dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT | dxgi::DXGI_FORMAT_R16G16B16A16_TYPELESS => {
            dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT
        }
        dxgi::DXGI_FORMAT_R32G32_FLOAT | dxgi::DXGI_FORMAT_R32G32_TYPELESS => {
            dxgi::DXGI_FORMAT_R32G32_FLOAT
        }
        dxgi::DXGI_FORMAT_R32G32B32A32_FLOAT | dxgi::DXGI_FORMAT_R32G32B32A32_TYPELESS => {
            dxgi::DXGI_FORMAT_R32G32B32A32_FLOAT
        }
        _ => return None,
    })
}

/// Captures RAGE's reflection `CommittedRayT()` hit-distance UAV texture when any
/// `RaytraceVBuffer_*` pass dispatches while Ray Reconstruction tracking is active.
pub(crate) fn note_raytrace_vbuffer(state: &crate::draw::State, shader_hash: &str) {
    if !following() {
        return;
    }
    let Some(byte_offset) = raytrace_vbuffer_hit_dist_offset(shader_hash) else {
        return;
    };
    let Some(table) = state.compute_table(1) else {
        return;
    };
    let Some(crate::descriptor::View::Unordered(title_res, _, _)) =
        crate::descriptor::view(table + byte_offset)
    else {
        return;
    };
    let Some(copy) = crate::resource::host_copy_made(title_res as crate::object::This) else {
        return;
    };
    // SAFETY: live D3D12 host texture held by `Arc`.
    let desc = unsafe { copy.texture.GetDesc() };
    if desc.Dimension != d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.Width == 0
        || desc.Height == 0
    {
        return;
    }
    let Some(srv_format) = hit_dist_srv_format(desc.Format) else {
        return;
    };
    let cur_frame = crate::frame::frame_index();
    let mut cache = HIT_DIST_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    *cache = Some(CapturedHitDistance {
        guest_ptr: title_res,
        surface: copy,
        dims: [desc.Width as u32, desc.Height],
        srv_format,
        seen_frame: cur_frame,
    });
}

fn find_fresh_hit_distance() -> Option<CapturedHitDistance> {
    let cur_frame = crate::frame::frame_index();
    let cache = HIT_DIST_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    cache
        .as_ref()
        .filter(|entry| entry.seen_frame.saturating_add(MAX_STALE_FRAMES) >= cur_frame)
        .cloned()
}

/// Returns whether G-buffer target capture is active for Ray Reconstruction.
#[inline]
pub(crate) fn following() -> bool {
    TRACKING_ENABLED.load(Ordering::Relaxed)
}

/// Enables or disables G-buffer tracking; turning off releases cached guide surfaces.
pub(crate) fn follow(active: bool) {
    if TRACKING_ENABLED.swap(active, Ordering::Relaxed) && !active {
        forget();
        if let Some(Some(ctx)) = EXTRACTOR.get() {
            ctx.surfaces
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .take();
        }
    }
}

/// Clears cached G-buffer and hit-distance target bindings (e.g. after a title frame/target reset).
pub(crate) fn forget() {
    let mut cache = GBUFFER_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    cache.clear();
    let mut hit = HIT_DIST_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    *hit = None;
}

fn is_rgba8_family(fmt: dxgi::DXGI_FORMAT) -> bool {
    matches!(
        fmt,
        dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS
            | dxgi::DXGI_FORMAT_R8G8B8A8_UNORM
            | dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
    )
}

/// Inspects a bound RTV set and caches it if it matches the title's 6-RT deferred G-buffer.
pub(crate) fn note(rtvs: &[crate::descriptor::RtvRecord]) {
    if rtvs.len() != 6 {
        return;
    }
    let fingerprint = rtvs[..4]
        .iter()
        .fold(0u64, |acc, rec| acc.rotate_left(13) ^ (rec.resource as u64));
    let cur_frame = crate::frame::frame_index();
    let Some(rt0) = crate::resource::host_copy(rtvs[0].resource) else {
        return;
    };

    let mut cache = GBUFFER_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(existing) = cache
        .iter_mut()
        .find(|entry| entry.fingerprint == fingerprint)
    {
        if Arc::ptr_eq(&existing.surfaces[0].1, &rt0) {
            existing.seen_frame = cur_frame;
            return;
        }
        cache.retain(|entry| entry.fingerprint != fingerprint);
    }

    let mut host_copies = Vec::with_capacity(4);
    host_copies.push(rt0);
    for rec in &rtvs[1..4] {
        let Some(hc) = crate::resource::host_copy(rec.resource) else {
            return;
        };
        host_copies.push(hc);
    }

    // SAFETY: live D3D12 host texture references held by Arc.
    let descs: Vec<d3d12::D3D12_RESOURCE_DESC> = host_copies
        .iter()
        .map(|hc| unsafe { hc.texture.GetDesc() })
        .collect();
    let base_w = descs[0].Width;
    let base_h = descs[0].Height;
    let valid = descs.iter().all(|d| {
        d.Dimension == d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && d.DepthOrArraySize == 1
            && d.SampleDesc.Count == 1
            && is_rgba8_family(d.Format)
            && d.Width == base_w
            && d.Height == base_h
    });
    if !valid {
        return;
    }

    let albedo_is_srgb = rtvs[0]
        .desc()
        .is_some_and(|d| d.Format == dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
    let mut iter = host_copies.into_iter();
    let surfaces = [
        (rtvs[0].resource as usize, iter.next().expect("rt0 present")),
        (rtvs[1].resource as usize, iter.next().expect("rt1 present")),
        (rtvs[2].resource as usize, iter.next().expect("rt2 present")),
    ];
    let entry = CapturedGBuffer {
        fingerprint,
        surfaces,
        dims: [base_w as u32, base_h],
        formats: [descs[0].Format, descs[1].Format, descs[2].Format],
        albedo_is_srgb,
        seen_frame: cur_frame,
    };

    if cache.len() >= MAX_CACHED_GBUFFERS
        && let Some(evict_idx) = cache
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.seen_frame)
            .map(|(i, _)| i)
    {
        cache.swap_remove(evict_idx);
    }
    cache.push(entry);
}

fn find_fresh_gbuffer(dims: [u32; 2]) -> Option<CapturedGBuffer> {
    let cur_frame = crate::frame::frame_index();
    let cache = GBUFFER_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    cache
        .iter()
        .filter(|entry| {
            entry.dims == dims && entry.seen_frame.saturating_add(MAX_STALE_FRAMES) >= cur_frame
        })
        .max_by_key(|entry| entry.seen_frame)
        .cloned()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UnpackUniforms {
    cam_right: [f32; 3],
    half_fov_tan_x: f32,
    cam_up: [f32; 3],
    half_fov_tan_y: f32,
    cam_back: [f32; 3],
    unpack_flags: u32,
    inv_render_dims: [f32; 2],
    viz_uv_scale: [f32; 2],
    hit_dist_scale: [f32; 2],
    hit_dist_max: [u32; 2],
    viz_channel: u32,
    pad: [u32; 3],
}

const UNIFORM_DWORDS: u32 = (std::mem::size_of::<UnpackUniforms>() / 4) as u32;
const _: () = assert!(UNIFORM_DWORDS == 24);

const SRV_SLOTS: u32 = 4;
const UAV_SLOTS: u32 = 5;
const SLOTS_PER_DISPATCH: u32 = SRV_SLOTS + UAV_SLOTS;
const RING_FRAMES: u32 = 16;
const GROUP_EDGE: u32 = 8;
const SUBRESOURCE_ZERO: [u32; 6] = [0; 6];

const GUIDE_SHADER_HLSL: &str = r#"
cbuffer UnpackUniforms : register(b0) {
    float3 cam_right;   float half_fov_tan_x;
    float3 cam_up;      float half_fov_tan_y;
    float3 cam_back;    uint  unpack_flags;
    float2 inv_render;  float2 viz_scale;
    float2 hit_scale;   uint2 hit_max;
    uint   viz_mode;    uint3 _pad;
};
Texture2D<float4> src_rt0      : register(t0);
Texture2D<float4> src_rt1      : register(t1);
Texture2D<float4> src_rt2      : register(t2);
Texture2D<float4> src_hit_dist : register(t3);
RWTexture2D<float4> dst_diffuse       : register(u0);
RWTexture2D<float4> dst_specular      : register(u1);
RWTexture2D<float4> dst_norm_rgh      : register(u2);
RWTexture2D<float>  dst_rough         : register(u3);
RWTexture2D<float>  dst_spec_hit_dist : register(u4);

#ifdef VIZ_OVERLAY
[numthreads(8, 8, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    int3 coord = int3(int2((float2(tid.xy) + 0.5) * viz_scale), 0);
    float4 nr = src_rt2.Load(coord);
    float hd = saturate(src_hit_dist.Load(coord).x * 0.02);
    float3 rgb = (viz_mode == 1u) ? src_rt0.Load(coord).rgb
               : (viz_mode == 2u) ? src_rt1.Load(coord).rgb
               : (viz_mode == 3u) ? (nr.xyz * 0.5 + 0.5)
               : (viz_mode == 4u) ? nr.www
               : hd.xxx;
    dst_diffuse[tid.xy] = float4(rgb, 1.0);
}
#else
float3 decode_oct_world_normal(float3 gba) {
    uint3 b = uint3(gba * 255.0 + 0.5);
    uint packed = b.x | (b.y << 8u) | (b.z << 16u);
    float ox = float(packed & 0xFFFu) * (2.0 / 4095.0) - 1.0;
    float oy = float((packed >> 12u) & 0xFFFu) * (2.0 / 4095.0) - 1.0;
    float oz = 1.0 - abs(ox) - abs(oy);
    float fold = saturate(-oz);
    float3 vec = float3(ox + (ox >= 0.0 ? -fold : fold), oy + (oy >= 0.0 ? -fold : fold), oz);
    return vec * rsqrt(max(dot(vec, vec), 1e-12));
}

float3 env_brdf_specular_albedo(float3 f0, float rough, float ndotv) {
    const float4 k0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 k1 = float4( 1.0,  0.0425,  1.04, -0.04);
    float4 r = rough * k0 + k1;
    float a004 = min(r.x * r.x, exp2(-9.28 * ndotv)) * r.x + r.y;
    float2 term = float2(-1.04, 1.04) * a004 + r.zw;
    return saturate(f0 * term.x + term.y * saturate(f0.g * 50.0));
}

[numthreads(8, 8, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    int3 coord = int3(tid.xy, 0);
    float3 diffuse = src_rt0.Load(coord).rgb;
    if ((unpack_flags & 1u) != 0u) {
        diffuse = diffuse * (diffuse * (diffuse * 0.305306011 + 0.682171111) + 0.012522878);
    }
    float4 rt1 = src_rt1.Load(coord);
    float3 rt2 = src_rt2.Load(coord).rgb;
    float3 sq = rt2 * rt2;
    float3 f0 = sq * (2.0 - sq);
    float3 world_n = decode_oct_world_normal(rt1.gba);
    float rough = saturate(1.0 - rt1.r);

    float2 ndc = (float2(tid.xy) + 0.5) * inv_render * float2(2.0, -2.0) + float2(-1.0, 1.0);
    float3 view_ray = normalize(cam_right * (ndc.x * half_fov_tan_x) + cam_up * (ndc.y * half_fov_tan_y) - cam_back);
    float ndotv = saturate(dot(world_n, -view_ray));
    float3 spec = env_brdf_specular_albedo(f0, rough, ndotv);

    float hit_d = 0.0;
    if ((unpack_flags & 2u) != 0u) {
        uint2 hc = min(uint2((float2(tid.xy) + 0.5) * hit_scale), hit_max);
        float raw_t = src_hit_dist.Load(int3(int2(hc), 0)).x;
        if (isfinite(raw_t) && raw_t > 0.0) {
            hit_d = min(raw_t, 65504.0);
        }
    }

    // Cleared sky pixels carry zero across all three targets; emit neutral RR sky guides.
    if (!any(diffuse) && !any(rt1) && !any(rt2)) {
        diffuse = 0.5;
        spec = 0.0;
        world_n = 0.0;
        rough = 0.0;
        hit_d = 0.0;
    }
    dst_diffuse[tid.xy]       = float4(diffuse, 1.0);
    dst_specular[tid.xy]      = float4(spec, 1.0);
    dst_norm_rgh[tid.xy]      = float4(world_n, rough);
    dst_rough[tid.xy]         = rough;
    dst_spec_hit_dist[tid.xy] = hit_d;
}
#endif
"#;

const TARGET_FORMATS: [dxgi::DXGI_FORMAT; UAV_SLOTS as usize] = [
    dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
    dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
    dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT,
    dxgi::DXGI_FORMAT_R16_FLOAT,
    dxgi::DXGI_FORMAT_R16_FLOAT,
];

struct GuideSurfaces {
    dims: [u32; 2],
    resources: [d3d12::ID3D12Resource; UAV_SLOTS as usize],
}

// SAFETY: D3D12 resources are thread-safe COM objects.
unsafe impl Send for GuideSurfaces {}
unsafe impl Sync for GuideSurfaces {}

const PSO_UNPACK: usize = 0;
const PSO_VIZ: usize = 1;

struct ExtractorContext {
    heap: d3d12::ID3D12DescriptorHeap,
    cpu_base: usize,
    gpu_base: u64,
    desc_stride: u32,
    ring_cursor: atomic::AtomicU32,
    root_sig: d3d12::ID3D12RootSignature,
    psos: [OnceLock<Option<d3d12::ID3D12PipelineState>>; 2],
    surfaces: Mutex<Option<Arc<GuideSurfaces>>>,
}

// SAFETY: D3D12 COM objects and atomic/mutex-guarded state are thread-safe.
unsafe impl Send for ExtractorContext {}
unsafe impl Sync for ExtractorContext {}

static EXTRACTOR: OnceLock<Option<ExtractorContext>> = OnceLock::new();

fn acquire_extractor(device: &d3d12::ID3D12Device) -> Option<&'static ExtractorContext> {
    EXTRACTOR
        .get_or_init(|| {
            ExtractorContext::create(device)
                .map_err(|err| {
                    mark_unavailable(format!("descriptor heap or root signature ({err})"))
                })
                .ok()
        })
        .as_ref()
}

fn supports_typed_uav_store(device: &d3d12::ID3D12Device, fmt: dxgi::DXGI_FORMAT) -> bool {
    let mut query = d3d12::D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: fmt,
        ..Default::default()
    };
    // SAFETY: valid format-support query struct.
    let status = unsafe {
        device.CheckFeatureSupport(
            d3d12::D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut query).cast(),
            std::mem::size_of_val(&query) as u32,
        )
    };
    status.is_ok()
        && (query.Support1.0 & d3d12::D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0) != 0
        && (query.Support2.0 & d3d12::D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0) != 0
}

impl ExtractorContext {
    fn create(device: &d3d12::ID3D12Device) -> windows::core::Result<Self> {
        let heap_ty = d3d12::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let table_ranges = [
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: SRV_SLOTS,
                BaseShaderRegister: 0u32,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: UAV_SLOTS,
                BaseShaderRegister: 0u32,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: SRV_SLOTS,
            },
        ];
        let root_params = [
            crate::host::root_constants(0, UNIFORM_DWORDS),
            d3d12::D3D12_ROOT_PARAMETER {
                ParameterType: d3d12::D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: d3d12::D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: d3d12::D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: table_ranges.len() as u32,
                        pDescriptorRanges: table_ranges.as_ptr(),
                    },
                },
                ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let sig_desc = d3d12::D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: root_params.len() as u32,
            pParameters: root_params.as_ptr(),
            NumStaticSamplers: 0u32,
            pStaticSamplers: std::ptr::null::<d3d12::D3D12_STATIC_SAMPLER_DESC>(),
            Flags: d3d12::D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: serialized blob and descriptor heap creation on valid device.
        unsafe {
            let mut sig_blob: Option<ID3DBlob> = None;
            d3d12::D3D12SerializeRootSignature(
                &sig_desc,
                d3d12::D3D_ROOT_SIGNATURE_VERSION_1,
                &mut sig_blob,
                None,
            )?;
            let sig_blob = sig_blob.ok_or_else(windows::core::Error::empty)?;
            let sig_bytes = std::slice::from_raw_parts(
                sig_blob.GetBufferPointer().cast::<u8>(),
                sig_blob.GetBufferSize(),
            );
            let root_sig: d3d12::ID3D12RootSignature = device.CreateRootSignature(0, sig_bytes)?;
            let heap_desc = d3d12::D3D12_DESCRIPTOR_HEAP_DESC {
                Type: heap_ty,
                NumDescriptors: SLOTS_PER_DISPATCH * RING_FRAMES,
                Flags: d3d12::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            let heap: d3d12::ID3D12DescriptorHeap = device.CreateDescriptorHeap(&heap_desc)?;
            let cpu_base = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let gpu_base = heap.GetGPUDescriptorHandleForHeapStart().ptr;
            let desc_stride = device.GetDescriptorHandleIncrementSize(heap_ty);
            Ok(ExtractorContext {
                heap,
                cpu_base,
                gpu_base,
                desc_stride,
                ring_cursor: atomic::AtomicU32::new(0),
                root_sig,
                psos: [OnceLock::new(), OnceLock::new()],
                surfaces: Mutex::new(None),
            })
        }
    }

    fn pso(
        &self,
        device: &d3d12::ID3D12Device,
        variant: usize,
    ) -> Option<&d3d12::ID3D12PipelineState> {
        self.psos[variant]
            .get_or_init(|| {
                let prefix = if variant == PSO_VIZ {
                    "#define VIZ_OVERLAY 1\n"
                } else {
                    ""
                };
                let src = format!("{prefix}{GUIDE_SHADER_HLSL}");
                let compiled = crate::host::compile(&src, s!("cs_main"), s!("cs_5_1"));
                let bytecode = match compiled {
                    Ok(b) => b,
                    Err(err) => {
                        mark_unavailable(format!("guide shader compile variant {variant} ({err})"));
                        return None;
                    }
                };
                // SAFETY: live root signature and shader bytecode slice during PSO creation.
                let pso_res = unsafe {
                    let desc = d3d12::D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&self.root_sig),
                        CS: d3d12::D3D12_SHADER_BYTECODE {
                            pShaderBytecode: bytecode.as_ptr().cast(),
                            BytecodeLength: bytecode.len(),
                        },
                        ..Default::default()
                    };
                    device.CreateComputePipelineState(&desc)
                };
                match pso_res {
                    Ok(p) => Some(p),
                    Err(err) => {
                        mark_unavailable(format!("guide PSO variant {variant} ({err})"));
                        None
                    }
                }
            })
            .as_ref()
    }

    fn acquire_surfaces(
        &self,
        device: &d3d12::ID3D12Device,
        dims: [u32; 2],
    ) -> Option<Arc<GuideSurfaces>> {
        let mut guard = self.surfaces.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(existing) = guard.as_ref().filter(|g| g.dims == dims) {
            return Some(Arc::clone(existing));
        }
        if let Some(bad_fmt) = TARGET_FORMATS
            .into_iter()
            .find(|&f| !supports_typed_uav_store(device, f))
        {
            mark_unavailable(format!(
                "format {} lacks typed UAV store support",
                bad_fmt.0
            ));
            return None;
        }
        let heap_props = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut built = Vec::with_capacity(TARGET_FORMATS.len());
        for fmt in TARGET_FORMATS {
            let desc = d3d12::D3D12_RESOURCE_DESC {
                Dimension: d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: u64::from(dims[0]),
                Height: dims[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: d3d12::D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: d3d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            };
            let mut tex_opt: Option<d3d12::ID3D12Resource> = None;
            // SAFETY: valid default-heap UAV texture allocation.
            let hr = unsafe {
                device.CreateCommittedResource(
                    &heap_props,
                    d3d12::D3D12_HEAP_FLAG_NONE,
                    &desc,
                    d3d12::D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut tex_opt,
                )
            };
            match (hr, tex_opt) {
                (Ok(()), Some(tex)) => {
                    crate::hostmem::committed(crate::hostmem::HostPool::Sharpen, &heap_props, &tex);
                    built.push(tex);
                }
                (err, _) => {
                    mark_unavailable(format!(
                        "guide surface {}x{} fmt={} ({err:?})",
                        dims[0], dims[1], fmt.0
                    ));
                    return None;
                }
            }
        }
        let resources: [d3d12::ID3D12Resource; UAV_SLOTS as usize] = built.try_into().ok()?;
        tracing::info!(
            width = dims[0],
            height = dims[1],
            "pegasus RR guide surfaces allocated (diffuse, specular, normal+roughness, roughness, specular_hit_distance)"
        );
        let fresh = Arc::new(GuideSurfaces { dims, resources });
        *guard = Some(Arc::clone(&fresh));
        Some(fresh)
    }

    fn alloc_ring_base(&self) -> u32 {
        (self.ring_cursor.fetch_add(1, Ordering::Relaxed) % RING_FRAMES) * SLOTS_PER_DISPATCH
    }

    fn cpu_handle(&self, slot: u32) -> d3d12::D3D12_CPU_DESCRIPTOR_HANDLE {
        d3d12::D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu_base + (slot * self.desc_stride) as usize,
        }
    }

    fn gpu_handle(&self, slot: u32) -> d3d12::D3D12_GPU_DESCRIPTOR_HANDLE {
        d3d12::D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu_base + u64::from(slot * self.desc_stride),
        }
    }
}

/// Extracted Ray Reconstruction guide handles and camera projection matrices.
pub(crate) struct Guides {
    pub(crate) diffuse: *mut c_void,
    pub(crate) specular: *mut c_void,
    pub(crate) normals: *mut c_void,
    pub(crate) roughness: *mut c_void,
    pub(crate) specular_hit_distance: Option<*mut c_void>,
    pub(crate) world_to_view: [f32; 16],
    pub(crate) view_to_clip: [f32; 16],
}

fn tex2d_srv(fmt: dxgi::DXGI_FORMAT) -> d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
    d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: fmt,
        ViewDimension: d3d12::D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: d3d12::D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: d3d12::D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                ..Default::default()
            },
        },
    }
}

fn tex2d_uav(fmt: dxgi::DXGI_FORMAT) -> d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC {
    d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: fmt,
        ViewDimension: d3d12::D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: d3d12::D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    }
}

/// Dispatches the G-buffer guide unpack compute pass into `cmd_list` ahead of RR evaluation.
pub(crate) use record_guide_pass as record;

pub(crate) fn record_guide_pass(
    cmd_list: &HostList,
    draw_state: &mut crate::draw::State,
    color_ptr: *mut c_void,
    render_dims: [u32; 2],
    clip_planes: [f32; 2],
    fov_rad: f32,
    reversed_z: bool,
) -> Option<Guides> {
    if DISABLED_REASON.get().is_some() {
        return None;
    }
    let Some(cam) = crate::dlssfg::view_matrices(clip_planes, fov_rad, reversed_z) else {
        if MISSING_CAMERA_COUNT.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!("pegasus RR: camera matrices unavailable; deferring frame to DLSS SR");
        }
        return None;
    };
    // SAFETY: borrowed host D3D12 color texture alive for the duration of this call.
    let color_res = unsafe { d3d12::ID3D12Resource::from_raw_borrowed(&color_ptr) }?;
    // SAFETY: live D3D12 resource.
    let color_desc = unsafe { color_res.GetDesc() };
    let tex_dims = [color_desc.Width as u32, color_desc.Height];

    let Some(gb) = find_fresh_gbuffer(tex_dims)
        .filter(|_| render_dims[0] <= tex_dims[0] && render_dims[1] <= tex_dims[1])
    else {
        if MISSING_GBUFFER_COUNT.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(
                width = tex_dims[0],
                height = tex_dims[1],
                "pegasus RR: no matching G-buffer captured recently; deferring frame to DLSS SR"
            );
        }
        return None;
    };

    let host = crate::host::host()?;
    let ctx = acquire_extractor(&host.device)?;
    let pso = ctx.pso(&host.device, PSO_UNPACK)?;
    let guides = ctx.acquire_surfaces(&host.device, tex_dims)?;

    let rt0_view_fmt = match (gb.formats[0], gb.albedo_is_srgb) {
        (dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS, true) => dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        (dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS, false) => dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
        (concrete, _) => concrete,
    };
    let linear_fmt = |f: dxgi::DXGI_FORMAT| {
        if f == dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS {
            dxgi::DXGI_FORMAT_R8G8B8A8_UNORM
        } else {
            f
        }
    };
    let srv_formats = [
        rt0_view_fmt,
        linear_fmt(gb.formats[1]),
        linear_fmt(gb.formats[2]),
    ];

    let hit_dist = find_fresh_hit_distance();
    let has_hit_dist = hit_dist.is_some();
    let (hit_dist_scale, hit_dist_max) = match hit_dist.as_ref() {
        Some(hd) => (
            [
                hd.dims[0] as f32 / render_dims[0].max(1) as f32,
                hd.dims[1] as f32 / render_dims[1].max(1) as f32,
            ],
            [hd.dims[0].saturating_sub(1), hd.dims[1].saturating_sub(1)],
        ),
        None => ([1.0, 1.0], [0, 0]),
    };

    let mut unpack_flags =
        u32::from(gb.albedo_is_srgb && rt0_view_fmt != dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
    if has_hit_dist {
        unpack_flags |= 2u32;
    }

    let uniforms = UnpackUniforms {
        cam_right: cam.axes[0],
        half_fov_tan_x: cam.tangents[0],
        cam_up: cam.axes[1],
        half_fov_tan_y: cam.tangents[1],
        cam_back: cam.axes[2],
        unpack_flags,
        inv_render_dims: [
            1.0 / render_dims[0].max(1) as f32,
            1.0 / render_dims[1].max(1) as f32,
        ],
        viz_uv_scale: [1.0, 1.0],
        hit_dist_scale,
        hit_dist_max,
        viz_channel: 0,
        pad: [0; 3],
    };

    const STATE_NON_PS_SRV: u32 = 0x40;
    for (guest_ptr, copy) in &gb.surfaces {
        cmd_list.uses(*guest_ptr as crate::object::This, copy, STATE_NON_PS_SRV);
    }
    if let Some(hd) = hit_dist.as_ref() {
        cmd_list.uses(
            hd.guest_ptr as crate::object::This,
            &hd.surface,
            STATE_NON_PS_SRV,
        );
    }

    let pairs: Vec<[crate::barriers::TextureBarrier; 2]> = guides
        .resources
        .iter()
        .map(|res| {
            crate::barriers::around(
                res,
                SUBRESOURCE_ZERO,
                LAYOUT_COMMON,
                ACCESS_UNORDERED_ACCESS,
            )
        })
        .collect();
    let pre_barriers: Vec<crate::barriers::TextureBarrier> =
        pairs.iter().map(|pair| pair[0]).collect();
    let post_barriers: Vec<crate::barriers::TextureBarrier> =
        pairs.iter().map(|pair| pair[1]).collect();

    crate::cardzones::own(
        cmd_list,
        "layer: Ray Reconstruction's guides from the G-buffer",
    );
    #[cfg(feature = "diagnostics")]
    cmd_list
        .note_op(|| String::from("pegasus RR guide unpack (diffuse/specular/normal/roughness)"));

    let base_slot = ctx.alloc_ring_base();
    let raw_list = cmd_list.d3d_list();
    // SAFETY: open command list, live descriptors, and tracked textures kept alive below.
    unsafe {
        for (idx, ((_, copy), fmt)) in gb.surfaces.iter().zip(srv_formats).enumerate() {
            let dst = ctx.cpu_handle(base_slot + idx as u32);
            host.device
                .CreateShaderResourceView(&copy.texture, Some(&tex2d_srv(fmt)), dst);
            crate::shows::wrote(dst, Some(&copy.texture), "pegasus RR gbuffer SRV");
        }
        let (hd_tex, hd_fmt) = match hit_dist.as_ref() {
            Some(hd) => (&hd.surface.texture, hd.srv_format),
            None => (&gb.surfaces[0].1.texture, srv_formats[0]),
        };
        let hd_dst = ctx.cpu_handle(base_slot + 3);
        host.device
            .CreateShaderResourceView(hd_tex, Some(&tex2d_srv(hd_fmt)), hd_dst);
        crate::shows::wrote(hd_dst, Some(hd_tex), "pegasus RR specular hit-distance SRV");
        for (idx, (tex, fmt)) in guides.resources.iter().zip(TARGET_FORMATS).enumerate() {
            let dst = ctx.cpu_handle(base_slot + SRV_SLOTS + idx as u32);
            host.device.CreateUnorderedAccessView(
                tex,
                None::<&d3d12::ID3D12Resource>,
                Some(&tex2d_uav(fmt)),
                dst,
            );
            crate::shows::wrote(dst, Some(tex), "pegasus RR guide UAV");
        }
        crate::barriers::record_textures(raw_list, &pre_barriers);
        raw_list.SetDescriptorHeaps(&[Some(ctx.heap.clone())]);
        raw_list.SetComputeRootSignature(&ctx.root_sig);
        raw_list.SetPipelineState(pso);
        raw_list.SetComputeRoot32BitConstants(0, UNIFORM_DWORDS, (&raw const uniforms).cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, ctx.gpu_handle(base_slot));
        raw_list.Dispatch(
            render_dims[0].div_ceil(GROUP_EDGE),
            render_dims[1].div_ceil(GROUP_EDGE),
            1,
        );
        crate::barriers::record_textures(raw_list, &post_barriers);
    }

    if crate::diag_snapshot::is_recording() {
        crate::diag_snapshot::targets::capture_rr_guides(
            cmd_list,
            &guides.resources[0],
            &guides.resources[1],
            &guides.resources[2],
            hit_dist.is_some().then_some(&guides.resources[4]),
        );
    }

    for tex in &guides.resources {
        cmd_list.keep(tex);
    }
    for (_, copy) in &gb.surfaces {
        cmd_list.hold(Box::new(Arc::clone(copy)));
    }
    if let Some(hd) = hit_dist.as_ref() {
        cmd_list.hold(Box::new(Arc::clone(&hd.surface)));
        if HIT_DIST_BOUND_COUNT.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::info!(
                hit_w = hd.dims[0],
                hit_h = hd.dims[1],
                hit_fmt = hd.srv_format.0,
                render_w = render_dims[0],
                render_h = render_dims[1],
                "pegasus RR bound world-space SpecularHitDistance guide (DLSSD.SpecularHitDistance)"
            );
        }
    }
    draw_state.after_foreign(cmd_list);

    if GUIDE_PASS_COUNT.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!(
            render_w = render_dims[0],
            render_h = render_dims[1],
            gbuf_w = tex_dims[0],
            gbuf_h = tex_dims[1],
            formats = format_args!(
                "{} {} {}",
                gb.formats[0].0, gb.formats[1].0, gb.formats[2].0
            ),
            albedo_srgb = gb.albedo_is_srgb,
            has_specular_hit_distance = has_hit_dist,
            "pegasus RR first guide unpack pass recorded"
        );
    }

    Some(Guides {
        diffuse: guides.resources[0].as_raw(),
        specular: guides.resources[1].as_raw(),
        normals: guides.resources[2].as_raw(),
        roughness: guides.resources[3].as_raw(),
        specular_hit_distance: has_hit_dist.then(|| guides.resources[4].as_raw()),
        world_to_view: cam.world_to_view,
        view_to_clip: cam.view_to_clip,
    })
}

fn active_viz_channel() -> u32 {
    enum VizPolicy {
        Fixed(u32),
        Rotating(std::time::Instant, f32),
    }
    static POLICY: OnceLock<VizPolicy> = OnceLock::new();
    let policy = POLICY.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_RR_SHOW").unwrap_or_default();
        match raw.trim() {
            "albedo" | "1" => VizPolicy::Fixed(1),
            "specular" | "2" => VizPolicy::Fixed(2),
            "normal" | "3" => VizPolicy::Fixed(3),
            "roughness" | "4" => VizPolicy::Fixed(4),
            "hitdist" | "5" => VizPolicy::Fixed(5),
            s if s == "cycle" || s.starts_with("cycle:") => {
                let period = s
                    .strip_prefix("cycle:")
                    .and_then(|num| num.trim().parse::<f32>().ok())
                    .filter(|secs| *secs >= 0.5)
                    .unwrap_or(4.0);
                VizPolicy::Rotating(std::time::Instant::now(), period)
            }
            _ => VizPolicy::Fixed(0),
        }
    });
    match policy {
        VizPolicy::Fixed(ch) => *ch,
        VizPolicy::Rotating(start, step_secs) => {
            static PREV_CH: atomic::AtomicU32 = atomic::AtomicU32::new(u32::MAX);
            let ch = (start.elapsed().as_secs_f32() / step_secs) as u32 % 5;
            if PREV_CH.swap(ch, Ordering::Relaxed) != ch {
                let labels = [
                    "final",
                    "diffuse_albedo",
                    "specular_albedo",
                    "world_normal",
                    "roughness",
                ];
                tracing::info!(
                    frame = crate::frame::frame_index(),
                    channel = labels[ch as usize],
                    "pegasus RR guide viewer channel"
                );
            }
            ch
        }
    }
}

/// Optionally overwrites the upscaled output with a debug RR guide channel (`PEGASUS_RR_SHOW`).
pub(crate) fn show(
    cmd_list: &HostList,
    draw_state: &mut crate::draw::State,
    output_ptr: *mut c_void,
    render_dims: [u32; 2],
    output_dims: [u32; 2],
) {
    let channel = active_viz_channel();
    if channel == 0 || DISABLED_REASON.get().is_some() {
        return;
    }
    // SAFETY: borrowed host output texture valid for duration of this call.
    let Some(out_tex) = (unsafe { d3d12::ID3D12Resource::from_raw_borrowed(&output_ptr) }) else {
        return;
    };
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(ctx) = acquire_extractor(&host.device) else {
        return;
    };
    let Some(pso) = ctx.pso(&host.device, PSO_VIZ) else {
        return;
    };
    let Some(guides) = ctx
        .surfaces
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
    else {
        return;
    };

    // SAFETY: live D3D12 output texture.
    let out_desc = unsafe { out_tex.GetDesc() };
    let uniforms = UnpackUniforms {
        cam_right: [0.0; 3],
        half_fov_tan_x: 0.0,
        cam_up: [0.0; 3],
        half_fov_tan_y: 0.0,
        cam_back: [0.0; 3],
        unpack_flags: 0,
        inv_render_dims: [0.0; 2],
        viz_uv_scale: [
            render_dims[0] as f32 / output_dims[0].max(1) as f32,
            render_dims[1] as f32 / output_dims[1].max(1) as f32,
        ],
        hit_dist_scale: [1.0, 1.0],
        hit_dist_max: [0, 0],
        viz_channel: channel,
        pad: [0; 3],
    };

    let base_slot = ctx.alloc_ring_base();
    crate::cardzones::own(
        cmd_list,
        "layer: a Ray Reconstruction guide drawn over the picture",
    );
    let raw_list = cmd_list.d3d_list();
    // SAFETY: open list, live output in UAV layout, and extracted guide SRVs.
    unsafe {
        let viz_srvs = [
            (&guides.resources[0], TARGET_FORMATS[0]),
            (&guides.resources[1], TARGET_FORMATS[1]),
            (&guides.resources[2], TARGET_FORMATS[2]),
            (&guides.resources[4], TARGET_FORMATS[4]),
        ];
        for (idx, (tex, fmt)) in viz_srvs.into_iter().enumerate() {
            let dst = ctx.cpu_handle(base_slot + idx as u32);
            host.device
                .CreateShaderResourceView(tex, Some(&tex2d_srv(fmt)), dst);
            crate::shows::wrote(dst, Some(tex), "pegasus RR viz SRV");
        }
        for idx in SRV_SLOTS..SLOTS_PER_DISPATCH {
            let dst = ctx.cpu_handle(base_slot + idx);
            host.device.CreateUnorderedAccessView(
                out_tex,
                None::<&d3d12::ID3D12Resource>,
                Some(&tex2d_uav(out_desc.Format)),
                dst,
            );
            crate::shows::wrote(dst, Some(out_tex), "pegasus RR viz UAV");
        }
        raw_list.SetDescriptorHeaps(&[Some(ctx.heap.clone())]);
        raw_list.SetComputeRootSignature(&ctx.root_sig);
        raw_list.SetPipelineState(pso);
        raw_list.SetComputeRoot32BitConstants(0, UNIFORM_DWORDS, (&raw const uniforms).cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, ctx.gpu_handle(base_slot));
        raw_list.Dispatch(
            output_dims[0].div_ceil(GROUP_EDGE),
            output_dims[1].div_ceil(GROUP_EDGE),
            1,
        );
    }

    for tex in &guides.resources {
        cmd_list.keep(tex);
    }
    draw_state.after_foreign(cmd_list);
}

/// Returns total Ray Reconstruction guide unpack passes recorded so far.
pub fn passes() -> u64 {
    GUIDE_PASS_COUNT.load(Ordering::Relaxed)
}

/// Returns total Ray Reconstruction frames where `DLSSD.SpecularHitDistance` was bound.
pub fn hit_distance_passes() -> u64 {
    HIT_DIST_BOUND_COUNT.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raytrace_vbuffer_hit_distance_offsets_and_formats_match_verified_shaders() {
        for hash in [
            "6d7fe7745ab9c6d8",
            "41d9434155880e8a",
            "08e50a381bf0a55d",
            "8e5d070d8d4793ea",
        ] {
            assert_eq!(raytrace_vbuffer_hit_dist_offset(hash), Some(576));
        }
        for hash in ["0fa0a1fcb90a8d21", "381ef16494cc782d"] {
            assert_eq!(raytrace_vbuffer_hit_dist_offset(hash), Some(544));
        }
        assert_eq!(raytrace_vbuffer_hit_dist_offset("b1eb5db361c10621"), None);

        assert_eq!(
            hit_dist_srv_format(dxgi::DXGI_FORMAT_R16_FLOAT),
            Some(dxgi::DXGI_FORMAT_R16_FLOAT)
        );
        assert_eq!(
            hit_dist_srv_format(dxgi::DXGI_FORMAT_R16_TYPELESS),
            Some(dxgi::DXGI_FORMAT_R16_FLOAT)
        );
        assert_eq!(
            hit_dist_srv_format(dxgi::DXGI_FORMAT_R32_TYPELESS),
            Some(dxgi::DXGI_FORMAT_R32_FLOAT)
        );
        assert_eq!(hit_dist_srv_format(dxgi::DXGI_FORMAT_R8_UINT), None);
        assert_eq!(TARGET_FORMATS[4], dxgi::DXGI_FORMAT_R16_FLOAT);
        assert_eq!(UNIFORM_DWORDS, 24);
    }
}
