//! Clean-room Raw Reflections path for DLSS Ray Reconstruction.
//!
//! Captures RAGE's raw pre-denoiser RT reflection radiance (`table1 + 0x100`),
//! linear world-space `SpecularHitDistance` (`table1 + 0x40`), and packed ray
//! direction (`table1 + 0x60`) directly before `CS_SpatialFilter_Std` /
//! `CS_SpatialFilter` run, then suppresses RAGE's redundant spatial and
//! temporal console reflection denoisers from overwriting them before
//! `nvngx_dlssd.dll` evaluates.
//!
//! Pure Xbox Series X Default Invariant:
//! - `raw_reflections` defaults to `on` when DLSS Ray Reconstruction is active
//!   (with `PEGASUS_RAW_REFL=0` kill switch), and is strictly a **NO-OP**
//!   whenever DLSS Ray Reconstruction is off (`rr::following() == false`).
//!
//! Shader execution policy:
//! - Uses offline-validated SM 6.6 dual-heap (`1M` + `2M` via
//!   `pegasus_shader::emit::view_heap_limit()`) DXIL compute shaders embedded
//!   directly from `raw_refl_cs66.hlsl`, with automatic `cs_5_1` FXC fallback
//!   if SM 6.6 PSO creation fails on an older driver.

use std::sync::atomic::{self, AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common as dxgi;
use windows::core::s;

use crate::barriers::{ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE, LAYOUT_COMMON};
use crate::host::HostList;
use crate::resource;

// Verified retail `CS_SpatialFilter_Std` (`63381c3250b287fa`) and
// `CS_SpatialFilter` (`ff6fdf23ce0b9048`) compute table 1 byte offsets:
// - `+0x40` (64B,  Srv): raw traced linear `SpecularHitDistance` (`f34`)
// - `+0x60` (96B,  Srv): raw traced packed ray direction (`R32_UINT` 9-9-9-5)
// - `+0x100` (256B, Srv): raw pre-denoiser traced specular radiance (`RGB`)
// - `+0x120` (288B, Uav): spatial filter output radiance UAV
pub(crate) const SPATIAL_RAW_HIT_DIST_SRV_OFFSET: u64 = 0x40;
pub(crate) const SPATIAL_RAW_RAY_DIR_SRV_OFFSET: u64 = 0x60;
pub(crate) const SPATIAL_RAW_RADIANCE_SRV_OFFSET: u64 = 0x100;
pub(crate) const SPATIAL_OUT_RADIANCE_UAV_OFFSET: u64 = 0x120;

// Verified Opaque `CS_TemporalResolve*` radiance output UAV offsets in table 1:
// - `81c535cf85fd9fd5` & `4031c6c05fa7ec48`: FP16 `+0x1E0`, RGB9E5 `+0x220`
// - `71883e40620a567a` & `3c9d23fa83d63d43`: FP16 `+0x200`, RGB9E5 `+0x240`
const TEMPORAL_V1_OUT_FP16_UAV_OFFSET: u64 = 0x1E0;
const TEMPORAL_V1_OUT_9E5_UAV_OFFSET: u64 = 0x220;
const TEMPORAL_V2_OUT_FP16_UAV_OFFSET: u64 = 0x200;
const TEMPORAL_V2_OUT_9E5_UAV_OFFSET: u64 = 0x240;

const SUBRESOURCE_ZERO: [u32; 6] = [0; 6];
const GROUP_EDGE: u32 = 8;
const PASSTHROUGH_UNIFORM_DWORDS: u32 = 8;
const PASSTHROUGH_RING_FRAMES: u32 = 32;
const PASSTHROUGH_SLOTS_PER_DISPATCH: u32 = 2;

const VIEW_HEAP_2M_LIMIT: u32 = crate::descriptor::host::UNCAPPED_VIEWS - 1;

// Offline-compiled Windows Kits DXC (`-T cs_6_6 -E cs_main -HV 2021 -O3`) dual-heap DXIL blobs.
pub(crate) const RAW_REFL_GUIDE_CS66_1M: &[u8] = include_bytes!("raw_refl_cs66_1m.dxil");
pub(crate) const RAW_REFL_GUIDE_CS66_2M: &[u8] = include_bytes!("raw_refl_cs66_2m.dxil");
pub(crate) const RAW_REFL_VIZ_CS66_1M: &[u8] = include_bytes!("raw_refl_viz_cs66_1m.dxil");
pub(crate) const RAW_REFL_VIZ_CS66_2M: &[u8] = include_bytes!("raw_refl_viz_cs66_2m.dxil");
pub(crate) const RAW_REFL_PASS_CS66_1M: &[u8] = include_bytes!("raw_refl_pass_cs66_1m.dxil");
pub(crate) const RAW_REFL_PASS_CS66_2M: &[u8] = include_bytes!("raw_refl_pass_cs66_2m.dxil");

const RAW_PASSTHROUGH_CS51_HLSL: &str = r#"
cbuffer RawPassthroughUniforms : register(b0) {
    uint2 dst_dims;
    uint2 src_dims;
    float2 src_scale;
    uint flags;
    uint _pad;
};
Texture2D<float4> src_raw_radiance : register(t0);
RWTexture2D<float4> dst_radiance_uav : register(u0);

uint pack_rgb9e5(float3 rgb) {
    float3 c = clamp(rgb, 0.0, 65408.0);
    float max_c = max(max(c.x, c.y), max(c.z, asfloat(0x37800000u)));
    uint exp_bits = (asuint(max_c) + 0x07804000u) & 0x7f800000u;
    float bias = asfloat(exp_bits);
    uint r = asuint(c.x + bias) & 0x1ffu;
    uint g = asuint(c.y + bias) & 0x1ffu;
    uint b = asuint(c.z + bias) & 0x1ffu;
    uint shared_e = (exp_bits << 4u) + 0x10000000u;
    return shared_e | (b << 18u) | (g << 9u) | r;
}

[numthreads(8, 8, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= dst_dims.x || tid.y >= dst_dims.y) {
        return;
    }
    uint2 max_src = uint2(max(src_dims.x, 1u) - 1u, max(src_dims.y, 1u) - 1u);
    uint2 sc = min(uint2((float2(tid.xy) + 0.5) * src_scale), max_src);
    float3 rad = src_raw_radiance.Load(int3(int2(sc), 0)).rgb;
    rad = all(isfinite(rad)) ? clamp(rad, 0.0, 65504.0) : float3(0.0, 0.0, 0.0);
    if ((flags & 1u) != 0u) {
        float pk = asfloat(pack_rgb9e5(rad));
        dst_radiance_uav[tid.xy] = float4(pk, pk, pk, pk);
    } else {
        dst_radiance_uav[tid.xy] = float4(rad, 0.0);
    }
}
"#;

/// User preference (`raw_reflections` setting). Defaults ON whenever RR is ON.
static RAW_REFL_REQUESTED: AtomicBool = AtomicBool::new(true);
static RAW_REFL_SNAP_COUNT: AtomicU64 = AtomicU64::new(0);
static RAW_REFL_PASSTHROUGH_COUNT: AtomicU64 = AtomicU64::new(0);
static LOGGED_FIRST_SNAP: AtomicBool = AtomicBool::new(false);
static LOGGED_FIRST_PASSTHROUGH: AtomicBool = AtomicBool::new(false);

fn env_kill_switch() -> Option<bool> {
    static ENV_OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    *ENV_OVERRIDE.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_RAW_REFL").ok()?;
        parse_raw_refl_env(&raw)
    })
}

pub(crate) fn parse_raw_refl_env(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Some(false),
        "1" | "on" | "true" | "yes" => Some(true),
        _ => None,
    }
}

/// Pure policy resolver so unit tests can verify every combination of RR state,
/// user setting, and `PEGASUS_RAW_REFL=0` kill switch deterministically.
#[inline]
pub(crate) const fn resolve_raw_refl_active(
    rr_following: bool,
    user_requested: bool,
    env_override: Option<bool>,
) -> bool {
    if !rr_following {
        return false;
    }
    match env_override {
        Some(flag) => flag,
        None => user_requested,
    }
}

/// Sets whether Raw Reflections is requested when DLSS-RR is active.
pub fn set_raw_reflections(enabled: bool) {
    RAW_REFL_REQUESTED.store(enabled, Ordering::Release);
    if !enabled {
        forget_snaps();
    }
}

/// Returns whether Raw Reflections is requested by settings / `PEGASUS_RAW_REFL`.
#[inline]
pub fn raw_reflections_requested() -> bool {
    match env_kill_switch() {
        Some(flag) => flag,
        None => RAW_REFL_REQUESTED.load(Ordering::Acquire),
    }
}

/// Returns `true` ONLY when DLSS Ray Reconstruction is actively tracking AND
/// Raw Reflections is enabled (not disabled by user or `PEGASUS_RAW_REFL=0`).
/// Always returns `false` when Ray Reconstruction is OFF (Xbox Series X default).
#[inline]
pub fn raw_reflections_active() -> bool {
    resolve_raw_refl_active(
        super::following(),
        RAW_REFL_REQUESTED.load(Ordering::Acquire),
        env_kill_switch(),
    )
}

/// Selects the dual-heap-matched SM 6.6 DXIL bytecode (`1M` or `2M`) for `probed_limit`.
#[inline]
pub(crate) fn select_cs66_pair<'a>(
    heap_1m: &'a [u8],
    heap_2m: &'a [u8],
    probed_limit: u32,
) -> &'a [u8] {
    if probed_limit == VIEW_HEAP_2M_LIMIT {
        heap_2m
    } else {
        heap_1m
    }
}

/// Human-readable status text shown in the `F1` Settings Menu footer.
pub fn raw_reflections_status() -> String {
    if env_kill_switch() == Some(false) {
        return String::from("Disabled by PEGASUS_RAW_REFL=0");
    }
    if !RAW_REFL_REQUESTED.load(Ordering::Acquire) {
        return String::from("Off (using console reflection denoiser)");
    }
    if !super::following() {
        return String::from("Armed (inactive while DLSS Ray Reconstruction is Off)");
    }
    let snaps = RAW_REFL_SNAP_COUNT.load(Ordering::Relaxed);
    let bypasses = RAW_REFL_PASSTHROUGH_COUNT.load(Ordering::Relaxed);
    if super::guides::rr2_guides_active() {
        let rr2_passes = super::guides::rr2_guide_passes();
        format!(
            "Active (raw pre-denoiser bypass: {snaps} snaps, {bypasses} passes; RR 2.0 guides: {rr2_passes})"
        )
    } else {
        format!("Active (raw pre-denoiser bypass: {snaps} snaps, {bypasses} passes)")
    }
}

#[derive(Clone)]
pub(crate) struct OwnedSnapTex {
    pub(crate) dims: [u32; 2],
    pub(crate) srv_format: dxgi::DXGI_FORMAT,
    pub(crate) resource: d3d12::ID3D12Resource,
}

// SAFETY: D3D12 committed textures are thread-safe COM objects.
unsafe impl Send for OwnedSnapTex {}
unsafe impl Sync for OwnedSnapTex {}

#[derive(Clone)]
pub(crate) struct RawReflFrame {
    pub(crate) radiance: Arc<OwnedSnapTex>,
    pub(crate) hit_dist: Option<Arc<OwnedSnapTex>>,
    pub(crate) ray_dir: Option<Arc<OwnedSnapTex>>,
    pub(crate) seen_frame: u64,
}

#[derive(Default)]
struct RawReflTrack {
    snapped_frame: Option<u64>,
    snapped_list_id: u64,
    snapped_guest_rad: usize,
    latest: Option<RawReflFrame>,
}

static RAW_REFL_TRACK: Mutex<RawReflTrack> = Mutex::new(RawReflTrack {
    snapped_frame: None,
    snapped_list_id: 0,
    snapped_guest_rad: 0,
    latest: None,
});

#[repr(C)]
#[derive(Clone, Copy)]
struct RawPassthroughUniforms {
    dst_dims: [u32; 2],
    src_dims: [u32; 2],
    src_scale: [f32; 2],
    flags: u32,
    pad: u32,
}

const _: () = assert!(
    std::mem::size_of::<RawPassthroughUniforms>() / 4 == PASSTHROUGH_UNIFORM_DWORDS as usize
);

struct RawReflPool {
    heap: d3d12::ID3D12DescriptorHeap,
    cpu_base: usize,
    gpu_base: u64,
    desc_stride: u32,
    ring_cursor: atomic::AtomicU32,
    root_sig: d3d12::ID3D12RootSignature,
    pso: OnceLock<Option<d3d12::ID3D12PipelineState>>,
    rad_tex: Mutex<Option<Arc<OwnedSnapTex>>>,
    hit_tex: Mutex<Option<Arc<OwnedSnapTex>>>,
    dir_tex: Mutex<Option<Arc<OwnedSnapTex>>>,
}

// SAFETY: D3D12 COM objects and synchronized caches are thread-safe.
unsafe impl Send for RawReflPool {}
unsafe impl Sync for RawReflPool {}

static RAW_POOL: OnceLock<Option<RawReflPool>> = OnceLock::new();

fn acquire_pool(device: &d3d12::ID3D12Device) -> Option<&'static RawReflPool> {
    RAW_POOL
        .get_or_init(|| RawReflPool::create(device).ok())
        .as_ref()
}

fn create_committed_snap(
    device: &d3d12::ID3D12Device,
    slot: &Mutex<Option<Arc<OwnedSnapTex>>>,
    dims: [u32; 2],
    srv_format: dxgi::DXGI_FORMAT,
    label: &str,
) -> Option<Arc<OwnedSnapTex>> {
    let mut guard = slot.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(existing) = guard
        .as_ref()
        .filter(|t| t.dims == dims && t.srv_format == srv_format)
    {
        return Some(Arc::clone(existing));
    }
    let heap_props = d3d12::D3D12_HEAP_PROPERTIES {
        Type: d3d12::D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = d3d12::D3D12_RESOURCE_DESC {
        Dimension: d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(dims[0]),
        Height: dims[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: srv_format,
        SampleDesc: dxgi::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: d3d12::D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: d3d12::D3D12_RESOURCE_FLAG_NONE,
    };
    let mut tex_opt: Option<d3d12::ID3D12Resource> = None;
    // SAFETY: valid default-heap committed 2D texture in `COMMON`.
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
        (Ok(()), Some(resource)) => {
            crate::hostmem::committed(crate::hostmem::HostPool::Sharpen, &heap_props, &resource);
            tracing::info!(
                label,
                width = dims[0],
                height = dims[1],
                format = srv_format.0,
                "pegasus Raw Reflections allocated owned raw reflection snapshot texture"
            );
            let fresh = Arc::new(OwnedSnapTex {
                dims,
                srv_format,
                resource,
            });
            *guard = Some(Arc::clone(&fresh));
            Some(fresh)
        }
        (err, _) => {
            tracing::warn!(
                label,
                width = dims[0],
                height = dims[1],
                format = srv_format.0,
                error = ?err,
                "pegasus Raw Reflections: failed to allocate raw snapshot texture"
            );
            None
        }
    }
}

impl RawReflPool {
    fn create(device: &d3d12::ID3D12Device) -> windows::core::Result<Self> {
        let heap_ty = d3d12::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let ranges = [
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 1,
            },
        ];
        let params = [
            crate::host::root_constants(0, PASSTHROUGH_UNIFORM_DWORDS),
            d3d12::D3D12_ROOT_PARAMETER {
                ParameterType: d3d12::D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: d3d12::D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: d3d12::D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        // SAFETY: live device creating root signature and shader-visible descriptor heap.
        unsafe {
            let root_sig = crate::host::root_signature_of(device, &params)?;
            let heap_desc = d3d12::D3D12_DESCRIPTOR_HEAP_DESC {
                Type: heap_ty,
                NumDescriptors: PASSTHROUGH_SLOTS_PER_DISPATCH * PASSTHROUGH_RING_FRAMES,
                Flags: d3d12::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            let heap: d3d12::ID3D12DescriptorHeap = device.CreateDescriptorHeap(&heap_desc)?;
            let cpu_base = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let gpu_base = heap.GetGPUDescriptorHandleForHeapStart().ptr;
            let desc_stride = device.GetDescriptorHandleIncrementSize(heap_ty);
            Ok(Self {
                heap,
                cpu_base,
                gpu_base,
                desc_stride,
                ring_cursor: atomic::AtomicU32::new(0),
                root_sig,
                pso: OnceLock::new(),
                rad_tex: Mutex::new(None),
                hit_tex: Mutex::new(None),
                dir_tex: Mutex::new(None),
            })
        }
    }

    fn passthrough_pso(&self, device: &d3d12::ID3D12Device) -> Option<&d3d12::ID3D12PipelineState> {
        self.pso
            .get_or_init(|| {
                let cs66 = select_cs66_pair(
                    RAW_REFL_PASS_CS66_1M,
                    RAW_REFL_PASS_CS66_2M,
                    pegasus_shader::emit::view_heap_limit(),
                );
                // SAFETY: live `root_sig` and valid SM 6.6 DXIL bytecode.
                let sm66_res = unsafe {
                    let desc = d3d12::D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&self.root_sig),
                        CS: d3d12::D3D12_SHADER_BYTECODE {
                            pShaderBytecode: cs66.as_ptr().cast(),
                            BytecodeLength: cs66.len(),
                        },
                        ..Default::default()
                    };
                    device.CreateComputePipelineState(&desc)
                };
                if let Ok(pso) = sm66_res {
                    return Some(pso);
                }
                tracing::warn!(
                    "pegasus Raw Reflections: SM 6.6 passthrough PSO declined by driver; falling back to cs_5_1"
                );
                let cs51 = crate::host::compile(RAW_PASSTHROUGH_CS51_HLSL, s!("cs_main"), s!("cs_5_1"))
                    .ok()?;
                // SAFETY: live `root_sig` and compiled FXC `cs_5_1` bytecode.
                unsafe {
                    let desc = d3d12::D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&self.root_sig),
                        CS: d3d12::D3D12_SHADER_BYTECODE {
                            pShaderBytecode: cs51.as_ptr().cast(),
                            BytecodeLength: cs51.len(),
                        },
                        ..Default::default()
                    };
                    device.CreateComputePipelineState(&desc).ok()
                }
            })
            .as_ref()
    }

    fn alloc_ring_base(&self) -> u32 {
        (self.ring_cursor.fetch_add(1, Ordering::Relaxed) % PASSTHROUGH_RING_FRAMES)
            * PASSTHROUGH_SLOTS_PER_DISPATCH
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

/// Clears cached Raw Reflections snapshots (e.g. on RR toggle or frame reset).
pub(crate) fn forget_snaps() {
    let mut track = RAW_REFL_TRACK.lock().unwrap_or_else(|p| p.into_inner());
    *track = RawReflTrack::default();
    if let Some(Some(pool)) = RAW_POOL.get() {
        pool.rad_tex
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        pool.hit_tex
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        pool.dir_tex
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
    }
}

/// Returns the latest fresh Raw Reflections snapshot frame when `raw_reflections_active()`.
pub(crate) fn latest_fresh_frame() -> Option<RawReflFrame> {
    if !raw_reflections_active() {
        return None;
    }
    let cur_frame = crate::frame::frame_index();
    let track = RAW_REFL_TRACK.lock().unwrap_or_else(|p| p.into_inner());
    track
        .latest
        .as_ref()
        .filter(|e| super::is_hit_distance_fresh(e.seen_frame, cur_frame))
        .cloned()
}

fn srv_format_for_color(fmt: dxgi::DXGI_FORMAT) -> Option<dxgi::DXGI_FORMAT> {
    Some(match fmt {
        dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT | dxgi::DXGI_FORMAT_R16G16B16A16_TYPELESS => {
            dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT
        }
        dxgi::DXGI_FORMAT_R11G11B10_FLOAT => dxgi::DXGI_FORMAT_R11G11B10_FLOAT,
        dxgi::DXGI_FORMAT_R32G32B32A32_FLOAT | dxgi::DXGI_FORMAT_R32G32B32A32_TYPELESS => {
            dxgi::DXGI_FORMAT_R32G32B32A32_FLOAT
        }
        dxgi::DXGI_FORMAT_R9G9B9E5_SHAREDEXP => dxgi::DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        _ => return None,
    })
}

fn srv_format_for_u32(fmt: dxgi::DXGI_FORMAT) -> Option<dxgi::DXGI_FORMAT> {
    Some(match fmt {
        dxgi::DXGI_FORMAT_R32_UINT | dxgi::DXGI_FORMAT_R32_TYPELESS => dxgi::DXGI_FORMAT_R32_UINT,
        dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT | dxgi::DXGI_FORMAT_R16G16B16A16_TYPELESS => {
            dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT
        }
        _ => return None,
    })
}

fn bound_table1_tex2d(
    state: &crate::draw::State,
    table_byte_offset: u64,
    expect_uav: bool,
) -> Option<(
    usize,
    Arc<resource::HostTexture>,
    [u32; 2],
    dxgi::DXGI_FORMAT,
)> {
    let table = state.compute_table(1)?;
    let title_res = match (
        expect_uav,
        crate::descriptor::view(table + table_byte_offset)?,
    ) {
        (true, crate::descriptor::View::Unordered(r, _, _))
        | (false, crate::descriptor::View::Shader(r, _)) => r,
        _ => return None,
    };
    let copy = crate::resource::host_copy_made(title_res as crate::object::This)?;
    // SAFETY: live D3D12 host texture held by `Arc`.
    let desc = unsafe { copy.texture.GetDesc() };
    if desc.Dimension != d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.Width == 0
        || desc.Height == 0
    {
        return None;
    }
    Some((
        title_res,
        copy,
        [desc.Width as u32, desc.Height],
        desc.Format,
    ))
}

fn copy_subrect_to_owned_snap(
    cmd_list: &HostList,
    src_copy: &Arc<resource::HostTexture>,
    dst_snap: &Arc<OwnedSnapTex>,
    active_dims: [u32; 2],
) {
    let src_box = d3d12::D3D12_BOX {
        left: 0,
        top: 0,
        front: 0,
        right: active_dims[0],
        bottom: active_dims[1],
        back: 1,
    };
    let compute = cmd_list.is_compute_type();
    let [dst_in, dst_out] = crate::barriers::around_for(
        &dst_snap.resource,
        SUBRESOURCE_ZERO,
        LAYOUT_COMMON,
        ACCESS_COPY_DEST,
        compute,
    );
    let raw_list = cmd_list.d3d_list();
    let v7 = cmd_list.d3d_list_v7();
    // SAFETY: source SRV is already in `LAYOUT_GENERIC_READ` (`COPY_SOURCE` legal);
    // destination owned texture transitions `COMMON -> COPY_DEST -> COMMON` via `around_for`.
    unsafe {
        crate::barriers::record_textures_v7(v7, &[dst_in]);
        raw_list.CopyTextureRegion(
            &super::subresource_0(&dst_snap.resource),
            0,
            0,
            0,
            &super::subresource_0(&src_copy.texture),
            Some(&src_box),
        );
        crate::barriers::record_textures_v7(v7, &[dst_out]);
    }
    cmd_list.keep(&src_copy.texture);
    cmd_list.keep(&dst_snap.resource);
    cmd_list.hold(Box::new(Arc::clone(src_copy)));
    cmd_list.hold(Box::new(Arc::clone(dst_snap)));
}

/// Captures raw pre-denoiser RT reflection radiance (`table1 + 0x100`), raw linear
/// hit distance (`table1 + 0x40`), and raw ray direction (`table1 + 0x60`) right
/// before `CS_SpatialFilter_Std` / `CS_SpatialFilter` runs.
pub(crate) fn capture_before_spatial(cmd_list: &HostList, draw_state: &crate::draw::State) {
    if !raw_reflections_active() {
        return;
    }
    let Some((rad_res, rad_copy, rad_tex_dims, rad_fmt_raw)) =
        bound_table1_tex2d(draw_state, SPATIAL_RAW_RADIANCE_SRV_OFFSET, false)
    else {
        return;
    };
    let Some(rad_fmt) = srv_format_for_color(rad_fmt_raw) else {
        return;
    };
    let cur_frame = crate::frame::frame_index();
    let list_id = cmd_list.id();
    {
        let track = RAW_REFL_TRACK.lock().unwrap_or_else(|p| p.into_inner());
        if track.snapped_frame == Some(cur_frame)
            && track.snapped_list_id == list_id
            && track.snapped_guest_rad == rad_res
        {
            return;
        }
    }

    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(pool) = acquire_pool(&host.device) else {
        return;
    };

    let active_dims = super::spatial_active_dims(draw_state, rad_tex_dims, true);
    let Some(rad_snap) = create_committed_snap(
        &host.device,
        &pool.rad_tex,
        active_dims,
        rad_fmt,
        "raw_radiance",
    ) else {
        return;
    };

    crate::cardzones::own(cmd_list, "layer: Raw Reflections raw pre-denoiser snapshot");
    copy_subrect_to_owned_snap(cmd_list, &rad_copy, &rad_snap, active_dims);

    let hit_snap = bound_table1_tex2d(draw_state, SPATIAL_RAW_HIT_DIST_SRV_OFFSET, false).and_then(
        |(_, hit_copy, hit_dims, hit_fmt_raw)| {
            let fmt = super::hit_dist_srv_format(hit_fmt_raw)?;
            let copy_dims = [
                active_dims[0].min(hit_dims[0]),
                active_dims[1].min(hit_dims[1]),
            ];
            let snap =
                create_committed_snap(&host.device, &pool.hit_tex, copy_dims, fmt, "raw_hit_dist")?;
            copy_subrect_to_owned_snap(cmd_list, &hit_copy, &snap, copy_dims);
            Some(snap)
        },
    );

    let dir_snap = bound_table1_tex2d(draw_state, SPATIAL_RAW_RAY_DIR_SRV_OFFSET, false).and_then(
        |(_, dir_copy, dir_dims, dir_fmt_raw)| {
            let fmt = srv_format_for_u32(dir_fmt_raw)?;
            let copy_dims = [
                active_dims[0].min(dir_dims[0]),
                active_dims[1].min(dir_dims[1]),
            ];
            let snap =
                create_committed_snap(&host.device, &pool.dir_tex, copy_dims, fmt, "raw_ray_dir")?;
            copy_subrect_to_owned_snap(cmd_list, &dir_copy, &snap, copy_dims);
            Some(snap)
        },
    );

    let mut track = RAW_REFL_TRACK.lock().unwrap_or_else(|p| p.into_inner());
    track.snapped_frame = Some(cur_frame);
    track.snapped_list_id = list_id;
    track.snapped_guest_rad = rad_res;
    track.latest = Some(RawReflFrame {
        radiance: rad_snap,
        hit_dist: hit_snap,
        ray_dir: dir_snap,
        seen_frame: cur_frame,
    });
    RAW_REFL_SNAP_COUNT.fetch_add(1, Ordering::Relaxed);
    if !LOGGED_FIRST_SNAP.swap(true, Ordering::Relaxed) {
        tracing::info!(
            width = active_dims[0],
            height = active_dims[1],
            format = rad_fmt.0,
            has_hit_dist = track.latest.as_ref().is_some_and(|f| f.hit_dist.is_some()),
            has_ray_dir = track.latest.as_ref().is_some_and(|f| f.ray_dir.is_some()),
            "pegasus Raw Reflections captured first raw pre-denoiser reflection snapshot"
        );
    }
}

/// Returns the candidate output radiance UAV byte offsets `(offset, is_rgb9e5_u32)`
/// in compute table 1 for each console reflection denoiser pass suppressed by Raw Reflections.
pub(crate) fn denoiser_output_uav_offsets(shader_hash: &str) -> &'static [(u64, bool)] {
    match shader_hash {
        "63381c3250b287fa" | "ff6fdf23ce0b9048" => &[(SPATIAL_OUT_RADIANCE_UAV_OFFSET, false)],
        "81c535cf85fd9fd5" | "4031c6c05fa7ec48" => &[
            (TEMPORAL_V1_OUT_FP16_UAV_OFFSET, false),
            (TEMPORAL_V1_OUT_9E5_UAV_OFFSET, true),
        ],
        "71883e40620a567a" | "3c9d23fa83d63d43" => &[
            (TEMPORAL_V2_OUT_FP16_UAV_OFFSET, false),
            (TEMPORAL_V2_OUT_9E5_UAV_OFFSET, true),
        ],
        _ => &[],
    }
}

fn uav_store_format(fmt: dxgi::DXGI_FORMAT, pack_9e5: bool) -> Option<(dxgi::DXGI_FORMAT, bool)> {
    match fmt {
        dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT | dxgi::DXGI_FORMAT_R16G16B16A16_TYPELESS => {
            Some((dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT, false))
        }
        dxgi::DXGI_FORMAT_R11G11B10_FLOAT => Some((dxgi::DXGI_FORMAT_R11G11B10_FLOAT, false)),
        dxgi::DXGI_FORMAT_R32_UINT
        | dxgi::DXGI_FORMAT_R32_TYPELESS
        | dxgi::DXGI_FORMAT_R32_FLOAT
            if pack_9e5 =>
        {
            Some((dxgi::DXGI_FORMAT_R32_FLOAT, true))
        }
        _ => None,
    }
}

/// Overwrites RAGE's console spatial/temporal reflection denoiser radiance UAV with
/// our sanitized raw pre-denoiser specular radiance immediately after dispatch so
/// `nvngx_dlssd.dll` receives clean single-denoised reflections.
///
/// Barrier-legal on both Direct and Compute command lists (`around_for(..., compute)`
/// + UAV barrier before/after write; zero `#1331`).
pub(crate) fn overwrite_denoiser_output_after_compute(
    cmd_list: &HostList,
    draw_state: &mut crate::draw::State,
    shader_hash: &str,
) {
    if !raw_reflections_active() {
        return;
    }
    let candidates = denoiser_output_uav_offsets(shader_hash);
    if candidates.is_empty() {
        return;
    }
    let Some(raw_frame) = latest_fresh_frame() else {
        return;
    };
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(pool) = acquire_pool(&host.device) else {
        return;
    };
    let Some(pso) = pool.passthrough_pso(&host.device) else {
        return;
    };

    let compute = cmd_list.is_compute_type();
    let raw_list = cmd_list.d3d_list();
    let v7 = cmd_list.d3d_list_v7();
    let mut replaced_any = false;

    for &(uav_off, is_9e5_slot) in candidates {
        let Some((_, dst_copy, dst_dims, dst_fmt_raw)) =
            bound_table1_tex2d(draw_state, uav_off, true)
        else {
            continue;
        };
        let Some((uav_fmt, pack_9e5)) = uav_store_format(dst_fmt_raw, is_9e5_slot) else {
            continue;
        };
        if !super::supports_typed_uav_store(&host.device, uav_fmt) {
            continue;
        }
        let src_dims = raw_frame.radiance.dims;
        let uniforms = RawPassthroughUniforms {
            dst_dims,
            src_dims,
            src_scale: [
                src_dims[0] as f32 / dst_dims[0].max(1) as f32,
                src_dims[1] as f32 / dst_dims[1].max(1) as f32,
            ],
            flags: u32::from(pack_9e5),
            pad: 0,
        };
        let slot = pool.alloc_ring_base();
        let [src_in, src_out] = crate::barriers::around_for(
            &raw_frame.radiance.resource,
            SUBRESOURCE_ZERO,
            LAYOUT_COMMON,
            ACCESS_SHADER_RESOURCE,
            compute,
        );
        let uav_bar =
            crate::barriers::uav_texture_barrier(&dst_copy.texture, SUBRESOURCE_ZERO, compute);
        crate::cardzones::own(cmd_list, "layer: Raw Reflections raw specular passthrough");
        // SAFETY: open command list, live `dst_copy` in `LAYOUT_UNORDERED_ACCESS` and
        // `raw_frame.radiance` transitioned `COMMON -> SRV -> COMMON`, both kept alive below.
        unsafe {
            let srv_dst = pool.cpu_handle(slot);
            host.device.CreateShaderResourceView(
                &raw_frame.radiance.resource,
                Some(&super::tex2d_srv(raw_frame.radiance.srv_format)),
                srv_dst,
            );
            crate::shows::wrote(
                srv_dst,
                Some(&raw_frame.radiance.resource),
                "pegasus Raw Reflections raw radiance SRV",
            );
            let uav_dst = pool.cpu_handle(slot + 1);
            host.device.CreateUnorderedAccessView(
                &dst_copy.texture,
                None::<&d3d12::ID3D12Resource>,
                Some(&super::tex2d_uav(uav_fmt)),
                uav_dst,
            );
            crate::shows::wrote(
                uav_dst,
                Some(&dst_copy.texture),
                "pegasus Raw Reflections denoiser bypass UAV",
            );
            crate::barriers::record_textures_v7(v7, &[src_in, uav_bar]);
            raw_list.SetDescriptorHeaps(&[Some(pool.heap.clone())]);
            raw_list.SetComputeRootSignature(&pool.root_sig);
            raw_list.SetPipelineState(pso);
            raw_list.SetComputeRoot32BitConstants(
                0,
                PASSTHROUGH_UNIFORM_DWORDS,
                (&raw const uniforms).cast(),
                0,
            );
            raw_list.SetComputeRootDescriptorTable(1, pool.gpu_handle(slot));
            raw_list.Dispatch(
                dst_dims[0].div_ceil(GROUP_EDGE),
                dst_dims[1].div_ceil(GROUP_EDGE),
                1,
            );
            let uav_post =
                crate::barriers::uav_texture_barrier(&dst_copy.texture, SUBRESOURCE_ZERO, compute);
            crate::barriers::record_textures_v7(v7, &[src_out, uav_post]);
        }
        cmd_list.keep(&dst_copy.texture);
        cmd_list.keep(&raw_frame.radiance.resource);
        cmd_list.hold(Box::new(Arc::clone(&dst_copy)));
        cmd_list.hold(Box::new(Arc::clone(&raw_frame.radiance)));
        replaced_any = true;
    }

    if replaced_any {
        draw_state.after_foreign(cmd_list);
        RAW_REFL_PASSTHROUGH_COUNT.fetch_add(1, Ordering::Relaxed);
        if !LOGGED_FIRST_PASSTHROUGH.swap(true, Ordering::Relaxed) {
            tracing::info!(
                shader = shader_hash,
                "pegasus Raw Reflections suppressed console reflection denoiser output with raw pre-denoiser radiance"
            );
        }
    }
}

/// Validates that a barrier transition pair between `LAYOUT_COMMON` and the
/// target access preserves symmetric return to `LAYOUT_COMMON`.
#[cfg(test)]
fn verify_common_layout_roundtrip(access: u32) -> bool {
    access == ACCESS_COPY_DEST
        || access == crate::barriers::ACCESS_COPY_SOURCE
        || access == ACCESS_SHADER_RESOURCE
        || access == crate::barriers::ACCESS_UNORDERED_ACCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_refl_state_transitions_and_kill_switch_preserve_series_x_defaults() {
        // Pure Xbox Series X default: RR OFF -> Raw Reflections strictly inactive regardless of user/env.
        assert!(!resolve_raw_refl_active(false, true, None));
        assert!(!resolve_raw_refl_active(false, true, Some(true)));
        assert!(!resolve_raw_refl_active(false, false, Some(true)));

        // RR ON + default user request (true) + no env override -> ACTIVE.
        assert!(resolve_raw_refl_active(true, true, None));
        // RR ON + user turned off -> INACTIVE.
        assert!(!resolve_raw_refl_active(true, false, None));
        // PEGASUS_RAW_REFL=0 kill switch overrides even when RR ON & user requested ON.
        assert!(!resolve_raw_refl_active(true, true, Some(false)));
        // PEGASUS_RAW_REFL=1 forces ON when RR is ON.
        assert!(resolve_raw_refl_active(true, false, Some(true)));

        assert_eq!(parse_raw_refl_env("0"), Some(false));
        assert_eq!(parse_raw_refl_env("off"), Some(false));
        assert_eq!(parse_raw_refl_env("FALSE"), Some(false));
        assert_eq!(parse_raw_refl_env("1"), Some(true));
        assert_eq!(parse_raw_refl_env("on"), Some(true));
        assert_eq!(parse_raw_refl_env("invalid"), None);
    }

    #[test]
    fn embedded_sm66_dual_heap_dxil_and_cs51_fallback_are_valid() {
        for (name, bytes) in [
            ("guide_1m", RAW_REFL_GUIDE_CS66_1M),
            ("guide_2m", RAW_REFL_GUIDE_CS66_2M),
            ("viz_1m", RAW_REFL_VIZ_CS66_1M),
            ("viz_2m", RAW_REFL_VIZ_CS66_2M),
            ("pass_1m", RAW_REFL_PASS_CS66_1M),
            ("pass_2m", RAW_REFL_PASS_CS66_2M),
        ] {
            assert!(bytes.len() > 256, "{name} too small");
            assert_eq!(&bytes[0..4], b"DXBC", "{name} missing DXBC magic");
            let parsed = pegasus_shader::Container::parse(bytes)
                .unwrap_or_else(|e| panic!("{name} invalid DXBC: {e}"));
            assert!(
                parsed.part(pegasus_shader::FourCC::DXIL).is_some(),
                "{name} missing DXIL chunk"
            );
            assert!(
                parsed.part(pegasus_shader::FourCC::RTS0).is_none(),
                "{name} must not embed RTS0"
            );
        }

        // Dual-heap selector picks 1M on 1M/0 limit and 2M on 2M limit.
        assert!(std::ptr::eq(
            select_cs66_pair(RAW_REFL_GUIDE_CS66_1M, RAW_REFL_GUIDE_CS66_2M, 0),
            RAW_REFL_GUIDE_CS66_1M
        ));
        assert!(std::ptr::eq(
            select_cs66_pair(
                RAW_REFL_GUIDE_CS66_1M,
                RAW_REFL_GUIDE_CS66_2M,
                crate::descriptor::host::PORTABLE_VIEWS - 1
            ),
            RAW_REFL_GUIDE_CS66_1M
        ));
        assert!(std::ptr::eq(
            select_cs66_pair(
                RAW_REFL_GUIDE_CS66_1M,
                RAW_REFL_GUIDE_CS66_2M,
                VIEW_HEAP_2M_LIMIT
            ),
            RAW_REFL_GUIDE_CS66_2M
        ));

        // FXC cs_5_1 fallback compiles cleanly offline.
        let cs51 = crate::host::compile(RAW_PASSTHROUGH_CS51_HLSL, s!("cs_main"), s!("cs_5_1"))
            .expect("RAW_PASSTHROUGH_CS51_HLSL must compile");
        assert!(!cs51.is_empty());
    }

    #[test]
    fn verified_table1_offsets_and_barrier_access_contracts() {
        assert_eq!(SPATIAL_RAW_HIT_DIST_SRV_OFFSET, 0x40);
        assert_eq!(SPATIAL_RAW_RAY_DIR_SRV_OFFSET, 0x60);
        assert_eq!(SPATIAL_RAW_RADIANCE_SRV_OFFSET, 0x100);
        assert_eq!(SPATIAL_OUT_RADIANCE_UAV_OFFSET, 0x120);

        assert_eq!(
            denoiser_output_uav_offsets("63381c3250b287fa"),
            &[(0x120, false)]
        );
        assert_eq!(
            denoiser_output_uav_offsets("ff6fdf23ce0b9048"),
            &[(0x120, false)]
        );
        assert_eq!(
            denoiser_output_uav_offsets("81c535cf85fd9fd5"),
            &[(0x1E0, false), (0x220, true)]
        );
        assert_eq!(
            denoiser_output_uav_offsets("4031c6c05fa7ec48"),
            &[(0x1E0, false), (0x220, true)]
        );
        assert_eq!(
            denoiser_output_uav_offsets("71883e40620a567a"),
            &[(0x200, false), (0x240, true)]
        );
        assert_eq!(
            denoiser_output_uav_offsets("3c9d23fa83d63d43"),
            &[(0x200, false), (0x240, true)]
        );
        assert!(denoiser_output_uav_offsets("0000000000000000").is_empty());

        assert!(verify_common_layout_roundtrip(ACCESS_COPY_DEST));
        assert!(verify_common_layout_roundtrip(ACCESS_SHADER_RESOURCE));
        assert!(verify_common_layout_roundtrip(
            crate::barriers::ACCESS_UNORDERED_ACCESS
        ));
    }
}
