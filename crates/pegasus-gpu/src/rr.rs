//! DLSS Ray Reconstruction's guides, made from the title's G-buffer.
//!
//! Ray Reconstruction (`crate::dlss`, NGX feature 13) is DLSS's denoising
//! upscaler: besides the colour, depth and motion vectors Super Resolution
//! takes, it wants what the surface under each pixel is: its diffuse and
//! specular albedo, its normal in the world and its roughness, and the
//! camera's matrices. The title has all of it in its deferred pass's
//! targets, in its own packing; a compute pass of ours unpacks them into
//! four textures at render size, ahead of the evaluation, in the title's
//! list.
//!
//! The title's G-buffer (read from its programs): its opaque pass draws to
//! six targets at render size, the first four 8-bit RGBA:
//! - target 0: the diffuse albedo in RGB (the material's byte in A);
//! - target 1: R the smoothness (roughness = 1 - R); G, B and A together 24
//!   bits, two 12-bit octahedral coordinates of the normal in the world;
//! - target 2: the specular colour at normal incidence, encoded
//!   (`x * x * (2 - x * x)` gives it back).
//!
//! Where the title drew no surface (the sky) the three hold their clear,
//! all zero, and the guides are what Ray Reconstruction asks for there: a
//! grey albedo, and no specular albedo, normal or roughness. Unpacked like
//! a surface instead (the zero bits are a normal, and a roughness of 1),
//! the model rings where the colour's numbers are large: a bright band on
//! the sky's side of whatever stands dark against it.
//!
//! The set is noted where the title binds it ([`note`], from
//! `crate::draw`'s `set_targets`), only while Ray Reconstruction is taken
//! ([`follow`]): off, the draw path pays one load of a flag and nothing is
//! kept. The textures are held by their host copies, never through the
//! title's pointers, which the title may free.
//!
//! When the title has the targets: its own barriers leave them readable by
//! shaders before its upscaler dispatch (its lighting reads them last),
//! and nothing writes them between that and the dispatch.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::barriers::{ACCESS_UNORDERED_ACCESS, LAYOUT_COMMON};
use crate::host::HostList;
use crate::resource::HostTexture;

/// The G-buffer is followed (Ray Reconstruction is taken).
static FOLLOW: AtomicBool = AtomicBool::new(false);

/// Since the start: guide passes recorded; dispatches that had no G-buffer
/// noted, and no camera.
static PASSES: AtomicU64 = AtomicU64::new(0);
static NO_GBUFFER: AtomicU64 = AtomicU64::new(0);
static NO_CAMERA: AtomicU64 = AtomicU64::new(0);

/// Why the pass cannot run on this host, once it could not.
static GIVEN_UP: OnceLock<String> = OnceLock::new();

fn give_up(why: String) {
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!(why, "Ray Reconstruction: its guide pass cannot be made; DLSS Super Resolution answers instead");
    }
}

/// A G-buffer set the title bound: its first three targets' host copies
/// (and the title's addresses, as names only), their size, whether the
/// albedo is written through an sRGB view, and the frame it was bound in
/// last.
#[derive(Clone)]
struct GBuffer {
    key: u64,
    targets: [(usize, Arc<HostTexture>); 3],
    size: [u32; 2],
    formats: [DXGI_FORMAT; 3],
    srgb: bool,
    frame: u64,
}

/// The sets noted, the few the title has at a time (its scene's, and any
/// of another size).
static NOTED: Mutex<Vec<GBuffer>> = Mutex::new(Vec::new());
const KEPT: usize = 4;
/// A set not bound for this many frames is not the frame's.
const FRESH: u64 = 4;

/// Whether the G-buffer is followed: `crate::draw` asks before [`note`].
#[inline]
pub(crate) fn following() -> bool {
    FOLLOW.load(Relaxed)
}

/// Ray Reconstruction is taken (`on`) or not: off, what was noted is let
/// go, and our textures with it (a list that used them keeps them until it
/// has run).
pub(crate) fn follow(on: bool) {
    if FOLLOW.swap(on, Relaxed) && !on {
        forget();
        if let Some(Some(pass)) = PASS.get() {
            pass.guide.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
    }
}

/// The title makes its targets again (its frame reset): what was noted is
/// of the old ones.
pub(crate) fn forget() {
    NOTED.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// 8-bit RGBA, typeless or typed.
fn rgba8(format: DXGI_FORMAT) -> bool {
    matches!(format, DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)
}

/// The title bound `views` as its render targets: noted if they are a
/// G-buffer set, six targets whose first four are 8-bit RGBA of one size.
pub(crate) fn note(views: &[crate::descriptor::RtvRecord]) {
    if views.len() != 6 {
        return;
    }
    let key = views[..4].iter().fold(0u64, |k, v| k.rotate_left(13) ^ v.resource as u64);
    let frame = crate::frame::current();
    let Some(first) = crate::resource::host_copy(views[0].resource) else { return };
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(known) = noted.iter_mut().find(|n| n.key == key) {
        // The same addresses name the same textures while the first one's
        // host copy is the one held.
        if Arc::ptr_eq(&known.targets[0].1, &first) {
            known.frame = frame;
            return;
        }
        noted.retain(|n| n.key != key);
    }
    let mut copies = vec![first];
    for view in &views[1..4] {
        match crate::resource::host_copy(view.resource) {
            Some(copy) => copies.push(copy),
            None => return,
        }
    }
    // SAFETY: live resources.
    let descs: Vec<D3D12_RESOURCE_DESC> = copies.iter().map(|c| unsafe { c.texture.GetDesc() }).collect();
    let plain = |d: &D3D12_RESOURCE_DESC| {
        d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.DepthOrArraySize == 1 && d.SampleDesc.Count == 1 && rgba8(d.Format)
    };
    if !descs.iter().all(|d| plain(d) && (d.Width, d.Height) == (descs[0].Width, descs[0].Height)) {
        return;
    }
    let srgb = views[0].desc().is_some_and(|d| d.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
    let mut copies = copies.into_iter();
    let mut target = |i: usize| (views[i].resource as usize, copies.next().expect("four copies"));
    let set = GBuffer {
        key,
        targets: [target(0), target(1), target(2)],
        size: [descs[0].Width as u32, descs[0].Height],
        formats: [descs[0].Format, descs[1].Format, descs[2].Format],
        srgb,
        frame,
    };
    if noted.len() >= KEPT
        && let Some(oldest) = noted.iter().enumerate().min_by_key(|(_, n)| n.frame).map(|(i, _)| i)
    {
        noted.swap_remove(oldest);
    }
    noted.push(set);
}

/// The set of `size` bound last, if it is the frame's.
fn noted(size: [u32; 2]) -> Option<GBuffer> {
    let frame = crate::frame::current();
    let noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    noted.iter().filter(|n| n.size == size && n.frame + FRESH >= frame).max_by_key(|n| n.frame).cloned()
}

/// The pass's constants, as its shader declares them.
#[repr(C)]
#[derive(Clone, Copy)]
struct Constants {
    /// The camera's right, up and back axes in the world, and the tangents
    /// of half its horizontal and vertical field of view.
    right: [f32; 3],
    tan_x: f32,
    up: [f32; 3],
    tan_y: f32,
    back: [f32; 3],
    /// Bit 0: the albedo read is sRGB-coded and is made linear here.
    flags: u32,
    /// One over the render size.
    inverse_size: [f32; 2],
    /// [`show`]: render size over output size.
    scale: [f32; 2],
    /// [`show`]: which guide.
    mode: u32,
    unused: [u32; 3],
}

const CONSTANTS: u32 = (size_of::<Constants>() / 4) as u32;
const _: () = assert!(CONSTANTS == 20);

/// Views a pass takes (three read, four written), and how many passes the
/// heap holds before the first one's are written again: more than the
/// lists that can be waiting to run.
const READ: u32 = 3;
const WRITTEN: u32 = 4;
const PER_PASS: u32 = READ + WRITTEN;
const ROUNDS: u32 = 16;
/// The pass's thread groups are squares of this many pixels.
const BLOCK: u32 = 8;
const FIRST: [u32; 6] = [0; 6];

/// The two programs: the guides from the G-buffer, and (with `SHOW`
/// defined) a guide drawn over the upscaled picture, for checking.
const SOURCE: &str = r#"
cbuffer Constants : register(b0)
{
    float3 cam_right; float tan_x;
    float3 cam_up; float tan_y;
    float3 cam_back; uint flags;
    float2 inverse_size; float2 scale;
    uint mode; uint3 unused;
};
Texture2D<float4> t_a : register(t0);
Texture2D<float4> t_b : register(t1);
Texture2D<float4> t_c : register(t2);
RWTexture2D<float4> u_a : register(u0);
RWTexture2D<float4> u_b : register(u1);
RWTexture2D<float4> u_c : register(u2);
RWTexture2D<float> u_d : register(u3);

#if defined(SHOW)
// t_a diffuse albedo, t_b specular albedo, t_c normal (xyz) and roughness (w); u_a the picture.
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    int3 at = int3(int2((float2(id.xy) + 0.5) * scale), 0);
    float4 n = t_c.Load(at);
    float3 c = mode == 1 ? t_a.Load(at).rgb
             : mode == 2 ? t_b.Load(at).rgb
             : mode == 3 ? n.xyz * 0.5 + 0.5
             : n.www;
    u_a[id.xy] = float4(c, 1.0);
}
#else
// The title's normal: 24 bits in G, B and A, two 12-bit octahedral coordinates.
float3 normal_of(float3 gba)
{
    uint3 q = uint3(gba * 255.0 + 0.5);
    uint bits = q.x | (q.y << 8) | (q.z << 16);
    float fx = float(bits & 0xfff) * (2.0 / 4095.0) - 1.0;
    float fy = float((bits >> 12) & 0xfff) * (2.0 / 4095.0) - 1.0;
    float z = 1.0 - abs(fx) - abs(fy);
    float t = saturate(-z);
    float3 n = float3(fx + (fx >= 0.0 ? -t : t), fy + (fy >= 0.0 ? -t : t), z);
    return n * rsqrt(max(dot(n, n), 1e-12));
}

// What a rough surface of specular colour f0 reflects of its surroundings, seen at n.v
// (the split-sum integral's analytic fit).
float3 specular_albedo(float3 f0, float roughness, float nv)
{
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    float2 ab = float2(-1.04, 1.04) * a004 + r.zw;
    // (No specular colour reflects nothing: the fit's constant term is for one that does.)
    return saturate(f0 * ab.x + ab.y * saturate(f0.g * 50.0));
}

// t_a target 0 (albedo), t_b target 1 (smoothness, normal), t_c target 2 (specular colour);
// u_a diffuse albedo, u_b specular albedo, u_c normal in the world (xyz) and roughness (w),
// u_d the roughness alone.
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    int3 at = int3(id.xy, 0);
    float3 albedo = t_a.Load(at).rgb;
    if (flags & 1)
        albedo = albedo * (albedo * (albedo * 0.305306011 + 0.682171111) + 0.012522878);
    float4 packed = t_b.Load(at);
    float3 coded = t_c.Load(at).rgb;
    float3 squared = coded * coded;
    float3 f0 = squared * (2.0 - squared);
    float3 n = normal_of(packed.gba);
    float roughness = saturate(1.0 - packed.r);
    float2 ndc = (float2(id.xy) + 0.5) * inverse_size * float2(2.0, -2.0) + float2(-1.0, 1.0);
    float3 ray = normalize(cam_right * (ndc.x * tan_x) + cam_up * (ndc.y * tan_y) - cam_back);
    float nv = saturate(dot(n, -ray));
    float3 specular = specular_albedo(f0, roughness, nv);
    // Where the title drew no surface (the sky, and what is drawn over it later: water far
    // out) its targets hold their clear, all zero: Ray Reconstruction is given what its
    // guide asks for there: a grey albedo, no specular albedo, no normal, no roughness.
    if (!any(albedo) && !any(packed) && !any(coded))
    {
        albedo = 0.5;
        specular = 0.0;
        n = 0.0;
        roughness = 0.0;
    }
    u_a[id.xy] = float4(albedo, 1.0);
    u_b[id.xy] = float4(specular, 1.0);
    u_c[id.xy] = float4(n, roughness);
    u_d[id.xy] = roughness;
}
#endif
"#;

/// Our four textures, of the G-buffer's size: diffuse and specular albedo
/// (8-bit RGBA), the normal with the roughness (16-bit float RGBA) and the
/// roughness alone (16-bit float): Ray Reconstruction reads the roughness
/// from the one or the other by its creation's mode, and both hold it. At
/// rest in the common layout, which shaders read.
struct Guide {
    size: [u32; 2],
    textures: [ID3D12Resource; WRITTEN as usize],
}

const GUIDE_FORMATS: [DXGI_FORMAT; WRITTEN as usize] =
    [DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16_FLOAT];

/// The pipelines: the guides', and the one that draws a guide.
const GUIDES: usize = 0;
const SHOWN: usize = 1;

/// What the passes record with: the heap of their views, the root
/// signature, the pipelines (made at their first pass, None if one could
/// not be) and our textures.
struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    root: ID3D12RootSignature,
    pipelines: [OnceLock<Option<ID3D12PipelineState>>; 2],
    guide: Mutex<Option<Arc<Guide>>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}
// SAFETY: as above.
unsafe impl Send for Guide {}
// SAFETY: as above.
unsafe impl Sync for Guide {}

static PASS: OnceLock<Option<Pass>> = OnceLock::new();

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    PASS.get_or_init(|| Pass::new(device).map_err(|e| give_up(format!("its heap or root signature ({e})"))).ok())
        .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: count,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        // t0 to t2, then u0 to u3.
        let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, READ, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, WRITTEN, READ)];
        let params = [
            crate::host::root_param_constants(0, CONSTANTS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: the description points at the live parameters and ranges;
        // the blob's bytes are used before it is dropped; plain heap
        // creation and queries.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: PER_PASS * ROUNDS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            Ok(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                root,
                pipelines: [OnceLock::new(), OnceLock::new()],
                guide: Mutex::new(None),
            })
        }
    }

    /// The pipeline `which`: [`GUIDES`] or [`SHOWN`].
    fn pipeline(&self, device: &ID3D12Device, which: usize) -> Option<&ID3D12PipelineState> {
        self.pipelines[which]
            .get_or_init(|| self.make(device, which).map_err(|e| give_up(format!("its pipeline {which} ({e})"))).ok())
            .as_ref()
    }

    fn make(&self, device: &ID3D12Device, which: usize) -> windows::core::Result<ID3D12PipelineState> {
        use windows::core::s;
        let source = format!("{}{SOURCE}", ["", "#define SHOW 1\n"][which]);
        let code = crate::host::compile(&source, s!("main"), s!("cs_5_1"))?;
        // SAFETY: the description points at the live code and root
        // signature through the call.
        unsafe {
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
        }
    }

    /// Our textures for a G-buffer of `size`: the ones there are if they
    /// have it, else new ones in the common layout.
    fn guide(&self, device: &ID3D12Device, size: [u32; 2]) -> Option<Arc<Guide>> {
        let mut guide = self.guide.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(g) = guide.as_ref().filter(|g| g.size == size) {
            return Some(g.clone());
        }
        if let Some(format) = GUIDE_FORMATS.into_iter().find(|&f| !storable(device, f)) {
            give_up(format!("format {} cannot be stored to by shaders on this host", format.0));
            return None;
        }
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut textures = Vec::with_capacity(GUIDE_FORMATS.len());
        for format in GUIDE_FORMATS {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: u64::from(size[0]),
                Height: size[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture; the common state is the
            // common layout.
            let result = unsafe {
                device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made)
            };
            match (result, made) {
                (Ok(()), Some(t)) => {
                    crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &t);
                    textures.push(t);
                }
                (result, _) => {
                    give_up(format!("a guide texture ({}x{}, format {}: {result:?})", size[0], size[1], format.0));
                    return None;
                }
            }
        }
        let textures: [ID3D12Resource; WRITTEN as usize] = textures.try_into().ok()?;
        tracing::info!(
            size = format_args!("{}x{}", size[0], size[1]),
            "Ray Reconstruction: guide textures made (diffuse albedo, specular albedo, normal with roughness, roughness)"
        );
        let made = Arc::new(Guide { size, textures });
        *guide = Some(made.clone());
        Some(made)
    }
}

/// Whether shaders on the host can store to `format` through a typed
/// unordered access view.
fn storable(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), size_of_val(&support) as u32)
    };
    asked.is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
}

/// What a Ray Reconstruction evaluation takes besides Super Resolution's
/// inputs: our four textures (the roughness is the normals' fourth
/// component too) and the camera's matrices.
pub(crate) struct Guides {
    pub(crate) diffuse: *mut c_void,
    pub(crate) specular: *mut c_void,
    pub(crate) normals: *mut c_void,
    pub(crate) roughness: *mut c_void,
    pub(crate) world_to_view: [f32; 16],
    pub(crate) view_to_clip: [f32; 16],
}

fn srv(format: DXGI_FORMAT) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    }
}

fn uav(format: DXGI_FORMAT) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    }
}

/// The title's upscaler dispatch is about to be evaluated by Ray
/// Reconstruction in `list`, for a render size of `render` out of colour
/// texture `colour` and a camera with these planes, field of view and
/// depth direction: the guide pass is recorded and what the evaluation
/// takes is given. None where there is no camera for the dispatch, no
/// G-buffer of the colour's size bound lately, or the pass cannot be made:
/// the frame is then Super Resolution's.
pub(crate) fn record(
    list: &HostList,
    state: &mut crate::draw::State,
    colour: *mut c_void,
    render: [u32; 2],
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
) -> Option<Guides> {
    if GIVEN_UP.get().is_some() {
        return None;
    }
    let Some(matrices) = crate::dlssfg::view_matrices(planes, fov, depth_inverted) else {
        if NO_CAMERA.fetch_add(1, Relaxed) == 0 {
            tracing::warn!("Ray Reconstruction: no camera for an upscaler dispatch; such frames are Super Resolution's (said once)");
        }
        return None;
    };
    // SAFETY: the host texture of the title's colour input, alive through
    // this call.
    let colour = unsafe { ID3D12Resource::from_raw_borrowed(&colour) }?;
    // SAFETY: a live resource.
    let colour = unsafe { colour.GetDesc() };
    let size = [colour.Width as u32, colour.Height];
    let Some(gbuffer) = noted(size).filter(|_| render[0] <= size[0] && render[1] <= size[1]) else {
        if NO_GBUFFER.fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                size = format_args!("{}x{}", size[0], size[1]),
                "Ray Reconstruction: no G-buffer of the render size was bound lately; such frames are Super Resolution's (said once)"
            );
        }
        return None;
    };
    let host = crate::host::host()?;
    let pass = pass(&host.device)?;
    let pipeline = pass.pipeline(&host.device, GUIDES)?;
    let guide = pass.guide(&host.device, size)?;
    // The albedo through the view the title writes it with where its host
    // copy allows one; else its bytes, made linear by the shader.
    let albedo_view = match (gbuffer.formats[0], gbuffer.srgb) {
        (DXGI_FORMAT_R8G8B8A8_TYPELESS, true) => DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        (DXGI_FORMAT_R8G8B8A8_TYPELESS, false) => DXGI_FORMAT_R8G8B8A8_UNORM,
        (typed, _) => typed,
    };
    let plain = |format| if format == DXGI_FORMAT_R8G8B8A8_TYPELESS { DXGI_FORMAT_R8G8B8A8_UNORM } else { format };
    let read = [albedo_view, plain(gbuffer.formats[1]), plain(gbuffer.formats[2])];
    let constants = Constants {
        right: matrices.axes[0],
        tan_x: matrices.tangents[0],
        up: matrices.axes[1],
        tan_y: matrices.tangents[1],
        back: matrices.axes[2],
        flags: u32::from(gbuffer.srgb && albedo_view != DXGI_FORMAT_R8G8B8A8_UNORM_SRGB),
        inverse_size: [1.0 / render[0].max(1) as f32, 1.0 / render[1].max(1) as f32],
        scale: [1.0, 1.0],
        mode: 0,
        unused: [0; 3],
    };
    let slot = pass.next.fetch_add(1, Relaxed) % ROUNDS * PER_PASS;
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((slot + at) * pass.step) as usize };
    // The title has its targets readable here (module comment); the list
    // names them for the order between the host's queues.
    const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    for (title, copy) in &gbuffer.targets {
        list.uses(*title as crate::object::This, copy, NON_PIXEL_SHADER_RESOURCE);
    }
    let barriers: Vec<[crate::barriers::Texture; 2]> =
        guide.textures.iter().map(|t| crate::barriers::around(t, FIRST, LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS)).collect();
    let there: Vec<crate::barriers::Texture> = barriers.iter().map(|b| b[0]).collect();
    let back: Vec<crate::barriers::Texture> = barriers.iter().map(|b| b[1]).collect();
    crate::cardzones::own(list, "layer: Ray Reconstruction's guides from the G-buffer");
    #[cfg(feature = "diagnostics")]
    list.note_op(|| "Ray Reconstruction's guides (ours): albedos, normal and roughness unpacked from the G-buffer".to_owned());
    let l = &list.list;
    // SAFETY: an open list; slots of our heap; the G-buffer's host copies,
    // which the list names and holds, and our textures, which it keeps; our
    // heap, root signature and pipeline, live as long as the process;
    // constants of the root signature's count.
    unsafe {
        for (i, ((_, copy), format)) in gbuffer.targets.iter().zip(read).enumerate() {
            host.device.CreateShaderResourceView(&copy.texture, Some(&srv(format)), cpu(i as u32));
            crate::shows::wrote(cpu(i as u32), Some(&copy.texture), "as the guide pass's view of a G-buffer target");
        }
        for (i, (texture, format)) in guide.textures.iter().zip(GUIDE_FORMATS).enumerate() {
            host.device.CreateUnorderedAccessView(texture, None::<&ID3D12Resource>, Some(&uav(format)), cpu(READ + i as u32));
            crate::shows::wrote(cpu(READ + i as u32), Some(texture), "as the guide pass's view of a guide");
        }
        crate::barriers::record_textures(l, &there);
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(pipeline);
        l.SetComputeRoot32BitConstants(0, CONSTANTS, (&raw const constants).cast(), 0);
        l.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) });
        l.Dispatch(render[0].div_ceil(BLOCK), render[1].div_ceil(BLOCK), 1);
        crate::barriers::record_textures(l, &back);
    }
    for texture in &guide.textures {
        list.keep(texture);
    }
    for (_, copy) in &gbuffer.targets {
        list.hold(Box::new(copy.clone()));
    }
    state.after_foreign(list);
    if PASSES.fetch_add(1, Relaxed) == 0 {
        tracing::info!(
            render = format_args!("{}x{}", render[0], render[1]),
            g_buffer = format_args!("{}x{}", size[0], size[1]),
            formats = format_args!("{} {} {}", gbuffer.formats[0].0, gbuffer.formats[1].0, gbuffer.formats[2].0),
            albedo_srgb = gbuffer.srgb,
            "Ray Reconstruction: the first guide pass recorded from the title's G-buffer"
        );
    }
    Some(Guides {
        diffuse: guide.textures[0].as_raw(),
        specular: guide.textures[1].as_raw(),
        normals: guide.textures[2].as_raw(),
        roughness: guide.textures[3].as_raw(),
        world_to_view: matrices.world_to_view,
        view_to_clip: matrices.view_to_clip,
    })
}

/// `PEGASUS_RR_SHOW`: a guide to draw over the picture, for checking them
/// by eye: `albedo` (1), `specular` (2), `normal` (3), `roughness` (4), or
/// `cycle` (`cycle:<seconds>`): the picture, then each guide, for that long
/// each (4 s), over and over; each change is said in the log with its frame.
fn shown() -> u32 {
    enum Shown {
        One(u32),
        Cycle(std::time::Instant, f32),
    }
    static SHOWN: OnceLock<Shown> = OnceLock::new();
    let shown = SHOWN.get_or_init(|| {
        let text = pegasus_core::env::var("PEGASUS_RR_SHOW").unwrap_or_default();
        match text.trim() {
            "albedo" | "1" => Shown::One(1),
            "specular" | "2" => Shown::One(2),
            "normal" | "3" => Shown::One(3),
            "roughness" | "4" => Shown::One(4),
            t if t == "cycle" || t.starts_with("cycle:") => {
                let each = t.strip_prefix("cycle:").and_then(|s| s.trim().parse::<f32>().ok()).filter(|s| *s >= 0.5);
                Shown::Cycle(std::time::Instant::now(), each.unwrap_or(4.0))
            }
            _ => Shown::One(0),
        }
    });
    match shown {
        Shown::One(mode) => *mode,
        Shown::Cycle(since, each) => {
            static LAST: AtomicU32 = AtomicU32::new(u32::MAX);
            let mode = (since.elapsed().as_secs_f32() / each) as u32 % 5;
            if LAST.swap(mode, Relaxed) != mode {
                let name = ["the picture", "diffuse albedo", "specular albedo", "normal", "roughness"][mode as usize];
                tracing::info!(frame = crate::frame::current(), shown = name, "Ray Reconstruction: the guide viewer shows another");
            }
            mode
        }
    }
}

/// A Ray Reconstruction evaluation was recorded into `list`, writing
/// `output` (the host texture of the title's output, of size `upscale`)
/// from a render size of `render`: with `PEGASUS_RR_SHOW` the guide it
/// names is drawn over the picture.
pub(crate) fn show(list: &HostList, state: &mut crate::draw::State, output: *mut c_void, render: [u32; 2], upscale: [u32; 2]) {
    let mode = shown();
    if mode == 0 || GIVEN_UP.get().is_some() {
        return;
    }
    // SAFETY: the host texture of the title's output, alive while the
    // title's resource is, through this call.
    let Some(output) = (unsafe { ID3D12Resource::from_raw_borrowed(&output) }) else { return };
    let Some(host) = crate::host::host() else { return };
    let Some(pass) = pass(&host.device) else { return };
    let Some(pipeline) = pass.pipeline(&host.device, SHOWN) else { return };
    let Some(guide) = pass.guide.lock().unwrap_or_else(|e| e.into_inner()).clone() else { return };
    // SAFETY: a live resource.
    let desc = unsafe { output.GetDesc() };
    let constants = Constants {
        right: [0.0; 3],
        tan_x: 0.0,
        up: [0.0; 3],
        tan_y: 0.0,
        back: [0.0; 3],
        flags: 0,
        inverse_size: [0.0; 2],
        scale: [render[0] as f32 / upscale[0].max(1) as f32, render[1] as f32 / upscale[1].max(1) as f32],
        mode,
        unused: [0; 3],
    };
    let slot = pass.next.fetch_add(1, Relaxed) % ROUNDS * PER_PASS;
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((slot + at) * pass.step) as usize };
    crate::cardzones::own(list, "layer: a Ray Reconstruction guide drawn over the picture");
    let l = &list.list;
    // SAFETY: as in `record`; the output is in the unordered access layout
    // the title hands its upscaler, and our textures are at rest.
    unsafe {
        for (i, (texture, format)) in guide.textures.iter().zip(GUIDE_FORMATS).take(READ as usize).enumerate() {
            host.device.CreateShaderResourceView(texture, Some(&srv(format)), cpu(i as u32));
            crate::shows::wrote(cpu(i as u32), Some(texture), "as the guide view's view of a guide");
        }
        for i in READ..PER_PASS {
            host.device.CreateUnorderedAccessView(output, None::<&ID3D12Resource>, Some(&uav(desc.Format)), cpu(i));
            crate::shows::wrote(cpu(i), Some(output), "as the guide view's view of the upscaled picture");
        }
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(pipeline);
        l.SetComputeRoot32BitConstants(0, CONSTANTS, (&raw const constants).cast(), 0);
        l.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) });
        l.Dispatch(upscale[0].div_ceil(BLOCK), upscale[1].div_ceil(BLOCK), 1);
    }
    for texture in &guide.textures {
        list.keep(texture);
    }
    state.after_foreign(list);
}

/// For the settings menu and the report: how the guide pass stands.
pub fn passes() -> u64 {
    PASSES.load(Relaxed)
}
