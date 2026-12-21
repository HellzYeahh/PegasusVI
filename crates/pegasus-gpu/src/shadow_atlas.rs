//! Keeps the title's local ray-traced shadow atlas readable by its lighting shaders.
//!
//! With `rt_local_shadows` at medium or higher (`CB[0x88] & 1 == 0`) the title traces local-light
//! shadows into an `R8_UINT` atlas that it ping-pongs between frames. The tracers
//! (`CS_TraceShadowRays_*`) and the Poisson-disc denoiser write each texel packed as
//! `(min(samples, 3) << 6) | uint(63 * sqrt(shadow) + 0.5)`, and the next frame's tracers read
//! that packing back for temporal accumulation. The deferred lighting pixel shaders (`TL_PS_*`)
//! read the same atlas as a plain `v / 255`, so a fully shadowed texel with three samples (192)
//! lights at 75 %, which shows as hard 8x8 and 16x16 tile blocks.
//!
//! Instead of editing translated title shaders, the atlas is switched between the two meanings
//! around the passes that disagree:
//!
//! 1. After the denoiser's dispatch, the packed atlas is copied to a backup texture and a small
//!    compute pass rewrites the atlas in place as linear `0..255` for the lighting shaders.
//! 2. Before the next frame's first tracer dispatch that reads it, the packed backup is copied
//!    back, so accumulation sees exact sample counts and history.
//!
//! Each backup is restored at most once per unpack. With `rt_local_shadows = low` none of these
//! shaders run, and nothing here is created or recorded.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::sync::{Arc, Weak};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::barriers::{
    ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, LAYOUT_COMMON, LAYOUT_GENERIC_READ,
    LAYOUT_UNORDERED_ACCESS,
};
use crate::descriptor::View;
use crate::host::HostList;
use crate::object::This;
use crate::resource::{self, HostTexture};

// ---------------------------------------------------------------------------------------------
// The title's passes involved
// ---------------------------------------------------------------------------------------------

/// What a dispatched shader does with the atlas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    /// `CS_DenoiseShadowMaskPoissonDisc`: writes this frame's packed atlas through a UAV.
    Denoise,
    /// A `CS_TraceShadowRays_*` variant: reads last frame's packed atlas through an SRV.
    Tracer,
}

impl Role {
    fn of(shader_hash: &str) -> Option<Role> {
        match shader_hash {
            "b1eb5db361c10621" | "c07823591d4c66c0" => Some(Role::Denoise),
            "96ccb14ef981fd85" // Eighth
            | "0e64f14fae060d04" // Quarter
            | "002e93a6cc2aa355" // Half
            | "dbdbf36298727135" // FullAdaptive
            | "07c93bfb77fecebb" // Full
            => Some(Role::Tracer),
            _ => None,
        }
    }

    /// Dword offset of the atlas view in the shader's compute descriptor table 1.
    fn atlas_dword(self) -> u64 {
        match self {
            Role::Denoise => 72,
            Role::Tracer => 56,
        }
    }

    /// The layout the atlas is in when this shader's dispatch is recorded.
    fn atlas_layout(self) -> u32 {
        match self {
            Role::Denoise => LAYOUT_UNORDERED_ACCESS,
            Role::Tracer => LAYOUT_GENERIC_READ,
        }
    }
}

/// Returns `true` when `shader_hash` triggers shadow-atlas restore/unpack hooks.
#[inline]
pub(crate) fn touches_shader(shader_hash: &str) -> bool {
    Role::of(shader_hash).is_some()
}

/// Returns `true` when `shader_hash` matches any shadow-atlas compute hook
/// (`restore_before_trace`, `unpack_after_denoise`, or `bypass_denoise_for_rr`).
#[inline]
pub(crate) fn any_compute_hook(shader_hash: &str) -> bool {
    Role::of(shader_hash).is_some() || rr_bypass_kind(true, true, shader_hash).is_some()
}

/// The host texture behind the atlas view `role`'s shader is bound to, with its description.
/// None unless it is a single-sample, single-slice 2D `R8_UINT` texture.
fn bound_atlas(
    state: &crate::draw::State,
    which: Role,
) -> Option<(Arc<HostTexture>, D3D12_RESOURCE_DESC)> {
    let table = state.compute_table(1)?;
    let title_resource = match (
        which,
        crate::descriptor::view(table + which.atlas_dword() * 4)?,
    ) {
        (Role::Denoise, View::Unordered(r, _, _)) | (Role::Tracer, View::Shader(r, _)) => r,
        _ => return None,
    };
    let texture = resource::host_copy_made(title_resource as This)?;
    // SAFETY: the host texture is held alive by the Arc.
    let desc = unsafe { texture.texture.GetDesc() };
    let single_layer_single_sample =
        matches!((desc.DepthOrArraySize, desc.SampleDesc.Count), (1, 1));
    let packed_r8 = single_layer_single_sample
        && desc.Format == DXGI_FORMAT_R8_UINT
        && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    packed_r8.then_some((texture, desc))
}

// ---------------------------------------------------------------------------------------------
// The unpack shader
// ---------------------------------------------------------------------------------------------

/// Reads the packed backup (`t0`) and writes linear `0..255` into the atlas (`u0`). Zero texels
/// are left alone: they are already zero in both meanings.
const UNPACK_HLSL: &str = r#"
cbuffer Size : register(b0)
{
    uint width;
    uint height;
};
Texture2D<uint> src : register(t0);
RWTexture2D<uint> dst : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height) return;
    uint b = src.Load(int3(id.xy, 0));
    if (b == 0u) return;
    float s = float(b & 63u) * (1.0f / 63.0f);
    dst[id.xy] = (uint)(s * s * 255.0f + 0.5f);
}
"#;

/// Thread-group edge of the unpack shader (`numthreads(16, 16, 1)`).
const GROUP_EDGE: u32 = 16;

/// Root constants of the unpack shader: width and height.
const SIZE_DWORDS: u32 = 2;

/// Descriptor pairs (backup SRV, atlas UAV) in the shader-visible ring.
const RING_PAIRS: u32 = 32;

/// Backups kept at once; the title alternates between two atlases.
const MAX_BACKUPS: usize = 4;

/// The whole of subresource 0, as `crate::barriers` takes it.
const SUBRESOURCE_0: [u32; 6] = [0; 6];

// ---------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------

/// Set once, with the reason, when something fails; nothing more is done for the run.
static DISABLED: OnceLock<String> = OnceLock::new();
static UNPACKS: AtomicU64 = AtomicU64::new(0);
static RESTORES: AtomicU64 = AtomicU64::new(0);
static RR_BYPASS_POISSON: AtomicU64 = AtomicU64::new(0);
static RR_BYPASS_LDS: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RrBypassKind {
    /// `CS_DenoiseShadowMaskPoissonDisc[Packed]`: reads `+0x80` (`dword 32`), writes `+0x120` (`dword 72`).
    PoissonAtlas,
    /// `CS_DenoiseShadowMask[LDS][Packed]`: reads `+0x20` (`dword 8`), writes `+0x40` (`dword 16`).
    LdsMask,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LdsBypassPlan {
    /// Source (`s1+8`) and destination (`s1+16`) alias the exact same texture:
    /// skipping the denoiser dispatch preserves the raw mask in-place with zero copy.
    InPlaceSkip,
    /// Distinct source and destination textures: copy raw mask using `src_layout`.
    Copy { src_layout: u32 },
}

fn plan_lds_bypass(
    same_resource: bool,
    src_is_uav: bool,
    dims_and_fmt_match: bool,
) -> Option<LdsBypassPlan> {
    if same_resource {
        return Some(LdsBypassPlan::InPlaceSkip);
    }
    if !dims_and_fmt_match {
        return None;
    }
    Some(LdsBypassPlan::Copy {
        src_layout: if src_is_uav {
            LAYOUT_UNORDERED_ACCESS
        } else {
            LAYOUT_GENERIC_READ
        },
    })
}

fn rr_bypass_kind(rr_active: bool, flag_enabled: bool, shader_hash: &str) -> Option<RrBypassKind> {
    if !rr_active || !flag_enabled {
        return None;
    }
    match shader_hash {
        "b1eb5db361c10621" | "c07823591d4c66c0" => Some(RrBypassKind::PoissonAtlas),
        "0ea6fac38d096770" | "a7ea75e2653e54d1" | "04e36794ef6fdf63" | "1963cfb471a3cf19" => {
            Some(RrBypassKind::LdsMask)
        }
        _ => None,
    }
}

fn bound_texture_2d(
    state: &crate::draw::State,
    table_byte_offset: u64,
    expect_uav: bool,
) -> Option<(Arc<HostTexture>, D3D12_RESOURCE_DESC)> {
    let table = state.compute_table(1)?;
    let title_resource = match (
        expect_uav,
        crate::descriptor::view(table + table_byte_offset)?,
    ) {
        (true, View::Unordered(r, _, _)) | (false, View::Shader(r, _)) => r,
        _ => return None,
    };
    let texture = resource::host_copy_made(title_resource as This)?;
    // SAFETY: live host texture held by `Arc`.
    let desc = unsafe { texture.texture.GetDesc() };
    let ok = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.SampleDesc.Count == 1;
    ok.then_some((texture, desc))
}

fn disable(reason: String) {
    if DISABLED.set(reason).is_ok()
        && let Some(reason) = DISABLED.get()
    {
        tracing::warn!("shadow atlas: unpacking to linear is off for this run: {reason}");
    }
}

/// Size and format an atlas had when its backup was made; a backup only fits the same shape.
#[derive(Clone, Copy, PartialEq)]
struct Shape {
    width: u64,
    height: u32,
    format: DXGI_FORMAT,
}

impl From<&D3D12_RESOURCE_DESC> for Shape {
    fn from(d: &D3D12_RESOURCE_DESC) -> Shape {
        Shape {
            width: d.Width,
            height: d.Height,
            format: d.Format,
        }
    }
}

/// The packed copy of one atlas.
struct Backup {
    atlas: Weak<HostTexture>,
    shape: Shape,
    packed: ID3D12Resource,
    /// The atlas holds linear values and this backup is waiting to be copied back.
    restore_owed: bool,
    /// Frame of the last unpack or restore, to pick a backup to drop.
    used: u64,
}

impl Backup {
    fn is_for(&self, atlas: &Arc<HostTexture>) -> bool {
        self.atlas.upgrade().is_some_and(|a| Arc::ptr_eq(&a, atlas))
    }
}

/// Everything the unpack pass needs, made on first use.
struct Unpacker {
    heap: ID3D12DescriptorHeap,
    cpu_start: usize,
    gpu_start: u64,
    increment: u32,
    ring: AtomicU32,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    backups: Mutex<Vec<Backup>>,
}

// SAFETY: D3D12 objects may be used from any thread; the backup list is behind a mutex.
unsafe impl Send for Unpacker {}
// SAFETY: as above.
unsafe impl Sync for Unpacker {}

fn unpacker(device: &ID3D12Device) -> Option<&'static Unpacker> {
    static ONE: OnceLock<Option<Unpacker>> = OnceLock::new();
    ONE.get_or_init(|| match Unpacker::create(device) {
        Ok(u) => Some(u),
        Err(e) => {
            disable(format!("could not create the unpack pass ({e})"));
            None
        }
    })
    .as_ref()
}

impl Unpacker {
    fn create(device: &ID3D12Device) -> windows::core::Result<Unpacker> {
        // One descriptor in register 0 of space 0, `slot` places into the table.
        let one = |range_kind, slot| D3D12_DESCRIPTOR_RANGE {
            OffsetInDescriptorsFromTableStart: slot,
            RangeType: range_kind,
            RegisterSpace: 0,
            BaseShaderRegister: u32::default(),
            NumDescriptors: 1,
        };
        // t0 then u0, next to each other in the ring.
        let pair = [
            one(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
            one(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1),
        ];
        let ranges = D3D12_ROOT_DESCRIPTOR_TABLE {
            pDescriptorRanges: pair.as_ptr(),
            NumDescriptorRanges: pair.len() as u32,
        };
        let table = D3D12_ROOT_PARAMETER {
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: ranges,
            },
        };
        let root = crate::host::root_signature_of(
            device,
            &[crate::host::root_constants(0, SIZE_DWORDS), table],
        )?;
        let code = crate::host::compile(
            UNPACK_HLSL,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )?;
        let heap_type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: the descriptions and the bytecode outlive the calls; each call returns an
        // owned interface.
        unsafe {
            let shader = D3D12_SHADER_BYTECODE {
                BytecodeLength: code.len(),
                pShaderBytecode: code.as_ptr().cast(),
            };
            let pso: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    CS: shader,
                    pRootSignature: std::mem::transmute_copy(&root),
                    ..Default::default()
                })?;
            let heap: ID3D12DescriptorHeap =
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: heap_type,
                    NumDescriptors: RING_PAIRS * 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })?;
            Ok(Unpacker {
                cpu_start: heap.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu_start: heap.GetGPUDescriptorHandleForHeapStart().ptr,
                increment: device.GetDescriptorHandleIncrementSize(heap_type),
                heap,
                ring: AtomicU32::new(0),
                root,
                pipeline: pso,
                backups: Mutex::new(Vec::new()),
            })
        }
    }

    /// The backup to copy `atlas` into before unpacking it, marked as owed a restore. Made on
    /// first use, or again when the atlas changed shape.
    fn backup_for_unpack(
        &self,
        device: &ID3D12Device,
        atlas: &Arc<HostTexture>,
        desc: &D3D12_RESOURCE_DESC,
    ) -> Option<ID3D12Resource> {
        let wanted = Shape::from(desc);
        let this_frame = crate::frame::frame_index();
        let mut backups = self.backups.lock().unwrap_or_else(|e| e.into_inner());
        backups.retain(|b| b.atlas.strong_count() > 0);
        if let Some(at) = backups.iter().position(|b| b.is_for(atlas)) {
            if backups[at].shape == wanted {
                let b = &mut backups[at];
                b.restore_owed = true;
                b.used = this_frame;
                return Some(b.packed.clone());
            }
            backups.swap_remove(at);
        }
        let texture = make_backup(device, desc)?;
        if backups.len() >= MAX_BACKUPS
            && let Some(stalest) = backups
                .iter()
                .enumerate()
                .min_by_key(|(_, b)| b.used)
                .map(|(i, _)| i)
        {
            backups.swap_remove(stalest);
        }
        tracing::info!(
            width = desc.Width,
            height = desc.Height,
            format = desc.Format.0,
            backups = backups.len() + 1,
            "shadow atlas: made a backup of the packed atlas"
        );
        backups.push(Backup {
            atlas: Arc::downgrade(atlas),
            shape: wanted,
            packed: texture.clone(),
            restore_owed: true,
            used: this_frame,
        });
        Some(texture)
    }

    /// The backup to copy back into `atlas` before a tracer reads it, if one is owed and still
    /// fits. Clears the debt, so later tracers in the same frame read the restored atlas as is.
    fn backup_for_restore(
        &self,
        atlas: &Arc<HostTexture>,
        desc: &D3D12_RESOURCE_DESC,
    ) -> Option<ID3D12Resource> {
        let mut backups = self.backups.lock().unwrap_or_else(|e| e.into_inner());
        let b = backups.iter_mut().find(|b| b.is_for(atlas))?;
        if !b.restore_owed || b.shape != Shape::from(desc) {
            return None;
        }
        b.restore_owed = false;
        b.used = crate::frame::frame_index();
        Some(b.packed.clone())
    }

    /// CPU handle of descriptor `index` of the ring.
    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu_start + (index * self.increment) as usize,
        }
    }

    /// GPU handle of descriptor `index` of the ring.
    fn gpu(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu_start + u64::from(index * self.increment),
        }
    }
}

/// A default-heap texture like the atlas, in the common layout, for its packed copy.
fn make_backup(device: &ID3D12Device, atlas: &D3D12_RESOURCE_DESC) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Alignment: 0,
        MipLevels: 1,
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAGS::default(),
        ..*atlas
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: plain committed 2D texture; the out pointer is ours.
    let made = unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut texture,
        )
    };
    match (made, texture) {
        (Ok(()), Some(texture)) => {
            crate::hostmem::committed(crate::hostmem::HostPool::Sharpen, &heap, &texture);
            Some(texture)
        }
        (failure, _) => {
            disable(format!(
                "could not make a {}x{} backup of format {} ({failure:?})",
                atlas.Width, atlas.Height, atlas.Format.0
            ));
            None
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------------------------

/// Subresource 0 of `texture` as a copy location. The pointer is borrowed, not added to.
fn subresource_0(texture: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: the location does not release the interface; `texture` outlives its use.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    }
}

/// Records a whole-texture copy from `src` to `dst`, moving each from its layout (`*_rests`) to
/// the copy's access and back, then keeps both alive on the list.
fn copy_texture(
    list: &HostList,
    dst: &ID3D12Resource,
    dst_rests: u32,
    src: &ID3D12Resource,
    src_rests: u32,
) {
    let compute = list.is_compute_type();
    let [dst_in, dst_out] =
        crate::barriers::around_for(dst, SUBRESOURCE_0, dst_rests, ACCESS_COPY_DEST, compute);
    let [src_in, src_out] =
        crate::barriers::around_for(src, SUBRESOURCE_0, src_rests, ACCESS_COPY_SOURCE, compute);
    let cmd = list.d3d_list();
    // SAFETY: an open list and live textures, both kept on the list below.
    unsafe {
        crate::barriers::record_textures(cmd, &[dst_in, src_in]);
        cmd.CopyTextureRegion(&subresource_0(dst), 0, 0, 0, &subresource_0(src), None);
        crate::barriers::record_textures(cmd, &[dst_out, src_out]);
    }
    list.keep(dst);
    list.keep(src);
}

/// Called just before an indirect dispatch is recorded. For a shadow tracer whose atlas was
/// unpacked for lighting, copies the packed backup back into it first.
pub(crate) fn restore_before_trace(list: &HostList, state: &crate::draw::State, shader_hash: &str) {
    if Role::of(shader_hash) != Some(Role::Tracer) || DISABLED.get().is_some() {
        return;
    }
    let Some((atlas, desc)) = bound_atlas(state, Role::Tracer) else {
        return;
    };
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(unpacker) = unpacker(&host.device) else {
        return;
    };
    let Some(backup) = unpacker.backup_for_restore(&atlas, &desc) else {
        return;
    };
    copy_texture(
        list,
        &atlas.texture,
        Role::Tracer.atlas_layout(),
        &backup,
        LAYOUT_COMMON,
    );
    if RESTORES.fetch_add(1, Relaxed) == 0 {
        tracing::info!(
            shader = shader_hash,
            width = desc.Width,
            height = desc.Height,
            "shadow atlas: packed values restored before a local shadow trace"
        );
    }
}

/// Dispatches `UNPACK_HLSL` to rewrite `dst` from the saved `2:6`-packed `backup` into linear `0..255`.
fn dispatch_linear_unpack(
    cmd: &HostList,
    state: &mut crate::draw::State,
    host: &crate::host::Host,
    unpacker: &Unpacker,
    backup: &ID3D12Resource,
    dst: &Arc<HostTexture>,
    desc: &D3D12_RESOURCE_DESC,
) {
    let first = unpacker.ring.fetch_add(1, Relaxed) % RING_PAIRS * 2;
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8_UINT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    let linear_view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R8_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV::default(),
        },
    };
    let extent = [desc.Width as u32, desc.Height];
    let l = cmd.d3d_list();
    // SAFETY: an open list; the ring, root signature and pipeline live for the process; the
    // atlas and backup were kept on the list by `copy_texture`.
    unsafe {
        host.device
            .CreateShaderResourceView(backup, Some(&srv), unpacker.cpu(first));
        crate::shows::wrote(
            unpacker.cpu(first),
            Some(backup),
            "as the shadow atlas's packed backup (SRV)",
        );
        host.device.CreateUnorderedAccessView(
            &dst.texture,
            None::<&ID3D12Resource>,
            Some(&linear_view),
            unpacker.cpu(first + 1),
        );
        crate::shows::wrote(
            unpacker.cpu(first + 1),
            Some(&dst.texture),
            "as the shadow atlas's linear unpack (UAV)",
        );
        l.SetDescriptorHeaps(&[Some(unpacker.heap.clone())]);
        l.SetComputeRootSignature(&unpacker.root);
        l.SetPipelineState(&unpacker.pipeline);
        l.SetComputeRoot32BitConstants(0, SIZE_DWORDS, extent.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, unpacker.gpu(first));
        l.Dispatch(
            extent[0].div_ceil(GROUP_EDGE),
            extent[1].div_ceil(GROUP_EDGE),
            1,
        );
    }
    // Our heap, root signature and pipeline replaced the title's bindings.
    state.after_foreign(cmd);
}

/// When DLSS Ray Reconstruction is actively denoising (`dlss::ray_reconstruction_active()`)
/// and `PEGASUS_OPT_RR_BYPASS_DENOISE` is on, bypasses redundant RAGE spatial shadow
/// denoisers so `nvngx_dlssd.dll` denoises crisp raw traced shadows directly.
///
/// Always returns `false` when RR is off (preserving Detour 7's 9-tap `/ 9.0` Poisson
/// denoiser completely untouched).
pub(crate) fn bypass_denoise_for_rr(
    cmd: &HostList,
    state: &mut crate::draw::State,
    shader_hash: &str,
) -> bool {
    let Some(kind) = rr_bypass_kind(
        crate::dlss::ray_reconstruction_active(),
        crate::perf_flags::opt_rr_bypass_denoise(),
        shader_hash,
    ) else {
        return false;
    };
    match kind {
        RrBypassKind::PoissonAtlas => {
            if DISABLED.get().is_some() {
                return false;
            }
            let Some((src, src_desc)) = bound_texture_2d(state, 128, false) else {
                return false;
            };
            let Some((dst, dst_desc)) = bound_texture_2d(state, 288, true) else {
                return false;
            };
            if src_desc.Format != DXGI_FORMAT_R8_UINT
                || dst_desc.Format != DXGI_FORMAT_R8_UINT
                || src_desc.Width != dst_desc.Width
                || src_desc.Height != dst_desc.Height
            {
                return false;
            }
            let Some(host) = crate::host::host() else {
                return false;
            };
            let Some(unpacker) = unpacker(&host.device) else {
                return false;
            };
            let Some(backup) = unpacker.backup_for_unpack(&host.device, &dst, &dst_desc) else {
                return false;
            };
            let src_layout = if Arc::ptr_eq(&src, &dst) {
                LAYOUT_UNORDERED_ACCESS
            } else {
                LAYOUT_GENERIC_READ
            };
            copy_texture(cmd, &backup, LAYOUT_COMMON, &src.texture, src_layout);
            dispatch_linear_unpack(cmd, state, host, unpacker, &backup, &dst, &dst_desc);
            if crate::diag_snapshot::is_recording() {
                crate::diag_snapshot::targets::capture_local_shadow_mask(cmd, &dst.texture);
            }
            if RR_BYPASS_POISSON.fetch_add(1, Relaxed) == 0 {
                tracing::info!(
                    shader = shader_hash,
                    width = dst_desc.Width,
                    height = dst_desc.Height,
                    "rr bypass: skipped Poisson shadow denoiser (direct raw-atlas unpack to linear 0..255)"
                );
            }
            true
        }
        RrBypassKind::LdsMask => {
            // `CS_DenoiseShadowMaskLDS*` binds `Uav s1+8` (`+32` bytes) as its input mask
            // (often aliasing `Uav s1+16` at `+64` bytes in-place); accept SRV fallback too.
            let Some((src, src_desc, src_is_uav)) = bound_texture_2d(state, 32, true)
                .map(|(t, d)| (t, d, true))
                .or_else(|| bound_texture_2d(state, 32, false).map(|(t, d)| (t, d, false)))
            else {
                return false;
            };
            let Some((dst, dst_desc)) = bound_texture_2d(state, 64, true) else {
                return false;
            };
            let in_place = Arc::ptr_eq(&src, &dst);
            let dims_and_fmt_match = src_desc.Format == dst_desc.Format
                && src_desc.Width == dst_desc.Width
                && src_desc.Height == dst_desc.Height;
            let Some(plan) = plan_lds_bypass(in_place, src_is_uav, dims_and_fmt_match) else {
                return false;
            };
            if let LdsBypassPlan::Copy { src_layout } = plan {
                copy_texture(
                    cmd,
                    &dst.texture,
                    LAYOUT_UNORDERED_ACCESS,
                    &src.texture,
                    src_layout,
                );
            }
            if RR_BYPASS_LDS.fetch_add(1, Relaxed) == 0 {
                tracing::info!(
                    shader = shader_hash,
                    in_place,
                    src_is_uav,
                    width = dst_desc.Width,
                    height = dst_desc.Height,
                    "rr bypass: bypassed redundant RAGE LDS shadow-mask denoiser"
                );
            }
            true
        }
    }
}

/// Called just after an indirect dispatch is recorded. For the denoiser, saves the packed atlas
/// it just wrote and rewrites the atlas as linear `0..255` for the lighting shaders.
pub(crate) fn unpack_after_denoise(
    cmd: &HostList,
    state: &mut crate::draw::State,
    shader_hash: &str,
) {
    if Role::of(shader_hash) != Some(Role::Denoise) || DISABLED.get().is_some() {
        return;
    }
    let Some((atlas, desc)) = bound_atlas(state, Role::Denoise) else {
        return;
    };
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(unpacker) = unpacker(&host.device) else {
        return;
    };
    let Some(backup) = unpacker.backup_for_unpack(&host.device, &atlas, &desc) else {
        return;
    };

    // Save the packed bytes first; the unpack then reads them from the backup.
    copy_texture(
        cmd,
        &backup,
        LAYOUT_COMMON,
        &atlas.texture,
        Role::Denoise.atlas_layout(),
    );
    dispatch_linear_unpack(cmd, state, host, unpacker, &backup, &atlas, &desc);
    if crate::diag_snapshot::is_recording() {
        crate::diag_snapshot::targets::capture_local_shadow_mask(cmd, &atlas.texture);
    }
    if UNPACKS.fetch_add(1, Relaxed) == 0 {
        tracing::info!(
            size = format_args!("{}x{}", desc.Width, desc.Height),
            "shadow atlas: unpacked to linear 0..255 after the Poisson denoise"
        );
    }
}

/// Periodic telemetry line for DLSS-RR redundant shadow-denoiser bypasses.
pub(crate) fn report_rr_bypass_line() {
    let poisson = RR_BYPASS_POISSON.load(Relaxed);
    let lds = RR_BYPASS_LDS.load(Relaxed);
    if poisson == 0 && lds == 0 {
        return;
    }
    tracing::info!(
        rr_bypass_poisson = poisson,
        rr_bypass_lds = lds,
        rr_hit_dist_passes = crate::rr::hit_distance_passes(),
        "rr bypass: shadow denoiser bypass telemetry"
    );
}

/// The unpack shader's arithmetic on the CPU, for tests.
#[cfg(test)]
fn unpack_2_6_to_linear_u8(packed: u8) -> u8 {
    if packed == 0 {
        return 0;
    }
    let s = f32::from(packed & 63) * (1.0f32 / 63.0f32);
    (s * s * 255.0f32 + 0.5f32) as u8
}

/// CPU mirror of the fixed denoiser's `2:6` atlas pack (`(min(k, 3) << 6) | min(63, round(63 * sqrt(sat(v))))`).
#[cfg(test)]
fn pack_2_6_shadow(sample_count: u8, value: f32) -> u8 {
    let clamped = if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let payload = ((63.0f32 * clamped.sqrt() + 0.5f32) as u32).min(63) as u8;
    ((sample_count.min(3)) << 6) | payload
}

#[cfg(test)]
mod tests {
    use super::{Role, RrBypassKind, pack_2_6_shadow, rr_bypass_kind, unpack_2_6_to_linear_u8};

    #[test]
    fn unpack_2_6_handles_sample_count_bits_and_endpoints() {
        // Fully shadowed with sample counts k=0..3 must all map to 0 (not 64/128/192).
        for k in 0u8..=3 {
            assert_eq!(unpack_2_6_to_linear_u8(k << 6), 0);
        }
        // Fully lit with sample counts k=0..3 must all map to 255 (not 63/127/191).
        for k in 0u8..=3 {
            assert_eq!(unpack_2_6_to_linear_u8((k << 6) | 63), 255);
        }
        // Monotonic across all 6-bit shadow payloads regardless of sample count k.
        for k in 0u8..=3 {
            let mut prev = 0u8;
            for m in 0u8..=63 {
                let v = unpack_2_6_to_linear_u8((k << 6) | m);
                assert!(v >= prev);
                prev = v;
            }
        }
        // Midpoint: sqrt(0.25) = 0.5 -> m = 32 -> ~66/255.
        let mid = unpack_2_6_to_linear_u8((3 << 6) | 32);
        assert!((65..=67).contains(&mid), "unexpected midpoint {mid}");
    }

    #[test]
    fn poisson_wide_penumbra_unnormalized_sum_wraps_twice_and_normalized_fix_is_monotonic() {
        // Reproduce the exact shipping bug in CS_DenoiseShadowMaskPoissonDisc: summing 9 taps
        // without dividing by 9 yields 0..189 in the low 6 bits, wrapping mod 64 at p = 1/9 and
        // p = 4/9 (two bright/dark radiating rings) and poisoning bits 6..7 (sample_count = 1..2).
        let mut buggy_wrap_drops = 0usize;
        let mut prev_buggy = 0u8;
        let mut poisoned_k_seen = false;
        let mut prev_fixed = 0u8;

        for step in 0..=200 {
            let p = step as f32 / 200.0;
            let sum9 = 9.0 * p;

            let buggy_packed = (63.0f32 * sum9.sqrt() + 0.5f32) as u8;
            if (buggy_packed >> 6) != 0 {
                poisoned_k_seen = true;
            }
            let buggy_unpacked = unpack_2_6_to_linear_u8(buggy_packed);
            if prev_buggy > 200 && buggy_unpacked < 50 {
                buggy_wrap_drops += 1;
            }
            prev_buggy = buggy_unpacked;

            let fixed_packed = pack_2_6_shadow(0, sum9 * (1.0f32 / 9.0f32));
            assert_eq!(fixed_packed >> 6, 0, "sample_count bits must stay 0");
            assert!((fixed_packed & 63) <= 63);
            let fixed_unpacked = unpack_2_6_to_linear_u8(fixed_packed);
            assert!(
                fixed_unpacked >= prev_fixed,
                "fixed unpack regressed at step {step}: {fixed_unpacked} < {prev_fixed}"
            );
            prev_fixed = fixed_unpacked;
        }

        assert_eq!(
            buggy_wrap_drops, 2,
            "un-normalized 9-tap sum must wrap twice"
        );
        assert!(
            poisoned_k_seen,
            "un-normalized 9-tap sum must overflow bits 6..7"
        );
        assert_eq!(prev_fixed, 255);
        // Out-of-range and NaN inputs must never overflow bits 6..7.
        assert_eq!(pack_2_6_shadow(0, 9.0), 63);
        assert_eq!(pack_2_6_shadow(2, f32::NAN), 2 << 6);
    }

    #[test]
    fn denoise_replacement_shaders_normalize_nine_tap_box_sum_and_clamp_payload() {
        let replace_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("shaders")
            .join("replace");
        for hash in ["b1eb5db361c10621", "c07823591d4c66c0"] {
            let path = replace_dir.join(format!("{hash}.compute.hlsl"));
            let src = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
            assert!(
                src.contains("* (1.0f / 9.0f)"),
                "{hash} must normalize its 9-tap wide-penumbra box sum by 1/9"
            );
            assert!(
                src.matches("min(63u,").count() >= 2,
                "{hash} must clamp the 6-bit shadow payload to 0..=63 on both stores"
            );
        }
    }

    #[test]
    fn roles_views_and_layouts() {
        assert_eq!(Role::of("b1eb5db361c10621"), Some(Role::Denoise));
        assert_eq!(Role::of("c07823591d4c66c0"), Some(Role::Denoise));
        for tracer in [
            "96ccb14ef981fd85",
            "0e64f14fae060d04",
            "002e93a6cc2aa355",
            "dbdbf36298727135",
            "07c93bfb77fecebb",
        ] {
            assert_eq!(Role::of(tracer), Some(Role::Tracer));
        }
        assert_eq!(Role::of("0000000000000000"), None);
        assert_eq!(Role::Denoise.atlas_dword(), 72);
        assert_eq!(Role::Tracer.atlas_dword(), 56);
        assert_eq!(Role::Denoise.atlas_layout(), super::LAYOUT_UNORDERED_ACCESS);
        assert_eq!(Role::Tracer.atlas_layout(), super::LAYOUT_GENERIC_READ);
    }

    #[test]
    fn rr_bypass_gate_strictly_requires_rr_active_and_flag_on() {
        // When RR is OFF, Detour 7 Poisson denoisers MUST never be bypassed.
        assert_eq!(rr_bypass_kind(false, true, "b1eb5db361c10621"), None);
        assert_eq!(rr_bypass_kind(false, true, "c07823591d4c66c0"), None);
        assert_eq!(rr_bypass_kind(false, true, "0ea6fac38d096770"), None);
        // When kill-switch is OFF, never bypass even with RR active.
        assert_eq!(rr_bypass_kind(true, false, "b1eb5db361c10621"), None);
        assert_eq!(rr_bypass_kind(true, false, "0ea6fac38d096770"), None);
        // When both RR active and flag ON, classify exact denoiser families only.
        assert_eq!(
            rr_bypass_kind(true, true, "b1eb5db361c10621"),
            Some(RrBypassKind::PoissonAtlas)
        );
        assert_eq!(
            rr_bypass_kind(true, true, "c07823591d4c66c0"),
            Some(RrBypassKind::PoissonAtlas)
        );
        assert_eq!(
            rr_bypass_kind(true, true, "0ea6fac38d096770"),
            Some(RrBypassKind::LdsMask)
        );
        assert_eq!(
            rr_bypass_kind(true, true, "a7ea75e2653e54d1"),
            Some(RrBypassKind::LdsMask)
        );
        // Never bypass tracers or GI screen-probe resolve shaders.
        assert_eq!(rr_bypass_kind(true, true, "34fb51b8a0312e82"), None);
        assert_eq!(rr_bypass_kind(true, true, "96ccb14ef981fd85"), None);
    }

    #[test]
    fn lds_bypass_plan_handles_in_place_uav_and_out_of_place_layouts() {
        use super::{LdsBypassPlan, plan_lds_bypass};
        // In-place UAV (`Uav s1+8 == Uav s1+16` on `0ea6fac38d096770`) skips with zero copy.
        assert_eq!(
            plan_lds_bypass(true, true, true),
            Some(LdsBypassPlan::InPlaceSkip)
        );
        // Out-of-place UAV uses `LAYOUT_UNORDERED_ACCESS` as copy source resting layout.
        assert_eq!(
            plan_lds_bypass(false, true, true),
            Some(LdsBypassPlan::Copy {
                src_layout: super::LAYOUT_UNORDERED_ACCESS,
            })
        );
        // Out-of-place SRV uses `LAYOUT_GENERIC_READ`.
        assert_eq!(
            plan_lds_bypass(false, false, true),
            Some(LdsBypassPlan::Copy {
                src_layout: super::LAYOUT_GENERIC_READ,
            })
        );
        // Out-of-place dimension/format mismatch refuses bypass cleanly.
        assert_eq!(plan_lds_bypass(false, true, false), None);
    }
}
