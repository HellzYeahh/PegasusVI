//! Local RT shadow atlas 2:6-packed -> linear 0..255 bridge (`rt_local_shadows >= medium`).
//!
//! In the title's `rt_local_shadows >= medium` ConstantCost RT local shadow
//! pipeline (`CB[0x88] & 1 == 0`), the ray tracers (`CS_TraceShadowRays_*`) and
//! Poisson-disc denoiser (`CS_DenoiseShadowMaskPoissonDisc`, `b1eb5db361c10621`)
//! pack each texel of the ping-ponged `R8_UINT` shadow atlas as 2:6
//! `(min(sample_count, 3) << 6) | uint(63.0 * sqrt(shadow) + 0.5)`, and the
//! next frame's tracers read the previous frame's atlas expecting that 2:6
//! encoding for temporal accumulation.
//!
//! However, the deferred lighting pixel shaders (`TL_PS_*`) read the same atlas
//! under `CB[0x88] & 1 == 0` as a plain linear `0..255` value (`float(v) / 255.0`),
//! turning fully-shadowed `k=3, s=0` texels (`192`) into `192/255 = 0.753` lit
//! and causing rigid `8x8` render-tile square shadow blocks wherever an atlas
//! tile is allocated next to uniform `0` shadow tiles.
//!
//! To preserve exact 2:6 temporal history while feeding linear `0..255` values
//! to all deferred lighting shaders without modifying translated title shaders:
//! 1. Right after `b1eb5db361c10621` writes the current frame's `R8_UINT` atlas
//!    (`Uav s1+72`, in `LAYOUT_UNORDERED_ACCESS`), copy the exact 2:6 bytes
//!    into a per-atlas backup texture and run a tiny compute pass that unpacks
//!    every non-zero texel in place to `round(sqr((b & 63) / 63.0) * 255.0)`.
//! 2. Right before the next frame's first ConstantCost RT shadow tracer reads
//!    that atlas (`Srv s1+56`, in host `LAYOUT_GENERIC_READ`), copy the saved
//!    2:6 backup back into the atlas once so temporal accumulation sees exact
//!    sample counts and quantized shadow history.
//!
//! When `rt_local_shadows = low` (`CB[0x88] & 1 == 1`), none of these shaders
//! execute, so this module allocates nothing and adds zero work.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::barriers::{
    ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, LAYOUT_COMMON, LAYOUT_GENERIC_READ,
    LAYOUT_UNORDERED_ACCESS,
};
use crate::descriptor::View;
use crate::host::HostList;
use crate::object::This;
use crate::resource::HostTexture;

/// `CS_DenoiseShadowMaskPoissonDisc_e4fc30f2_Wrapped` (writes 2:6 atlas at `Uav s1+72`).
const DENOISE_POISSON: &str = "b1eb5db361c10621";

/// ConstantCost RT local shadow tracers (read prev frame's 2:6 atlas at `Srv s1+56`).
const RT_TRACERS: [&str; 5] = [
    "96ccb14ef981fd85", // CS_TraceShadowRays_Eighth
    "0e64f14fae060d04", // CS_TraceShadowRays_Quarter
    "002e93a6cc2aa355", // CS_TraceShadowRays_Half
    "dbdbf36298727135", // CS_TraceShadowRays_FullAdaptive
    "07c93bfb77fecebb", // CS_TraceShadowRays_Full
];

/// Descriptor table offsets (in dwords, matching `draw.rs` `table_offset_dwords * 4`).
const DENOISE_ATLAS_UAV_DWORD: u64 = 72;
const TRACER_PREV_ATLAS_SRV_DWORD: u64 = 56;

/// Compute thread-group width/height for the unpack pass.
const BLOCK: u32 = 16;

/// Descriptor ring size (2 views per unpack dispatch: `t0` backup SRV, `u0` atlas UAV).
const VIEWS: u32 = 64;

/// Maximum per-atlas backups retained (the title ping-pongs 2 atlases).
const MAX_BACKUPS: usize = 4;

/// Subresource 0 range for enhanced barriers.
const FIRST: [u32; 6] = [0; 6];

/// Root constants: `[width, height]`.
const CONSTANTS: u32 = 2;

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

static GIVEN_UP: OnceLock<String> = OnceLock::new();
static UNPACKED: AtomicU64 = AtomicU64::new(0);
static RESTORED: AtomicU64 = AtomicU64::new(0);

fn give_up(why: String) {
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!(
            "shadow_atlas: 2:6 shadow atlas unpack disabled for the run: {why}"
        );
    }
}

struct BackupEntry {
    host: Weak<HostTexture>,
    width: u64,
    height: u32,
    format: DXGI_FORMAT,
    backup: ID3D12Resource,
    unpacked: bool,
    last_frame: u64,
}

struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    backups: Mutex<Vec<BackupEntry>>,
}

// SAFETY: D3D12 objects are free-threaded; mutable backup table is guarded by Mutex.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        Pass::new(device)
            .map_err(|e| give_up(format!("init failed ({e})")))
            .ok()
    })
    .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        use windows::core::s;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let range = |range_type, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: range_type,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        let ranges = [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1),
        ];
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
        let code = crate::host::compile(UNPACK_HLSL, s!("main"), s!("cs_5_1"))?;
        // SAFETY: descriptions point to live stack arrays and compiled bytecode;
        // D3D12 device calls create owned COM interfaces.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let pipeline: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })?;
            let views: ID3D12DescriptorHeap =
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: VIEWS,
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
                pipeline,
                backups: Mutex::new(Vec::new()),
            })
        }
    }

    fn get_or_create_backup(
        &self,
        device: &ID3D12Device,
        host_tex: &Arc<HostTexture>,
        desc: &D3D12_RESOURCE_DESC,
    ) -> Option<ID3D12Resource> {
        let frame = crate::frame::current();
        let mut backups = self.backups.lock().unwrap_or_else(|e| e.into_inner());
        // Drop backups whose title atlas has been released.
        backups.retain(|e| e.host.strong_count() > 0);
        if let Some(entry) = backups
            .iter_mut()
            .find(|e| e.host.upgrade().is_some_and(|h| Arc::ptr_eq(&h, host_tex)))
        {
            if (entry.width, entry.height, entry.format) == (desc.Width, desc.Height, desc.Format) {
                entry.unpacked = true;
                entry.last_frame = frame;
                return Some(entry.backup.clone());
            }
            backups.retain(|e| !e.host.upgrade().is_some_and(|h| Arc::ptr_eq(&h, host_tex)));
        }
        let made_desc = D3D12_RESOURCE_DESC {
            MipLevels: 1,
            Alignment: 0,
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..*desc
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain committed Texture2D creation in COMMON layout.
        let result = unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &made_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
        };
        let made = match (result, made) {
            (Ok(()), Some(t)) => t,
            (result, _) => {
                give_up(format!(
                    "backup texture ({}x{}, format {}: {result:?})",
                    desc.Width, desc.Height, desc.Format.0
                ));
                return None;
            }
        };
        crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
        if backups.len() >= MAX_BACKUPS
            && let Some(oldest) = backups
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_frame)
                .map(|(i, _)| i)
        {
            backups.swap_remove(oldest);
        }
        tracing::info!(
            size = format_args!("{}x{}", desc.Width, desc.Height),
            format = desc.Format.0,
            backups = backups.len() + 1,
            "shadow_atlas: allocated 2:6 shadow atlas backup for linear lighting unpack"
        );
        backups.push(BackupEntry {
            host: Arc::downgrade(host_tex),
            width: desc.Width,
            height: desc.Height,
            format: desc.Format,
            backup: made.clone(),
            unpacked: true,
            last_frame: frame,
        });
        Some(made)
    }

    fn take_unpacked_backup(
        &self,
        host_tex: &Arc<HostTexture>,
        desc: &D3D12_RESOURCE_DESC,
    ) -> Option<ID3D12Resource> {
        let mut backups = self.backups.lock().unwrap_or_else(|e| e.into_inner());
        let entry = backups
            .iter_mut()
            .find(|e| e.host.upgrade().is_some_and(|h| Arc::ptr_eq(&h, host_tex)))?;
        if !entry.unpacked
            || (entry.width, entry.height, entry.format) != (desc.Width, desc.Height, desc.Format)
        {
            return None;
        }
        entry.unpacked = false;
        entry.last_frame = crate::frame::current();
        Some(entry.backup.clone())
    }
}

fn copy_location(texture: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: borrowed pointer; `D3D12_TEXTURE_COPY_LOCATION` does not release it.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    }
}

fn is_plain_r8_uint(desc: &D3D12_RESOURCE_DESC) -> bool {
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.SampleDesc.Count == 1
        && desc.Format == DXGI_FORMAT_R8_UINT
}

/// Right before an indirect dispatch of a ConstantCost RT shadow tracer: if its
/// previous-frame shadow atlas (`Srv s1+56`) was unpacked to linear `0..255` for
/// the previous frame's lighting pass, restore the exact 2:6 bytes from backup
/// before the first tracer reads it.
pub(crate) fn restore_before_trace(
    list: &HostList,
    state: &crate::draw::State,
    shader_hash: &str,
) {
    if !RT_TRACERS.contains(&shader_hash) || GIVEN_UP.get().is_some() {
        return;
    }
    let Some(table1) = state.compute_table(1) else {
        return;
    };
    let Some(View::Shader(title_res, _)) =
        crate::descriptor::view(table1 + TRACER_PREV_ATLAS_SRV_DWORD * 4)
    else {
        return;
    };
    let Some(host_tex) = crate::resource::host_copy_made(title_res as This) else {
        return;
    };
    // SAFETY: live host resource.
    let desc = unsafe { host_tex.texture.GetDesc() };
    if !is_plain_r8_uint(&desc) {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(pass) = pass(&host.device) else {
        return;
    };
    let Some(backup) = pass.take_unpacked_backup(&host_tex, &desc) else {
        return;
    };
    let is_compute = list.is_compute_type();
    let atlas = &host_tex.texture;
    let [atlas_to_dst, atlas_to_read] = crate::barriers::around_for(
        atlas,
        FIRST,
        LAYOUT_GENERIC_READ,
        ACCESS_COPY_DEST,
        is_compute,
    );
    let [backup_to_src, backup_to_common] = crate::barriers::around_for(
        &backup,
        FIRST,
        LAYOUT_COMMON,
        ACCESS_COPY_SOURCE,
        is_compute,
    );
    let l = &list.list;
    // SAFETY: open command list; live resources kept on `list` below; valid subresource 0.
    unsafe {
        crate::barriers::record_textures(l, &[atlas_to_dst, backup_to_src]);
        l.CopyTextureRegion(&copy_location(atlas), 0, 0, 0, &copy_location(&backup), None);
        crate::barriers::record_textures(l, &[atlas_to_read, backup_to_common]);
    }
    list.keep(atlas);
    list.keep(&backup);
    if RESTORED.fetch_add(1, Relaxed) == 0 {
        tracing::info!(
            shader = shader_hash,
            size = format_args!("{}x{}", desc.Width, desc.Height),
            "shadow_atlas: restoring exact 2:6 shadow atlas history before RT local shadow trace"
        );
    }
}

/// Right after an indirect dispatch of `CS_DenoiseShadowMaskPoissonDisc`: back
/// up the exact 2:6 `R8_UINT` atlas (`Uav s1+72`) and unpack it in place to
/// linear `0..255` so deferred lighting (`TL_PS_*`) reads true shadow values.
pub(crate) fn unpack_after_denoise(
    list: &HostList,
    state: &mut crate::draw::State,
    shader_hash: &str,
) {
    if shader_hash != DENOISE_POISSON || GIVEN_UP.get().is_some() {
        return;
    }
    let Some(table1) = state.compute_table(1) else {
        return;
    };
    let Some(View::Unordered(title_res, _, _)) =
        crate::descriptor::view(table1 + DENOISE_ATLAS_UAV_DWORD * 4)
    else {
        return;
    };
    let Some(host_tex) = crate::resource::host_copy_made(title_res as This) else {
        return;
    };
    // SAFETY: live host resource.
    let desc = unsafe { host_tex.texture.GetDesc() };
    if !is_plain_r8_uint(&desc) {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(pass) = pass(&host.device) else {
        return;
    };
    let Some(backup) = pass.get_or_create_backup(&host.device, &host_tex, &desc) else {
        return;
    };
    let (width, height) = (desc.Width as u32, desc.Height);
    let slot = pass.next.fetch_add(1, Relaxed) % (VIEWS / 2) * 2;
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: pass.cpu + ((slot + at) * pass.step) as usize,
    };
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8_UINT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R8_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    };
    let is_compute = list.is_compute_type();
    let atlas = &host_tex.texture;
    let [atlas_to_src, atlas_to_uav] = crate::barriers::around_for(
        atlas,
        FIRST,
        LAYOUT_UNORDERED_ACCESS,
        ACCESS_COPY_SOURCE,
        is_compute,
    );
    let [backup_to_dst, backup_to_common] = crate::barriers::around_for(
        &backup,
        FIRST,
        LAYOUT_COMMON,
        ACCESS_COPY_DEST,
        is_compute,
    );
    let dims = [width, height];
    let l = &list.list;
    // SAFETY: open command list; our descriptor ring, root signature and pipeline
    // live for the process; `atlas` and `backup` are kept on `list` below.
    unsafe {
        host.device
            .CreateShaderResourceView(&backup, Some(&srv_desc), cpu(0));
        crate::shows::wrote(
            cpu(0),
            Some(&backup),
            "as shadow_atlas's 2:6 backup SRV",
        );
        host.device.CreateUnorderedAccessView(
            atlas,
            None::<&ID3D12Resource>,
            Some(&uav_desc),
            cpu(1),
        );
        crate::shows::wrote(
            cpu(1),
            Some(atlas),
            "as shadow_atlas's linear unpack UAV",
        );
        crate::barriers::record_textures(l, &[atlas_to_src, backup_to_dst]);
        l.CopyTextureRegion(&copy_location(&backup), 0, 0, 0, &copy_location(atlas), None);
        crate::barriers::record_textures(l, &[atlas_to_uav, backup_to_common]);
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pipeline);
        l.SetComputeRoot32BitConstants(0, CONSTANTS, dims.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(
            1,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            },
        );
        l.Dispatch(width.div_ceil(BLOCK), height.div_ceil(BLOCK), 1);
    }
    list.keep(atlas);
    list.keep(&backup);
    state.after_foreign(list);
    if UNPACKED.fetch_add(1, Relaxed) == 0 {
        tracing::info!(
            size = format_args!("{width}x{height}"),
            "shadow_atlas: unpacking 2:6 RT local shadow atlas to linear 0..255 after Poisson denoise"
        );
    }
}

/// CPU mirror of the HLSL 2:6 -> linear `0..255` unpack formula (for tests).
#[cfg(test)]
fn unpack_2_6_to_linear_u8(packed: u8) -> u8 {
    if packed == 0 {
        return 0;
    }
    let s = f32::from(packed & 63) * (1.0f32 / 63.0f32);
    (s * s * 255.0f32 + 0.5f32) as u8
}

#[cfg(test)]
mod tests {
    use super::unpack_2_6_to_linear_u8;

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
}
