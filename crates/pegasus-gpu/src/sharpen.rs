//! PegasusVI unified upscaler sharpening controller (FSR RCAS + NVIDIA Image Scaling).
//!
//! Shares a single user sharpness slider (`0.0..=1.0`) across active upscalers:
//! FSR forwards the strength to its built-in RCAS pass (`crate::fsr`), while
//! DLSS runs a sharpen-only NVIDIA Image Scaling (NIS 1.0.3, MIT) compute pass
//! in linear HDR or SDR mode immediately after DLSS evaluation on the same list.

use std::ffi::c_void;
use std::sync::atomic::{self, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common as dxgi;
use windows::core::{Interface, s};

use crate::barriers as bar;
use crate::host::HostList;

static STRENGTH_BITS: atomic::AtomicU32 = atomic::AtomicU32::new(0);

/// Sets the desired sharpening strength (`0.0` = off, clamped to `0.0..=1.0`).
pub fn ask(amount: f64) {
    let clamped = if amount.is_finite() {
        amount.clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    STRENGTH_BITS.store(clamped.to_bits(), Ordering::Relaxed);
}

/// Returns the current sharpening strength (`0.0..=1.0`).
pub fn amount() -> f32 {
    f32::from_bits(STRENGTH_BITS.load(Ordering::Relaxed))
}

const NIS_MAIN_HLSL: &str = include_str!("nis/NIS_Main.hlsl");
const NIS_SCALER_H: &str = include_str!("nis/NIS_Scaler.h");

const NIS_TILE_DIM: u32 = 32;
const NIS_GROUP_THREADS: u32 = 128;
const SRV_UAV_RING_SLOTS: u32 = 64;
const SUBRESOURCE_ZERO: [u32; 6] = [0; 6];

static FAILED_REASON: OnceLock<String> = OnceLock::new();
static LAST_DLSS_FRAME: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static LAST_WAS_HDR: atomic::AtomicBool = atomic::AtomicBool::new(false);
static DISPATCH_COUNT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAGING_ALLOCS: atomic::AtomicU64 = atomic::AtomicU64::new(0);

fn disable_nis(reason: String) {
    if FAILED_REASON.set(reason.clone()).is_ok() {
        tracing::warn!(
            reason,
            "pegasus sharpen: NIS pass disabled for this session"
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct NisUniformBlock {
    k_detect_ratio: f32,
    k_detect_thres: f32,
    k_min_contrast: f32,
    k_ratio_norm: f32,
    k_contrast_boost: f32,
    k_eps: f32,
    k_sharp_start_y: f32,
    k_sharp_scale_y: f32,
    k_sharp_str_min: f32,
    k_sharp_str_scale: f32,
    k_sharp_lim_min: f32,
    k_sharp_lim_scale: f32,
    scale_xy: [f32; 2],
    dst_inv_dims: [f32; 2],
    src_inv_dims: [f32; 2],
    in_viewport: [u32; 4],
    out_viewport: [u32; 4],
    pad_tail: [f32; 2],
}

const NIS_CONST_DWORDS: u32 = (std::mem::size_of::<NisUniformBlock>() / 4) as u32;
const _: () = assert!(NIS_CONST_DWORDS == 28);

fn build_nis_uniforms(sharpness: f32, width: u32, height: u32, is_hdr: bool) -> NisUniformBlock {
    let centered = sharpness.clamp(0.0, 1.0) - 0.5;
    let (hi_scale, lo_scale, lim_scale) = if centered >= 0.0 {
        (1.25f32, 1.25f32, 1.25f32)
    } else {
        (1.75f32, 1.0f32, 1.0f32)
    };
    let (thres, min_c, max_c, start_y, end_y) = if is_hdr {
        (32.0 / 1024.0, 1.5, 5.0, 0.3, 0.5)
    } else {
        (64.0 / 1024.0, 2.0, 10.0, 0.45, 0.9)
    };
    let (s_min, s_max, l_min, l_max) = if is_hdr {
        (
            (0.4 + centered * lo_scale * 1.1).max(0.0),
            2.2 + centered * hi_scale * 1.8,
            (0.10 + centered * lim_scale * 0.28).max(0.06),
            0.6 + centered * lim_scale * 0.6,
        )
    } else {
        (
            (0.4 + centered * lo_scale * 1.2).max(0.0),
            1.6 + centered * hi_scale * 1.8,
            (0.14 + centered * lim_scale * 0.32).max(0.10),
            0.5 + centered * lim_scale * 0.6,
        )
    };
    let inv = [1.0 / width.max(1) as f32, 1.0 / height.max(1) as f32];
    NisUniformBlock {
        k_detect_ratio: 2.0 * 1127.0 / 1024.0,
        k_detect_thres: thres,
        k_min_contrast: min_c,
        k_ratio_norm: 1.0 / (max_c - min_c),
        k_contrast_boost: 1.0,
        k_eps: 1.0 / 255.0,
        k_sharp_start_y: start_y,
        k_sharp_scale_y: 1.0 / (end_y - start_y),
        k_sharp_str_min: s_min,
        k_sharp_str_scale: s_max - s_min,
        k_sharp_lim_min: l_min,
        k_sharp_lim_scale: l_max - l_min,
        scale_xy: [1.0, 1.0],
        dst_inv_dims: inv,
        src_inv_dims: inv,
        in_viewport: [0, 0, width, height],
        out_viewport: [0, 0, width, height],
        pad_tail: [0.0; 2],
    }
}

fn assemble_nis_source(is_hdr: bool) -> String {
    let hdr_bit = u8::from(is_hdr);
    let clamp_bit = u8::from(!is_hdr);
    let defines = format!(
        "#define NIS_SCALER 0\n#define NIS_HDR_MODE {hdr_bit}\n#define NIS_CLAMP_OUTPUT {clamp_bit}\n#define NIS_BLOCK_WIDTH {NIS_TILE_DIM}\n#define NIS_BLOCK_HEIGHT {NIS_TILE_DIM}\n#define NIS_THREAD_GROUP_SIZE {NIS_GROUP_THREADS}\n"
    );
    defines + &NIS_MAIN_HLSL.replacen("#include \"NIS_Scaler.h\"", NIS_SCALER_H, 1)
}

struct NisPipeline {
    heap: d3d12::ID3D12DescriptorHeap,
    cpu_base: usize,
    gpu_base: u64,
    stride: u32,
    ring_idx: atomic::AtomicU32,
    root_sig: d3d12::ID3D12RootSignature,
    psos: [OnceLock<Option<d3d12::ID3D12PipelineState>>; 2],
    scratch_tex: Mutex<Option<d3d12::ID3D12Resource>>,
}

// SAFETY: D3D12 COM objects and synchronized caches are thread-safe.
unsafe impl Send for NisPipeline {}
unsafe impl Sync for NisPipeline {}

fn acquire_nis(device: &d3d12::ID3D12Device) -> Option<&'static NisPipeline> {
    static INSTANCE: OnceLock<Option<NisPipeline>> = OnceLock::new();
    INSTANCE
        .get_or_init(|| {
            NisPipeline::create(device)
                .map_err(|err| disable_nis(format!("NIS heap/root signature ({err})")))
                .ok()
        })
        .as_ref()
}

fn supports_sample_and_uav_store(device: &d3d12::ID3D12Device, fmt: dxgi::DXGI_FORMAT) -> bool {
    let mut query = d3d12::D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: fmt,
        ..Default::default()
    };
    // SAFETY: valid format-support query buffer.
    let rc = unsafe {
        device.CheckFeatureSupport(
            d3d12::D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut query).cast(),
            std::mem::size_of_val(&query) as u32,
        )
    };
    rc.is_ok()
        && (query.Support1.0 & d3d12::D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0) != 0
        && (query.Support1.0 & d3d12::D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0) != 0
        && (query.Support2.0 & d3d12::D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0) != 0
}

impl NisPipeline {
    fn create(device: &d3d12::ID3D12Device) -> windows::core::Result<Self> {
        let heap_ty = d3d12::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let table_ranges = [
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 0u32,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0u32,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 1,
            },
        ];
        let root_params = [
            crate::host::root_constants(0, NIS_CONST_DWORDS),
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
        let static_sampler = d3d12::D3D12_STATIC_SAMPLER_DESC {
            Filter: d3d12::D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: d3d12::D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: d3d12::D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: d3d12::D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: d3d12::D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_ALL,
            ..Default::default()
        };
        let sig_desc = d3d12::D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: root_params.len() as u32,
            pParameters: root_params.as_ptr(),
            NumStaticSamplers: 1u32,
            pStaticSamplers: &static_sampler,
            Flags: d3d12::D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: valid device and live root signature descriptors.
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
                NumDescriptors: SRV_UAV_RING_SLOTS,
                Flags: d3d12::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            let heap: d3d12::ID3D12DescriptorHeap = device.CreateDescriptorHeap(&heap_desc)?;
            Ok(NisPipeline {
                cpu_base: heap.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu_base: heap.GetGPUDescriptorHandleForHeapStart().ptr,
                stride: device.GetDescriptorHandleIncrementSize(heap_ty),
                heap,
                ring_idx: atomic::AtomicU32::new(0),
                root_sig,
                psos: [OnceLock::new(), OnceLock::new()],
                scratch_tex: Mutex::new(None),
            })
        }
    }

    fn pso_for(
        &self,
        device: &d3d12::ID3D12Device,
        is_hdr: bool,
    ) -> Option<&d3d12::ID3D12PipelineState> {
        self.psos[usize::from(is_hdr)]
            .get_or_init(|| {
                let compiled =
                    crate::host::compile(&assemble_nis_source(is_hdr), s!("main"), s!("cs_5_1"));
                let bin = match compiled {
                    Ok(b) => b,
                    Err(err) => {
                        disable_nis(format!("NIS cs_5_1 compile hdr={is_hdr} ({err})"));
                        return None;
                    }
                };
                // SAFETY: live root signature and compiled shader bytecode during PSO creation.
                let pso_res = unsafe {
                    let desc = d3d12::D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&self.root_sig),
                        CS: d3d12::D3D12_SHADER_BYTECODE {
                            pShaderBytecode: bin.as_ptr().cast(),
                            BytecodeLength: bin.len(),
                        },
                        ..Default::default()
                    };
                    device.CreateComputePipelineState(&desc)
                };
                match pso_res {
                    Ok(p) => Some(p),
                    Err(err) => {
                        disable_nis(format!("NIS PSO hdr={is_hdr} ({err})"));
                        None
                    }
                }
            })
            .as_ref()
    }

    fn acquire_scratch(
        &self,
        device: &d3d12::ID3D12Device,
        out_desc: &d3d12::D3D12_RESOURCE_DESC,
        is_hdr: bool,
    ) -> Option<d3d12::ID3D12Resource> {
        let mut slot = self.scratch_tex.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(existing) = slot.as_ref() {
            // SAFETY: live D3D12 resource.
            let cur = unsafe { existing.GetDesc() };
            if cur.Width == out_desc.Width
                && cur.Height == out_desc.Height
                && cur.Format == out_desc.Format
            {
                return Some(existing.clone());
            }
        }
        if out_desc.Dimension != d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || out_desc.DepthOrArraySize != 1
            || out_desc.SampleDesc.Count != 1
        {
            disable_nis(format!("unsupported non-2D output shape: {out_desc:?}"));
            return None;
        }
        if !supports_sample_and_uav_store(device, out_desc.Format) {
            disable_nis(format!(
                "format {} lacks shader sample + typed UAV store",
                out_desc.Format.0
            ));
            return None;
        }
        let tex_desc = d3d12::D3D12_RESOURCE_DESC {
            MipLevels: 1,
            Alignment: 0,
            Layout: d3d12::D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: d3d12::D3D12_RESOURCE_FLAG_NONE,
            ..*out_desc
        };
        let heap_props = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut made: Option<d3d12::ID3D12Resource> = None;
        // SAFETY: valid default-heap texture creation.
        let hr = unsafe {
            device.CreateCommittedResource(
                &heap_props,
                d3d12::D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                d3d12::D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
        };
        let tex = match (hr, made) {
            (Ok(()), Some(res)) => res,
            (err, _) => {
                disable_nis(format!(
                    "scratch texture {}x{} fmt={} ({err:?})",
                    out_desc.Width, out_desc.Height, out_desc.Format.0
                ));
                return None;
            }
        };
        crate::hostmem::committed(crate::hostmem::HostPool::Sharpen, &heap_props, &tex);
        crate::residency::set_resource(device, &tex, crate::residency::Rank::Critical);
        STAGING_ALLOCS.fetch_add(1, Ordering::Relaxed);
        tracing::info!(
            width = out_desc.Width,
            height = out_desc.Height,
            format = out_desc.Format.0,
            hdr = is_hdr,
            sharpen_amt = amount(),
            "pegasus sharpen: allocated NIS scratch surface"
        );
        *slot = Some(tex.clone());
        Some(tex)
    }
}

/// Records the NIS sharpen-only pass onto `cmd_list` after DLSS writes `output_ptr`.
pub(crate) use record_nis_sharpen as record;

pub(crate) fn record_nis_sharpen(
    cmd_list: &HostList,
    draw_state: &mut crate::draw::State,
    output_ptr: *mut c_void,
    is_hdr: bool,
) {
    let active_xess = crate::dlss::active_backend() == crate::dlss::XESS;
    if !active_xess {
        LAST_DLSS_FRAME.store(crate::frame::frame_index().max(1), Ordering::Relaxed);
    }
    LAST_WAS_HDR.store(is_hdr, Ordering::Relaxed);

    let amt = amount();
    if amt <= 0.0 || FAILED_REASON.get().is_some() {
        return;
    }
    // SAFETY: borrowed host output texture valid for duration of this dispatch.
    let Some(out_tex) = (unsafe { d3d12::ID3D12Resource::from_raw_borrowed(&output_ptr) }) else {
        return;
    };
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(nis) = acquire_nis(&host.device) else {
        return;
    };
    let Some(pso) = nis.pso_for(&host.device, is_hdr) else {
        return;
    };
    // SAFETY: live D3D12 resource.
    let out_desc = unsafe { out_tex.GetDesc() };
    let Some(scratch) = nis.acquire_scratch(&host.device, &out_desc, is_hdr) else {
        return;
    };

    let (w, h) = (out_desc.Width as u32, out_desc.Height);
    let uniforms = build_nis_uniforms(amt, w, h, is_hdr);
    let base_slot = (nis.ring_idx.fetch_add(1, Ordering::Relaxed) % (SRV_UAV_RING_SLOTS / 2)) * 2;
    let cpu_slot = |off: u32| d3d12::D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: nis.cpu_base + ((base_slot + off) * nis.stride) as usize,
    };
    let gpu_table = d3d12::D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: nis.gpu_base + u64::from(base_slot * nis.stride),
    };

    let srv_desc = d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: out_desc.Format,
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
    let uav_desc = d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: out_desc.Format,
        ViewDimension: d3d12::D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: d3d12::D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    };
    let sub0 = |tex: &d3d12::ID3D12Resource| d3d12::D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: borrowed non-owning pointer for CopyTextureRegion.
        pResource: unsafe { std::mem::transmute_copy::<d3d12::ID3D12Resource, _>(tex) },
        Type: d3d12::D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: d3d12::D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };

    let [out_pre, out_post] = bar::around(
        out_tex,
        SUBRESOURCE_ZERO,
        bar::LAYOUT_UNORDERED_ACCESS,
        bar::ACCESS_COPY_SOURCE,
    );
    let [tmp_pre, tmp_post] = bar::around(
        &scratch,
        SUBRESOURCE_ZERO,
        bar::LAYOUT_COMMON,
        bar::ACCESS_COPY_DEST,
    );

    crate::cardzones::own(
        cmd_list,
        if active_xess {
            "layer: NIS sharpening of XeSS output"
        } else {
            "layer: NIS sharpening of DLSS's picture"
        },
    );
    #[cfg(feature = "diagnostics")]
    cmd_list.note_op(|| String::from("pegasus NIS sharpen pass on upscaled output"));

    let raw_list = cmd_list.d3d_list();
    // SAFETY: open command list, live output/scratch textures, static NIS heap/PSO/root signature.
    unsafe {
        host.device
            .CreateShaderResourceView(&scratch, Some(&srv_desc), cpu_slot(0));
        crate::shows::wrote(cpu_slot(0), Some(&scratch), "pegasus NIS scratch SRV");
        host.device.CreateUnorderedAccessView(
            out_tex,
            None::<&d3d12::ID3D12Resource>,
            Some(&uav_desc),
            cpu_slot(1),
        );
        crate::shows::wrote(cpu_slot(1), Some(out_tex), "pegasus NIS output UAV");

        crate::barriers::record_textures(raw_list, &[out_pre, tmp_pre]);
        raw_list.CopyTextureRegion(&sub0(&scratch), 0, 0, 0, &sub0(out_tex), None);
        crate::barriers::record_textures(raw_list, &[out_post, tmp_post]);

        raw_list.SetDescriptorHeaps(&[Some(nis.heap.clone())]);
        raw_list.SetComputeRootSignature(&nis.root_sig);
        raw_list.SetPipelineState(pso);
        raw_list.SetComputeRoot32BitConstants(0, NIS_CONST_DWORDS, (&raw const uniforms).cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, gpu_table);
        raw_list.Dispatch(w.div_ceil(NIS_TILE_DIM), h.div_ceil(NIS_TILE_DIM), 1);
    }

    cmd_list.keep(&scratch);
    draw_state.after_foreign(cmd_list);
    DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
}

/// Formats localized sharpener status for the settings overlay.
pub fn status_text() -> String {
    // settings menu sharpener badge
    let cur = amount();
    if cur <= 0.0 {
        return pegasus_core::i18n::text("status.sharpen_off").to_owned();
    }
    if let Some(reason) = FAILED_REASON.get() {
        return pegasus_core::i18n::format("status.sharpen_nis_failed", &[reason]);
    }
    let active_up = crate::dlss::active_backend();
    match active_up {
        crate::dlss::DLSS if LAST_DLSS_FRAME.load(Ordering::Relaxed) != 0 => {
            let hdr_active = LAST_WAS_HDR.load(Ordering::Relaxed);
            let range_label = match hdr_active {
                true => pegasus_core::i18n::text("status.sharpen_mode_hdr"),
                false => "SDR",
            };
            pegasus_core::i18n::format("status.sharpen_nis_mode", &[&range_label])
        }
        crate::dlss::DLSS => pegasus_core::i18n::text("status.sharpen_nis").to_owned(),
        crate::dlss::FSR => pegasus_core::i18n::text("status.sharpen_fsr").to_owned(),
        crate::dlss::XESS => pegasus_core::i18n::text("status.sharpen_xess").to_owned(),
        _ => pegasus_core::i18n::text("status.sharpen_title_unsupported").to_owned(),
    }
}

/// Emits periodic NIS sharpening telemetry (`feature = "diagnostics"`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    if LAST_DLSS_FRAME.load(Ordering::Relaxed) == 0 {
        return;
    }
    let passes = DISPATCH_COUNT.swap(0, Ordering::Relaxed) as f64 / frame_count.max(1.0);
    tracing::debug!(
        passes_per_frame = format_args!("{passes:.2}"),
        strength = format_args!("{:.2}", amount()),
        scratch_allocs = STAGING_ALLOCS.load(Ordering::Relaxed),
        disabled = FAILED_REASON.get().map_or("", String::as_str),
        "pegasus sharpen NIS summary"
    );
}
