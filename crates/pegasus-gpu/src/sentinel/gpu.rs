//! Clean-room D3D12 compute runtime for Augur Sentinel's 3-slot zero-stall tile reduction ring.
//!
//! Zero VRAM and zero PSO/buffer allocations occur while `sentinel::is_enabled()` is `false`.
//! Uses precompiled SM 6.6 DXIL (`sentinel_reduce_cs66.dxil`) with automatic `cs_5_1` fallback.

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common as dxgi;
use windows::core::s;

use super::detectors::{
    COLOR_TILE_COUNT, COLOR_TILES_X, COLOR_TILES_Y, GpuFrameReadback, MASK_TILE_COUNT,
    MASK_TILE_OFFSET, MASK_TILES_X, MASK_TILES_Y, PRE_TILE_OFFSET, TOTAL_TILE_SLOTS, TileStats,
};
use crate::barriers::{self, LAYOUT_UNORDERED_ACCESS};
use crate::host::{self, Host, HostList, transition};

/// Precompiled SM 6.6 DXIL binary compiled offline from `shaders/sentinel_reduce.hlsl`.
pub(crate) const SENTINEL_REDUCE_DXIL: &[u8] = include_bytes!("sentinel_reduce_cs66.dxil");

/// HLSL source for automatic `cs_5_1` D3DCompile fallback on older drivers/WARP.
pub(crate) const SENTINEL_REDUCE_HLSL: &str =
    include_str!("../../../../shaders/sentinel_reduce.hlsl");

const RING_SLOTS: usize = 3;
const POST_RING_SLOTS: usize = 4;
const CONST_DWORDS: u32 = 8;
const DESCS_PER_DISPATCH: u32 = 3; // t0 (color), t1 (mask), u0 (out tiles)
const HEAP_HALF_SLOTS: u32 = 96; // 32 dispatches/frame headroom per queue (MAIN vs PRESENT)
const HEAP_RING_SLOTS: u32 = HEAP_HALF_SLOTS * 2;
const SLOT_BYTES: u64 = (TOTAL_TILE_SLOTS * std::mem::size_of::<TileStats>()) as u64;
const POST_SLOT_BYTES: u64 = (COLOR_TILE_COUNT * std::mem::size_of::<TileStats>()) as u64;

static GPU_DISABLED: OnceLock<String> = OnceLock::new();

struct PostReadbackSlot {
    uav_buf: d3d12::ID3D12Resource,
    readback_buf: d3d12::ID3D12Resource,
    mapped_ptr: usize,
    /// When recorded on `Pegasus PRESENT` (DLSS-G / FSR-FG), the `present_fence` value
    /// signalled immediately after this list; `0` when recorded on `Pegasus MAIN`.
    present_fence: u64,
    /// `MAIN` fence value snapshot at record time (used when `present_fence == 0`).
    main_fence: u64,
    /// Monotonic post-write sequence so `rotate_and_poll_lagged` reads each retired post
    /// snapshot at most once without ever sharing buffers with `Pegasus MAIN`.
    write_seq: u64,
    pending_read: bool,
}

// SAFETY: D3D12 COM objects and persistent readback pointer are exclusively accessed under `GPU_RT`.
unsafe impl Send for PostReadbackSlot {}

impl Drop for PostReadbackSlot {
    fn drop(&mut self) {
        if self.mapped_ptr != 0 {
            // SAFETY: paired with persistent `Map(0, None, ...)` in `PostReadbackSlot::create`.
            unsafe { self.readback_buf.Unmap(0, None) };
            self.mapped_ptr = 0;
        }
    }
}

impl PostReadbackSlot {
    fn create(device: &d3d12::ID3D12Device, idx: usize) -> Result<Self, String> {
        let def_heap = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let rb_heap = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let uav_desc = d3d12::D3D12_RESOURCE_DESC {
            Dimension: d3d12::D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: POST_SLOT_BYTES,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: dxgi::DXGI_FORMAT_UNKNOWN,
            SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: d3d12::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: d3d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let rb_desc = d3d12::D3D12_RESOURCE_DESC {
            Flags: d3d12::D3D12_RESOURCE_FLAG_NONE,
            ..uav_desc
        };
        // SAFETY: creating dedicated post-upscale UAV + readback buffers isolated from MAIN slots.
        let (uav_buf, readback_buf, mapped_ptr) = unsafe {
            let mut uav: Option<d3d12::ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &def_heap,
                    d3d12::D3D12_HEAP_FLAG_NONE,
                    &uav_desc,
                    d3d12::D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut uav,
                )
                .map_err(|e| format!("sentinel post uav buf: {e}"))?;
            let uav = uav.ok_or_else(|| String::from("sentinel post uav buf null"))?;
            host::name(&uav, || format!("sentinel: post uav [{idx}]"));

            let mut rb: Option<d3d12::ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &rb_heap,
                    d3d12::D3D12_HEAP_FLAG_NONE,
                    &rb_desc,
                    d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .map_err(|e| format!("sentinel post readback buf: {e}"))?;
            let rb = rb.ok_or_else(|| String::from("sentinel post readback buf null"))?;
            host::name(&rb, || format!("sentinel: post readback [{idx}]"));

            let mut raw = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut raw))
                .map_err(|e| format!("sentinel post readback map: {e}"))?;
            (uav, rb, raw as usize)
        };
        Ok(Self {
            uav_buf,
            readback_buf,
            mapped_ptr,
            present_fence: 0,
            main_fence: 0,
            write_seq: 0,
            pending_read: false,
        })
    }

    fn read_tiles(&self) -> Vec<TileStats> {
        if self.mapped_ptr == 0 {
            return Vec::new();
        }
        // SAFETY: `mapped_ptr` points to `COLOR_TILE_COUNT` `TileStats` elements after GPU fence retirement.
        let slice = unsafe {
            std::slice::from_raw_parts(self.mapped_ptr as *const TileStats, COLOR_TILE_COUNT)
        };
        slice.to_vec()
    }
}

struct ReadbackSlot {
    uav_buf: d3d12::ID3D12Resource,
    readback_buf: d3d12::ID3D12Resource,
    mapped_ptr: usize,
    frame_seq: u64,
    qpc_ns: u64,
    cam_yaw_deg: f32,
    cam_pitch_deg: f32,
    reset_marker: bool,
    shadow_unpacks: u64,
    shadow_restores: u64,
    fence_value: u64,
    has_pre: bool,
    has_post: bool,
    has_mask: bool,
    pending_read: bool,
}

// SAFETY: D3D12 COM objects and persistent readback pointer are exclusively accessed under `GPU_RT`.
unsafe impl Send for ReadbackSlot {}

impl Drop for ReadbackSlot {
    fn drop(&mut self) {
        if self.mapped_ptr != 0 {
            // SAFETY: paired with persistent `Map(0, None, ...)` in `ReadbackSlot::create`.
            unsafe { self.readback_buf.Unmap(0, None) };
            self.mapped_ptr = 0;
        }
    }
}

impl ReadbackSlot {
    fn create(device: &d3d12::ID3D12Device, idx: usize) -> Result<Self, String> {
        let def_heap = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let rb_heap = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let uav_desc = d3d12::D3D12_RESOURCE_DESC {
            Dimension: d3d12::D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: SLOT_BYTES,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: dxgi::DXGI_FORMAT_UNKNOWN,
            SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: d3d12::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: d3d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let rb_desc = d3d12::D3D12_RESOURCE_DESC {
            Flags: d3d12::D3D12_RESOURCE_FLAG_NONE,
            ..uav_desc
        };
        // SAFETY: creating dedicated default UAV buffer and persistently-mapped readback buffer.
        let (uav_buf, readback_buf, mapped_ptr) = unsafe {
            let mut uav: Option<d3d12::ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &def_heap,
                    d3d12::D3D12_HEAP_FLAG_NONE,
                    &uav_desc,
                    d3d12::D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut uav,
                )
                .map_err(|e| format!("sentinel uav buf: {e}"))?;
            let uav = uav.ok_or_else(|| String::from("sentinel uav buf null"))?;
            host::name(&uav, || format!("sentinel: main uav [{idx}]"));

            let mut rb: Option<d3d12::ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &rb_heap,
                    d3d12::D3D12_HEAP_FLAG_NONE,
                    &rb_desc,
                    d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .map_err(|e| format!("sentinel readback buf: {e}"))?;
            let rb = rb.ok_or_else(|| String::from("sentinel readback buf null"))?;
            host::name(&rb, || format!("sentinel: main readback [{idx}]"));

            let mut raw = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut raw))
                .map_err(|e| format!("sentinel readback map: {e}"))?;
            (uav, rb, raw as usize)
        };
        Ok(Self {
            uav_buf,
            readback_buf,
            mapped_ptr,
            frame_seq: 0,
            qpc_ns: 0,
            cam_yaw_deg: 0.0,
            cam_pitch_deg: 0.0,
            reset_marker: false,
            shadow_unpacks: 0,
            shadow_restores: 0,
            fence_value: 0,
            has_pre: false,
            has_post: false,
            has_mask: false,
            pending_read: false,
        })
    }

    fn read_tiles(&self, offset: usize, count: usize) -> Vec<TileStats> {
        if self.mapped_ptr == 0 || offset + count > TOTAL_TILE_SLOTS {
            return Vec::new();
        }
        // SAFETY: `mapped_ptr` points to `TOTAL_TILE_SLOTS` `TileStats` elements after GPU fence retirement.
        let slice = unsafe {
            std::slice::from_raw_parts((self.mapped_ptr as *const TileStats).add(offset), count)
        };
        slice.to_vec()
    }
}

struct SentinelGpu {
    root_sig: d3d12::ID3D12RootSignature,
    pso: d3d12::ID3D12PipelineState,
    heap: d3d12::ID3D12DescriptorHeap,
    cpu_base: usize,
    gpu_base: u64,
    stride: u32,
    main_cursor: u32,
    post_desc_cursor: u32,
    /// Ring slots touched exclusively on `Pegasus MAIN` (`pre_upscale` + `local_shadow_mask`).
    slots: [ReadbackSlot; RING_SLOTS],
    active_slot: usize,
    /// Disjoint ring slots touched exclusively by `record_post_upscale_world` (`Pegasus PRESENT`
    /// under DLSS-G/FSR-FG, or `Pegasus MAIN` when FG is off) so `MAIN` and `PRESENT` never
    /// concurrently write the same `ID3D12Resource` (`D3D12_DEBUG #1047`).
    post_slots: [PostReadbackSlot; POST_RING_SLOTS],
    post_slot_cursor: usize,
    post_write_seq: u64,
}

// SAFETY: synchronized exclusively via `GPU_RT`.
unsafe impl Send for SentinelGpu {}

impl SentinelGpu {
    fn create(device: &d3d12::ID3D12Device) -> Result<Self, String> {
        let ranges = [
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 2,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 2,
            },
        ];
        let params = [
            host::root_constants(0, CONST_DWORDS),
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
        let rs_desc = d3d12::D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            Flags: d3d12::D3D12_ROOT_SIGNATURE_FLAG_NONE,
            ..Default::default()
        };
        // SAFETY: valid root signature description and live D3D12 device.
        let root_sig = unsafe {
            let mut blob: Option<ID3DBlob> = None;
            d3d12::D3D12SerializeRootSignature(
                &rs_desc,
                d3d12::D3D_ROOT_SIGNATURE_VERSION_1,
                &mut blob,
                None,
            )
            .map_err(|e| format!("sentinel root sig serialize: {e}"))?;
            let blob = blob.ok_or_else(|| String::from("sentinel root sig blob null"))?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            device
                .CreateRootSignature::<d3d12::ID3D12RootSignature>(0, bytes)
                .map_err(|e| format!("sentinel root sig create: {e}"))?
        };

        let make_pso = |bytecode: &[u8]| -> windows::core::Result<d3d12::ID3D12PipelineState> {
            // SAFETY: live root signature and bytecode slice during PSO creation.
            unsafe {
                let desc = d3d12::D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root_sig),
                    CS: d3d12::D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytecode.as_ptr().cast(),
                        BytecodeLength: bytecode.len(),
                    },
                    ..Default::default()
                };
                device.CreateComputePipelineState(&desc)
            }
        };

        let pso = make_pso(SENTINEL_REDUCE_DXIL).or_else(|sm66_err| {
            tracing::warn!(
                error = %sm66_err,
                "sentinel: SM 6.6 PSO failed; falling back to cs_5_1"
            );
            let fb = host::compile(SENTINEL_REDUCE_HLSL, s!("cs_sentinel_reduce"), s!("cs_5_1"))
                .map_err(|e| format!("sentinel cs_5_1 compile: {e}"))?;
            make_pso(&fb).map_err(|e| format!("sentinel cs_5_1 PSO: {e}"))
        })?;

        let heap_ty = d3d12::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let heap_desc = d3d12::D3D12_DESCRIPTOR_HEAP_DESC {
            Type: heap_ty,
            NumDescriptors: HEAP_RING_SLOTS,
            Flags: d3d12::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        // SAFETY: valid shader-visible descriptor heap creation.
        let (heap, cpu_base, gpu_base, stride) = unsafe {
            let h: d3d12::ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&heap_desc)
                .map_err(|e| format!("sentinel heap: {e}"))?;
            let cpu = h.GetCPUDescriptorHandleForHeapStart().ptr;
            let gpu = h.GetGPUDescriptorHandleForHeapStart().ptr;
            let inc = device.GetDescriptorHandleIncrementSize(heap_ty);
            (h, cpu, gpu, inc)
        };

        let slots = [
            ReadbackSlot::create(device, 0)?,
            ReadbackSlot::create(device, 1)?,
            ReadbackSlot::create(device, 2)?,
        ];
        let post_slots = [
            PostReadbackSlot::create(device, 0)?,
            PostReadbackSlot::create(device, 1)?,
            PostReadbackSlot::create(device, 2)?,
            PostReadbackSlot::create(device, 3)?,
        ];

        tracing::info!("sentinel: Augur Sentinel SM 6.6 tile reduction pipeline initialized");
        Ok(Self {
            root_sig,
            pso,
            heap,
            cpu_base,
            gpu_base,
            stride,
            main_cursor: 0,
            post_desc_cursor: 0,
            slots,
            active_slot: 0,
            post_slots,
            post_slot_cursor: 0,
            post_write_seq: 0,
        })
    }

    fn alloc_triple(&mut self, is_post: bool) -> (u32, d3d12::D3D12_GPU_DESCRIPTOR_HANDLE) {
        let (cursor, region_base) = if is_post {
            (&mut self.post_desc_cursor, HEAP_HALF_SLOTS)
        } else {
            (&mut self.main_cursor, 0)
        };
        if *cursor + DESCS_PER_DISPATCH > HEAP_HALF_SLOTS {
            *cursor = 0;
        }
        let base = region_base + *cursor;
        *cursor += DESCS_PER_DISPATCH;
        let gpu = d3d12::D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu_base + u64::from(base * self.stride),
        };
        (base, gpu)
    }

    fn cpu_handle(&self, slot: u32) -> d3d12::D3D12_CPU_DESCRIPTOR_HANDLE {
        d3d12::D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu_base + (slot * self.stride) as usize,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_reduce_into(
        &mut self,
        device: &d3d12::ID3D12Device,
        cmd: &d3d12::ID3D12GraphicsCommandList,
        src: &d3d12::ID3D12Resource,
        srv_fmt: dxgi::DXGI_FORMAT,
        mode: u32,
        tiles_x: u32,
        tiles_y: u32,
        out_offset: usize,
        num_elements: u32,
        white_thresh: f32,
        is_post: bool,
        uav_buf: d3d12::ID3D12Resource,
        rb_buf: d3d12::ID3D12Resource,
    ) -> Option<(d3d12::ID3D12Resource, d3d12::ID3D12Resource)> {
        // SAFETY: live D3D12 texture resource.
        let desc = unsafe { src.GetDesc() };
        if desc.Dimension != d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || desc.SampleDesc.Count != 1
            || desc.Width == 0
            || desc.Height == 0
        {
            return None;
        }
        let w = desc.Width as u32;
        let h = desc.Height;

        let (base, gpu_table) = self.alloc_triple(is_post);
        let srv0_cpu = self.cpu_handle(base);
        let srv1_cpu = self.cpu_handle(base + 1);
        let uav0_cpu = self.cpu_handle(base + 2);

        let tex_srv = d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: srv_fmt,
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
        let null_f4_srv = d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
            ..tex_srv
        };
        let null_u8_srv = d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: dxgi::DXGI_FORMAT_R8_UINT,
            ..tex_srv
        };
        let uav_desc = d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: dxgi::DXGI_FORMAT_UNKNOWN,
            ViewDimension: d3d12::D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: d3d12::D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: num_elements,
                    StructureByteStride: std::mem::size_of::<TileStats>() as u32,
                    ..Default::default()
                },
            },
        };

        // SAFETY: writing private shader-visible descriptors for live resources.
        unsafe {
            if mode == 0 {
                device.CreateShaderResourceView(src, Some(&tex_srv), srv0_cpu);
                device.CreateShaderResourceView(None, Some(&null_u8_srv), srv1_cpu);
            } else {
                device.CreateShaderResourceView(None, Some(&null_f4_srv), srv0_cpu);
                device.CreateShaderResourceView(src, Some(&tex_srv), srv1_cpu);
            }
            device.CreateUnorderedAccessView(&uav_buf, None, Some(&uav_desc), uav0_cpu);
        }

        let consts: [u32; CONST_DWORDS as usize] = [
            w,
            h,
            tiles_x,
            tiles_y,
            out_offset as u32,
            mode,
            white_thresh.to_bits(),
            0.015_f32.to_bits(),
        ];

        let copy_off = (out_offset * std::mem::size_of::<TileStats>()) as u64;
        let copy_len = ((tiles_x * tiles_y) as usize * std::mem::size_of::<TileStats>()) as u64;

        // SAFETY: open command list, private `uav_buf` resting in COMMON, private `rb_buf` in COPY_DEST.
        unsafe {
            cmd.ResourceBarrier(&[transition(
                &uav_buf,
                d3d12::D3D12_RESOURCE_STATE_COMMON,
                d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            cmd.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            cmd.SetComputeRootSignature(&self.root_sig);
            cmd.SetPipelineState(&self.pso);
            cmd.SetComputeRoot32BitConstants(0, CONST_DWORDS, consts.as_ptr().cast(), 0);
            cmd.SetComputeRootDescriptorTable(1, gpu_table);
            cmd.Dispatch(tiles_x, tiles_y, 1);
            cmd.ResourceBarrier(&[transition(
                &uav_buf,
                d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                d3d12::D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            cmd.CopyBufferRegion(&rb_buf, copy_off, &uav_buf, copy_off, copy_len);
            cmd.ResourceBarrier(&[transition(
                &uav_buf,
                d3d12::D3D12_RESOURCE_STATE_COPY_SOURCE,
                d3d12::D3D12_RESOURCE_STATE_COMMON,
            )]);
        }

        Some((uav_buf, rb_buf))
    }
}

static GPU_RT: Mutex<Option<SentinelGpu>> = Mutex::new(None);

fn with_gpu<R>(device: &d3d12::ID3D12Device, f: impl FnOnce(&mut SentinelGpu) -> R) -> Option<R> {
    if GPU_DISABLED.get().is_some() {
        return None;
    }
    let mut guard = GPU_RT.lock().unwrap_or_else(|p| p.into_inner());
    if guard.is_none() {
        match SentinelGpu::create(device) {
            Ok(rt) => *guard = Some(rt),
            Err(err) => {
                tracing::warn!(error = %err, "sentinel: GPU tile reduction unavailable; CPU ring stays active");
                let _ = GPU_DISABLED.set(err);
                return None;
            }
        }
    }
    guard.as_mut().map(f)
}

/// Drops all GPU ring buffers & PSO immediately when Sentinel is toggled OFF or before teardown.
pub(crate) fn release_resources() {
    let mut guard = GPU_RT.lock().unwrap_or_else(|p| p.into_inner());
    *guard = None;
}

/// Resolves a concrete non-typeless color SRV format and appropriate HDR/SDR white-clip threshold.
fn color_srv_and_threshold(
    res_fmt: dxgi::DXGI_FORMAT,
    fallback_fmt: dxgi::DXGI_FORMAT,
) -> (dxgi::DXGI_FORMAT, f32) {
    let (fmt, _) = crate::latewarp::resolve_srv_format(res_fmt, fallback_fmt);
    let white_thresh = match fmt {
        dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT
        | dxgi::DXGI_FORMAT_R11G11B10_FLOAT
        | dxgi::DXGI_FORMAT_R32G32B32A32_FLOAT => 4.0,
        _ => 0.98,
    };
    (fmt, white_thresh)
}

/// Dispatches 32x18 reduction on `pre_upscale_color` (already readable in `GENERIC_READ`/`SRV`
/// at upscaler dispatch time) without stalling or altering title layouts.
pub(crate) fn record_pre_upscale(cmd_list: &HostList, color: &d3d12::ID3D12Resource) {
    let _inq_span = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::SentinelReduce,
        "sentinel::record_pre_upscale",
        0,
    );
    let Some(host) = crate::host::host() else {
        return;
    };
    // SAFETY: live texture resource.
    let desc = unsafe { color.GetDesc() };
    let (srv_fmt, white_thresh) =
        color_srv_and_threshold(desc.Format, dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT);
    let d3d_cmd = cmd_list.d3d_list();
    let kept = with_gpu(&host.device, |rt| {
        let out = {
            let slot = &rt.slots[rt.active_slot];
            let uav = slot.uav_buf.clone();
            let rb = slot.readback_buf.clone();
            rt.dispatch_reduce_into(
                &host.device,
                d3d_cmd,
                color,
                srv_fmt,
                0,
                COLOR_TILES_X as u32,
                COLOR_TILES_Y as u32,
                PRE_TILE_OFFSET,
                TOTAL_TILE_SLOTS as u32,
                white_thresh,
                false,
                uav,
                rb,
            )
        };
        if out.is_some() {
            rt.slots[rt.active_slot].has_pre = true;
        }
        out
    })
    .flatten();
    if let Some((uav, rb)) = kept {
        cmd_list.keep(color);
        cmd_list.keep(&uav);
        cmd_list.keep(&rb);
    }
}

/// Dispatches 16x16 reduction on unpacked `local_shadow_mask` (`R8_UINT`), strictly bracketing
/// `UNORDERED_ACCESS -> SHADER_RESOURCE -> UNORDERED_ACCESS`.
pub(crate) fn record_local_shadow_mask(cmd_list: &HostList, atlas: &d3d12::ID3D12Resource) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let d3d_cmd = cmd_list.d3d_list();
    let compute = cmd_list.is_compute_type();
    let [into, back] = barriers::around_for(
        atlas,
        [0; 6],
        LAYOUT_UNORDERED_ACCESS,
        barriers::ACCESS_SHADER_RESOURCE,
        compute,
    );
    barriers::record_textures(d3d_cmd, &[into]);
    let kept = with_gpu(&host.device, |rt| {
        let out = {
            let slot = &rt.slots[rt.active_slot];
            let uav = slot.uav_buf.clone();
            let rb = slot.readback_buf.clone();
            rt.dispatch_reduce_into(
                &host.device,
                d3d_cmd,
                atlas,
                dxgi::DXGI_FORMAT_R8_UINT,
                1,
                MASK_TILES_X as u32,
                MASK_TILES_Y as u32,
                MASK_TILE_OFFSET,
                TOTAL_TILE_SLOTS as u32,
                0.5,
                false,
                uav,
                rb,
            )
        };
        if out.is_some() {
            rt.slots[rt.active_slot].has_mask = true;
        }
        out
    })
    .flatten();
    barriers::record_textures(d3d_cmd, &[back]);
    if let Some((uav, rb)) = kept {
        cmd_list.keep(atlas);
        cmd_list.keep(&uav);
        cmd_list.keep(&rb);
    }
}

/// Dispatches 32x18 reduction on the final pre-UI world surface during Present.
/// `world_tex` must already be readable as `NON_PIXEL_SHADER_RESOURCE` (or `src_state` provided).
pub(crate) fn record_post_upscale_world(
    host: &Host,
    cmd: &d3d12::ID3D12GraphicsCommandList,
    world_tex: &d3d12::ID3D12Resource,
    swap_fmt: dxgi::DXGI_FORMAT,
    src_state: Option<d3d12::D3D12_RESOURCE_STATES>,
    on_fg_present_queue: bool,
) -> Option<(d3d12::ID3D12Resource, d3d12::ID3D12Resource)> {
    let _inq_span = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::SentinelReduce,
        "sentinel::record_post_upscale",
        0,
    );
    // SAFETY: live world texture.
    let desc = unsafe { world_tex.GetDesc() };
    let (srv_fmt, white_thresh) = color_srv_and_threshold(desc.Format, swap_fmt);
    if let Some(st) = src_state
        && (st.0 & d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0) == 0
    {
        // SAFETY: open command list and valid resource transition.
        unsafe {
            cmd.ResourceBarrier(&[transition(
                world_tex,
                st,
                d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
    }
    let kept = with_gpu(&host.device, |rt| {
        let post_idx = rt.post_slot_cursor;
        let uav = rt.post_slots[post_idx].uav_buf.clone();
        let rb = rt.post_slots[post_idx].readback_buf.clone();
        let out = rt.dispatch_reduce_into(
            &host.device,
            cmd,
            world_tex,
            srv_fmt,
            0,
            COLOR_TILES_X as u32,
            COLOR_TILES_Y as u32,
            0,
            COLOR_TILE_COUNT as u32,
            white_thresh,
            true,
            uav,
            rb,
        );
        if out.is_some() {
            let present_next = if on_fg_present_queue {
                crate::dlssfg::present_fence_progress().0
            } else {
                0
            };
            let (main_sig, _) = host.main_fence_status();
            rt.post_write_seq = rt.post_write_seq.wrapping_add(1);
            let slot = &mut rt.post_slots[post_idx];
            slot.present_fence = present_next;
            slot.main_fence = main_sig;
            slot.write_seq = rt.post_write_seq;
            slot.pending_read = true;
            rt.post_slot_cursor = (post_idx + 1) % POST_RING_SLOTS;
        }
        out
    })
    .flatten();
    if let Some(st) = src_state
        && (st.0 & d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0) == 0
    {
        // SAFETY: restore caller's resource state cleanly.
        unsafe {
            cmd.ResourceBarrier(&[transition(
                world_tex,
                d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                st,
            )]);
        }
    }
    kept
}

/// Seals the active ring slot with frame metadata + fence stamp, advances to the next slot
/// (written 3 frames ago), and returns that lagged slot's `GpuFrameReadback` if its GPU fence
/// has retired (**ZERO `WaitForGpu` stall!**).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rotate_and_poll_lagged(
    host: &Host,
    frame_seq: u64,
    qpc_ns: u64,
    cam_yaw_deg: f32,
    cam_pitch_deg: f32,
    reset_marker: bool,
    shadow_unpacks: u64,
    shadow_restores: u64,
) -> Option<GpuFrameReadback> {
    let _inq_span = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::SentinelReduce,
        "sentinel::rotate_and_poll_lagged",
        frame_seq,
    );
    let mut guard = GPU_RT.lock().unwrap_or_else(|p| p.into_inner());
    let rt = guard.as_mut()?;

    // Stamp current active slot with current signalled MAIN fence.
    let (signalled_now, completed_now) = host.main_fence_status();
    let cur = &mut rt.slots[rt.active_slot];
    if cur.has_pre || cur.has_post || cur.has_mask {
        cur.frame_seq = frame_seq;
        cur.qpc_ns = qpc_ns;
        cur.cam_yaw_deg = cam_yaw_deg;
        cur.cam_pitch_deg = cam_pitch_deg;
        cur.reset_marker = reset_marker;
        cur.shadow_unpacks = shadow_unpacks;
        cur.shadow_restores = shadow_restores;
        cur.fence_value = signalled_now;
        cur.pending_read = true;
    }

    // Poll the oldest GPU-retired post-upscale slot from the isolated `post_slots` ring
    // (never shares resources with `Pegasus MAIN`).
    let (_, present_done) = crate::dlssfg::present_fence_progress();
    let retired_post_idx = rt
        .post_slots
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            s.pending_read
                && if s.present_fence != 0 {
                    present_done >= s.present_fence
                } else {
                    completed_now >= s.main_fence
                }
        })
        .min_by_key(|(_, s)| s.write_seq)
        .map(|(i, _)| i);
    let post_tiles = retired_post_idx.map(|idx| {
        let s = &mut rt.post_slots[idx];
        s.pending_read = false;
        s.read_tiles()
    });

    // Advance to the next MAIN slot (3 frames lagged).
    rt.active_slot = (rt.active_slot + 1) % RING_SLOTS;
    let next = &mut rt.slots[rt.active_slot];
    let mut ready: Option<GpuFrameReadback> = None;
    if next.pending_read && completed_now >= next.fence_value {
        ready = Some(GpuFrameReadback {
            frame_seq: next.frame_seq,
            qpc_ns: next.qpc_ns,
            cam_yaw_deg: next.cam_yaw_deg,
            cam_pitch_deg: next.cam_pitch_deg,
            reset_marker: next.reset_marker,
            shadow_unpacks: next.shadow_unpacks,
            shadow_restores: next.shadow_restores,
            pre_tiles: next
                .has_pre
                .then(|| next.read_tiles(PRE_TILE_OFFSET, COLOR_TILE_COUNT)),
            post_tiles,
            mask_tiles: next
                .has_mask
                .then(|| next.read_tiles(MASK_TILE_OFFSET, MASK_TILE_COUNT)),
        });
        next.pending_read = false;
    } else if let Some(post) = post_tiles {
        ready = Some(GpuFrameReadback {
            frame_seq,
            qpc_ns,
            cam_yaw_deg,
            cam_pitch_deg,
            reset_marker,
            shadow_unpacks,
            shadow_restores,
            pre_tiles: None,
            post_tiles: Some(post),
            mask_tiles: None,
        });
    }
    next.has_pre = false;
    next.has_post = false;
    next.has_mask = false;
    ready
}
