//! Keeping a console depth texture and its colour twin in step.
//!
//! The title reads and writes some depth textures as colour. The host cannot, so such a texture
//! gets a colour twin ([`crate::resource::Twin`]) and the two are copied into each other at the
//! barriers where the title changes how it uses them ([`record_twin_copy`]).
//!
//! A depth texture with a stencil plane cannot be copied that simply. Its stencil plane goes
//! through a buffer, and its depth plane has a twin of its own that no copy can feed: no host
//! colour format holds a 24-bit depth plane's bits. That twin is drawn into the depth plane
//! instead ([`record_plane_pass`]): one triangle covering each mip of each slice, whose pixel
//! shader returns the twin's texel as the depth, with the test "always" and the stencil off.
//!
//! A 16-bit twin holds whole steps of 1/65535, and the pass writes the step times the float
//! nearest 1/65535 (0x37800080). The title's tiled lighting computes the depth of the rectangles
//! it then draws with the test "equal" the same way (one class of materials per draw; its six
//! vertex shaders all multiply the class number by that constant), so pass and draw give the host
//! the same float and the host stores the same 24 bits. Dividing the step by 65535 would give
//! another float for 512 of the 65,536 steps (none below 257), and another 24-bit step for 127 of
//! them (none below 385).

use std::sync::PoisonError;

use crate::resource::{HostTexture, Twin};

use super::*;

/// Vertex shader: three corners of a triangle that covers the whole target.
const COVER_VS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
/// Pixel shader for a twin of 16-bit steps.
const STEPS_TO_DEPTH_PS: &str = r#"
Texture2DArray<uint> twin : register(t0);
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
/// Pixel shader for a twin of floats.
const FLOATS_TO_DEPTH_PS: &str = r#"
Texture2DArray<float> twin : register(t0);
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Size of the ring of shader-visible views the pass reads twins through.
///
/// shortcut: a view has to survive until its list has run on the card, and nothing checks that.
/// The pass runs for a handful of commands a frame, so the ring does not come round in time to
/// overwrite a view still in use.
const VIEW_RING: u32 = 256;

/// The DXGI formats this file names by number.
mod formats {
    /// R32 typeless: a twin of floats.
    pub(super) const R32_FLOAT: i32 = 41;
    /// R24G8 typeless and its depth-stencil view format.
    pub(super) const R24G8_TYPELESS: i32 = 44;
    pub(super) const D24_UNORM_S8_UINT: i32 = 45;
    /// R32G8X24 typeless and its depth-stencil view format.
    pub(super) const R32G8X24_TYPELESS: i32 = 19;
    pub(super) const D32_FLOAT_S8X24_UINT: i32 = 20;
    /// R16 typeless: a twin of 16-bit steps.
    pub(super) const R16_TYPELESS: i32 = 53;
    pub(super) const R16_UINT: i32 = 57;
}

/// Whether a twin in `format` holds 16-bit steps (otherwise floats).
fn twin_holds_steps(format: DXGI_FORMAT) -> bool {
    format.0 == formats::R16_TYPELESS
}

/// The format the pass reads a twin as.
fn twin_read_format(holds_steps: bool) -> DXGI_FORMAT {
    DXGI_FORMAT(match holds_steps {
        true => formats::R16_UINT,
        false => formats::R32_FLOAT,
    })
}

/// The format of the depth view the pass writes through: the depth-stencil format of the
/// texture's typeless family, or the texture's own format when it is already typed.
fn depth_view_format(texture: DXGI_FORMAT) -> DXGI_FORMAT {
    DXGI_FORMAT(match texture.0 {
        formats::R24G8_TYPELESS => formats::D24_UNORM_S8_UINT,
        formats::R32G8X24_TYPELESS => formats::D32_FLOAT_S8X24_UINT,
        typed => typed,
    })
}

/// The width and height of mip `mip` of a texture `width` by `height` at mip 0.
fn mip_extent(width: u64, height: u32, mip: u32) -> (u32, u32) {
    ((width >> mip).max(1) as u32, (height >> mip).max(1))
}

/// The pass's root signature and pipeline for one kind of twin and one depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

/// A pipeline the pass asked for, once: `None` when the host refused to make it.
struct BuiltPipeline {
    holds_steps: bool,
    depth_format: i32,
    pipeline: Option<PlanePipeline>,
}

/// What the pass draws with, made the first time it runs: a shader-visible heap used as a ring
/// of views, and the pipelines made so far.
struct PlaneDrawer {
    heap: ID3D12DescriptorHeap,
    heap_cpu: usize,
    heap_gpu: u64,
    view_stride: u32,
    /// Views handed out so far; the ring slot is this modulo [`VIEW_RING`].
    views_taken: AtomicU32,
    /// Few entries (kinds of twin times depth formats), so a list searched in order.
    built: Mutex<Vec<BuiltPipeline>>,
}

// SAFETY: D3D12 objects may be used from any thread; the rest is atomics and a mutex.
unsafe impl Send for PlaneDrawer {}
// SAFETY: as above.
unsafe impl Sync for PlaneDrawer {}

/// The process's drawer, or `None` without a host device or when its heap could not be made.
fn plane_drawer() -> Option<&'static PlaneDrawer> {
    static DRAWER: OnceLock<Option<PlaneDrawer>> = OnceLock::new();
    DRAWER.get_or_init(PlaneDrawer::start).as_ref()
}

impl PlaneDrawer {
    fn start() -> Option<PlaneDrawer> {
        let device = &host()?.device;
        let heap_type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let ring = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: heap_type,
            NumDescriptors: VIEW_RING,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        // SAFETY: a heap made from a complete description, then queries of it and the device.
        unsafe {
            let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&ring).ok()?;
            let heap_cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let heap_gpu = heap.GetGPUDescriptorHandleForHeapStart().ptr;
            let view_stride = device.GetDescriptorHandleIncrementSize(heap_type);
            Some(PlaneDrawer {
                heap,
                heap_cpu,
                heap_gpu,
                view_stride,
                views_taken: AtomicU32::new(0),
                built: Mutex::default(),
            })
        }
    }

    /// The pipeline for a twin of steps (`holds_steps`) or floats writing depth format
    /// `depth_format`. Made under the lock on first use and remembered, refusal included.
    fn pipeline_for(&self, holds_steps: bool, depth_format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut built = self.built.lock().unwrap_or_else(PoisonError::into_inner);
        let known = built
            .iter()
            .find(|entry| entry.holds_steps == holds_steps && entry.depth_format == depth_format.0);
        if let Some(entry) = known {
            return entry.pipeline.clone();
        }
        let pipeline = Self::build(holds_steps, depth_format)
            .inspect_err(|failure| {
                tracing::warn!(
                    error = %failure,
                    steps = holds_steps,
                    format = depth_format.0,
                    "depth planes: the pass that draws a plane from its twin could not be made; \
                     those planes are left as they are"
                );
            })
            .ok();
        built.push(BuiltPipeline {
            holds_steps,
            depth_format: depth_format.0,
            pipeline: pipeline.clone(),
        });
        pipeline
    }

    fn build(holds_steps: bool, depth_format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vertex = compile(COVER_VS, s!("corner"), s!("vs_5_1"))?;
        let pixel_source = match holds_steps {
            true => STEPS_TO_DEPTH_PS,
            false => FLOATS_TO_DEPTH_PS,
        };
        let pixel = compile(pixel_source, s!("plane"), s!("ps_5_1"))?;
        let bytecode = |blob: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: blob.as_ptr().cast(),
            BytecodeLength: blob.len(),
        };
        // One table with the twin's view at t0, seen by the pixel shader only.
        let twin_view = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
            // Register t0 in space 0.
            ..Default::default()
        };
        let table = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &twin_view,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        };
        // SAFETY: `twin_view` outlives the serialization that reads it through `table`; the
        // pipeline description points at the shader blobs and the root signature, all alive
        // through the call that reads it.
        unsafe {
            let root = root_signature_of(device, &[table])?;
            let description = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: bytecode(&vertex),
                PS: bytecode(&pixel),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written whatever was there; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: depth_format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let state: ID3D12PipelineState = device.CreateGraphicsPipelineState(&description)?;
            Ok((root, state))
        }
    }

    /// The next view slot of the ring, as CPU and GPU handles.
    fn next_view(&self) -> (D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE) {
        let slot = self.views_taken.fetch_add(1, Ordering::Relaxed) % VIEW_RING;
        let offset = slot * self.view_stride;
        let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.heap_cpu + offset as usize,
        };
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.heap_gpu + u64::from(offset),
        };
        (cpu, gpu)
    }
}

/// Records into `list` the pass that draws `plane`, the twin of `depth`'s depth plane, into that
/// plane. `depth` must be in the depth-write state and `plane` readable by pixel shaders.
///
/// The pass sets the list's descriptor heap, graphics root signature, pipeline, depth target,
/// viewport, scissor and topology and restores none of them: after it the list either records
/// nothing more of the title's or sets the title's state again (`HostList::take_plane_pass_state_left`).
pub(super) fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) {
    let (Some(host), Some(drawer)) = (host(), plane_drawer()) else {
        return;
    };
    // SAFETY: both resources are alive.
    let (depth_desc, plane_desc) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    let holds_steps = twin_holds_steps(plane_desc.Format);
    let depth_format = depth_view_format(depth_desc.Format);
    let Some((root, pipeline)) = drawer.pipeline_for(holds_steps, depth_format) else {
        return;
    };
    let slice_count = u32::from(depth_desc.DepthOrArraySize);
    let mip_count = u32::from(depth_desc.MipLevels);
    if slice_count == 0 || mip_count == 0 {
        return;
    }
    // What is the same for every subresource is bound once, ahead of the loop.
    // SAFETY: the list is open; the drawer's heap, root signature and pipeline live as long as
    // the process.
    unsafe {
        list.SetDescriptorHeaps(&[Some(drawer.heap.clone())]);
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pipeline);
        // Triangle list.
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(
            4,
        ));
    }
    let read_format = twin_read_format(holds_steps);
    for slice in 0..slice_count {
        for mip in 0..mip_count {
            let (view_cpu, view_gpu) = drawer.next_view();
            let twin_view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: read_format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let depth_view = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: depth_format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let depth_target = host.dsv(depth, Some(&depth_view));
            let (width, height) = mip_extent(depth_desc.Width, depth_desc.Height, mip);
            let whole_mip = D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: width as f32,
                Height: height as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            let whole_rect = RECT {
                left: 0,
                top: 0,
                right: width as i32,
                bottom: height as i32,
            };
            // SAFETY: the list is open, the view slot is the drawer's own, and every resource
            // and object named is alive (the drawer's for the whole process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&twin_view), view_cpu);
                crate::shows::wrote(view_cpu, Some(plane), "as the depth-plane pass's twin view");
                list.SetGraphicsRootDescriptorTable(0, view_gpu);
                list.OMSetRenderTargets(0, None, false, Some(&depth_target));
                list.RSSetViewports(&[whole_mip]);
                list.RSSetScissorRects(&[whole_rect]);
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The subresource indices a copy of the barrier range `range` touches, for a texture of
/// `mip_count` mips and `slice_count` slices, outside the whole-texture case. `range` is
/// `[first mip, mips, first slice, slices, ..]`; with no mips given, only `range[0]` is copied.
/// The range is clipped to the texture; slices outer, mips inner.
fn ranged_subresources(
    range: [u32; 6],
    mip_count: u32,
    slice_count: u32,
) -> impl Iterator<Item = u32> {
    let [first_mip, mips, first_slice, slices, ..] = range;
    let single = (mips == 0).then_some(first_mip);
    // With no mips given the slice range is empty: the single index above is all there is.
    let slice_end = match mips {
        0 => first_slice,
        _ => (first_slice + slices).min(slice_count),
    };
    // The mip end is worked out per slice, so an empty slice range never adds the mips up.
    let ranged = (first_slice..slice_end).flat_map(move |slice| {
        let mip_end = (first_mip + mips).min(mip_count);
        (first_mip..mip_end).map(move |mip| mip + slice * mip_count)
    });
    single.into_iter().chain(ranged)
}

/// Records into `list` a copy between depth texture `depth` and its colour twin, for the
/// subresources of `range` (a barrier's): into the twin when `colour`, back into the depth
/// texture otherwise. Twins of one size and format family are copied directly. The twin of a
/// stencil plane is copied whole, plane only, through the twin's buffer.
pub(super) fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &HostTexture,
    twin: &Twin,
    range: [u32; 6],
    colour: bool,
) {
    let [mip_count, slice_count, _] = depth.extent();
    let depth_texture = &depth.texture;
    let twin_texture = &twin.colour.texture;
    let (source, dest) = match colour {
        true => (depth_texture, twin_texture),
        false => (twin_texture, depth_texture),
    };
    // Counters 2 and 3: copies back into the depth texture, copies into the twin.
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: going to the colour side, the depth plane's own twin is not updated from the
    // plane (that would be a pass the other way round, the plane read by a shader into the twin
    // as target). Whatever draws and clears wrote to the plane since then would be missing from
    // that twin. In the title only the twin's pass writes that plane (the 192 draws using it
    // only test against it), so nothing is missing. Counted, to see if that changes.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let at_index = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: the pointer is borrowed; a copy location never releases it.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let Some(buffer) = &twin.through else {
        // SAFETY: the list is open; both textures are alive and have one shape.
        unsafe {
            if range == crate::barriers::WHOLE {
                list.CopyResource(dest, source);
            } else {
                for index in ranged_subresources(range, mip_count, slice_count) {
                    list.CopyTextureRegion(
                        &at_index(dest, index),
                        0,
                        0,
                        0,
                        &at_index(source, index),
                        None,
                    );
                }
            }
        }
        return;
    };
    // A stencil plane and its twin. Every mip and slice of the plane goes into the buffer, laid
    // out the way the host lays the plane out for copies, and then from the buffer into the
    // other texture, whole subresources both ways. In the depth texture the stencil plane's
    // subresources come after the depth plane's; the twin has only the one plane.
    let footprints = &*twin.through_rows;
    let per_plane = footprints.len() as u32;
    if per_plane == 0 {
        return;
    }
    let (source_base, dest_base) = match colour {
        true => (per_plane, 0),
        false => (0, per_plane),
    };
    let in_buffer = |footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as for `at_index`.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *footprint,
        },
    };
    let resting = D3D12_RESOURCE_STATE_COMMON;
    let filling = D3D12_RESOURCE_STATE_COPY_DEST;
    let draining = D3D12_RESOURCE_STATE_COPY_SOURCE;
    // SAFETY: the list is open and every resource alive; the buffer was made to hold all these
    // footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(buffer, resting, filling)]);
        for (index, footprint) in (source_base..).zip(footprints) {
            list.CopyTextureRegion(
                &in_buffer(footprint),
                0,
                0,
                0,
                &at_index(source, index),
                None,
            );
        }
        list.ResourceBarrier(&[transition(buffer, filling, draining)]);
        for (index, footprint) in (dest_base..).zip(footprints) {
            list.CopyTextureRegion(&at_index(dest, index), 0, 0, 0, &in_buffer(footprint), None);
        }
        list.ResourceBarrier(&[transition(buffer, draining, resting)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn twin_formats_and_depth_views() {
        assert!(twin_holds_steps(DXGI_FORMAT(53)));
        assert!(!twin_holds_steps(DXGI_FORMAT(39)));
        assert_eq!(twin_read_format(true), DXGI_FORMAT(57));
        assert_eq!(twin_read_format(false), DXGI_FORMAT(41));
        assert_eq!(depth_view_format(DXGI_FORMAT(44)), DXGI_FORMAT(45));
        assert_eq!(depth_view_format(DXGI_FORMAT(19)), DXGI_FORMAT(20));
        // Formats already typed are kept.
        for typed in [40, 45, 55, 20] {
            assert_eq!(depth_view_format(DXGI_FORMAT(typed)), DXGI_FORMAT(typed));
        }
    }

    #[test]
    fn mip_extents_stop_at_one() {
        assert_eq!(mip_extent(1920, 1080, 0), (1920, 1080));
        assert_eq!(mip_extent(1920, 1080, 3), (240, 135));
        assert_eq!(mip_extent(1920, 1080, 11), (1, 1));
        assert_eq!(mip_extent(8, 2, 2), (2, 1));
    }

    #[test]
    fn ranged_copies_visit_slices_then_mips_clipped_to_the_texture() {
        let indices = |range, mips, slices| -> Vec<u32> {
            ranged_subresources(range, mips, slices).collect()
        };
        // No mips given: only the first index, whatever the rest says.
        assert_eq!(indices([5, 0, 0, 0, 0, 0], 4, 2), [5]);
        assert_eq!(indices([2, 0, 1, 3, 0, 0], 4, 2), [2]);
        // Mips 1..3 of slices 0..2 of a texture of 4 mips and 2 slices.
        assert_eq!(indices([1, 2, 0, 2, 0, 0], 4, 2), [1, 2, 5, 6]);
        // Asking past the end is clipped.
        assert_eq!(indices([3, 5, 1, 9, 0, 0], 4, 2), [7]);
        // Mips given but no slices: nothing.
        assert_eq!(indices([0, 2, 0, 0, 0, 0], 4, 2), Vec::<u32>::new());
    }

    #[test]
    fn shaders_are_the_shipped_text() {
        // The HLSL is fixed; these lines are what the pass's arithmetic relies on.
        assert!(STEPS_TO_DEPTH_PS.contains("asfloat(0x37800080)"));
        assert!(COVER_VS.contains("float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0"));
        assert!(FLOATS_TO_DEPTH_PS.contains("return twin.Load(int4(int2(p.xy), 0, 0));"));
    }
}
