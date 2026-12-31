//! Pipelines made from a pipeline-state stream: those with the depth
//! bounds test, which a graphics description has no field for, and mesh
//! pipelines, which only a stream can describe.
//!
//! A stream is written here as bytes: each subobject starts at an 8-byte
//! step with its type, its data follows at the data's own alignment (4
//! bytes in, or 8 for data holding pointers), and the next one starts at
//! the next 8-byte step. Bytes in between are zero.

use std::{mem::MaybeUninit, sync::OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use super::{TitleGraphics, cached_blob, host_blend};

/// A pipeline-state stream being written.
#[derive(Clone)]
pub(super) struct Stream {
    /// The bytes, in words for their alignment; the subobjects' own
    /// padding is copied in as it is, so they are only ever copied whole.
    words: Vec<MaybeUninit<u64>>,
    /// Bytes written so far, always a whole number of 8-byte steps.
    used_bytes: usize,
}

impl Stream {
    fn new() -> Stream {
        Stream {
            words: Vec::with_capacity(84),
            used_bytes: 0,
        }
    }

    /// Writes a subobject of type `kind` holding `data`.
    fn with<T: Copy>(mut self, kind: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, data: T) -> Stream {
        let start = self.used_bytes;
        let data_at = start + 4usize.next_multiple_of(align_of::<T>());
        let end = (data_at + size_of::<T>()).next_multiple_of(8);
        self.words.resize(end / 8, MaybeUninit::zeroed());
        let bytes = self.words.as_mut_ptr().cast::<u8>();
        // SAFETY: both writes fall inside the words just sized to `end`.
        unsafe {
            bytes.add(start).cast::<i32>().write_unaligned(kind.0);
            bytes.add(data_at).cast::<T>().write_unaligned(data);
        }
        self.used_bytes = end;
        self
    }

    /// Where the stream's bytes are, and how many there are.
    #[cfg(test)]
    pub(super) fn bytes(&self) -> (*const u8, usize) {
        (self.words.as_ptr().cast(), self.used_bytes)
    }

    /// A copy with one more subobject at the end: the cached pipeline
    /// `blob` from disk (see `pipeline::blobs`).
    pub(super) fn holding(&self, blob: Option<&[u8]>) -> Stream {
        self.clone().with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO,
            cached_blob(blob),
        )
    }

    /// Makes the pipeline the stream describes, from the cached blob
    /// named `name` when there is one (`pipeline::blobs`).
    pub(super) fn make(
        &self,
        device: &ID3D12Device,
        name: &str,
        label: &str,
        seh_guard_on: bool,
    ) -> windows::core::Result<ID3D12PipelineState> {
        let create = |device2: &ID3D12Device2| {
            super::super::blobs::pipeline(name, label, |blob| {
                let held;
                let stream = match blob {
                    None => self,
                    Some(_) => {
                        held = self.holding(blob);
                        &held
                    }
                };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    pPipelineStateSubobjectStream: stream.words.as_ptr().cast_mut().cast(),
                    SizeInBytes: stream.used_bytes,
                };
                super::super::seh_guard::create_pso_guarded_with_quarantine(
                    name,
                    label,
                    seh_guard_on,
                    blob.is_none(),
                    || {
                        // SAFETY: the stream holds whole subobjects, whose pointers
                        // point at data alive for the call, as does the blob.
                        unsafe { device2.CreatePipelineState(&desc) }
                    },
                )
            })
        };
        match kept_device2(device) {
            Some(kept) => create(kept),
            None => create(&device.cast::<ID3D12Device2>()?),
        }
    }
}

/// The `ID3D12Device2` of the device the first stream pipeline is made
/// on, asked of it once (none if it has none). Any other device (a test's
/// second one) gets `None`, and its caller asks it afresh. The kept
/// interface holds a reference on its device, so no other device can come
/// to have that address. D3D12 devices are free-threaded, which the binding
/// says by marking the interface `Send + Sync`.
pub(super) fn kept_device2(device: &ID3D12Device) -> Option<&'static ID3D12Device2> {
    static FIRST: OnceLock<(usize, Option<ID3D12Device2>)> = OnceLock::new();
    let address = device.as_raw() as usize;
    let (first, device2) = FIRST.get_or_init(|| (address, device.cast().ok()));
    (*first == address).then_some(device2.as_ref()).flatten()
}

/// The root signature as a stream holds it: its pointer, borrowed.
fn root_subobject(root: &ID3D12RootSignature) -> *mut std::ffi::c_void {
    root.as_raw()
}

/// A graphics pipeline with the depth bounds test on: the description `d`
/// as a stream, its depth state in the second form `depth` (the one with
/// the bounds test), the geometry stage last when there is one.
pub(super) fn depth_bounds(
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
) -> Stream {
    use D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE as STRIP_CUT;
    let formats = D3D12_RT_FORMAT_ARRAY {
        NumRenderTargets: d.NumRenderTargets,
        RTFormats: d.RTVFormats,
    };
    let stream = Stream::new()
        .with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            root_subobject(root),
        )
        .with(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS)
        .with(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS)
        .with(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState)
        .with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
            d.SampleMask,
        )
        .with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            d.RasterizerState,
        )
        .with(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth)
        .with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
            d.InputLayout,
        )
        .with(STRIP_CUT, d.IBStripCutValue)
        .with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            d.PrimitiveTopologyType,
        )
        .with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            formats,
        )
        .with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            d.DSVFormat,
        )
        .with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
            d.SampleDesc,
        );
    let stream = match d.GS.pShaderBytecode.is_null() {
        true => stream,
        false => stream.with(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
    };
    if d.Flags != D3D12_PIPELINE_STATE_FLAG_NONE {
        stream.with(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, d.Flags)
    } else {
        stream
    }
}

/// A mesh pipeline from the title's graphics state `g` (no input layout),
/// its depth state in the second form when the bounds test is on.
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader but its debug layer wants to agree with the shader's
/// output (message 1323); the translation only makes mesh shaders that
/// output triangles (`mesh_prologue` refuses the others).
#[cfg(test)]
pub(super) fn mesh(
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &TitleGraphics,
    sample_mask: u32,
    depth_bounds: bool,
) -> Stream {
    mesh_with_bias(root, ms, ps, g, sample_mask, depth_bounds, false)
}

/// As [`mesh`], optionally zeroing baked rasterizer depth bias and attaching
/// `D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS` via `FLAGS` subobject.
pub(super) fn mesh_with_bias(
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &TitleGraphics,
    sample_mask: u32,
    depth_bounds: bool,
    dynamic_depth_bias: bool,
) -> Stream {
    let front = Stream::new()
        .with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            root_subobject(root),
        )
        .with(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms)
        .with(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps)
        .with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND,
            host_blend(&g.blend, &g.targets),
        )
        .with(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask)
        .with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            g.rasterizer_for_host(dynamic_depth_bias),
        );
    let with_depth = if depth_bounds {
        front.with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
            g.depth1(),
        )
    } else {
        front.with(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth)
    };
    let depth_format: DXGI_FORMAT = g.depth_format;
    let stream = with_depth
        .with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            g.targets,
        )
        .with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            depth_format,
        )
        .with(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples)
        .with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        );
    if dynamic_depth_bias {
        stream.with(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS,
            D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS,
        )
    } else {
        stream
    }
}
