//! Null descriptors: what a slot holds when its view cannot be made, or
//! holds no view. A null of the wrong kind is not harmless (a null 2D view
//! where a shader reads a buffer, or a typed null under a raw handle, is a
//! mismatch GPU-based validation reports and the hardware does not always
//! survive), so each null takes the shape of the view it stands for.

use std::sync::OnceLock;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::View;
use super::classify::{BUFFER, buffer_fields, object_is_buffer, plain};
use crate::host::host;

/// The null a title slot holds, kept per slot so that the same null is not
/// written twice (`super::Records::null`). `NOT_NULL` also covers the
/// nulls shaped after a texture view, which are never skipped.
pub(super) mod kind {
    pub(in super::super) const NOT_NULL: u8 = 0;
    pub(in super::super) const CONSTANTS: u8 = 1;
    pub(in super::super) const BUFFER_READ: u8 = 2;
    pub(in super::super) const BUFFER_TYPED_WRITE: u8 = 3;
    /// What every view slot holds once its heap is made (`null_view`).
    pub(in super::super) const PLAIN: u8 = 4;
    pub(in super::super) const BUFFER_RAW_WRITE: u8 = 5;
}

/// The null that stands for a view.
enum Shape {
    /// A null constant view.
    Constants,
    /// A raw buffer view of nothing.
    BufferRead,
    /// An unordered buffer view of nothing, raw or typed as the view is.
    BufferWrite { raw: bool },
    /// An unordered texture view of nothing, of the title's dimension.
    TextureWrite(Option<u32>),
    /// A shader texture view of nothing shaped after the title's words.
    TextureRead([u32; 10]),
    /// A plain 2D view of nothing.
    Plain,
}

/// Whether an unordered buffer view's null is raw: it is unless the view is
/// typed with a format. Raw and structured views are made raw on the host
/// (`super::bufview`) and translated shaders read untyped buffers through
/// raw handles; a view with no description counts as raw, as most buffer
/// reads are.
pub(super) fn raw_write(view: &View) -> bool {
    buffer_fields(view).is_none_or(|fields| !fields.typed() || fields.format == 0)
}

fn shape(view: &View) -> Shape {
    // The title's description says buffer, or the object is one.
    let buffer_words = |words: &Option<[u32; 10]>| words.is_some_and(|w| w[1] == BUFFER);
    match view {
        View::Constant(..) => Shape::Constants,
        View::Shader(object, words) if object_is_buffer(*object) || buffer_words(words) => {
            Shape::BufferRead
        }
        View::Shader(_, Some(words)) => Shape::TextureRead(*words),
        View::Unordered(object, _, words) if object_is_buffer(*object) || buffer_words(words) => {
            Shape::BufferWrite {
                raw: raw_write(view),
            }
        }
        View::Unordered(_, _, words) => Shape::TextureWrite(words.map(|w| w[1])),
        View::Placed(false, resource, _) if resource[0] == BUFFER => Shape::BufferRead,
        View::Placed(false, _, words) => Shape::TextureRead(plain(words)),
        View::Placed(true, resource, _) if resource[0] == BUFFER => Shape::BufferWrite {
            raw: raw_write(view),
        },
        View::Placed(true, _, words) => Shape::TextureWrite(Some(words[1])),
        View::Shader(_, None) | View::Sampler(_) | View::ConsoleSampler(_) => Shape::Plain,
    }
}

/// The [`kind`] of the null that stands for `view`.
pub(super) fn kind_for(view: &View) -> u8 {
    match shape(view) {
        Shape::Constants => kind::CONSTANTS,
        Shape::BufferRead => kind::BUFFER_READ,
        Shape::BufferWrite { raw } => write_kind(raw),
        Shape::TextureWrite(_) | Shape::TextureRead(_) | Shape::Plain => kind::NOT_NULL,
    }
}

/// The kind of an unordered buffer null: raw and typed ones differ.
pub(super) fn write_kind(raw_view: bool) -> u8 {
    if raw_view {
        kind::BUFFER_RAW_WRITE
    } else {
        kind::BUFFER_TYPED_WRITE
    }
}

/// Writes at `slot` the null that stands for `view`, for a slot whose view
/// the host cannot make: reads of it give zeros and writes are dropped.
pub(in super::super) fn null_for(view: &View, slot: D3D12_CPU_DESCRIPTOR_HANDLE) {
    if host().is_none() {
        return;
    }
    match shape(view) {
        Shape::Constants => {
            let Some(host) = host() else { return };
            // A zero location makes a null constant view.
            let empty = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of one of our heaps.
            unsafe { host.device.CreateConstantBufferView(Some(&empty), slot) };
            crate::shows::wrote(slot, None, "null");
        }
        Shape::BufferRead => null_buffer_view(slot),
        Shape::BufferWrite { raw } => null_unordered(&buffer_write_desc(raw), slot),
        Shape::TextureWrite(dimension) => null_unordered(&texture_write_desc(dimension), slot),
        Shape::TextureRead(words) => null_like(&words, slot),
        Shape::Plain => null_view(slot),
    }
}

/// An unordered view of nothing with `desc` at `slot`.
fn null_unordered(desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC, slot: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    // SAFETY: a slot of one of our heaps; a description makes a view of no
    // resource legal.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(desc),
            slot,
        )
    };
    crate::shows::wrote(slot, None, "null");
}

/// A raw shader view of `count` dwords from dword `first`.
pub(super) fn raw_read_desc(first: u64, count: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Format: DXGI_FORMAT_R32_TYPELESS,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        NumElements: count,
        FirstElement: first,
        StructureByteStride: 0,
    };
    desc
}

/// A raw unordered view of `count` dwords from dword `first`.
pub(super) fn raw_write_desc(first: u64, count: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Format: DXGI_FORMAT_R32_TYPELESS,
        ..Default::default()
    };
    desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
        NumElements: count,
        FirstElement: first,
        ..Default::default()
    };
    desc
}

/// The unordered buffer view of nothing that stands for a view: raw (one
/// dword) or typed, as the view's own would be. GPU-based validation
/// reports a typed null under a raw handle ("UAV Dimension Expected:
/// RawBuffer, UAV Dimension In Descriptor: TypedBuffer").
pub(super) fn buffer_write_desc(raw_view: bool) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    if raw_view {
        return raw_write_desc(0, 1);
    }
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Format: DXGI_FORMAT_R32_UINT,
        ..Default::default()
    }
}

/// An empty unordered texture view matching the title's dimension when it
/// is 1D, a 1D or 2D array, or 3D, and 2D otherwise. GPU-based validation
/// flags a 2D null bound where a shader writes a 3D texture; the wind
/// simulation's CS_CopyWindFieldBeforeUpdateWithSmooth did exactly that.
pub(super) fn texture_write_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let named = dimension.map_or(D3D12_UAV_DIMENSION_UNKNOWN, |d| {
        D3D12_UAV_DIMENSION(d as i32)
    });
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ..Default::default()
    };
    desc.ViewDimension = match named {
        D3D12_UAV_DIMENSION_TEXTURE1D => named,
        D3D12_UAV_DIMENSION_TEXTURE1DARRAY => {
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
            named
        }
        D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
            named
        }
        D3D12_UAV_DIMENSION_TEXTURE3D => {
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
            named
        }
        _ => D3D12_UAV_DIMENSION_TEXTURE2D,
    };
    desc
}

/// A shader buffer view of nothing at `slot`: raw, as translated shaders read
/// most buffers.
pub(super) fn null_buffer_view(slot: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = raw_read_desc(0, 1);
    // SAFETY: a slot of one of our heaps; a description makes a view of no
    // resource legal.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), slot)
    };
    crate::shows::wrote(slot, None, "null");
}

/// A shader texture view of nothing at `slot`, of the dimension the title's
/// description `words` names, with one level, one slice or cube and plane
/// 0 (fields a null view still has checked); the plain null for a
/// description that names no texture dimension.
fn null_like(words: &[u32; 10], slot: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let dim_code = words[1];
    if !(2..=10).contains(&dim_code) {
        return null_view(slot);
    }
    let Some(host) = host() else { return };
    // In the host's words: the level count sits in the sixth word for every
    // dimension but multisampled ones, which have none (6) or count their
    // slices there (7); arrays and cube arrays count one more thing in the
    // eighth.
    let mut shaped = [0u32; 10];
    shaped[1] = dim_code;
    match dim_code {
        6 => {}
        3 | 5 | 10 => {
            shaped[5] = 1;
            shaped[7] = 1;
        }
        _ => shaped[5] = 1,
    }
    let mut desc = super::bufview::srv_desc(&shaped);
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    // SAFETY: a slot of one of our heaps; a description makes a view of no
    // resource legal.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), slot)
    };
    crate::shows::wrote(slot, None, "null");
}

/// The plain null at `slot`: a 2D view of nothing, one level, which reads
/// zeros. Slots with no view at all (their kind unknown) get it too; null
/// buffer views there did not stop the world's low-address page faults, so
/// they were not the cause.
pub(in super::super) fn null_view(slot: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    desc.Anonymous.Texture2D = D3D12_TEX2D_SRV {
        MipLevels: 1,
        ..Default::default()
    };
    // SAFETY: a slot of one of our heaps; a description makes a view of no
    // resource legal.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), slot)
    };
    crate::shows::wrote(slot, None, "null");
}

/// A plain point sampler at `slot`, for sampler slots with nothing to show.
pub(super) fn null_sampler(slot: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let clamp = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    let point = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: clamp,
        AddressV: clamp,
        AddressW: clamp,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        MaxAnisotropy: 1,
        ..Default::default()
    };
    // SAFETY: a slot of one of our sampler heaps.
    unsafe { host.device.CreateSampler(&point, slot) };
}

/// Writes a D3D12-valid typed null descriptor at `slot` matching a promoted
/// `space2` binding's `(kind, dxil_shape)` contract so unbound/freed conditional
/// slots read zeros (or discard writes) without triggering a baseline PSO fallback.
pub(super) fn null_promoted(
    kind: pegasus_shader::emit::PromotedKind,
    dxil_shape: u32,
    slot: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let Some(host) = host() else { return };
    match kind {
        pegasus_shader::emit::PromotedKind::Cbv => {
            let empty = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: `slot` is an owned dynamic slot in this heap.
            unsafe { host.device.CreateConstantBufferView(Some(&empty), slot) };
            crate::shows::wrote(slot, None, "null promoted cbv");
        }
        pegasus_shader::emit::PromotedKind::RawCbvSrv => {
            // RawCbvSrv is Root-Only (never placed in a PromotedTable), but keep a valid
            // R32_TYPELESS raw buffer null SRV for strict exhaustiveness.
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: 1,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            // SAFETY: `slot` is an owned dynamic slot and `desc` defines a valid null raw SRV.
            unsafe {
                host.device
                    .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), slot)
            };
            crate::shows::wrote(slot, None, "null promoted raw cbv srv");
        }
        pegasus_shader::emit::PromotedKind::Srv => {
            let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                ..Default::default()
            };
            match dxil_shape {
                1 => {
                    desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
                    desc.Anonymous.Texture1D = D3D12_TEX1D_SRV {
                        MipLevels: 1,
                        ..Default::default()
                    };
                }
                4 => {
                    desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                    desc.Anonymous.Texture3D = D3D12_TEX3D_SRV {
                        MipLevels: 1,
                        ..Default::default()
                    };
                }
                5 => {
                    desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
                    desc.Anonymous.TextureCube = D3D12_TEXCUBE_SRV {
                        MipLevels: 1,
                        ..Default::default()
                    };
                }
                6 => {
                    desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
                    desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV {
                        MipLevels: 1,
                        ArraySize: 1,
                        ..Default::default()
                    };
                }
                7 => {
                    desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                    desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                        MipLevels: 1,
                        ArraySize: 1,
                        ..Default::default()
                    };
                }
                _ => {
                    desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                    desc.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                        MipLevels: 1,
                        ..Default::default()
                    };
                }
            }
            // SAFETY: `slot` is an owned dynamic slot and `desc` defines a valid null SRV.
            unsafe {
                host.device
                    .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), slot)
            };
            crate::shows::wrote(slot, None, "null promoted srv");
        }
        pegasus_shader::emit::PromotedKind::Uav => {
            let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                ..Default::default()
            };
            match dxil_shape {
                1 => {
                    desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
                }
                4 => {
                    desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
                    desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                        WSize: u32::MAX,
                        ..Default::default()
                    };
                }
                6 => {
                    desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
                    desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                        ArraySize: 1,
                        ..Default::default()
                    };
                }
                7 => {
                    desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                    desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                        ArraySize: 1,
                        ..Default::default()
                    };
                }
                _ => {
                    desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
                }
            }
            // SAFETY: `slot` is an owned dynamic slot and `desc` defines a valid null UAV.
            unsafe {
                host.device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&desc),
                    slot,
                )
            };
            crate::shows::wrote(slot, None, "null promoted uav");
        }
    }
}

/// Number of pre-baked descriptors per null kind in the CPU-only null block heap.
const NULL_BLOCK_LEN: u32 = 64;
const NULL_KIND_COUNT: u32 = 5;

/// CPU-only (`D3D12_DESCRIPTOR_HEAP_FLAG_NONE`) pre-baked null descriptor runs for
/// all 5 cacheable [`kind`] values (`CONSTANTS..=BUFFER_RAW_WRITE`).
///
/// Copying from a non-shader-visible heap via `ID3D12Device::CopyDescriptorsSimple`
/// is strictly D3D12-legal on all hardware (NVIDIA, AMD, Intel, vkd3d-proton) and
/// turns contiguous null/deferred-buffer runs in descriptor table copies into a
/// single vectorized driver transfer instead of `N` individual `Create*View` calls.
struct NullBlocks {
    _heap: ID3D12DescriptorHeap,
    base_cpu: usize,
    step: u32,
}

// SAFETY: D3D12 CPU-only descriptor heap read-only after creation.
unsafe impl Send for NullBlocks {}
// SAFETY: read-only once published in `OnceLock`.
unsafe impl Sync for NullBlocks {}

static NULL_BLOCKS: OnceLock<Option<NullBlocks>> = OnceLock::new();

fn init_null_blocks() -> Option<NullBlocks> {
    let host = host()?;
    let device = &host.device;
    let heap_type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: heap_type,
        NumDescriptors: NULL_KIND_COUNT * NULL_BLOCK_LEN,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        NodeMask: 0,
    };
    // SAFETY: valid CPU-only descriptor heap description.
    let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc).ok()? };
    // SAFETY: live descriptor heap and device queries.
    let (base_cpu, step) = unsafe {
        (
            heap.GetCPUDescriptorHandleForHeapStart().ptr,
            device.GetDescriptorHandleIncrementSize(heap_type),
        )
    };
    let handle_at = |index: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: base_cpu + (index as usize) * (step as usize),
    };
    for block in 0..NULL_KIND_COUNT {
        let kind_code = (block + 1) as u8;
        let start = block * NULL_BLOCK_LEN;
        let first = handle_at(start);
        match kind_code {
            kind::CONSTANTS => {
                let empty = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
                // SAFETY: valid slot inside CPU-only staging heap.
                unsafe { device.CreateConstantBufferView(Some(&empty), first) };
            }
            kind::BUFFER_READ => {
                let d = raw_read_desc(0, 1);
                // SAFETY: valid slot inside CPU-only staging heap.
                unsafe {
                    device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&d), first)
                };
            }
            kind::BUFFER_TYPED_WRITE => {
                let d = buffer_write_desc(false);
                // SAFETY: valid slot inside CPU-only staging heap.
                unsafe {
                    device.CreateUnorderedAccessView(
                        None::<&ID3D12Resource>,
                        None::<&ID3D12Resource>,
                        Some(&d),
                        first,
                    )
                };
            }
            kind::PLAIN => {
                let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    ..Default::default()
                };
                d.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                };
                // SAFETY: valid slot inside CPU-only staging heap.
                unsafe {
                    device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&d), first)
                };
            }
            kind::BUFFER_RAW_WRITE => {
                let d = buffer_write_desc(true);
                // SAFETY: valid slot inside CPU-only staging heap.
                unsafe {
                    device.CreateUnorderedAccessView(
                        None::<&ID3D12Resource>,
                        None::<&ID3D12Resource>,
                        Some(&d),
                        first,
                    )
                };
            }
            _ => unreachable!(),
        }
        // Fill the rest of this kind's block via doubling `CopyDescriptorsSimple`.
        let mut ready = 1u32;
        while ready < NULL_BLOCK_LEN {
            let chunk = ready.min(NULL_BLOCK_LEN - ready);
            // SAFETY: non-overlapping ranges inside the same CPU-only heap.
            unsafe {
                device.CopyDescriptorsSimple(chunk, handle_at(start + ready), first, heap_type)
            };
            ready += chunk;
        }
    }
    Some(NullBlocks {
        _heap: heap,
        base_cpu,
        step,
    })
}

/// Copies `count` identical null descriptors of cacheable `kind_code`
/// (`CONSTANTS..=BUFFER_RAW_WRITE`) into `dst_cpu` via batched
/// `ID3D12Device::CopyDescriptorsSimple`. Returns `false` if `kind_code` is
/// `NOT_NULL` or the host device is unavailable.
pub(super) fn copy_null_run(
    kind_code: u8,
    dst_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    count: u32,
    dst_step: u32,
) -> bool {
    if count == 0 || !(kind::CONSTANTS..=kind::BUFFER_RAW_WRITE).contains(&kind_code) {
        return false;
    }
    let Some(host) = host() else { return false };
    let Some(blocks) = NULL_BLOCKS.get_or_init(init_null_blocks).as_ref() else {
        return false;
    };
    let block_index = u32::from(kind_code - 1);
    let src_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: blocks.base_cpu + (block_index * NULL_BLOCK_LEN) as usize * blocks.step as usize,
    };
    let mut copied = 0u32;
    while copied < count {
        let chunk = (count - copied).min(NULL_BLOCK_LEN);
        let at = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: dst_cpu.ptr + (copied as usize) * (dst_step as usize),
        };
        // SAFETY: `src_cpu` lives in a CPU-only (`FLAG_NONE`) heap with `NULL_BLOCK_LEN`
        // valid null descriptors; `at..at + chunk` lies inside the caller's live heap.
        unsafe {
            host.device.CopyDescriptorsSimple(
                chunk,
                at,
                src_cpu,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        copied += chunk;
    }
    #[cfg(feature = "diagnostics")]
    for i in 0..count {
        let at = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: dst_cpu.ptr + (i as usize) * (dst_step as usize),
        };
        crate::shows::wrote(at, None, "null");
    }
    true
}
