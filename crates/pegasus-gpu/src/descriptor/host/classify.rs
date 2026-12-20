//! What kind of memory a view reads, and how a buffer view's elements count.
//!
//! The callers do not all ask the same question: some go by the resource
//! object (a buffer object or not), some by the dimension the title's
//! description names, some by both. Each keeps its own test; this module
//! only gives them the pieces.

use super::View;

/// The dimension word of a buffer, in a view description and in a resource
/// description alike.
pub(super) const BUFFER: u32 = 1;

/// The raw flag of a buffer view, in the flags word of shader and unordered
/// views alike (`D3D12_BUFFER_SRV_FLAG_RAW`, `D3D12_BUFFER_UAV_FLAG_RAW`).
const RAW_FLAG: u32 = 1;

/// The fields of a buffer view as its description words hold them, the
/// format as the host names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Fields {
    pub(super) format: u32,
    pub(super) first: u64,
    pub(super) count: u32,
    pub(super) stride: u32,
    pub(super) raw: bool,
}

impl Fields {
    /// Reads them from a shader or unordered view's words. The description's
    /// buffer member starts at dword 4 for a shader view (format, dimension,
    /// component mapping and a pad come first) and at dword 2 for an
    /// unordered view; in both, the flags are dword 8.
    pub(super) fn read(words: &[u32; 10], unordered: bool) -> Self {
        let member = if unordered { 2 } else { 4 };
        Fields {
            format: crate::resource::pc_format(words[0]),
            first: u64::from(words[member + 1]) << 32 | u64::from(words[member]),
            count: words[member + 2],
            stride: words[member + 3],
            raw: words[8] & RAW_FLAG != 0,
        }
    }

    /// The bytes one element of the view takes in memory: the stride of a
    /// structured view, a dword for a raw one, the format's texel for a
    /// typed one (none for a format with no fixed size).
    pub(super) fn unit(&self) -> Option<u64> {
        match (self.stride, self.raw) {
            (0, true) => Some(4),
            (0, false) => crate::resource::element(self.format).map(|(bytes, _)| bytes),
            (stride, _) => Some(u64::from(stride)),
        }
    }

    /// A typed view: no stride, not raw.
    pub(super) fn typed(&self) -> bool {
        self.stride == 0 && !self.raw
    }
}

/// The first ten words of a placed view: its plain description.
pub(super) fn plain(words: &[u32; 16]) -> [u32; 10] {
    let mut head = [0; 10];
    head.copy_from_slice(&words[..10]);
    head
}

/// The title address a placed view's memory begins at.
pub(super) fn placed_at(words: &[u32; 16]) -> u64 {
    u64::from(words[11]) << 32 | u64::from(words[10])
}

/// The width in bytes a placed view's resource description gives.
pub(super) fn placed_width(resource: &[u32; 14]) -> u64 {
    u64::from(resource[5]) << 32 | u64::from(resource[4])
}

/// Whether resource object `object` is a buffer.
pub(super) fn object_is_buffer(object: usize) -> bool {
    crate::resource::buffer_bytes(object as crate::object::This).is_some()
}

/// A buffer view's fields, for a view whose own description says buffer (a
/// shader or unordered view) or whose resource description does (a placed
/// view); `None` for any other view.
pub(super) fn buffer_fields(view: &View) -> Option<Fields> {
    match view {
        View::Shader(_, Some(words)) if words[1] == BUFFER => Some(Fields::read(words, false)),
        View::Unordered(_, _, Some(words)) if words[1] == BUFFER => Some(Fields::read(words, true)),
        View::Placed(unordered, resource, words) if resource[0] == BUFFER => {
            Some(Fields::read(&plain(words), *unordered))
        }
        _ => None,
    }
}

/// The bytes per element a shader's indexed read of a buffer view counts
/// in, as the console's descriptor gives them: the stride of a structured
/// view, 1 for a raw one (its index is the byte), the format's texel for a
/// typed one (0 if it has none). `None` if `view` is no buffer view.
#[cfg(test)]
pub(super) fn view_stride(view: &View) -> Option<u32> {
    buffer_fields(view).map(|fields| index_unit(&fields))
}

fn index_unit(fields: &Fields) -> u32 {
    if fields.stride != 0 {
        return fields.stride;
    }
    if fields.raw {
        return 1;
    }
    crate::resource::element(fields.format).map_or(0, |(bytes, _)| bytes as u32)
}

/// Returns the high-bit format tags (`pegasus_shader::emit::VIEW_INTEGER`,
/// `VIEW_SIGNED`) ORed into the buffer stride table for typed integer DXGI
/// buffer views so translated shaders can distinguish integer loads from
/// floating-point or normalized loads; returns `0` for all other views.
#[cfg(test)]
pub(super) fn view_kind(view: &View) -> u32 {
    buffer_fields(view).map_or(0, |fields| integer_marks(&fields))
}

fn integer_marks(fields: &Fields) -> u32 {
    use pegasus_shader::emit as marks;
    // The UINT and SINT members of each family that has them, widest first
    // (R32G32B32A32 down to R8).
    const UNSIGNED: [u32; 11] = [3, 7, 12, 17, 25, 30, 36, 42, 50, 57, 62];
    const SIGNED: [u32; 10] = [4, 8, 14, 18, 32, 38, 43, 52, 59, 64];
    match fields.format {
        _ if !fields.typed() => 0,
        code if UNSIGNED.contains(&code) => marks::VIEW_INTEGER,
        code if SIGNED.contains(&code) => marks::VIEW_INTEGER | marks::VIEW_SIGNED,
        _ => 0,
    }
}

/// What the table of strides holds for `view`: its stride with the integer
/// marks above it, and whether it is a buffer view at all.
pub(super) fn stride_entry(view: Option<&View>) -> (u32, bool) {
    match view.and_then(buffer_fields) {
        Some(fields) => (index_unit(&fields) | integer_marks(&fields), true),
        None => (0, false),
    }
}

/// Whether `view` shows a texture the title may fill itself: one it placed
/// in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Shader(object, _) => !object_is_buffer(*object),
        View::Placed(false, resource, _) => resource[0] != BUFFER,
        _ => false,
    }
}

/// Returns true when host DXGI format `fmt` is an integer (`UINT`/`SINT`) or
/// integer-stencil format incompatible with `<4 x float>` promoted texture views.
fn is_integer_texture_format(fmt: u32) -> bool {
    const INTEGER: [u32; 23] = [
        3, 4, 7, 8, 12, 14, 17, 18, 22, 25, 30, 32, 36, 38, 42, 43, 47, 50, 52, 57, 59, 62, 64,
    ];
    INTEGER.contains(&fmt)
}

/// Maps a D3D12 SRV/UAV texture dimension value to the DXIL non-MSAA texture
/// shape (`1, 2, 4, 5, 6, 7`), returning `None` for buffers, MSAA, CubeArray,
/// RTAS, or unsupported dimensions.
fn d3d_dim_to_dxil_shape(dim: u32, is_uav: bool) -> Option<u32> {
    match (dim, is_uav) {
        (2, _) => Some(1),     // TEXTURE1D
        (3, _) => Some(6),     // TEXTURE1DARRAY
        (4, _) => Some(2),     // TEXTURE2D
        (5, _) => Some(7),     // TEXTURE2DARRAY
        (8, _) => Some(4),     // TEXTURE3D
        (9, false) => Some(5), // TEXTURECUBE (SRV only)
        _ => None,
    }
}

/// Classification result for a promoted `space2` texture view slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PromotedTextureCheck {
    /// Concrete non-MSAA, non-integer texture view matching `(is_uav, dxil_shape)`.
    Compatible,
    /// Explicit null or released resource object -> substitute a typed D3D12 null descriptor.
    Null,
    /// Incompatible resource class, MSAA, UAV flag mismatch, shape mismatch, or integer format.
    Incompatible,
}

/// Validates that `view` is a concrete, non-MSAA, non-integer texture view
/// matching a promoted `space2` binding's `(is_uav, dxil_shape)` contract,
/// doing a single `host_resource` lookup for object-backed views.
pub(crate) fn classify_promoted_texture(
    view: &View,
    is_uav: bool,
    dxil_shape: u32,
) -> PromotedTextureCheck {
    use windows::Win32::Graphics::Direct3D12::*;

    if view.views_buffer() || crate::descriptor::structure_address(view).is_some() {
        return PromotedTextureCheck::Incompatible;
    }
    let check_object = |object: usize,
                        explicit_words: Option<&[u32; 10]>|
     -> PromotedTextureCheck {
        if object == 0 {
            return PromotedTextureCheck::Null;
        }
        if object_is_buffer(object) {
            return PromotedTextureCheck::Incompatible;
        }
        let Some(res) = crate::resource::host_resource(object as crate::object::This) else {
            return PromotedTextureCheck::Null;
        };
        // SAFETY: live D3D12 host resource.
        let desc = unsafe { res.GetDesc() };
        if desc.SampleDesc.Count > 1 {
            return PromotedTextureCheck::Incompatible;
        }
        if is_uav
            && ((desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) != 0
                || (desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) == 0)
        {
            return PromotedTextureCheck::Incompatible;
        }
        if let Some(words) = explicit_words {
            if d3d_dim_to_dxil_shape(words[1], is_uav) != Some(dxil_shape) {
                return PromotedTextureCheck::Incompatible;
            }
            let fmt = if words[0] == 0 {
                desc.Format.0 as u32
            } else {
                crate::resource::pc_format(words[0])
            };
            if is_integer_texture_format(fmt) {
                PromotedTextureCheck::Incompatible
            } else {
                PromotedTextureCheck::Compatible
            }
        } else {
            let inferred_shape = match desc.Dimension {
                D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
                    if desc.DepthOrArraySize > 1 {
                        6
                    } else {
                        1
                    }
                }
                D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
                    if desc.DepthOrArraySize > 1 {
                        7
                    } else {
                        2
                    }
                }
                D3D12_RESOURCE_DIMENSION_TEXTURE3D => 4,
                _ => return PromotedTextureCheck::Incompatible,
            };
            if inferred_shape == dxil_shape && !is_integer_texture_format(desc.Format.0 as u32) {
                PromotedTextureCheck::Compatible
            } else {
                PromotedTextureCheck::Incompatible
            }
        }
    };
    match (view, is_uav) {
        (View::Shader(object, words), false) => check_object(*object, words.as_ref()),
        (View::Unordered(object, _, words), true) => check_object(*object, words.as_ref()),
        (View::Placed(false, resource, words), false) => {
            if resource[0] == BUFFER {
                return PromotedTextureCheck::Incompatible;
            }
            let Some(rdesc) = crate::resource::placed_host_desc(resource) else {
                return PromotedTextureCheck::Incompatible;
            };
            if rdesc.SampleDesc.Count > 1 {
                return PromotedTextureCheck::Incompatible;
            }
            if d3d_dim_to_dxil_shape(words[1], false) != Some(dxil_shape) {
                return PromotedTextureCheck::Incompatible;
            }
            let fmt = if words[0] == 0 {
                rdesc.Format.0 as u32
            } else {
                crate::resource::pc_format(words[0])
            };
            if is_integer_texture_format(fmt) {
                PromotedTextureCheck::Incompatible
            } else {
                PromotedTextureCheck::Compatible
            }
        }
        (View::Placed(true, resource, words), true) => {
            if resource[0] == BUFFER {
                return PromotedTextureCheck::Incompatible;
            }
            let Some(rdesc) = crate::resource::placed_host_desc(resource) else {
                return PromotedTextureCheck::Incompatible;
            };
            if rdesc.SampleDesc.Count > 1
                || (rdesc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) != 0
                || (rdesc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) == 0
            {
                return PromotedTextureCheck::Incompatible;
            }
            if d3d_dim_to_dxil_shape(words[1], true) != Some(dxil_shape) {
                return PromotedTextureCheck::Incompatible;
            }
            let fmt = if words[0] == 0 {
                rdesc.Format.0 as u32
            } else {
                crate::resource::pc_format(words[0])
            };
            if is_integer_texture_format(fmt) {
                PromotedTextureCheck::Incompatible
            } else {
                PromotedTextureCheck::Compatible
            }
        }
        _ => PromotedTextureCheck::Incompatible,
    }
}
