//! Reading the title's build inputs: the 24-byte input header, the 56-byte geometry
//! descriptions and the post-build asks, translated into what the host device builds.
//!
//! Title memory is read in process (`crate::safecopy`), falling back to `crate::host::read_into`
//! for a page the fast path does not know; nothing here makes its own system calls, because
//! these reads run for every structure of every build call.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::flags::host_flags;
use super::tallies::{Counted, Rejection, first_sight};

/// Addresses below this are never title data.
const LOWEST_READABLE: u64 = 0x10000;

/// Copies title memory at `from` into `into`; false if it could not be read.
fn fill(from: u64, into: &mut [u8]) -> bool {
    if from < LOWEST_READABLE {
        return false;
    }
    let source = from as *const u8;
    crate::safecopy::copy_known(source, into.as_mut_ptr(), into.len())
        || crate::host::read_into(source, into)
}

/// A plain-data value of title memory at `from`.
pub(super) fn title<T: Copy + Default>(from: u64) -> Option<T> {
    let mut value = T::default();
    // SAFETY: `value` is plain data; the slice covers exactly its bytes.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut((&raw mut value).cast::<u8>(), size_of::<T>()) };
    fill(from, bytes).then_some(value)
}

/// `N` bytes of title memory at `from`.
pub(super) fn title_bytes<const N: usize>(from: u64) -> Option<[u8; N]> {
    let mut bytes = [0u8; N];
    fill(from, &mut bytes).then_some(bytes)
}

/// `size` bytes of title memory at `from` into `into`, which must be that long (one read for a
/// whole table instead of one per entry).
pub(super) fn title_into(from: u64, into: &mut [u8]) -> bool {
    fill(from, into)
}

pub(super) fn le32(bytes: &[u8], at: usize) -> u32 {
    let mut word = [0u8; 4];
    word.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(word)
}

pub(super) fn le64(bytes: &[u8], at: usize) -> u64 {
    u64::from(le32(bytes, at)) | u64::from(le32(bytes, at + 4)) << 32
}

/// Geometries of one bottom level the host builds and sizes at most.
pub(super) const MOST_GEOMETRIES: u32 = 1 << 16;

/// Bytes of the header in front of a vertex format 16 buffer: offset (3 floats), mode, scale
/// (3 floats), one unused dword.
pub(super) const QUANTISED_HEADER: u64 = 32;

/// The D3D12 build inputs the title passes (type, flags, count, layout, descriptions), as the
/// host takes them.
pub(super) struct Header {
    pub(super) top: bool,
    /// Already through [`host_flags`]; the title's bits above D3D12's six are dropped.
    pub(super) flags: u32,
    pub(super) count: u32,
    /// Title address of the instance or geometry descriptions.
    pub(super) descs: u64,
}

/// The 24-byte inputs in `raw`. Descriptions given through an array of pointers are refused
/// when there are any to read.
pub(super) fn parse_header(raw: &[u8]) -> Result<Header, Rejection> {
    let top_level = le32(raw, 0) == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL.0 as u32;
    let count = le32(raw, 8);
    if count != 0 && le32(raw, 12) != D3D12_ELEMENTS_LAYOUT_ARRAY.0 as u32 {
        return Err(Rejection::PointerArray);
    }
    Ok(Header {
        top: top_level,
        flags: host_flags(top_level, le32(raw, 4) & 0x3F),
        count,
        descs: le64(raw, 16),
    })
}

/// [`parse_header`] of the inputs at title address `at`.
pub(super) fn header(at: u64) -> Result<Header, Rejection> {
    parse_header(&title_bytes::<24>(at).ok_or(Rejection::NotReadable)?)
}

/// Vertex formats the host builds (D3D12 tier 1.1), by DXGI number: (number, component bytes,
/// bytes one vertex is read as). Format 16 is the console's quantised position, which a pass of
/// ours turns into three floats first.
const VERTEX_FORMATS: [(u32, u64, u64); 13] = [
    (6, 4, 12),
    (16, 4, 8),
    (24, 4, 4),
    (10, 2, 8),
    (13, 2, 8),
    (11, 2, 8),
    (34, 2, 4),
    (37, 2, 4),
    (35, 2, 4),
    (28, 1, 4),
    (31, 1, 4),
    (49, 1, 2),
    (51, 1, 2),
];

fn vertex_format(format: u32) -> Option<&'static (u32, u64, u64)> {
    VERTEX_FORMATS.iter().find(|entry| entry.0 == format)
}

/// The component size of a vertex format the host builds; `None` for every other format.
pub(super) fn component(format: u32) -> Option<u64> {
    vertex_format(format).map(|entry| entry.1)
}

/// The bytes one vertex of `format` occupies (2 for a format not in the table).
pub(super) fn vertex_bytes(format: u32) -> u64 {
    vertex_format(format).map_or(2, |entry| entry.2)
}

/// The console's index formats in a geometry description.
pub(super) const INDEX_NONE: u32 = 0;
pub(super) const INDEX_R16: u32 = 57;
pub(super) const INDEX_R32: u32 = 42;
/// Packed indices, decoded to 16-bit indices by a pass of ours.
pub(super) const INDEX_PACKED: u32 = 53;
/// The console's quantised position format.
pub(super) const VERTEX_QUANTISED: u32 = 16;

const TRIANGLE_GEOMETRY: D3D12_RAYTRACING_GEOMETRY_TYPE = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;

/// A geometry description translated for the host, and the title-side facts the build reads
/// buffers by.
pub(super) struct Described {
    pub(super) desc: D3D12_RAYTRACING_GEOMETRY_DESC,
    pub(super) index_format: u32,
    pub(super) vertex_format: u32,
    /// The description's transform field: an address, or at a prebuild any non-zero marker.
    pub(super) transform: u64,
    pub(super) indices: u32,
    pub(super) vertices: u32,
    pub(super) ib: u64,
    pub(super) vb: u64,
    /// The low 15 bits of the stride word.
    pub(super) stride: u64,
    /// Stride bit 15: corners 0 and 2 of a packed buffer's triangles change places.
    pub(super) swap: bool,
}

/// The 56-byte geometry description at `at` (type, flags, transform, index and vertex formats,
/// index and vertex counts, index and vertex buffers, stride) in host form, reading no buffer.
///
/// Format 16 becomes R32G32B32_FLOAT with a stride of 12 and packed indices become R16_UINT in
/// whole triangles, which is what the title's prebuilds are told. The prebuild only looks at
/// whether an address is null, so every address the build will fill in is `marker` here and
/// the others are 0.
pub(super) fn describe(at: u64, marker: u64) -> Result<Described, Rejection> {
    let raw = title_bytes::<56>(at).ok_or(Rejection::NotReadable)?;
    describe_from_raw(&raw, marker)
}

/// Translates an already-read 56-byte console geometry description into host form
/// (shared by [`describe`] and bulk-read multi-geometry BLAS preparation).
pub(super) fn describe_from_raw(raw: &[u8; 56], marker: u64) -> Result<Described, Rejection> {
    if le32(raw, 0) != TRIANGLE_GEOMETRY.0 as u32 {
        return Err(Rejection::NotTriangles);
    }
    let stride_word = le64(raw, 48);
    let geometry = Described {
        desc: D3D12_RAYTRACING_GEOMETRY_DESC::default(),
        transform: le64(raw, 8),
        index_format: le32(raw, 16),
        vertex_format: le32(raw, 20),
        indices: le32(raw, 24),
        vertices: le32(raw, 28),
        ib: le64(raw, 32),
        vb: le64(raw, 40),
        stride: stride_word & 0x7FFF,
        swap: stride_word & 0x8000 != 0,
    };
    let unit = component(geometry.vertex_format).ok_or(Rejection::BadVertexFormat)?;
    if geometry.vertices != 0 && !geometry.stride.is_multiple_of(unit) {
        return Err(Rejection::Misaligned);
    }
    let (index_dxgi, index_count) = match geometry.index_format {
        INDEX_NONE => (DXGI_FORMAT_UNKNOWN, geometry.indices),
        INDEX_R16 | INDEX_R32 => (DXGI_FORMAT(geometry.index_format as i32), geometry.indices),
        INDEX_PACKED => (
            DXGI_FORMAT_R16_UINT,
            geometry.indices - geometry.indices % 3,
        ),
        _ => return Err(Rejection::BadIndexFormat),
    };
    let (vertex_dxgi, stride) = match geometry.vertex_format {
        VERTEX_QUANTISED => (DXGI_FORMAT_R32G32B32_FLOAT, 12),
        other => (DXGI_FORMAT(other as i32), geometry.stride),
    };
    let marked = |present: bool| if present { marker } else { 0 };
    let vertex_view = D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
        StrideInBytes: stride,
        StartAddress: marked(geometry.vertices != 0),
    };
    let triangles = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
        VertexBuffer: vertex_view,
        VertexFormat: vertex_dxgi,
        VertexCount: geometry.vertices,
        IndexBuffer: marked(geometry.index_format != INDEX_NONE),
        IndexFormat: index_dxgi,
        IndexCount: index_count,
        Transform3x4: marked(geometry.transform != 0),
    };
    let shape = D3D12_RAYTRACING_GEOMETRY_DESC_0 {
        Triangles: triangles,
    };
    let host_geometry = D3D12_RAYTRACING_GEOMETRY_DESC {
        // Only OPAQUE and NO_DUPLICATE_ANYHIT_INVOCATION are D3D12 geometry flags.
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS((le32(raw, 4) & 3) as i32),
        Type: TRIANGLE_GEOMETRY,
        Anonymous: shape,
    };
    Ok(Described {
        desc: host_geometry,
        ..geometry
    })
}

/// D3D12 inputs for a top level of `count` instances at `instances`, or a bottom level of
/// `geometries`. The prebuild, the size of a build and the build itself all make theirs here.
pub(super) type BuildInputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS;

pub(super) fn host_inputs(
    top_level: bool,
    build_flags: u32,
    instance_count: u32,
    geometry_list: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    instance_descs: u64,
) -> BuildInputs {
    const AS_ARRAY: D3D12_ELEMENTS_LAYOUT = D3D12_ELEMENTS_LAYOUT_ARRAY;
    let (kind, descs, list) = if top_level {
        (
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            instance_count,
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: instance_descs,
            },
        )
    } else {
        (
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            geometry_list.len() as u32,
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: geometry_list.as_ptr(),
            },
        )
    };
    BuildInputs {
        Type: kind,
        DescsLayout: AS_ARRAY,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(build_flags as i32),
        NumDescs: descs,
        Anonymous: list,
    }
}

/// Post-build entries of one build description looked at, at most.
const MOST_POST_ASKS: u32 = 16;

/// The compacted-size destinations among the `n` 16-byte post-build descriptions at `at`
/// (destination, then info type). Asks of another info type are counted and not answered; each
/// such type is logged once.
pub(super) fn post_asks_from(n: u32, at: u64) -> Vec<u64> {
    const COMPACTED_SIZE: u32 =
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE.0 as u32;
    let mut found = Vec::new();
    let entries = if at < LOWEST_READABLE {
        0
    } else {
        u64::from(n.min(MOST_POST_ASKS))
    };
    for entry in 0..entries {
        let Some(raw) = title_bytes::<16>(at + 16 * entry) else {
            continue;
        };
        match (le64(&raw, 0), le32(&raw, 8)) {
            (0, _) => {}
            (destination, COMPACTED_SIZE) => {
                Counted::SizeAsked.note();
                found.push(destination);
            }
            (destination, info) => {
                Counted::SizeOtherType.note();
                static TYPES_SAID: Mutex<Vec<u32>> = Mutex::new(Vec::new());
                if first_sight(&TYPES_SAID, info) {
                    tracing::warn!(
                        info,
                        destination = format_args!("{destination:#x}"),
                        "host ray tracing: post-build information of another type than the compacted size was asked for; not answered"
                    );
                }
            }
        }
    }
    found
}

/// [`post_asks_from`] for the 80-byte build description at `desc` (count at +0x30, array at +0x38).
pub(super) fn post_asks(desc: u64) -> Vec<u64> {
    match (title::<u32>(desc + 0x30), title::<u64>(desc + 0x38)) {
        (Some(n), Some(at)) => post_asks_from(n, at),
        _ => Vec::new(),
    }
}
