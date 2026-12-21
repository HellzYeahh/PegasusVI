//! The layer's own compute passes around the builds, and the barriers they use.
//!
//! Every pass has a root signature of root constants at b0 followed by root SRVs and root UAVs
//! numbered from register 0, compiled from HLSL source at start-up with FXC (`cs_5_1`).

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{PCSTR, s};

/// Thread groups a pass dispatches in x at most (D3D12's limit); the threads of a pass that
/// can have more work than that loop by the number of threads dispatched.
pub(super) const MOST_GROUPS: u32 = 65535;

/// A compiled pass: its root signature and pipeline.
pub(super) struct ComputePass {
    signature: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

impl ComputePass {
    /// Makes this the compute pipeline of an arbitrary open command list
    /// (including hardware async-compute RT build lists).
    pub(super) fn bind_on(&self, cmd: &ID3D12GraphicsCommandList) {
        // SAFETY: an open list; the pass lives for the process.
        unsafe {
            cmd.SetComputeRootSignature(&self.signature);
            cmd.SetPipelineState(&self.pipeline);
        }
    }

    /// The root signature and pipeline, for the hardware proof's own command list.
    #[cfg(test)]
    pub(super) fn parts(&self) -> (&ID3D12RootSignature, &ID3D12PipelineState) {
        (&self.signature, &self.pipeline)
    }
}

/// The root parameters of a pass: (root constants, root SRVs, root UAVs).
pub(super) type Layout = (u32, u32, u32);

pub(super) const DECODE_LAYOUT: Layout = (4, 1, 1);
/// The instance pass also reads the copies' offsets (t2) and writes the instance array (u2).
pub(super) const INSTANCES_LAYOUT: Layout = (4, 3, 3);
/// SM 6.6 open-addressed L2 hash-table instance pass (`t0` descs, `t1` hash_slots -> `u0..u2`).
pub(super) const INSTANCES_HASH_LAYOUT: Layout = (4, 2, 3);
/// Precompiled wave-size-agnostic SM 6.6 DXIL for `instances_hash.hlsl`.
pub(super) const INSTANCES_HASH_DXIL: &[u8] = include_bytes!("instances_hash_cs66.dxil");
pub(super) const TRIANGLES_LAYOUT: Layout = (16, 3, 1);
pub(super) const COPY_LAYOUT: Layout = (4, 0, 1);

/// The bytes of a compiled blob.
fn blob_bytes(blob: &ID3DBlob) -> &[u8] {
    // SAFETY: the blob owns that many bytes for as long as it lives.
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    }
}

/// Compiles `hlsl` (entry `main`, `cs_5_1`); the compiler's messages on failure.
pub(super) fn compile(hlsl: &str) -> Result<ID3DBlob, String> {
    let mut code: Option<ID3DBlob> = None;
    let mut messages: Option<ID3DBlob> = None;
    // SAFETY: the source and the names outlive the call; both out pointers are ours.
    let result = unsafe {
        D3DCompile(
            hlsl.as_ptr().cast(),
            hlsl.len(),
            PCSTR(std::ptr::null()),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut messages),
        )
    };
    match (result, code) {
        (Ok(()), Some(code)) => Ok(code),
        _ => Err(messages
            .map(|m| String::from_utf8_lossy(blob_bytes(&m)).into_owned())
            .unwrap_or_default()),
    }
}

/// The pass `name` from precompiled DXIL `bytecode` with the root parameters `layout`;
/// `None` (logged) when the device refuses the pipeline (e.g. older SM < 6.6 drivers).
pub(super) fn make_pass_bytecode(
    device: &ID3D12Device,
    name: &str,
    bytecode: &[u8],
    layout: Layout,
) -> Option<ComputePass> {
    let (constants, srvs, uavs) = layout;
    let srv_params =
        (0..srvs).map(|register| crate::host::root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, register));
    let uav_params =
        (0..uavs).map(|register| crate::host::root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, register));
    let params: Vec<D3D12_ROOT_PARAMETER> =
        std::iter::once(crate::host::root_constants(0, constants))
            .chain(srv_params)
            .chain(uav_params)
            .collect();
    let signature = crate::host::root_signature_of(device, &params).ok()?;
    let shader = D3D12_SHADER_BYTECODE {
        BytecodeLength: bytecode.len(),
        pShaderBytecode: bytecode.as_ptr().cast(),
    };
    let seh_on = crate::pipeline::seh_guard::is_guard_enabled_for(
        crate::host::host_if_made().is_some_and(|h| h.is_nvidia()),
    );
    let key = format!("rt:{name}");
    let _ctx = pegasus_core::crash_context::ContextGuard::enter_fmt(format_args!(
        "compiling RT compute pipeline {name}"
    ));
    let made = crate::pipeline::seh_guard::create_pso_guarded(&key, "compute-rt", seh_on, || {
        // SAFETY: the description borrows the signature and the bytecode, both alive over the call.
        unsafe {
            device.CreateComputePipelineState::<ID3D12PipelineState>(
                &D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    CS: shader,
                    pRootSignature: std::mem::transmute_copy(&signature),
                    ..Default::default()
                },
            )
        }
    });
    match made {
        Ok(made_pipeline) => Some(ComputePass {
            signature,
            pipeline: made_pipeline,
        }),
        Err(error) => {
            tracing::warn!(pass = name, %error, "host ray tracing: the device made no SM 6.6 pipeline; falling back to cs_5_1");
            None
        }
    }
}

/// The pass `name` from `hlsl` with the root parameters `layout`; `None` (logged) when it
/// does not compile or the device refuses it.
pub(super) fn make_pass(
    device: &ID3D12Device,
    name: &str,
    hlsl: &str,
    layout: Layout,
) -> Option<ComputePass> {
    let code = match compile(hlsl) {
        Ok(code) => code,
        Err(messages) => {
            tracing::warn!(
                pass = name,
                messages,
                "host ray tracing: a pass of the layer failed to compile"
            );
            return None;
        }
    };
    make_pass_bytecode(device, name, blob_bytes(&code), layout)
}

/// The bytes [`DECODE`] writes for `triangles` triangles: 12 per pair, rounded to 256.
pub(super) fn decoded_indices(triangles: u32) -> u64 {
    let pairs = u64::from(triangles.div_ceil(2));
    (pairs * 12).next_multiple_of(256)
}

/// A UAV barrier on `resource`, or on all UAV accesses when `None`. The barrier borrows the
/// interface pointer without adding a reference (as `crate::host::transition` does).
pub(super) fn uav_barrier_on(resource: Option<&ID3D12Resource>) -> D3D12_RESOURCE_BARRIER {
    // SAFETY: a borrowed copy of the pointer; the barrier never releases it.
    let target: std::mem::ManuallyDrop<Option<ID3D12Resource>> =
        resource.map_or_else(Default::default, |r| unsafe { std::mem::transmute_copy(r) });
    D3D12_RESOURCE_BARRIER {
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: target }),
        },
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAGS::default(),
    }
}

/// A UAV barrier on every UAV access.
pub(super) fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    uav_barrier_on(None)
}

/// A UAV barrier on `resource` alone.
pub(super) fn uav_barrier_for(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    uav_barrier_on(Some(resource))
}

/// Packed indices (the console's format 53) to 16-bit indices in triangle order, a pair of
/// triangles per thread so that the six indices fill three whole dwords and no two threads
/// share a dword. An odd count ends with a 0 0 0 triangle past the build's index count.
///
/// The stream at `stream_at` bytes into t0: a 12-byte header (dword 0 bits 16:0 the 16-byte
/// block records, dword 1 the triangle dwords), the block records, one dword per triangle
/// (corners in bits 6:0, 13:7, 20:14, block in 31:21), then the 16-bit indices. A block's first
/// index is (record dword 0 bit 14) << 16 | (record dword 1 bits 15:0). Triangles past the
/// triangle dwords decode as 0 0 0. With `flip_winding`, corners 0 and 2 trade places.

pub(super) const DECODE: &str = r"
#define GROUP_WIDTH 64
// Root constants: the triangles to decode, whether corners 0 and 2 trade places, and where the
// stream starts in t0 (bytes).
cbuffer PackedStream : register(b0) { uint tri_count; uint flip_winding; uint stream_at; uint spare; };
ByteAddressBuffer packed : register(t0);
RWByteAddressBuffer decoded : register(u0);

// Where the parts of the stream lie, in bytes from its start.
struct StreamParts {
    uint tri_words;   // triangle dwords present
    uint tri_table;   // the triangle dwords
    uint index_table; // the 16-bit indices
};

StreamParts layout_of_stream() {
    StreamParts s;
    uint block_count = packed.Load(stream_at) & 0x1FFFFu;
    s.tri_words = packed.Load(stream_at + 4u);
    s.tri_table = 12u + block_count * 16u;
    s.index_table = s.tri_table + s.tri_words * 4u;
    return s;
}

// The 16-bit index at `offset` bytes from the stream's start (the dword holding it is read).
uint index_at(uint offset) {
    uint byte_at = stream_at + offset;
    uint word = packed.Load(byte_at & ~3u);
    return (byte_at & 2u) != 0u ? word >> 16 : word & 0xFFFFu;
}

// The three indices of triangle `n`: 0 0 0 past the triangle count or the triangle dwords.
uint3 triangle_indices(StreamParts s, uint n) {
    if (n >= tri_count || n >= s.tri_words) {
        return uint3(0u, 0u, 0u);
    }
    uint tri = packed.Load(stream_at + s.tri_table + n * 4u);
    // The block record: its first index is bit 14 of dword 0 over bits 15:0 of dword 1.
    uint2 record = packed.Load2(stream_at + 12u + (tri >> 21) * 16u);
    uint block_start = (record.y & 0xFFFFu) | ((record.x & 0x4000u) << 2);
    uint3 corner = uint3(tri, tri >> 7, tri >> 14) & 0x7Fu;
    if (flip_winding != 0u) {
        corner = corner.zyx;
    }
    uint3 offset = s.index_table + (block_start + corner) * 2u;
    return uint3(index_at(offset.x), index_at(offset.y), index_at(offset.z));
}

[numthreads(GROUP_WIDTH, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    uint pair = thread.x;
    uint lead = pair * 2u;
    if (lead >= tri_count) {
        return;
    }
    StreamParts s = layout_of_stream();
    uint3 one = triangle_indices(s, lead);
    uint3 two = triangle_indices(s, lead + 1u);
    // Six 16-bit indices in three dwords, the earlier index in the low half.
    uint3 low_halves = uint3(one.x, one.z, two.y);
    uint3 high_halves = uint3(one.y, two.x, two.z);
    decoded.Store3(pair * 12u, low_halves | (high_halves << 16));
}
";

/// The console's quantised positions (vertex format 16, 8 bytes a vertex) to R32G32B32_FLOAT,
/// a vertex per thread, decoded as the console's builder does. The 32-byte header in front of
/// the vertices (at `header_at` bytes into t0) holds the offset (3 floats) and a mode dword,
/// then the scale (3 floats). From a vertex's dwords d0 and d1: a = d0 >> 8,
/// b = (d1 & 0xFFFF) << 8 | (d0 & 0xFF), c = d1 >> 16; p = (a, b, c) * scale + offset. Mode 0
/// stores p as (p2, p1, p0), mode 1 as (p1, p2, p0), anything else as it is.
pub(super) const POSITIONS: &str = r"
#define GROUP_WIDTH 64
// Root constants: the vertices, the bytes from one vertex to the next, and where the header
// starts in t0 (bytes).
cbuffer QuantisedStream : register(b0) { uint vertex_count; uint vertex_stride; uint header_at; uint spare; };
ByteAddressBuffer quantised : register(t0);
RWByteAddressBuffer unpacked : register(u0);

// The lattice coordinates of a vertex's two dwords: bits 31:8 of the first, then bits 15:0 of
// the second over bits 7:0 of the first, then bits 31:16 of the second.
float3 lattice_point(uint2 raw) {
    uint3 cell = uint3(raw.x >> 8, ((raw.y & 0xFFFFu) << 8) | (raw.x & 0xFFu), raw.y >> 16);
    return float3(cell);
}

// The axis order the header's mode names: 0 reversed, 1 rotated, anything else as decoded.
float3 in_title_axes(float3 p, uint mode) {
    if (mode == 0u) {
        return p.zyx;
    }
    if (mode == 1u) {
        return p.yzx;
    }
    return p;
}

[numthreads(GROUP_WIDTH, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    uint vertex = thread.x;
    if (vertex >= vertex_count) {
        return;
    }
    // Header: the origin (3 floats) and the mode dword, then the step of each axis (3 floats).
    uint4 origin_and_mode = quantised.Load4(header_at);
    float3 step = asfloat(quantised.Load3(header_at + 16u));
    uint2 raw = quantised.Load2(header_at + 32u + vertex * vertex_stride);
    float3 position = lattice_point(raw) * step + asfloat(origin_and_mode.xyz);
    unpacked.Store3(vertex * 12u, asuint(in_title_axes(position, origin_and_mode.w)));
}
";

/// The title's 64-byte instance descriptions with the bottom level's title address (+56)
/// replaced by its host structure's, looked up in a table of (title, host) pairs sorted by
/// title address, and the flags byte (+55) cut to D3D12's four instance flags (the title can
/// set 0xC0 there). An instance whose bottom level is not in the table keeps its place with
/// mask 0 and no structure, and is counted in u1.
///
/// Beside the table (t2) one dword per entry: the pool offset of that bottom level's copy of
/// positions, or `NONE`. Instance i writes its entry's dword to dword i of the instance array
/// (u2), `NONE` when it names nothing the table has.
pub(super) const INSTANCES: &str = r"
#define GROUP_WIDTH 64
// The copy offset an instance gets when its bottom level has no copy of positions.
#define NO_COPY 0xFFFFFFFFu
// Root constants: the instances, the rows of the bottom-level table, and where the title's
// descriptions start in t0 (bytes).
cbuffer InstanceRewrite : register(b0) { uint instance_count; uint row_count; uint descs_at; uint spare; };
ByteAddressBuffer title_descs : register(t0);
// 16-byte rows: the bottom level's title address, then its host structure's address.
ByteAddressBuffer bottom_rows : register(t1);
// One dword a row: the pool offset of that bottom level's copy of positions.
ByteAddressBuffer row_copies : register(t2);
RWByteAddressBuffer host_descs : register(u0);
RWByteAddressBuffer unknown_bottoms : register(u1);
RWByteAddressBuffer instance_copies : register(u2);

// The title address of row `row`.
uint2 row_key(uint row) {
    return bottom_rows.Load2(row * 16u);
}

// Whether address `a` sorts before address `b`: the high dword decides, then the low one.
bool sorts_before(uint2 a, uint2 b) {
    if (a.y != b.y) {
        return a.y < b.y;
    }
    return a.x < b.x;
}

// The first row whose address does not sort before `key`, or `row_count` when there is none.
uint lower_bound(uint2 key) {
    uint start = 0u;
    uint span = row_count;
    while (span > 0u) {
        uint half_span = span / 2u;
        uint probe = start + half_span;
        if (sorts_before(row_key(probe), key)) {
            start = probe + 1u;
            span -= half_span + 1u;
        } else {
            span = half_span;
        }
    }
    return start;
}

[numthreads(GROUP_WIDTH, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    uint instance = thread.x;
    if (instance >= instance_count) {
        return;
    }
    uint from = descs_at + instance * 64u;
    uint to = instance * 64u;
    // The transform rows pass through unchanged.
    [unroll]
    for (uint part = 0u; part < 48u; part += 16u) {
        host_descs.Store4(to + part, title_descs.Load4(from + part));
    }
    // Bytes 48..63: id and mask, contribution and flags, the bottom level's address.
    uint4 tail = title_descs.Load4(from + 48u);
    // D3D12 has four instance flags; the title's flags byte can also hold 0xC0.
    tail.y &= 0x0FFFFFFFu;
    uint copy_offset = NO_COPY;
    uint2 bottom = tail.zw;
    if (any(bottom != 0u)) {
        uint row = lower_bound(bottom);
        bool known = false;
        if (row < row_count) {
            known = all(row_key(row) == bottom);
        }
        if (known) {
            tail.zw = bottom_rows.Load2(row * 16u + 8u);
            copy_offset = row_copies.Load(row * 4u);
        } else {
            // Kept in place but hidden: mask 0 and no structure, and counted.
            tail.x &= 0x00FFFFFFu;
            tail.zw = uint2(0u, 0u);
            uint earlier;
            unknown_bottoms.InterlockedAdd(0u, 1u, earlier);
        }
    }
    host_descs.Store4(to + 48u, tail);
    instance_copies.Store(instance * 4u, copy_offset);
}
";

/// One geometry of a bottom level per dispatch: writes that geometry's triangles into its copy
/// of positions (u0, from the range's start), reading exactly what the build reads. Vertices
/// are at `vertex_at` into t0, `vertex_stride` apart, `vertex_count` of them, in the DXGI
/// `vertex_format` the build takes (decoded format 16 is R32G32B32_FLOAT); indices at `index_at`
/// into t1, `index_width` 2 or 4 bytes (0: none, vertices in threes); the Transform3x4 at
/// `xform_at` into t2 when `has_transform`. UNORM is n / (2^b - 1), SNORM max(n / (2^(b-1) - 1),
/// -1), a two-component format has z = 0, and a fourth component is ignored. An index past the
/// vertices reads the last vertex, since a root view has no bounds. Thread 0 writes the
/// geometry's header dword (the first geometry also the count, the last also the total); threads
/// loop by `thread_count`.
pub(super) const TRIANGLES: &str = r"
#define GROUP_WIDTH 64
// Root constants, in the order the Rust side fills them.
cbuffer GeometryWrite : register(b0) {
    uint triangles; uint first_triangle; uint geometry_index; uint geometry_count;
    uint vertex_format; uint vertex_stride; uint vertex_count; uint vertex_at;
    uint index_width; uint index_at; uint has_transform; uint xform_at;
    uint thread_count; uint spare0; uint spare1; uint spare2;
};
ByteAddressBuffer verts : register(t0);
ByteAddressBuffer corner_ids : register(t1);
ByteAddressBuffer tf : register(t2);
RWByteAddressBuffer copy_out : register(u0);

// Bytes at..at+len-1 of `from` (at most two dwords' worth), low byte first: x holds the first
// four, y the rest. Only the dwords that hold those bytes are read.
uint2 bytes_at(ByteAddressBuffer from, uint at, uint len) {
    uint lowest = at & ~3u;
    uint low = from.Load(lowest);
    uint high = 0u;
    if (((at + len - 1u) & ~3u) != lowest) {
        high = from.Load(lowest + 4u);
    }
    uint shift = (at & 3u) * 8u;
    if (shift == 0u) {
        return uint2(low, high);
    }
    return uint2((low >> shift) | (high << (32u - shift)), high >> shift);
}

// Three `width`-bit fields packed from bit 0 of `packed` (none crosses into y unless it starts
// there).
uint3 fields(uint2 packed, uint width) {
    uint mask = (1u << width) - 1u;
    uint3 starts = uint3(0u, width, 2u * width);
    uint3 words = uint3(starts.x < 32u ? packed.x : packed.y,
                        starts.y < 32u ? packed.x : packed.y,
                        starts.z < 32u ? packed.x : packed.y);
    return (words >> (starts & 31u)) & mask;
}

// Three components of `width` bits in `len` bytes of vertex data at `at`.
uint3 vertex_fields(uint at, uint len, uint width) {
    return fields(bytes_at(verts, at, len), width);
}

// SNORM: the field sign-extended from `width` bits, scaled, and held at -1 so the most negative
// code reads as -1 as well.
float3 signed_unit(uint3 field, uint width, float scale) {
    uint spare_bits = 32u - width;
    return max(float3(asint(field << spare_bits) >> spare_bits) * scale, -1.0);
}

// The z of a two-component format.
float3 planar(float3 p) {
    return float3(p.xy, 0.0);
}

// Vertex `v` (the last one when `v` is past them) in its DXGI format, as three floats.
float3 fetch_vertex(uint v) {
    uint at = vertex_at + vertex_stride * min(v, vertex_count - 1u);
    switch (vertex_format) {
    case 6u: // R32G32B32_FLOAT
        return asfloat(verts.Load3(at));
    case 10u: // R16G16B16A16_FLOAT
        return f16tof32(vertex_fields(at, 6u, 16u));
    case 34u: // R16G16_FLOAT
        return planar(f16tof32(vertex_fields(at, 4u, 16u)));
    case 11u: // R16G16B16A16_UNORM
        return float3(vertex_fields(at, 6u, 16u)) * (1.0 / 65535.0);
    case 35u: // R16G16_UNORM
        return planar(float3(vertex_fields(at, 4u, 16u)) * (1.0 / 65535.0));
    case 13u: // R16G16B16A16_SNORM
        return signed_unit(vertex_fields(at, 6u, 16u), 16u, 1.0 / 32767.0);
    case 37u: // R16G16_SNORM
        return planar(signed_unit(vertex_fields(at, 4u, 16u), 16u, 1.0 / 32767.0));
    case 24u: // R10G10B10A2_UNORM
        return float3(vertex_fields(at, 4u, 10u)) * (1.0 / 1023.0);
    case 28u: // R8G8B8A8_UNORM
        return float3(vertex_fields(at, 3u, 8u)) * (1.0 / 255.0);
    case 49u: // R8G8_UNORM
        return planar(float3(vertex_fields(at, 3u, 8u)) * (1.0 / 255.0));
    case 31u: // R8G8B8A8_SNORM
        return signed_unit(vertex_fields(at, 3u, 8u), 8u, 1.0 / 127.0);
    case 51u: // R8G8_SNORM
        return planar(signed_unit(vertex_fields(at, 3u, 8u), 8u, 1.0 / 127.0));
    }
    return (float3)0.0;
}

// The vertex numbers of triangle `n`: from 16-bit or 32-bit indices, or 3n, 3n+1, 3n+2 when
// there are none.
uint3 triangle_corners(uint n) {
    uint corner = n * 3u;
    if (index_width == 0u) {
        return corner + uint3(0u, 1u, 2u);
    }
    if (index_width == 2u) {
        return fields(bytes_at(corner_ids, index_at + corner * 2u, 6u), 16u);
    }
    return corner_ids.Load3(index_at + corner * 4u);
}

// A point through the Transform3x4 rows.
float3 transformed(float3 p, float4 row0, float4 row1, float4 row2) {
    return float3(dot(row0.xyz, p) + row0.w, dot(row1.xyz, p) + row1.w, dot(row2.xyz, p) + row2.w);
}

[numthreads(GROUP_WIDTH, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    // The copy's header: the geometry count, each geometry's first triangle, and after the last
    // geometry's the total. The first thread of each geometry's dispatch writes its part.
    bool header_thread = id.x == 0u;
    if (header_thread) {
        uint slot = 4u + geometry_index * 4u;
        if (geometry_index == 0u) {
            copy_out.Store(0u, geometry_count);
        }
        copy_out.Store(slot, first_triangle);
        if (geometry_index == geometry_count - 1u) {
            copy_out.Store(slot + 4u, first_triangle + triangles);
        }
    }
    // Then 36 bytes a triangle, three corners of three floats.
    uint body = (geometry_count + 2u) * 4u;
    if (has_transform == 0u) {
        for (uint n = id.x; n < triangles; n += thread_count) {
            uint3 corners = triangle_corners(n);
            uint written = body + (first_triangle + n) * 36u;
            [unroll]
            for (uint c = 0u; c < 3u; c++) {
                copy_out.Store3(written + c * 12u, asuint(fetch_vertex(corners[c])));
            }
        }
    } else if (id.x < triangles) {
        // The rows are read once per thread, before its triangles.
        float4 row0 = asfloat(tf.Load4(xform_at));
        float4 row1 = asfloat(tf.Load4(xform_at + 16u));
        float4 row2 = asfloat(tf.Load4(xform_at + 32u));
        for (uint t = id.x; t < triangles; t += thread_count) {
            uint3 corners = triangle_corners(t);
            uint written = body + (first_triangle + t) * 36u;
            [unroll]
            for (uint c = 0u; c < 3u; c++) {
                float3 placed = transformed(fetch_vertex(corners[c]), row0, row1, row2);
                copy_out.Store3(written + c * 12u, asuint(placed));
            }
        }
    }
}
";

/// Copies `unit_count` 16-byte units of the pool (u0) from byte `from_byte` to byte `to_byte`,
/// threads looping by `thread_count`.
pub(super) const COPY: &str = r"
#define GROUP_WIDTH 64
// Root constants: the byte the copy is read from, the byte it is written to, the 16-byte units
// to move, and the threads dispatched.
cbuffer PoolMove : register(b0) { uint from_byte; uint to_byte; uint unit_count; uint thread_count; };
RWByteAddressBuffer positions_pool : register(u0);

[numthreads(GROUP_WIDTH, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    // Each thread moves every thread_count-th unit, starting at its own.
    for (uint unit = thread.x; unit < unit_count; unit += thread_count) {
        uint offset = unit * 16u;
        positions_pool.Store4(to_byte + offset, positions_pool.Load4(from_byte + offset));
    }
}
";
