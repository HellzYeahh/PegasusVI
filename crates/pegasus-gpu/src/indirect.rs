//! GPU-side indirect execution argument clamping and wide-dispatch splitting.
//!
//! Clamps indirect draw, dispatch, and mesh-dispatch argument buffers on the GPU
//! into a per-list scratch buffer via a CS 5.1 compute pass ([`SOURCE`]) before
//! `ExecuteIndirect`, preventing malformed/uninitialized compute outputs from
//! hanging the host driver and splitting console dispatches exceeding `65,535`
//! X-groups into [`SPLIT`] host dispatches.

use std::sync::OnceLock;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::AtomicU64;

use windows::Win32::Graphics::Direct3D::{Fxc::D3DCompile, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_TYPE_SRV,
    D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_SHADER_BYTECODE, ID3D12Device, ID3D12GraphicsCommandList,
    ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};
use windows::core::s;

use crate::barriers::{self, OwnWait};
use crate::host::{HostList, root_constants, root_signature_of, root_view};

/// CS 5.1 indirect argument clamp and split shader (compatible with both
/// Microsoft FXC and Wine/vkd3d-shader). `SPLIT` must equal Rust [`SPLIT`].
const SOURCE: &str = r#"
// One thread per argument record, 64 to a group. Each thread reads its
// record, bounds it and notes what it costs; the group's first thread
// charges the group's records to the list's budget with one exchange and
// finds the first that no longer fits; then each thread writes its record,
// emptied if it was refused.
cbuffer ClampJob : register(b0) {
    // 0 draw, 1 indexed draw, 2 dispatch, anything else a mesh dispatch.
    uint record_kind;
    // Bytes from one record to the next, read and written alike.
    uint record_bytes;
    // Records asked for; the count word may lower it.
    uint record_total;
    // Byte offset of the first record read.
    uint first_byte;
    // Bit 0: read the count word. Bit 2: a dispatch written as SPLIT
    // records of at most PER_DIMENSION groups in x. Bit 3: only look at
    // one record that runs unchanged.
    uint mode;
    // Byte offset of the count word; in the look, the program's tag.
    uint count_byte;
};
StructuredBuffer<uint> records_in : register(t0);
StructuredBuffer<uint> count_in : register(t1);
RWStructuredBuffer<uint> records_out : register(u0);
// The list's words. 0: work charged, in vertex instances or threads.
// 1 and 2: the most groups one mesh record asked, and all they asked.
// 5: records that were changed. 6: records looked at. 7 to 9: the look.
RWStructuredBuffer<uint> budget : register(u1);

static const uint COUNTED = 1u;
static const uint IN_PARTS = 4u;
static const uint LOOK_ONLY = 8u;
// What a list may run in all (2^27); past it, records run empty.
static const uint BUDGET = 134217728u;
// Vertices or indices per instance (2^23) from which a draw record is a
// slot the title never filled: it runs empty and costs nothing.
static const uint UNFILLED_DRAW = 8388608u;
// Vertex instances one draw may run (2^26).
static const uint DRAW_MOST = 67108864u;
// Groups in one dimension, and in one whole dispatch (2^20).
static const uint PER_DIMENSION = 65535u;
static const uint DISPATCH_MOST = 1048576u;
// Threads charged for one group of a dispatch and of a mesh dispatch.
static const uint DISPATCH_GROUP_COST = 64u;
static const uint MESH_GROUP_COST = 128u;
// Parts of a dispatch written in parts; it must equal the layer's.
static const uint SPLIT = 4;

// Per lane, for the first thread: the cost, the mesh groups asked, and
// whether the record changes if it runs and if it is refused (1 or 0).
groupshared uint lane_cost[64];
groupshared uint lane_asked[64];
groupshared uint lane_moves[64];
groupshared uint lane_drops[64];
// Lanes from here on whose record costs anything do not run.
groupshared uint run_below;

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    uint record = dtid.x;

    // How many records this dispatch bounds. The look at one record the
    // layer runs as the title made it bounds none: word 7 counts it when a
    // dimension passes PER_DIMENSION, word 9 then keeps the largest tag
    // of such a program, word 8 the largest x seen.
    uint bound = record_total;
    if ((mode & LOOK_ONLY) != 0) {
        if (record == 0) {
            uint look_at = first_byte / 4u;
            uint3 seen = uint3(records_in[look_at], records_in[look_at + 1u], records_in[look_at + 2u]);
            bool past = seen.x > PER_DIMENSION || seen.y > PER_DIMENSION || seen.z > PER_DIMENSION;
            uint prior;
            if (past) {
                InterlockedAdd(budget[7], 1u, prior);
                InterlockedMax(budget[9], count_byte, prior);
            }
            InterlockedMax(budget[8], seen.x, prior);
        }
        bound = 0;
    } else if ((mode & COUNTED) != 0) {
        bound = min(bound, count_in[count_byte / 4u]);
    }

    // The group's records; a group past the count has none and leaves
    // the list's words alone.
    uint group_first = record - lane;
    uint n = bound > group_first ? min(bound - group_first, 64u) : 0u;
    bool has_record = record < bound;
    uint words = record_bytes / 4u;
    uint read_at = first_byte / 4u + record * words;
    uint write_at = record * words;
    bool draw = record_kind <= 1u;
    bool in_parts = (mode & IN_PARTS) != 0;

    // Lanes without a record cost nothing and read nothing.
    uint3 asked = uint3(0u, 0u, 0u);
    uint3 kept = uint3(0u, 0u, 0u);
    uint cost = 0u;
    if (has_record && draw) {
        // A draw keeps its counts, its instances cut to DRAW_MOST vertex
        // instances in all, unless it is an unfilled slot.
        asked = uint3(records_in[read_at], records_in[read_at + 1u], 0u);
        uint per_instance = asked.x;
        uint instances = asked.y;
        if (per_instance >= UNFILLED_DRAW) {
            per_instance = 0u;
            instances = 0u;
        }
        instances = min(instances, DRAW_MOST / max(per_instance, 1u));
        kept = uint3(per_instance, instances, 0u);
        cost = per_instance * instances;
    } else if (has_record && record_kind == 2u) {
        // A dispatch: each dimension at most PER_DIMENSION, except x of a
        // flat one written in parts, which may fill every part (a record
        // that is not flat there is garbage nothing wrote). Past
        // DISPATCH_MOST groups in all it runs nothing.
        asked = uint3(records_in[read_at], records_in[read_at + 1u], records_in[read_at + 2u]);
        kept = min(asked, uint3(PER_DIMENSION, PER_DIMENSION, PER_DIMENSION));
        bool flat = kept.y <= 1u && kept.z <= 1u;
        if (in_parts && flat && asked.x <= SPLIT * PER_DIMENSION) {
            kept.x = asked.x;
        }
        // Both factors are at most PER_DIMENSION, or y is at most 1, so
        // the plane fits 32 bits; the division keeps the whole product
        // from having to.
        uint plane = kept.x * kept.y;
        if (plane != 0 && kept.z > DISPATCH_MOST / plane) {
            kept = uint3(0u, 0u, 0u);
        }
        cost = kept.x * kept.y * kept.z * DISPATCH_GROUP_COST;
    } else if (has_record) {
        // A mesh dispatch: the console's are flat. One asking more groups
        // in x than a dispatch runs is a slot the title never filled (all
        // ones): it runs nothing and asks nothing, since as PER_DIMENSION
        // groups its meshlets would read on through the garbage beside it.
        asked = uint3(records_in[read_at], records_in[read_at + 1u], records_in[read_at + 2u]);
        if (asked.x <= PER_DIMENSION) {
            kept = uint3(asked.x, min(asked.y, 1u), min(asked.z, 1u));
        }
        cost = kept.x * kept.y * kept.z * MESH_GROUP_COST;
    }
    lane_cost[lane] = cost;
    lane_asked[lane] = (has_record && record_kind > 2u) ? kept.x : 0u;
    bool moves = kept.x != asked.x || kept.y != asked.y || kept.z != asked.z;
    bool drops = asked.x != 0 || asked.y != 0 || asked.z != 0;
    lane_moves[lane] = (has_record && moves) ? 1u : 0u;
    lane_drops[lane] = (has_record && drops) ? 1u : 0u;
    GroupMemoryBarrierWithGroupSync();

    // The first thread sums the group's costs (BUDGET + 1 once past
    // BUDGET), adds them to the list's work up to BUDGET, walks them in
    // lane order to find the first that no longer fits (from there on only
    // free records run), and adds the group's numbers to the list's words,
    // one atomic each.
    if (lane == 0u && n != 0u) {
        uint total_cost = 0u;
        for (uint k = 0u; k < n; k++) {
            uint c = lane_cost[k];
            if (c > BUDGET - total_cost) {
                total_cost = BUDGET + 1u;
                break;
            }
            total_cost += c;
        }
        // Free records need no room, and then the budget is not read.
        uint room = 0u;
        if (total_cost != 0) {
            uint start;
            InterlockedAdd(budget[0], 0u, start);
            while (start < BUDGET) {
                uint target = min(start + total_cost, BUDGET);
                uint found;
                InterlockedCompareExchange(budget[0], start, target, found);
                if (found == start) {
                    break;
                }
                start = found;
            }
            room = start < BUDGET ? BUDGET - start : 0u;
        }
        uint refused_from = 64u;
        uint changed_count = 0u;
        uint mesh_largest = 0u;
        uint mesh_total = 0u;
        for (uint at = 0u; at < n; at++) {
            uint price = lane_cost[at];
            bool fits = price <= room;
            room = fits ? room - price : 0u;
            if (!fits) {
                refused_from = min(refused_from, at);
            }
            changed_count += fits ? lane_moves[at] : lane_drops[at];
            mesh_largest = max(mesh_largest, lane_asked[at]);
            mesh_total += lane_asked[at];
        }
        run_below = refused_from;
        uint was;
        if (mesh_total != 0) {
            InterlockedMax(budget[1], mesh_largest, was);
            InterlockedAdd(budget[2], mesh_total, was);
        }
        InterlockedAdd(budget[6], n, was);
        if (changed_count != 0u) {
            InterlockedAdd(budget[5], changed_count, was);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (!has_record) {
        return;
    }
    if (cost != 0 && lane >= run_below) {
        kept = uint3(0u, 0u, 0u);
    }
    if (!draw && in_parts) {
        // SPLIT records, three words each: the first PER_DIMENSION groups
        // in x in the first, the next in the second, and so on; parts past
        // the groups get none.
        uint left = kept.x;
        for (uint part = 0u; part < SPLIT; part++) {
            uint take = min(left, PER_DIMENSION);
            uint part_at = write_at + 3u * part;
            records_out[part_at] = take;
            records_out[part_at + 1u] = kept.y;
            records_out[part_at + 2u] = kept.z;
            left = left - take;
        }
        return;
    }
    // The bounded counts (two for a draw, three otherwise), then the rest
    // of the record as it was read.
    uint head = draw ? 2u : 3u;
    records_out[write_at] = kept.x;
    records_out[write_at + 1u] = kept.y;
    if (!draw) {
        records_out[write_at + 2u] = kept.z;
    }
    for (uint word = head; word < words; word += 1u) {
        records_out[write_at + word] = records_in[read_at + word];
    }
}
"#;

/// Compiled root signature and PSO for the indirect clamp compute shader.
struct ClampPso {
    signature: ID3D12RootSignature,
    state: ID3D12PipelineState,
}

// SAFETY: Host D3D12 root signatures and PSOs are immutable and free-threaded.
unsafe impl Send for ClampPso {}
// SAFETY: Shared read-only after creation.
unsafe impl Sync for ClampPso {}

fn cached_clamp_pso() -> Option<&'static ClampPso> {
    static INSTANCE: OnceLock<Option<ClampPso>> = OnceLock::new();
    INSTANCE
        .get_or_init(|| {
            let host = crate::host::host()?;
            match build(&host.device, SOURCE) {
                Ok(pso) => Some(pso),
                Err(err) => {
                    tracing::warn!(error = %err, "no argument clamp: indirect execution dropped");
                    None
                }
            }
        })
        .as_ref()
}

/// Exposes the compiled clamp PSO so `crate::pipeline::blobs` can inspect host
/// PSO cache header metadata.
pub(crate) fn clamp_pipeline() -> Option<&'static ID3D12PipelineState> {
    cached_clamp_pso().map(|pso| &pso.state)
}

unsafe fn blob_bytes(blob: &ID3DBlob) -> &[u8] {
    // SAFETY: Caller guarantees `blob` remains alive for the returned slice lifetime.
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    }
}

fn build_clamp_root_sig(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    let params: [D3D12_ROOT_PARAMETER; 5] = [
        root_constants(0, ROOT_CONST_DWORDS),
        root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
        root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
    ];
    root_signature_of(device, &params)
}

/// Compiles `hlsl` as CS 5.1 and builds the clamp root signature and compute PSO.
fn build(device: &ID3D12Device, hlsl: &str) -> windows::core::Result<ClampPso> {
    let mut code: Option<ID3DBlob> = None;
    let mut errs: Option<ID3DBlob> = None;
    let src_name = s!("indirect_clamp");
    let entry_fn = s!("main");
    let target_profile = s!("cs_5_1");
    let macros = None;
    let includes = None;

    // SAFETY: Valid HLSL bytes and NUL-terminated static strings outlive `D3DCompile`.
    let compile_res = unsafe {
        D3DCompile(
            hlsl.as_ptr().cast(),
            hlsl.len(),
            src_name,
            macros,
            includes,
            entry_fn,
            target_profile,
            0,
            0,
            &mut code,
            Some(&mut errs),
        )
    };
    if let Err(err) = compile_res {
        if let Some(err_blob) = errs.as_ref() {
            // SAFETY: `err_blob` is live here.
            let msg = String::from_utf8_lossy(unsafe { blob_bytes(err_blob) });
            tracing::warn!("argument clamp: its shader did not compile: {msg}");
        }
        return Err(err);
    }

    let code_blob = code.ok_or_else(windows::core::Error::empty)?;
    let signature = build_clamp_root_sig(device)?;
    // SAFETY: `code_blob` stays alive through `CreateComputePipelineState`; non-owning root sig ref.
    let state = unsafe {
        let bytes = blob_bytes(&code_blob);
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&signature),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        };
        device.CreateComputePipelineState(&pso_desc)?
    };
    Ok(ClampPso { signature, state })
}

const ROOT_SLOT_CONSTS: u32 = 0;
const ROOT_SLOT_SRC: u32 = 1;
const ROOT_SLOT_COUNT: u32 = 2;
const ROOT_SLOT_DST: u32 = 3;
const ROOT_SLOT_BUDGET: u32 = 4;
const ROOT_CONST_DWORDS: u32 = 6;

const KIND_DISPATCH: u32 = 2;

/// Number of split host dispatch parts, max X-groups per part, and bytes per part record.
pub(crate) const SPLIT: u32 = 4;
pub(crate) const PART: u32 = 65_535;
pub(crate) const PART_BYTES: u64 = 12;

const IN_PARTS: u32 = 4;
#[cfg(feature = "diagnostics")]
const CHECK_ONLY: u32 = 8;

#[inline]
fn min_record_bytes(kind: u32) -> Option<u32> {
    let dwords = match kind {
        0 => 4,
        1 => 5,
        KIND_DISPATCH | 10 => 3,
        _ => return None,
    };
    Some(dwords * 4)
}

/// Validates stride, alignment, and 32-bit total byte span for an indirect clamp call.
fn validate_layout(
    layout: (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let (kind, stride, record_count) = layout;
    let min_bytes = min_record_bytes(kind)?;
    if stride < min_bytes || stride % 4 != 0 || !src_offset.is_multiple_of(4) {
        return None;
    }
    if count_offset.is_some_and(|off| off % 4 != 0) {
        return None;
    }
    let span = u64::from(stride).checked_mul(u64::from(record_count))?;
    (span <= u64::from(u32::MAX)).then_some(span)
}

/// Computes `(gpu_base, byte_offset_u32)` within 32-bit structured-buffer indexing range.
fn rebase_window(base: u64, offset: u64, span: u64) -> Option<(u64, u32)> {
    match offset.checked_add(span) {
        Some(end) if end <= u64::from(u32::MAX) => Some((base, offset as u32)),
        _ => Some((base.checked_add(offset)?, 0)),
    }
}

/// Clamps and splits a wide indirect dispatch record into [`SPLIT`] consecutive
/// 12-byte records in `list`'s indirect scratch buffer, followed by `OwnWait::AfterClamp`.
pub(crate) fn bound_split(
    list: &HostList,
    src: (&ID3D12Resource, u64),
) -> Option<(ID3D12Resource, u64)> {
    let layout = (KIND_DISPATCH, PART_BYTES as u32, 1);
    validate_layout(layout, src.1, None)?;
    let pso = cached_clamp_pso()?;
    let budget_va = list.budget()?;
    let (scratch, offset) = list.indirect_slot(u64::from(SPLIT) * PART_BYTES)?;
    if !record_clamp(
        pso,
        list.d3d_list(),
        (&scratch, offset),
        budget_va,
        src,
        None,
        layout,
        IN_PARTS,
    ) {
        return None;
    }
    barriers::wait(list, OwnWait::AfterClamp);
    Some((scratch, offset))
}

/// Classification explaining why an indirect dispatch shader can run unsplit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CountBound {
    CpuCapped,
    PerGroup,
    PerTile,
    Unchecked,
}

/// Sorted hashes of shaders whose indirect dispatches can exceed `65,535` X-groups.
static OVER: [&str; 11] = [
    "0ea6fac38d096770",
    "1f1fbd86759b3da2",
    "2dc364df5d3278b8",
    "34992f2b65a789a5",
    "559d9f0184e15fe3",
    "71883e40620a567a",
    "940c2635dc1312f4",
    "b96880482a17f632",
    "c4183d3cbee28e8e",
    "cad2edef5ecea3ba",
    "e4a9f58e3acfcf7b",
];

/// Sorted hashes of audited shaders with known upper bounds <= `65,535` X-groups.
static BOUNDED: [(&str, CountBound); 83] = [
    ("0184869d6e47e5fa", CountBound::PerGroup),
    ("037ba4fa5aecbf89", CountBound::PerGroup),
    ("06796b9a23b4a7b1", CountBound::PerGroup),
    ("0a4eca09cad151c0", CountBound::PerGroup),
    ("0d6e8ac93ccea91b", CountBound::PerGroup),
    ("13f18b271bfdaca6", CountBound::PerGroup),
    ("1ac5f63486c4698b", CountBound::PerGroup),
    ("20ab5ea44cad8dca", CountBound::PerGroup),
    ("26cf79a814c4a7c8", CountBound::PerGroup),
    ("2854b7f2e22168ed", CountBound::PerTile),
    ("2862e80ae0bfbd1f", CountBound::PerGroup),
    ("2d1a812e23c2b70f", CountBound::PerGroup),
    ("2dc1a06791036e46", CountBound::PerGroup),
    ("374e035a642e7955", CountBound::PerTile),
    ("38c735dff962d023", CountBound::PerGroup),
    ("3b471c122be79b3e", CountBound::CpuCapped),
    ("481d8caa494c661c", CountBound::PerGroup),
    ("4a88a9732b2f30c4", CountBound::PerGroup),
    ("4c97c2ac777ebc3c", CountBound::PerGroup),
    ("4c9cd93d98b9347f", CountBound::PerGroup),
    ("4fed4bf6248dbea2", CountBound::PerGroup),
    ("542917a7b1af4dcd", CountBound::PerGroup),
    ("5b919f378a79b1a1", CountBound::PerGroup),
    ("5d31643ffcd84085", CountBound::PerGroup),
    ("5d6ccbb896943e8f", CountBound::PerTile),
    ("5e197ce95da2d6ad", CountBound::PerGroup),
    ("63381c3250b287fa", CountBound::PerTile),
    ("6697dff15287e544", CountBound::PerGroup),
    ("6f47c21364591991", CountBound::PerTile),
    ("7398df71d31fc190", CountBound::PerGroup),
    ("756fa3f4e4b4e935", CountBound::PerGroup),
    ("764ca63daec9c616", CountBound::CpuCapped),
    ("776d835da5ffa646", CountBound::PerGroup),
    ("782e8e19cfa21ce1", CountBound::PerGroup),
    ("7a071f906f98311b", CountBound::PerGroup),
    ("7c1419b5888b6d38", CountBound::PerGroup),
    ("7cd148448c6f5f5e", CountBound::PerTile),
    ("84eafa50504bc9ef", CountBound::PerGroup),
    ("85f8e9aba7fde2a6", CountBound::PerGroup),
    ("87df99711607dd60", CountBound::PerGroup),
    ("8a7b68076089f7a8", CountBound::PerGroup),
    ("8bbcbda6008eaa37", CountBound::PerGroup),
    ("8d0899ce5fcf72a7", CountBound::PerGroup),
    ("90f66a7ce8cd6085", CountBound::PerGroup),
    ("9146291b38ea9ce1", CountBound::CpuCapped),
    ("915ed81ea580a276", CountBound::PerGroup),
    ("919bafe017d59512", CountBound::PerGroup),
    ("95233550c259a69e", CountBound::PerGroup),
    ("962a7cfc5520cf4f", CountBound::PerGroup),
    ("982f3cccd5c04294", CountBound::PerGroup),
    ("9c15f00bc28065f6", CountBound::PerGroup),
    ("9c6637ef8c1f1d96", CountBound::PerGroup),
    ("a76402b7158613cf", CountBound::PerGroup),
    ("a9983f75e1e974a1", CountBound::PerGroup),
    ("aa1b3f9d32f16240", CountBound::PerTile),
    ("ab8bd5a9904baf76", CountBound::PerGroup),
    ("b3077d23eaff71b8", CountBound::PerGroup),
    ("b461734931c923ed", CountBound::PerGroup),
    ("b4939788e50c1ed7", CountBound::PerGroup),
    ("b90ad53ea8b086b0", CountBound::PerGroup),
    ("bba90b2f0ff2eada", CountBound::PerGroup),
    ("bc6ca78d5425c179", CountBound::PerGroup),
    ("c33149466b5352ed", CountBound::PerGroup),
    ("c5c4a7e31b5aa399", CountBound::PerGroup),
    ("c7feccae4e01e454", CountBound::PerGroup),
    ("ce30cb330ef34306", CountBound::PerGroup),
    ("d1934235b4c1a802", CountBound::PerGroup),
    ("d6328cc01ebc6026", CountBound::PerTile),
    ("d650520811a54b13", CountBound::PerTile),
    ("d9978c76c746d809", CountBound::PerGroup),
    ("dafaedf3b3cf3c09", CountBound::PerGroup),
    ("db18772fff8e2c62", CountBound::PerGroup),
    ("dd1a1a8167ae636e", CountBound::PerGroup),
    ("df3aef23e6df0b24", CountBound::PerGroup),
    ("e1efefa86dc88889", CountBound::PerGroup),
    ("e5008781a83e9e6d", CountBound::PerGroup),
    ("e510f34f4e2abadb", CountBound::PerGroup),
    ("e71c92f2a86c8760", CountBound::PerGroup),
    ("e8dae012dd07a9ba", CountBound::CpuCapped),
    ("ede59e0c382bd4d9", CountBound::PerGroup),
    ("fb251bdc3c450bd3", CountBound::PerGroup),
    ("fc5e66f8f873d3bb", CountBound::CpuCapped),
    ("ff6fdf23ce0b9048", CountBound::PerTile),
];

/// Returns `None` if `program_hash` requires split execution, or its [`CountBound`] reason otherwise.
pub(crate) fn bounded(program_hash: &str) -> Option<CountBound> {
    if OVER.binary_search(&program_hash).is_ok() {
        return None;
    }
    match BOUNDED.binary_search_by_key(&program_hash, |&(h, _)| h) {
        Ok(idx) => Some(BOUNDED[idx].1),
        Err(_) => Some(CountBound::Unchecked),
    }
}

/// Diagnostics: inspects an unsplit indirect dispatch record on the GPU without
/// modifying it, recording oversized group counts in list budget words 7..=9.
#[cfg(feature = "diagnostics")]
pub(crate) fn record_check(list: &HostList, src: (&ID3D12Resource, u64), program_tag: u32) -> bool {
    let (record_buf, record_off) = src;
    let Some(bytes) = validate_layout((KIND_DISPATCH, PART_BYTES as u32, 1), record_off, None)
    else {
        return false;
    };
    let (Some(pso), Some(budget_va)) = (cached_clamp_pso(), list.budget()) else {
        return false;
    };
    // SAFETY: Live host buffer resource.
    let base_va = unsafe { record_buf.GetGPUVirtualAddress() };
    let (src_va, offset_u32) =
        rebase_window(base_va, record_off, bytes).unwrap_or((base_va + record_off, 0));
    if src_va % 4 != 0 || budget_va % 4 != 0 {
        return false;
    }
    list.note_op(|| {
        String::from("check (ours): group counts of a record run as made, by its count's bound")
    });
    let consts = [
        KIND_DISPATCH,
        PART_BYTES as u32,
        1,
        offset_u32,
        CHECK_ONLY,
        program_tag,
    ];
    dispatch(
        pso,
        list.d3d_list(),
        budget_va,
        [src_va, src_va, budget_va],
        consts,
        1,
    );
    true
}

#[cfg(feature = "diagnostics")]
pub(crate) static EXEMPT_ASKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Records the clamp compute dispatch into `cmd` without inserting barriers.
#[allow(clippy::too_many_arguments)]
fn record_clamp(
    pso: &ClampPso,
    cmd: &ID3D12GraphicsCommandList,
    dst: (&ID3D12Resource, u64),
    budget_va: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    layout: (u32, u32, u32),
    flags: u32,
) -> bool {
    let (dst_buf, dst_off) = dst;
    let (src_buf, src_off) = src;
    let Some(span_bytes) = validate_layout(layout, src_off, count.map(|(_, off)| off)) else {
        return false;
    };
    // SAFETY: Both input and scratch resources are live D3D12 buffers.
    let (src_base, dst_va) = unsafe {
        (
            src_buf.GetGPUVirtualAddress(),
            dst_buf.GetGPUVirtualAddress() + dst_off,
        )
    };
    if src_base % 4 != 0 || dst_va % 4 != 0 || !budget_va.is_multiple_of(4) {
        return false;
    }
    let Some((src_va, src_word_off)) = rebase_window(src_base, src_off, span_bytes) else {
        return false;
    };

    let (count_va, count_bit, count_word_off) = match count {
        None => (src_va, 0u32, 0u32),
        Some((cnt_buf, cnt_off)) => {
            // SAFETY: Live count buffer resource.
            let cnt_base = unsafe { cnt_buf.GetGPUVirtualAddress() };
            if cnt_base % 4 != 0 {
                return false;
            }
            let Some((va, word)) = rebase_window(cnt_base, cnt_off, 4) else {
                return false;
            };
            (va, 1u32, word)
        }
    };

    let (kind, stride, records) = layout;
    let consts = [
        kind,
        stride,
        records,
        src_word_off,
        count_bit | flags,
        count_word_off,
    ];
    dispatch(
        pso,
        cmd,
        budget_va,
        [src_va, count_va, dst_va],
        consts,
        records,
    );
    true
}

fn dispatch(
    pso: &ClampPso,
    cmd: &ID3D12GraphicsCommandList,
    budget_va: u64,
    vas: [u64; 3],
    consts: [u32; 6],
    records: u32,
) {
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    let groups = records.div_ceil(64);
    if groups == 0 {
        return;
    }
    let [src_va, count_va, dst_va] = vas;
    // SAFETY: Open command list, valid compiled PSO/root sig, and 4-byte-aligned buffer VAs.
    unsafe {
        cmd.SetComputeRootSignature(&pso.signature);
        cmd.SetPipelineState(&pso.state);
        cmd.SetComputeRootUnorderedAccessView(ROOT_SLOT_BUDGET, budget_va);
        cmd.SetComputeRoot32BitConstants(
            ROOT_SLOT_CONSTS,
            ROOT_CONST_DWORDS,
            consts.as_ptr().cast(),
            0,
        );
        cmd.SetComputeRootShaderResourceView(ROOT_SLOT_SRC, src_va);
        cmd.SetComputeRootShaderResourceView(ROOT_SLOT_COUNT, count_va);
        cmd.SetComputeRootUnorderedAccessView(ROOT_SLOT_DST, dst_va);
        cmd.Dispatch(groups, 1, 1);
    }
}

#[cfg(test)]
mod clamp_tests;

#[cfg(test)]
mod pins;
