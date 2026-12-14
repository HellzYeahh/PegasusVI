//! Bounds on the argument records of indirect execution, applied on the GPU
//! right before the records are used.
//!
//! The title's compute passes write most indirect records. If we drop or
//! mistranslate one of those passes, the record keeps whatever bytes were
//! there, and a draw of billions of vertices or a dispatch beyond what the
//! host accepts keeps the GPU busy until the driver is reset. So each active
//! record is copied, with its counts clamped, into a device-local scratch
//! buffer by a compute shader of ours ([`SOURCE`], compiled at
//! run time by the system's compiler as a 5.1 shader). The title's argument
//! and count buffers are never written.
//!
//! **Ordering.** Every clamp in a recording writes its own place in the
//! list's scratch buffer (`HostList::indirect_slot`), which stays in the
//! common state like the host copies. The title's barrier before the
//! execution, widened to cover the clamp's compute read
//! (`crate::barriers` `Read::widen`), orders the record's write before the
//! clamp reads it; one global barrier after the clamp
//! (`crate::barriers::OwnWait::AfterClamp`) orders the clamp's write before the
//! execution fetches it. The budget words are only touched by the shader's
//! atomics, unordered between clamps; the executions reading the scratch
//! add no barrier of their own.
//!
//! **Counts and budget.** With a count buffer, threads at or past
//! `min(max, count)` return early: they charge nothing and read no unwritten
//! tail. Each list has a budget of 2^27 vertex instances or threads (a group
//! costs 64, a mesh group 128); active records past it run empty. The sum
//! saturates rather than wrapping, so thousands of garbage records cannot
//! run for seconds either.
//!
//! **Unfilled slots.** A draw record asking 2^23 or more vertices or indices
//! per instance, or a mesh record over 65,535 groups, is a slot the title
//! left filled with ones; it runs empty and is not charged.
//!
//! The limits (under 2^23 vertices per instance, 2^26 vertex instances,
//! 65,535 groups per dimension and 2^20 per dispatch, one-dimensional mesh
//! dispatches, the budget) would also cut genuine work past them; raise
//! them if the title ever needs more.

#[cfg(feature = "diagnostics")]
use std::sync::atomic::AtomicU64;

use windows::Win32::Graphics::Direct3D::{Fxc::D3DCompile, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};
use windows::core::s;

use crate::barriers::{self, OwnWait};
use crate::host::HostList;

/// The clamp shader. `D3DCompile` may be Microsoft's compiler or, under
/// Wine, vkd3d-shader's, which has no methods on byte-address buffers, no
/// `[allow_uav_condition]` and no root signature inside the source.
///
/// This text has been compiled and run only with Microsoft's compiler (on
/// the device, by the tests in `clamp_tests`), not with vkd3d-shader. It is
/// kept to the constructs of the text it replaced, which did run under
/// Wine: one entry function and no other functions, no macros, the same
/// intrinsics (`min`, `max`, the `Interlocked` atomics on the budget words,
/// `GroupMemoryBarrierWithGroupSync`), `uint`, `uint3` and `bool` values,
/// root views over structured `uint` buffers, group-shared `uint` arrays
/// and words, and the same statement and operator forms. It uses no
/// construct that text lacked. Its `SPLIT` must equal ours ([`SPLIT`]).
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

/// The compiled clamp: its root signature and compute pipeline.
struct ClampPso {
    signature: ID3D12RootSignature,
    state: ID3D12PipelineState,
}

// SAFETY: D3D12 root signatures and pipeline states are free-threaded.
unsafe impl Send for ClampPso {}
// SAFETY: as above; neither is mutated after creation.
unsafe impl Sync for ClampPso {}

/// The clamp, built once on first use. If it cannot be built, indirect
/// execution is dropped for the whole run (said once).
fn pipeline() -> Option<&'static ClampPso> {
    static BUILT: std::sync::OnceLock<Option<ClampPso>> = std::sync::OnceLock::new();
    let built = BUILT.get_or_init(|| {
        let made = crate::host::host()
            .ok_or_else(windows::core::Error::empty)
            .and_then(|h| build(&h.device, SOURCE));
        made.inspect_err(
            |why| tracing::warn!(error = %why, "no argument clamp: indirect execution dropped"),
        )
        .ok()
    });
    built.as_ref()
}

/// The clamp's pipeline state. Every run can create it, so
/// `crate::pipeline::blobs` uses it to learn what the host writes about
/// itself into a cached pipeline blob.
pub(crate) fn clamp_pipeline() -> Option<&'static ID3D12PipelineState> {
    pipeline().map(|p| &p.state)
}

/// The bytes a blob holds.
///
/// # Safety
/// The blob must be alive for the returned slice's lifetime.
unsafe fn blob_bytes(blob: &ID3DBlob) -> &[u8] {
    // SAFETY: a blob's pointer and size describe its own buffer.
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    }
}

/// Compiles `source` and creates the clamp on `device`: compilation first,
/// then the root signature, then the pipeline.
fn build(device: &ID3D12Device, source: &str) -> windows::core::Result<ClampPso> {
    let mut bytecode: Option<ID3DBlob> = None;
    let mut messages: Option<ID3DBlob> = None;
    // SAFETY: `source` and the literal names outlive the call; the out
    // pointers are our locals.
    let result = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("indirect_clamp"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut bytecode,
            Some(&mut messages),
        )
    };
    if let Err(failure) = result {
        if let Some(messages) = &messages {
            // SAFETY: `messages` is alive here.
            let log = String::from_utf8_lossy(unsafe { blob_bytes(messages) });
            tracing::warn!("argument clamp: its shader did not compile: {log}");
        }
        return Err(failure);
    }
    let bytecode = bytecode.ok_or_else(windows::core::Error::empty)?;
    let signature = root_layout(device)?;
    // SAFETY: `bytecode` lives through the call; the description borrows the
    // root signature without adding a reference, as D3D12 expects.
    let state = unsafe {
        let program = blob_bytes(&bytecode);
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&signature),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: program.as_ptr().cast(),
                BytecodeLength: program.len(),
            },
            ..Default::default()
        };
        device.CreateComputePipelineState(&desc)?
    };
    Ok(ClampPso { signature, state })
}

/// Root parameter slots, in the shader's register order.
mod slot {
    /// Six constants at b0.
    pub(super) const CONSTANTS: u32 = 0;
    /// The records read (t0) and the count buffer (t1).
    pub(super) const RECORDS: u32 = 1;
    pub(super) const COUNT: u32 = 2;
    /// The records written (u0) and the list's budget words (u1).
    pub(super) const OUT: u32 = 3;
    pub(super) const BUDGET: u32 = 4;
}

/// Words of constants the shader takes.
const CONSTANT_WORDS: u32 = 6;

/// Constants at b0, then SRVs t0 and t1, then UAVs u0 and u1.
fn root_layout(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    use crate::host::{root_constants, root_signature_of, root_view};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_TYPE_SRV as SRV,
        D3D12_ROOT_PARAMETER_TYPE_UAV as UAV,
    };
    let views = [(SRV, 0), (SRV, 1), (UAV, 0), (UAV, 1)];
    let parameters: Vec<D3D12_ROOT_PARAMETER> = std::iter::once(root_constants(0, CONSTANT_WORDS))
        .chain(views.map(|(kind, register)| root_view(kind, register)))
        .collect();
    root_signature_of(device, &parameters)
}

/// Record kinds the clamp knows: draws (0), indexed draws (1), dispatches
/// (2), and mesh dispatches (anything above 2; the host's is 10).
const DISPATCH: u32 = 2;

/// The smallest record of a kind, in bytes; `None` for a kind we never clamp.
fn record_size(kind: u32) -> Option<u32> {
    let words = match kind {
        0 => 4,
        1 => 5,
        DISPATCH | 10 => 3,
        _ => return None,
    };
    Some(words * 4)
}

/// The scratch bytes a clamp of `records` records of `kind`, `stride` bytes
/// apart, needs: `None` when the stride is too short or off four bytes,
/// either offset is off four bytes, or the total passes 32 bits.
fn validate_layout(
    (kind, stride, records): (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let aligned = |value: u64| value % 4 == 0;
    let fits = stride >= record_size(kind)?
        && aligned(u64::from(stride))
        && aligned(src_offset)
        && count_offset.is_none_or(aligned);
    if !fits {
        return None;
    }
    let total = u64::from(stride).checked_mul(u64::from(records))?;
    (total <= u64::from(u32::MAX)).then_some(total)
}

/// A buffer address the shader can index in 32-bit words: the buffer's
/// base with the offset passed as a constant when `offset + span` fits 32
/// bits, else the base moved up to the offset (`None` on overflow) and 0.
fn window(base: u64, offset: u64, span: u64) -> Option<(u64, u32)> {
    let small = offset
        .checked_add(span)
        .is_some_and(|end| end <= u64::from(u32::MAX));
    if small {
        Some((base, offset as u32))
    } else {
        Some((base.checked_add(offset)?, 0))
    }
}

/// How many parts [`bound_split`] cuts a dispatch into, the most groups in
/// x each part runs, and the bytes of one part's record. Four parts give
/// 262,140 groups in x; the programs of [`OVER`] ask up to 129,600 at a
/// 3840x2160 scene (two parts gave 131,070, with no headroom past that).
pub(crate) const SPLIT: u32 = 4;
pub(crate) const PART: u32 = 65_535;
pub(crate) const PART_BYTES: u64 = 12;

/// Flags added to the shader's `has_count` word: the dispatch is written in
/// parts.
const IN_PARTS: u32 = 4;
/// Flag for the check of a record executed unchanged ([`record_check`]).
#[cfg(feature = "diagnostics")]
const CHECK_ONLY: u32 = 1 << 3;

/// Records into `list` the clamp of one dispatch record at `src`, of a
/// program with a group base (`pegasus_shader::emit::USER_GROUP_BASE`) that
/// is one of [`OVER`]. The record is written as [`SPLIT`] consecutive
/// records into the list's scratch: the first runs the first [`PART`]
/// groups in x, the next the following ones, and so on (empty when none are
/// left). The console runs up to 115,200 groups in one such dispatch (the
/// final gather of indirect light: 8 per 16x16 tile at 2560x1440); clamped
/// to one host dispatch, the bottom tiles of the screen kept stale light.
/// Returns the scratch buffer and the offset of the first part.
pub(crate) fn bound_split(
    list: &HostList,
    src: (&ID3D12Resource, u64),
) -> Option<(ID3D12Resource, u64)> {
    let layout = (DISPATCH, PART_BYTES as u32, 1);
    validate_layout(layout, src.1, None)?;
    let clamp = pipeline()?;
    let budget = list.budget()?;
    let (scratch, offset) = list.indirect_slot(u64::from(SPLIT) * PART_BYTES)?;
    let target = (&scratch, offset);
    clamp_then_order(list, clamp, target, budget, src, None, layout, IN_PARTS)
        .then_some((scratch, offset))
}

/// Why an indirect dispatch of a program with a group base runs as the
/// title made it rather than in parts ([`bounded`]): what keeps its record
/// at or under [`PART`] groups in x at every render size we use (at most
/// 3840x2160, 240 x 136 tiles of 16 pixels), or that nothing read says it
/// can pass that. Its value indexes the diagnostics counts in `crate::draw`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CountBound {
    /// The CPU writes the count and caps it (the batch cull's blocks: 17
    /// and 1,024 at most).
    CpuCapped,
    /// Its writer adds a fixed amount once per group of a dispatch of its own
    /// (classified gathers, up to 9,180 at 2160p; reconstruction, 1,170 at
    /// 1080p; water simulation, 1,024).
    PerGroup,
    /// Its writer adds once per 16x16 screen tile (up to 32,640).
    PerTile,
    /// No bound was read and nothing read says the record can pass the limit
    /// (it is not in [`OVER`]); diagnostics builds check each such record
    /// ([`record_check`]).
    Unchecked,
}

/// Programs whose indirect dispatches run in parts ([`bound_split`]):
/// their writer's arithmetic lets the record pass [`PART`] groups in x at a
/// render size we use. Sorted by hash.
static OVER: [&str; 11] = [
    "0ea6fac38d096770", // DenoiseShadowMaskLDSPacked (seen from its content)
    "1f1fbd86759b3da2", // ProjDecalReduceClassification_Scalarized (129,600 at 2160p)
    "2dc364df5d3278b8", // FinalGather_0_1_1_0 (115,200 at 1440p)
    "34992f2b65a789a5", // TemporalResolve1_Alpha (129,600 at 2160p)
    "559d9f0184e15fe3", // TraceShadowRays_Checkerboard (seen from its content)
    "71883e40620a567a", // TemporalResolve2_Opaque_FrameStatistics (129,600 at 2160p)
    "940c2635dc1312f4", // FinalGather_1_1_1_0 (115,200 at 1440p)
    "b96880482a17f632", // ProjDecalReduceClassification_Vectorized (as its scalar twin)
    "c4183d3cbee28e8e", // ProjDecalResolve_Vectorized (as its scalar twin)
    "cad2edef5ecea3ba", // Transmission (129,600 at 2160p)
    "e4a9f58e3acfcf7b", // ProjDecalResolve_Scalarized (as the reduce pass)
];

/// Programs whose record bound was read ([`CountBound`]). Sorted by hash.
static BOUNDED: [(&str, CountBound); 83] = [
    ("0184869d6e47e5fa", CountBound::PerGroup), // classified gather 8
    ("037ba4fa5aecbf89", CountBound::PerGroup), // classified gather 15
    ("06796b9a23b4a7b1", CountBound::PerGroup), // raymarched local lights, classified 13
    ("0a4eca09cad151c0", CountBound::PerGroup), // classified gather 31
    ("0d6e8ac93ccea91b", CountBound::PerGroup), // raymarched local lights, classified 6
    ("13f18b271bfdaca6", CountBound::PerGroup), // raymarched local lights, classified 28
    ("1ac5f63486c4698b", CountBound::PerGroup), // raymarched local lights, classified 30
    ("20ab5ea44cad8dca", CountBound::PerGroup), // raymarched local lights, classified 3
    ("26cf79a814c4a7c8", CountBound::PerGroup), // classified gather 25
    ("2854b7f2e22168ed", CountBound::PerTile),  // near-plane tile classification, early out
    ("2862e80ae0bfbd1f", CountBound::PerGroup), // classified gather 5
    ("2d1a812e23c2b70f", CountBound::PerGroup), // raymarched local lights, classified 11
    ("2dc1a06791036e46", CountBound::PerGroup), // raymarched local lights, classified 8
    ("374e035a642e7955", CountBound::PerTile), // near-plane tile classification, bounds check, early out
    ("38c735dff962d023", CountBound::PerGroup), // water sweep
    ("3b471c122be79b3e", CountBound::CpuCapped), // batch cull of meshlets
    ("481d8caa494c661c", CountBound::PerGroup), // classified gather 22
    ("4a88a9732b2f30c4", CountBound::PerGroup), // raymarched local lights, classified 10
    ("4c97c2ac777ebc3c", CountBound::PerGroup), // raymarched local lights, classified 5
    ("4c9cd93d98b9347f", CountBound::PerGroup), // raymarched local lights, classified 15
    ("4fed4bf6248dbea2", CountBound::PerGroup), // raymarched local lights, classified 29
    ("542917a7b1af4dcd", CountBound::PerGroup), // raymarched local lights, classified 21
    ("5b919f378a79b1a1", CountBound::PerGroup), // raymarched local lights, classified 19
    ("5d31643ffcd84085", CountBound::PerGroup), // classified gather 27
    ("5d6ccbb896943e8f", CountBound::PerTile), // near-plane tile classification
    ("5e197ce95da2d6ad", CountBound::PerGroup), // raymarched local lights, classified 22
    ("63381c3250b287fa", CountBound::PerTile), // standard spatial filter
    ("6697dff15287e544", CountBound::PerGroup), // raymarched local lights, classified 16
    ("6f47c21364591991", CountBound::PerTile), // near-plane tile classification, bounds check
    ("7398df71d31fc190", CountBound::PerGroup), // raymarched local lights, classified 4
    ("756fa3f4e4b4e935", CountBound::PerGroup), // classified gather 29
    ("764ca63daec9c616", CountBound::CpuCapped), // batch cull of meshlets, paraboloid shadows
    ("776d835da5ffa646", CountBound::PerGroup), // classified gather 18
    ("782e8e19cfa21ce1", CountBound::PerGroup), // raymarched local lights, classified 12
    ("7a071f906f98311b", CountBound::PerGroup), // raymarched local lights, classified 20
    ("7c1419b5888b6d38", CountBound::PerGroup), // classified gather 4
    ("7cd148448c6f5f5e", CountBound::PerTile), // tile clear
    ("84eafa50504bc9ef", CountBound::PerGroup), // classified gather 16
    ("85f8e9aba7fde2a6", CountBound::PerGroup), // classified gather 20
    ("87df99711607dd60", CountBound::PerGroup), // classified gather 19
    ("8a7b68076089f7a8", CountBound::PerGroup), // classified gather 17
    ("8bbcbda6008eaa37", CountBound::PerGroup), // classified gather 2
    ("8d0899ce5fcf72a7", CountBound::PerGroup), // raymarched local lights, classified 9
    ("90f66a7ce8cd6085", CountBound::PerGroup), // classified gather 7
    ("9146291b38ea9ce1", CountBound::CpuCapped), // batch cull argument setup
    ("915ed81ea580a276", CountBound::PerGroup), // classified gather 3
    ("919bafe017d59512", CountBound::PerGroup), // classified gather 11
    ("95233550c259a69e", CountBound::PerGroup), // raymarched local lights, classified 31
    ("962a7cfc5520cf4f", CountBound::PerGroup), // raymarched local lights, classified 7
    ("982f3cccd5c04294", CountBound::PerGroup), // raymarch reconstruction, classified, no alpha
    ("9c15f00bc28065f6", CountBound::PerGroup), // raymarched local lights, classified 0
    ("9c6637ef8c1f1d96", CountBound::PerGroup), // classified gather 13
    ("a76402b7158613cf", CountBound::PerGroup), // classified gather 23
    ("a9983f75e1e974a1", CountBound::PerGroup), // raymarched local lights, classified 14
    ("aa1b3f9d32f16240", CountBound::PerTile), // tile fill
    ("ab8bd5a9904baf76", CountBound::PerGroup), // raymarched local lights, classified 2
    ("b3077d23eaff71b8", CountBound::PerGroup), // classified gather 14
    ("b461734931c923ed", CountBound::PerGroup), // raymarched local lights, classified 18
    ("b4939788e50c1ed7", CountBound::PerGroup), // classified gather 12
    ("b90ad53ea8b086b0", CountBound::PerGroup), // raymarched local lights, classified 26
    ("bba90b2f0ff2eada", CountBound::PerGroup), // classified gather 9
    ("bc6ca78d5425c179", CountBound::PerGroup), // classified gather 1
    ("c33149466b5352ed", CountBound::PerGroup), // classified gather 28
    ("c5c4a7e31b5aa399", CountBound::PerGroup), // raymarched local lights, classified 27
    ("c7feccae4e01e454", CountBound::PerGroup), // classified gather 0
    ("ce30cb330ef34306", CountBound::PerGroup), // classified gather 10
    ("d1934235b4c1a802", CountBound::PerGroup), // raymarched local lights, classified 17
    ("d6328cc01ebc6026", CountBound::PerTile), // tile fill, bounds check
    ("d650520811a54b13", CountBound::PerTile), // tile clear, bounds check
    ("d9978c76c746d809", CountBound::PerGroup), // raymarch reconstruction, classified, full
    ("dafaedf3b3cf3c09", CountBound::PerGroup), // raymarched local lights, classified 1
    ("db18772fff8e2c62", CountBound::PerGroup), // classified gather 21
    ("dd1a1a8167ae636e", CountBound::PerGroup), // classified gather 24
    ("df3aef23e6df0b24", CountBound::PerGroup), // classified gather 6
    ("e1efefa86dc88889", CountBound::PerGroup), // water timestep
    ("e5008781a83e9e6d", CountBound::PerGroup), // classified gather 26
    ("e510f34f4e2abadb", CountBound::PerGroup), // raymarched local lights, classified 23
    ("e71c92f2a86c8760", CountBound::PerGroup), // raymarched local lights, classified 24
    ("e8dae012dd07a9ba", CountBound::CpuCapped), // batch cull of meshlets, paraboloid shadows, previous
    ("ede59e0c382bd4d9", CountBound::PerGroup),  // classified gather 30
    ("fb251bdc3c450bd3", CountBound::PerGroup),  // raymarched local lights, classified 25
    ("fc5e66f8f873d3bb", CountBound::CpuCapped), // batch cull of meshlets, previous
    ("ff6fdf23ce0b9048", CountBound::PerTile),   // spatial filter
];

/// For the program of hash `program`: `None` if its indirect dispatches run in parts (it is
/// in [`OVER`]), else why they may run as the title made them.
pub(crate) fn bounded(program: &str) -> Option<CountBound> {
    if OVER.binary_search(&program).is_ok() {
        return None;
    }
    let read = BOUNDED.binary_search_by(|entry| entry.0.cmp(program));
    Some(read.map_or(CountBound::Unchecked, |at| BOUNDED[at].1))
}

/// Diagnostics: before a record at `src` of a program [`bounded`] lets run
/// unchanged is executed, one group of the clamp reads it and notes in the
/// list's budget words whether any dimension passes [`PART`] (word 7), the
/// largest x (word 8) and, for one that passed, `tag` (word 9). It writes no
/// record and charges nothing, so no barrier follows it; the title's barrier
/// widened for the clamp (`crate::barriers` `Read::widen`) orders its read.
/// The list's compute root signature and pipeline are replaced (callers set
/// theirs afterwards). False, with nothing recorded, when the record or the
/// clamp is missing.
#[cfg(feature = "diagnostics")]
pub(crate) fn record_check(
    list: &HostList,
    (record, record_offset): (&ID3D12Resource, u64),
    tag: u32,
) -> bool {
    let Some(bytes) = validate_layout((DISPATCH, PART_BYTES as u32, 1), record_offset, None) else {
        return false;
    };
    let (Some(clamp), Some(budget)) = (pipeline(), list.budget()) else {
        return false;
    };
    // SAFETY: `record` is a live buffer.
    let base = unsafe { record.GetGPUVirtualAddress() };
    let (address, offset) =
        window(base, record_offset, bytes).unwrap_or_else(|| (base + record_offset, 0));
    if address % 4 != 0 || budget % 4 != 0 {
        return false;
    }
    list.note_op(|| {
        String::from("check (ours): group counts of a record run as made, by its count's bound")
    });
    let constants: [u32; 6] = [DISPATCH, PART_BYTES as u32, 1, offset, CHECK_ONLY, tag];
    let l = list.d3d_list();
    // SAFETY: an open list, our own root signature and pipeline, and live
    // buffers. In check mode the shader writes only budget words 7 to 9, by
    // atomics.
    unsafe {
        l.SetComputeRootSignature(&clamp.signature);
        l.SetPipelineState(&clamp.state);
        l.SetComputeRootUnorderedAccessView(slot::BUDGET, budget);
        l.SetComputeRoot32BitConstants(
            slot::CONSTANTS,
            CONSTANT_WORDS,
            constants.as_ptr().cast(),
            0,
        );
        l.SetComputeRootShaderResourceView(slot::RECORDS, address);
        l.SetComputeRootShaderResourceView(slot::COUNT, address);
        // The output is never written in check mode.
        l.SetComputeRootUnorderedAccessView(slot::OUT, budget);
        l.Dispatch(1, 1, 1);
    }
    true
}

/// Diagnostics, read from the budget words of each list's last run since
/// the last report: exempt records that asked more than [`PART`] groups in a
/// dimension (word 7), the largest x asked (word 8), and the tag of a
/// program that did (word 9: its hash's first eight digits).
#[cfg(feature = "diagnostics")]
pub(crate) static EXEMPT_ASKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Records the clamp into the list's scratch `target` (a place no earlier
/// clamp of this recording wrote: `HostList::indirect_slot`) and then the
/// one global barrier that orders it before the execution's fetch. The
/// scratch stays common and nothing orders the clamp after earlier work
/// (the title's widened barrier covers the record it reads).
#[allow(clippy::too_many_arguments)]
fn clamp_then_order(
    list: &HostList,
    clamp: &ClampPso,
    target: (&ID3D12Resource, u64),
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    layout: (u32, u32, u32),
    flags: u32,
) -> bool {
    if !record_clamp(
        clamp,
        list.d3d_list(),
        target,
        budget,
        src,
        count,
        layout,
        flags,
    ) {
        return false;
    }
    barriers::wait(list, OwnWait::AfterClamp);
    true
}

/// Records the clamp alone into `cmd` (no barrier, no transition), writing
/// the clamped records at `target`. `flags`: [`IN_PARTS`] for one dispatch
/// written in parts, else 0. False, with nothing recorded, when the layout
/// or an address does not suit the shader.
#[allow(clippy::too_many_arguments)]
fn record_clamp(
    clamp: &ClampPso,
    cmd: &ID3D12GraphicsCommandList,
    (out, out_offset): (&ID3D12Resource, u64),
    budget: u64,
    (records_buffer, records_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    layout: (u32, u32, u32),
    flags: u32,
) -> bool {
    let count_at = count.map(|(_, offset)| offset);
    let Some(bytes) = validate_layout(layout, records_offset, count_at) else {
        return false;
    };
    // SAFETY: both are live buffers.
    let (records_base, out_address) = unsafe {
        let records_base = records_buffer.GetGPUVirtualAddress();
        (records_base, out.GetGPUVirtualAddress() + out_offset)
    };
    if [records_base, out_address, budget]
        .iter()
        .any(|a| a % 4 != 0)
    {
        return false;
    }
    let Some((records_address, records_word)) = window(records_base, records_offset, bytes) else {
        return false;
    };
    // Without a count buffer the shader is given the records' address for
    // its (unread) count slot.
    let mut count_address = records_address;
    let mut count_flag = 0u32;
    let mut count_word = 0u32;
    if let Some((buffer, offset)) = count {
        // SAFETY: a live buffer.
        let base = unsafe { buffer.GetGPUVirtualAddress() };
        if base % 4 != 0 {
            return false;
        }
        let Some((address, word)) = window(base, offset, 4) else {
            return false;
        };
        (count_address, count_flag, count_word) = (address, 1, word);
    }
    let (kind, stride, records) = layout;
    let constants: [u32; 6] = [
        kind,
        stride,
        records,
        records_word,
        count_flag | flags,
        count_word,
    ];
    dispatch(
        clamp,
        cmd,
        budget,
        [records_address, count_address, out_address],
        constants,
        records,
    );
    true
}

/// Binds the clamp and dispatches one thread per record (none when there
/// are no records). `addresses`: records read, count, records written.
fn dispatch(
    clamp: &ClampPso,
    cmd: &ID3D12GraphicsCommandList,
    budget: u64,
    addresses: [u64; 3],
    constants: [u32; 6],
    records: u32,
) {
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    // One thread per record, 64 to a group.
    let groups = records.div_ceil(64);
    if groups == 0 {
        return;
    }
    let [records_address, count_address, out_address] = addresses;
    // SAFETY: an open list, our own root signature and pipeline, and live
    // buffers. The records and count stay in `COMMON` or `GENERIC_READ` by
    // implicit promotion, and the scratch stays `COMMON`, like host copies.
    unsafe {
        cmd.SetComputeRootSignature(&clamp.signature);
        cmd.SetPipelineState(&clamp.state);
        cmd.SetComputeRootUnorderedAccessView(slot::BUDGET, budget);
        cmd.SetComputeRoot32BitConstants(
            slot::CONSTANTS,
            CONSTANT_WORDS,
            constants.as_ptr().cast(),
            0,
        );
        cmd.SetComputeRootShaderResourceView(slot::RECORDS, records_address);
        cmd.SetComputeRootShaderResourceView(slot::COUNT, count_address);
        cmd.SetComputeRootUnorderedAccessView(slot::OUT, out_address);
        cmd.Dispatch(groups, 1, 1);
    }
}

#[cfg(test)]
mod clamp_tests;

#[cfg(test)]
mod pins;
