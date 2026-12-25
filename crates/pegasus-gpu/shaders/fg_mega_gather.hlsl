// Clean-room PegasusVI PegasusVI Frame Graph Phase 4 — GPU MegaIndirect Argument Gather.
//
// Packs CPU-authored per-draw root prefixes (8-byte Root CBVs, 8-byte varying Root SRVs,
// and 4-byte stage b0 32-bit root constants) together with GPU-written indirect draw/mesh
// arguments into one contiguous multi-argument `ID3D12CommandSignature` buffer inside
// `HostList::indirect_slot`.
//
// Applies console unfilled-slot and dimension clamping identical to
// `crates/pegasus-gpu/src/indirect.rs`, eliminating per-draw clamp dispatches for
// collapsed batches.
//
// Root Signature (14 DWORDs, zero descriptor heaps / zero ResourceDescriptorHeap):
//   slot 0: b0 - 6 x 32-bit root constants (GatherParams)
//   slot 1: t0 - Root SRV: StructuredBuffer<uint> draw_descs        (4 uints / 16 B per draw)
//   slot 2: t1 - Root SRV: StructuredBuffer<uint> payload_dwords    (packed CPU prefix words)
//   slot 3: t2 - Root SRV: StructuredBuffer<uint> src_indirect_args (GPU-written indirect args)
//   slot 4: u0 - Root UAV: RWStructuredBuffer<uint> dst_mega_args   (HostList::indirect_slot)
//
// Uses `StructuredBuffer<uint>` / `RWStructuredBuffer<uint>` (matching `indirect.rs`) so
// the exact same source compiles cleanly under SM 6.6 (`dxc.exe -T cs_6_6 -E main -O3`),
// Microsoft FXC (`D3DCompile` `cs_5_1`), and Wine/Proton `vkd3d-shader` (`D3DCompile` `cs_5_1`),
// and executes portably across NVIDIA (Wave32), AMD RDNA (Wave32/Wave64), Intel Arc, and WARP.

cbuffer GatherParams : register(b0) {
    // Number of draws processed by this dispatch.
    uint draw_count;
    // Output stride between consecutive MegaIndirect records, in 32-bit dwords.
    uint record_stride_dwords;
    // Terminal indirect argument kind: 0 = Draw (4 DW), 1 = DrawIndexed (5 DW), 10 = DispatchMesh (3 DW).
    uint arg_kind;
    // Maximum allowed mesh thread groups in X (65535, matching `indirect.rs::PER_DIMENSION`).
    uint max_mesh_groups;
    // Base dword offset inside `dst_mega_args` where this bucket's record 0 begins.
    uint dst_base_dwords;
    // Byte offset bias added to each draw's `src_arg_offset_bytes` inside `src_indirect_args`.
    uint src_base_byte_offset;
};

// Per-draw descriptor (4 uints = 16 bytes):
//   [0]: payload_offset_dwords (start dword in `payload_dwords`)
//   [1]: payload_dwords        (number of CPU prefix dwords to copy before the draw/mesh tail)
//   [2]: src_arg_offset_bytes  (4-byte-aligned byte offset in `src_indirect_args`, or DIRECT_SRC_SENTINEL)
//   [3]: dst_record_index      (output slot index inside this bucket's contiguous mega array)
StructuredBuffer<uint> draw_descs : register(t0);
StructuredBuffer<uint> payload_dwords : register(t1);
StructuredBuffer<uint> src_indirect_args : register(t2);
RWStructuredBuffer<uint> dst_mega_args : register(u0);

static const uint ARG_KIND_DRAW = 0u;
static const uint ARG_KIND_DRAW_INDEXED = 1u;
static const uint ARG_KIND_DISPATCH_MESH = 10u;

// Sentinel in `desc[2]` indicating the terminal draw/mesh tail is stored directly
// after the CPU prefix inside `payload_dwords` (no `src_indirect_args` read).
static const uint DIRECT_SRC_SENTINEL = 0xFFFFFFFFu;

// Console unfilled draw slot threshold (2^23) and max vertex instances (2^26),
// matching `crates/pegasus-gpu/src/indirect.rs`.
static const uint UNFILLED_DRAW = 8388608u;
static const uint DRAW_MOST = 67108864u;

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= draw_count) {
        return;
    }

    uint dbase = idx * 4u;
    uint payload_off_dw = draw_descs[dbase];
    uint payload_dw = draw_descs[dbase + 1u];
    uint src_arg_off_bytes = draw_descs[dbase + 2u];
    uint dst_rec_idx = draw_descs[dbase + 3u];

    uint dst_base_dw = dst_base_dwords + dst_rec_idx * record_stride_dwords;

    // 1. Copy CPU-packed root prefix (8-byte Root CBVs/SRVs + 4-byte b0 constants).
    for (uint i = 0u; i < payload_dw; i += 1u) {
        dst_mega_args[dst_base_dw + i] = payload_dwords[payload_off_dw + i];
    }

    // 2. Gather and clamp the terminal execution argument record.
    uint tail_dw_at = dst_base_dw + payload_dw;
    uint tail_dw = (arg_kind == ARG_KIND_DRAW_INDEXED)
        ? 5u
        : ((arg_kind == ARG_KIND_DRAW) ? 4u : 3u);

    if (src_arg_off_bytes == DIRECT_SRC_SENTINEL) {
        uint direct_src_dw = payload_off_dw + payload_dw;
        for (uint t = 0u; t < tail_dw; t += 1u) {
            dst_mega_args[tail_dw_at + t] = payload_dwords[direct_src_dw + t];
        }
    } else {
        uint src_dw = (src_base_byte_offset + src_arg_off_bytes) / 4u;
        if (arg_kind == ARG_KIND_DISPATCH_MESH) {
            // Preserve full 3D `(x, y, z)` mesh dispatch counts when within
            // `max_mesh_groups`; unfilled slots (e.g. 0xFFFFFFFF) run empty (0, 0, 0).
            uint3 asked = uint3(
                src_indirect_args[src_dw],
                src_indirect_args[src_dw + 1u],
                src_indirect_args[src_dw + 2u]
            );
            uint3 kept = uint3(0u, 0u, 0u);
            if (asked.x <= max_mesh_groups
                && asked.y <= max_mesh_groups
                && asked.z <= max_mesh_groups) {
                kept = asked;
            }
            dst_mega_args[tail_dw_at] = kept.x;
            dst_mega_args[tail_dw_at + 1u] = kept.y;
            dst_mega_args[tail_dw_at + 2u] = kept.z;
        } else if (arg_kind == ARG_KIND_DRAW_INDEXED) {
            uint per_inst = src_indirect_args[src_dw];
            uint inst = src_indirect_args[src_dw + 1u];
            if (per_inst >= UNFILLED_DRAW) {
                per_inst = 0u;
                inst = 0u;
            }
            inst = min(inst, DRAW_MOST / max(per_inst, 1u));
            dst_mega_args[tail_dw_at] = per_inst;
            dst_mega_args[tail_dw_at + 1u] = inst;
            dst_mega_args[tail_dw_at + 2u] = src_indirect_args[src_dw + 2u];
            dst_mega_args[tail_dw_at + 3u] = src_indirect_args[src_dw + 3u];
            dst_mega_args[tail_dw_at + 4u] = src_indirect_args[src_dw + 4u];
        } else {
            uint per_inst = src_indirect_args[src_dw];
            uint inst = src_indirect_args[src_dw + 1u];
            if (per_inst >= UNFILLED_DRAW) {
                per_inst = 0u;
                inst = 0u;
            }
            inst = min(inst, DRAW_MOST / max(per_inst, 1u));
            dst_mega_args[tail_dw_at] = per_inst;
            dst_mega_args[tail_dw_at + 1u] = inst;
            dst_mega_args[tail_dw_at + 2u] = src_indirect_args[src_dw + 2u];
            dst_mega_args[tail_dw_at + 3u] = src_indirect_args[src_dw + 3u];
        }
    }

    // 3. Zero any trailing stride-alignment padding dwords for deterministic records.
    for (uint pad_dw = payload_dw + tail_dw; pad_dw < record_stride_dwords; pad_dw += 1u) {
        dst_mega_args[dst_base_dw + pad_dw] = 0u;
    }
}
