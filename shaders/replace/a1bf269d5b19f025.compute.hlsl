// Clean-room PegasusVI HLSL 6.6 implementation of a1bf269d5b19f025
// (CS_SortRayTiles).
//
// Two-pass 8-bit descending radix sort on bits [31:16] of each 32-bit packed
// ray-tile entry, ping-ponging primary UAV buffer (table 1 + 0x40) through
// scratch UAV buffer (table 1 + 0x20) and back to primary.
//
// Wave-size agnostic 2-level 16x16 LDS prefix scan ([numthreads(256, 1, 1)],
// zero Wave32/Wave64 lock-in) and dual-heap safe (1M NVIDIA / 2M AMD RADV via
// view_heap_layout.hlsli).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2]; // ud[1].x = table 0, ud[1].y = table 1, ud[1].z = dispatch group X base
};

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint MAX_RAW_BYTE = 2147483584u;
static const uint MAX_TYPED_ELEM = 134217727u;
static const uint RADIX_BINS = 256u;
static const uint SCAN_BLOCKS = 16u;

groupshared uint g_hist[RADIX_BINS];
groupshared uint g_offsets[RADIX_BINS];
groupshared uint g_block_sums[SCAN_BLOCKS];

uint read_table_slot(uint table_base, uint byte_offset)
{
    return table_lists.Load(((table_base + byte_offset) >> 5u) << 2u);
}

uint read_view_shift(uint slot_word)
{
    return view_shifts.Load(min(slot_word, 2097151u) << 2u);
}

uint2 load_grid_dims(uint table0)
{
    uint word = read_table_slot(table0, 3232u); // CBV 11 at table 0 + 0x0ca0
    bool is_inline = (word >> 31u) != 0u;
    uint base_byte = is_inline ? (word << 4u) : read_view_shift(word);
    ByteAddressBuffer cb = ResourceDescriptorHeap[min(is_inline ? HEAP_VIEW_SLOT : word, NULL_SLOT)];
    uint raw_off = 2416u; // 0x0970
    uint shifted = raw_off + base_byte;
    uint final_off = min(shifted < base_byte ? raw_off : shifted, MAX_RAW_BYTE);
    return cb.Load2(final_off);
}

uint load_list_count(uint table1, uint group_idx)
{
    uint word = read_table_slot(table1, 0u); // UAV 54 at table 1 + 0x00
    bool is_inline = (word >> 31u) != 0u;
    uint base_byte = is_inline ? (word << 4u) : read_view_shift(word);
    RWByteAddressBuffer counts =
        ResourceDescriptorHeap[min(is_inline ? HEAP_VIEW_SLOT : word, NULL_SLOT)];
    uint raw_off = group_idx << 5u;
    uint shifted = raw_off + base_byte;
    uint final_off = min(shifted < base_byte ? raw_off : shifted, MAX_RAW_BYTE);
    return counts.Load(final_off);
}

// Wave-size agnostic exclusive prefix sum of g_hist[0..255] into g_offsets[0..255].
void exclusive_scan_256(uint tid)
{
    if (tid < SCAN_BLOCKS)
    {
        uint base = tid << 4u;
        uint running = 0u;
        [unroll]
        for (uint k = 0u; k < 16u; ++k)
        {
            uint v = g_hist[base + k];
            g_offsets[base + k] = running;
            running += v;
        }
        g_block_sums[tid] = running;
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u)
    {
        uint acc = 0u;
        [unroll]
        for (uint b = 0u; b < SCAN_BLOCKS; ++b)
        {
            uint v = g_block_sums[b];
            g_block_sums[b] = acc;
            acc += v;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    g_offsets[tid] += g_block_sums[tid >> 4u];
    GroupMemoryBarrierWithGroupSync();
}

[numthreads(256, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint table0 = ud[1].x;
    uint table1 = ud[1].y;
    uint group_idx = group_id.x + ud[1].z;

    g_hist[tid] = 0u;
    uint total_count = load_list_count(table1, group_idx);
    GroupMemoryBarrierWithGroupSync();

    if (total_count == 0u)
    {
        return;
    }

    uint2 grid = load_grid_dims(table0);
    uint list_base = grid.x * group_idx * grid.y;

    uint per_thread = (total_count + 255u) >> 8u;
    uint range_lo = per_thread * tid;
    uint range_hi = min(total_count, range_lo + per_thread);

    globallycoherent RWBuffer<float4> scratch_buf =
        ResourceDescriptorHeap[min(read_table_slot(table1, 32u), NULL_SLOT)];
    RWBuffer<float4> primary_buf =
        ResourceDescriptorHeap[min(read_table_slot(table1, 64u), NULL_SLOT)];

    // Pass 1: descending sort by bits [23:16], primary_buf -> scratch_buf.
    for (uint i = range_lo; i < range_hi; ++i)
    {
        uint val = asuint(primary_buf[min(list_base + i, MAX_TYPED_ELEM)].x);
        uint bin = (~(val >> 16u)) & 0xFFu;
        InterlockedAdd(g_hist[bin], 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    exclusive_scan_256(tid);

    for (uint i = range_lo; i < range_hi; ++i)
    {
        uint val = asuint(primary_buf[min(list_base + i, MAX_TYPED_ELEM)].x);
        uint bin = (~(val >> 16u)) & 0xFFu;
        uint dst_local;
        InterlockedAdd(g_offsets[bin], 1u, dst_local);
        uint dst_idx = min(list_base + dst_local, MAX_TYPED_ELEM);
        float4 dst = scratch_buf[dst_idx];
        scratch_buf[dst_idx] = float4(asfloat(val), dst.y, dst.z, dst.w);
    }

    g_hist[tid] = 0u;
    AllMemoryBarrierWithGroupSync();

    // Pass 2: descending sort by bits [31:24], scratch_buf -> primary_buf.
    for (uint i = range_lo; i < range_hi; ++i)
    {
        uint val = asuint(scratch_buf[min(list_base + i, MAX_TYPED_ELEM)].x);
        uint bin = (~(val >> 24u)) & 0xFFu;
        InterlockedAdd(g_hist[bin], 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    exclusive_scan_256(tid);

    for (uint i = range_lo; i < range_hi; ++i)
    {
        uint val = asuint(scratch_buf[min(list_base + i, MAX_TYPED_ELEM)].x);
        uint bin = (~(val >> 24u)) & 0xFFu;
        uint dst_local;
        InterlockedAdd(g_offsets[bin], 1u, dst_local);
        uint dst_idx = min(list_base + dst_local, MAX_TYPED_ELEM);
        float4 dst = primary_buf[dst_idx];
        primary_buf[dst_idx] = float4(asfloat(val), dst.y, dst.z, dst.w);
    }
}
