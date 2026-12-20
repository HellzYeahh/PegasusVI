// Clean-room PegasusVI HLSL 6.6 implementation of 67353810417f6c19
// (CS_CalcRTClassificationListCounts).
//
// Counts how many live 16x16 screen tiles within each 1024-tile group fall into
// each of the 25 ray-traced shadow classification buckets and writes the 25
// per-group totals to table 1 + 0x40 (stride 100 bytes).
//
// Wave-size agnostic ([numthreads(1024, 1, 1)]) and dual-heap safe (1M NVIDIA /
// 2M AMD RADV via view_heap_layout.hlsli). Supports FULL_RT=1 rate promotion
// (promoting 1/4 RPP and 1/8 RPP sun-shadow classes 23..24 into 1/2 RPP class
// 22 while preserving unscheduled class 25).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2]; // ud[1].x = table 0, ud[1].y = table 1, ud[1].z = dispatch group X base
};

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint MAX_RAW_BYTE = 2147483584u;
static const uint MAX_TYPED_ELEM = 134217727u;
static const uint CLASS_COUNT = 25u;

// Lookup table for primary tile class indexed by:
//   (bit1 << 3) | (bit15 << 2) | (bit11 << 1) | bit10
static const uint PRIMARY_CLASS_LUT[16] = {
    1u,  6u, 10u, 15u, // bit1 = 0, bit15 = 0
    7u,  8u, 16u, 17u, // bit1 = 0, bit15 = 1
    0u,  4u,  9u, 13u, // bit1 = 1, bit15 = 0
    0u,  4u,  9u, 13u  // bit1 = 1, bit15 = 1
};

groupshared uint g_class_totals[CLASS_COUNT];

uint read_table_slot(uint table_base, uint byte_offset)
{
    return table_lists.Load(((table_base + byte_offset) >> 5u) << 2u);
}

uint read_view_shift(uint slot_word)
{
    return view_shifts.Load(min(slot_word, 2097151u) << 2u);
}

uint4 load_cbv_header(uint table_base, uint byte_offset)
{
    uint word = read_table_slot(table_base, byte_offset);
    bool is_inline = (word >> 31u) != 0u;
    ByteAddressBuffer cb = ResourceDescriptorHeap[min(is_inline ? HEAP_VIEW_SLOT : word, NULL_SLOT)];
    uint base_byte = is_inline ? (word << 4u) : 0u;
    return cb.Load4(min(base_byte, MAX_RAW_BYTE));
}

float2 load_viewport_bounds(uint table_base)
{
    uint word = read_table_slot(table_base, 0u);
    bool is_inline = (word >> 31u) != 0u;
    uint base_byte = is_inline ? (word << 4u) : read_view_shift(word);
    ByteAddressBuffer srv = ResourceDescriptorHeap[min(is_inline ? HEAP_VIEW_SLOT : word, NULL_SLOT)];
    float w = asfloat(srv.Load(min(base_byte + 68u, MAX_RAW_BYTE)));
    float h = asfloat(srv.Load(min(base_byte + 72u, MAX_RAW_BYTE)));
    return float2(w, h);
}

void classify_rt_tile(uint tile_word, uint ctrl_flags, out uint primary_cls, out uint sun_cls)
{
    uint lut_key = (((tile_word >> 1u) & 1u) << 3u)
                 | (((tile_word >> 15u) & 1u) << 2u)
                 | (((tile_word >> 11u) & 1u) << 1u)
                 | ((tile_word >> 10u) & 1u);
    primary_cls = PRIMARY_CLASS_LUT[lut_key];

    uint tier = (ctrl_flags >> 22u) & 3u;
    bool tile_boost = ((tile_word >> 6u) & 1u) != 0u;
    bool ctrl_boost = ((ctrl_flags >> 18u) & 1u) != 0u;
    if (tile_boost && ctrl_boost && tier > 0u)
    {
        tier -= 1u;
    }
    if (((ctrl_flags >> 7u) & 1u) != 0u)
    {
        uint adaptive_step = ((tile_word >> 4u) & 1u) + ((tile_word >> 5u) & 1u);
        tier = min(2u, tier + adaptive_step);
    }
#ifdef FULL_RT
    if (tier < 3u)
    {
        tier = 0u;
    }
#endif
    sun_cls = 22u + tier;
}

bool tile_in_viewport(uint tile_idx, uint tile_count, uint tiles_per_row, float2 vp_size)
{
    if (tiles_per_row == 0u || tile_idx >= tile_count)
    {
        return false;
    }
    uint ty = tile_idx / tiles_per_row;
    uint tx = tile_idx - ty * tiles_per_row;
    return (float(tx << 4u) < vp_size.x) && (float(ty << 4u) < vp_size.y);
}

[numthreads(1024, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint table0 = ud[1].x;
    uint table1 = ud[1].y;
    uint group_idx = group_id.x + ud[1].z;
    uint group_first = group_idx << 10u;
    uint tile_idx = group_first + tid;

    uint4 params = load_cbv_header(table1, 96u);
    uint ctrl_flags = params.x;
    uint tile_count = params.y;
    uint tiles_per_row = params.z;

    float2 vp_size = load_viewport_bounds(table1);

    if (tid < CLASS_COUNT)
    {
        g_class_totals[tid] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (tile_in_viewport(tile_idx, tile_count, tiles_per_row, vp_size))
    {
        RWBuffer<float4> tile_words =
            ResourceDescriptorHeap[min(read_table_slot(table0, 1920u), NULL_SLOT)];
        uint word = asuint(tile_words[min((tile_count << 1u) + tile_idx, MAX_TYPED_ELEM)].x);
        if ((word & 1u) != 0u)
        {
            uint c0, c1;
            classify_rt_tile(word, ctrl_flags, c0, c1);
            InterlockedAdd(g_class_totals[c0], 1u);
            if (c1 < CLASS_COUNT)
            {
                InterlockedAdd(g_class_totals[c1], 1u);
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (tid < CLASS_COUNT && tile_in_viewport(group_first, tile_count, tiles_per_row, vp_size))
    {
        uint out_slot = read_table_slot(table1, 64u);
        uint out_shift = read_view_shift(out_slot);
        RWByteAddressBuffer group_counts = ResourceDescriptorHeap[min(out_slot, NULL_SLOT)];
        uint raw_off = group_idx * 100u + (tid << 2u);
        uint shifted_off = raw_off + out_shift;
        uint final_off = min(shifted_off < out_shift ? raw_off : shifted_off, MAX_RAW_BYTE);
        group_counts.Store(final_off, g_class_totals[tid]);
    }
}
