// Clean-room PegasusVI HLSL 6.6 implementation of 4e9b58cc637d9272
// (CS_WriteRTClassificationResults).
//
// Compacts live 16x16 screen tiles from each 1024-tile group into per-class
// contiguous lists inside table 0 + 0x780 (RWBuffer<float4>) in deterministic
// ascending thread order, using per-class start offsets (table 1 + 0x20, stride
// 8) and exclusive group prefix sums (table 1 + 0x40, stride 100).
//
// Wave-size agnostic 32-chunk bitmask prefix scan (zero Wave32/Wave64 lock-in,
// 6.4 KiB LDS) and dual-heap safe (1M NVIDIA / 2M AMD RADV via
// view_heap_layout.hlsli). Supports FULL_RT=1 sun-shadow rate promotion.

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
static const uint CHUNK_COUNT = 32u;

// Lookup table for primary tile class indexed by:
//   (bit1 << 3) | (bit15 << 2) | (bit11 << 1) | bit10
static const uint PRIMARY_CLASS_LUT[16] = {
    1u,  6u, 10u, 15u, // bit1 = 0, bit15 = 0
    7u,  8u, 16u, 17u, // bit1 = 0, bit15 = 1
    0u,  4u,  9u, 13u, // bit1 = 1, bit15 = 0
    0u,  4u,  9u, 13u  // bit1 = 1, bit15 = 1
};

// 32-bit occupancy bitmask per (class, 32-thread chunk) and its global write base.
groupshared uint g_chunk_bits[CLASS_COUNT][CHUNK_COUNT];
groupshared uint g_chunk_base[CLASS_COUNT][CHUNK_COUNT];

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

[numthreads(1024, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint table0 = ud[1].x;
    uint table1 = ud[1].y;
    uint group_idx = group_id.x + ud[1].z;
    uint group_first = group_idx << 10u;
    uint tile_idx = group_first + tid;

    uint chunk = tid >> 5u;
    uint bit = tid & 31u;

    if (tid < CLASS_COUNT * CHUNK_COUNT)
    {
        g_chunk_bits[tid >> 5u][tid & 31u] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint4 params = load_cbv_header(table1, 96u);
    uint ctrl_flags = params.x;
    uint tile_count = params.y;
    uint tiles_per_row = params.z;

    float2 vp_size = load_viewport_bounds(table1);
    RWBuffer<float4> tile_words =
        ResourceDescriptorHeap[min(read_table_slot(table0, 1920u), NULL_SLOT)];

    bool has_entry = false;
    uint tile_x = 0u;
    uint tile_y = 0u;
    uint tile_word = 0u;
    uint c0 = 0u;
    uint c1 = CLASS_COUNT;

    if (tiles_per_row != 0u && tile_idx < tile_count)
    {
        tile_y = tile_idx / tiles_per_row;
        tile_x = tile_idx - tile_y * tiles_per_row;
        if ((float(tile_x << 4u) < vp_size.x) && (float(tile_y << 4u) < vp_size.y))
        {
            tile_word = asuint(tile_words[min((tile_count << 1u) + tile_idx, MAX_TYPED_ELEM)].x);
            if ((tile_word & 1u) != 0u)
            {
                classify_rt_tile(tile_word, ctrl_flags, c0, c1);
                uint lane_bit = 1u << bit;
                InterlockedOr(g_chunk_bits[c0][chunk], lane_bit);
                if (c1 < CLASS_COUNT)
                {
                    InterlockedOr(g_chunk_bits[c1][chunk], lane_bit);
                }
                has_entry = true;
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (tid < CLASS_COUNT)
    {
        uint first_slot = read_table_slot(table1, 32u);
        uint first_shift = read_view_shift(first_slot);
        RWByteAddressBuffer class_starts = ResourceDescriptorHeap[min(first_slot, NULL_SLOT)];
        uint class_start = class_starts.Load(min((tid << 3u) + first_shift, MAX_RAW_BYTE));

        uint grp_slot = read_table_slot(table1, 64u);
        uint grp_shift = read_view_shift(grp_slot);
        RWByteAddressBuffer grp_offsets = ResourceDescriptorHeap[min(grp_slot, NULL_SLOT)];
        uint grp_raw = group_idx * 100u + (tid << 2u);
        uint grp_shifted = grp_raw + grp_shift;
        uint grp_off = grp_offsets.Load(min(grp_shifted < grp_shift ? grp_raw : grp_shifted, MAX_RAW_BYTE));

        uint cursor = class_start + grp_off;
        [unroll]
        for (uint k = 0u; k < CHUNK_COUNT; ++k)
        {
            g_chunk_base[tid][k] = cursor;
            cursor += countbits(g_chunk_bits[tid][k]);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (has_entry)
    {
        uint packed = (tile_y << 8u) | tile_x | (tile_word << 16u);
        float4 payload = asfloat(uint4(packed, packed, packed, packed));
        uint lower_mask = (1u << bit) - 1u;

        uint dst0 = g_chunk_base[c0][chunk] + countbits(g_chunk_bits[c0][chunk] & lower_mask);
        tile_words[min(dst0, MAX_TYPED_ELEM)] = payload;

        if (c1 < CLASS_COUNT)
        {
            uint dst1 = g_chunk_base[c1][chunk] + countbits(g_chunk_bits[c1][chunk] & lower_mask);
            tile_words[min(dst1, MAX_TYPED_ELEM)] = payload;
        }
    }
}
