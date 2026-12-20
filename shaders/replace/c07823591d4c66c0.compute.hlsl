// Clean-room PegasusVI HLSL 6.6 implementation of c07823591d4c66c0
// (CS_DenoiseShadowMaskPoissonDiscPacked — half-width 4x8 paired tiles, 2 tiles
// per 64-thread group for half-rate/checkerboard shadow atlas builds).
//
// Performs anisotropic 8-tap rotated Poisson-disc / small-kernel Gaussian
// bilateral shadow denoising into the 2:6 packed R8_UINT shadow atlas, followed
// by a normalized 3x3 stride-2 box filter on wide low-sample penumbras
// (Detour 7 fix: divides the 9-tap box sum by 9.0 and clamps the 6-bit shadow
// payload to 0..63 on both stores to eliminate radiating shadow rings).
//
// Wave-size agnostic ([numthreads(64, 1, 1)], 1 group barrier, 256 B LDS) and
// dual-heap safe (1M NVIDIA / 2M AMD RADV via view_heap_layout.hlsli).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2]; // ud[1].x = table 0, ud[1].y = table 1, ud[1].w = dispatch group X base
};

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint MAX_RAW_BYTE = 2147483584u;
static const float INV_63 = 0.01587301678955555f;          // 1 / 63
static const float INV_255 = 0.003921568859368563f;        // 1 / 255
static const float TWO_OVER_PI = 0.6366197466850281f;      // 2 / pi
static const float GAUSS_EXP_SCALE = -1.0820212364196777f; // -0.75 / ln(2)
static const float EXP_NEG_3 = 0.04978707432746887f;       // exp(-3.0)
static const float EXP_NEG_075 = 0.4723665714263916f;      // exp(-0.75)

// 8-tap Poisson disc: (px, py, weight = 1.1 - r, radius = r)
static const float4 POISSON_TAPS[8] = {
    float4( 0.313111007f, -0.101344451f, 0.770896375f, 0.329103649f),
    float4(-0.603943229f,  0.049870558f, 0.494001269f, 0.605998755f),
    float4( 0.839638948f,  0.526414275f, 0.108987689f, 0.991012335f),
    float4( 0.447125584f, -0.875667274f, 0.116783619f, 0.983216405f),
    float4(-0.027622240f,  0.796437144f, 0.303084016f, 0.796916008f),
    float4(-0.468128502f, -0.569007814f, 0.363172948f, 0.736827075f),
    float4(-0.547572434f,  0.803519011f, 0.127642870f, 0.972357154f),
    float4( 0.050092936f, -0.537361205f, 0.560309052f, 0.539690971f)
};

// Small-radius separable Gaussian grid offsets and per-axis exponential thresholds.
static const int2 SMALL_OFFSETS[8] = {
    int2(-2,  0), int2( 2,  0), int2( 0, -2), int2( 0,  2),
    int2(-1, -1), int2( 1,  1), int2( 1, -1), int2(-1,  1)
};
static const float2 SMALL_EXP_THRESH[8] = {
    float2(EXP_NEG_3,   1.0f),        float2(EXP_NEG_3,   1.0f),
    float2(1.0f,        EXP_NEG_3),   float2(1.0f,        EXP_NEG_3),
    float2(EXP_NEG_075, EXP_NEG_075), float2(EXP_NEG_075, EXP_NEG_075),
    float2(EXP_NEG_075, EXP_NEG_075), float2(EXP_NEG_075, EXP_NEG_075)
};

static const int2 BOX_OFFSETS[8] = {
    int2(-2,  0), int2( 2,  0), int2( 0,  2), int2( 0, -2),
    int2(-2, -2), int2( 2,  2), int2(-2,  2), int2( 2, -2)
};

groupshared float g_tile_shadow[64];

uint read_table_slot(uint table_base, uint byte_offset)
{
    return table_lists.Load(((table_base + byte_offset) >> 5u) << 2u);
}

uint read_view_shift(uint slot_word)
{
    return view_shifts.Load(min(slot_word, 2097151u) << 2u);
}

void bind_cbv(uint table_base, uint byte_offset, out ByteAddressBuffer buf, out uint base_byte)
{
    uint word = read_table_slot(table_base, byte_offset);
    bool is_inline = (word >> 31u) != 0u;
    buf = ResourceDescriptorHeap[min(is_inline ? HEAP_VIEW_SLOT : word, NULL_SLOT)];
    base_byte = is_inline ? (word << 4u) : 0u;
}

void bind_raw_srv(uint table_base, uint byte_offset, out ByteAddressBuffer buf, out uint base_byte)
{
    uint word = read_table_slot(table_base, byte_offset);
    bool is_inline = (word >> 31u) != 0u;
    buf = ResourceDescriptorHeap[min(is_inline ? HEAP_VIEW_SLOT : word, NULL_SLOT)];
    base_byte = is_inline ? (word << 4u) : read_view_shift(word);
}

uint load_raw_u32(ByteAddressBuffer buf, uint base_byte, uint rel_off)
{
    uint sum = base_byte + rel_off;
    return buf.Load(min(sum < base_byte ? rel_off : sum, MAX_RAW_BYTE));
}

float fast_acos_pos(float a)
{
    float a2 = a * a;
    float poly = mad(-0.0187292993f * a, a2, mad(0.0742610022f, a2, mad(-0.2121143937f, a, 1.5707287788f)));
    return sqrt(max(1.0f - a, 0.0f)) * poly;
}

float3 decode_octahedral_12_12(float3 unorm_yzw)
{
    uint3 bytes = uint3(unorm_yzw * 255.0f);
    uint packed = bytes.x | (bytes.y << 8u) | (bytes.z << 16u);
    float ox = mad(0.0004884005175f, float(packed & 4095u), -1.0f);
    float oy = mad(0.0004884005175f, float((packed >> 12u) & 4095u), -1.0f);
    float oz = 1.0f - abs(ox) - abs(oy);
    float fold = saturate(-oz);
    float nx = ox + ((ox >= 0.0f) ? -fold : fold);
    float ny = oy + ((oy >= 0.0f) ? -fold : fold);
    return normalize(float3(nx, ny, oz));
}

float linearize_depth(float raw_d, float c0_abs, float c1_plus_1)
{
    return c0_abs * abs(rcp(c1_plus_1 - raw_d));
}

void sample_atlas_cell(
    uint atlas_word,
    uint2 cell,
    uint2 sub_xy,
    uint atlas_tiles_per_row,
    uint tile_atlas_w,
    float inv_denom,
    float empty_fallback_shadow,
    Texture2D<float4> tex_base_cls,
    Texture2D<float4> tex_in_atlas,
    out float out_shadow,
    out float out_cls
)
{
    if (atlas_word == 0xFFFFFFFFu)
    {
        out_shadow = empty_fallback_shadow;
        out_cls = 0.0f;
        return;
    }
    if (atlas_word <= 255u)
    {
        out_shadow = float(atlas_word) * inv_denom;
        out_cls = float(asuint(tex_base_cls.Load(int3(cell, 0)).x));
        return;
    }
    uint tile_id = atlas_word - 256u;
    uint row = tile_id / atlas_tiles_per_row;
    uint col = tile_id - row * atlas_tiles_per_row;
    uint2 atlas_coord = uint2(tile_atlas_w * col + sub_xy.x, (row << 3u) + sub_xy.y);
    uint packed = asuint(tex_in_atlas.Load(int3(atlas_coord, 0)).x);
    float s = float(packed & 63u) * INV_63;
    out_shadow = s * s;
    out_cls = float((packed >> 6u) & 3u);
}

[numthreads(64, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint table0 = ud[1].x;
    uint table1 = ud[1].y;
    uint group_idx = group_id.x + ud[1].w;

    uint lx = lane & 7u;
    uint ly = lane >> 3u;
    uint local_x = lx & 3u; // 4 columns per half-width tile; 2 tiles per 64-thread group

    // Fetch 12-byte tile dispatch record from table 1 + 0x100 (two records per group).
    uint rec_slot = read_table_slot(table1, 256u);
    bool rec_inline = (rec_slot >> 31u) != 0u;
    uint rec_shift = rec_inline ? (rec_slot << 4u) : read_view_shift(rec_slot);
    RWByteAddressBuffer tile_records = ResourceDescriptorHeap[min(rec_slot, NULL_SLOT)];
    uint rec_index = (group_idx << 1u) + (lx >> 2u);
    uint rec_raw_off = rec_index * 12u;
    uint rec_off = rec_raw_off + rec_shift;
    uint2 rec = tile_records.Load2(min(rec_off < rec_shift ? rec_raw_off : rec_off, MAX_RAW_BYTE));

    uint2 cell = uint2(rec.x & 16383u, (rec.x >> 14u) & 1023u);
    uint screen_x = ((rec.y << 3u) & 0x7FFF8u) | (local_x << 1u);
    uint screen_y = ((rec.y >> 16u) << 3u) + ly;

    // Atlas layout parameters from table 0 + 0x1640.
    ByteAddressBuffer cb_atlas;
    uint cb_atlas_base;
    bind_cbv(table0, 5696u, cb_atlas, cb_atlas_base);
    uint atlas_tiles_per_row = max(cb_atlas.Load(min(cb_atlas_base + 80u, MAX_RAW_BYTE)), 1u);
    uint atlas_flags = cb_atlas.Load(min(cb_atlas_base + 136u, MAX_RAW_BYTE));
    bool half_width_atlas = (atlas_flags & 1u) != 0u;
    uint tile_atlas_w = half_width_atlas ? 4u : 8u;
    float inv_denom = rcp(half_width_atlas ? 15.0f : 255.0f);

    // Bind table 0 and table 1 textures once per lane.
    Texture2D<float4> tex_depth     = ResourceDescriptorHeap[min(read_table_slot(table0, 3520u), NULL_SLOT)];
    Texture2D<float4> tex_normal    = ResourceDescriptorHeap[min(read_table_slot(table0, 4672u), NULL_SLOT)];
    Texture2D<float4> tex_base_cls  = ResourceDescriptorHeap[min(read_table_slot(table1, 32u),   NULL_SLOT)];
    Texture2D<float4> tex_flags     = ResourceDescriptorHeap[min(read_table_slot(table1, 64u),   NULL_SLOT)];
    Texture2D<float4> tex_fast_val  = ResourceDescriptorHeap[min(read_table_slot(table1, 96u),   NULL_SLOT)];
    Texture2D<float4> tex_in_atlas  = ResourceDescriptorHeap[min(read_table_slot(table1, 128u),  NULL_SLOT)];
    Texture2D<float4> tex_radius    = ResourceDescriptorHeap[min(read_table_slot(table1, 160u),  NULL_SLOT)];
    Texture2D<float4> tex_atlas_idx = ResourceDescriptorHeap[min(read_table_slot(table1, 192u),  NULL_SLOT)];
    Texture2D<float4> tex_alt_cls   = ResourceDescriptorHeap[min(read_table_slot(table1, 224u),  NULL_SLOT)];
    RWTexture2D<float4> uav_out     = ResourceDescriptorHeap[min(read_table_slot(table1, 288u),  NULL_SLOT)];

    // Center coarse-cell attributes.
    uint center_atlas_word = asuint(tex_atlas_idx.Load(int3(cell, 0)).x);
    uint center_flags      = asuint(tex_flags.Load(int3(cell, 0)).x);
    uint center_fast_val   = asuint(tex_fast_val.Load(int3(cell, 0)).x);
    float radius           = float(asint(tex_radius.Load(int3(cell, 0)).x));
    uint center_alt_cls    = asuint(tex_alt_cls.Load(int3(cell, 0)).x);

    uint center_tile_id = center_atlas_word - 256u;
    uint center_row = center_tile_id / atlas_tiles_per_row;
    uint center_col = center_tile_id - center_row * atlas_tiles_per_row;
    uint2 out_coord = uint2((tile_atlas_w * center_col) | local_x, (center_row << 3u) + ly);

    float center_shadow, center_cls;
    sample_atlas_cell(
        center_atlas_word, cell, uint2(local_x, ly), atlas_tiles_per_row, tile_atlas_w,
        inv_denom, 0.0f, tex_base_cls, tex_in_atlas, center_shadow, center_cls
    );
    if ((((center_flags >> 2u) & 1u) != 0u) && (center_fast_val < 256u))
    {
        center_shadow = float(center_fast_val) * inv_denom;
        center_cls = float(center_alt_cls);
    }

    uint center_cls_u = uint(center_cls);
    bool fast_pass = !(radius >= 1.0f);

    float final_shadow = center_shadow;
    float final_cls = center_cls;
    float min_cls = float(center_cls_u);

    if (fast_pass)
    {
        uint cls_bits = min(3u, uint(center_cls + 0.5f));
        uint sh_bits = min(63u, uint(mad(63.0f, sqrt(saturate(center_shadow)), 0.5f)));
        uint packed = (cls_bits << 6u) | sh_bits;
        uav_out[out_coord] = asfloat(uint4(packed, packed, packed, packed));
    }
    else
    {
        // Rotation angle from 3x3 temporal jitter pattern (table 0 + 0x300 @ 0x5fc..0x600).
        ByteAddressBuffer srv_jitter;
        uint srv_jitter_base;
        bind_raw_srv(table0, 768u, srv_jitter, srv_jitter_base);
        uint jx = load_raw_u32(srv_jitter, srv_jitter_base, 1532u) + screen_x;
        uint jy = load_raw_u32(srv_jitter, srv_jitter_base, 1536u) + screen_y;
        float fx = frac(float(jx) * 0.333333343f) * 3.0f;
        float fy = frac(float(jy) * 0.333333343f) * 9.0f;
        uint pat_idx = uint(int(fx + fy));
        float rot_seed = (pat_idx == 0u)
            ? 0.9f
            : (float((0x18476352u >> (((pat_idx << 2u) + 28u) & 28u)) & 15u) * 0.1f);
        float angle_rad = mad(rot_seed, 1.111111164f, 0.055555556f);
        float sin_a, cos_a;
        sincos(angle_rad, sin_a, cos_a);

        // Anisotropic filter radii from surface normal projected onto view tangent axes.
        float3 n_ws = decode_octahedral_12_12(tex_normal.Load(int3(screen_x, screen_y, 0)).yzw);
        ByteAddressBuffer cb_axes;
        uint cb_axes_base;
        bind_cbv(table1, 320u, cb_axes, cb_axes_base);
        float3 axis_x = asfloat(cb_axes.Load3(min(cb_axes_base + 128u, MAX_RAW_BYTE)));
        float3 axis_y = asfloat(cb_axes.Load3(min(cb_axes_base + 144u, MAX_RAW_BYTE)));

        float ang_x = fast_acos_pos(abs(dot(n_ws, axis_x)));
        float ang_y = fast_acos_pos(abs(dot(n_ws, axis_y)));
        float rad_x = lerp(0.25f * radius, radius, ang_x * TWO_OVER_PI);
        float rad_y = lerp(0.25f * radius, radius, ang_y * TWO_OVER_PI);
        float max_rad = max(rad_x, rad_y);

        bool use_poisson = (center_cls_u == 0u) || (max_rad > 3.0f);
        bool use_weighted = (center_cls_u > 1u) || !use_poisson;

        float exp_rad_x = exp2(GAUSS_EXP_SCALE * rad_x * rad_x);
        float exp_rad_y = exp2(GAUSS_EXP_SCALE * rad_y * rad_y);
        float w_acc = use_poisson
            ? 1.0f
            : (max(1.0f - exp_rad_x, 0.0f) * max(1.0f - exp_rad_y, 0.0f));

        // Linear center depth (table 1 + 0x00 @ bytes 8..12).
        ByteAddressBuffer srv_depth;
        uint srv_depth_base;
        bind_raw_srv(table1, 0u, srv_depth, srv_depth_base);
        float depth_c0_abs = abs(asfloat(load_raw_u32(srv_depth, srv_depth_base, 8u)));
        float depth_c1_p1 = asfloat(load_raw_u32(srv_depth, srv_depth_base, 12u)) + 1.0f;
        float center_z = linearize_depth(
            tex_depth.Load(int3(screen_x, screen_y, 0)).x, depth_c0_abs, depth_c1_p1
        );

        float sum_shadow = w_acc * center_shadow;
        float sum_cls = w_acc * center_cls;
        float depth_tol_base = 0.000625f * max_rad;

        [unroll]
        for (uint t = 0u; t < 8u; ++t)
        {
            int2 delta;
            float tap_w;
            float tap_depth_scale;
            if (use_poisson)
            {
                float4 pt = POISSON_TAPS[t];
                float rx = pt.x * cos_a - pt.y * sin_a;
                float ry = pt.x * sin_a + pt.y * cos_a;
                delta = int2(int(rad_x * rx), int(rad_y * ry));
                tap_w = pt.z;
                tap_depth_scale = pt.w;
            }
            else
            {
                delta = SMALL_OFFSETS[t];
                float2 th = SMALL_EXP_THRESH[t];
                tap_w = max(th.x - exp_rad_x, 0.0f) * max(th.y - exp_rad_y, 0.0f);
                tap_depth_scale = 1.0f;
            }

            int2 tap_screen = int2(screen_x, screen_y) + delta;
            float tap_z = linearize_depth(
                tex_depth.Load(int3(tap_screen, 0)).x, depth_c0_abs, depth_c1_p1
            );
            float rel_diff = abs(mad(-center_z, rcp(tap_z), 1.0f));
            if (rel_diff < tap_depth_scale * depth_tol_base)
            {
                int2 sub = int2(local_x, ly) + delta;
                uint2 tap_cell = uint2(int2(cell) + (sub >> 3));
                uint2 tap_sub = uint2(sub & 7);

                uint tap_atlas_word = asuint(tex_atlas_idx.Load(int3(tap_cell, 0)).x);
                float tap_shadow, tap_cls;
                sample_atlas_cell(
                    tap_atlas_word, tap_cell, tap_sub, atlas_tiles_per_row, tile_atlas_w,
                    inv_denom, center_shadow, tex_base_cls, tex_in_atlas, tap_shadow, tap_cls
                );

                uint tap_flags = asuint(tex_flags.Load(int3(tap_cell, 0)).x);
                uint tap_fast_val = asuint(tex_fast_val.Load(int3(tap_cell, 0)).x);
                if ((((tap_flags >> 2u) & 1u) != 0u) && (tap_fast_val < 256u))
                {
                    tap_shadow = float(tap_fast_val) * INV_255;
                    tap_cls = float(asuint(tex_alt_cls.Load(int3(tap_cell, 0)).x));
                }

                float w_eff = use_weighted ? tap_w : 1.0f;
                w_acc += w_eff;
                sum_shadow = mad(tap_shadow, w_eff, sum_shadow);
                sum_cls = mad(tap_cls, w_eff, sum_cls);
                min_cls = min(min_cls, tap_cls);
            }
        }

        if (w_acc != 0.0f)
        {
            float inv_w = rcp(w_acc);
            final_shadow = sum_shadow * inv_w;
            final_cls = sum_cls * inv_w;
        }
    }

    // Publish valid [0, 1] shadows to LDS for the 3x3 stride-2 wide-penumbra box filter.
    g_tile_shadow[lane] = saturate(fast_pass ? center_shadow : final_shadow);
    GroupMemoryBarrierWithGroupSync();

    if (!fast_pass)
    {
        if (radius > 10.0f && center_cls_u == 0u)
        {
            float box_sum = g_tile_shadow[lane];
            [unroll]
            for (uint k = 0u; k < 8u; ++k)
            {
                int nx = clamp(int(lx) + BOX_OFFSETS[k].x, 0, 7);
                int ny = clamp(int(ly) + BOX_OFFSETS[k].y, 0, 7);
                box_sum += g_tile_shadow[(uint(ny) << 3u) + uint(nx)];
            }
            // Detour 7 fix: normalize 9-tap box sum by 1/9 before 2:6 sqrt packing.
            final_shadow = saturate(box_sum * (1.0f / 9.0f));
        }

        uint cls_bits = (min_cls == 0.0f) ? 0u : min(3u, uint(final_cls + 0.5f));
        uint sh_bits = min(63u, uint(mad(63.0f, sqrt(saturate(final_shadow)), 0.5f)));
        uint packed = (cls_bits << 6u) | sh_bits;
        uav_out[out_coord] = asfloat(uint4(packed, packed, packed, packed));
    }
}
