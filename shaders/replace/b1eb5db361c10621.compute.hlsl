// Clean-room PegasusVI HLSL 6.6 implementation of b1eb5db361c10621
// (CS_DenoiseShadowMaskPoissonDisc — full-width 8x8 tile per threadgroup).
//
// Performs anisotropic 8-tap rotated Poisson-disc / small-kernel Gaussian
// bilateral shadow denoising into the 2:6 packed R8_UINT shadow atlas, followed
// by a normalized 3x3 stride-2 box filter on wide low-sample penumbras
// (Detour 7 fix: divides the 9-tap box sum by 9.0 and clamps the 6-bit shadow
// payload to 0..63 on both stores to eliminate radiating shadow rings).
//
// Pass 26B optimizations:
// - Wave-uniform hoisting + threadgroup-uniform early return on fast_pass
//   (radius < 1.0) with zero LDS writes, zero barriers, and zero depth/normal
//   texture loads.
// - Adaptive cooperative coarse-cell SoA LDS cache (3x3 / 5x5 / 7x7) filled
//   once per threadgroup while hiding latency behind per-pixel normal/depth
//   work, cutting coarse-cell texture traffic by 27x-76x and moving atlas
//   coordinate computation out of the 8-tap loop.
// - 4-wide depth load batching (2x4 taps) to expose 4x memory-level parallelism
//   on depth fetches while keeping VGPR pressure low, plus pre-scaled rotation
//   basis (eliminates 16 loop FMULs) and branchless empty/const tap decoding.
// - Zero 32-bit UDIV/UREM: power-of-2 shift/mask fast path with exact 32-bit
//   reciprocal Newton-Raphson fallback (no Int64Ops required).
// - Zero loop FDIV/rcp: exact algebraic raw-depth difference
//   abs(1 - |c1+1 - tap_d| * rcp(|c1+1 - center_d|)) replaces all 16 per-tap
//   reciprocal divisions and eliminates the depth_c0 load.
// - Threadgroup-uniform guard (radius > 10.0) around the wide-penumbra 3x3
//   stride-2 box filter LDS write and barrier.
//
// Wave-size agnostic ([numthreads(64, 1, 1)], zero [WaveSize] lock) and
// dual-heap safe (1M NVIDIA / 2M AMD RADV via view_heap_layout.hlsli).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2]; // ud[1].x = table 0, ud[1].y = table 1, ud[1].w = dispatch group X base
};

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint MAX_RAW_BYTE = 2147483584u;
static const float INV_15 = 0.06666667014360428f;          // 1 / 15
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

// Small-radius separable Gaussian grid offsets.
static const int2 SMALL_OFFSETS[8] = {
    int2(-2,  0), int2( 2,  0), int2( 0, -2), int2( 0,  2),
    int2(-1, -1), int2( 1,  1), int2( 1, -1), int2(-1,  1)
};

static const int2 BOX_OFFSETS[8] = {
    int2(-2,  0), int2( 2,  0), int2( 0,  2), int2( 0, -2),
    int2(-2, -2), int2( 2,  2), int2(-2,  2), int2( 2, -2)
};

// Cooperative 7x7 max coarse-cell SoA metadata cache (49 * 8 = 392 B):
//   g_cell_x bit 31 == 0  -> atlas tile: (g_cell_x = atlas_origin_x, g_cell_y = atlas_origin_y)
//   g_cell_x == 0xFFFFFFFF -> empty cell: fallback to center_shadow, cls = 0
//   g_cell_x bit 31 == 1  -> constant cell: (g_cell_x & 0x3FFFFFFF = cls_u, g_cell_y = asuint(shadow_f))
groupshared uint g_cell_x[49];
groupshared uint g_cell_y[49];
// Wide-penumbra 3x3 stride-2 box-filter shadow buffer (256 B; used only if radius > 10).
groupshared float g_tile_shadow[64];

struct AtlasDivisor
{
    uint d;
    uint shift;
    uint mask;
    uint magic;
    bool is_pow2;
};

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

uint2 load_raw_u32x2(ByteAddressBuffer buf, uint base_byte, uint rel_off)
{
    uint sum = base_byte + rel_off;
    return buf.Load2(min(sum < base_byte ? rel_off : sum, MAX_RAW_BYTE));
}

uint mulhi_u32(uint a, uint b)
{
    uint a0 = a & 0xFFFFu;
    uint a1 = a >> 16u;
    uint b0 = b & 0xFFFFu;
    uint b1 = b >> 16u;
    uint p00 = a0 * b0;
    uint p01 = a0 * b1;
    uint p10 = a1 * b0;
    uint p11 = a1 * b1;
    uint mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    return p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
}

AtlasDivisor make_atlas_divisor(uint d)
{
    AtlasDivisor ad;
    ad.d = max(d, 1u);
    ad.is_pow2 = (ad.d & (ad.d - 1u)) == 0u;
    ad.shift = firstbitlow(ad.d);
    ad.mask = ad.d - 1u;
    uint m = 1u;
    [branch]
    if (!ad.is_pow2 && ad.d < 0x80000000u)
    {
        // Exact floor(2^32 / d) for all non-pow2 d >= 3 via 2-step 32-bit integer refinement
        // (zero UDIV, zero Int64Ops; executed once per wave).
        float approx = 4294967295.0f * rcp(float(ad.d));
        m = (approx >= 4294967295.0f) ? 0xFFFFFFFFu : uint(approx);
        [unroll]
        for (uint it = 0u; it < 2u; ++it)
        {
            uint hi = mulhi_u32(m, ad.d);
            uint lo = m * ad.d;
            if (hi != 0u)
            {
                m -= mulhi_u32(lo, m) + 1u;
            }
            else
            {
                m += mulhi_u32(0u - lo, m);
            }
        }
        if (mulhi_u32(m, ad.d) != 0u)
        {
            m -= 1u;
        }
        if (mulhi_u32(m + 1u, ad.d) == 0u)
        {
            m += 1u;
        }
    }
    ad.magic = m;
    return ad;
}

void divmod_atlas(uint n, AtlasDivisor ad, out uint q, out uint r)
{
    [branch]
    if (ad.is_pow2)
    {
        q = n >> ad.shift;
        r = n & ad.mask;
        return;
    }
    // With ad.magic == floor(2^32 / d), floor(n / d) - 1 <= mulhi(n, magic) <= floor(n / d)
    // for all 32-bit n; one correction step is globally exact.
    q = mulhi_u32(n, ad.magic);
    r = n - q * ad.d;
    if (r >= ad.d)
    {
        q += 1u;
        r -= ad.d;
    }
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

uint2 resolve_tap_cell_entry(
    uint2 c,
    AtlasDivisor atlas_div,
    uint tile_atlas_w,
    float inv_denom,
    Texture2D<float4> tex_flags,
    Texture2D<float4> tex_fast_val,
    Texture2D<float4> tex_atlas_idx,
    Texture2D<float4> tex_alt_cls,
    Texture2D<float4> tex_base_cls
)
{
    uint flags = asuint(tex_flags.Load(int3(c, 0)).x);
    uint fast_val = asuint(tex_fast_val.Load(int3(c, 0)).x);
    uint atlas_word = asuint(tex_atlas_idx.Load(int3(c, 0)).x);

    if ((((flags >> 2u) & 1u) != 0u) && (fast_val < 256u))
    {
        uint alt_cls = asuint(tex_alt_cls.Load(int3(c, 0)).x);
        return uint2(0x80000000u | (alt_cls & 0x3FFFFFFFu), asuint(float(fast_val) * INV_255));
    }
    if (atlas_word == 0xFFFFFFFFu)
    {
        return uint2(0xFFFFFFFFu, 0u);
    }
    if (atlas_word <= 255u)
    {
        uint base_cls = asuint(tex_base_cls.Load(int3(c, 0)).x);
        return uint2(0x80000000u | (base_cls & 0x3FFFFFFFu), asuint(float(atlas_word) * inv_denom));
    }
    uint row, col;
    divmod_atlas(atlas_word - 256u, atlas_div, row, col);
    return uint2(tile_atlas_w * col, row << 3u);
}

void eval_tap_from_entry(
    uint ex,
    uint ey,
    uint2 tap_sub,
    float center_shadow,
    Texture2D<float4> tex_in_atlas,
    out float tap_shadow,
    out float tap_cls
)
{
    if ((ex & 0x80000000u) == 0u)
    {
        uint2 atlas_coord = uint2(ex + tap_sub.x, ey + tap_sub.y);
        uint packed = asuint(tex_in_atlas.Load(int3(atlas_coord, 0)).x);
        float s = float(packed & 63u) * INV_63;
        tap_shadow = s * s;
        tap_cls = float((packed >> 6u) & 3u);
    }
    else
    {
        bool is_empty = (ex == 0xFFFFFFFFu);
        tap_shadow = is_empty ? center_shadow : asfloat(ey);
        tap_cls = is_empty ? 0.0f : float(ex & 0x3FFFFFFFu);
    }
}

[numthreads(64, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint table0 = ud[1].x;
    uint table1 = ud[1].y;
    uint group_idx = group_id.x + ud[1].w;

    uint lx = lane & 7u;
    uint ly = lane >> 3u;

    // Fetch 12-byte tile dispatch record + atlas layout CBV once per wave (cuts GCC const-cache traffic 32x).
    uint2 rec = uint2(0u, 0u);
    uint atlas_tiles_per_row = 1u;
    uint atlas_flags = 0u;
    uint s_base_cls = 0u, s_flags = 0u, s_fast_val = 0u, s_in_atlas = 0u;
    uint s_radius = 0u, s_atlas_idx = 0u, s_alt_cls = 0u, s_uav_out = 0u;
    if (WaveIsFirstLane())
    {
        uint rec_slot = read_table_slot(table1, 256u);
        bool rec_inline = (rec_slot >> 31u) != 0u;
        uint rec_shift = rec_inline ? (rec_slot << 4u) : read_view_shift(rec_slot);
        RWByteAddressBuffer tile_records = ResourceDescriptorHeap[min(rec_slot, NULL_SLOT)];
        uint rec_raw_off = group_idx * 12u;
        uint rec_off = rec_raw_off + rec_shift;
        rec = tile_records.Load2(min(rec_off < rec_shift ? rec_raw_off : rec_off, MAX_RAW_BYTE));

        ByteAddressBuffer cb_atlas;
        uint cb_atlas_base;
        bind_cbv(table0, 5696u, cb_atlas, cb_atlas_base);
        atlas_tiles_per_row = max(cb_atlas.Load(min(cb_atlas_base + 80u, MAX_RAW_BYTE)), 1u);
        atlas_flags = cb_atlas.Load(min(cb_atlas_base + 136u, MAX_RAW_BYTE));

        s_base_cls  = min(read_table_slot(table1, 32u),   NULL_SLOT);
        s_flags     = min(read_table_slot(table1, 64u),   NULL_SLOT);
        s_fast_val  = min(read_table_slot(table1, 96u),   NULL_SLOT);
        s_in_atlas  = min(read_table_slot(table1, 128u),  NULL_SLOT);
        s_radius    = min(read_table_slot(table1, 160u),  NULL_SLOT);
        s_atlas_idx = min(read_table_slot(table1, 192u),  NULL_SLOT);
        s_alt_cls   = min(read_table_slot(table1, 224u),  NULL_SLOT);
        s_uav_out   = min(read_table_slot(table1, 288u),  NULL_SLOT);
    }
    rec                 = WaveReadLaneFirst(rec);
    atlas_tiles_per_row = WaveReadLaneFirst(atlas_tiles_per_row);
    atlas_flags         = WaveReadLaneFirst(atlas_flags);
    s_base_cls          = WaveReadLaneFirst(s_base_cls);
    s_flags             = WaveReadLaneFirst(s_flags);
    s_fast_val          = WaveReadLaneFirst(s_fast_val);
    s_in_atlas          = WaveReadLaneFirst(s_in_atlas);
    s_radius            = WaveReadLaneFirst(s_radius);
    s_atlas_idx         = WaveReadLaneFirst(s_atlas_idx);
    s_alt_cls           = WaveReadLaneFirst(s_alt_cls);
    s_uav_out           = WaveReadLaneFirst(s_uav_out);

    uint2 cell = uint2(rec.x & 16383u, (rec.x >> 14u) & 1023u);
    uint screen_x = ((rec.y << 3u) & 0x7FFF8u) | lx;
    uint screen_y = ((rec.y >> 16u) << 3u) + ly;

    bool half_width_atlas = (atlas_flags & 1u) != 0u;
    uint tile_atlas_w = half_width_atlas ? 4u : 8u;
    float inv_denom = half_width_atlas ? INV_15 : INV_255;
    AtlasDivisor atlas_div = make_atlas_divisor(atlas_tiles_per_row);

    Texture2D<float4> tex_base_cls  = ResourceDescriptorHeap[s_base_cls];
    Texture2D<float4> tex_flags     = ResourceDescriptorHeap[s_flags];
    Texture2D<float4> tex_fast_val  = ResourceDescriptorHeap[s_fast_val];
    Texture2D<float4> tex_in_atlas  = ResourceDescriptorHeap[s_in_atlas];
    Texture2D<float4> tex_radius    = ResourceDescriptorHeap[s_radius];
    Texture2D<float4> tex_atlas_idx = ResourceDescriptorHeap[s_atlas_idx];
    Texture2D<float4> tex_alt_cls   = ResourceDescriptorHeap[s_alt_cls];
    RWTexture2D<float4> uav_out     = ResourceDescriptorHeap[s_uav_out];

    // Center coarse-cell attributes + atlas origin: load & divmod once per wave.
    uint center_atlas_word = 0u;
    uint center_flags = 0u;
    uint center_fast_val = 0u;
    int radius_i = 0;
    uint center_origin_x = 0u;
    uint center_origin_y = 0u;
    if (WaveIsFirstLane())
    {
        center_atlas_word = asuint(tex_atlas_idx.Load(int3(cell, 0)).x);
        center_flags      = asuint(tex_flags.Load(int3(cell, 0)).x);
        center_fast_val   = asuint(tex_fast_val.Load(int3(cell, 0)).x);
        radius_i          = asint(tex_radius.Load(int3(cell, 0)).x);
        uint cr, cc;
        divmod_atlas(center_atlas_word - 256u, atlas_div, cr, cc);
        center_origin_x = tile_atlas_w * cc;
        center_origin_y = cr << 3u;
    }
    center_atlas_word = WaveReadLaneFirst(center_atlas_word);
    center_flags      = WaveReadLaneFirst(center_flags);
    center_fast_val   = WaveReadLaneFirst(center_fast_val);
    float radius      = float(WaveReadLaneFirst(radius_i));
    uint2 center_origin = uint2(WaveReadLaneFirst(center_origin_x), WaveReadLaneFirst(center_origin_y));
    uint2 out_coord = uint2(center_origin.x + lx, center_origin.y + ly);

    bool center_fast_override = (((center_flags >> 2u) & 1u) != 0u) && (center_fast_val < 256u);

    // Resolve center shadow/class AND reusable tap entry for same-cell hits.
    float center_shadow;
    float center_cls;
    uint2 center_tap_entry;
    if (center_fast_override)
    {
        uint center_alt_cls = 0u;
        if (WaveIsFirstLane())
        {
            center_alt_cls = asuint(tex_alt_cls.Load(int3(cell, 0)).x);
        }
        center_alt_cls = WaveReadLaneFirst(center_alt_cls);
        center_shadow = float(center_fast_val) * inv_denom;
        center_cls = float(center_alt_cls);
        // Loop taps scale fast_val by INV_255 (matches stock RDNA2 semantics).
        center_tap_entry = uint2(0x80000000u | (center_alt_cls & 0x3FFFFFFFu), asuint(float(center_fast_val) * INV_255));
    }
    else if (center_atlas_word == 0xFFFFFFFFu)
    {
        center_shadow = 0.0f;
        center_cls = 0.0f;
        center_tap_entry = uint2(0xFFFFFFFFu, 0u);
    }
    else if (center_atlas_word <= 255u)
    {
        uint center_base_cls = 0u;
        if (WaveIsFirstLane())
        {
            center_base_cls = asuint(tex_base_cls.Load(int3(cell, 0)).x);
        }
        center_base_cls = WaveReadLaneFirst(center_base_cls);
        center_shadow = float(center_atlas_word) * inv_denom;
        center_cls = float(center_base_cls);
        center_tap_entry = uint2(0x80000000u | (center_base_cls & 0x3FFFFFFFu), asuint(center_shadow));
    }
    else
    {
        uint packed = asuint(tex_in_atlas.Load(int3(out_coord, 0)).x);
        float s = float(packed & 63u) * INV_63;
        center_shadow = s * s;
        center_cls = float((packed >> 6u) & 3u);
        center_tap_entry = center_origin;
    }

    // Threadgroup-uniform early exit for fast_pass tiles: zero LDS, zero barriers, zero depth/normal loads.
    if (!(radius >= 1.0f))
    {
        uint cls_bits = min(3u, uint(center_cls + 0.5f));
        uint sh_bits = min(63u, uint(mad(63.0f, sqrt(saturate(center_shadow)), 0.5f)));
        uint packed = (cls_bits << 6u) | sh_bits;
        uav_out[out_coord] = asfloat(uint4(packed, packed, packed, packed));
        return;
    }

    // Step 1: Adaptive cooperative coarse-cell SoA LDS cache fill (3x3 / 5x5 / 7x7).
    // Issued before per-pixel normal/depth/trig ALU so texture latency hides behind Step 2.
    uint cache_r = (radius <= 8.0f) ? 1u : ((radius <= 16.0f) ? 2u : 3u);
    uint cache_dim = (cache_r << 1u) + 1u;
    uint cache_cnt = cache_dim * cache_dim;
    uint cache_center = cache_r * cache_dim + cache_r;
    if (lane < cache_cnt)
    {
        uint cy = (cache_r == 1u)
            ? ((lane * 11u) >> 5u)
            : ((cache_r == 2u) ? ((lane * 13u) >> 6u) : ((lane * 37u) >> 8u));
        uint cx = lane - cy * cache_dim;
        int dx = int(cx) - int(cache_r);
        int dy = int(cy) - int(cache_r);
        uint2 entry;
        if ((dx | dy) == 0)
        {
            entry = center_tap_entry;
        }
        else
        {
            uint2 nc = uint2(int2(cell) + int2(dx, dy));
            entry = resolve_tap_cell_entry(
                nc, atlas_div, tile_atlas_w, inv_denom,
                tex_flags, tex_fast_val, tex_atlas_idx, tex_alt_cls, tex_base_cls
            );
        }
        g_cell_x[lane] = entry.x;
        g_cell_y[lane] = entry.y;
    }

    // Step 2: Per-pixel normal, depth, rotation, and anisotropic radii (overlaps Step 1).
    // Hoist dispatch-uniform depth/normal slots, jitter base, view axes, and depth_c1_p1 once per wave.
    uint s_depth = 0u, s_normal = 0u;
    uint2 jitter_base = uint2(0u, 0u);
    float3 axis_x = 0.0f, axis_y = 0.0f;
    float depth_c1_p1 = 0.0f;
    if (WaveIsFirstLane())
    {
        s_depth  = min(read_table_slot(table0, 3520u), NULL_SLOT);
        s_normal = min(read_table_slot(table0, 4672u), NULL_SLOT);

        ByteAddressBuffer srv_jitter;
        uint srv_jitter_base;
        bind_raw_srv(table0, 768u, srv_jitter, srv_jitter_base);
        jitter_base = load_raw_u32x2(srv_jitter, srv_jitter_base, 1532u);

        ByteAddressBuffer cb_axes;
        uint cb_axes_base;
        bind_cbv(table1, 320u, cb_axes, cb_axes_base);
        axis_x = asfloat(cb_axes.Load3(min(cb_axes_base + 128u, MAX_RAW_BYTE)));
        axis_y = asfloat(cb_axes.Load3(min(cb_axes_base + 144u, MAX_RAW_BYTE)));

        ByteAddressBuffer srv_depth;
        uint srv_depth_base;
        bind_raw_srv(table1, 0u, srv_depth, srv_depth_base);
        depth_c1_p1 = asfloat(load_raw_u32(srv_depth, srv_depth_base, 12u)) + 1.0f;
    }
    s_depth     = WaveReadLaneFirst(s_depth);
    s_normal    = WaveReadLaneFirst(s_normal);
    jitter_base = WaveReadLaneFirst(jitter_base);
    axis_x      = WaveReadLaneFirst(axis_x);
    axis_y      = WaveReadLaneFirst(axis_y);
    depth_c1_p1 = WaveReadLaneFirst(depth_c1_p1);

    Texture2D<float4> tex_depth  = ResourceDescriptorHeap[s_depth];
    Texture2D<float4> tex_normal = ResourceDescriptorHeap[s_normal];

    float3 n_unorm = tex_normal.Load(int3(screen_x, screen_y, 0)).yzw;
    float center_raw = tex_depth.Load(int3(screen_x, screen_y, 0)).x;

    // Rotation angle from 3x3 temporal jitter pattern (table 0 + 0x300 @ 0x5fc..0x600).
    uint jx = jitter_base.x + screen_x;
    uint jy = jitter_base.y + screen_y;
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
    float3 n_ws = decode_octahedral_12_12(n_unorm);

    float ang_x = fast_acos_pos(abs(dot(n_ws, axis_x)));
    float ang_y = fast_acos_pos(abs(dot(n_ws, axis_y)));
    float rad_x = lerp(0.25f * radius, radius, ang_x * TWO_OVER_PI);
    float rad_y = lerp(0.25f * radius, radius, ang_y * TWO_OVER_PI);
    float max_rad = max(rad_x, rad_y);

    // Pre-scaled 2x2 rotation basis eliminates 16 FMULs inside the 8-tap loop.
    float rx_c = rad_x * cos_a;
    float rx_s = -rad_x * sin_a;
    float ry_s = rad_y * sin_a;
    float ry_c = rad_y * cos_a;

    uint center_cls_u = uint(center_cls);
    bool use_poisson = (center_cls_u == 0u) || (max_rad > 3.0f);
    bool use_weighted = (center_cls_u > 1u) || !use_poisson;

    float w_acc = 1.0f;
    float sm_w01 = 0.0f;
    float sm_w23 = 0.0f;
    float sm_w47 = 0.0f;
    if (!use_poisson)
    {
        float exp_rad_x = exp2(GAUSS_EXP_SCALE * rad_x * rad_x);
        float exp_rad_y = exp2(GAUSS_EXP_SCALE * rad_y * rad_y);
        float rx1 = max(1.0f - exp_rad_x, 0.0f);
        float ry1 = max(1.0f - exp_rad_y, 0.0f);
        w_acc = rx1 * ry1;
        sm_w01 = max(EXP_NEG_3 - exp_rad_x, 0.0f) * ry1;
        sm_w23 = rx1 * max(EXP_NEG_3 - exp_rad_y, 0.0f);
        sm_w47 = max(EXP_NEG_075 - exp_rad_x, 0.0f) * max(EXP_NEG_075 - exp_rad_y, 0.0f);
    }

    // Algebraic depth compare constant:
    //   |1 - center_z / tap_z| == |1 - |c1+1 - tap_d| * rcp(|c1+1 - center_d|)|
    float inv_center_denom = rcp(abs(depth_c1_p1 - center_raw));

    float sum_shadow = w_acc * center_shadow;
    float sum_cls = w_acc * center_cls;
    float min_cls = float(center_cls_u);
    float depth_tol_base = 0.000625f * max_rad;

    // Ensure cooperative coarse-cell cache is visible to all 64 lanes.
    GroupMemoryBarrierWithGroupSync();

    // Step 3: 8-tap bilateral filter.
    // Common path (radius <= 24.0): 2 batches of 4 taps for 4x depth MLP,
    // 100% LDS cache hits, zero coarse-cell texture loads, zero UDIV/FDIV.
    [branch]
    if (radius <= 24.0f)
    {
        [loop]
        for (uint b = 0u; b < 2u; ++b)
        {
            uint base_t = b * 4u;
            int2 deltas[4];
            float tap_ws[4];
            float tap_tols[4];

            if (use_poisson)
            {
                [unroll]
                for (uint j = 0u; j < 4u; ++j)
                {
                    float4 pt = POISSON_TAPS[base_t + j];
                    deltas[j] = int2(
                        int(mad(pt.x, rx_c, pt.y * rx_s)),
                        int(mad(pt.x, ry_s, pt.y * ry_c))
                    );
                    tap_ws[j] = pt.z;
                    tap_tols[j] = pt.w * depth_tol_base;
                }
            }
            else
            {
                [unroll]
                for (uint j = 0u; j < 4u; ++j)
                {
                    uint ti = base_t + j;
                    deltas[j] = SMALL_OFFSETS[ti];
                    tap_ws[j] = (ti < 2u) ? sm_w01 : ((ti < 4u) ? sm_w23 : sm_w47);
                    tap_tols[j] = depth_tol_base;
                }
            }

            // Issue all 4 depth loads in flight together before dependent shadow taps.
            float tap_raws[4];
            [unroll]
            for (uint j = 0u; j < 4u; ++j)
            {
                int2 tap_screen = int2(screen_x, screen_y) + deltas[j];
                tap_raws[j] = tex_depth.Load(int3(tap_screen, 0)).x;
            }

            [unroll]
            for (uint j = 0u; j < 4u; ++j)
            {
                float rel_diff = abs(mad(-abs(depth_c1_p1 - tap_raws[j]), inv_center_denom, 1.0f));
                if (rel_diff < tap_tols[j])
                {
                    int2 sub = int2(lx, ly) + deltas[j];
                    int2 cd = sub >> 3;
                    uint2 tap_sub = uint2(sub & 7);
                    uint cidx = uint(cd.y * int(cache_dim) + cd.x + int(cache_center));
                    uint ex = g_cell_x[cidx];
                    uint ey = g_cell_y[cidx];

                    float tap_shadow, tap_cls;
                    eval_tap_from_entry(ex, ey, tap_sub, center_shadow, tex_in_atlas, tap_shadow, tap_cls);

                    float w_eff = use_weighted ? tap_ws[j] : 1.0f;
                    w_acc += w_eff;
                    sum_shadow = mad(tap_shadow, w_eff, sum_shadow);
                    sum_cls = mad(tap_cls, w_eff, sum_cls);
                    min_cls = min(min_cls, tap_cls);
                }
            }
        }
    }
    else
    {
        // Rare ultra-wide penumbra (radius > 24.0): use 7x7 LDS cache for |cd| <= 3,
        // direct coarse-cell lookup outside [-3, +3]. Non-unrolled to keep DXIL compact.
        [loop]
        for (uint t = 0u; t < 8u; ++t)
        {
            // radius > 24 => max_rad >= 6 > 3 => use_poisson is always true.
            float4 pt = POISSON_TAPS[t];
            int2 delta = int2(
                int(mad(pt.x, rx_c, pt.y * rx_s)),
                int(mad(pt.x, ry_s, pt.y * ry_c))
            );

            int2 tap_screen = int2(screen_x, screen_y) + delta;
            float tap_raw = tex_depth.Load(int3(tap_screen, 0)).x;
            float rel_diff = abs(mad(-abs(depth_c1_p1 - tap_raw), inv_center_denom, 1.0f));
            if (rel_diff < pt.w * depth_tol_base)
            {
                int2 sub = int2(lx, ly) + delta;
                int2 cd = sub >> 3;
                uint2 tap_sub = uint2(sub & 7);
                uint ux = uint(cd.x + 3);
                uint uy = uint(cd.y + 3);
                uint ex, ey;
                if (ux < 7u && uy < 7u)
                {
                    uint cidx = uy * 7u + ux;
                    ex = g_cell_x[cidx];
                    ey = g_cell_y[cidx];
                }
                else
                {
                    uint2 tap_cell = uint2(int2(cell) + cd);
                    uint2 entry = resolve_tap_cell_entry(
                        tap_cell, atlas_div, tile_atlas_w, inv_denom,
                        tex_flags, tex_fast_val, tex_atlas_idx, tex_alt_cls, tex_base_cls
                    );
                    ex = entry.x;
                    ey = entry.y;
                }

                float tap_shadow, tap_cls;
                eval_tap_from_entry(ex, ey, tap_sub, center_shadow, tex_in_atlas, tap_shadow, tap_cls);

                float w_eff = use_weighted ? pt.z : 1.0f;
                w_acc += w_eff;
                sum_shadow = mad(tap_shadow, w_eff, sum_shadow);
                sum_cls = mad(tap_cls, w_eff, sum_cls);
                min_cls = min(min_cls, tap_cls);
            }
        }
    }

    float final_shadow = center_shadow;
    float final_cls = center_cls;
    if (w_acc != 0.0f)
    {
        float inv_w = rcp(w_acc);
        final_shadow = sum_shadow * inv_w;
        final_cls = sum_cls * inv_w;
    }

    // Step 4: Wide-penumbra 3x3 stride-2 box filter.
    // radius is threadgroup-uniform, so guarding LDS write + barrier is 100% barrier-safe.
    [branch]
    if (radius > 10.0f)
    {
        g_tile_shadow[lane] = saturate(final_shadow);
        GroupMemoryBarrierWithGroupSync();

        if (center_cls_u == 0u)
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
    }

    uint cls_bits = (min_cls == 0.0f) ? 0u : min(3u, uint(final_cls + 0.5f));
    uint sh_bits = min(63u, uint(mad(63.0f, sqrt(saturate(final_shadow)), 0.5f)));
    uint packed = (cls_bits << 6u) | sh_bits;
    uav_out[out_coord] = asfloat(uint4(packed, packed, packed, packed));
}
