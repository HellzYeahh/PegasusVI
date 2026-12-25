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
// Pass 26B optimizations (mirroring b1eb5db361c10621 for paired 4x8 tiles):
// - Wave-uniform paired tile metadata hoisting + threadgroup-uniform early exit
//   when both paired tiles are fast_pass (zero LDS, zero barriers, zero depth/
//   normal loads).
// - Per-tile adaptive cooperative coarse-cell SoA LDS cache (3x3 / 5x5 per tile
//   using each tile's 32 dedicated lanes), hiding texture latency behind normal/
//   depth/trig setup.
// - 4-wide depth load batching (2x4 taps), pre-scaled rotation basis, branchless
//   empty/const tap decoding, zero 32-bit UDIV/UREM, and zero loop FDIV/rcp via
//   exact algebraic raw-depth comparison.
// - Threadgroup-uniform guard (any_wide: radius0 > 10 || radius1 > 10) around
//   the wide-penumbra 3x3 stride-2 box filter LDS write and barrier.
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

// Cooperative 5x5 coarse-cell SoA metadata cache per tile (2 * 25 * 8 = 400 B).
groupshared uint g_cell_x[50];
groupshared uint g_cell_y[50];
// Wide-penumbra 3x3 stride-2 box-filter shadow buffer (256 B; used only if any_wide).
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

uint2 load_tile_record(RWByteAddressBuffer tile_records, uint rec_shift, uint rec_index)
{
    uint rec_raw_off = rec_index * 12u;
    uint rec_off = rec_raw_off + rec_shift;
    return tile_records.Load2(min(rec_off < rec_shift ? rec_raw_off : rec_off, MAX_RAW_BYTE));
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
    uint half_idx = lx >> 2u;
    uint local_lane = (ly << 2u) | local_x; // 0..31 per paired tile

    // Fetch paired 12-byte tile records + atlas layout CBV + table slots once per wave.
    uint2 rec0 = uint2(0u, 0u);
    uint2 rec1 = uint2(0u, 0u);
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
        rec0 = load_tile_record(tile_records, rec_shift, (group_idx << 1u));
        rec1 = load_tile_record(tile_records, rec_shift, (group_idx << 1u) + 1u);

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
    rec0                = WaveReadLaneFirst(rec0);
    rec1                = WaveReadLaneFirst(rec1);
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

    uint2 cell0 = uint2(rec0.x & 16383u, (rec0.x >> 14u) & 1023u);
    uint2 cell1 = uint2(rec1.x & 16383u, (rec1.x >> 14u) & 1023u);

    uint2 rec = (half_idx == 0u) ? rec0 : rec1;
    uint2 cell = (half_idx == 0u) ? cell0 : cell1;
    uint screen_x = ((rec.y << 3u) & 0x7FFF8u) | (local_x << 1u);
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

    // Load both paired tiles' coarse attributes once per wave (group-uniform).
    uint aw0 = 0u, aw1 = 0u;
    uint fl0 = 0u, fl1 = 0u;
    uint fv0 = 0u, fv1 = 0u;
    int r0_i = 0, r1_i = 0;
    uint ox0 = 0u, oy0 = 0u, ox1 = 0u, oy1 = 0u;
    if (WaveIsFirstLane())
    {
        aw0  = asuint(tex_atlas_idx.Load(int3(cell0, 0)).x);
        fl0  = asuint(tex_flags.Load(int3(cell0, 0)).x);
        fv0  = asuint(tex_fast_val.Load(int3(cell0, 0)).x);
        r0_i = asint(tex_radius.Load(int3(cell0, 0)).x);
        aw1  = asuint(tex_atlas_idx.Load(int3(cell1, 0)).x);
        fl1  = asuint(tex_flags.Load(int3(cell1, 0)).x);
        fv1  = asuint(tex_fast_val.Load(int3(cell1, 0)).x);
        r1_i = asint(tex_radius.Load(int3(cell1, 0)).x);

        uint cr0, cc0, cr1, cc1;
        divmod_atlas(aw0 - 256u, atlas_div, cr0, cc0);
        divmod_atlas(aw1 - 256u, atlas_div, cr1, cc1);
        ox0 = tile_atlas_w * cc0;
        oy0 = cr0 << 3u;
        ox1 = tile_atlas_w * cc1;
        oy1 = cr1 << 3u;
    }
    aw0 = WaveReadLaneFirst(aw0); aw1 = WaveReadLaneFirst(aw1);
    fl0 = WaveReadLaneFirst(fl0); fl1 = WaveReadLaneFirst(fl1);
    fv0 = WaveReadLaneFirst(fv0); fv1 = WaveReadLaneFirst(fv1);
    float radius0 = float(WaveReadLaneFirst(r0_i));
    float radius1 = float(WaveReadLaneFirst(r1_i));
    ox0 = WaveReadLaneFirst(ox0); oy0 = WaveReadLaneFirst(oy0);
    ox1 = WaveReadLaneFirst(ox1); oy1 = WaveReadLaneFirst(oy1);

    uint center_atlas_word = (half_idx == 0u) ? aw0 : aw1;
    uint center_flags      = (half_idx == 0u) ? fl0 : fl1;
    uint center_fast_val   = (half_idx == 0u) ? fv0 : fv1;
    float radius           = (half_idx == 0u) ? radius0 : radius1;
    uint2 center_origin    = (half_idx == 0u) ? uint2(ox0, oy0) : uint2(ox1, oy1);
    uint2 out_coord        = uint2(center_origin.x | local_x, center_origin.y + ly);

    bool center_fast_override = (((center_flags >> 2u) & 1u) != 0u) && (center_fast_val < 256u);

    float center_shadow;
    float center_cls;
    uint2 center_tap_entry;
    if (center_fast_override)
    {
        uint center_alt_cls = asuint(tex_alt_cls.Load(int3(cell, 0)).x);
        center_shadow = float(center_fast_val) * inv_denom;
        center_cls = float(center_alt_cls);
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
        uint center_base_cls = asuint(tex_base_cls.Load(int3(cell, 0)).x);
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

    bool fast_pass = !(radius >= 1.0f);
    bool all_fast = !(radius0 >= 1.0f) && !(radius1 >= 1.0f);
    bool any_wide = (radius0 > 10.0f) || (radius1 > 10.0f);

    if (fast_pass)
    {
        uint cls_bits = min(3u, uint(center_cls + 0.5f));
        uint sh_bits = min(63u, uint(mad(63.0f, sqrt(saturate(center_shadow)), 0.5f)));
        uint packed = (cls_bits << 6u) | sh_bits;
        uav_out[out_coord] = asfloat(uint4(packed, packed, packed, packed));
        // Threadgroup-uniform early exit when both paired tiles are fast_pass.
        if (all_fast)
        {
            return;
        }
    }

    // Step 1: Per-tile adaptive cooperative coarse-cell SoA LDS cache fill (3x3 / 5x5).
    uint cache_base = half_idx * 25u;
    uint cache_r = (radius <= 8.0f) ? 1u : 2u;
    uint cache_dim = (cache_r << 1u) + 1u;
    uint cache_cnt = cache_dim * cache_dim;
    uint cache_center = cache_r * cache_dim + cache_r;

    if (!fast_pass && local_lane < cache_cnt)
    {
        uint cy = (cache_r == 1u) ? ((local_lane * 11u) >> 5u) : ((local_lane * 13u) >> 6u);
        uint cx = local_lane - cy * cache_dim;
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
        g_cell_x[cache_base + local_lane] = entry.x;
        g_cell_y[cache_base + local_lane] = entry.y;
    }

    // Step 2: Per-pixel setup (overlaps Step 1 before the group barrier).
    // Hoist dispatch-uniform depth/normal slots, jitter base, view axes, and depth_c1_p1 once per wave.
    uint s_depth = 0u, s_normal = 0u;
    uint2 jitter_base = uint2(0u, 0u);
    float3 axis_x = 0.0f, axis_y = 0.0f;
    float depth_c1_p1 = 1.0f;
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

    float3 n_unorm = float3(0.0f, 0.0f, 0.0f);
    float center_raw = 0.0f;
    float rx_c = 0.0f, rx_s = 0.0f, ry_s = 0.0f, ry_c = 0.0f;
    uint center_cls_u = uint(center_cls);
    bool use_poisson = false;
    bool use_weighted = false;
    float w_acc = 1.0f;
    float sm_w01 = 0.0f, sm_w23 = 0.0f, sm_w47 = 0.0f;
    float inv_center_denom = 0.0f;
    float depth_tol_base = 0.0f;

    if (!fast_pass)
    {
        n_unorm = tex_normal.Load(int3(screen_x, screen_y, 0)).yzw;
        center_raw = tex_depth.Load(int3(screen_x, screen_y, 0)).x;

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

        float3 n_ws = decode_octahedral_12_12(n_unorm);

        float ang_x = fast_acos_pos(abs(dot(n_ws, axis_x)));
        float ang_y = fast_acos_pos(abs(dot(n_ws, axis_y)));
        float rad_x = lerp(0.25f * radius, radius, ang_x * TWO_OVER_PI);
        float rad_y = lerp(0.25f * radius, radius, ang_y * TWO_OVER_PI);
        float max_rad = max(rad_x, rad_y);

        rx_c = rad_x * cos_a;
        rx_s = -rad_x * sin_a;
        ry_s = rad_y * sin_a;
        ry_c = rad_y * cos_a;

        use_poisson = (center_cls_u == 0u) || (max_rad > 3.0f);
        use_weighted = (center_cls_u > 1u) || !use_poisson;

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

        inv_center_denom = rcp(abs(depth_c1_p1 - center_raw));
        depth_tol_base = 0.000625f * max_rad;
    }

    // All 64 lanes reach this barrier whenever !all_fast.
    GroupMemoryBarrierWithGroupSync();

    float final_shadow = center_shadow;
    float final_cls = center_cls;
    float min_cls = float(center_cls_u);

    if (!fast_pass)
    {
        float sum_shadow = w_acc * center_shadow;
        float sum_cls = w_acc * center_cls;

        [branch]
        if (radius <= 16.0f)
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
                        int2 sub = int2(local_x, ly) + deltas[j];
                        int2 cd = sub >> 3;
                        uint2 tap_sub = uint2(sub & 7);
                        uint cidx = cache_base + uint(cd.y * int(cache_dim) + cd.x + int(cache_center));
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
            [loop]
            for (uint t = 0u; t < 8u; ++t)
            {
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
                    int2 sub = int2(local_x, ly) + delta;
                    int2 cd = sub >> 3;
                    uint2 tap_sub = uint2(sub & 7);
                    uint ux = uint(cd.x + 2);
                    uint uy = uint(cd.y + 2);
                    uint ex, ey;
                    if (ux < 5u && uy < 5u)
                    {
                        uint cidx = cache_base + uy * 5u + ux;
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

        if (w_acc != 0.0f)
        {
            float inv_w = rcp(w_acc);
            final_shadow = sum_shadow * inv_w;
            final_cls = sum_cls * inv_w;
        }
    }

    // Step 4: Wide-penumbra 3x3 stride-2 box filter guarded by threadgroup-uniform any_wide.
    [branch]
    if (any_wide)
    {
        g_tile_shadow[lane] = saturate(fast_pass ? center_shadow : final_shadow);
        GroupMemoryBarrierWithGroupSync();

        if (!fast_pass && radius > 10.0f && center_cls_u == 0u)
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

    if (!fast_pass)
    {
        uint cls_bits = (min_cls == 0.0f) ? 0u : min(3u, uint(final_cls + 0.5f));
        uint sh_bits = min(63u, uint(mad(63.0f, sqrt(saturate(final_shadow)), 0.5f)));
        uint packed = (cls_bits << 6u) | sh_bits;
        uav_out[out_coord] = asfloat(uint4(packed, packed, packed, packed));
    }
}
