// Clean-room PegasusVI Augur Sentinel GPU tile-reduction compute shader.
//
// Compiles cleanly under both Windows Kits DXC (`cs_6_6 -O3`) and D3DCompile (`cs_5_1` fallback).
// Modes:
//   mode == 0: 32x18 (576-tile) reduction of a color surface (`t0`, Texture2D<float4>)
//              computing mean_luma, max_luma, clipped_white_frac, dark_frac,
//              nan_inf_count (exact IEEE-754 exponent bit test), and mean_rgb.
//   mode == 1: 16x16 (256-tile) reduction of `local_shadow_mask` (`t1`, Texture2D<uint> R8_UINT)
//              computing mean_val (mean_luma), max_val (max_luma), nonzero_frac (clipped_white_frac),
//              and zero_frac (dark_frac).

struct TileStats
{
    float mean_luma;
    float max_luma;
    float clipped_white_frac;
    float dark_frac;
    uint  nan_inf_count;
    float mean_r;
    float mean_g;
    float mean_b;
};

cbuffer SentinelCB : register(b0)
{
    uint  g_width;
    uint  g_height;
    uint  g_tiles_x;
    uint  g_tiles_y;
    uint  g_out_offset;
    uint  g_mode;          // 0 = color (t0), 1 = R8_UINT shadow mask (t1)
    float g_white_thresh;  // e.g. 0.98 for SDR/PQ, 4.0 for linear HDR FP16
    float g_dark_thresh;   // e.g. 0.015
};

Texture2D<float4>             g_color_src : register(t0);
Texture2D<uint>               g_mask_src  : register(t1);
RWStructuredBuffer<TileStats> g_out_tiles : register(u0);

static const uint GROUP_W = 16u;
static const uint GROUP_H = 8u;
static const uint GROUP_N = GROUP_W * GROUP_H; // 128

groupshared float gs_sum_luma[GROUP_N];
groupshared float gs_max_luma[GROUP_N];
groupshared float gs_sum_r[GROUP_N];
groupshared float gs_sum_g[GROUP_N];
groupshared float gs_sum_b[GROUP_N];
groupshared uint  gs_white_cnt[GROUP_N];
groupshared uint  gs_dark_cnt[GROUP_N];
groupshared uint  gs_nan_cnt[GROUP_N];
groupshared uint  gs_valid_cnt[GROUP_N];

bool is_nan_or_inf_f32(float v)
{
    return (asuint(v) & 0x7F800000u) == 0x7F800000u;
}

[numthreads(16, 8, 1)]
void cs_sentinel_reduce(
    uint3 group_id  : SV_GroupID,
    uint3 local_id  : SV_GroupThreadID,
    uint  local_idx : SV_GroupIndex)
{
    uint tx = group_id.x;
    uint ty = group_id.y;
    if (tx >= g_tiles_x || ty >= g_tiles_y || g_width == 0u || g_height == 0u)
    {
        return;
    }

    uint x0 = (tx * g_width) / g_tiles_x;
    uint x1 = ((tx + 1u) * g_width) / g_tiles_x;
    uint y0 = (ty * g_height) / g_tiles_y;
    uint y1 = ((ty + 1u) * g_height) / g_tiles_y;

    uint tile_w = (x1 > x0) ? (x1 - x0) : 1u;
    uint tile_h = (y1 > y0) ? (y1 - y0) : 1u;

    // Cap per-thread sampling to at most 4x4 taps so 4K/8K surfaces stay <0.10 ms
    // while smaller surfaces sample every texel cleanly.
    uint stride_x = max(1u, (tile_w + (GROUP_W * 4u - 1u)) / (GROUP_W * 4u));
    uint stride_y = max(1u, (tile_h + (GROUP_H * 4u - 1u)) / (GROUP_H * 4u));
    uint step_x   = GROUP_W * stride_x;
    uint step_y   = GROUP_H * stride_y;

    float sum_luma = 0.0f;
    float max_luma = 0.0f;
    float sum_r    = 0.0f;
    float sum_g    = 0.0f;
    float sum_b    = 0.0f;
    uint  white_c  = 0u;
    uint  dark_c   = 0u;
    uint  nan_c    = 0u;
    uint  valid_c  = 0u;

    if (g_mode == 0u)
    {
        [loop]
        for (uint dy = local_id.y * stride_y; dy < tile_h; dy += step_y)
        {
            uint py = min(y0 + dy, g_height - 1u);
            [loop]
            for (uint dx = local_id.x * stride_x; dx < tile_w; dx += step_x)
            {
                uint px = min(x0 + dx, g_width - 1u);
                float4 c = g_color_src.Load(int3(px, py, 0));
                if (is_nan_or_inf_f32(c.r) || is_nan_or_inf_f32(c.g) || is_nan_or_inf_f32(c.b))
                {
                    nan_c += 1u;
                }
                else
                {
                    float r = max(c.r, 0.0f);
                    float g = max(c.g, 0.0f);
                    float b = max(c.b, 0.0f);
                    float luma = dot(float3(r, g, b), float3(0.2126f, 0.7152f, 0.0722f));
                    sum_luma += luma;
                    max_luma = max(max_luma, luma);
                    sum_r += r;
                    sum_g += g;
                    sum_b += b;
                    if (luma >= g_white_thresh)
                    {
                        white_c += 1u;
                    }
                    if (luma <= g_dark_thresh)
                    {
                        dark_c += 1u;
                    }
                    valid_c += 1u;
                }
            }
        }
    }
    else
    {
        [loop]
        for (uint dy = local_id.y * stride_y; dy < tile_h; dy += step_y)
        {
            uint py = min(y0 + dy, g_height - 1u);
            [loop]
            for (uint dx = local_id.x * stride_x; dx < tile_w; dx += step_x)
            {
                uint px = min(x0 + dx, g_width - 1u);
                uint raw_v = g_mask_src.Load(int3(px, py, 0)) & 0xFFu;
                float norm_v = float(raw_v) * (1.0f / 255.0f);
                sum_luma += norm_v;
                max_luma = max(max_luma, norm_v);
                if (raw_v > 0u)
                {
                    white_c += 1u; // nonzero_frac
                }
                else
                {
                    dark_c += 1u;  // zero_frac
                }
                valid_c += 1u;
            }
        }
    }

    gs_sum_luma[local_idx]  = sum_luma;
    gs_max_luma[local_idx]  = max_luma;
    gs_sum_r[local_idx]     = sum_r;
    gs_sum_g[local_idx]     = sum_g;
    gs_sum_b[local_idx]     = sum_b;
    gs_white_cnt[local_idx] = white_c;
    gs_dark_cnt[local_idx]  = dark_c;
    gs_nan_cnt[local_idx]   = nan_c;
    gs_valid_cnt[local_idx] = valid_c;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint half_n = GROUP_N >> 1u; half_n > 0u; half_n >>= 1u)
    {
        if (local_idx < half_n)
        {
            uint mate = local_idx + half_n;
            gs_sum_luma[local_idx]  += gs_sum_luma[mate];
            gs_max_luma[local_idx]   = max(gs_max_luma[local_idx], gs_max_luma[mate]);
            gs_sum_r[local_idx]     += gs_sum_r[mate];
            gs_sum_g[local_idx]     += gs_sum_g[mate];
            gs_sum_b[local_idx]     += gs_sum_b[mate];
            gs_white_cnt[local_idx] += gs_white_cnt[mate];
            gs_dark_cnt[local_idx]  += gs_dark_cnt[mate];
            gs_nan_cnt[local_idx]   += gs_nan_cnt[mate];
            gs_valid_cnt[local_idx] += gs_valid_cnt[mate];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (local_idx == 0u)
    {
        uint total_valid = gs_valid_cnt[0];
        float inv_n = (total_valid > 0u) ? (1.0f / float(total_valid)) : 0.0f;
        TileStats out_s;
        out_s.mean_luma          = gs_sum_luma[0] * inv_n;
        out_s.max_luma           = gs_max_luma[0];
        out_s.clipped_white_frac = float(gs_white_cnt[0]) * inv_n;
        out_s.dark_frac          = float(gs_dark_cnt[0]) * inv_n;
        out_s.nan_inf_count      = gs_nan_cnt[0];
        out_s.mean_r             = gs_sum_r[0] * inv_n;
        out_s.mean_g             = gs_sum_g[0] * inv_n;
        out_s.mean_b             = gs_sum_b[0] * inv_n;

        uint out_idx = g_out_offset + ty * g_tiles_x + tx;
        g_out_tiles[out_idx] = out_s;
    }
}
