// Clean-room PegasusVI SM 6.6 compute replacement for
// 81c535cf85fd9fd5 (CS_TemporalResolveOpaque, SR_UPSCALE=0 full-res GI Ultra).
//
// Fixes Wave32 / Q3 full-resolution LDS synchronization and tile-bounds races:
// - Preloads the entire 12x12 (144-entry) YCoCg neighborhood tile across all
//   64 threads before issuing an unconditional GroupMemoryBarrierWithGroupSync().
// - Eliminates divergent sky / OOB / empty-f10 early exits prior to LDS sync.
// - Dual-heap 1M / 2M portable via view_heap_layout.hlsli (zero [WaveSize] lock).

#include "sr_temporal_resolve_common.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[3]; };

SamplerState s_point : register(s0, space0);
SamplerState s_gather : register(s1, space0);

groupshared float3 g_tile_ycocg[144];

[numthreads(8, 8, 1)]
void main(
    uint3 group_id : SV_GroupID,
    uint3 local_id : SV_GroupThreadID,
    uint flat_tid : SV_GroupIndex)
{
    uint table0 = ud[1].x;
    uint table1 = ud[1].y;
    uint slice_idx = ud[1].z;

    uint gx = group_id.x + ud[2].z;
    // Decode 16x16 active tile origin + 8x8 quadrant offset.
    uint tile_packed = sr_buf_u1(table1, 0x0000u).Load(gx >> 2u);
    uint2 tile_origin = uint2(
        (tile_packed & 0xffffu) + ((gx << 3u) & 8u),
        (tile_packed >> 16u) + ((gx << 2u) & 8u));
    uint2 pix = tile_origin + local_id.xy;

    ByteAddressBuffer cb0_buf;
    uint cb0_base;
    sr_resolve_cbv(table0, 0x1020u, cb0_buf, cb0_base);
    float4 full_dims = sr_ld_f4(cb0_buf, cb0_base, 0x30u);
    float2 adapt_cfg = sr_ld_f2(cb0_buf, cb0_base, 0x90u);
    int2 max_coord = int2(max(full_dims.xy - 1.0f, 0.0f));

    ByteAddressBuffer exp_buf;
    uint exp_base;
    sr_resolve_raw(table0, 0x02c0u, exp_buf, exp_base);
    float2 exp_pair = sr_ld_f2(exp_buf, exp_base, 0x00u);
    float inv_exp = exp_pair.x;
    float exp_val = exp_pair.y;

    float adapt_l = sr_tex_f4(table0, 0x0ac0u).Load(int3(0, 0, 0)).x * adapt_cfg.x;
    Texture2D<float4> hw_depth_tex = sr_tex_f4(table0, 0x0bc0u);
    Texture2D<float4> cur_rad_tex = sr_tex_f4(table1, 0x00c0u);

    // Unconditional 12x12 (144-entry) LDS preload across all 64 lanes before any early exit.
    int2 halo_origin = int2(tile_origin & ~7u) - int2(2, 2);
    for (uint idx = flat_tid; idx < 144u; idx += 64u) {
        uint ty = idx / 12u;
        uint tx = idx - ty * 12u;
        int2 sp = clamp(halo_origin + int2(int(tx), int(ty)), int2(0, 0), max_coord);
        float d = hw_depth_tex.Load(int3(sp, 0)).x;
        float3 ycocg = float3(0.0f, 0.0f, 0.0f);
        if (d != 0.0f) {
            float3 rad = cur_rad_tex.Load(int3(sp, 0)).rgb * inv_exp;
            ycocg = sr_rgb_to_ycocg(sr_tonemap_karis(rad, adapt_l));
        }
        g_tile_ycocg[tx * 12u + ty] = ycocg;
    }

    GroupMemoryBarrierWithGroupSync();

    // Now safe for per-lane early exits without breaking Wave32 LDS coherence.
    if (int(pix.x) > max_coord.x || int(pix.y) > max_coord.y) {
        return;
    }

    uint gbuf_flags = sr_tex_u4(table1, 0x00e0u).Load(int3(pix, 0)).y;
    bool skip_surface = (gbuf_flags == 0u) || (((gbuf_flags >> 2u) & 1u) != 0u);
    if (skip_surface) {
        return;
    }

    float f10_signed = sr_tex_f4(table1, 0x00a0u).Load(int3(pix, 0)).x;
    float hit_dist = abs(f10_signed);
    if (hit_dist == 0.0f) {
        return;
    }

    // 5x5 YCoCg moments (m1, m2) + 3x3 weighted center filter from verified 12x12 LDS.
    float center_w = adapt_cfg.y;
    uint cx = local_id.x + 2u;
    uint cy = local_id.y + 2u;
    float3 center_c = g_tile_ycocg[cx * 12u + cy];
    bool center_valid = any(center_c != 0.0f);
    bool valid_f10 = (f10_signed < 0.0f) && center_valid;

    float3 m1 = float3(0.0f, 0.0f, 0.0f);
    float3 m2 = float3(0.0f, 0.0f, 0.0f);
    float n_sum = 0.0f;
    float3 filt_sum = center_valid ? center_c : float3(0.0f, 0.0f, 0.0f);
    float filt_w = center_valid ? 1.0f : 0.0f;

    [unroll]
    for (int dx = -2; dx <= 2; ++dx) {
        uint lx = uint(int(cx) + dx);
        [unroll]
        for (int dy = -2; dy <= 2; ++dy) {
            uint ly = uint(int(cy) + dy);
            float3 s = g_tile_ycocg[lx * 12u + ly];
            if (any(s != 0.0f)) {
                m1 += s;
                m2 += s * s;
                n_sum += 1.0f;
                int manh = abs(dx) + abs(dy);
                if (manh == 1) {
                    float w = 0.5f * center_w;
                    filt_sum += s * w;
                    filt_w += w;
                } else if (manh == 2 && abs(dx) == 1 && abs(dy) == 1) {
                    float w = (1.0f / 3.0f) * center_w;
                    filt_sum += s * w;
                    filt_w += w;
                }
            }
        }
    }

    float3 filtered_ycocg = (filt_w > 0.0f) ? (filt_sum * rcp(filt_w)) : center_c;
    float inv_n = (n_sum > 0.0f) ? rcp(n_sum) : 1.0f;
    float3 mean = m1 * inv_n;
    float3 sigma = sqrt(max(abs(m2 * inv_n - mean * mean), 0.0f));

    // Reproject reflection hit point into previous frame.
    float2 uv = (float2(pix) + 0.5f) * full_dims.zw;
    float hw_depth = hw_depth_tex.SampleLevel(s_point, uv, 0.0f).x;

    ByteAddressBuffer view_buf;
    uint view_base;
    sr_resolve_raw(table1, 0x0020u, view_buf, view_base);
    ByteAddressBuffer prev_vp_buf;
    uint prev_vp_base;
    sr_resolve_cbv(table1, 0x0240u, prev_vp_buf, prev_vp_base);

    float3 view_ray = sr_reconstruct_view_ray(view_buf, view_base, uv);
    float3 hit_vec = view_ray * hit_dist;
    float2 prev_uv;
    bool in_bounds = sr_reproject_uv(prev_vp_buf, prev_vp_base, hit_vec, prev_uv);

    float3 resolved_ycocg = filtered_ycocg;
    uint temporal_enable = sr_ld_u1(cb0_buf, cb0_base, 0x274u);

    if (in_bounds && temporal_enable != 0u) {
        float4 prev_dims = sr_ld_f4(cb0_buf, cb0_base, (slice_idx + 3u) << 4u);
        float2 prev_px = max(prev_uv * prev_dims.xy - 0.5f, 0.0f);
        float2 gather_uv = saturate((floor(prev_px) + 1.0f) * prev_dims.zw);
        float2 fxy = frac(prev_px);

        float2 depth_params = sr_ld_f2(view_buf, view_base, 0x08u);
        float lin_depth = depth_params.x * rcp(max(1e-6f, (depth_params.y + 1.0f) - hw_depth));
        float depth_bias = sr_ld_f1(cb0_buf, cb0_base, 0x304u);

        float4 prev_d4 = sr_tex_f4(table1, 0x0120u).GatherRed(s_gather, gather_uv);
        float4 w4 = sr_depth_bilinear_weights(prev_d4, fxy, lin_depth, depth_bias);

        if ((w4.x + w4.y + w4.z + w4.w) > 0.0f) {
            Texture2D<float4> prev_rad_tex = sr_tex_f4(table1, 0x0100u);
            float4 pr = prev_rad_tex.GatherRed(s_gather, gather_uv);
            float4 pg = prev_rad_tex.GatherGreen(s_gather, gather_uv);
            float4 pb = prev_rad_tex.GatherBlue(s_gather, gather_uv);

            float4 valid_c = float4(
                (pr.x + pg.x + pb.x) > 0.0f ? w4.x : 0.0f,
                (pr.y + pg.y + pb.y) > 0.0f ? w4.y : 0.0f,
                (pr.z + pg.z + pb.z) > 0.0f ? w4.z : 0.0f,
                (pr.w + pg.w + pb.w) > 0.0f ? w4.w : 0.0f);
            float vc_sum = valid_c.x + valid_c.y + valid_c.z + valid_c.w;

            if (vc_sum > 0.0f) {
                float inv_vc = rcp(vc_sum);
                float3 prev_rgb = float3(
                    dot(pr, valid_c) * inv_vc,
                    dot(pg, valid_c) * inv_vc,
                    dot(pb, valid_c) * inv_vc);

                ByteAddressBuffer prev_exp_buf;
                uint prev_exp_base;
                sr_resolve_raw(table0, 0x0440u, prev_exp_buf, prev_exp_base);
                float prev_inv_exp = sr_ld_f1(prev_exp_buf, prev_exp_base, 0x00u);

                float3 hist_ycocg = sr_rgb_to_ycocg(
                    sr_tonemap_karis(prev_rgb * prev_inv_exp, adapt_l));

                int2 hist_range = int2(sr_ld_u2(cb0_buf, cb0_base, 0x80u));
                float rough = sr_tex_f4(table1, 0x0180u).Load(int3(pix, 0)).w;
                float r_t = saturate(rough * 16.0f);
                int max_hist = min(31, int(lerp(float(hist_range.x), float(hist_range.y), r_t)));

                float3 clamped_hist = hist_ycocg;
                uint clamp_enable = sr_ld_u1(cb0_buf, cb0_base, 0xa0u);
                if (clamp_enable != 0u) {
                    float gamma = sr_ld_f1(cb0_buf, cb0_base, 0x88u);
                    clamped_hist = clamp(hist_ycocg, mean - gamma * sigma, mean + gamma * sigma);
                }

                float luma_diff = abs(clamped_hist.x - hist_ycocg.x);
                float stability = saturate(1.0f - luma_diff * rcp(max(0.1f, sigma.x)));
                float eff_hist = max(1.0f, floor(stability * float(max_hist)));
                float blend = 1.0f - rcp(eff_hist);
                float strict_cap = (((gbuf_flags >> 7u) & 1u) != 0u) ? 0.9f : 1.0f;
                float alpha = valid_f10 ? blend : strict_cap;
                resolved_ycocg = lerp(center_c, clamped_hist, alpha);
            }
        }
    }

    float3 out_rgb = sr_inv_tonemap_karis(sr_ycocg_to_rgb(resolved_ycocg), adapt_l) * exp_val;
    uint pack_rgb9e5 = sr_ld_u1(cb0_buf, cb0_base, 0x2a0u);
    if (pack_rgb9e5 != 0u) {
        float pk_f = asfloat(sr_pack_rgb9e5(out_rgb));
        sr_uav_f4(table1, 0x0220u)[pix] = float4(pk_f, pk_f, pk_f, pk_f);
    } else {
        sr_uav_f4(table1, 0x01e0u)[pix] = float4(out_rgb, 0.0f);
    }
}
