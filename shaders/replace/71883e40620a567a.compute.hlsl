// Clean-room PegasusVI SM 6.6 compute replacement for
// 71883e40620a567a (CS_TemporalResolve2_Opaque_FrameStatistics).
//
// Fixes the retail Q3 full-resolution LDS overflow & smear bug:
// - Retail hardcodes 64 entries (8x8 trace tile, 192-dword YCoCg LDS) even when
//   scale = round(full_w / trace_w) == 1 on GI Ultra Q3, where an 8x8 tile + 2-px
//   halo requires 12x12 = 144 entries (432 dwords).
// - Dynamically selects 8x8 (64 entries) when scale >= 2 and full 12x12 (144
//   entries) when scale == 1, with unconditional GroupMemoryBarrierWithGroupSync()
//   BEFORE any early exit and around FrameStatistics tile emission.
// - Zero SamplerState declarations (matches retail 71883e40620a567a 0-sampler
//   interface using exact integer Load bilinear reconstruction).
// - Dual-heap 1M / 2M portable via view_heap_layout.hlsli (zero [WaveSize] lock).

#include "sr_temporal_resolve_common.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[3]; };

groupshared float3 g_tile_ycocg[144];
groupshared uint g_tile_noisy;

[numthreads(8, 8, 1)]
void main(
    uint3 group_id : SV_GroupID,
    uint3 local_id : SV_GroupThreadID,
    uint flat_tid : SV_GroupIndex)
{
    if (flat_tid == 0u) {
        g_tile_noisy = 0u;
    }

    uint table0 = ud[1].x;
    uint table1 = ud[1].y;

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
    float2 trace_dims = sr_ld_f2(cb0_buf, cb0_base, 0x00u);
    float4 full_dims = sr_ld_f4(cb0_buf, cb0_base, 0x30u);
    float adapt_scale = sr_ld_f1(cb0_buf, cb0_base, 0x90u);
    int2 max_full = int2(max(full_dims.xy - 1.0f, 0.0f));
    int2 max_trace = int2(max(trace_dims - 1.0f, 0.0f));

    uint scale = max(1u, uint(round(full_dims.x * rcp(max(1.0f, trace_dims.x)))));
    uint tile_dim = (scale <= 1u) ? 12u : 8u;
    uint tile_count = tile_dim * tile_dim;

    ByteAddressBuffer exp_buf;
    uint exp_base;
    sr_resolve_raw(table0, 0x02c0u, exp_buf, exp_base);
    float2 exp_pair = sr_ld_f2(exp_buf, exp_base, 0x00u);
    float inv_exp = exp_pair.x;
    float exp_val = exp_pair.y;

    float adapt_l = sr_tex_f4(table0, 0x0ac0u).Load(int3(0, 0, 0)).x * adapt_scale;
    Texture2D<float4> hw_depth_tex = sr_tex_f4(table0, 0x0bc0u);
    Texture2D<uint4> subpx_tex = sr_tex_u4(table1, 0x00c0u);
    Texture2D<float4> cur_rad_tex = sr_tex_f4(table1, 0x01a0u);

    // Dynamic full-res (12x12 = 144) or half-res (8x8 = 64) trace-space LDS preload.
    int2 trace_origin = int2((tile_origin & ~7u) / scale) - int2(2, 2);
    for (uint idx = flat_tid; idx < tile_count; idx += 64u) {
        uint ty = idx / tile_dim;
        uint tx = idx - ty * tile_dim;
        int2 tp = clamp(trace_origin + int2(int(tx), int(ty)), int2(0, 0), max_trace);
        uint sub = subpx_tex.Load(int3(tp, 0)).x;
        int2 full_p = tp * int(scale);
        float3 rad = float3(0.0f, 0.0f, 0.0f);
        if (sub == 0xffffffffu) {
            int2 clamped_fp = clamp(full_p, int2(0, 0), max_full);
            if (hw_depth_tex.Load(int3(clamped_fp, 0)).x != 0.0f) {
                rad = cur_rad_tex.Load(int3(clamped_fp, 0)).rgb;
            }
        } else {
            int ox = int((sub >> 24u) & 1u);
            int oy = int((sub >> 25u) & 1u);
            int2 sp = clamp(full_p + int2(ox, oy), int2(0, 0), max_full);
            rad = cur_rad_tex.Load(int3(sp, 0)).rgb;
        }
        g_tile_ycocg[tx * tile_dim + ty] = sr_rgb_to_ycocg(sr_tonemap_karis(rad * inv_exp, adapt_l));
    }

    GroupMemoryBarrierWithGroupSync();

    bool active_lane = (int(pix.x) <= max_full.x) && (int(pix.y) <= max_full.y);
    uint gbuf_flags = 0u;
    if (active_lane) {
        gbuf_flags = sr_tex_u4(table1, 0x00e0u).Load(int3(pix, 0)).y;
        if (gbuf_flags == 0u || (((gbuf_flags >> 2u) & 1u) != 0u)) {
            active_lane = false;
        }
    }

    float pixel_var = 0.0f;
    if (active_lane) {
        float2 uv = (float2(pix) + 0.5f) * full_dims.zw;
        int2 trace_px = clamp(int2(uv * trace_dims), int2(0, 0), max_trace);
        int2 l_center = clamp(trace_px - trace_origin, int2(0, 0), int2(int(tile_dim) - 1, int(tile_dim) - 1));
        float3 center_c = g_tile_ycocg[uint(l_center.x) * tile_dim + uint(l_center.y)];

        float3 m1 = float3(0.0f, 0.0f, 0.0f);
        float3 m2 = float3(0.0f, 0.0f, 0.0f);
        float n_sum = 0.0f;
        [unroll]
        for (int dx = -2; dx <= 2; ++dx) {
            int lx = clamp(l_center.x + dx, 0, int(tile_dim) - 1);
            [unroll]
            for (int dy = -2; dy <= 2; ++dy) {
                int ly = clamp(l_center.y + dy, 0, int(tile_dim) - 1);
                float3 s = g_tile_ycocg[uint(lx) * tile_dim + uint(ly)];
                if (any(s != 0.0f)) {
                    m1 += s;
                    m2 += s * s;
                    n_sum += 1.0f;
                }
            }
        }

        float inv_n = (n_sum > 0.0f) ? rcp(n_sum) : 1.0f;
        float3 mean = m1 * inv_n;
        float3 sigma = sqrt(max(abs(m2 * inv_n - mean * mean), 0.0f));
        float rough = sr_tex_f4(table1, 0x0160u).Load(int3(pix, 0)).w;
        pixel_var = max(sigma.x, 0.0f);

        float hw_depth = hw_depth_tex.Load(int3(pix, 0)).x;
        float hit_dist = abs(sr_tex_f4(table1, 0x0040u).Load(int3(trace_px, 0)).x);

        ByteAddressBuffer view_buf;
        uint view_base;
        sr_resolve_raw(table1, 0x0020u, view_buf, view_base);
        ByteAddressBuffer prev_vp_buf;
        uint prev_vp_base;
        sr_resolve_cbv(table1, 0x0260u, prev_vp_buf, prev_vp_base);

        float2 depth_params = sr_ld_f2(view_buf, view_base, 0x08u);
        float lin_depth = depth_params.x * rcp(max(1e-6f, (depth_params.y + 1.0f) - hw_depth));
        float3 view_ray = sr_reconstruct_view_ray(view_buf, view_base, uv);
        float eff_dist = (hit_dist > 0.0f) ? hit_dist : lin_depth;

        float2 prev_uv;
        bool in_bounds = sr_reproject_uv(prev_vp_buf, prev_vp_base, view_ray * eff_dist, prev_uv);

        float3 resolved_ycocg = (any(center_c != 0.0f)) ? center_c : mean;
        uint hist_len_out = 1u;
        uint temporal_enable = sr_ld_u1(cb0_buf, cb0_base, 0x274u);

        if (in_bounds && temporal_enable != 0u) {
            float2 prev_px_f = max(prev_uv * full_dims.xy - 0.5f, 0.0f);
            int2 p00 = clamp(int2(floor(prev_px_f)), int2(0, 0), max_full);
            int2 p10 = min(p00 + int2(1, 0), max_full);
            int2 p01 = min(p00 + int2(0, 1), max_full);
            int2 p11 = min(p00 + int2(1, 1), max_full);
            float2 fxy = frac(prev_px_f);

            Texture2D<float4> prev_d_tex = sr_tex_f4(table1, 0x0120u);
            // Match Gather layout: .x=(0,1), .y=(1,1), .z=(1,0), .w=(0,0)
            float4 prev_d4 = float4(
                prev_d_tex.Load(int3(p01, 0)).x,
                prev_d_tex.Load(int3(p11, 0)).x,
                prev_d_tex.Load(int3(p10, 0)).x,
                prev_d_tex.Load(int3(p00, 0)).x);
            float depth_bias = sr_ld_f1(cb0_buf, cb0_base, 0x304u);
            float4 w4 = sr_depth_bilinear_weights(prev_d4, fxy, lin_depth, depth_bias);

            if ((w4.x + w4.y + w4.z + w4.w) > 0.0f) {
                Texture2D<float4> prev_rad_tex = sr_tex_f4(table1, 0x0100u);
                float3 c01 = prev_rad_tex.Load(int3(p01, 0)).rgb;
                float3 c11 = prev_rad_tex.Load(int3(p11, 0)).rgb;
                float3 c10 = prev_rad_tex.Load(int3(p10, 0)).rgb;
                float3 c00 = prev_rad_tex.Load(int3(p00, 0)).rgb;

                float4 vc = float4(
                    any(c01 > 0.0f) ? w4.x : 0.0f,
                    any(c11 > 0.0f) ? w4.y : 0.0f,
                    any(c10 > 0.0f) ? w4.z : 0.0f,
                    any(c00 > 0.0f) ? w4.w : 0.0f);
                float vc_sum = vc.x + vc.y + vc.z + vc.w;

                if (vc_sum > 0.0f) {
                    float inv_vc = rcp(vc_sum);
                    float3 prev_rgb = (c01 * vc.x + c11 * vc.y + c10 * vc.z + c00 * vc.w) * inv_vc;

                    uint prev_stat = sr_tex_u4(table1, 0x00a0u).Load(int3(p00, 0)).x;
                    uint prev_age = (prev_stat >> 10u) & 7u;
                    float prev_var = float(prev_stat & 0x7fu) * (1.0f / 127.0f);
                    pixel_var = lerp(pixel_var, prev_var, 0.9f);

                    ByteAddressBuffer prev_exp_buf;
                    uint prev_exp_base;
                    sr_resolve_raw(table0, 0x0440u, prev_exp_buf, prev_exp_base);
                    float prev_inv_exp = sr_ld_f1(prev_exp_buf, prev_exp_base, 0x00u);

                    float3 hist_ycocg = sr_rgb_to_ycocg(
                        sr_tonemap_karis(prev_rgb * prev_inv_exp, adapt_l));

                    int max_hist = min(31, int(sr_ld_u1(cb0_buf, cb0_base, 0x80u)));
                    int next_age = min(max_hist, int((prev_age > 0u) ? prev_age : uint(max_hist)) + 1);
                    hist_len_out = uint(next_age);

                    float3 clamped_hist = hist_ycocg;
                    if (sr_ld_u1(cb0_buf, cb0_base, 0xa0u) != 0u) {
                        float2 gamma_bounds = sr_ld_f2(cb0_buf, cb0_base, 0x88u);
                        float gamma = lerp(gamma_bounds.x, gamma_bounds.y, saturate(pixel_var * 2.0f));
                        clamped_hist = clamp(hist_ycocg, mean - gamma * sigma, mean + gamma * sigma);
                    }

                    float luma_diff = abs(clamped_hist.x - hist_ycocg.x);
                    float stability = saturate(1.0f - luma_diff * rcp(max(0.1f, sigma.x)));
                    float blend = max(0.25f, stability * (1.0f - rcp(float(max(1, next_age)))));
                    resolved_ycocg = lerp(resolved_ycocg, clamped_hist, blend);
                }
            }
        }

        float3 out_rgb = sr_inv_tonemap_karis(sr_ycocg_to_rgb(resolved_ycocg), adapt_l) * exp_val;
        uint pack_rgb9e5 = sr_ld_u1(cb0_buf, cb0_base, 0x2a0u);
        if (pack_rgb9e5 != 0u) {
            float pk_f = asfloat(sr_pack_rgb9e5(out_rgb));
            sr_uav_f4(table1, 0x0240u)[pix] = float4(pk_f, pk_f, pk_f, pk_f);
        } else {
            sr_uav_f4(table1, 0x0200u)[pix] = float4(out_rgb, 0.0f);
        }

        uint packed_stat = (min(7u, hist_len_out) << 10u) | uint(saturate(pixel_var) * 127.0f);
        float stat_f = asfloat(packed_stat);
        sr_uav_f4(table1, 0x0220u)[pix] = float4(stat_f, stat_f, stat_f, stat_f);

        float var_thresh = sr_ld_f1(cb0_buf, cb0_base, 0x284u);
        float noisy_metric = saturate((rough - 0.01f) * 200.0f) * pixel_var;
        if (noisy_metric > var_thresh) {
            InterlockedOr(g_tile_noisy, 1u);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (flat_tid == 0u) {
        uint emit_enable = sr_ld_u1(cb0_buf, cb0_base, 0x288u);
        uint noisy = g_tile_noisy;
        if (emit_enable == 0u || noisy != 0u) {
            uint dst_idx = 0u;
            sr_uav_raw(table1, 0x01c0u).InterlockedAdd(0u, 1u, dst_idx);
            uint tiles_x = uint(full_dims.x * 0.125f);
            uint tile_linear = (tile_origin.y >> 3u) * tiles_x + (tile_origin.x >> 3u);
            uint packed_tile = (noisy << 24u) | tile_linear;
            sr_uav_buf_u4(table1, 0x01e0u)[dst_idx] = uint4(packed_tile, packed_tile, packed_tile, packed_tile);
        }
    }
}
