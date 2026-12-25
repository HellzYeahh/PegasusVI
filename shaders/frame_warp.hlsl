// Clean-room PegasusVI WarpForge (Reflex 2 Frame Warp) SM 6.6 Compute Shader.
//
// Performs exact 3D spherical camera-rotation reprojection on the pre-UI world
// plane milliseconds before scanout (works on native frames AND every 2x-6x
// Multi-FG generated frame across NVIDIA, AMD, and Intel GPUs).
//
// Compiled offline with Windows Kits dxc.exe:
//   dxc.exe -T cs_6_6 -E cs_frame_warp -O3 -Qstrip_debug -Qstrip_reflect
//           -Fo crates/pegasus-gpu/src/latewarp/frame_warp_cs66.dxil
//           shaders/frame_warp.hlsl
//
// Also strictly compatible with D3DCompile cs_5_1 as a legacy fallback.
// Wave-size agnostic ([numthreads(8, 8, 1)], zero Wave32/Wave64 assumptions).
// Strictly HDR10 ST.2084 PQ, FP16 scRGB, and SDR safe (zero NaN/Inf).

Texture2D<float4>   src_world         : register(t0);
Texture2D<float4>   src_hud_composite : register(t1);
RWTexture2D<float4> dst_world         : register(u0);
SamplerState        linear_clamp      : register(s0);

cbuffer WarpCB : register(b0) {
    uint  width;
    uint  height;
    float tan_half_fov_x;
    float tan_half_fov_y;

    float m00;
    float m01;
    float m02;
    float edge_feather;

    float m10;
    float m11;
    float m12;
    uint  flags;

    float m20;
    float m21;
    float m22;
    float infill_radius;
};

#define FLAG_PASS_THROUGH (1u << 0u)
#define FLAG_HDR10_PQ     (1u << 1u)
#define FLAG_LINEAR_FP16  (1u << 2u)
#define FLAG_PRESERVE_HUD (1u << 3u)
#define FLAG_ENCODE_SRGB  (1u << 4u)

float3 sanitize3(float3 v) {
    return float3(
        isfinite(v.r) ? v.r : 0.0f,
        isfinite(v.g) ? v.g : 0.0f,
        isfinite(v.b) ? v.b : 0.0f
    );
}

float4 sanitize4(float4 v) {
    return float4(
        sanitize3(v.rgb),
        isfinite(v.a) ? v.a : 1.0f
    );
}

float3 linear_to_srgb(float3 lin) {
    float3 c = saturate(sanitize3(lin));
    float3 lo = c * 12.92f;
    float3 hi = float3(
        c.r > 0.0f ? (1.055f * pow(c.r, 1.0f / 2.4f) - 0.055f) : 0.0f,
        c.g > 0.0f ? (1.055f * pow(c.g, 1.0f / 2.4f) - 0.055f) : 0.0f,
        c.b > 0.0f ? (1.055f * pow(c.b, 1.0f / 2.4f) - 0.055f) : 0.0f
    );
    return lerp(hi, lo, step(c, 0.0031308f));
}

// Crisp 5-tap Catmull-Rom reconstruction using hardware bilinear fetches,
// bounded by the local tap envelope so HDR10 PQ / FP16 highlights never ring.
float4 sample_catmull_rom_5tap(float2 uv, float2 dims, float2 inv_dims) {
    float2 texel_pos = uv * dims;
    float2 center_pos = floor(texel_pos - 0.5f) + 0.5f;
    float2 f = texel_pos - center_pos;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5f * (f3 + f);
    float2 w1 = 1.5f * f3 - 2.5f * f2 + 1.0f;
    float2 w3 = 0.5f * (f3 - f2);
    float2 w2 = 1.0f - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 tc0 = (center_pos - 1.0f) * inv_dims;
    float2 tc12 = (center_pos + w2 / max(w12, 1e-5f)) * inv_dims;
    float2 tc3 = (center_pos + 2.0f) * inv_dims;

    float4 s_top   = sanitize4(src_world.SampleLevel(linear_clamp, float2(tc12.x, tc0.y), 0.0f));
    float4 s_left  = sanitize4(src_world.SampleLevel(linear_clamp, float2(tc0.x,  tc12.y), 0.0f));
    float4 s_mid   = sanitize4(src_world.SampleLevel(linear_clamp, float2(tc12.x, tc12.y), 0.0f));
    float4 s_right = sanitize4(src_world.SampleLevel(linear_clamp, float2(tc3.x,  tc12.y), 0.0f));
    float4 s_bot   = sanitize4(src_world.SampleLevel(linear_clamp, float2(tc12.x, tc3.y), 0.0f));

    float wt_top   = w12.x * w0.y;
    float wt_left  = w0.x  * w12.y;
    float wt_mid   = w12.x * w12.y;
    float wt_right = w3.x  * w12.y;
    float wt_bot   = w12.x * w3.y;
    float wt_sum   = max(wt_top + wt_left + wt_mid + wt_right + wt_bot, 1e-5f);

    float4 accum = (s_top * wt_top + s_left * wt_left + s_mid * wt_mid + s_right * wt_right + s_bot * wt_bot) / wt_sum;
    float3 lo_env = min(s_mid.rgb, min(min(s_top.rgb, s_bot.rgb), min(s_left.rgb, s_right.rgb)));
    float3 hi_env = max(s_mid.rgb, max(max(s_top.rgb, s_bot.rgb), max(s_left.rgb, s_right.rgb)));
    return float4(clamp(accum.rgb, lo_env, hi_env), s_mid.a);
}

// Multi-tap directional border extension for newly disoccluded screen edges.
// Eliminates black bars and suppresses 1-pixel clamp streaks while remaining
// C0/C1 continuous across the boundary seam in SDR, HDR10 PQ, and FP16.
float4 sample_disoccluded_border(
    float2 uv_src,
    float2 uv_clamped,
    float2 half_texel,
    float2 inv_dims,
    float  border_mag
) {
    float4 edge_base = sanitize4(src_world.SampleLevel(linear_clamp, uv_clamped, 0.0f));

    float2 inward = uv_clamped - uv_src;
    float inward_len = max(length(inward), 1e-6f);
    float2 inward_dir = inward / inward_len;
    float2 tangent_dir = float2(-inward_dir.y, inward_dir.x);

    float feather = smoothstep(0.0f, max(edge_feather, 1e-4f), border_mag);
    float spread_px = clamp(max(infill_radius, 1.0f) * (1.0f + border_mag * 28.0f), 1.0f, 10.0f);
    float2 tangent_step = tangent_dir * inv_dims * spread_px;
    float2 inward_step = inward_dir * inv_dims * (0.5f + 1.5f * feather);

    float2 uv_min = half_texel;
    float2 uv_max = 1.0f - half_texel;

    float2 anchor = clamp(uv_clamped + inward_step, uv_min, uv_max);
    float3 t_m2 = sanitize3(src_world.SampleLevel(linear_clamp, clamp(anchor - 2.0f * tangent_step, uv_min, uv_max), 0.0f).rgb);
    float3 t_m1 = sanitize3(src_world.SampleLevel(linear_clamp, clamp(anchor -        tangent_step, uv_min, uv_max), 0.0f).rgb);
    float3 t_0  = sanitize3(src_world.SampleLevel(linear_clamp, anchor, 0.0f).rgb);
    float3 t_p1 = sanitize3(src_world.SampleLevel(linear_clamp, clamp(anchor +        tangent_step, uv_min, uv_max), 0.0f).rgb);
    float3 t_p2 = sanitize3(src_world.SampleLevel(linear_clamp, clamp(anchor + 2.0f * tangent_step, uv_min, uv_max), 0.0f).rgb);

    float3 ext_rgb = 0.12f * t_m2 + 0.22f * t_m1 + 0.32f * t_0 + 0.22f * t_p1 + 0.12f * t_p2;
    float3 blended = lerp(edge_base.rgb, ext_rgb, feather);

    // Subtle edge-confidence roll-off only on extreme flick borders in SDR/linear;
    // keep HDR10 PQ strictly monotonic without altering PQ code levels.
    if ((flags & FLAG_HDR10_PQ) == 0u) {
        float extreme_fade = 1.0f - 0.12f * smoothstep(0.06f, 0.22f, border_mag);
        blended *= extreme_fade;
    }

    return float4(blended, edge_base.a);
}

[numthreads(8, 8, 1)]
void cs_frame_warp(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    bool is_fp16 = (flags & FLAG_LINEAR_FP16) != 0u;
    bool encode_srgb = (flags & FLAG_ENCODE_SRGB) != 0u;
    bool preserve_hud = (flags & FLAG_PRESERVE_HUD) != 0u;

    if ((flags & FLAG_PASS_THROUGH) != 0u) {
        float4 passthru = sanitize4(src_world.Load(int3(int(tid.x), int(tid.y), 0)));
        if (preserve_hud) {
            passthru = sanitize4(src_hud_composite.Load(int3(int(tid.x), int(tid.y), 0)));
        }
        float3 rgb = encode_srgb ? linear_to_srgb(passthru.rgb) : passthru.rgb;
        rgb = is_fp16 ? clamp(rgb, 0.0f, 65504.0f) : saturate(rgb);
        dst_world[tid.xy] = float4(rgb, saturate(passthru.a));
        return;
    }

    float2 dims = float2(float(width), float(height));
    float2 inv_dims = 1.0f / max(dims, float2(1.0f, 1.0f));
    float2 half_texel = 0.5f * inv_dims;
    float2 uv = (float2(tid.xy) + 0.5f) * inv_dims;

    float tx = max(tan_half_fov_x, 1e-4f);
    float ty = max(tan_half_fov_y, 1e-4f);

    // Output camera ray (+X right, +Y up, +Z forward).
    float3 r_out = float3(
        (2.0f * uv.x - 1.0f) * tx,
        (1.0f - 2.0f * uv.y) * ty,
        1.0f
    );

    // Rotate output view ray back into the rendered camera's frame.
    float3 r_src = float3(
        m00 * r_out.x + m01 * r_out.y + m02 * r_out.z,
        m10 * r_out.x + m11 * r_out.y + m12 * r_out.z,
        m20 * r_out.x + m21 * r_out.y + m22 * r_out.z
    );

    // Guard against rays crossing behind the source projection plane.
    float inv_z = 1.0f / max(r_src.z, 1e-4f);
    float2 uv_src = float2(
        0.5f + 0.5f * (r_src.x * inv_z) / tx,
        0.5f - 0.5f * (r_src.y * inv_z) / ty
    );

    float2 uv_clamped = clamp(uv_src, half_texel, 1.0f - half_texel);
    float2 out_dist = max(float2(0.0f, 0.0f), max(-uv_src, uv_src - 1.0f));
    float border_mag = max(out_dist.x, out_dist.y);

    float4 warped;
    if (border_mag <= 0.0f) {
        float2 inner_margin = 1.5f * inv_dims;
        bool inside_cubic =
            uv_src.x >= inner_margin.x && uv_src.x <= (1.0f - inner_margin.x) &&
            uv_src.y >= inner_margin.y && uv_src.y <= (1.0f - inner_margin.y);
        if (inside_cubic) {
            warped = sample_catmull_rom_5tap(uv_src, dims, inv_dims);
        } else {
            warped = sanitize4(src_world.SampleLevel(linear_clamp, uv_clamped, 0.0f));
        }
    } else {
        warped = sample_disoccluded_border(uv_src, uv_clamped, half_texel, inv_dims, border_mag);
    }

    float3 out_rgb = warped.rgb;
    float out_a = warped.a;

    // One-plane HUD preservation: keep title HUD / minimap / crosshair / subtitles
    // pixel-locked and unwarped at native screen coordinates over the warped world.
    if (preserve_hud) {
        float3 unwarped_world = sanitize3(src_world.Load(int3(int(tid.x), int(tid.y), 0)).rgb);
        float4 unwarped_hud = sanitize4(src_hud_composite.Load(int3(int(tid.x), int(tid.y), 0)));
        float3 diff = abs(unwarped_hud.rgb - unwarped_world);
        float max_diff = max(diff.r, max(diff.g, diff.b));
        float hud_w = smoothstep(2.0f / 255.0f, 10.0f / 255.0f, max_diff);
        out_rgb = lerp(out_rgb, unwarped_hud.rgb, hud_w);
        out_a = lerp(out_a, unwarped_hud.a, hud_w);
    }

    if (encode_srgb) {
        out_rgb = linear_to_srgb(out_rgb);
    }

    out_rgb = is_fp16 ? clamp(sanitize3(out_rgb), 0.0f, 65504.0f) : saturate(sanitize3(out_rgb));
    dst_world[tid.xy] = float4(out_rgb, saturate(isfinite(out_a) ? out_a : 1.0f));
}
