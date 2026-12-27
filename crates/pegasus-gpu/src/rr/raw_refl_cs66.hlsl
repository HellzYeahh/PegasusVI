// Clean-room PegasusVI Raw Reflections ("Beer RR") SM 6.6 compute shaders.
//
// Dual-heap portable (`-DPEGASUS_VIEW_HEAP_SIZE=1000000u` for 1M NVIDIA/Intel
// heaps and `-DPEGASUS_VIEW_HEAP_SIZE=2097152u` for 2M AMD/RADV heaps) with
// zero WaveSize lock and automatic `cs_5_1` runtime fallback.
//
// Two entry points:
// 1. `cs_guide_extract`: Extracts linear diffuse albedo, EnvBRDF specular
//    albedo, octahedral world normal + roughness, raw pre-denoiser linear
//    `SpecularHitDistance`, virtual-hit-point Specular Motion Vectors, and
//    sanitized raw specular radiance for DLSS Ray Reconstruction (`nvngx_dlssd`).
// 2. `cs_raw_passthrough` (compiled with `-DRAW_REFL_PASSTHROUGH=1`): Replaces
//    RAGE's redundant spatial/temporal console reflection denoiser UAV output
//    with sanitized raw pre-denoiser specular radiance before DLSS-RR evaluates.

#include "view_heap_layout.hlsli"

#ifdef RAW_REFL_PASSTHROUGH

cbuffer RawPassthroughUniforms : register(b0)
{
    uint2 dst_dims;
    uint2 src_dims;
    float2 src_scale;
    uint flags; // bit 0: pack RGB9E5 into R32_UINT / float4 alias
    uint _pad;
};

Texture2D<float4> src_raw_radiance : register(t0);
RWTexture2D<float4> dst_radiance_uav : register(u0);

uint beer_pack_rgb9e5(float3 rgb)
{
    float3 c = clamp(rgb, 0.0f, 65408.0f);
    float max_c = max(max(c.x, c.y), max(c.z, asfloat(0x37800000u)));
    uint exp_bits = (asuint(max_c) + 0x07804000u) & 0x7f800000u;
    float bias = asfloat(exp_bits);
    uint r = asuint(c.x + bias) & 0x1ffu;
    uint g = asuint(c.y + bias) & 0x1ffu;
    uint b = asuint(c.z + bias) & 0x1ffu;
    uint shared_e = (exp_bits << 4u) + 0x10000000u;
    return shared_e | (b << 18u) | (g << 9u) | r;
}

[numthreads(8, 8, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= dst_dims.x || tid.y >= dst_dims.y) {
        return;
    }
    uint2 max_src = uint2(max(src_dims.x, 1u) - 1u, max(src_dims.y, 1u) - 1u);
    uint2 sc = min(uint2((float2(tid.xy) + 0.5f) * src_scale), max_src);
    float3 rad = src_raw_radiance.Load(int3(int2(sc), 0)).rgb;
    rad = all(isfinite(rad)) ? clamp(rad, 0.0f, 65504.0f) : float3(0.0f, 0.0f, 0.0f);

    if ((flags & 1u) != 0u) {
        float pk = asfloat(beer_pack_rgb9e5(rad));
        dst_radiance_uav[tid.xy] = float4(pk, pk, pk, pk);
    } else {
        dst_radiance_uav[tid.xy] = float4(rad, 0.0f);
    }
}

#else

cbuffer RawGuideUniforms : register(b0)
{
    float3 cam_right;      float half_fov_tan_x;
    float3 cam_up;         float half_fov_tan_y;
    float3 cam_back;       uint  unpack_flags;
    float2 inv_render;     float2 viz_scale;
    float2 hit_scale;      uint2 hit_max;
    uint2  dispatch_dims;  uint  viz_mode;     uint heap_tag;
    float2 raw_scale;      uint2 raw_max;
    float4 prev_vp_row0;
    float4 prev_vp_row1;
    float4 prev_vp_row2;
    float4 prev_vp_row3;
};

Texture2D<float4> src_rt0      : register(t0);
Texture2D<float4> src_rt1      : register(t1);
Texture2D<float4> src_rt2      : register(t2);
Texture2D<float4> src_hit_dist : register(t3);
Texture2D<float4> src_raw_refl : register(t4);

RWTexture2D<float4> dst_diffuse       : register(u0);
RWTexture2D<float4> dst_specular      : register(u1);
RWTexture2D<float4> dst_norm_rgh      : register(u2);
RWTexture2D<float>  dst_spec_hit_dist : register(u3);
RWTexture2D<float2> dst_spec_mv       : register(u4);
RWTexture2D<float4> dst_raw_spec_rad  : register(u5);

#ifdef VIZ_OVERLAY
[numthreads(8, 8, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= dispatch_dims.x || tid.y >= dispatch_dims.y) {
        return;
    }
    int3 coord = int3(int2((float2(tid.xy) + 0.5f) * viz_scale), 0);
    float4 nr = src_rt2.Load(coord);
    float hd = saturate(src_hit_dist.Load(coord).x * 0.02f);
    float3 raw_rad = src_raw_refl.Load(coord).rgb;
    float3 rgb = (viz_mode == 1u) ? src_rt0.Load(coord).rgb
               : (viz_mode == 2u) ? src_rt1.Load(coord).rgb
               : (viz_mode == 3u) ? (nr.xyz * 0.5f + 0.5f)
               : (viz_mode == 4u) ? nr.www
               : (viz_mode == 5u) ? hd.xxx
               : (viz_mode == 6u) ? (raw_rad * rcp(1.0f + raw_rad))
               : float3(saturate(abs(raw_rad.xy) * 16.0f), 0.0f);
    dst_diffuse[tid.xy] = float4(rgb, 1.0f);
}
#else

float3 decode_oct_world_normal(float3 gba)
{
    uint3 b = uint3(gba * 255.0f + 0.5f);
    uint packed = b.x | (b.y << 8u) | (b.z << 16u);
    float ox = float(packed & 0xfffu) * (2.0f / 4095.0f) - 1.0f;
    float oy = float((packed >> 12u) & 0xfffu) * (2.0f / 4095.0f) - 1.0f;
    float oz = 1.0f - abs(ox) - abs(oy);
    float fold = saturate(-oz);
    float3 vec = float3(
        ox + (ox >= 0.0f ? -fold : fold),
        oy + (oy >= 0.0f ? -fold : fold),
        oz);
    return vec * rsqrt(max(dot(vec, vec), 1e-12f));
}

float3 env_brdf_specular_albedo(float3 f0, float rough, float ndotv)
{
    const float4 k0 = float4(-1.0f, -0.0275f, -0.572f, 0.022f);
    const float4 k1 = float4( 1.0f,  0.0425f,  1.04f, -0.04f);
    float4 r = rough * k0 + k1;
    float a004 = min(r.x * r.x, exp2(-9.28f * ndotv)) * r.x + r.y;
    float2 term = float2(-1.04f, 1.04f) * a004 + r.zw;
    return saturate(f0 * term.x + term.y * saturate(f0.g * 50.0f));
}

[numthreads(8, 8, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= dispatch_dims.x || tid.y >= dispatch_dims.y) {
        return;
    }

    int3 coord = int3(tid.xy, 0);
    float3 diffuse = src_rt0.Load(coord).rgb;
    if ((unpack_flags & 1u) != 0u) {
        diffuse = diffuse * (diffuse * (diffuse * 0.305306011f + 0.682171111f) + 0.012522878f);
    }
    float4 rt1 = src_rt1.Load(coord);
    float3 rt2 = src_rt2.Load(coord).rgb;
    float3 sq = rt2 * rt2;
    float3 f0 = sq * (2.0f - sq);
    float3 world_n = decode_oct_world_normal(rt1.gba);
    float rough = saturate(1.0f - rt1.r);

    float2 cur_uv = (float2(tid.xy) + 0.5f) * inv_render;
    float2 ndc = cur_uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f);
    float3 view_ray = normalize(
        cam_right * (ndc.x * half_fov_tan_x)
        + cam_up * (ndc.y * half_fov_tan_y)
        - cam_back);
    float ndotv = saturate(dot(world_n, -view_ray));
    float3 spec = env_brdf_specular_albedo(f0, rough, ndotv);

    // Linear SpecularHitDistance: supports raw pre-denoiser positive f34
    // (unpack_flags bit 4) as well as signed SpatialFilter f10 (bit 3).
    float hit_d = 0.0f;
    if ((unpack_flags & 2u) != 0u) {
        uint2 hc = ((unpack_flags & 4u) != 0u)
            ? tid.xy
            : min(uint2((float2(tid.xy) + 0.5f) * hit_scale), hit_max);
        float raw_t = src_hit_dist.Load(int3(int2(hc), 0)).x;
        if ((unpack_flags & 8u) != 0u) {
            if (isfinite(raw_t)) {
                if (raw_t < 0.0f) {
                    hit_d = min(-raw_t, 65504.0f);
                } else if (raw_t > 0.0f && raw_t < 9999.0f) {
                    hit_d = min(raw_t, 65504.0f);
                }
            }
        } else if (isfinite(raw_t) && raw_t > 0.0f) {
            hit_d = min(raw_t, 65504.0f);
        }
    }

    // Sanitized raw pre-denoiser specular radiance when Beer RR snapshot is bound (bit 16).
    float3 raw_rad = float3(0.0f, 0.0f, 0.0f);
    if ((unpack_flags & 16u) != 0u) {
        uint2 rc = min(uint2((float2(tid.xy) + 0.5f) * raw_scale), raw_max);
        float3 sample_rad = src_raw_refl.Load(int3(int2(rc), 0)).rgb;
        if (all(isfinite(sample_rad))) {
            raw_rad = clamp(sample_rad, 0.0f, 65504.0f);
        }
    }

    // Virtual reflection hit-point Specular Motion Vector (bit 32 = prev_vp valid).
    float2 spec_mv = float2(0.0f, 0.0f);
    if ((unpack_flags & 32u) != 0u && hit_d > 0.0f && hit_d < 65000.0f) {
        float3 virtual_vec = view_ray * hit_d;
        float4 prev_clip = prev_vp_row0 * virtual_vec.x
            + prev_vp_row1 * virtual_vec.y
            + prev_vp_row2 * virtual_vec.z
            + prev_vp_row3;
        if (abs(prev_clip.w) > 1e-5f) {
            float2 prev_ndc = prev_clip.xy * rcp(prev_clip.w);
            float2 prev_uv = float2(prev_ndc.x * 0.5f + 0.5f, prev_ndc.y * -0.5f + 0.5f);
            float2 mv = (prev_uv - cur_uv) * float2(dispatch_dims);
            if (all(isfinite(mv))) {
                spec_mv = clamp(mv, -2048.0f, 2048.0f);
            }
        }
    }

    // Cleared sky pixels carry zero across all three G-buffer targets.
    if (!any(diffuse) && !any(rt1) && !any(rt2)) {
        diffuse = 0.5f;
        spec = 0.0f;
        world_n = 0.0f;
        rough = 0.0f;
        hit_d = 0.0f;
        spec_mv = 0.0f;
        raw_rad = 0.0f;
    }

    // Keep view_heap_layout.hlsli dual-heap constant referenced for heap-variant auditability.
    float heap_guard = (heap_tag == NULL_SLOT) ? 0.0f : 1.0f;

    dst_diffuse[tid.xy]       = float4(diffuse, 1.0f);
    dst_specular[tid.xy]      = float4(spec, 1.0f);
    dst_norm_rgh[tid.xy]      = float4(world_n, rough);
    dst_spec_hit_dist[tid.xy] = hit_d * heap_guard;
    dst_spec_mv[tid.xy]       = spec_mv;
    dst_raw_spec_rad[tid.xy]  = float4(raw_rad, 1.0f);
}
#endif
#endif
