// Clean-room PegasusVI DLSS-RR 2.0 / Vendor-Agnostic Ray Regeneration Guide Suite
// SM 6.6 compute shader (`-T cs_6_6 -E cs_main -HV 2021 -O3`).
//
// Dual-heap portable (`-DPEGASUS_VIEW_HEAP_SIZE=1000000u` for 1M NVIDIA/Intel heaps and
// `-DPEGASUS_VIEW_HEAP_SIZE=2097152u` for 2M AMD/RADV heaps) with zero WaveSize lock and
// exact `cs_5_1` FXC runtime fallback.
//
// Features:
// 1. 4-TLAS Moving-Object Specular Motion Vectors via threadgroup tile-culled inverse
//    affine motion records (`prev_from_curr = M_prev * inv(M_curr)`), curing reflection
//    smearing/ghosting behind moving vehicles and pedestrians.
// 2. Glass & Water Translucency Reflection Guides separating windshield/skyscraper glass
//    and ocean/water surface normals, roughness, and hit distance cleanly from behind-glass
//    opaque geometry.
// 3. Pre-Denoiser Specular Energy Normalization & 3x3 single-pixel 1-SPP Firefly/Spark
//    Suppression preserving multi-pixel specular highlights and chromaticity.

#include "view_heap_layout.hlsli"

struct MovingObjectGpuRecord
{
    float4 center_radius_sq;
    float4 prev_from_curr_row0;
    float4 prev_from_curr_row1;
    float4 prev_from_curr_row2;
};

cbuffer Rr2GuideUniforms : register(b0)
{
    float3 cam_right;       float half_fov_tan_x;
    float3 cam_up;          float half_fov_tan_y;
    float3 cam_back;        uint  unpack_flags;
    float3 cam_origin;      uint  moving_obj_count;
    float2 inv_render;      float2 hit_scale;
    uint2  hit_max;         uint2  dispatch_dims;
    float2 raw_scale;       uint2  raw_max;
    float2 trans_scale;     uint2  trans_max;
    float  firefly_ratio;   float  firefly_floor;
    float  energy_min_gain; float  energy_max_gain;
    float4 prev_vp_row0;
    float4 prev_vp_row1;
    float4 prev_vp_row2;
    float4 prev_vp_row3;
    uint   heap_tag;        uint   rr2_flags;
    uint   _pad0;           uint   _pad1;
};

// `unpack_flags`:
//   bit 0 (1):  manual sRGB->linear diffuse decode
//   bit 1 (2):  src_hit_dist bound
//   bit 2 (4):  1:1 hit_dist resolution
//   bit 3 (8):  signed SpatialFilter f10 hit_dist decoding
//   bit 4 (16): raw pre-denoiser specular radiance bound (src_raw_refl)
//   bit 5 (32): prev_vp valid for virtual reflection Specular MVs
//
// `rr2_flags`:
//   bit 0 (1):  enable 4-TLAS moving-object specular MVs
//   bit 1 (2):  src_trans_hit_dist holds Alpha/Glass hit distance
//   bit 2 (4):  src_trans_hit_dist holds Water hit distance
//   bit 3 (8):  enable 3x3 firefly/spark suppression & pre-denoiser energy normalization

Texture2D<float4> src_rt0               : register(t0);
Texture2D<float4> src_rt1               : register(t1);
Texture2D<float4> src_rt2               : register(t2);
Texture2D<float4> src_hit_dist          : register(t3);
Texture2D<float4> src_raw_refl          : register(t4);
Texture2D<float4> src_trans_hit_dist    : register(t5);
StructuredBuffer<MovingObjectGpuRecord> src_moving_objs : register(t6);

RWTexture2D<float4> dst_diffuse            : register(u0);
RWTexture2D<float4> dst_specular           : register(u1);
RWTexture2D<float4> dst_norm_rgh           : register(u2);
RWTexture2D<float>  dst_spec_hit_dist      : register(u3);
RWTexture2D<float2> dst_spec_mv            : register(u4);
RWTexture2D<float4> dst_raw_spec_rad       : register(u5);
RWTexture2D<float4> dst_translucency_guide : register(u6);
RWTexture2D<float2> dst_firefly_mask       : register(u7);

groupshared float3 gs_raw_tile[10][10];
groupshared float  gs_hit_tile[10][10];
groupshared uint   gs_aabb_min_x;
groupshared uint   gs_aabb_min_y;
groupshared uint   gs_aabb_min_z;
groupshared uint   gs_aabb_max_x;
groupshared uint   gs_aabb_max_y;
groupshared uint   gs_aabb_max_z;
groupshared uint   gs_has_hits;
groupshared uint   gs_tile_obj_count;
groupshared uint   gs_tile_objs[32];

uint float_to_ordered_u32(float f)
{
    uint u = asuint(f);
    uint mask = ((u & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

float ordered_u32_to_float(uint u)
{
    uint mask = ((u & 0x80000000u) != 0u) ? 0x80000000u : 0xFFFFFFFFu;
    return asfloat(u ^ mask);
}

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

float2 encode_oct_normal(float3 n)
{
    float denom = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6f);
    float2 p = n.xy * rcp(denom);
    if (n.z < 0.0f) {
        float2 signs = float2(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f);
        p = (1.0f - abs(p.yx)) * signs;
    }
    return p;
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

float sample_opaque_hit_dist(int2 px)
{
    if ((unpack_flags & 2u) == 0u) {
        return 0.0f;
    }
    uint2 clamped_px = uint2(clamp(px, int2(0, 0), int2(dispatch_dims) - int2(1, 1)));
    uint2 hc = ((unpack_flags & 4u) != 0u)
        ? clamped_px
        : min(uint2((float2(clamped_px) + 0.5f) * hit_scale), hit_max);
    float raw_t = src_hit_dist.Load(int3(int2(hc), 0)).x;
    if ((unpack_flags & 8u) != 0u) {
        if (isfinite(raw_t)) {
            if (raw_t < 0.0f) {
                return min(-raw_t, 65504.0f);
            }
            if (raw_t > 0.0f && raw_t < 9999.0f) {
                return min(raw_t, 65504.0f);
            }
        }
        return 0.0f;
    }
    return (isfinite(raw_t) && raw_t > 0.0f) ? min(raw_t, 65504.0f) : 0.0f;
}

float3 sample_raw_radiance(int2 px)
{
    if ((unpack_flags & 16u) == 0u) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    uint2 clamped_px = uint2(clamp(px, int2(0, 0), int2(dispatch_dims) - int2(1, 1)));
    uint2 rc = min(uint2((float2(clamped_px) + 0.5f) * raw_scale), raw_max);
    float3 sample_rad = src_raw_refl.Load(int3(int2(rc), 0)).rgb;
    return all(isfinite(sample_rad)) ? clamp(sample_rad, 0.0f, 65504.0f) : float3(0.0f, 0.0f, 0.0f);
}

[numthreads(8, 8, 1)]
void cs_main(
    uint3 tid : SV_DispatchThreadID,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uint gidx : SV_GroupIndex)
{
    bool in_bounds = (tid.x < dispatch_dims.x) && (tid.y < dispatch_dims.y);

    // Phase 1: Cooperatively populate the 10x10 threadgroup halo tile for 3x3 firefly
    // and energy coverage statistics (zero early return before group barriers).
    int2 tile_base = int2(gid.xy * 8u) - int2(1, 1);
    for (uint flat = gidx; flat < 100u; flat += 64u) {
        uint ty = flat / 10u;
        uint tx = flat - ty * 10u;
        int2 px = tile_base + int2(int(tx), int(ty));
        gs_raw_tile[ty][tx] = sample_raw_radiance(px);
        gs_hit_tile[ty][tx] = sample_opaque_hit_dist(px);
    }
    if (gidx == 0u) {
        gs_aabb_min_x = 0xFFFFFFFFu;
        gs_aabb_min_y = 0xFFFFFFFFu;
        gs_aabb_min_z = 0xFFFFFFFFu;
        gs_aabb_max_x = 0u;
        gs_aabb_max_y = 0u;
        gs_aabb_max_z = 0u;
        gs_has_hits = 0u;
        gs_tile_obj_count = 0u;
    }

    float3 diffuse = float3(0.0f, 0.0f, 0.0f);
    float4 rt1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 rt2 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float3 world_n = float3(0.0f, 0.0f, 0.0f);
    float rough = 0.0f;
    float3 spec = float3(0.0f, 0.0f, 0.0f);
    float2 cur_uv = float2(0.0f, 0.0f);
    float3 view_ray = float3(0.0f, 0.0f, -1.0f);
    float ndotv = 0.0f;
    float hit_d = 0.0f;
    float4 trans_guide = float4(0.0f, 0.0f, 0.0f, 0.0f);
    bool is_sky = true;

    if (in_bounds) {
        int3 coord = int3(int2(tid.xy), 0);
        diffuse = src_rt0.Load(coord).rgb;
        if ((unpack_flags & 1u) != 0u) {
            diffuse = diffuse * (diffuse * (diffuse * 0.305306011f + 0.682171111f) + 0.012522878f);
        }
        rt1 = src_rt1.Load(coord);
        rt2 = src_rt2.Load(coord);
        is_sky = (!any(diffuse) && !any(rt1) && !any(rt2.rgb));

        float3 sq = rt2.rgb * rt2.rgb;
        float3 f0 = sq * (2.0f - sq);
        world_n = decode_oct_world_normal(rt1.gba);
        rough = saturate(1.0f - rt1.r);

        cur_uv = (float2(tid.xy) + 0.5f) * inv_render;
        float2 ndc = cur_uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f);
        view_ray = normalize(
            cam_right * (ndc.x * half_fov_tan_x)
            + cam_up * (ndc.y * half_fov_tan_y)
            - cam_back);
        ndotv = saturate(dot(world_n, -view_ray));
        spec = env_brdf_specular_albedo(f0, rough, ndotv);
        hit_d = sample_opaque_hit_dist(int2(tid.xy));

        // Phase 2: Glass & Water translucency surface separation.
        bool has_trans_alpha = ((rr2_flags & 2u) != 0u);
        bool has_trans_water = ((rr2_flags & 4u) != 0u);
        if (has_trans_alpha || has_trans_water) {
            uint2 tc = min(uint2((float2(tid.xy) + 0.5f) * trans_scale), trans_max);
            float raw_trans_t = src_trans_hit_dist.Load(int3(int2(tc), 0)).x;
            float trans_t = (isfinite(raw_trans_t) && raw_trans_t > 0.0f && raw_trans_t < 65000.0f)
                ? min(raw_trans_t, 65504.0f)
                : 0.0f;
            if (trans_t > 0.0f) {
                float trans_rough = has_trans_water ? min(rough, 0.08f) : min(rough, 0.14f);
                float3 trans_f0 = has_trans_water ? float3(0.02f, 0.02f, 0.02f) : float3(0.04f, 0.04f, 0.04f);
                float signed_hit = has_trans_water ? -trans_t : trans_t;
                trans_guide = float4(encode_oct_normal(world_n), trans_rough, signed_hit);

                // Smooth glazing / ocean surface: feed clean surface specular F0 & translucent
                // reflection hit distance so denoiser preserves crisp glass/water reflections
                // without smearing behind-glass opaque geometry.
                if (rough < 0.25f && (hit_d <= 0.0f || trans_t < hit_d)) {
                    hit_d = trans_t;
                    rough = trans_rough;
                    spec = max(spec, env_brdf_specular_albedo(trans_f0, trans_rough, ndotv));
                }
            }
        }
    }

    float3 virtual_world_pos = cam_origin + view_ray * hit_d;
    bool active_obj_mvs = ((rr2_flags & 1u) != 0u) && (moving_obj_count > 0u);
    if (in_bounds && !is_sky && active_obj_mvs && hit_d > 0.0f && hit_d < 65000.0f) {
        InterlockedMin(gs_aabb_min_x, float_to_ordered_u32(virtual_world_pos.x));
        InterlockedMin(gs_aabb_min_y, float_to_ordered_u32(virtual_world_pos.y));
        InterlockedMin(gs_aabb_min_z, float_to_ordered_u32(virtual_world_pos.z));
        InterlockedMax(gs_aabb_max_x, float_to_ordered_u32(virtual_world_pos.x));
        InterlockedMax(gs_aabb_max_y, float_to_ordered_u32(virtual_world_pos.y));
        InterlockedMax(gs_aabb_max_z, float_to_ordered_u32(virtual_world_pos.z));
        InterlockedOr(gs_has_hits, 1u);
    }

    GroupMemoryBarrierWithGroupSync();

    // Phase 3: Cooperative threadgroup tile culling of 4-TLAS moving objects against
    // the tile's virtual reflection hit-point AABB.
    if (active_obj_mvs && gs_has_hits != 0u) {
        float3 tile_min = float3(
            ordered_u32_to_float(gs_aabb_min_x),
            ordered_u32_to_float(gs_aabb_min_y),
            ordered_u32_to_float(gs_aabb_min_z));
        float3 tile_max = float3(
            ordered_u32_to_float(gs_aabb_max_x),
            ordered_u32_to_float(gs_aabb_max_y),
            ordered_u32_to_float(gs_aabb_max_z));

        for (uint idx = gidx; idx < moving_obj_count; idx += 64u) {
            float4 cr = src_moving_objs[idx].center_radius_sq;
            float3 closest = clamp(cr.xyz, tile_min, tile_max);
            float3 d = cr.xyz - closest;
            if (dot(d, d) <= cr.w) {
                uint slot = 0u;
                InterlockedAdd(gs_tile_obj_count, 1u, slot);
                if (slot < 32u) {
                    gs_tile_objs[slot] = idx;
                }
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (!in_bounds) {
        return;
    }

    // Phase 4: Pre-Denoiser Energy Normalization & 3x3 single-pixel 1-SPP Firefly/Spark Mask.
    uint lx = gtid.x + 1u;
    uint ly = gtid.y + 1u;
    float3 raw_rad = gs_raw_tile[ly][lx];
    float spark_weight = 0.0f;
    float energy_gain = 1.0f;

    if (((unpack_flags & 16u) != 0u) && ((rr2_flags & 8u) != 0u) && !is_sky) {
        float yc = max(dot(raw_rad, float3(0.2126f, 0.7152f, 0.0722f)), 0.0f);
        float max1 = 0.0f;
        float max2 = 0.0f;
        float luma_sum = 0.0f;
        float valid_hits = 0.0f;

        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                float3 n_rgb = gs_raw_tile[uint(int(ly) + dy)][uint(int(lx) + dx)];
                float yn = max(dot(n_rgb, float3(0.2126f, 0.7152f, 0.0722f)), 0.0f);
                luma_sum += yn;
                if (yn >= max1) {
                    max2 = max1;
                    max1 = yn;
                } else if (yn > max2) {
                    max2 = yn;
                }
                valid_hits += (gs_hit_tile[uint(int(ly) + dy)][uint(int(lx) + dx)] > 0.0f) ? 1.0f : 0.0f;
            }
        }

        // Suppress isolated single-pixel 1-SPP fireflies while preserving multi-pixel highlights.
        if (yc > firefly_floor) {
            float mean_y = luma_sum * 0.125f;
            bool isolated = (yc > max(max1 * firefly_ratio, firefly_floor))
                && (yc > max2 * (firefly_ratio * 1.25f));
            if (isolated) {
                float soft_cap = min(yc, max(max1 * 1.5f, mean_y * 3.0f + 0.25f));
                float scale = saturate(soft_cap * rcp(max(yc, 1e-6f)));
                raw_rad *= scale;
                spark_weight = saturate(1.0f - scale);
            }
        }

        // Smooth roughness/grazing energy compensation for bypassed console reflection denoisers.
        float grazing = (1.0f - ndotv) * (1.0f - ndotv);
        float valid_ratio = valid_hits * 0.125f;
        float lobe_comp = 1.0f + 0.22f * rough * (0.4f + 0.6f * grazing);
        float cov_comp = 1.0f + 0.12f * (1.0f - valid_ratio) * rough;
        energy_gain = clamp(lobe_comp * cov_comp, energy_min_gain, energy_max_gain);
        raw_rad = clamp(raw_rad * energy_gain, 0.0f, 65504.0f);
    }

    // Phase 5: Virtual Reflection + 4-TLAS Moving-Object Specular Motion Vectors.
    float2 spec_mv = float2(0.0f, 0.0f);
    if (((unpack_flags & 32u) != 0u) && !is_sky && hit_d > 0.0f && hit_d < 65000.0f) {
        float3 prev_world_pos = virtual_world_pos;

        uint tile_n = min(gs_tile_obj_count, 32u);
        if (active_obj_mvs && tile_n > 0u) {
            float best_norm_d2 = 1.0f;
            int best_obj = -1;
            for (uint k = 0u; k < tile_n; ++k) {
                uint obj_idx = gs_tile_objs[k];
                float4 cr = src_moving_objs[obj_idx].center_radius_sq;
                float3 dv = virtual_world_pos - cr.xyz;
                float norm_d2 = dot(dv, dv) * rcp(max(cr.w, 1e-4f));
                if (norm_d2 < best_norm_d2) {
                    best_norm_d2 = norm_d2;
                    best_obj = int(obj_idx);
                }
            }
            if (best_obj >= 0) {
                MovingObjectGpuRecord rec = src_moving_objs[uint(best_obj)];
                float4 p4 = float4(virtual_world_pos, 1.0f);
                prev_world_pos = float3(
                    dot(rec.prev_from_curr_row0, p4),
                    dot(rec.prev_from_curr_row1, p4),
                    dot(rec.prev_from_curr_row2, p4));
            }
        }

        float4 prev_clip = prev_vp_row0 * prev_world_pos.x
            + prev_vp_row1 * prev_world_pos.y
            + prev_vp_row2 * prev_world_pos.z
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

    if (is_sky) {
        diffuse = 0.5f;
        spec = 0.0f;
        world_n = 0.0f;
        rough = 0.0f;
        hit_d = 0.0f;
        spec_mv = 0.0f;
        raw_rad = 0.0f;
        trans_guide = 0.0f;
        spark_weight = 0.0f;
        energy_gain = 1.0f;
    }

    // Keep view_heap_layout.hlsli dual-heap constant live for heap-variant auditability.
    float heap_guard = (heap_tag == NULL_SLOT) ? 0.0f : 1.0f;

    dst_diffuse[tid.xy]            = float4(diffuse, 1.0f);
    dst_specular[tid.xy]           = float4(spec, 1.0f);
    dst_norm_rgh[tid.xy]           = float4(world_n, rough);
    dst_spec_hit_dist[tid.xy]      = hit_d * heap_guard;
    dst_spec_mv[tid.xy]            = spec_mv;
    dst_raw_spec_rad[tid.xy]       = float4(raw_rad, energy_gain);
    dst_translucency_guide[tid.xy] = trans_guide;
    dst_firefly_mask[tid.xy]       = float2(spark_weight, energy_gain);
}
