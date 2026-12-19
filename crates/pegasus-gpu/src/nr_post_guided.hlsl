// PegasusVI clean-room DLSS 5 Neural Rendering edge-aware 3x3 guided residual
// upsample & HDR10 PQ peak-preservation compute pass (cs_5_1 & cs_6_6 valid).
//
// Fits a spatially weighted local-affine transfer model to the neural residual
//   Delta_low = nr_out_low - nr_in_low ~= k * nr_in_low + c
// over a 3x3 working-resolution neighborhood around each output pixel, then
// applies it to the native full-resolution guide so high-frequency micro-edges
// (foliage, power lines, fine textures) stay 100% sharp and zero residual is
// bit-exact identity.
//
// In HDR10 PQ mode, mid-tones receive the exact linear neural lighting delta in
// BT.2020 while bright highlights (> paper white) smoothly transition to bounded
// luminance-ratio scaling so 1000+ nit specular peaks never clip.

Texture2D<float4> src_world  : register(t0);
Texture2D<float4> nr_in_low  : register(t1);
Texture2D<float4> nr_out_low : register(t2);
Texture2D<float4> src_hud    : register(t3);
RWTexture2D<float4> dst_full : register(u0);

cbuffer PostGuidedParams : register(b0) {
    uint  out_w;
    uint  out_h;
    uint  work_w;
    uint  work_h;
    uint  flags;           // bit 0: FLAG_WORLD_PQ, bit 1: FLAG_PRESERVE_HUD, bit 2: FLAG_NATIVE_SCALE
    float paper_white;     // HDR10 paper white in nits (80..400)
    float sdr_white_ratio; // display peak / paper white
    float _pad0;
};

#define FLAG_WORLD_PQ     1u
#define FLAG_PRESERVE_HUD 2u
#define FLAG_NATIVE_SCALE 4u

static const float PQ_M1 = 0.1593017578125;
static const float PQ_M2 = 78.84375;
static const float PQ_C1 = 0.8359375;
static const float PQ_C2 = 18.8515625;
static const float PQ_C3 = 18.6875;
static const float PQ_MAX_NITS = 10000.0;
static const float TONEMAP_KNEE = 0.75;
static const float GUIDED_EPS = 0.002;

static const float3x3 REC709_TO_BT2020 = {
    0.6274039, 0.3292830, 0.0433131,
    0.0690973, 0.9195404, 0.0113623,
    0.0163914, 0.0880133, 0.8955953
};
static const float3x3 BT2020_TO_REC709 = {
     1.6604910, -0.5876411, -0.0728499,
    -0.1245505,  1.1328999, -0.0083494,
    -0.0181508, -0.1005789,  1.1187297
};

float3 sanitize3(float3 v) {
    return float3(
        isfinite(v.r) ? v.r : 0.0,
        isfinite(v.g) ? v.g : 0.0,
        isfinite(v.b) ? v.b : 0.0
    );
}

float3 safe_pow3(float3 v, float e) {
    float3 c = max(sanitize3(v), 0.0);
    return float3(
        c.r > 0.0 ? pow(c.r, e) : 0.0,
        c.g > 0.0 ? pow(c.g, e) : 0.0,
        c.b > 0.0 ? pow(c.b, e) : 0.0
    );
}

float3 decode_pq_nits(float3 pq) {
    float3 p = safe_pow3(saturate(sanitize3(pq)), 1.0 / PQ_M2);
    float3 num = max(p - PQ_C1, 0.0);
    float3 den = max(PQ_C2 - PQ_C3 * p, 1e-6);
    return safe_pow3(num / den, 1.0 / PQ_M1) * PQ_MAX_NITS;
}

float3 encode_pq_nits(float3 nits) {
    float3 y = saturate(max(sanitize3(nits), 0.0) / PQ_MAX_NITS);
    float3 p = safe_pow3(y, PQ_M1);
    return safe_pow3((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p), PQ_M2);
}

float3 srgb_to_linear(float3 encoded) {
    float3 c = saturate(sanitize3(encoded));
    float3 lo = c / 12.92;
    float3 hi = safe_pow3((c + 0.055) / 1.055, 2.4);
    return lerp(hi, lo, step(c, 0.04045));
}

float3 linear_to_srgb(float3 lin) {
    float3 c = saturate(sanitize3(lin));
    float3 lo = c * 12.92;
    float3 hi = 1.055 * safe_pow3(c, 1.0 / 2.4) - 0.055;
    return lerp(hi, lo, step(c, 0.0031308));
}

float tonemap_knee(float v, float white) {
    v = max(v, 0.0);
    if (v <= TONEMAP_KNEE) {
        return v;
    }
    float range = 1.0 - TONEMAP_KNEE;
    float w = max(white, 1.001);
    float x = (v - TONEMAP_KNEE) / range;
    float xw = (w - TONEMAP_KNEE) / range;
    float y = x * (1.0 + x / (xw * xw)) / (1.0 + x);
    return min(TONEMAP_KNEE + range * y, 1.0);
}

float3 tonemap_rgb(float3 rgb, float white) {
    rgb = max(sanitize3(rgb), 0.0);
    float peak = max(rgb.r, max(rgb.g, rgb.b));
    if (peak <= TONEMAP_KNEE) {
        return rgb;
    }
    return min(rgb * (tonemap_knee(peak, white) / peak), 1.0);
}

[numthreads(8, 8, 1)]
void cs_post_guided(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= out_w || tid.y >= out_h) {
        return;
    }

    bool world_is_pq = (flags & FLAG_WORLD_PQ) != 0u;
    bool preserve_hud = (flags & FLAG_PRESERVE_HUD) != 0u;
    bool native_scale = (flags & FLAG_NATIVE_SCALE) != 0u;

    float4 world_rgba = src_world.Load(int3(int(tid.x), int(tid.y), 0));
    float3 raw_world = saturate(sanitize3(world_rgba.rgb));

    float pw = max(paper_white, 1.0);
    float3 lin2020_in = float3(0.0, 0.0, 0.0);
    float3 guide_srgb;

    if (world_is_pq) {
        lin2020_in = decode_pq_nits(raw_world) / pw;
        float3 lin709_in = mul(BT2020_TO_REC709, lin2020_in);
        guide_srgb = linear_to_srgb(tonemap_rgb(lin709_in, sdr_white_ratio));
    } else {
        guide_srgb = raw_world;
    }

    float3 nr_srgb;
    if (native_scale) {
        nr_srgb = saturate(sanitize3(nr_out_low.Load(int3(int(tid.x), int(tid.y), 0)).rgb));
    } else {
        float2 scale_ratio = float2(float(work_w), float(work_h)) / float2(float(out_w), float(out_h));
        float2 low_pos = (float2(tid.xy) + 0.5) * scale_ratio - 0.5;
        int2 center = int2(floor(low_pos + 0.5));
        int2 max_coord = int2(int(work_w) - 1, int(work_h) - 1);

        float  sum_w  = 0.0;
        float3 sum_i  = float3(0.0, 0.0, 0.0);
        float3 sum_d  = float3(0.0, 0.0, 0.0);
        float3 sum_ii = float3(0.0, 0.0, 0.0);
        float3 sum_id = float3(0.0, 0.0, 0.0);

        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                int2 c = clamp(center + int2(dx, dy), int2(0, 0), max_coord);
                float2 off = float2(c) - low_pos;
                float w = exp(-0.5 * dot(off, off));

                float3 i_val = saturate(sanitize3(nr_in_low.Load(int3(c, 0)).rgb));
                float3 o_val = saturate(sanitize3(nr_out_low.Load(int3(c, 0)).rgb));
                float3 d_val = o_val - i_val;

                sum_w  += w;
                sum_i  += w * i_val;
                sum_d  += w * d_val;
                sum_ii += w * (i_val * i_val);
                sum_id += w * (i_val * d_val);
            }
        }

        float inv_w = 1.0 / max(sum_w, 1e-6);
        float3 mean_i = sum_i * inv_w;
        float3 mean_d = sum_d * inv_w;
        float3 var_i  = max(sum_ii * inv_w - mean_i * mean_i, 0.0);
        float3 cov_id = sum_id * inv_w - mean_i * mean_d;

        // Regularized residual slope k in [-0.75, 1.5] (effective gain 1 + k in [0.25, 2.5]).
        float3 k = clamp(cov_id / (var_i + GUIDED_EPS), -0.75, 1.5);
        float3 c_off = mean_d - k * mean_i;
        nr_srgb = saturate(guide_srgb + k * guide_srgb + c_off);
    }

    float3 out_rgb;
    if (world_is_pq) {
        float3 lin709_tm_in  = srgb_to_linear(guide_srgb);
        float3 lin709_tm_out = srgb_to_linear(nr_srgb);

        float3 delta_2020 = mul(REC709_TO_BT2020, lin709_tm_out - lin709_tm_in);
        float3 lin2020_mid = max(lin2020_in + delta_2020, 0.0);

        float luma_in  = dot(lin709_tm_in,  float3(0.2126, 0.7152, 0.0722));
        float luma_out = dot(lin709_tm_out, float3(0.2126, 0.7152, 0.0722));
        float ratio = clamp((luma_out + 0.02) / (luma_in + 0.02), 0.35, 2.5);
        float3 lin2020_hi = max(lin2020_in * ratio, 0.0);

        float peak_in = max(lin2020_in.r, max(lin2020_in.g, lin2020_in.b));
        float hi_w = smoothstep(TONEMAP_KNEE, 1.5, peak_in);
        float3 lin2020_out = lerp(lin2020_mid, lin2020_hi, hi_w);

        out_rgb = encode_pq_nits(lin2020_out * pw);
    } else {
        out_rgb = nr_srgb;
    }

    if (preserve_hud) {
        float3 raw_hud = saturate(sanitize3(src_hud.Load(int3(int(tid.x), int(tid.y), 0)).rgb));
        float3 diff = abs(raw_hud - raw_world);
        float max_diff = max(diff.r, max(diff.g, diff.b));
        float hud_w = smoothstep(2.0 / 255.0, 10.0 / 255.0, max_diff);
        out_rgb = lerp(out_rgb, raw_hud, hud_w);
    }

    dst_full[tid.xy] = float4(saturate(out_rgb), world_rgba.a);
}
