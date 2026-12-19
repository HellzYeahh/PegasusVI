// PegasusVI clean-room DLSS 5 Neural Rendering pre-scale & HDR10->sRGB compute pass
// (compatible with D3DCompile cs_5_1 and DXC cs_6_6).
//
// Downsamples the HUD-less full-resolution world plane to the decoupled working
// resolution using an energy-conserving 4-tap linear area filter (or direct 1:1
// load when work == src) and converts BT.2020 ST.2084 PQ into Rec.709 sRGB [0, 1]
// matching nvngx_dlssnr.dll's verified (RGB - 0.5) * 2.0 input contract.
//
// Color math mirrors crates/pegasus-gpu/src/hdr_color.rs & planes_composite.hlsl.

Texture2D<float4> src_world : register(t0);
RWTexture2D<float4> dst_low : register(u0);
SamplerState linear_clamp : register(s0);

cbuffer PreScaleParams : register(b0) {
    uint  src_w;
    uint  src_h;
    uint  dst_w;
    uint  dst_h;
    uint  flags;           // bit 0: FLAG_SRC_PQ
    float paper_white;     // HDR10 paper white in nits (80..400)
    float sdr_white_ratio; // display peak / paper white
    float _pad0;
};

#define FLAG_SRC_PQ 1u

static const float PQ_M1 = 0.1593017578125;
static const float PQ_M2 = 78.84375;
static const float PQ_C1 = 0.8359375;
static const float PQ_C2 = 18.8515625;
static const float PQ_C3 = 18.6875;
static const float PQ_MAX_NITS = 10000.0;
static const float TONEMAP_KNEE = 0.75;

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

float3 decode_sample_linear(float3 raw_rgb, bool is_pq, float inv_pw) {
    if (is_pq) {
        return decode_pq_nits(raw_rgb) * inv_pw;
    }
    return srgb_to_linear(raw_rgb);
}

[numthreads(8, 8, 1)]
void cs_pre_scale(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= dst_w || tid.y >= dst_h) {
        return;
    }

    bool is_pq = (flags & FLAG_SRC_PQ) != 0u;
    float inv_pw = 1.0 / max(paper_white, 1.0);

    float3 lin_avg;
    if (src_w == dst_w && src_h == dst_h) {
        float3 raw = src_world.Load(int3(int(tid.x), int(tid.y), 0)).rgb;
        lin_avg = decode_sample_linear(raw, is_pq, inv_pw);
    } else {
        float2 inv_dst = 1.0 / float2(float(dst_w), float(dst_h));
        float2 uv = (float2(tid.xy) + 0.5) * inv_dst;
        float2 q = 0.25 * inv_dst;

        float3 s0 = src_world.SampleLevel(linear_clamp, uv + float2(-q.x, -q.y), 0.0).rgb;
        float3 s1 = src_world.SampleLevel(linear_clamp, uv + float2( q.x, -q.y), 0.0).rgb;
        float3 s2 = src_world.SampleLevel(linear_clamp, uv + float2(-q.x,  q.y), 0.0).rgb;
        float3 s3 = src_world.SampleLevel(linear_clamp, uv + float2( q.x,  q.y), 0.0).rgb;

        lin_avg = 0.25 * (
            decode_sample_linear(s0, is_pq, inv_pw) +
            decode_sample_linear(s1, is_pq, inv_pw) +
            decode_sample_linear(s2, is_pq, inv_pw) +
            decode_sample_linear(s3, is_pq, inv_pw)
        );
    }

    float3 out_srgb;
    if (is_pq) {
        float3 lin709 = mul(BT2020_TO_REC709, lin_avg);
        out_srgb = linear_to_srgb(tonemap_rgb(lin709, sdr_white_ratio));
    } else {
        out_srgb = linear_to_srgb(lin_avg);
    }

    dst_low[tid.xy] = float4(saturate(out_srgb), 1.0);
}
