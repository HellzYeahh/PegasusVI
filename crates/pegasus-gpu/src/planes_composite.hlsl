// PegasusVI two-plane presentation compositor (clean-room HLSL, D3DCompile 5.1 / DXC 6.6).
//
// Draws one guest display plane onto the host swap-chain back buffer. The world
// plane is drawn opaque; the title's UI plane (and any later plane) is premultiplied
// and blended over it (ONE, INV_SRC_ALPHA). Each plane is converted from the color
// space the title declared for it in PresentX into the swap chain's space:
//   MODE_SDR_PASS  : SDR plane -> SDR chain (legacy path, optional EV gain).
//   MODE_PQ_PASS   : BT.2020 PQ plane -> HDR10 chain (optional EV gain in nits).
//   MODE_SDR_TO_PQ : sRGB BT.709 plane -> HDR10 chain at the calibrated UI paper white.
//   MODE_PQ_TO_SDR : BT.2020 PQ plane -> SDR chain (hue-preserving knee tone map).
// The math mirrors crates/pegasus-gpu/src/hdr_color.rs (unit-tested there).

Texture2D<float4> src_plane : register(t0);
SamplerState linear_clamp : register(s0);

cbuffer CompositeParams : register(b0) {
    float exposure_gain;   // linear EV gain (1.0 = neutral; always 1.0 for UI planes)
    float ui_paper_white;  // nits for SDR white inside PQ (80..400)
    uint  mode_bits;       // MODE_* | FLAG_PREMULTIPLIED | FLAG_SRC_LINEAR
    float sdr_white_ratio; // display peak / paper white, for MODE_PQ_TO_SDR
};

#define MODE_SDR_PASS 0u
#define MODE_PQ_PASS 1u
#define MODE_SDR_TO_PQ 2u
#define MODE_PQ_TO_SDR 3u
#define MODE_MASK 15u
#define FLAG_PREMULTIPLIED 16u
#define FLAG_SRC_LINEAR 32u

static const float PQ_M1 = 0.1593017578125;
static const float PQ_M2 = 78.84375;
static const float PQ_C1 = 0.8359375;
static const float PQ_C2 = 18.8515625;
static const float PQ_C3 = 18.6875;
static const float PQ_MAX_NITS = 10000.0;
static const float TONEMAP_KNEE = 0.75;

// ITU-R BT.2087 linear BT.709 -> BT.2020 and its inverse (row-major, mul(M, v)).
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

struct FullscreenVert {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

FullscreenVert vs_fullscreen(uint vid : SV_VertexID) {
    FullscreenVert o;
    o.uv = float2(float(vid & 1u), float(vid >> 1u)) * 2.0;
    o.pos = float4(o.uv.x * 2.0 - 1.0, 1.0 - o.uv.y * 2.0, 0.0, 1.0);
    return o;
}

float3 decode_pq_nits(float3 pq) {
    float3 p = pow(saturate(pq), 1.0 / PQ_M2);
    float3 num = max(p - PQ_C1, 0.0);
    float3 den = max(PQ_C2 - PQ_C3 * p, 1e-6);
    return pow(num / den, 1.0 / PQ_M1) * PQ_MAX_NITS;
}

float3 encode_pq_nits(float3 nits) {
    float3 y = saturate(nits / PQ_MAX_NITS);
    float3 p = pow(y, PQ_M1);
    return pow((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p), PQ_M2);
}

float3 srgb_to_linear(float3 encoded) {
    float3 c = saturate(encoded);
    float3 lo = c / 12.92;
    float3 hi = pow((c + 0.055) / 1.055, 2.4);
    return lerp(hi, lo, step(c, 0.04045));
}

float3 linear_to_srgb(float3 lin) {
    float3 c = saturate(lin);
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(c, 1.0 / 2.4) - 0.055;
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
    rgb = max(rgb, 0.0);
    float peak = max(rgb.r, max(rgb.g, rgb.b));
    if (peak <= TONEMAP_KNEE) {
        return rgb;
    }
    return min(rgb * (tonemap_knee(peak, white) / peak), 1.0);
}

float4 ps_composite(FullscreenVert v) : SV_Target {
    float4 rgba = src_plane.Sample(linear_clamp, v.uv);
    uint mode = mode_bits & MODE_MASK;
    bool premultiplied = (mode_bits & FLAG_PREMULTIPLIED) != 0u;
    bool src_linear = (mode_bits & FLAG_SRC_LINEAR) != 0u;
    // Convert straight (un-premultiplied) color, then premultiply again, so translucent
    // HUD glyph edges keep coverage after the transfer change and additive glow
    // (rgb > 0, a == 0) survives without clipping or vanishing.
    float max_rgb = max(rgba.r, max(rgba.g, rgba.b));
    float coverage = premultiplied ? saturate(max(rgba.a, max_rgb)) : 1.0;
    float3 straight = coverage > 1e-5 ? rgba.rgb / coverage : float3(0.0, 0.0, 0.0);

    if (mode == MODE_SDR_TO_PQ) {
        float3 lin709 = src_linear ? straight : srgb_to_linear(straight);
        float3 lin2020 = mul(REC709_TO_BT2020, lin709 * exposure_gain);
        float3 pq = encode_pq_nits(max(lin2020, 0.0) * ui_paper_white);
        return float4(pq * coverage, rgba.a);
    }
    if (mode == MODE_PQ_TO_SDR) {
        float3 rel2020 = decode_pq_nits(straight) * (exposure_gain / max(ui_paper_white, 1.0));
        float3 lin709 = mul(BT2020_TO_REC709, rel2020);
        float3 sdr = linear_to_srgb(tonemap_rgb(lin709, sdr_white_ratio));
        return float4(sdr * coverage, rgba.a);
    }
    if (mode == MODE_SDR_PASS && src_linear) {
        // Concrete *_SRGB SRVs are linearized by hardware sampling; re-encode to sRGB
        // before writing into the UNORM swap-chain back buffer.
        float3 sdr = linear_to_srgb(straight * exposure_gain);
        return float4(sdr * coverage, rgba.a);
    }
    if (exposure_gain != 1.0) {
        if (mode == MODE_PQ_PASS) {
            rgba.rgb = encode_pq_nits(decode_pq_nits(rgba.rgb) * exposure_gain);
        } else {
            float3 linear_sdr = pow(max(rgba.rgb, 0.0), 2.2) * exposure_gain;
            rgba.rgb = pow(saturate(linear_sdr), 1.0 / 2.2);
        }
    }
    return rgba;
}
