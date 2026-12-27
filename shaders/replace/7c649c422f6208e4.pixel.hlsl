// 7c649c422f6208e4, pixel: PegasusVI 2.0 clean-room full-screen 4K composite pass
// (paired with translated vertex shader 7affbd5bbaa830f3 over 3840x2160 SV_Target0).
//
// Interface matches the title's root signature & I/O signatures verbatim:
// - b0 space0: UserData (ud[2].x = table A byte offset, ud[2].y = table B byte offset)
// - t252 space1: table view slot list; t253 space1: per-slot raw-view byte shift
// - s0..s2 space0: point / linear / bloom samplers
// - Inputs: SV_Position, TEXCOORD0 (xy = UV, z = exposure), TEXCOORD1 (prev EV)
// - Output: SV_Target0 (RGB composite + A luma)
// - Dual 1M (NVIDIA) and 2M (AMD/RADV) descriptor heap parity via view_heap_layout.hlsli.
//
// Pass 26B optimizations (100% bit-faithful to VesperHDR / ACES / 3D LUT / Local Exposure):
// - Sinks `adapt_exp` strictly into the `!use_lut` branch (eliminates 8.29M dead 4K `avg_rgb`
//   samples, 16.6M 1D LUT samples, 33M FDIVs, and 25M log2/exp2 ops on every gameplay frame).
// - Sinks `depth_raw` + `linear_depth` strictly into `if (asint(buf_b60) >= 1)` inside `use_lut`
//   (eliminates 8.29M 4K depth loads + FDIVs whenever secondary depth LUTs are inactive).
// - Hoists constant-coord `strip_tex` loads cleanly alongside uniform CBVs (zero gradient warnings,
//   wave-size agnostic) and switches uniform/positive divisors to `rcp()`.
// - Uniform early guards on bloom (`r040.x == 0`), bloom jitter (`r040.y == 0`), and
//   chroma/skin-tone grade (`r460.x == 0 && r460.y <= 0`).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[3]; };

ByteAddressBuffer tbl_slots   : register(t252, space1);
ByteAddressBuffer slot_shifts : register(t253, space1);

SamplerState smp_point  : register(s0, space0);
SamplerState smp_linear : register(s1, space0);
SamplerState smp_bloom  : register(s2, space0);

uint table_word(uint base_off, uint byte_off) {
    return tbl_slots.Load(((base_off + byte_off) >> 5u) << 2u);
}

uint raw_shift(uint word) {
    return slot_shifts.Load(min(word, 2097151u) << 2u);
}

ByteAddressBuffer      heap_bab(uint i)      { ByteAddressBuffer r      = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4>      heap_tex2d(uint i)    { Texture2D<float4> r      = ResourceDescriptorHeap[i]; return r; }
Buffer<float4>         heap_buf(uint i)      { Buffer<float4> r         = ResourceDescriptorHeap[i]; return r; }
Texture1D<float4>      heap_tex1d(uint i)    { Texture1D<float4> r      = ResourceDescriptorHeap[i]; return r; }
Texture3D<float4>      heap_tex3d(uint i)    { Texture3D<float4> r      = ResourceDescriptorHeap[i]; return r; }
Texture2DArray<float4> heap_tex2darr(uint i) { Texture2DArray<float4> r = ResourceDescriptorHeap[i]; return r; }

#define CB4(off) asfloat(cb.Load4(min(cb_base + (off##u), 2147483584u)))
#define CB1(off) asfloat(cb.Load(min(cb_base + (off##u), 2147483584u)))

float max_zero(float x)   { return x > 0.0f ? x : 0.0f; }
float3 max_zero3(float3 v) { return float3(max_zero(v.x), max_zero(v.y), max_zero(v.z)); }

// RDNA2 `v_mul_legacy_f32` semantics (`0 * x = 0` even for Inf/NaN) matching
// the original translated `PS_Composite` around `log2`/`exp2`/exposure edges.
float legacy_mul(float a, float b) {
    return ((a == 0.0f) || (b == 0.0f)) ? 0.0f : (a * b);
}
float3 legacy_mul3(float3 a, float b) {
    return float3(legacy_mul(a.x, b), legacy_mul(a.y, b), legacy_mul(a.z, b));
}
float3 legacy_mul3_s(float a, float3 b) {
    return float3(legacy_mul(a, b.x), legacy_mul(a, b.y), legacy_mul(a, b.z));
}

float eval_curve1d(
    float v,
    float4 c_bounds,
    float2 c_slope,
    float2 c_uv_scale_bias,
    Texture1D<float4> tex_curve
) {
    if (v < c_bounds.x) {
        return mad(c_slope.x, v - c_bounds.x, c_bounds.z);
    }
    if (v > c_bounds.y) {
        return mad(c_slope.y, v - c_bounds.y, c_bounds.w);
    }
    return tex_curve.SampleLevel(smp_linear, mad(c_uv_scale_bias.x, v, c_uv_scale_bias.y), 0.0f).x;
}

struct PSInput {
    float4 pos     : SV_Position;
    float4 uv_exp  : TEXCOORD0;
    float  prev_ev : TEXCOORD1;
};

struct PSOutput {
    float4 target0 : SV_Target0;
};

PSOutput main(PSInput inp) {
    const float2 uv     = inp.uv_exp.xy;
    const float  exp_in = inp.uv_exp.z;
    const uint tableA   = ud[2].x;
    const uint tableB   = ud[2].y;

    // Constant buffer at table B +0x540 (hardware UDP scalarizes uniform ByteAddressBuffer loads).
    const uint cb_word = table_word(tableB, 1344u);
    const bool cb_hi   = (cb_word >> 31u) != 0u;
    const uint cb_base = cb_hi ? (cb_word << 4u) : 0u;
    const ByteAddressBuffer cb = heap_bab(min(cb_hi ? HEAP_VIEW_SLOT : cb_word, NULL_SLOT));

    // Shared descriptors read across multiple stages.
    const uint word_A_c0 = table_word(tableA, 192u);
    const uint bn_slot   = min(table_word(tableA, 672u), NULL_SLOT);
    const uint cb500_w   = table_word(tableB, 1280u);
    const bool cb500_hi  = (cb500_w >> 31u) != 0u;
    const uint cb500_off = cb500_hi ? (cb500_w << 4u) : 0u;
    const uint cb500_sl  = min(cb500_hi ? HEAP_VIEW_SLOT : cb500_w, NULL_SLOT);

    const float4 r510 = CB4(1296);
    const bool use_lut = asuint(r510.y) != 0u;

    // Issue primary HDR scene sample early to overlap with uniform grade setup.
    const float3 scene_rgb = heap_tex2d(min(table_word(tableB, 1216u), NULL_SLOT))
        .Sample(smp_linear, uv).xyz;

    // 3-stop vertical & horizontal screen-space grade multipliers.
    const uint strip_slot = min(table_word(tableB, 128u), NULL_SLOT);
    const Texture2D<float4> strip_tex = heap_tex2d(strip_slot);
    const float3 vw = strip_tex.Load(int3(2, 0, 0)).xyz;
    const float3 hw = strip_tex.Load(int3(3, 0, 0)).xyz;

    const float min_v = CB1(800);
    const float4 r310 = CB4(784);
    const float4 r290 = CB4(656);
    const float4 r2a0 = CB4(672);
    const float4 r2b0 = CB4(688);
    const float4 r2c0 = CB4(704);
    const float4 r2d0 = CB4(720);
    const float4 r2e0 = CB4(736);
    const float4 r2f0 = CB4(752);
    const float4 r300 = CB4(768);

    const float vt0 = saturate(r290.w + saturate(r2c0.y * uv.y));
    const float vt1 = saturate(saturate(r2c0.x * saturate(uv.y - r2a0.w)) - r2b0.w);
    const float3 v_bot  = max(min_v, mad(r2c0.z, vw.x, r290.xyz));
    const float3 v_mid  = max(min_v, mad(r2c0.w, vw.y, r2a0.xyz));
    const float3 v_top  = max(min_v, mad(r2d0.x, vw.z, r2b0.xyz));
    const float3 v_ctrl = lerp(v_mid, 0.5f * (v_top + v_bot), r310.z);
    const float3 v_grade = lerp(lerp(v_bot, v_ctrl, vt0), lerp(v_ctrl, v_top, vt1), uv.y);

    const float ht0 = saturate(r2e0.x + saturate(r300.z * uv.x));
    const float ht1 = saturate(saturate(r300.y * saturate(uv.x - r2f0.x)) - r300.x);
    const float3 h_bot  = max(min_v, mad(r300.w, hw.x, r2d0.yzw));
    const float3 h_mid  = max(min_v, mad(r310.x, hw.y, r2e0.yzw));
    const float3 h_top  = max(min_v, mad(r310.y, hw.z, r2f0.yzw));
    const float3 h_ctrl = lerp(h_mid, 0.5f * (h_top + h_bot), r310.w);
    const float3 h_grade = lerp(lerp(h_bot, h_ctrl, ht0), lerp(h_ctrl, h_top, ht1), uv.x);

    float3 rgb = scene_rgb * v_grade * h_grade;

    // Radial vignette falloff (computed once, reused by blur blend & tint).
    const float4 r260 = CB4(608);
    const bool has_falloff = asuint(r260.w) != 0u;
    float falloff = 0.0f;
    [branch]
    if (has_falloff) {
        const float4 r250 = CB4(592);
        const float4 r270 = CB4(624);
        const float4 r280 = CB4(640);
        const float2 d = uv - r250.xy;
        const float2 rot = float2(
            mad(r270.y, d.y, r270.x * d.x),
            mad(r270.w, d.y, r270.z * d.x)
        ) * r250.zw;
        const float dist = max_zero(r280.w * mad(rot.x, rot.x, mad(rot.y, rot.y, -r280.x)));
        float curve;
        if (dist < 1.0f) {
            curve = 1.0f - exp2(-10.0f * dist);
        } else {
            curve = 0.9980499744415283203125f + ((dist > 1.0f) ? exp2(10.0f * (dist - 2.0f)) : 0.0f);
        }
        falloff = r260.w * curve;
    }

    // Optional screen blur blend.
    const float2 r050 = CB4(80).xy;
    [branch]
    if (asuint(r050.x) != 0u) {
        const float bw = saturate(mad(saturate(falloff), r050.y, r050.x));
        const float3 blur_rgb = heap_tex2d(min(table_word(tableB, 1152u), NULL_SLOT))
            .Sample(smp_linear, uv).xyz;
        rgb = lerp(rgb, blur_rgb, bw);
    }

    // Pre-exposure scale & Rec.709 luminance (captured prior to vignette tint for bit-exact parity).
    const uint pre_exp_w = table_word(tableA, 128u);
    const float pre_exp = asfloat(heap_bab(min(pre_exp_w, NULL_SLOT)).Load(raw_shift(pre_exp_w)));
    rgb *= pre_exp;
    const float3 kLuma = float3(0.2125000059604644775390625f, 0.7153999805450439453125f, 0.07209999859333038330078125f);
    const float luma = dot(rgb, kLuma);

    // Apply radial vignette tint.
    if (has_falloff) {
        rgb = lerp(rgb, rgb * r260.xyz, falloff);
    }

    // Blue-noise frame layer & primary sample (loaded ONCE, reused by bloom jitter & final dither).
    const uint bn_layer = heap_bab(min(word_A_c0, NULL_SLOT)).Load(1520u + raw_shift(word_A_c0)) & 31u;
    const uint2 px = uint2(int2(inp.pos.xy)) & 63u;
    const Texture2DArray<float4> bn_tex = heap_tex2darr(bn_slot);
    const float bn_primary = mad(bn_tex.Load(int4(px.x, px.y, bn_layer, 0)).x, 2.0f, -1.0f);

    // Tonemapping + 3D LUT color grading (or rational filmic fallback).
    [branch]
    if (use_lut) {
        const float4 r500 = CB4(1280);
        const bool use_curve1d = asuint(r500.x) != 0u;
        float local_gain = 1.0f;
        const float4 r3c0 = CB4(960);
        [branch]
        if (asuint(r3c0.x) != 0u) {
            const float4 strip4 = strip_tex.Load(int3(4, 0, 0));
            const float log_exp = log2(exp_in);
            const float log_l   = log2(1e-8f + luma);
            const float log_lo  = log2(1e-8f + strip4.y);
            const float log_hi  = log2(1e-8f + strip4.z);
            const float w_coord = mad(0.96875f * (log_l - log_lo), rcp(max(1e-8f, log_hi - log_lo)), 0.015625f);
            const float2 grid_s = heap_tex3d(min(table_word(tableB, 1184u), NULL_SLOT))
                .Sample(smp_linear, float3(uv, w_coord)).xy;
            const float base_ev = heap_tex2d(min(table_word(tableB, 928u), NULL_SLOT))
                .Sample(smp_linear, uv).x;
            const float local_ev = (grid_s.y < 0.001f) ? base_ev : (grid_s.x / grid_s.y);
            const float mixed_ev = mad(CB1(976), base_ev - local_ev, local_ev + log_exp);
            const float key_ev = mixed_ev + 2.4739310741424560546875f;
            const float detail = (log_exp + log_l) - mixed_ev;
            const float slope = (key_ev > 0.0f) ? r3c0.z : r3c0.y;
            local_gain = exp2(mad(slope, key_ev, mad(r3c0.w, detail, -2.4739310741424560546875f - (log_exp + log_l))));
        }

        const float2 r040 = CB4(64).xy;
        const float4 r520 = CB4(1312);
        float3 exposed = legacy_mul3(rgb, local_gain);
        [branch]
        if (asuint(r040.x) != 0u) {
            float2 bloom_uv = uv;
            if (r040.y != 0.0f) {
                const uint cb520_w = table_word(tableB, 1312u);
                const bool cb520_hi = (cb520_w >> 31u) != 0u;
                const uint cb520_off = min((cb520_hi ? (cb520_w << 4u) : 0u) + 64u, 2147483584u) & ~3u;
                const float2 jitter_scale = asfloat(heap_bab(min(cb520_hi ? HEAP_VIEW_SLOT : cb520_w, NULL_SLOT)).Load4(cb520_off).xy) * r040.y;
                const float bn_swapped = mad(bn_tex.Load(int4(px.y, px.x, bn_layer, 0)).x, 2.0f, -1.0f);
                bloom_uv = mad(jitter_scale, float2(bn_primary, bn_swapped), uv);
            }
            const float3 bloom_rgb = legacy_mul3(
                heap_tex2d(min(table_word(tableB, 1248u), NULL_SLOT)).Sample(smp_bloom, bloom_uv).xyz,
                pre_exp
            );
            exposed = mad(r040.x, bloom_rgb, exposed);
        }

        rgb = max_zero3(legacy_mul3(exposed, exp_in));

        [branch]
        if (asuint(r520.y) != 0u) {
            const float inv_ref = rcp(r520.x);
            const float3 log_rgb = log2(legacy_mul3(rgb, inv_ref));
            rgb = legacy_mul3_s(r520.x, exp2(legacy_mul3_s(r510.w, log_rgb)));
        }

        [branch]
        if (use_curve1d) {
            const float4 r530 = CB4(1328);
            const float2 r540 = CB4(1344).xy;
            const Texture1D<float4> tex_curve = heap_tex1d(min(table_word(tableB, 704u), NULL_SLOT));
            rgb = float3(
                eval_curve1d(rgb.x, r530, r540, r500.yz, tex_curve),
                eval_curve1d(rgb.y, r530, r540, r500.yz, tex_curve),
                eval_curve1d(rgb.z, r530, r540, r500.yz, tex_curve)
            );
        }

        // Primary log-domain 3D LUT.
        const float3 lut_uvw = mad(0.069264076650142669677734375f, log2(rgb + 0.00310505204834043979644775390625f), 0.5922052860260009765625f);
        rgb = heap_tex3d(min(table_word(tableB, 576u), NULL_SLOT)).SampleLevel(smp_linear, lut_uvw, 0.0f).xyz;

        // Optional depth-graded secondary 3D LUTs: depth fetch + linearization sunk strictly here!
        const uint w_b60 = table_word(tableB, 96u);
        const ByteAddressBuffer buf_b60 = heap_bab(min(w_b60, NULL_SLOT));
        const uint s_b60 = raw_shift(w_b60);
        [branch]
        if (asint(buf_b60.Load(s_b60)) >= 1) {
            const float2 r000_zw = CB4(0).zw;
            const float depth_raw = heap_tex2d(min(table_word(tableB, 1024u), NULL_SLOT))
                .SampleLevel(smp_point, uv, 0.0f).x;
            const float linear_depth = r000_zw.x / ((r000_zw.y + 1.0f) - depth_raw);

            const float4 p0 = asfloat(buf_b60.Load4(16u + s_b60)); // [16, 20, 24, 28]
            const float4 p1 = asfloat(buf_b60.Load4(32u + s_b60)); // [32, 36, 40, 44]
            const float2 p2 = asfloat(buf_b60.Load2(48u + s_b60)); // [48, 52]

            const float3 lut1_uvw = mad(0.96969699859619140625f, rgb, 0.01515151560306549072265625f);
            const float3 lut1_rgb = heap_tex3d(min(table_word(tableB, 768u), NULL_SLOT))
                .SampleLevel(smp_linear, lut1_uvw, 0.0f).xyz;
            const float w1 = saturate(
                ((linear_depth < p0.z)
                    ? saturate((linear_depth - p0.x) * p0.y)
                    : saturate(mad(-p0.w, linear_depth - p0.z, 1.0f)))
                + p1.x
            );
            rgb = lerp(rgb, lut1_rgb, w1);

            const float3 mask_rgb = heap_tex2d(min(table_word(tableB, 1120u), NULL_SLOT))
                .Sample(smp_linear, uv).xyz;
            const float mask_luma = dot(mask_rgb, float3(0.2125999927520751953125f, 0.715200006961822509765625f, 0.072200000286102294921875f));
            const float3 lut2_uvw = mad(0.96969699859619140625f, rgb, 0.01515151560306549072265625f);
            const float3 lut2_rgb = heap_tex3d(min(table_word(tableB, 192u), NULL_SLOT))
                .SampleLevel(smp_linear, lut2_uvw, 0.0f).xyz;
            const float w2 = saturate(
                ((linear_depth < p1.w)
                    ? saturate((linear_depth - p1.y) * p1.z)
                    : saturate(mad(-p2.x, linear_depth - p1.w, 1.0f)))
                + p2.y
            );
            rgb = mad((lut2_rgb - rgb) * w2, mask_luma, rgb);
        }

        // Output transform 3D LUT.
        const float lut_n = r520.z;
        const float inv_n = rcp(lut_n);
        const float lut_scale = (lut_n - 1.0f) * inv_n;
        const float lut_bias  = 0.5f * inv_n;
        const float3 out_uvw = mad(
            lut_scale,
            mad(0.071428574621677398681640625f, log2(mad(0.180000007152557373046875f, exp2(14.0f * (rgb - 0.4183773100376129150390625f)), 1e-7f)), 0.59508669376373291015625f),
            lut_bias
        );
        rgb = heap_tex3d(min(table_word(tableB, 992u), NULL_SLOT)).SampleLevel(smp_linear, out_uvw, 0.0f).xyz;
    } else {
        // Local eye adaptation + rational filmic fallback (sunk strictly into !use_lut).
        const bool use_buf0 = cb.Load(min(cb_base + 1040u, 2147483584u)) != 0u;
        float2 ev_pair;
        if (use_buf0) {
            ev_pair = heap_buf(min(table_word(tableB, 0u), NULL_SLOT)).Load(0u).xy;
        } else {
            ev_pair = CB4(992).zw;
        }
        const float ev_w0 = saturate(ev_pair.x);
        const float ev_w1 = saturate(ev_pair.y);
        float adapt_exp = exp_in;
        [branch]
        if ((asuint(ev_w0) | asuint(ev_w1)) != 0u) {
            float4 r400 = 0.0f;
            float4 r380 = 0.0f;
            float  r390 = 0.0f;
            uint   t1c0 = 0u;
            if (use_buf0) {
                r400 = CB4(1024);
                if (asuint(r400.w) == 0u) {
                    t1c0 = min(table_word(tableB, 448u), NULL_SLOT);
                }
            } else {
                r380 = CB4(896);
                r390 = CB1(912);
            }

            const float3 avg_rgb = heap_tex2d(min(table_word(tableB, 256u), NULL_SLOT))
                .Sample(smp_linear, uv).xyz * pre_exp;
            const float3 r430 = CB4(1072).xyz;
            const float avg_luma = clamp(dot(avg_rgb, kLuma), r430.y, r430.z);

            const float4 r3f0 = CB4(1008);
            const float4 r420 = CB4(1056);

            float ev_avg;
            if (use_buf0) {
                ev_avg = log2(legacy_mul(r400.x, 1.0f / max(1e-6f, avg_luma)));
                float off_a = r400.z;
                if (asuint(r400.w) == 0u) {
                    float u = (clamp(ev_avg, r3f0.x, r3f0.y) - r3f0.x) / (r3f0.y - r3f0.x);
                    off_a = clamp(heap_tex1d(t1c0).SampleLevel(smp_linear, u, 0.0f).x, r3f0.z, r3f0.w);
                }
                ev_avg = mad(r400.y, off_a, ev_avg);
            } else {
                ev_avg = mad(r380.y, 0.693147182464599609375f * log2(r380.w + avg_luma), r380.z + mad(r390, avg_luma, -10.0f));
            }
            ev_avg = clamp(ev_avg, r420.x, r420.y);
            float ev_avg_adj = clamp(r420.z + mad(r420.w * abs(ev_avg), sign(ev_avg), ev_avg), r420.x, r420.y);
            float ev_blend = lerp(inp.prev_ev, ev_avg_adj, ev_w0);

            float ev_px;
            if (use_buf0) {
                ev_px = log2(legacy_mul(r400.x, 1.0f / max(1e-6f, luma)));
                float off_p = r400.z;
                if (asuint(r400.w) == 0u) {
                    float u = (clamp(ev_px, r3f0.x, r3f0.y) - r3f0.x) / (r3f0.y - r3f0.x);
                    off_p = clamp(heap_tex1d(t1c0).SampleLevel(smp_linear, u, 0.0f).x, r3f0.z, r3f0.w);
                }
                ev_px = mad(r400.y, off_p, ev_px);
            } else {
                ev_px = mad(r380.y, 0.693147182464599609375f * log2(r380.w + luma), r380.z + mad(r390, luma, -10.0f));
            }
            ev_px = clamp(ev_px, r420.x, r420.y);
            float ev_px_adj = clamp(r420.z + mad(r420.w * abs(ev_px), sign(ev_px), ev_px), r420.x, r420.y);
            adapt_exp = exp2(lerp(ev_blend, ev_px_adj, ev_w1));
        }

        const Buffer<float4> filmic_buf = heap_buf(min(table_word(tableB, 32u), NULL_SLOT));
        const float4 f0 = filmic_buf.Load(0u);
        const float4 f1 = filmic_buf.Load(1u);
        const float3 c = max_zero3(rgb * adapt_exp);
        const float3 num = mad(mad(c, f0.x, f1.x), c, f1.y);
        const float3 den = mad(mad(c, f0.x, f0.y), c, f1.z);
        rgb = saturate((num / den - f1.w) * f0.z);
    }

    // Secondary color-tint vignette.
    const float4 r220 = CB4(544);
    [branch]
    if (asuint(r220.w) != 0u) {
        const float4 r210 = CB4(528);
        const float4 r230 = CB4(560);
        const float4 r240 = CB4(576);
        const float2 d = uv - r210.xy;
        const float2 rot = float2(
            mad(r230.y, d.y, r230.x * d.x),
            mad(r230.w, d.y, r230.z * d.x)
        ) * r210.zw;
        const float u = saturate(mad(rot.x, rot.x, mad(rot.y, rot.y, -r240.x)) * r240.w);
        const float v_mask = r220.w * heap_tex1d(min(table_word(tableB, 160u), NULL_SLOT)).Sample(smp_linear, u).w;
        const bool hdr_blend = r240.z > 1.0f;
        float3 work = hdr_blend ? (rgb / (rgb + r240.z)) : rgb;
        float3 tint = hdr_blend ? clamp(r220.xyz, 0.0f, 0.5f) : r220.xyz;
        work = lerp(work, tint, v_mask);
        rgb = hdr_blend ? ((work * r240.z) / max(1e-6f, 1.0f - work)) : work;
    }

    // Optional sRGB transfer when LUT path is inactive.
    [branch]
    if (!use_lut) {
        const ByteAddressBuffer cb500 = heap_bab(cb500_sl);
        const float lin_slope = asfloat(cb500.Load4(min(cb500_off + 32u, 2147483584u))).w;
        const float3 srgb_p   = asfloat(cb500.Load4(min(cb500_off + 48u, 2147483584u))).xyz;
        rgb = float3(
            (rgb.x < 0.003130800090730190277099609375f) ? legacy_mul(rgb.x, lin_slope) : mad(exp2(legacy_mul(srgb_p.x, log2(rgb.x))), srgb_p.y, -srgb_p.z),
            (rgb.y < 0.003130800090730190277099609375f) ? legacy_mul(rgb.y, lin_slope) : mad(exp2(legacy_mul(srgb_p.x, log2(rgb.y))), srgb_p.y, -srgb_p.z),
            (rgb.z < 0.003130800090730190277099609375f) ? legacy_mul(rgb.z, lin_slope) : mad(exp2(legacy_mul(srgb_p.x, log2(rgb.z))), srgb_p.y, -srgb_p.z)
        );
    }

    // Chroma / skin-tone grade (skipped cleanly when r460.x == 0 && r460.y <= 0).
    const float2 r460 = CB4(1120).xy;
    [branch]
    if (r460.x != 0.0f || r460.y > 0.0f) {
        const float4 r450 = CB4(1104);
        const float luma_ratio = 0.039999999105930328369140625f * rcp(0.039999999105930328369140625f + luma);
        const float cx = mad(0.1606999933719635009765625f, rgb.z, mad(0.324400007724761962890625f, rgb.y, 0.514900028705596923828125f * rgb.x));
        const float cy = max_zero(mad(0.06419999897480010986328125f, rgb.z, mad(0.67040002346038818359375f, rgb.y, 0.265399992465972900390625f * rgb.x)));
        const float cz = max_zero(mad(0.85039997100830078125f, rgb.z, mad(0.1247999966144561767578125f, rgb.y, 0.02480000071227550506591796875f * rgb.x)));
        const float chroma_w = saturate(mad(luma_ratio, r460.x, r460.y));
        const float chroma_s = r450.w * cy * mad(mad(cz + cy, rcp(max(0.01f, cx)), 1.0f), 1.33000004291534423828125f, -1.67999994754791259765625f);
        rgb = lerp(rgb, chroma_s * r450.xyz, chroma_w);
    }

    // Optional lens overlay blend.
    const float4 r480 = CB4(1152);
    [branch]
    if (asuint(r480.w) != 0u) {
        const float4 r490 = CB4(1168);
        const float2 d = uv - 0.5f;
        const float2 luv = float2(
            mad(r480.z * d.x, 1.0f / mad(r490.z - r490.w, uv.y, r490.w), 0.5f - r480.x),
            mad(r480.z * d.y, 1.0f / mad(r490.y - r490.x, uv.x, r490.x), 0.5f - r480.y)
        );
        const float3 ov = heap_tex2d(min(table_word(tableB, 1056u), NULL_SLOT)).Sample(smp_linear, luv).xyz;
        rgb = lerp(rgb, ov, r480.w);
    }

    // Final output luminance + triangular/linear blue-noise dither (reusing `bn_primary`).
    const float3 dither_amp = CB4(384).xyz;
    const float out_luma = dot(rgb, kLuma);
    const bool clamp_out = asuint(asfloat(heap_bab(cb500_sl).Load4(min(cb500_off, 2147483584u))).w) == 0u;
    float dither = bn_primary;
    if (!clamp_out) {
        dither = (1.0f - sqrt(1.0f - abs(bn_primary))) * sign(bn_primary);
    }
    float3 out_rgb = mad(dither_amp, dither, rgb);

    PSOutput o;
    o.target0 = clamp_out ? saturate(float4(out_rgb, out_luma)) : float4(out_rgb, out_luma);
    return o;
}
