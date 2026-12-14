// Clean-room PegasusVI native Wave32 + SM 6.6 FP16 compute rewrite for
// 34fb51b8a0312e82 (CS_ScreenProbes_TemporalResolve_ReflectiveCaustics).
//
// Dual-heap safe: includes view_heap_layout.hlsli and compiles for both 1M
// (default) and 2M (heap-2097152) descriptor heaps via `-T cs_6_6 -O3
// -enable-16bit-types`.
//
// Engineering improvements over translated RDNA2 DXIL (2,692 ops, 80 dynamic
// legacy_mul guards, 0 FP16):
// - Native [WaveSize(32)] on 8x4 tile (1 wave/group, 0 barriers, 0 LDS).
// - Zero legacy_mul 2-sided NaN/zero select bloat (clean IEEE-754 math).
// - SM 6.6 float16_t packing for octahedral normal decode and normal similarity.
// - Wave-uniform hoisted ByteAddressBuffer / Texture2D handles (eliminating
//   redundant t252/t253 lookups and createHandleFromHeap churn).

#include "view_heap_layout.hlsli"

#ifdef PEGASUS_VAR_LDS_91K
typedef float16_t f16_t;
typedef float16_t2 f16_t2;
typedef float16_t3 f16_t3;
#else
typedef float f16_t;
typedef float2 f16_t2;
typedef float3 f16_t3;
#endif

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };

SamplerState s_point : register(s0, space0);
SamplerState s_linear : register(s1, space0);

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint MAX_BYTE = 2147483584u;

uint table_word(uint table_base, uint byte_off)
{
    return table_lists.Load(((table_base + byte_off) >> 5u) << 2u);
}

void resolve_cbv(uint table_base, uint byte_off, out ByteAddressBuffer buf, out uint base)
{
    uint e = table_word(table_base, byte_off);
    bool placed = (e >> 31u) != 0u;
    buf = ResourceDescriptorHeap[min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT)];
    base = placed ? (e << 4u) : 0u;
}

void resolve_raw(uint table_base, uint byte_off, out ByteAddressBuffer buf, out uint base)
{
    uint e = table_word(table_base, byte_off);
    bool placed = (e >> 31u) != 0u;
    if (placed) {
        buf = ResourceDescriptorHeap[min(HEAP_VIEW_SLOT, NULL_SLOT)];
        base = e << 4u;
    } else {
        buf = ResourceDescriptorHeap[min(e, NULL_SLOT)];
        base = view_shifts.Load(min(e, 2097151u) << 2u);
    }
}

uint ld_u1(ByteAddressBuffer b, uint base, uint off) { return b.Load(min(base + off, MAX_BYTE)); }
uint2 ld_u2(ByteAddressBuffer b, uint base, uint off) { return b.Load2(min(base + off, MAX_BYTE)); }
uint4 ld_u4(ByteAddressBuffer b, uint base, uint off) { return b.Load4(min(base + off, MAX_BYTE)); }
float ld_f1(ByteAddressBuffer b, uint base, uint off) { return asfloat(ld_u1(b, base, off)); }
float2 ld_f2(ByteAddressBuffer b, uint base, uint off) { return asfloat(ld_u2(b, base, off)); }
float4 ld_f4(ByteAddressBuffer b, uint base, uint off) { return asfloat(ld_u4(b, base, off)); }

Texture2D<float4> tex_f4(uint table_base, uint byte_off)
{
    return ResourceDescriptorHeap[min(table_word(table_base, byte_off), NULL_SLOT)];
}

Texture2D<uint4> tex_u4(uint table_base, uint byte_off)
{
    return ResourceDescriptorHeap[min(table_word(table_base, byte_off), NULL_SLOT)];
}

RWTexture2D<float4> uav_f4(uint table_base, uint byte_off)
{
    return ResourceDescriptorHeap[min(table_word(table_base, byte_off), NULL_SLOT)];
}

// Decodes an octahedral [-1, 1]^2 normal to a unit vector (native FP16 on SM 6.6+ var-lds tier).
f16_t3 decode_oct_normal_f16(f16_t2 oct_n)
{
    f16_t z = (f16_t)1.0 - abs(oct_n.x) - abs(oct_n.y);
    f16_t t = saturate(-z);
    f16_t2 xy = oct_n + f16_t2(oct_n.x >= (f16_t)0.0 ? -t : t,
                               oct_n.y >= (f16_t)0.0 ? -t : t);
    f16_t3 n = f16_t3(xy.x, xy.y, z);
    return n * rsqrt(dot(n, n));
}

// Encodes positive HDR linear RGB into shared-exponent RGB9E5 bits (matching RDNA2 packing).
uint pack_rgb9e5(float3 rgb)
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

float karis_luma(float3 rgb)
{
    return dot(rgb, float3(0.2125f, 0.7154f, 0.0721f));
}

struct TapAccum
{
    float weight_sum;
    float history_len_sum;
    float disocc_sum;
    float normal_blend_max;
    float tap_w;
    float tap_rough;
};

void eval_history_tap(
    int2 tap_px,
    int2 max_px,
    float tap_depth,
    float tap_oct_x,
    float tap_oct_y,
    uint tap_flags,
    float bilinear_w,
    float cur_lin_depth,
    float inv_cur_depth,
    float depth_bias,
    float depth_scale,
    float vel_weight,
    float normal_strict,
    float normal_bias,
    uint cur_class,
    f16_t3 cur_n,
    inout TapAccum acc)
{
    acc.tap_w = 0.0f;
    acc.tap_rough = 0.0f;
    if (tap_px.x < 0 || tap_px.y < 0 || tap_px.x >= max_px.x || tap_px.y >= max_px.y || tap_depth == 0.0f) {
        return;
    }

    float diff0 = tap_depth - cur_lin_depth;
    float rel_d = min(abs(diff0) * inv_cur_depth, abs(diff0 + depth_bias) * inv_cur_depth);

    uint prev_class = tap_flags >> 6u;
    uint prev_r_bits = (tap_flags >> 4u) & 3u;
    uint prev_hist_bits = tap_flags & 15u;
    acc.tap_rough = float(prev_r_bits) * (1.0f / 3.0f);

    float reject = (prev_class == cur_class) ? saturate(rel_d * depth_scale) : 1.0f;

    if (normal_strict > 0.0f) {
        f16_t2 prev_oct = f16_t2(tap_oct_x, tap_oct_y) * (f16_t)2.0 - (f16_t)1.0;
        f16_t3 prev_n = decode_oct_normal_f16(prev_oct);
        float ndot = float(dot(prev_n, cur_n));
        float n_factor = 1.0f;
        if ((cur_class - 1u) < 2u) {
            n_factor = max(acc.normal_blend_max, saturate((ndot + (0.01f - normal_bias)) * 100.0f));
        }
        acc.normal_blend_max = n_factor;
        if (ndot < 0.75f) {
            reject = max(reject, 1.0f);
        }
    }

    float w = bilinear_w * (1.0f - reject);
    float d_att = 1.0f - 0.5f * saturate(rel_d * 64.0f) * vel_weight;
    acc.tap_w = w;
    acc.weight_sum += w;
    acc.history_len_sum += w * float(prev_hist_bits);
    acc.disocc_sum += d_att * w;
}

void clear_dead_pixel(
    uint2 pix,
    uint table1,
    ByteAddressBuffer cb_main_buf,
    uint cb_main_base,
    ByteAddressBuffer srv_view_buf,
    uint srv_view_base)
{
    uint pack_flag = ld_u1(cb_main_buf, cb_main_base, 0x2cu);
    float4 z4 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (pack_flag != 0u) {
        uav_f4(table1, 0x2e0u)[pix] = z4;
        uav_f4(table1, 0x280u)[pix] = z4;
    } else {
        uav_f4(table1, 0x2c0u)[pix] = z4;
        uav_f4(table1, 0x2a0u)[pix] = z4;
    }
    float clear_d = ld_f1(srv_view_buf, srv_view_base, 0x38u);
    uav_f4(table1, 0x200u)[pix] = float4(clear_d, clear_d, clear_d, clear_d);
    uav_f4(table1, 0x240u)[pix] = z4;
}

[numthreads(32, 1, 1)]
[WaveSize(32)]
void main(uint3 group_id : SV_GroupID, uint flat_tid : SV_GroupIndex)
{
    uint lane = WaveGetLaneIndex();
    uint local_x = lane & 7u;
    uint local_y = (lane >> 3u) & 3u;
    uint2 pix = uint2((group_id.x << 3u) + local_x, (group_id.y << 2u) + local_y);

    uint table0 = ud[1].x;
    uint table1 = ud[1].y;

    ByteAddressBuffer cb_main_buf;
    uint cb_main_base;
    resolve_cbv(table1, 0x380u, cb_main_buf, cb_main_base);

    float4 dims = ld_f4(cb_main_buf, cb_main_base, 0x10u);
    float2 max_coord = dims.xy - 1.0f;
    if (float(pix.x) > max_coord.x || float(pix.y) > max_coord.y) {
        return;
    }

    ByteAddressBuffer srv_view_buf;
    uint srv_view_base;
    resolve_raw(table1, 0x0u, srv_view_buf, srv_view_base);

    float hw_depth = tex_f4(table0, 0xac0u).Load(int3(pix, 0)).x;
    if (hw_depth == 0.0f) {
        clear_dead_pixel(pix, table1, cb_main_buf, cb_main_base, srv_view_buf, srv_view_base);
        return;
    }

    float2 uv = saturate((float2(pix) + 0.5f) * dims.zw);
    uint2 half_pix = (pix + 1u) >> 1u;

    ByteAddressBuffer cb_global_buf;
    uint cb_global_base;
    resolve_cbv(table0, 0xf60u, cb_global_buf, cb_global_base);
    uint2 tile_flags = ld_u2(cb_global_buf, cb_global_base, 0x9d8u);
    if (tile_flags.x != 0u && tile_flags.y != 0u) {
        if (tex_u4(table0, 0x700u).Load(int3(pix >> 4u, 0)).x != 0u) {
            clear_dead_pixel(pix, table1, cb_main_buf, cb_main_base, srv_view_buf, srv_view_base);
            return;
        }
    }

    // Load G-buffer normal, flags, material, radiance, and camera basis.
    float3 enc_n = tex_f4(table1, 0x40u).Load(int3(pix, 0)).xyz;
    uint mat_word = tex_u4(table1, 0xc0u).Load(int3(pix, 0)).x;
    uint gbuf_flags = tex_u4(table0, 0x740u).Load(int3(pix, 0)).y;
    float3 cur_rad_raw = tex_f4(table1, 0x1e0u).Load(int3(pix, 0)).xyz;

    ByteAddressBuffer srv_exp_buf;
    uint srv_exp_base;
    resolve_raw(table0, 0x2e0u, srv_exp_buf, srv_exp_base);
    float2 exp_pair = ld_f2(srv_exp_buf, srv_exp_base, 0x0u);
    float inv_exp = exp_pair.x;
    float exp_val = exp_pair.y;

    float4 v_row0 = ld_f4(srv_view_buf, srv_view_base, 0x08u);
    float4 v_row1 = ld_f4(srv_view_buf, srv_view_base, 0x18u);
    float4 v_row2 = ld_f4(srv_view_buf, srv_view_base, 0x28u);

    float lin_depth = v_row0.x * rcp((v_row0.y + 1.0f) - hw_depth);
    float2 ndc = float2(uv.x * 2.0f - 1.0f, uv.y * -2.0f + 1.0f);
    float3 view_ray = float3(
        v_row0.z * ndc.x + v_row0.w * ndc.y + v_row1.x,
        v_row1.y * ndc.x + v_row1.z * ndc.y + v_row1.w,
        v_row2.x * ndc.x + v_row2.y * ndc.y + v_row2.z);
    float3 cur_pos = view_ray * lin_depth;

    // Decode 12-bit octahedral normal packed in RGB8.
    uint3 n_u8 = uint3(enc_n * 255.0f);
    uint n_packed = (n_u8.z << 16u) | (n_u8.y << 8u) | n_u8.x;
    f16_t2 cur_oct = f16_t2(
        (f16_t)(float(n_packed & 0xfffu) * asfloat(0x3a000801u) - 1.0f),
        (f16_t)(float((n_packed >> 12u) & 0xfffu) * asfloat(0x3a000801u) - 1.0f));
    f16_t3 cur_n = decode_oct_normal_f16(cur_oct);

    uint rough_3b = (mat_word >> 4u) & 7u;
    float rough_val = float(rough_3b) * (1.0f / 7.0f);
    float spec_weight = float(mat_word & 15u) * (1.0f / 15.0f);
    float is_valid_mat = (((mat_word >> 7u) & 1u) == 1u) ? 0.0f : 1.0f;

    uint g_low2 = gbuf_flags & 3u;
    uint g_low3 = gbuf_flags & 7u;
    uint surf_class = 1u;
    if (g_low2 != 1u) {
        surf_class = 2u;
        if (g_low3 != 2u) {
            bool special = (g_low3 == 3u) || (((gbuf_flags >> 6u) & 1u) == 1u);
            surf_class = special ? 3u : 0u;
        }
    }

    float3 cur_rad = cur_rad_raw * inv_exp;

    // Reproject via motion vectors.
    float2 mv_scale = ld_f2(srv_view_buf, srv_view_base, 0x4cu);
    uint4 cfg_flags = ld_u4(cb_main_buf, cb_main_base, 0x20u);

    ByteAddressBuffer srv_prev_exp_buf;
    uint srv_prev_exp_base;
    resolve_raw(table0, 0x4c0u, srv_prev_exp_buf, srv_prev_exp_base);
    float prev_exp_scale = ld_f1(srv_prev_exp_buf, srv_prev_exp_base, 0x0u);

    float2 mv = tex_f4(table0, 0x820u).SampleLevel(s_point, uv, 0.0f).xy;
    float2 prev_uv = uv + mv * mv_scale;
    float2 prev_px_f = prev_uv * dims.xy - 0.5f;
    float2 gather_uv = (floor(prev_px_f) + 1.0f) * dims.zw;

    float4 tap_w4 = float4(0.0f, 0.0f, 0.0f, 0.0f); // (tap0_w, tap1_z, tap2_x, tap3_y)
    float hist_blend = 0.0f;
    float max_prev_depth = 0.0f;
    float valid_hist_scale = 1.0f;
    int hist_frames = 1;
    float3 resolved_rad = cur_rad;

    if (cfg_flags.x != 0u) {
        float2 prev_ndc = float2(prev_uv.x * 2.0f - 1.0f, prev_uv.y * -2.0f + 1.0f);
        if (abs(prev_ndc.x) < 1.0f && abs(prev_ndc.y) < 1.0f) {
            float4 prev_d4 = tex_f4(table1, 0x20u).GatherRed(s_point, gather_uv);
            Texture2D<float4> prev_n_tex = tex_f4(table1, 0x1c0u);
            float4 prev_nx4 = prev_n_tex.GatherRed(s_point, gather_uv);
            float4 prev_ny4 = prev_n_tex.GatherGreen(s_point, gather_uv);
            uint4 prev_fl4 = asuint(tex_f4(table1, 0x80u).GatherRed(s_point, gather_uv));

            ByteAddressBuffer cb_prev_vp_buf;
            uint cb_prev_vp_base;
            resolve_cbv(table1, 0x360u, cb_prev_vp_buf, cb_prev_vp_base);
            float4 p_r0 = ld_f4(cb_prev_vp_buf, cb_prev_vp_base, 0x1a0u);
            float4 p_r1 = ld_f4(cb_prev_vp_buf, cb_prev_vp_base, 0x1b0u);
            float4 p_r2 = ld_f4(cb_prev_vp_buf, cb_prev_vp_base, 0x1c0u);
            float4 p_r3 = ld_f4(cb_prev_vp_buf, cb_prev_vp_base, 0x1d0u);

            float3 clip = p_r0.xyw * cur_pos.x + p_r1.xyw * cur_pos.y + p_r2.xyw * cur_pos.z + p_r3.xyw;
            float inv_w = rcp(clip.z);
            float2 reproj_uv = float2(clip.x * inv_w * 0.5f + 0.5f, clip.y * inv_w * -0.5f + 0.5f);
            float2 uv_err = prev_uv - reproj_uv;
            float uv_dist = sqrt(dot(uv_err, uv_err));

            float4 abs_d4 = abs(prev_d4);
            max_prev_depth = max(max(abs_d4.w, abs_d4.z), max(abs_d4.x, abs_d4.y));
            float vel_w = saturate(uv_dist * asfloat(0x4479ffffu));
            float depth_scale = (vel_w > 0.5f)
                ? ld_f1(cb_main_buf, cb_main_base, 0x108u)
                : ld_f1(cb_main_buf, cb_main_base, 0x7cu);

            uint4 hist_cfg = ld_u4(cb_main_buf, cb_main_base, 0x84u);
            float normal_strict = asfloat(hist_cfg.z);
            float normal_bias = normal_strict * saturate(uv_dist * 250.0f);
            float depth_bias = ld_f1(cb_main_buf, cb_main_base, 0x10cu);
            float inv_cur_depth = rcp(max(1e-5f, lin_depth));

            int2 base_px = int2(prev_px_f);
            int2 max_px = int2(max_coord);
            float2 fxy = frac(prev_px_f);
            float2 ofxy = 1.0f - fxy;

            TapAccum acc;
            acc.weight_sum = 0.0f;
            acc.history_len_sum = 0.0f;
            acc.disocc_sum = 0.0f;
            acc.normal_blend_max = 0.0f;
            acc.tap_w = 0.0f;
            acc.tap_rough = 0.0f;

            // Tap 0: (px, py) -> .w
            eval_history_tap(base_px, max_px, abs_d4.w, prev_nx4.w, prev_ny4.w, prev_fl4.w,
                ofxy.y * ofxy.x, lin_depth, inv_cur_depth, depth_bias, depth_scale, vel_w,
                normal_strict, normal_bias, surf_class, cur_n, acc);
            float w0 = acc.tap_w;
            float r0 = acc.tap_rough;

            // Tap 1: (px+1, py) -> .z
            eval_history_tap(base_px + int2(1, 0), max_px, abs_d4.z, prev_nx4.z, prev_ny4.z, prev_fl4.z,
                ofxy.y * fxy.x, lin_depth, inv_cur_depth, depth_bias, depth_scale, vel_w,
                normal_strict, normal_bias, surf_class, cur_n, acc);
            float w1 = acc.tap_w;
            float r1 = acc.tap_rough;

            // Tap 2: (px, py+1) -> .x
            eval_history_tap(base_px + int2(0, 1), max_px, abs_d4.x, prev_nx4.x, prev_ny4.x, prev_fl4.x,
                ofxy.x * fxy.y, lin_depth, inv_cur_depth, depth_bias, depth_scale, vel_w,
                normal_strict, normal_bias, surf_class, cur_n, acc);
            float w2 = acc.tap_w;
            float r2 = acc.tap_rough;

            // Tap 3: (px+1, py+1) -> .y
            eval_history_tap(base_px + int2(1, 1), max_px, abs_d4.y, prev_nx4.y, prev_ny4.y, prev_fl4.y,
                fxy.y * fxy.x, lin_depth, inv_cur_depth, depth_bias, depth_scale, vel_w,
                normal_strict, normal_bias, surf_class, cur_n, acc);
            float w3 = acc.tap_w;
            float r3 = acc.tap_rough;

            float no_history = 1.0f;
            int accum_len = 1;
            float disocc = 1.0f;
            if (acc.weight_sum > 0.0f) {
                float inv_wsum = rcp(acc.weight_sum);
                no_history = 0.0f;
                accum_len = int(acc.history_len_sum * inv_wsum + 0.5f) + 1;
                disocc = (acc.disocc_sum * inv_wsum) * acc.normal_blend_max;
                w0 *= inv_wsum;
                w1 *= inv_wsum;
                w2 *= inv_wsum;
                w3 *= inv_wsum;
            }
            tap_w4 = float4(w0, w1, w2, w3);

            // Gather history radiance (RGB) and variance/depth guide.
            Texture2D<float4> prev_rad_tex = tex_f4(table1, 0x120u);
            float4 pr_r = prev_rad_tex.GatherRed(s_linear, gather_uv);
            float4 pr_g = prev_rad_tex.GatherGreen(s_linear, gather_uv);
            float4 pr_b = prev_rad_tex.GatherBlue(s_linear, gather_uv);

            Texture2D<float4> guide_tex = tex_f4(table1, 0xe0u);
            float4 gd_g = guide_tex.GatherGreen(s_linear, uv);
            float4 guide_cfg = ld_f4(cb_main_buf, cb_main_base, 0x200u);
            float2 gf = frac(uv * guide_cfg.xy - 0.5f);
            float2 ogf = 1.0f - gf;

            float inv_d_guide = rcp(max(0.001f, lin_depth));
            float4 g_ok = float4(
                abs(gd_g.x - lin_depth) * inv_d_guide < 0.05f ? 1.0f : 0.0f,
                abs(gd_g.y - lin_depth) * inv_d_guide < 0.05f ? 1.0f : 0.0f,
                abs(gd_g.z - lin_depth) * inv_d_guide < 0.05f ? 1.0f : 0.0f,
                abs(gd_g.w - lin_depth) * inv_d_guide < 0.05f ? 1.0f : 0.0f);
            float4 gw = float4(
                ogf.x * gf.y * g_ok.x,
                gf.x * gf.y * g_ok.y,
                gf.x * ogf.y * g_ok.z,
                ogf.x * ogf.y * g_ok.w);

            float3 hist_rad = float3(
                (w0 > 0.0f ? pr_r.w * w0 : 0.0f) + (w1 > 0.0f ? pr_r.z * w1 : 0.0f)
                + (w2 > 0.0f ? pr_r.x * w2 : 0.0f) + (w3 > 0.0f ? pr_r.y * w3 : 0.0f),
                (w0 > 0.0f ? pr_g.w * w0 : 0.0f) + (w1 > 0.0f ? pr_g.z * w1 : 0.0f)
                + (w2 > 0.0f ? pr_g.x * w2 : 0.0f) + (w3 > 0.0f ? pr_g.y * w3 : 0.0f),
                (w0 > 0.0f ? pr_b.w * w0 : 0.0f) + (w1 > 0.0f ? pr_b.z * w1 : 0.0f)
                + (w2 > 0.0f ? pr_b.x * w2 : 0.0f) + (w3 > 0.0f ? pr_b.y * w3 : 0.0f))
                * prev_exp_scale;

            float guide_factor = 1.0f;
            float gw_sum = gw.x + gw.y + gw.z + gw.w;
            if (gw_sum > 0.0f) {
                float4 gd_r = guide_tex.GatherRed(s_linear, uv);
                guide_factor = dot(gd_r, gw) * rcp(gw_sum);
            }

            float2 r_bounds = ld_f2(cb_main_buf, cb_main_base, 0xb8u);
            float r_blend_enable = ld_f1(cb_main_buf, cb_main_base, 0xdcu);
            float avg_prev_r = r0 * w0 + r1 * w1 + r2 * w2 + r3 * w3;
            float g2 = saturate(guide_factor);
            float g4 = (g2 * g2) * (g2 * g2);
            float r_span_rcp = rcp(r_bounds.x - r_bounds.y);
            if (isinf(r_span_rcp)) {
                r_span_rcp = asfloat(asuint(r_span_rcp) & 0x7fffffffu);
            }
            float r_ramp = saturate((abs(rough_val - avg_prev_r) - r_bounds.y) * r_span_rcp);
            float r_scale = guide_cfg.z * (rough_val - 1.0f) + 1.0f;

            bool use_r_mod = (no_history < 0.5f)
                && (r_blend_enable > 0.0f)
                && ((gbuf_flags & 23u) != 3u)
                && (g_low3 != 5u)
                && (is_valid_mat > 0.0f);
            float eff_disocc = use_r_mod ? (g4 * disocc * r_ramp * r_scale) : disocc;

            if (g_low2 == 1u || g_low3 == 2u) {
                float2 spec_ovr = ld_f2(cb_main_buf, cb_main_base, 0x190u);
                if (spec_ovr.x > 0.0f) {
                    spec_weight = lerp(spec_weight, 1.0f, spec_ovr.y);
                }
            }

            float hist_mult = ld_f1(cb_main_buf, cb_main_base, 0x1e8u);
            valid_hist_scale = hist_mult * spec_weight;
            int clamped_len = 1;
            if (no_history < 0.5f) {
                int dyn_cap = int(max(1.0f, eff_disocc * 16.0f * spec_weight * hist_mult));
                clamped_len = min(dyn_cap, accum_len);
            }
            hist_frames = clamped_len;
            int max_len = int(use_r_mod ? hist_cfg.y : hist_cfg.x);
            int final_len = min(max_len, clamped_len);
            hist_blend = 1.0f - rcp(float(final_len));

            // Perceptual sqrt-space blend for HDR values > 1.0.
            float3 h_tm = float3(
                hist_rad.x > 1.0f ? sqrt(hist_rad.x) : hist_rad.x,
                hist_rad.y > 1.0f ? sqrt(hist_rad.y) : hist_rad.y,
                hist_rad.z > 1.0f ? sqrt(hist_rad.z) : hist_rad.z);
            float3 c_tm = float3(
                cur_rad.x > 1.0f ? sqrt(cur_rad.x) : cur_rad.x,
                cur_rad.y > 1.0f ? sqrt(cur_rad.y) : cur_rad.y,
                cur_rad.z > 1.0f ? sqrt(cur_rad.z) : cur_rad.z);
            float3 m_tm = c_tm + (h_tm - c_tm) * hist_blend;
            resolved_rad = float3(
                m_tm.x > 1.0f ? m_tm.x * m_tm.x : m_tm.x,
                m_tm.y > 1.0f ? m_tm.y * m_tm.y : m_tm.y,
                m_tm.z > 1.0f ? m_tm.z * m_tm.z : m_tm.z);
        }
    }

    // Store primary temporally resolved diffuse/specular GI radiance.
    float3 out_rad = resolved_rad * exp_val;
    uint mask_u = tex_u4(table1, 0x100u).Load(int3(pix, 0)).y;
    bool has_spec_gi = ((mask_u >> 2u) & 1u) != 0u;
    if (cfg_flags.w != 0u) {
        uint pk = pack_rgb9e5(out_rad);
        float pf = asfloat(pk);
        uav_f4(table1, 0x2e0u)[pix] = float4(pf, pf, pf, pf);
    } else {
        uav_f4(table1, 0x2c0u)[pix] = float4(out_rad, 0.0f);
    }

    // Compute motion-disocclusion factor (zero when max_prev_depth == 0, matching RDNA2 -0.0 * Inf = 0).
    float motion_trust = 0.0f;
    if (max_prev_depth > 0.0f) {
        float4 p_basis0 = ld_f4(cb_main_buf, cb_main_base, 0x150u);
        float4 p_basis1 = ld_f4(cb_main_buf, cb_main_base, 0x160u);
        float4 p_basis2 = ld_f4(cb_main_buf, cb_main_base, 0x170u);
        float2 prev_ndc2 = float2(prev_uv.x * 2.0f - 1.0f, prev_uv.y * -2.0f + 1.0f);
        float3 prev_ray = float3(
            p_basis1.x * prev_ndc2.x + p_basis1.y * prev_ndc2.y + p_basis1.z,
            p_basis0.x * prev_ndc2.x + p_basis0.y * prev_ndc2.y + p_basis0.z,
            p_basis2.x * prev_ndc2.x + p_basis2.y * prev_ndc2.y + p_basis2.z);
        float3 cur_dir = cur_pos * rsqrt(dot(cur_pos, cur_pos));
        float3 prev_dir = prev_ray * rsqrt(dot(prev_ray, prev_ray));
        // Note: RDNA2 scales prev_ray by -max_prev_depth and negates the dot product,
        // yielding +dot((cur_dir.y, cur_dir.x, cur_dir.z), prev_dir).
        float ray_dot = cur_dir.y * prev_dir.x + cur_dir.x * prev_dir.y + cur_dir.z * prev_dir.z;
        motion_trust = saturate((ray_dot + asfloat(0xbf7eb852u)) * asfloat(0x4348000du));
    }

    // Re-encode octahedral normal into [0, 1]^2 and write history metadata.
    float3 cur_n_f = float3(cur_n);
    float inv_l1 = rcp(abs(cur_n_f.x) + abs(cur_n_f.y) + abs(cur_n_f.z));
    float2 oct_xy = cur_n_f.xy * inv_l1;
    float neg_z = saturate(-cur_n_f.z * inv_l1);
    float2 enc_oct = float2(
        oct_xy.x + (oct_xy.x >= 0.0f ? neg_z : -neg_z),
        oct_xy.y + (oct_xy.y >= 0.0f ? neg_z : -neg_z)) * 0.5f + 0.5f;

    float signed_depth = (has_spec_gi ? -1.0f : 1.0f) * lin_depth;
    uint packed_flags = (surf_class << 6u) | (uint(float(rough_3b) * asfloat(0x3edb6db8u)) << 4u)
        | uint(min(15, hist_frames));
    float packed_flags_f = asfloat(packed_flags);

    uav_f4(table1, 0x200u)[pix] = float4(signed_depth, signed_depth, signed_depth, signed_depth);
    uav_f4(table1, 0x240u)[pix] = float4(enc_oct.x, enc_oct.y, 0.0f, 0.0f);
    uav_f4(table1, 0x220u)[pix] = float4(packed_flags_f, packed_flags_f, packed_flags_f, packed_flags_f);

    ByteAddressBuffer cb_rt_buf;
    uint cb_rt_base;
    resolve_cbv(table0, 0xf00u, cb_rt_buf, cb_rt_base);
    Texture2D<float4> adapt_tex = tex_f4(table0, 0xa00u);
    uint pack_rt_flag = ld_u1(cb_rt_buf, cb_rt_base, 0x2a0u);

    // Secondary channel: specular GI temporal resolve (when bit 2 of mask_u is set).
    if (has_spec_gi) {
        float3 spec_cur = tex_f4(table1, 0x160u).Load(int3(pix, 0)).xyz * inv_exp;
        float adapt_l = adapt_tex.Load(int3(0, 0, 0)).x * ld_f1(cb_rt_buf, cb_rt_base, 0x90u);
        float3 spec_tm = spec_cur * rcp(1.0f + adapt_l * karis_luma(spec_cur));

        if (hist_blend > 0.0f) {
            Texture2D<float4> prev_spec_tex = tex_f4(table1, 0xa0u);
            float4 sr = prev_spec_tex.GatherRed(s_linear, gather_uv);
            float4 sg = prev_spec_tex.GatherGreen(s_linear, gather_uv);
            float4 sb = prev_spec_tex.GatherBlue(s_linear, gather_uv);
            float3 spec_hist = float3(
                (tap_w4.x > 0.0f ? sr.w * tap_w4.x : 0.0f) + (tap_w4.y > 0.0f ? sr.z * tap_w4.y : 0.0f)
                + (tap_w4.z > 0.0f ? sr.x * tap_w4.z : 0.0f) + (tap_w4.w > 0.0f ? sr.y * tap_w4.w : 0.0f),
                (tap_w4.x > 0.0f ? sg.w * tap_w4.x : 0.0f) + (tap_w4.y > 0.0f ? sg.z * tap_w4.y : 0.0f)
                + (tap_w4.z > 0.0f ? sg.x * tap_w4.z : 0.0f) + (tap_w4.w > 0.0f ? sg.y * tap_w4.w : 0.0f),
                (tap_w4.x > 0.0f ? sb.w * tap_w4.x : 0.0f) + (tap_w4.y > 0.0f ? sb.z * tap_w4.y : 0.0f)
                + (tap_w4.z > 0.0f ? sb.x * tap_w4.z : 0.0f) + (tap_w4.w > 0.0f ? sb.y * tap_w4.w : 0.0f))
                * prev_exp_scale;
            float3 sh_tm = spec_hist * rcp(1.0f + adapt_l * karis_luma(spec_hist));
            float spec_alpha = hist_blend * valid_hist_scale * motion_trust;
            spec_tm += (sh_tm - spec_tm) * spec_alpha;
        }
        float3 spec_out = spec_tm * rcp(max(1e-6f, 1.0f - adapt_l * karis_luma(spec_tm))) * exp_val;
        if (pack_rt_flag != 0u) {
            uint pk = pack_rgb9e5(spec_out);
            float pf = asfloat(pk);
            uav_f4(table1, 0x260u)[pix] = float4(pf, pf, pf, pf);
        } else {
            uav_f4(table1, 0x320u)[pix] = float4(spec_out, 0.0f);
        }
        uav_f4(table1, 0x300u)[pix] = float4(spec_out, 0.0f);
    }

    // Tertiary channel: reflective caustics temporal resolve (bit 3 of mask_u).
    if ((mask_u & 8u) == 0u) {
        if (pack_rt_flag != 0u) {
            uint pk0 = pack_rgb9e5(float3(0.0f, 0.0f, 0.0f));
            float pf0 = asfloat(pk0);
            uav_f4(table1, 0x280u)[pix] = float4(pf0, pf0, pf0, pf0);
        } else {
            uav_f4(table1, 0x2a0u)[pix] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        float3 caust_cur = tex_f4(table1, 0x60u).Load(int3(pix, 0)).xyz * inv_exp;
        if (hist_blend > 0.0f) {
            Texture2D<float4> prev_caust_tex = tex_f4(table1, 0x1a0u);
            float4 cg = prev_caust_tex.GatherGreen(s_linear, gather_uv);
            float4 cr = prev_caust_tex.GatherRed(s_linear, gather_uv);
            float4 cb = prev_caust_tex.GatherBlue(s_linear, gather_uv);
            float adapt_l = adapt_tex.Load(int3(0, 0, 0)).x * ld_f1(cb_rt_buf, cb_rt_base, 0x90u);

            float4 valid_c = float4(
                (cr.w + cg.w + cb.w) > 0.0f ? tap_w4.x : 0.0f,
                (cr.z + cg.z + cb.z) > 0.0f ? tap_w4.y : 0.0f,
                (cr.x + cg.x + cb.x) > 0.0f ? tap_w4.z : 0.0f,
                (cr.y + cg.y + cb.y) > 0.0f ? tap_w4.w : 0.0f);
            float vc_sum = valid_c.x + valid_c.y + valid_c.z + valid_c.w;
            float3 caust_hist = float3(0.0f, 0.0f, 0.0f);
            if (vc_sum > 0.0f) {
                caust_hist = float3(
                    (valid_c.x > 0.0f ? cr.w * valid_c.x : 0.0f) + (valid_c.y > 0.0f ? cr.z * valid_c.y : 0.0f)
                    + (valid_c.z > 0.0f ? cr.x * valid_c.z : 0.0f) + (valid_c.w > 0.0f ? cr.y * valid_c.w : 0.0f),
                    (valid_c.x > 0.0f ? cg.w * valid_c.x : 0.0f) + (valid_c.y > 0.0f ? cg.z * valid_c.y : 0.0f)
                    + (valid_c.z > 0.0f ? cg.x * valid_c.z : 0.0f) + (valid_c.w > 0.0f ? cg.y * valid_c.w : 0.0f),
                    (valid_c.x > 0.0f ? cb.w * valid_c.x : 0.0f) + (valid_c.y > 0.0f ? cb.z * valid_c.y : 0.0f)
                    + (valid_c.z > 0.0f ? cb.x * valid_c.z : 0.0f) + (valid_c.w > 0.0f ? cb.y * valid_c.w : 0.0f))
                    * rcp(vc_sum);
            }

            float3 cc_tm = caust_cur * rcp(1.0f + adapt_l * karis_luma(caust_cur));
            if (caust_hist.x > 0.0f || caust_hist.y > 0.0f || caust_hist.z > 0.0f) {
                float3 ch_scaled = caust_hist * prev_exp_scale;
                float3 ch_tm = ch_scaled * rcp(1.0f + adapt_l * karis_luma(ch_scaled));
                float c_alpha = hist_blend * valid_hist_scale * motion_trust;
                cc_tm += (ch_tm - cc_tm) * c_alpha;
            }
            caust_cur = cc_tm * rcp(max(1e-6f, 1.0f - adapt_l * karis_luma(cc_tm)));
        }
        float3 caust_out = caust_cur * exp_val;
        if (pack_rt_flag != 0u) {
            uint pk = pack_rgb9e5(caust_out);
            float pf = asfloat(pk);
            uav_f4(table1, 0x280u)[pix] = float4(pf, pf, pf, pf);
        } else {
            uav_f4(table1, 0x2a0u)[pix] = float4(caust_out, 0.0f);
        }
    }

    // Half-resolution packed 5-5-6 GI mask temporal blend on even (x, y) pixels.
    if (((pix.x | pix.y) & 1u) == 0u) {
        uint2 hp = pix >> 1u;
        uint cur_pk = tex_u4(table1, 0x180u).Load(int3(hp, 0)).x;
        float3 cur_m = float3(
            saturate(float(cur_pk & 63u) * (1.0f / 63.0f)),
            saturate(float((cur_pk >> 6u) & 31u) * (1.0f / 31.0f)),
            saturate(float((cur_pk >> 11u) & 31u) * (1.0f / 31.0f)));
        if (all(prev_uv == saturate(prev_uv))) {
            uint2 prev_hp = uint2(round(0.5f * prev_px_f));
            uint prev_pk = tex_u4(table1, 0x140u).Load(int3(prev_hp, 0)).x;
            float3 prev_m = float3(
                saturate(float(prev_pk & 63u) * (1.0f / 63.0f)),
                saturate(float((prev_pk >> 6u) & 31u) * (1.0f / 31.0f)),
                saturate(float((prev_pk >> 11u) & 31u) * (1.0f / 31.0f)));
            cur_m += (prev_m - cur_m) * hist_blend;
        }
        uint out_pk = uint(saturate(cur_m.x) * 63.0f)
            | (uint(saturate(cur_m.y) * 31.0f) << 6u)
            | (uint(saturate(cur_m.z) * 31.0f) << 11u);
        float out_pk_f = asfloat(out_pk);
        uav_f4(table1, 0x340u)[half_pix] = float4(out_pk_f, out_pk_f, out_pk_f, out_pk_f);
    }
}
