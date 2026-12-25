#ifndef PEGASUS_SR_TEMPORAL_RESOLVE_COMMON_HLSLI
#define PEGASUS_SR_TEMPORAL_RESOLVE_COMMON_HLSLI

// Clean-room PegasusVI shared helpers for GI/SR full-resolution temporal
// denoiser compute replacements (dual-heap 1M / 2M via view_heap_layout.hlsli).

#include "view_heap_layout.hlsli"

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint SR_MAX_BYTE = 2147483584u;
static const uint SR_SHIFT_MASK = 2097151u;

uint sr_table_word(uint table_base, uint byte_off)
{
    return table_lists.Load(((table_base + byte_off) >> 5u) << 2u);
}

void sr_resolve_cbv(uint table_base, uint byte_off, out ByteAddressBuffer buf, out uint base)
{
    uint e = sr_table_word(table_base, byte_off);
    bool placed = (e >> 31u) != 0u;
    buf = ResourceDescriptorHeap[min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT)];
    base = placed ? (e << 4u) : 0u;
}

void sr_resolve_raw(uint table_base, uint byte_off, out ByteAddressBuffer buf, out uint base)
{
    uint e = sr_table_word(table_base, byte_off);
    bool placed = (e >> 31u) != 0u;
    if (placed) {
        buf = ResourceDescriptorHeap[min(HEAP_VIEW_SLOT, NULL_SLOT)];
        base = e << 4u;
    } else {
        buf = ResourceDescriptorHeap[min(e, NULL_SLOT)];
        base = view_shifts.Load(min(e, SR_SHIFT_MASK) << 2u);
    }
}

uint sr_ld_u1(ByteAddressBuffer b, uint base, uint off) { return b.Load(min(base + off, SR_MAX_BYTE)); }
uint2 sr_ld_u2(ByteAddressBuffer b, uint base, uint off) { return b.Load2(min(base + off, SR_MAX_BYTE)); }
float sr_ld_f1(ByteAddressBuffer b, uint base, uint off) { return asfloat(sr_ld_u1(b, base, off)); }
float2 sr_ld_f2(ByteAddressBuffer b, uint base, uint off) { return asfloat(sr_ld_u2(b, base, off)); }
float4 sr_ld_f4(ByteAddressBuffer b, uint base, uint off) { return asfloat(b.Load4(min(base + off, SR_MAX_BYTE))); }

Texture2D<float4> sr_tex_f4(uint table_base, uint byte_off)
{
    return ResourceDescriptorHeap[min(sr_table_word(table_base, byte_off), NULL_SLOT)];
}

Texture2D<uint4> sr_tex_u4(uint table_base, uint byte_off)
{
    return ResourceDescriptorHeap[min(sr_table_word(table_base, byte_off), NULL_SLOT)];
}

Buffer<uint> sr_buf_u1(uint table_base, uint byte_off)
{
    return ResourceDescriptorHeap[min(sr_table_word(table_base, byte_off), NULL_SLOT)];
}

RWTexture2D<float4> sr_uav_f4(uint table_base, uint byte_off)
{
    return ResourceDescriptorHeap[min(sr_table_word(table_base, byte_off), NULL_SLOT)];
}

RWByteAddressBuffer sr_uav_raw(uint table_base, uint byte_off)
{
    return ResourceDescriptorHeap[min(sr_table_word(table_base, byte_off), NULL_SLOT)];
}

RWBuffer<uint4> sr_uav_buf_u4(uint table_base, uint byte_off)
{
    return ResourceDescriptorHeap[min(sr_table_word(table_base, byte_off), NULL_SLOT)];
}

float sr_luma(float3 rgb)
{
    return dot(rgb, float3(0.2125f, 0.7154f, 0.0721f));
}

float3 sr_tonemap_karis(float3 rgb, float adapt_l)
{
    float3 c = max(rgb, 0.0f);
    return c * rcp(1.0f + adapt_l * sr_luma(c));
}

float3 sr_inv_tonemap_karis(float3 tm, float adapt_l)
{
    float denom = max(1e-5f, 1.0f - adapt_l * sr_luma(tm));
    return max(tm * rcp(denom), 0.0f);
}

float3 sr_rgb_to_ycocg(float3 rgb)
{
    float y = 0.25f * (rgb.r + rgb.b) + 0.5f * rgb.g;
    float co = 0.5f * (rgb.r - rgb.b);
    float cg = 0.5f * rgb.g - 0.25f * (rgb.r + rgb.b);
    return float3(y, co, cg);
}

float3 sr_ycocg_to_rgb(float3 ycocg)
{
    float t = ycocg.x - ycocg.z;
    float r = t + ycocg.y;
    float g = ycocg.x + ycocg.z;
    float b = t - ycocg.y;
    return max(float3(r, g, b), 0.0f);
}

uint sr_pack_rgb9e5(float3 rgb)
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

float3 sr_reconstruct_view_ray(ByteAddressBuffer view_buf, uint view_base, float2 uv)
{
    float4 r0 = sr_ld_f4(view_buf, view_base, 0x10u);
    float4 r1 = sr_ld_f4(view_buf, view_base, 0x1cu);
    float4 r2 = sr_ld_f4(view_buf, view_base, 0x28u);
    float2 ndc = float2(uv.x * 2.0f - 1.0f, (1.0f - uv.y) * 2.0f - 1.0f);
    return float3(
        r0.x * ndc.x + r0.y * ndc.y + r0.z,
        r1.x * ndc.x + r1.y * ndc.y + r1.z,
        r2.x * ndc.x + r2.y * ndc.y + r2.z);
}

bool sr_reproject_uv(
    ByteAddressBuffer prev_vp_buf,
    uint prev_vp_base,
    float3 world_vec,
    out float2 prev_uv)
{
    float4 c0 = sr_ld_f4(prev_vp_buf, prev_vp_base, 0x1a0u);
    float4 c1 = sr_ld_f4(prev_vp_buf, prev_vp_base, 0x1b0u);
    float4 c2 = sr_ld_f4(prev_vp_buf, prev_vp_base, 0x1c0u);
    float4 c3 = sr_ld_f4(prev_vp_buf, prev_vp_base, 0x1d0u);
    float4 clip = c0 * world_vec.x + c1 * world_vec.y + c2 * world_vec.z + c3;
    float inv_w = rcp(max(abs(clip.w), 1e-6f)) * (clip.w >= 0.0f ? 1.0f : -1.0f);
    float2 ndc = clip.xy * inv_w;
    prev_uv = float2(ndc.x * 0.5f + 0.5f, ndc.y * -0.5f + 0.5f);
    return abs(ndc.x) <= 1.0f && abs(ndc.y) <= 1.0f;
}

float4 sr_depth_bilinear_weights(
    float4 prev_d4,
    float2 fxy,
    float cur_lin_depth,
    float depth_bias)
{
    float inv_d = rcp(max(1e-5f, cur_lin_depth));
    float4 diff = abs(prev_d4) - cur_lin_depth;
    float4 rel = min(abs(diff) * inv_d, abs(diff + depth_bias) * inv_d);
    float4 d_ok = saturate(1.0f - rel * 6.6666665f);
    float2 of = 1.0f - fxy;
    // Gather layout: .x=(0,1), .y=(1,1), .z=(1,0), .w=(0,0)
    float4 bil = float4(of.x * fxy.y, fxy.x * fxy.y, fxy.x * of.y, of.x * of.y);
    float4 w = bil * d_ok;
    float wsum = w.x + w.y + w.z + w.w;
    if (wsum > 0.0f) {
        w *= rcp(wsum);
    }
    return w;
}

#endif
