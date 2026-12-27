// 2620618869072a85, compute: CS_RTConstantCostShadowsTileClassificationNormalCones (Xbox Series 1.0.2.1).
// Clean-room Pass 24A HLSL 6.6 replacement:
// - Eliminates all 16 console Wave64 waterfall loops (6x v_movreld_b32 + 2x v_movrels_b32 local array
//   switches, 3x descriptor-bit GetDimensions waterfalls, and 5x bindless gobo sampling waterfalls).
// - Replaces the 2x 16-way fp16 VGPR-packing switches (v23..v30) with clean local uint weights_f16[16].
// - Collapses all 7 console Wave64 mbcnt/ff1/bcnt1/readfirstlane append sequences into portable
//   WaveActiveCountBits + WavePrefixCountBits + WaveIsFirstLane InterlockedAdd + vectorized Store4/Store2.
// - Folds 4x branched RWTexture2D bit-16 RMW pairs into 4 branchless RMW updates and elides the dead
//   0x0c58..0x0c68 empty loop.
// - Dual-heap (1M / 2M) via view_heap_layout.hlsli; portable Wave32/Wave64 (zero [WaveSize] lock).
// - Preserves PEGASUS_FG_RT_LIGHTS=1 compatibility (ephemeral RT-lights compiles from raw console_code()).
//
// Interface: b0 space0 (8 dwords: ud[1].x=tbl0, ud[1].y=tbl1), t252/t253 space1, static sampler s0 space0.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; }

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

SamplerState samp_0 : register(s0, space0); // 00000092 00c00000 14500000 00000000 (linear/point clamp)

static const uint MAX_BYTE = 2147483584u;

uint list_word(uint base, uint off) { return table_lists.Load(((base + off) >> 5u) << 2u); }
uint view_shift(uint e) { return view_shifts.Load(min(e, 2097151u) << 2u); }

uint2 cbv_base(uint e)
{
    bool placed = (e >> 31u) != 0u;
    return uint2(min(select(placed, HEAP_VIEW_SLOT, e), NULL_SLOT), select(placed, e << 4u, 0u));
}

ByteAddressBuffer   heap_bab(uint s)   { ByteAddressBuffer   r = ResourceDescriptorHeap[s]; return r; }
RWByteAddressBuffer heap_rwbab(uint s) { RWByteAddressBuffer r = ResourceDescriptorHeap[s]; return r; }
Texture2D<float4>   heap_tex2d(uint s) { Texture2D<float4>   r = ResourceDescriptorHeap[s]; return r; }
Texture2D<uint4>    heap_utex2d(uint s){ Texture2D<uint4>    r = ResourceDescriptorHeap[s]; return r; }
Texture3D<uint4>    heap_utex3d(uint s){ Texture3D<uint4>    r = ResourceDescriptorHeap[s]; return r; }
RWTexture2D<float4> heap_rwtex2d(uint s){ RWTexture2D<float4> r = ResourceDescriptorHeap[s]; return r; }

uint  cbv_load1(uint2 b, uint off) { return heap_bab(b.x).Load (min(b.y + off, MAX_BYTE)); }
uint2 cbv_load2(uint2 b, uint off) { return heap_bab(b.x).Load2(min(b.y + off, MAX_BYTE)); }
uint4 cbv_load4(uint2 b, uint off) { return heap_bab(b.x).Load4(min(b.y + off, MAX_BYTE)); }

uint raw_byte_off(uint sh, uint off)
{
    uint x = off + sh;
    return min(select(x < sh, off, x), MAX_BYTE);
}

uint  raw_load1(uint s, uint sh, uint off) { return heap_bab(s).Load (raw_byte_off(sh, off)); }
uint2 raw_load2(uint s, uint sh, uint off) { return heap_bab(s).Load2(raw_byte_off(sh, off)); }
uint3 raw_load3(uint s, uint sh, uint off) { return heap_bab(s).Load3(raw_byte_off(sh, off)); }
uint4 raw_load4(uint s, uint sh, uint off) { return heap_bab(s).Load4(raw_byte_off(sh, off)); }

float fadd(float a, float b) { precise float r = a + b; return r; }
float fsub(float a, float b) { precise float r = a - b; return r; }
float fmul(float a, float b) { precise float r = a * b; return r; }
float fmad(float a, float b, float c) { precise float r = mad(a, b, c); return r; }
float mul_legacy(float a, float b) { precise float p = a * b; return select(or(a == 0.0f, b == 0.0f), 0.0f, p); }
float vmax(float a, float b)
{
    precise float r = max(a, b);
    uint ia = asuint(a), ib = asuint(b);
    return select(((ia | ib) & 0x7fffffffu) == 0u, asfloat(ia & ib), r);
}
float vmin(float a, float b)
{
    precise float r = min(a, b);
    uint ia = asuint(a), ib = asuint(b);
    return select(((ia | ib) & 0x7fffffffu) == 0u, asfloat(ia | ib), r);
}
float med3_f32(float a, float b, float c)
{
    precise float lo = vmin(a, b);
    precise float hi = vmax(a, b);
    precise float med = vmax(lo, vmin(hi, c));
    precise float least = vmin(lo, c);
    return select(or(or(isnan(a), isnan(b)), isnan(c)), least, med);
}
float rcp_(float a)  { precise float r = 1.0f / a; return r; }
float rsq_(float a)  { precise float r = rsqrt(a); return r; }
float sqrt_(float a) { precise float r = sqrt(a);  return r; }
float log2_(float a) { precise float r = log2(a);  return r; }
float cos_turns(float x)
{
    precise float rx = x - round(x);
    precise float part = select(x == 0.0f, x, rx);
    precise float r = cos(part * 6.28318548f);
    return select(abs(part) == 0.25f, 0.0f, r);
}

// Exact polynomial acos approximation matching 0x11b8..0x1264 / 0x1b84..0x1bc8 / 0x1c58..0x1ca4.
float acos_approx(float x)
{
    float ax = abs(x);
    float s = sqrt_(fsub(1.0f, ax));
    float p = fmad(asfloat(0xbc996e30u), ax, asfloat(0x3d981627u));
    p = fmad(ax, p, asfloat(0xbe593484u));
    p = fmad(ax, p, asfloat(0x3fc90da4u));
    float pos_r = fmul(s, p);
    float neg_r = fmad(-s, p, asfloat(0x40490fdbu));
    return select(0.0f <= x, pos_r, neg_r);
}

// Exact non-negative-input acos approximation matching 0x121c..0x1260 / 0x1b84..0x1bc8 / 0x1bf8..0x1c3c.
float acos_nonneg(float x)
{
    float s = sqrt_(fsub(1.0f, x));
    float p = fmad(asfloat(0xbc996e30u), x, asfloat(0x3d981627u));
    p = fmad(x, p, asfloat(0xbe593484u));
    p = fmad(x, p, asfloat(0x3fc90da4u));
    float pos_r = fmul(s, p);
    float neg_r = fmad(-s, p, asfloat(0x40490fdbu));
    return select(0.0f <= x, pos_r, neg_r);
}

// Exact signed-int division by 8 truncating toward zero (matches ashr(31)+lshr(29)+add+ashr(3)).
int sdiv8_trunc(int x)
{
    uint bias = uint(x >> 31) >> 29u;
    return int(uint(x) + bias) >> 3;
}

// Evaluate one of the 4 temporal-history sample corners (0x1d6c..0x2178).
void eval_history_corner(
    Texture2D<float4> tex_motion,
    Texture2D<uint4>  tex_hist,
    uint2 coord,
    float2 bias_xy,
    float2 dim_xy,
    float2 rcp_dim_xy,
    uint2 x_bounds,
    int2  hist_off,
    out int  out_miss,
    out uint out_full)
{
    out_miss = 0;
    out_full = 0u;
    float2 mv = tex_motion.Load(int3(int(coord.x), int(coord.y), 0)).xy;
    float px_f = fmad(dim_xy.x, mul_legacy(rcp_dim_xy.x, fadd(mv.x, bias_xy.x)), -0.5f);
    uint px = uint(px_f);
    if (and(px >= x_bounds.x, px <= x_bounds.y)) {
        float ny = mul_legacy(rcp_dim_xy.y, fadd(mv.y, bias_xy.y));
        if (and(ny >= 0.0f, ny < 1.0f)) {
            uint py = uint(fmad(dim_xy.y, ny, -0.5f));
            int hx = sdiv8_trunc(int(px + uint(hist_off.x)));
            int hy = sdiv8_trunc(int(py + uint(hist_off.y)));
            uint hv = tex_hist.Load(int3(hx, hy, 0)).x;
            out_miss = (hv == 0u) ? -1 : 0;
            out_full = (hv == 0xffu) ? 1u : 0u;
        }
    }
}

void rmw_flag_bit16(RWTexture2D<float4> rw, uint2 coord, bool set_bit)
{
    uint cur = asuint(rw[coord].x);
    uint nxt = select(set_bit, cur | 16u, cur & 0xffffffefu);
    float fv = asfloat(nxt);
    rw[coord] = float4(fv, fv, fv, fv);
}

void append_tile_4(
    uint cnt_slot, uint cnt_sh, uint cnt_idx,
    uint dst_slot, uint dst_sh,
    uint4 vals)
{
    uint wave_n = WaveActiveCountBits(true) << 2u;
    uint base = 0u;
    if (WaveIsFirstLane()) {
        heap_rwbab(cnt_slot).InterlockedAdd(raw_byte_off(cnt_sh, cnt_idx << 2u), wave_n, base);
    }
    uint idx = (WavePrefixCountBits(true) << 2u) + WaveReadLaneFirst(base);
    heap_rwbab(dst_slot).Store4(raw_byte_off(dst_sh, idx << 2u), vals);
}

void append_tile_2(
    uint cnt_slot, uint cnt_sh, uint cnt_idx,
    uint dst_slot, uint dst_sh,
    uint2 vals)
{
    uint wave_n = WaveActiveCountBits(true) << 1u;
    uint base = 0u;
    if (WaveIsFirstLane()) {
        heap_rwbab(cnt_slot).InterlockedAdd(raw_byte_off(cnt_sh, cnt_idx << 2u), wave_n, base);
    }
    uint idx = (WavePrefixCountBits(true) << 1u) + WaveReadLaneFirst(base);
    heap_rwbab(dst_slot).Store2(raw_byte_off(dst_sh, idx << 2u), vals);
}

void append_tile_1(
    uint cnt_slot, uint cnt_sh, uint cnt_idx,
    uint dst_slot, uint dst_sh,
    uint val)
{
    uint wave_n = WaveActiveCountBits(true);
    uint base = 0u;
    if (WaveIsFirstLane()) {
        heap_rwbab(cnt_slot).InterlockedAdd(raw_byte_off(cnt_sh, cnt_idx << 2u), wave_n, base);
    }
    uint idx = WavePrefixCountBits(true) + WaveReadLaneFirst(base);
    heap_rwbab(dst_slot).Store(raw_byte_off(dst_sh, idx << 2u), val);
}

[numthreads(64, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint t0 = ud[1].x;
    uint t1 = ud[1].y;

    uint tx = (group_id.x << 3u) + (gi & 7u);
    uint ty = (group_id.y << 3u) + ((gi >> 3u) & 7u);
    uint x0 = tx << 1u;
    uint y0 = ty << 1u;
    uint x1 = x0 | 1u;
    uint y1 = y0 | 1u;

    // ---- 0x0028..0x05ec: 3D light-grid 2x2 union across 12 slices ----
    uint s_t1_1c0 = min(list_word(t1, 0x1c0u), NULL_SLOT);
    Texture3D<uint4> grid_3d = heap_utex3d(s_t1_1c0);

    uint h00 = grid_3d.Load(int4(int(x0), int(y0), 0, 0)).x;
    uint h10 = grid_3d.Load(int4(int(x1), int(y0), 0, 0)).x;
    uint h01 = grid_3d.Load(int4(int(x0), int(y1), 0, 0)).x;
    uint h11 = grid_3d.Load(int4(int(x1), int(y1), 0, 0)).x;

    bool v00 = (h00 != 0xffffffffu);
    bool v10 = (h10 != 0xffffffffu);
    bool v01 = (h01 != 0xffffffffu);
    bool v11 = (h11 != 0xffffffffu);

    uint light_masks[12];
    [loop]
    for (uint z = 0u; z < 12u; ++z) {
        int zi = int(z + 1u);
        uint m00 = v00 ? grid_3d.Load(int4(int(x0), int(y0), zi, 0)).x : 0u;
        uint m10 = v10 ? grid_3d.Load(int4(int(x1), int(y0), zi, 0)).x : 0u;
        uint m01 = v01 ? grid_3d.Load(int4(int(x0), int(y1), zi, 0)).x : 0u;
        uint m11 = v11 ? grid_3d.Load(int4(int(x1), int(y1), zi, 0)).x : 0u;
        light_masks[z] = m00 | m10 | m01 | m11;
    }

    uint min_w = min(min(h00 & 0xffffu, h10 & 0xffffu), min(h01 & 0xffffu, h11 & 0xffffu));
    uint max_w = max(max(v00 ? (h00 >> 16u) : 0u, v10 ? (h10 >> 16u) : 0u),
                     max(v01 ? (h01 >> 16u) : 0u, v11 ? (h11 >> 16u) : 0u));
    if (((max_w << 16u) | min_w) == 0xffffffffu) {
        return;
    }

    // ---- 0x05f0..0x0628: screen tile bounds check ----
    uint e_t1_80 = list_word(t1, 0x080u);
    uint s_t1_80 = min(e_t1_80, NULL_SLOT);
    uint sh_t1_80 = view_shift(e_t1_80);

    uint4 dim_raw = raw_load4(s_t1_80, sh_t1_80, 0x44u);
    float2 dim_xy = float2(asfloat(dim_raw.x), asfloat(dim_raw.y));
    float2 rcp_dim_xy = float2(asfloat(dim_raw.z), asfloat(dim_raw.w));

    if (or(dim_xy.x <= float(tx), dim_xy.y <= float(ty))) {
        return;
    }

    // ---- 0x062c..0x06a8: load tile depths, tile flags, initialize weight array ----
    uint e_t0_360 = list_word(t0, 0x360u);
    uint s_t0_360 = min(e_t0_360, NULL_SLOT);
    uint sh_t0_360 = view_shift(e_t0_360);

    float tile_max_z = heap_tex2d(min(list_word(t1, 0x0a0u), NULL_SLOT)).Load(int3(int(tx), int(ty), 0)).x;
    float tile_min_z = heap_tex2d(min(list_word(t1, 0x140u), NULL_SLOT)).Load(int3(int(tx), int(ty), 0)).x;
    uint  tile_flags = asuint(heap_tex2d(min(list_word(t1, 0x0e0u), NULL_SLOT)).Load(int3(int(tx), int(ty), 0)).x);

    uint  weights_f16[16];
    [unroll]
    for (uint wi = 0u; wi < 16u; ++wi) weights_f16[wi] = 0u;
    float total_weight = 0.0f;

    uint px_base_x = tx << 4u;
    uint px_base_y = ty << 4u;
    bool has_words = (min_w <= max_w);

    // ---- 0x06ac..0x2380: Pass 1 - evaluate light weights with AABB, spot/gobo, normal cone & history ----
    if (has_words) {
        uint2 cb_t1_360 = cbv_base(list_word(t1, 0x360u));
        uint e_t0_3c0 = list_word(t0, 0x3c0u);
        uint s_t0_3c0 = min(e_t0_3c0, NULL_SLOT);
        uint sh_t0_3c0 = view_shift(e_t0_3c0);
        uint e_t1_40 = list_word(t1, 0x040u);
        uint s_t1_40 = min(e_t1_40, NULL_SLOT);
        uint sh_t1_40 = view_shift(e_t1_40);
        uint e_t1_60 = list_word(t1, 0x060u);
        uint s_t1_60 = min(e_t1_60, NULL_SLOT);
        uint sh_t1_60 = view_shift(e_t1_60);

        Texture2D<float4> tex_ncone  = heap_tex2d (min(list_word(t1, 0x120u), NULL_SLOT));
        Texture2D<float4> tex_exp    = heap_tex2d (min(list_word(t0, 0xc40u), NULL_SLOT));
        Texture2D<float4> tex_motion = heap_tex2d (min(list_word(t1, 0x180u), NULL_SLOT));
        Texture2D<uint4>  tex_hist   = heap_utex2d(min(list_word(t1, 0x1a0u), NULL_SLOT));

        // Frustum basis rows from view buffer (+0x10, +0x1c, +0x28) and camera position (cb_t1_360 +0xb0)
        uint4 m_row0 = raw_load4(s_t1_80, sh_t1_80, 0x10u);
        uint4 m_row1 = raw_load4(s_t1_80, sh_t1_80, 0x1cu);
        uint4 m_row2 = raw_load4(s_t1_80, sh_t1_80, 0x28u);
        float3 bx = float3(asfloat(m_row0.x), asfloat(m_row0.y), asfloat(m_row0.z));
        float3 by = float3(asfloat(m_row1.x), asfloat(m_row1.y), asfloat(m_row1.z));
        float3 bz = float3(asfloat(m_row2.x), asfloat(m_row2.y), asfloat(m_row2.z));

        uint4 cam_raw = cbv_load4(cb_t1_360, 0xb0u);
        float3 cam_pos = float3(asfloat(cam_raw.x), asfloat(cam_raw.y), asfloat(cam_raw.z));

        float4 ncone_raw = tex_ncone.Load(int3(int(tx), int(ty), 0));
        float  nc_invlen = rsq_(fmad(ncone_raw.z, ncone_raw.z, fmad(ncone_raw.x, ncone_raw.x, mul_legacy(ncone_raw.y, ncone_raw.y))));
        float3 nc_axis   = float3(mul_legacy(nc_invlen, ncone_raw.x), mul_legacy(nc_invlen, ncone_raw.y), mul_legacy(nc_invlen, ncone_raw.z));
        float  nc_angle  = fmad(asfloat(0xbfc90fdbu), ncone_raw.w, asfloat(0xbfc90fdbu));

        // Tile frustum 4 corner rays & world AABB across [tile_min_z, tile_max_z]
        float fx0 = float(px_base_x);
        float fy0 = float(px_base_y);
        float ndc_x0 = fmad(fadd(fx0, fx0), rcp_dim_xy.x, -1.0f);
        float ndc_y0 = fmad(-fadd(fy0, fy0), rcp_dim_xy.y, 1.0f);
        float ndc_x1 = fmad(fmul(float(px_base_x + 16u), 2.0f), rcp_dim_xy.x, -1.0f);
        float ndc_y1 = fmad(-fmul(float(px_base_y + 16u), 2.0f), rcp_dim_xy.y, 1.0f);

        float3 r00 = float3(
            fadd(bx.z, fmad(bx.x, ndc_x0, mul_legacy(bx.y, ndc_y0))),
            fadd(by.z, fmad(by.x, ndc_x0, mul_legacy(by.y, ndc_y0))),
            fadd(bz.z, fmad(bz.x, ndc_x0, mul_legacy(bz.y, ndc_y0))));
        float3 r10 = float3(
            fadd(bx.z, fmad(bx.x, ndc_x1, mul_legacy(bx.y, ndc_y0))),
            fadd(by.z, fmad(by.x, ndc_x1, mul_legacy(by.y, ndc_y0))),
            fadd(bz.z, fmad(bz.x, ndc_x1, mul_legacy(bz.y, ndc_y0))));
        float3 r01 = float3(
            fadd(bx.z, fmad(bx.x, ndc_x0, mul_legacy(bx.y, ndc_y1))),
            fadd(by.z, fmad(by.x, ndc_x0, mul_legacy(by.y, ndc_y1))),
            fadd(bz.z, fmad(bz.x, ndc_x0, mul_legacy(bz.y, ndc_y1))));
        float3 r11 = float3(
            fadd(bx.z, fmad(bx.x, ndc_x1, mul_legacy(bx.y, ndc_y1))),
            fadd(by.z, fmad(by.x, ndc_x1, mul_legacy(by.y, ndc_y1))),
            fadd(bz.z, fmad(bz.x, ndc_x1, mul_legacy(bz.y, ndc_y1))));

        // Compute world-space AABB [box_min, box_max] of the 8 frustum-slice corners
        float3 p00_n = float3(fmad(r00.x, tile_min_z, cam_pos.x), fmad(r00.y, tile_min_z, cam_pos.y), fmad(r00.z, tile_min_z, cam_pos.z));
        float3 p00_f = float3(fmad(r00.x, tile_max_z, cam_pos.x), fmad(r00.y, tile_max_z, cam_pos.y), fmad(r00.z, tile_max_z, cam_pos.z));
        float3 p10_n = float3(fmad(r10.x, tile_min_z, cam_pos.x), fmad(r10.y, tile_min_z, cam_pos.y), fmad(r10.z, tile_min_z, cam_pos.z));
        float3 p10_f = float3(fmad(r10.x, tile_max_z, cam_pos.x), fmad(r10.y, tile_max_z, cam_pos.y), fmad(r10.z, tile_max_z, cam_pos.z));
        float3 p01_n = float3(fmad(r01.x, tile_min_z, cam_pos.x), fmad(r01.y, tile_min_z, cam_pos.y), fmad(r01.z, tile_min_z, cam_pos.z));
        float3 p01_f = float3(fmad(r01.x, tile_max_z, cam_pos.x), fmad(r01.y, tile_max_z, cam_pos.y), fmad(r01.z, tile_max_z, cam_pos.z));
        float3 p11_n = float3(fmad(r11.x, tile_min_z, cam_pos.x), fmad(r11.y, tile_min_z, cam_pos.y), fmad(r11.z, tile_min_z, cam_pos.z));
        float3 p11_f = float3(fmad(r11.x, tile_max_z, cam_pos.x), fmad(r11.y, tile_max_z, cam_pos.y), fmad(r11.z, tile_max_z, cam_pos.z));

        float3 box_min = float3(
            vmin(vmin(vmin(p00_f.x, p00_n.x), vmin(p10_f.x, p10_n.x)), vmin(vmin(p11_f.x, p11_n.x), vmin(p01_f.x, p01_n.x))),
            vmin(vmin(vmin(p00_f.y, p00_n.y), vmin(p10_f.y, p10_n.y)), vmin(vmin(p11_f.y, p11_n.y), vmin(p01_f.y, p01_n.y))),
            vmin(vmin(vmin(p00_f.z, p00_n.z), vmin(p10_f.z, p10_n.z)), vmin(vmin(p11_f.z, p11_n.z), vmin(p01_f.z, p01_n.z))));
        float3 box_max = float3(
            vmax(vmax(vmax(p00_f.x, p00_n.x), vmax(p10_f.x, p10_n.x)), vmax(vmax(p11_f.x, p11_n.x), vmax(p01_f.x, p01_n.x))),
            vmax(vmax(vmax(p00_f.y, p00_n.y), vmax(p10_f.y, p10_n.y)), vmax(vmax(p11_f.y, p11_n.y), vmax(p01_f.y, p01_n.y))),
            vmax(vmax(vmax(p00_f.z, p00_n.z), vmax(p10_f.z, p10_n.z)), vmax(vmax(p11_f.z, p11_n.z), vmax(p01_f.z, p01_n.z))));

        float3 box_ext = float3(
            fmul(fsub(box_max.x, box_min.x), 0.5f),
            fmul(fsub(box_max.y, box_min.y), 0.5f),
            fmul(fsub(box_max.z, box_min.z), 0.5f));
        float3 box_ctr = float3(
            fmul(fadd(box_max.x, box_min.x), 0.5f),
            fmul(fadd(box_max.y, box_min.y), 0.5f),
            fmul(fadd(box_max.z, box_min.z), 0.5f));
        float box_rad_sq = fmad(box_ext.z, box_ext.z, fmad(box_ext.y, box_ext.y, mul_legacy(box_ext.x, box_ext.x)));
        float box_rad    = sqrt_(box_rad_sq);

        // Tile edge lengths for minimum attenuation distance clamp (0x0c74..0x0c90, 0x10dc..0x110c)
        float dz = fsub(tile_max_z, tile_min_z);
        float3 e_z = float3(mul_legacy(r00.x, dz), mul_legacy(r00.y, dz), mul_legacy(r00.z, dz));
        float3 e_x = float3(mul_legacy(fsub(r10.x, r00.x), tile_min_z), mul_legacy(fsub(r10.y, r00.y), tile_min_z), mul_legacy(fsub(r10.z, r00.z), tile_min_z));
        float3 e_y = float3(mul_legacy(fsub(r01.x, r00.x), tile_min_z), mul_legacy(fsub(r01.y, r00.y), tile_min_z), mul_legacy(fsub(r01.z, r00.z), tile_min_z));
        float half_ez = fmul(sqrt_(fmad(e_z.z, e_z.z, fmad(e_z.y, e_z.y, mul_legacy(e_z.x, e_z.x)))), 0.5f);
        float half_ex = fmul(sqrt_(fmad(e_x.z, e_x.z, fmad(e_x.y, e_x.y, mul_legacy(e_x.x, e_x.x)))), 0.5f);
        float half_ey = fmul(sqrt_(fmad(e_y.z, e_y.z, fmad(e_y.y, e_y.y, mul_legacy(e_y.x, e_y.x)))), 0.5f);
        float min_dist_sq = med3_f32(mul_legacy(asfloat(0x3dcccccd), vmin(vmin(half_ez, half_ex), half_ey)), asfloat(0x38d1b717u), asfloat(0x3dcccccd));

        // 4 sub-tile pixel coordinates & +0.5f biases for temporal history lookup (0x098c..0x0ad8)
        uint2 c0 = uint2(uint(fadd(2.0f,  fx0)), uint(fadd(6.0f,  fy0)));
        uint2 c1 = uint2(uint(fadd(10.0f, fx0)), uint(fadd(2.0f,  fy0)));
        uint2 c2 = uint2(uint(fadd(14.0f, fx0)), uint(fadd(10.0f, fy0)));
        uint2 c3 = uint2(uint(fadd(6.0f,  fx0)), uint(fadd(14.0f, fy0)));
        float2 b0 = float2(fadd(0.5f, float(c0.x)), fadd(0.5f, float(c0.y)));
        float2 b1 = float2(fadd(0.5f, float(c1.x)), fadd(0.5f, float(c1.y)));
        float2 b2 = float2(fadd(0.5f, float(c2.x)), fadd(0.5f, float(c2.y)));
        float2 b3 = float2(fadd(0.5f, float(c3.x)), fadd(0.5f, float(c3.y)));

        bool do_normal_cone = ((tile_flags & 0x60u) == 0u);
        float exposure = tex_exp.Load(int3(0, 0, 0)).x;
        uint out_slot = 0u;

        [loop]
        for (uint w = min_w; w <= max_w; ++w) {
            uint mask = light_masks[w];
            while (mask != 0u) {
                uint bit = firstbitlow(mask);
                mask ^= (1u << bit);
                if (int(out_slot) >= 16) continue;

                uint light_id = (w << 5u) + bit;
                uint l_off = light_id * 512u;
                uint w84 = raw_load1(s_t0_360, sh_t0_360, l_off + 84u);
                uint shadow_idx = w84 & 0x1ffu;
                if (shadow_idx == 0x1ffu) continue;

                uint4 ld0 = raw_load4(s_t0_360, sh_t0_360, l_off);
                uint4 ld1 = raw_load4(s_t0_360, sh_t0_360, l_off + 16u);

                float3 lpos = float3(asfloat(ld0.x), asfloat(ld0.y), asfloat(ld0.z));
                float  inv_rad_sq = f16tof32(ld0.w & 0xffffu);
                float  dir_x = f16tof32(ld1.y & 0xffffu);
                float  dir_y = f16tof32(ld1.y >> 16u);
                float  dir_z = f16tof32(ld1.z & 0xffffu);
                float  d_inv = rsq_(fmad(dir_z, dir_z, fmad(dir_x, dir_x, mul_legacy(dir_y, dir_y))));
                float3 ldir  = float3(mul_legacy(d_inv, dir_x), mul_legacy(d_inv, dir_y), mul_legacy(d_inv, dir_z));
                uint   ltype = ld1.z & 0xc0000000u;

                // Closest point on capsule/line segment to tile AABB for tube lights (ltype == 0x80000000u)
                float3 eff_pos = lpos;
                if (ltype == 0x80000000u) {
                    uint w44 = raw_load1(s_t0_360, sh_t0_360, l_off + 44u);
                    float seg_len = f16tof32(w44 >> 16u);
                    float seg_lo  = mul_legacy(seg_len, -0.5f);
                    float seg_hi  = mul_legacy(seg_len,  0.5f);
                    float3 best_p = lpos;
                    float  best_d2 = asfloat(0x461c4000u); // 10000.0
                    float3 rel_c = float3(fsub(box_ctr.x, lpos.x), fsub(box_ctr.y, lpos.y), fsub(box_ctr.z, lpos.z));

                    [loop]
                    for (uint face = 0u; face < 6u; ++face) {
                        uint axis = (face >> 1u) & 3u;
                        float dc = (axis == 1u) ? ldir.y : ((axis == 2u) ? ldir.z : ldir.x);
                        if (asfloat(0x358637bdu) <= abs(dc)) {
                            float ext = (axis == 1u) ? box_ext.y : ((axis == 2u) ? box_ext.z : box_ext.x);
                            float sgn = ((face & 1u) == 0u) ? 1.0f : -1.0f;
                            float off_a = mul_legacy(sgn, ext);
                            float num = (axis == 1u) ? fadd(rel_c.y, off_a) : ((axis == 2u) ? fadd(rel_c.z, off_a) : fadd(rel_c.x, off_a));
                            float t = med3_f32(mul_legacy(num, rcp_(dc)), seg_lo, seg_hi);
                            float3 sp = float3(fmad(ldir.x, t, lpos.x), fmad(ldir.y, t, lpos.y), fmad(ldir.z, t, lpos.z));
                            float3 cp = float3(
                                fadd(med3_f32(fsub(sp.x, box_ctr.x), -box_ext.x, box_ext.x), box_ctr.x),
                                fadd(med3_f32(fsub(sp.y, box_ctr.y), -box_ext.y, box_ext.y), box_ctr.y),
                                fadd(med3_f32(fsub(sp.z, box_ctr.z), -box_ext.z, box_ext.z), box_ctr.z));
                            float3 dd = float3(fsub(cp.x, sp.x), fsub(cp.y, sp.y), fsub(cp.z, sp.z));
                            float d2 = fmad(dd.z, dd.z, fmad(dd.x, dd.x, mul_legacy(dd.y, dd.y)));
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_p = cp;
                            }
                        }
                    }
                    float3 db = float3(fsub(best_p.x, lpos.x), fsub(best_p.y, lpos.y), fsub(best_p.z, lpos.z));
                    float proj = med3_f32(fmad(db.z, ldir.z, fmad(db.x, ldir.x, mul_legacy(db.y, ldir.y))), seg_lo, seg_hi);
                    eff_pos = float3(fmad(ldir.x, proj, lpos.x), fmad(ldir.y, proj, lpos.y), fmad(ldir.z, proj, lpos.z));
                }

                // Closest distance from eff_pos to tile AABB + radial falloff
                float3 cl_p = float3(
                    med3_f32(eff_pos.x, box_min.x, box_max.x),
                    med3_f32(eff_pos.y, box_min.y, box_max.y),
                    med3_f32(eff_pos.z, box_min.z, box_max.z));
                float3 dv = float3(fsub(eff_pos.x, cl_p.x), fsub(eff_pos.y, cl_p.y), fsub(eff_pos.z, cl_p.z));
                float d2_box = fmad(dv.z, dv.z, fmad(dv.x, dv.x, mul_legacy(dv.y, dv.y)));
                float d2_eff = vmax(d2_box, min_dist_sq);
                float fall_t = mul_legacy(inv_rad_sq, d2_eff);
                float fall_w = saturate(fmad(-fall_t, fall_t, 1.0f));
                float atten  = mul_legacy(saturate(d2_eff), mul_legacy(mul_legacy(fall_w, fall_w), rcp_(vmax(asfloat(0x38d1b717u), d2_eff))));

                float3 to_l_ctr = float3(fsub(eff_pos.x, box_ctr.x), fsub(eff_pos.y, box_ctr.y), fsub(eff_pos.z, box_ctr.z));

                // Spot light cone + optional bindless gobo projection (ltype == 0x40000000u)
                if (ltype == 0x40000000u) {
                    float3 from_l = float3(fsub(box_ctr.x, eff_pos.x), fsub(box_ctr.y, eff_pos.y), fsub(box_ctr.z, eff_pos.z));
                    float fl_d2 = fmad(from_l.z, from_l.z, fmad(from_l.x, from_l.x, mul_legacy(from_l.y, from_l.y)));
                    float fl_inv = rsq_(fl_d2);
                    float cos_a = fmad(mul_legacy(fl_inv, from_l.z), ldir.z,
                                  fmad(mul_legacy(fl_inv, from_l.x), ldir.x,
                                       mul_legacy(mul_legacy(fl_inv, from_l.y), ldir.y)));
                    float spot_cos = 1.0f;
                    if (0.0f < cos_a) {
                        float a1 = acos_approx(cos_a);
                        float s_sub = sqrt_(vmax(0.0f, fsub(fl_d2, box_rad_sq)));
                        float a2 = acos_nonneg(mul_legacy(s_sub, fl_inv));
                        float ang = vmax(0.0f, fsub(a1, a2));
                        float t_ang = mul_legacy(0.15915494f, ang);
                        spot_cos = cos_turns(fmad(ang, 0.15915494f, -trunc(t_ang)));
                    }

                    uint2 w48 = raw_load2(s_t0_360, sh_t0_360, l_off + 48u);
                    uint  w68 = raw_load1(s_t0_360, sh_t0_360, l_off + 68u);
                    uint  w92 = raw_load1(s_t0_360, sh_t0_360, l_off + 92u);

                    float cone_s = f16tof32(ld1.w & 0xffffu);
                    float cone_b = f16tof32(ld1.w >> 16u);
                    float cone_t = saturate(fmad(cone_s, spot_cos, cone_b));
                    float ct2 = mul_legacy(cone_t, cone_t);
                    float cone_poly = fmad(mul_legacy(ct2, ct2), fmad(-cone_t, cone_t, fmad(-cone_t, cone_t, 3.0f)), fmad(cone_t, -cone_t, cone_t));

                    // Project tile sphere onto spotlight axis & perpendicular plane (0x12ac..0x1538)
                    float dot_c = fmad(-to_l_ctr.z, ldir.z, fmad(-to_l_ctr.x, ldir.x, -mul_legacy(to_l_ctr.y, ldir.y)));
                    float3 perp = float3(
                        fmad(-dot_c, ldir.x, -to_l_ctr.x),
                        fmad(-dot_c, ldir.y, -to_l_ctr.y),
                        fmad(-dot_c, ldir.z, -to_l_ctr.z));
                    float perp_d2 = fmad(perp.z, perp.z, fmad(perp.x, perp.x, mul_legacy(perp.y, perp.y)));
                    float perp_inv = rsq_(perp_d2);
                    float perp_len = vmin(sqrt_(perp_d2), box_rad);
                    float3 p_near = float3(
                        fmad(perp_len, -mul_legacy(perp_inv, perp.x), box_ctr.x),
                        fmad(perp_len, -mul_legacy(perp_inv, perp.y), box_ctr.y),
                        fmad(perp_len, -mul_legacy(perp_inv, perp.z), box_ctr.z));

                    float3 d_mid = float3(fsub(p_near.x, eff_pos.x), fsub(p_near.y, eff_pos.y), fsub(p_near.z, eff_pos.z));
                    float3 d_far = float3(fadd(fmad(ldir.x, box_rad, -eff_pos.x), p_near.x),
                                          fadd(fmad(ldir.y, box_rad, -eff_pos.y), p_near.y),
                                          fadd(fmad(ldir.z, box_rad, -eff_pos.z), p_near.z));
                    float3 d_cls = float3(fsub(fmad(ldir.x, -box_rad, p_near.x), eff_pos.x),
                                          fsub(fmad(ldir.y, -box_rad, p_near.y), eff_pos.y),
                                          fsub(fmad(ldir.z, -box_rad, p_near.z), eff_pos.z));

                    float z_mid = fmad(ldir.z, d_mid.z, fmad(ldir.x, d_mid.x, mul_legacy(ldir.y, d_mid.y)));
                    float z_far = fmad(ldir.z, d_far.z, fmad(ldir.x, d_far.x, mul_legacy(ldir.y, d_far.y)));
                    float z_cls = fmad(ldir.z, d_cls.z, fmad(ldir.x, d_cls.x, mul_legacy(ldir.y, d_cls.y)));

                    float3 r_mid = float3(fmad(-z_mid, ldir.x, d_mid.x), fmad(-z_mid, ldir.y, d_mid.y), fmad(-z_mid, ldir.z, d_mid.z));
                    float3 r_far = float3(fmad(-z_far, ldir.x, d_far.x), fmad(-z_far, ldir.y, d_far.y), fmad(-z_far, ldir.z, d_far.z));
                    float3 r_cls = float3(fmad(-z_cls, ldir.x, d_cls.x), fmad(-z_cls, ldir.y, d_cls.y), fmad(-z_cls, ldir.z, d_cls.z));

                    float rad_mid = sqrt_(fmad(r_mid.z, r_mid.z, fmad(r_mid.x, r_mid.x, mul_legacy(r_mid.y, r_mid.y))));
                    float rad_far = sqrt_(fmad(r_far.z, r_far.z, fmad(r_far.x, r_far.x, mul_legacy(r_far.y, r_far.y))));
                    float rad_cls = sqrt_(fmad(r_cls.z, r_cls.z, fmad(r_cls.x, r_cls.x, mul_legacy(r_cls.y, r_cls.y))));

                    float z_bias = f16tof32(w92 >> 16u);
                    float z_scale = f16tof32(w92 & 0xffffu);
                    float h_lo = f16tof32(w68 >> 16u);
                    float h_d  = fsub(f16tof32(w68 & 0xffffu), h_lo);

                    float t_cls = saturate(mul_legacy(vmax(0.0f, fsub(z_cls, z_bias)), z_scale));
                    float t_mid = saturate(mul_legacy(vmax(0.0f, fsub(z_mid, z_bias)), z_scale));
                    float t_far = saturate(mul_legacy(vmax(0.0f, fsub(z_far, z_bias)), z_scale));

                    float w_cls = fmad(mul_legacy(mul_legacy(t_cls, t_cls), h_d), fmad(t_cls, -2.0f, 3.0f), h_lo);
                    float w_mid = fmad(mul_legacy(mul_legacy(t_mid, t_mid), h_d), fmad(t_mid, -2.0f, 3.0f), h_lo);
                    float w_far = fmad(mul_legacy(mul_legacy(t_far, t_far), h_d), fmad(t_far, -2.0f, 3.0f), h_lo);

                    float s_cls = saturate(mul_legacy(w_cls, rad_cls));
                    float s_mid = saturate(mul_legacy(w_mid, rad_mid));
                    float s_far = saturate(mul_legacy(w_far, rad_far));

                    float f_cls = fmad(-mul_legacy(s_cls, s_cls), fmad(s_cls, -2.0f, 3.0f), 1.0f);
                    float f_mid = fmad(-mul_legacy(s_mid, s_mid), fmad(s_mid, -2.0f, 3.0f), 1.0f);
                    float f_far = fmad(-mul_legacy(s_far, s_far), fmad(s_far, -2.0f, 3.0f), 1.0f);
                    float radial_atten = vmax(vmax(f_cls, f_mid), f_far);

                    // Optional bindless gobo texture (0x1540..0x1af0): zero waterfall loops!
                    float gobo_mul = 1.0f;
                    uint gobo_slot = w48.x & 0x00ffffffu;
                    if (gobo_slot != 0u) {
                        uint3 w32 = raw_load3(s_t0_360, sh_t0_360, l_off + 32u);
                        uint  w112 = raw_load1(s_t0_360, sh_t0_360, l_off + 112u);

                        float tl_inv = rsq_(fmad(to_l_ctr.z, to_l_ctr.z, fmad(to_l_ctr.x, to_l_ctr.x, mul_legacy(to_l_ctr.y, to_l_ctr.y))));
                        float3 nl = float3(mul_legacy(tl_inv, to_l_ctr.x), mul_legacy(tl_inv, to_l_ctr.y), mul_legacy(tl_inv, to_l_ctr.z));
                        bool not_pole = (asfloat(0x3f7d70a4u) > abs(nl.z));
                        // Orthonormal tangent basis (u, v) around nl (0x1598..0x1634):
                        // u = normalize(cross(up, nl)), v = cross(nl, u), where up = not_pole ? (0,0,1) : (1,0,0).
                        float up_x = select(not_pole, 0.0f, 1.0f);
                        float up_z = select(not_pole, 1.0f, 0.0f);
                        float ux_neg = mul_legacy(nl.y, up_z);
                        float uy_raw = fmad(up_z, nl.x, -mul_legacy(up_x, nl.z));
                        float uz_raw = mul_legacy(up_x, nl.y);
                        float u_inv  = rsq_(fmad(uz_raw, uz_raw, fmad(uy_raw, uy_raw, mul_legacy(ux_neg, ux_neg))));
                        float u_x = mul_legacy(u_inv, -ux_neg);
                        float u_y = mul_legacy(uy_raw, u_inv);
                        float u_z = mul_legacy(uz_raw, u_inv);

                        float v_x = fmad(u_z, nl.y, -mul_legacy(u_y, nl.z));
                        float v_y = fmad(u_x, nl.z, -mul_legacy(u_z, nl.x));
                        float v_z = fmad(u_y, nl.x, -mul_legacy(u_x, nl.y));

                        float3 q1 = float3(fmad(box_rad, -u_x, to_l_ctr.x), fmad(box_rad, -u_y, to_l_ctr.y), fmad(box_rad, -u_z, to_l_ctr.z));
                        float3 q2 = float3(fmad(box_rad, -v_x, to_l_ctr.x), fmad(box_rad, -v_y, to_l_ctr.y), fmad(box_rad, -v_z, to_l_ctr.z));
                        float q1_inv = rsq_(fmad(q1.z, q1.z, fmad(q1.x, q1.x, mul_legacy(q1.y, q1.y))));
                        float q2_inv = rsq_(fmad(q2.z, q2.z, fmad(q2.x, q2.x, mul_legacy(q2.y, q2.y))));
                        q1 = float3(mul_legacy(q1_inv, q1.x), mul_legacy(q1_inv, q1.y), mul_legacy(q1_inv, q1.z));
                        q2 = float3(mul_legacy(q2_inv, q2.x), mul_legacy(q2_inv, q2.y), mul_legacy(q2_inv, q2.z));

                        float g_tx = f16tof32(w32.x & 0xffffu);
                        float g_ty = f16tof32(w32.x >> 16u);
                        float g_tz = f16tof32(w32.y & 0xffffu);
                        float g_inv = rsq_(fmad(g_tz, g_tz, fmad(g_tx, g_tx, mul_legacy(g_ty, g_ty))));
                        float3 gt = float3(mul_legacy(g_inv, g_tx), mul_legacy(g_inv, g_ty), mul_legacy(g_inv, g_tz));
                        // gb = cross(ldir, gt) matching 0x16bc..0x1724 (v106=x, v89=y, v90=z)
                        float3 gb = float3(
                            fmad(gt.z, ldir.y, -mul_legacy(gt.y, ldir.z)),
                            fmad(gt.x, ldir.z, -mul_legacy(gt.z, ldir.x)),
                            fmad(gt.y, ldir.x, -mul_legacy(gt.x, ldir.y)));

                        float inv_d_nl = rcp_(mul_legacy(f16tof32(w32.z >> 16u), fmad(ldir.z, nl.z, fmad(ldir.x, nl.x, mul_legacy(ldir.y, nl.y)))));
                        float inv_d_q1 = rcp_(mul_legacy(f16tof32(w32.z >> 16u), fmad(ldir.z, q1.z, fmad(ldir.x, q1.x, mul_legacy(ldir.y, q1.y)))));
                        float inv_d_q2 = rcp_(mul_legacy(f16tof32(w32.z >> 16u), fmad(ldir.z, q2.z, fmad(ldir.x, q2.x, mul_legacy(ldir.y, q2.y)))));

                        float g_sc = f16tof32(w32.z & 0xffffu);
                        float c_v = mul_legacy(mul_legacy(fmad(gt.z, nl.z, fmad(gt.x, nl.x, mul_legacy(gt.y, nl.y))), -g_sc), inv_d_nl);
                        float c_u = mul_legacy(mul_legacy(g_sc, fmad(gb.z, nl.z, fmad(gb.x, nl.x, mul_legacy(gb.y, nl.y)))), inv_d_nl);

                        float q1_v = mul_legacy(fmad(gt.z, q1.z, fmad(gt.x, q1.x, mul_legacy(gt.y, q1.y))), g_sc);
                        float q1_u = mul_legacy(g_sc, fmad(gb.z, q1.z, fmad(gb.x, q1.x, mul_legacy(gb.y, q1.y))));
                        float q2_v = mul_legacy(fmad(gt.z, q2.z, fmad(gt.x, q2.x, mul_legacy(gt.y, q2.y))), g_sc);
                        float q2_u = mul_legacy(g_sc, fmad(gb.z, q2.z, fmad(gb.x, q2.x, mul_legacy(gb.y, q2.y))));

                        float dv1 = mul_legacy(abs(fmad(-q1_v, inv_d_q1, -c_v)), 0.5f);
                        float du1 = mul_legacy(abs(fmad( q1_u, inv_d_q1, -c_u)), 0.5f);
                        float du2 = mul_legacy(abs(fmad( q2_u, inv_d_q2, -c_u)), 0.5f);
                        float dv2 = mul_legacy(abs(fmad(-q2_v, inv_d_q2, -c_v)), 0.5f);

                        float su = f16tof32(w112 & 0xffffu);
                        float sv = f16tof32(w112 >> 16u);
                        float uv_u = fmad(mul_legacy(0.5f, c_u), su, 0.5f);
                        float uv_v = fmad(mul_legacy(0.5f, c_v), sv, 0.5f);
                        float span_u = vmax(mul_legacy(abs(su), du2), mul_legacy(abs(su), du1));
                        float span_v = vmax(mul_legacy(abs(sv), dv2), mul_legacy(abs(sv), dv1));

                        Texture2D<float4> gobo_tex = ResourceDescriptorHeap[NonUniformResourceIndex(min(gobo_slot, TITLE_LIMIT))];
                        uint gw = 1u, gh = 1u;
                        gobo_tex.GetDimensions(gw, gh);
                        float log_span = log2_(vmax(mul_legacy(float(int(gw)), span_u), mul_legacy(float(int(gh)), span_v)));
                        float lod0 = mul_legacy(0.75f, log_span);
                        float lod1 = mul_legacy(0.5f,  log_span);

                        float3 g0 = gobo_tex.SampleLevel(samp_0, float2(uv_u, uv_v), lod0).rgb;
                        float u_lo = fmad(-0.5f, span_u, uv_u);
                        float v_lo = fmad(-0.5f, span_v, uv_v);
                        float u_hi = fmad( 0.5f, span_u, uv_u);
                        float v_hi = fmad( 0.5f, span_v, uv_v);
                        float3 g1 = gobo_tex.SampleLevel(samp_0, float2(u_lo, v_lo), lod0).rgb;
                        float3 g2 = gobo_tex.SampleLevel(samp_0, float2(u_hi, v_lo), lod0).rgb;
                        float3 g3 = gobo_tex.SampleLevel(samp_0, float2(u_hi, v_hi), lod0).rgb;
                        float3 g4 = gobo_tex.SampleLevel(samp_0, float2(u_lo, v_hi), lod1).rgb;

                        float m_g = vmax(vmax(vmax(g0.x, g0.y), g0.z), vmax(0.0f, vmax(vmax(g1.x, g1.y), g1.z)));
                        m_g = vmax(vmax(m_g, vmax(vmax(g2.x, g2.y), g2.z)), vmax(vmax(g3.x, g3.y), g3.z));
                        float g_peak = vmax(vmax(m_g, vmax(vmax(g4.x, g4.y), g4.z)), mul_legacy(asfloat(0x3a03126fu), fadd(-0.5f, log_span)));

                        float w100 = asfloat(raw_load1(s_t0_360, sh_t0_360, l_off + 100u));
                        float g_fade = saturate(fmad(f16tof32(w48.y & 0xffffu), d2_eff, w100));
                        gobo_mul = fmad(g_fade, fsub(1.0f, g_peak), g_peak);
                    }

                    atten = mul_legacy(mul_legacy(mul_legacy(mul_legacy(cone_t, atten), cone_poly), radial_atten), gobo_mul);
                }

                // Light color + optional normal-cone attenuation (0x1b08..0x1d50)
                uint4 col_raw = raw_load4(s_t0_3c0, sh_t0_3c0, shadow_idx * 16u);
                float3 lcol = float3(asfloat(col_raw.x), asfloat(col_raw.y), asfloat(col_raw.z));
                float  l_int = asfloat(col_raw.w);

                float cone_att = 1.0f;
                if (do_normal_cone) {
                    uint w44_nc = raw_load1(s_t0_360, sh_t0_360, l_off + 44u);
                    float lr_max = vmax(f16tof32(w44_nc & 0xffffu), f16tof32(w44_nc >> 16u));
                    float tl_inv = rsq_(fmad(to_l_ctr.z, to_l_ctr.z, fmad(to_l_ctr.x, to_l_ctr.x, mul_legacy(to_l_ctr.y, to_l_ctr.y))));
                    float3 lhat = float3(mul_legacy(tl_inv, to_l_ctr.x), mul_legacy(tl_inv, to_l_ctr.y), mul_legacy(tl_inv, to_l_ctr.z));
                    float ang_l = 0.0f;
                    if (0.0f < lr_max) {
                        ang_l = acos_nonneg(sqrt_(saturate(fmad(-mul_legacy(lr_max, lr_max), rcp_(d2_eff), 1.0f))));
                    }
                    float ang_b = 0.0f;
                    if (0.0f < box_rad) {
                        ang_b = acos_nonneg(sqrt_(saturate(fmad(-box_rad_sq, rcp_(d2_eff), 1.0f))));
                    }
                    float ndotl = fmad(nc_axis.z, lhat.z, fmad(nc_axis.x, lhat.x, mul_legacy(nc_axis.y, lhat.y)));
                    float ang_n = vmax(0.0f, fadd(fsub(fsub(nc_angle, ang_l), ang_b), acos_approx(ndotl)));
                    float t_n = mul_legacy(0.15915494f, ang_n);
                    cone_att = vmax(0.0f, cos_turns(fmad(ang_n, 0.15915494f, -trunc(t_n))));
                }

                float scale = mul_legacy(l_int, atten);
                float lum = vmax(vmax(fmad(exposure, mul_legacy(mul_legacy(scale, lcol.x), cone_att), 1.0f),
                                      fmad(exposure, mul_legacy(mul_legacy(scale, lcol.y), cone_att), 1.0f)),
                                      fmad(exposure, mul_legacy(mul_legacy(scale, lcol.z), cone_att), 1.0f));
                float weight = log2_(lum);

                // Optional temporal shadow history check across 4 sub-tile corners (0x1d38..0x21b0)
                uint w52 = raw_load1(s_t0_360, sh_t0_360, l_off + 52u);
                uint hist_id = (w52 >> 16u) & 0x1ffu;
                float hist_mul = 1.0f;
                bool  all_full = false;
                if (hist_id < 0x1ffu) {
                    uint2 h_off_u = raw_load2(s_t1_60, sh_t1_60, hist_id * 8u);
                    uint2 h_bnd   = raw_load2(s_t1_40, sh_t1_40, hist_id * 8u);
                    int2  h_off   = int2(int(h_off_u.x), int(h_off_u.y));
                    int m0, m1, m2, m3;
                    uint f0, f1, f2, f3;
                    eval_history_corner(tex_motion, tex_hist, c0, b0, dim_xy, rcp_dim_xy, h_bnd, h_off, m0, f0);
                    eval_history_corner(tex_motion, tex_hist, c1, b1, dim_xy, rcp_dim_xy, h_bnd, h_off, m1, f1);
                    eval_history_corner(tex_motion, tex_hist, c2, b2, dim_xy, rcp_dim_xy, h_bnd, h_off, m2, f2);
                    eval_history_corner(tex_motion, tex_hist, c3, b3, dim_xy, rcp_dim_xy, h_bnd, h_off, m3, f3);
                    float hits = (m0 == -1) ? 0.0f : 1.0f;
                    hits = (m1 == -1) ? hits : fadd(1.0f, hits);
                    hits = (m2 == -1) ? hits : fadd(1.0f, hits);
                    hits = (m3 == -1) ? hits : fadd(1.0f, hits);
                    hist_mul = fmad(hits, asfloat(0x3e4ccccdu), asfloat(0x3e4cccccu));
                    all_full = (f0 != 0u) && (f1 != 0u) && (f2 != 0u) && (f3 != 0u);
                }

                float signed_w = mul_legacy(select(all_full, -weight, weight), hist_mul);
                weights_f16[out_slot] = f32tof16(signed_w);
                total_weight = fadd(abs(signed_w), total_weight);
                out_slot += 1u;
            }
        }
    }

    // ---- 0x2380..0x2490: combine accumulated weight & hero/foveation boost ----
    uint2 cb_t0_1640 = cbv_base(list_word(t0, 0x1640u));
    float accum_w = fadd(total_weight, heap_tex2d(min(list_word(t1, 0x100u), NULL_SLOT)).Load(int3(int(tx), int(ty), 0)).x);
    uint  cb_flags = cbv_load1(cb_t0_1640, 0x80u);

    bool boost_tile = false;
    if ((cb_flags & 0x40000u) == 0u) {
        uint scr_flag = heap_utex2d(min(list_word(t1, 0x160u), NULL_SLOT)).Load(int3(int(tx), int(ty), 0)).x;
        float inv_half_h = rcp_(mul_legacy(dim_xy.y, 0.5f));
        float cx = mul_legacy(fmad(dim_xy.x, -0.5f, float(px_base_x | 8u)), inv_half_h);
        float cy = mul_legacy(fmad(asfloat(0x3d4ccccdu), dim_xy.y, fmad(dim_xy.y, -0.5f, float(px_base_y | 8u))), inv_half_h);
        float rad = sqrt_(fmad(cy, cy, mul_legacy(cx, cx)));
        float lim = (((scr_flag >> 4u) & 1u) == 1u) ? asfloat(0x3f733333u) : asfloat(0x3f266666u);
        boost_tile = (rad < lim);
    } else {
        uint2 z_lim = cbv_load2(cb_t0_1640, 0x200u);
        boost_tile = and(asfloat(z_lim.x) < tile_max_z, asfloat(z_lim.y) > tile_min_z);
    }

    if (!has_words) {
        return;
    }

    // ---- 0x2494..0x3048: Pass 2 - classify tiles into 7 UAV lists & update 4 UAV textures ----
    float w_boost = boost_tile ? 2.0f : 0.75f;
    bool  no_flag64 = ((tile_flags & 64u) == 0u);
    // (ty << 12) | (tx << 1) == (y0 << 11) | x0 so +0x800 steps y by +1 and +1 steps x by +1
    uint  tile_xy_packed = (ty << 12u) | x0;

    float thresh_rel = asfloat(cbv_load1(cb_t0_1640, 0xccu));
    float thresh_abs = asfloat(cbv_load1(cb_t0_1640, 0x68u));

    uint e_t1_20  = list_word(t1, 0x020u); uint s_t1_20  = min(e_t1_20,  NULL_SLOT); uint sh_t1_20  = view_shift(e_t1_20);
    uint e_t1_200 = list_word(t1, 0x200u); uint s_t1_200 = min(e_t1_200, NULL_SLOT); uint sh_t1_200 = view_shift(e_t1_200);
    uint e_t1_220 = list_word(t1, 0x220u); uint s_t1_220 = min(e_t1_220, NULL_SLOT); uint sh_t1_220 = view_shift(e_t1_220);
    uint e_t1_240 = list_word(t1, 0x240u); uint s_t1_240 = min(e_t1_240, NULL_SLOT); uint sh_t1_240 = view_shift(e_t1_240);
    uint e_t1_260 = list_word(t1, 0x260u); uint s_t1_260 = min(e_t1_260, NULL_SLOT); uint sh_t1_260 = view_shift(e_t1_260);
    uint e_t1_280 = list_word(t1, 0x280u); uint s_t1_280 = min(e_t1_280, NULL_SLOT); uint sh_t1_280 = view_shift(e_t1_280);
    uint e_t1_2a0 = list_word(t1, 0x2a0u); uint s_t1_2a0 = min(e_t1_2a0, NULL_SLOT); uint sh_t1_2a0 = view_shift(e_t1_2a0);
    uint e_t1_2c0 = list_word(t1, 0x2c0u); uint s_t1_2c0 = min(e_t1_2c0, NULL_SLOT); uint sh_t1_2c0 = view_shift(e_t1_2c0);

    Texture2D<uint4>    tex_scr_flag = heap_utex2d (min(list_word(t1, 0x160u), NULL_SLOT));
    RWTexture2D<float4> rw_t1_340    = heap_rwtex2d(min(list_word(t1, 0x340u), NULL_SLOT));
    RWTexture2D<float4> rw_t1_320    = heap_rwtex2d(min(list_word(t1, 0x320u), NULL_SLOT));
    RWTexture2D<float4> rw_t1_2e0    = heap_rwtex2d(min(list_word(t1, 0x2e0u), NULL_SLOT));
    RWTexture2D<float4> rw_t1_300    = heap_rwtex2d(min(list_word(t1, 0x300u), NULL_SLOT));

    float inv_accum = rcp_(vmax(asfloat(0x38d1b717u), accum_w));
    uint read_slot = 0u;

    [loop]
    for (uint w = min_w; w <= max_w; ++w) {
        uint mask = light_masks[w];
        while (mask != 0u) {
            uint bit = firstbitlow(mask);
            mask ^= (1u << bit);
            if (int(read_slot) >= 16) continue;

            uint light_id = (w << 5u) + bit;
            uint l_off = light_id * 512u;
            uint shadow_idx = raw_load1(s_t0_360, sh_t0_360, l_off + 84u) & 0x1ffu;
            if (shadow_idx == 0x1ffu) continue;

            uint w_bits = weights_f16[read_slot];
            read_slot += 1u;

            float raw_w = f16tof32(w_bits);
            float abs_w = mul_legacy(abs(raw_w), w_boost);
            bool  neg_w = (0.0f > raw_w);
            float rel_w = mul_legacy(abs_w, inv_accum);

            uint2 toff_u = raw_load2(s_t1_20, sh_t1_20, shadow_idx * 8u);
            uint  ox = uint(sdiv8_trunc(int(toff_u.x)));
            uint  oy = uint(sdiv8_trunc(int(toff_u.y)));
            uint  uav_x0 = x0 + ox;
            uint  uav_x1 = x1 + ox;
            uint  uav_y0 = y0 + oy;
            uint  uav_y1 = uav_y0 + 1u;

            uint rate = 1u;
            if (asfloat(0x3f40068eu) > rel_w) {
                uint r48 = (asfloat(0x3e800d1bu) > rel_w) ? 8u : 4u;
                rate = (asfloat(0x3f00068eu) > rel_w) ? r48 : 2u;
            }
            if (or(thresh_rel >= rel_w, thresh_abs > abs_w)) {
                rate = 0u;
            }

            bool set_b16 = and(0.0f < abs_w, asfloat(0x3ccccccdu) < rel_w);
            rmw_flag_bit16(rw_t1_340, uint2(uav_x0, uav_y0), set_b16);
            rmw_flag_bit16(rw_t1_340, uint2(uav_x1, uav_y0), set_b16);
            rmw_flag_bit16(rw_t1_340, uint2(uav_x0, uav_y1), set_b16);
            rmw_flag_bit16(rw_t1_340, uint2(uav_x1, uav_y1), set_b16);

            uint w140 = raw_load1(s_t0_360, sh_t0_360, l_off + 140u);
            uint eff_rate = select(neg_w, 8u, rate);
            bool active_tile = (eff_rate != 0u);
            bool is_bit25 = (((w140 >> 25u) & 1u) != 0u);

            uint packed_base = (light_id << 22u) | tile_xy_packed;

            if (and(active_tile, is_bit25)) {
                append_tile_4(s_t1_200, sh_t1_200, 12u, s_t1_260, sh_t1_260,
                    uint4(packed_base | 0x80000000u, packed_base | 0x80000001u,
                          packed_base | 0x80000800u, packed_base | 0x80000801u));
            } else {
                uint w108 = raw_load1(s_t0_360, sh_t0_360, l_off + 108u);
                if (((w108 >> 21u) & 1u) == 0u) {
                    uint4 t4 = uint4(packed_base, packed_base | 1u, packed_base | 0x800u, packed_base | 0x801u);
                    if (no_flag64) {
                        append_tile_4(s_t1_200, sh_t1_200, 12u, s_t1_260, sh_t1_260, t4);
                    } else {
                        append_tile_4(s_t1_200, sh_t1_200, 11u, s_t1_2c0, sh_t1_2c0, t4);
                    }
                } else {
                    uint sf = tex_scr_flag.Load(int3(int(tx), int(ty), 0)).x;
                    uint cls = (and(active_tile, ((sf >> 3u) & 1u) == 1u)) ? max(4u, eff_rate) : eff_rate;

                    if (cls == 8u) {
                        append_tile_1(s_t1_200, sh_t1_200, 7u, s_t1_2a0, sh_t1_2a0, packed_base);
                    } else if (cls == 4u) {
                        append_tile_2(s_t1_200, sh_t1_200, 8u, s_t1_220, sh_t1_220,
                            uint2(packed_base, packed_base | 0x800u));
                    } else if (cls == 2u) {
                        append_tile_4(s_t1_200, sh_t1_200, 9u, s_t1_280, sh_t1_280,
                            uint4(packed_base, packed_base | 1u, packed_base | 0x800u, packed_base | 0x801u));
                    } else if (cls == 1u) {
                        append_tile_4(s_t1_200, sh_t1_200, 10u, s_t1_240, sh_t1_240,
                            uint4(packed_base, packed_base | 1u, packed_base | 0x800u, packed_base | 0x801u));
                    } else if (cls == 0u) {
                        float f8 = asfloat(8u);
                        float4 c_zero = float4(0.0f, 0.0f, 0.0f, 0.0f);
                        float4 c_8    = float4(f8, f8, f8, f8);
                        rw_t1_320[uint2(uav_x0, uav_y0)] = c_zero;
                        rw_t1_340[uint2(uav_x0, uav_y0)] = c_8;
                        rw_t1_2e0[uint2(uav_x0, uav_y0)] = c_zero;
                        rw_t1_300[uint2(uav_x0, uav_y0)] = c_zero;
                        rw_t1_320[uint2(uav_x1, uav_y0)] = c_zero;
                        rw_t1_340[uint2(uav_x1, uav_y0)] = c_8;
                        rw_t1_2e0[uint2(uav_x1, uav_y0)] = c_zero;
                        rw_t1_300[uint2(uav_x1, uav_y0)] = c_zero;
                        rw_t1_320[uint2(uav_x0, uav_y1)] = c_zero;
                        rw_t1_340[uint2(uav_x0, uav_y1)] = c_8;
                        rw_t1_2e0[uint2(uav_x0, uav_y1)] = c_zero;
                        rw_t1_300[uint2(uav_x0, uav_y1)] = c_zero;
                        rw_t1_320[uint2(uav_x1, uav_y1)] = c_zero;
                        rw_t1_340[uint2(uav_x1, uav_y1)] = c_8;
                        rw_t1_2e0[uint2(uav_x1, uav_y1)] = c_zero;
                        rw_t1_300[uint2(uav_x1, uav_y1)] = c_zero;
                    }
                }
            }
        }
    }
}
