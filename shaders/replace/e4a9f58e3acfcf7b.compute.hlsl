// e4a9f58e3acfcf7b, compute: CS_ProjDecalResolve_Scalarized
// Clean-room PegasusVI SM 6.6 replacement (dual-heap 1M / 2M, wave-agnostic).
//
// Reverse-engineered directly from console RDNA2 container e4a9f58e3acfcf7b.cdxil:
// - [numthreads(64, 1, 1)]: one 8x8 pixel tile in 2x2 quad Morton order
//   (4 consecutive lanes = one 2x2 quad), dispatched 1D with group_x = group_id.x + group_base.
// - Replaces all 36 bindless descriptor waterfall loops (v_readfirstlane + v_cmpx_eq)
//   with native SM 6.6 NonUniformResourceIndex loads.
// - Replaces console Wave64 first-lane metadata broadcast + active-pixel count with
//   wave-agnostic WaveActive* intrinsics + ONE top-level uniform GroupMemoryBarrierWithGroupSync()
//   (1 barrier TOTAL across the entire shader, ZERO barriers inside ANY loop!).
// - Hoists 2x2 quad position & world-position coarse derivatives uniformly before the
//   decal loop and evaluates decal texture mip selection via exact analytical UV
//   gradients (SampleGrad when tile is fully active, SampleLevel 0 otherwise) with
//   ZERO divergent QuadReadLaneAt calls inside loops.
// - Preserves exact RDNA2 math: 24/24/16 quantized positions, 10-10/8-8 octahedral and
//   10-10-10 vertex normals, vertex-color alpha, sRGB<->linear, cotangent TBN, normal
//   quaternion rotation, 12-bit octahedral normal roundtrip, Toksvig specular AA, and
//   all 6 GBuffer UAV read-modify-writes.
// - Interface matches translated HostShader: b0 space0 (9 dwords: ud[1].x=tbl0,
//   ud[1].y=tbl1, group_base=ud[2].x=USER_GROUP_BASE), t252/t253 space1, s0 space0.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
    uint group_base;
};

SamplerState samp_0 : register(s0, space0); // 00000092 00c00000 14500000 00000000

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint MAX_BYTE = 2147483584u;

// Wave-agnostic cross-wave combine storage (1 wave on Wave64, 2 on Wave32, 4 on Wave16, 8 on Intel Arc SIMD8).
groupshared uint gs_in_bounds_cnt[8];
groupshared uint gs_active_cnt[8];
groupshared uint gs_first_gi[8];
groupshared uint3 gs_first_meta[8];

uint table_word(uint table_base, uint byte_off)
{
    return table_lists.Load(((table_base + byte_off) >> 5u) << 2u);
}

uint slot_shift(uint slot)
{
    return view_shifts.Load(min(slot, 2097151u) << 2u);
}

uint safe_byte_addr(uint sh, uint off)
{
    uint sum = off + sh;
    return min(sum < sh ? off : sum, MAX_BYTE);
}

uint2 cbv_load2(uint e, uint off)
{
    bool placed = (e >> 31u) != 0u;
    uint slot = min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT);
    uint addr = placed ? min((e << 4u) + off, MAX_BYTE) : min(off, MAX_BYTE);
    ByteAddressBuffer b = ResourceDescriptorHeap[slot];
    return b.Load2(addr);
}

uint srv_raw_load(uint slot, uint sh, uint off)
{
    ByteAddressBuffer b = ResourceDescriptorHeap[min(slot, NULL_SLOT)];
    return b.Load(safe_byte_addr(sh, off));
}

uint2 srv_raw_load2(uint slot, uint sh, uint off)
{
    ByteAddressBuffer b = ResourceDescriptorHeap[min(slot, NULL_SLOT)];
    return b.Load2(safe_byte_addr(sh, off));
}

uint3 srv_raw_load3(uint slot, uint sh, uint off)
{
    ByteAddressBuffer b = ResourceDescriptorHeap[min(slot, NULL_SLOT)];
    return b.Load3(safe_byte_addr(sh, off));
}

uint4 srv_raw_load4(uint slot, uint sh, uint off)
{
    ByteAddressBuffer b = ResourceDescriptorHeap[min(slot, NULL_SLOT)];
    return b.Load4(safe_byte_addr(sh, off));
}

uint uav_raw_load(uint slot, uint sh, uint off)
{
    RWByteAddressBuffer b = ResourceDescriptorHeap[min(slot, NULL_SLOT)];
    return b.Load(safe_byte_addr(sh, off));
}

uint4 uav_raw_load4(uint slot, uint sh, uint off)
{
    RWByteAddressBuffer b = ResourceDescriptorHeap[min(slot, NULL_SLOT)];
    return b.Load4(safe_byte_addr(sh, off));
}

Texture2D<uint4> tex_u4(uint slot)
{
    Texture2D<uint4> t = ResourceDescriptorHeap[min(slot, NULL_SLOT)];
    return t;
}

Texture2D<float4> tex_f4(uint slot)
{
    Texture2D<float4> t = ResourceDescriptorHeap[min(slot, NULL_SLOT)];
    return t;
}

Texture2D<float4> tex_heap_f4(uint raw_slot)
{
    Texture2D<float4> t = ResourceDescriptorHeap[min(raw_slot & 0x07ffffffu, TITLE_LIMIT)];
    return t;
}

RWTexture2D<float4> uav_f4(uint slot)
{
    RWTexture2D<float4> t = ResourceDescriptorHeap[min(slot, NULL_SLOT)];
    return t;
}

float fadd(float a, float b) { precise float r = a + b; return r; }
float fsub(float a, float b) { precise float r = a - b; return r; }
float fmad(float a, float b, float c) { precise float r = mad(a, b, c); return r; }
float mul_legacy(float a, float b) { precise float p = a * b; return (a == 0.0f || b == 0.0f) ? 0.0f : p; }
float mad_legacy(float a, float b, float c) { return fadd(mul_legacy(a, b), c); }
float rcp_(float a) { precise float r = 1.0f / a; return r; }
float rsq_(float a) { precise float r = rsqrt(a); return r; }
float sqrt_(float a) { precise float r = sqrt(a); return r; }
float exp2_(float a) { precise float r = exp2(a); return r; }
float log2_(float a) { precise float r = log2(a); return r; }
float vmax(float a, float b)
{
    precise float r = max(a, b);
    uint ia = asuint(a);
    uint ib = asuint(b);
    return ((ia | ib) & 0x7fffffffu) == 0u ? asfloat(ia & ib) : r;
}
float vmin(float a, float b)
{
    precise float r = min(a, b);
    uint ia = asuint(a);
    uint ib = asuint(b);
    return ((ia | ib) & 0x7fffffffu) == 0u ? asfloat(ia | ib) : r;
}

float3 decode_oct_normal(float ox, float oy)
{
    float z = fsub(fsub(1.0f, abs(ox)), abs(oy));
    float t = saturate(vmax(-z, -z));
    float x = fadd(ox >= 0.0f ? -t : t, ox);
    float y = fadd(oy >= 0.0f ? -t : t, oy);
    float len2 = fmad(z, z, fmad(x, x, mul_legacy(y, y)));
    float inv_l = rsq_(len2);
    return float3(mul_legacy(x, inv_l), mul_legacy(y, inv_l), mul_legacy(inv_l, z));
}

float srgb_to_linear_ch(float c)
{
    if (c > asfloat(0x3d25aee6u)) {
        float x = mul_legacy(asfloat(0x3f72a76fu), fadd(asfloat(0x3d6147aeu), c));
        return exp2_(mul_legacy(asfloat(0x4019999au), log2_(x)));
    }
    return mul_legacy(asfloat(0x3d9e8391u), c);
}

float linear_to_srgb_ch(float c)
{
    if (c > asfloat(0x3b4d2e1cu)) {
        float x = exp2_(mul_legacy(asfloat(0x3ed55555u), log2_(c)));
        return fmad(x, asfloat(0x3f870a3du), asfloat(0xbd6147aeu));
    }
    return mul_legacy(asfloat(0x414eb852u), c);
}

float4 sample_decal_2d(Texture2D<float4> t, float2 uv, float2 ddx_uv, float2 ddy_uv, bool use_grad)
{
    if (use_grad) {
        return t.SampleGrad(samp_0, uv, ddx_uv, ddy_uv);
    }
    return t.SampleLevel(samp_0, uv, 0.0f);
}

uint3 decode_triangle_indices(uint idx_buf_raw, uint tri_id)
{
    uint idx_slot = min(idx_buf_raw & 0x07ffffffu, TITLE_LIMIT);
    if ((idx_buf_raw & 0x80000000u) == 0u) {
        Buffer<uint> ib = ResourceDescriptorHeap[NonUniformResourceIndex(idx_slot)];
        uint base_idx = tri_id * 3u;
        return uint3(ib.Load(base_idx), ib.Load(base_idx + 1u), ib.Load(base_idx + 2u));
    }

    uint m_sh = slot_shift(idx_slot);
    ByteAddressBuffer mb = ResourceDescriptorHeap[NonUniformResourceIndex(idx_slot)];
    uint2 hdr01 = mb.Load2(safe_byte_addr(m_sh, 0u));
    uint table_base = ((hdr01.x << 4u) & 0x001ffff0u) | 12u;
    uint tri_desc = mb.Load(safe_byte_addr(m_sh, table_base + (tri_id << 2u)));

    uint meshlet_off = (tri_desc >> 17u) & 0x00007ff0u;
    uint2 m_hdr = mb.Load2(safe_byte_addr(m_sh, meshlet_off + 12u));
    uint v_base = ((m_hdr.x << 2u) & 0x00010000u) | (m_hdr.y & 0x0000ffffu);
    uint stream_base = table_base + (hdr01.y << 2u) + (v_base << 1u);

    uint addr0 = stream_base + ((tri_desc << 1u) & 0x000000feu);
    uint dw0 = mb.Load(safe_byte_addr(m_sh, addr0 & 0x7ffffffcu));
    uint i0 = ((addr0 >> 1u) & 1u) != 0u ? (dw0 >> 16u) : (dw0 & 0x0000ffffu);

    uint addr1 = stream_base + ((tri_desc >> 6u) & 0x000000feu);
    uint dw1 = mb.Load(safe_byte_addr(m_sh, addr1 & 0x7ffffffcu));
    uint i1 = ((addr1 >> 1u) & 1u) != 0u ? (dw1 >> 16u) : (dw1 & 0x0000ffffu);

    uint addr2 = stream_base + ((tri_desc >> 13u) & 0x000000feu);
    uint dw2 = mb.Load(safe_byte_addr(m_sh, addr2 & 0x7ffffffcu));
    uint i2 = ((addr2 >> 1u) & 1u) != 0u ? (dw2 >> 16u) : (dw2 & 0x0000ffffu);

    return uint3(i0, i1, i2);
}

float3 decode_quantized_pos(uint2 pk, float3 q_bias, float3 q_scale, uint q_swiz)
{
    uint q0 = pk.x >> 8u;
    uint q1 = ((pk.y & 0x0000ffffu) << 8u) | (pk.x & 0x000000ffu);
    uint q2 = pk.y >> 16u;

    float a = fmad(float(q0), q_scale.x, q_bias.x);
    float b = fmad(float(q1), q_scale.y, q_bias.y);
    float c = fmad(float(q2), q_scale.z, q_bias.z);

    if (q_swiz == 0u) {
        return float3(c, b, a);
    }
    if (q_swiz == 1u) {
        return float3(b, c, a);
    }
    return float3(a, b, c);
}

float3 fetch_vertex_pos(
    ByteAddressBuffer vb,
    uint v_sh,
    uint vtx_idx,
    uint pos_fmt,
    uint pos_stride,
    uint pos_off,
    float3 q_bias,
    float3 q_scale,
    uint q_swiz)
{
    uint elem_off = vtx_idx * pos_stride + pos_off;
    if (pos_fmt == 3u) {
        return asfloat(vb.Load3(safe_byte_addr(v_sh, elem_off)));
    }
    if (pos_fmt == 2u) {
        uint2 pk = vb.Load2(safe_byte_addr(v_sh, elem_off));
        return decode_quantized_pos(pk, q_bias, q_scale, q_swiz);
    }
    return float3(0.0f, 0.0f, 0.0f);
}

float3 fetch_vertex_normal(
    ByteAddressBuffer vb,
    uint v_sh,
    uint vtx_idx,
    uint nrm_fmt,
    uint nrm_stride,
    uint nrm_off)
{
    uint elem_off = vtx_idx * nrm_stride + nrm_off;
    if (nrm_fmt == 1u) {
        uint nw = vb.Load(safe_byte_addr(v_sh, elem_off));
        if ((nw & 0x80000000u) != 0u) {
            float ox = fmad(asfloat(0x3b002008u), float(nw & 0x000003ffu), -1.0f);
            float oy = fmad(asfloat(0x3b002008u), float((nw >> 10u) & 0x000003ffu), -1.0f);
            return decode_oct_normal(ox, oy);
        }
        float ox = fmad(asfloat(0x3c008081u), float(nw & 0x000000ffu), -1.0f);
        float oy = fmad(asfloat(0x3c008081u), float((nw >> 8u) & 0x000000ffu), -1.0f);
        return decode_oct_normal(ox, oy);
    }
    if (nrm_fmt == 7u) {
        uint nw = vb.Load(safe_byte_addr(v_sh, elem_off));
        float nx = fmad(asfloat(0x3b002008u), float(nw & 0x000003ffu), -1.0f);
        float ny = fmad(asfloat(0x3b002008u), float((nw >> 10u) & 0x000003ffu), -1.0f);
        float nz = fmad(asfloat(0x3b002008u), float((nw >> 20u) & 0x000003ffu), -1.0f);
        return float3(nx, ny, nz);
    }
    return float3(0.0f, 0.0f, 0.0f);
}

[numthreads(64, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint tbl0 = ud[1].x;
    uint tbl1 = ud[1].y;
    uint group_x = group_id.x + group_base;

    // Uniform tile coordinate load (Table 1 +0xa0, UAV stride 4).
    uint e_tile_coord = table_word(tbl1, 0xa0u);
    uint sh_tile_coord = slot_shift(e_tile_coord);
    uint tile_word = uav_raw_load(e_tile_coord, sh_tile_coord, group_x << 2u);
    if (tile_word == 0xffffffffu) {
        return;
    }

    // Hoist table words and raw shifts used across the tile.
    uint e_cb_cfg      = table_word(tbl1, 0x1a0u);
    uint e_cam_buf     = table_word(tbl1, 0x40u);
    uint e_vbuf        = table_word(tbl1, 0x60u);
    uint e_tile_mask   = table_word(tbl1, 0x80u);
    uint e_gb_norm_out = table_word(tbl1, 0xc0u);
    uint e_gb_spec     = table_word(tbl1, 0xe0u);
    uint e_gb_height   = table_word(tbl1, 0x100u);
    uint e_gb_emis     = table_word(tbl1, 0x120u);
    uint e_gb_norm_rgh = table_word(tbl1, 0x140u);
    uint e_gb_albedo   = table_word(tbl1, 0x160u);

    uint e_mat_lookup  = table_word(tbl0, 0x20u);
    uint e_tint_buf    = table_word(tbl0, 0x180u);
    uint e_decal_data  = table_word(tbl0, 0x220u);
    uint e_global_buf  = table_word(tbl0, 0x2e0u);
    uint e_decal_mat   = table_word(tbl0, 0x300u);
    uint e_obj_map     = table_word(tbl0, 0x3c0u);
    uint e_obj_buf     = table_word(tbl0, 0x500u);
    uint e_draw_buf    = table_word(tbl0, 0x560u);
    uint e_center_tex  = table_word(tbl0, 0x760u);
    uint e_depth_tex   = table_word(tbl0, 0x940u);
    uint e_geom_buf    = table_word(tbl0, 0xd80u);

    uint sh_cam_buf    = slot_shift(e_cam_buf);
    uint sh_tile_mask  = slot_shift(e_tile_mask);
    uint sh_mat_lookup = slot_shift(e_mat_lookup);
    uint sh_tint_buf   = slot_shift(e_tint_buf);
    uint sh_decal_data = slot_shift(e_decal_data);
    uint sh_global_buf = slot_shift(e_global_buf);
    uint sh_decal_mat  = slot_shift(e_decal_mat);
    uint sh_obj_map    = slot_shift(e_obj_map);
    uint sh_obj_buf    = slot_shift(e_obj_buf);
    uint sh_draw_buf   = slot_shift(e_draw_buf);
    uint sh_geom_buf   = slot_shift(e_geom_buf);

    uint2 screen_dim = cbv_load2(e_cb_cfg, 0x00u);
    uint2 mask_cfg   = cbv_load2(e_cb_cfg, 0x10u);

    // 2x2 quad Morton mapping inside the 8x8 tile (lanes 4*q+{0,1,2,3} form each 2x2 quad).
    uint local_x = ((gi >> 1u) & 6u) | (gi & 1u);
    uint local_y = ((gi >> 3u) & 0x1ffffffeu) | ((gi >> 1u) & 1u);
    uint tile_x = (tile_word << 3u) & 0x0007fff8u;
    uint tile_y = (tile_word >> 16u) << 3u;
    uint px = tile_x | local_x;
    uint py = tile_y + local_y;
    bool in_bounds = (px < screen_dim.x) && (py < screen_dim.y);

    // Uniform 128-bit reduced tile decal mask (Table 1 +0x80, UAV stride 16).
    uint4 tile_mask = uav_raw_load4(e_tile_mask, sh_tile_mask, group_x << 4u);

    // Camera parameters (Table 1 +0x40).
    float2 inv_res   = asfloat(srv_raw_load2(e_cam_buf, sh_cam_buf, 0x4cu));
    float4 cam_08    = asfloat(srv_raw_load4(e_cam_buf, sh_cam_buf, 0x08u));
    float4 cam_18    = asfloat(srv_raw_load4(e_cam_buf, sh_cam_buf, 0x18u));
    float4 cam_28    = asfloat(srv_raw_load4(e_cam_buf, sh_cam_buf, 0x28u));
    float2 depth_dim = asfloat(srv_raw_load2(e_cam_buf, sh_cam_buf, 0x44u));

    bool active_pixel = false;
    uint decal_obj_id = 0u;
    uint decal_slot = 0u;
    uint decal_sub = 0u;
    uint mat_lookup_idx = 0u;
    float vtx_alpha = 0.0f;
    float3 pos = float3(0.0f, 0.0f, 0.0f);
    float3 wpos = float3(0.0f, 0.0f, 0.0f);
    float3 vb_normal = float3(0.0f, 0.0f, 0.0f);
    float3 tri_n = float3(0.0f, 0.0f, 0.0f);
    float3 gb_albedo_lin = float3(0.0f, 0.0f, 0.0f);
    float gb_albedo_a = 0.0f;
    float3 gb_normal = float3(0.0f, 0.0f, 0.0f);
    float3 inv_tint = float3(0.0f, 0.0f, 0.0f);
    float3 albedo_minus_inv_tint = float3(0.0f, 0.0f, 0.0f);
    bool is_special_mat = false;

    if (in_bounds) {
        uint4 vb = tex_u4(e_vbuf).Load(int3(int(px), int(py), 0));
        if (vb.y != 0u) {
            uint draw_id = vb.y >> 16u;
            uint geom_idx = (vb.y & 0x0000ffffu) - 1u;

            uint geom_flags = uav_raw_load(e_geom_buf, sh_geom_buf, geom_idx * 12u + 8u);
            uint draw_w28 = srv_raw_load(e_draw_buf, sh_draw_buf, draw_id * 48u + 28u);
            uint draw_w32 = srv_raw_load(e_draw_buf, sh_draw_buf, draw_id * 48u + 32u);
            uint obj_lookup = draw_w32 & 0x0000ffffu;
            uint obj_id = srv_raw_load(e_obj_map, sh_obj_map, obj_lookup << 3u);

            uint shift_lo = firstbitlow(mask_cfg.x) & 31u;
            uint d_slot = (geom_flags & mask_cfg.x) >> shift_lo;

            if (obj_lookup != 0u && obj_id != 0xffffffffu && d_slot < 64u) {
                decal_obj_id = obj_id;
                decal_slot = d_slot;
                uint shift_hi = firstbitlow(mask_cfg.y) & 31u;
                decal_sub = (geom_flags & mask_cfg.y) >> shift_hi;
                mat_lookup_idx = draw_w28 >> 16u;

                // Reconstruct camera-relative world position from depth buffer.
                float fx = float(px);
                float fy = float(py);
                float ndc_x = fmad(fadd(fx, fx), inv_res.x, -1.0f);
                float ndc_y = fmad(-fadd(fy, fy), inv_res.y, 1.0f);
                uint depth_px = uint(depth_dim.x * (inv_res.x * fadd(0.5f, fx)));
                uint depth_py = uint(depth_dim.y * (inv_res.y * fadd(0.5f, fy)));
                float hw_depth = tex_f4(e_depth_tex).Load(int3(int(depth_px), int(depth_py), 0)).x;
                float lin_depth = mul_legacy(cam_08.x, rcp_(fsub(fadd(cam_08.y, 1.0f), hw_depth)));
                float ray_x = fmad(cam_08.z, ndc_x, fmad(cam_08.w, ndc_y, cam_18.x));
                float ray_y = fmad(cam_18.y, ndc_x, fmad(cam_18.z, ndc_y, cam_18.w));
                float ray_z = fmad(cam_28.x, ndc_x, fmad(cam_28.y, ndc_y, cam_28.z));
                wpos = float3(
                    mul_legacy(lin_depth, ray_x),
                    mul_legacy(lin_depth, ray_y),
                    mul_legacy(lin_depth, ray_z));

                // Decode 8-bit octahedral normal packed in top bytes of vb.z and vb.w.
                float vbo_x = fmad(asfloat(0x3c008081u), float(vb.z >> 24u), -1.0f);
                float vbo_y = fmad(asfloat(0x3c008081u), float(vb.w >> 24u), -1.0f);
                vb_normal = decode_oct_normal(vbo_x, vbo_y);

                // Unpack barycentrics and decode triangle indices.
                float inv24 = asfloat(0x33800001u);
                float b0_raw = float(vb.z & 0x00ffffffu);
                float b1_raw = float(vb.w & 0x00ffffffu);
                float bary0 = saturate(mul_legacy(inv24, b0_raw));
                float bary1 = saturate(mul_legacy(inv24, b1_raw));
                float bary2 = fsub(saturate(mad_legacy(-b0_raw, inv24, 1.0f)), bary1);

                uint idx_buf_raw = uav_raw_load(e_geom_buf, sh_geom_buf, geom_idx * 12u + 0u);
                uint vtx_buf_raw = uav_raw_load(e_geom_buf, sh_geom_buf, geom_idx * 12u + 4u);
                uint tri_id = vb.x & 0x0007ffffu;
                uint3 vidx = decode_triangle_indices(idx_buf_raw, tri_id);

                uint vtx_slot = min(vtx_buf_raw & 0x07ffffffu, TITLE_LIMIT);
                uint v_sh = slot_shift(vtx_slot);
                ByteAddressBuffer vbuf = ResourceDescriptorHeap[NonUniformResourceIndex(vtx_slot)];

                // Position stream (offset 0).
                uint pos_desc = vbuf.Load(safe_byte_addr(v_sh, 0u));
                uint pos_fmt = pos_desc & 31u;
                uint pos_stride = (pos_desc >> 3u) & 60u;
                uint pos_off = (pos_desc >> 7u) & 0x01fffffcu;

                float3 q_bias = float3(0.0f, 0.0f, 0.0f);
                float3 q_scale = float3(0.0f, 0.0f, 0.0f);
                uint q_swiz = 0u;
                if (pos_fmt == 2u) {
                    uint4 hdr96 = vbuf.Load4(safe_byte_addr(v_sh, 96u));
                    q_bias = asfloat(hdr96.xyz);
                    q_swiz = hdr96.w;
                    q_scale = asfloat(vbuf.Load3(safe_byte_addr(v_sh, 112u)));
                }

                float3 p0 = fetch_vertex_pos(vbuf, v_sh, vidx.x, pos_fmt, pos_stride, pos_off, q_bias, q_scale, q_swiz);
                float3 p1 = fetch_vertex_pos(vbuf, v_sh, vidx.y, pos_fmt, pos_stride, pos_off, q_bias, q_scale, q_swiz);
                float3 p2 = fetch_vertex_pos(vbuf, v_sh, vidx.z, pos_fmt, pos_stride, pos_off, q_bias, q_scale, q_swiz);

                // Normal stream (offset 8).
                uint nrm_desc = vbuf.Load(safe_byte_addr(v_sh, 8u));
                uint nrm_fmt = nrm_desc & 31u;
                uint nrm_stride = (nrm_desc >> 3u) & 60u;
                uint nrm_off = (nrm_desc >> 7u) & 0x01fffffcu;

                float3 n0 = fetch_vertex_normal(vbuf, v_sh, vidx.x, nrm_fmt, nrm_stride, nrm_off);
                float3 n1 = fetch_vertex_normal(vbuf, v_sh, vidx.y, nrm_fmt, nrm_stride, nrm_off);
                float3 n2 = fetch_vertex_normal(vbuf, v_sh, vidx.z, nrm_fmt, nrm_stride, nrm_off);

                pos = float3(
                    fmad(p2.x, bary2, fmad(p1.x, bary1, mul_legacy(p0.x, bary0))),
                    fmad(p2.y, bary2, fmad(p1.y, bary1, mul_legacy(p0.y, bary0))),
                    fmad(p2.z, bary2, fmad(p1.z, bary1, mul_legacy(p0.z, bary0))));

                float3 tri_n_raw = float3(
                    fmad(n2.x, bary2, fmad(n1.x, bary1, mul_legacy(n0.x, bary0))),
                    fmad(n2.y, bary2, fmad(n1.y, bary1, mul_legacy(n0.y, bary0))),
                    fmad(n2.z, bary2, fmad(n1.z, bary1, mul_legacy(n0.z, bary0))));

                // Vertex decal-mask alpha stream (offset 4; console reads vertex vidx.x for all 3 corners).
                uint mask_desc = vbuf.Load(safe_byte_addr(v_sh, 4u));
                uint m_fmt = mask_desc & 31u;
                uint m_stride = (mask_desc >> 3u) & 60u;
                uint m_off = (mask_desc >> 7u) & 0x01fffffcu;
                float a0 = 0.0f;
                if (m_fmt == 6u) {
                    uint mw = vbuf.Load(safe_byte_addr(v_sh, vidx.x * m_stride + m_off));
                    a0 = mul_legacy(asfloat(0x3b808081u), float(mw >> 24u));
                } else if (m_fmt == 4u) {
                    a0 = asfloat(vbuf.Load(safe_byte_addr(v_sh, vidx.x * m_stride + m_off + 12u)));
                }
                vtx_alpha = fmad(a0, bary2, fmad(a0, bary1, mul_legacy(a0, bary0)));

                if (vtx_alpha > 0.0f) {
                    active_pixel = true;

                    float tn_len2 = fmad(tri_n_raw.z, tri_n_raw.z, fmad(tri_n_raw.x, tri_n_raw.x, mul_legacy(tri_n_raw.y, tri_n_raw.y)));
                    float tn_rsq = rsq_(tn_len2);
                    tri_n = float3(
                        mul_legacy(tn_rsq, tri_n_raw.x),
                        mul_legacy(tn_rsq, tri_n_raw.y),
                        mul_legacy(tn_rsq, tri_n_raw.z));

                    uint2 pix = uint2(px, py);
                    float4 gb_alb = uav_f4(e_gb_albedo)[pix];
                    gb_albedo_a = gb_alb.a;
                    gb_albedo_lin = float3(
                        srgb_to_linear_ch(gb_alb.r),
                        srgb_to_linear_ch(gb_alb.g),
                        srgb_to_linear_ch(gb_alb.b));

                    uint mat_byte = uint(mul_legacy(255.0f, gb_alb.a));
                    uint mat_id = mat_byte & 31u;
                    is_special_mat = (mat_id == 21u) || (mat_id == 22u) || (mat_id == 29u);

                    float4 gb_nr = uav_f4(e_gb_norm_rgh)[pix];
                    uint nb0 = uint(mul_legacy(255.0f, gb_nr.y));
                    uint nb1 = uint(mul_legacy(255.0f, gb_nr.z));
                    uint nb2 = uint(mul_legacy(255.0f, gb_nr.w));
                    uint npk = (nb2 << 16u) | (nb1 << 8u) | nb0;
                    float nox = fmad(asfloat(0x3a000801u), float(npk & 0x00000fffu), -1.0f);
                    float noy = fmad(asfloat(0x3a000801u), float((npk >> 12u) & 0x00000fffu), -1.0f);
                    gb_normal = decode_oct_normal(nox, noy);

                    uint tint_idx = srv_raw_load(e_mat_lookup, sh_mat_lookup, mat_lookup_idx * 416u + 356u);
                    float3 surf_tint = asfloat(srv_raw_load3(e_tint_buf, sh_tint_buf, tint_idx * 60u));
                    inv_tint = float3(rcp_(surf_tint.x), rcp_(surf_tint.y), rcp_(surf_tint.z));
                    albedo_minus_inv_tint = float3(
                        fsub(gb_albedo_lin.x, inv_tint.x),
                        fsub(gb_albedo_lin.y, inv_tint.y),
                        fsub(gb_albedo_lin.z, inv_tint.z));
                }
            }
        }
    }

    // Clear pos / wpos on inactive lanes so uniform quad derivatives match RDNA2 ds_swizzle_b32.
    if (!active_pixel) {
        pos = float3(0.0f, 0.0f, 0.0f);
        wpos = float3(0.0f, 0.0f, 0.0f);
    }

    // Hoist uniform 2x2 quad coarse derivatives completely outside the decal loop.
    float3 pos_q0 = QuadReadLaneAt(pos, 0);
    float3 ddx_pos = float3(
        fsub(QuadReadLaneAt(pos.x, 1), pos_q0.x),
        fsub(QuadReadLaneAt(pos.y, 1), pos_q0.y),
        fsub(QuadReadLaneAt(pos.z, 1), pos_q0.z));
    float3 ddy_pos = float3(
        fsub(QuadReadLaneAt(pos.x, 2), pos_q0.x),
        fsub(QuadReadLaneAt(pos.y, 2), pos_q0.y),
        fsub(QuadReadLaneAt(pos.z, 2), pos_q0.z));

    float3 wpos_q0 = QuadReadLaneAt(wpos, 0);
    float3 ddx_wpos = float3(
        fsub(QuadReadLaneAt(wpos.x, 1), wpos_q0.x),
        fsub(QuadReadLaneAt(wpos.y, 1), wpos_q0.y),
        fsub(QuadReadLaneAt(wpos.z, 1), wpos_q0.z));
    float3 ddy_wpos = float3(
        fsub(QuadReadLaneAt(wpos.x, 2), wpos_q0.x),
        fsub(QuadReadLaneAt(wpos.y, 2), wpos_q0.y),
        fsub(QuadReadLaneAt(wpos.z, 2), wpos_q0.z));

    // ---- Top-level Wave-Agnostic 64-Lane Metadata & Active-Count Combine (ONLY BARRIER IN SHADER!) ----
    uint wave_lanes = max(WaveGetLaneCount(), 8u);
    uint num_waves = min(64u / wave_lanes, 8u);
    uint wave_id = min(gi / wave_lanes, 7u);

    uint w_ib_cnt = WaveActiveCountBits(in_bounds);
    uint w_act_cnt = WaveActiveCountBits(active_pixel);
    uint w_first = WaveActiveMin(active_pixel ? gi : 64u);

    if (WaveIsFirstLane()) {
        gs_in_bounds_cnt[wave_id] = w_ib_cnt;
        gs_active_cnt[wave_id] = w_act_cnt;
        gs_first_gi[wave_id] = w_first;
    }
    // Race-free single-writer metadata publish: `w_first` is wave-uniform, so exactly one lane writes.
    if (w_first < 64u) {
        if (gi == w_first) {
            gs_first_meta[wave_id] = uint3(decal_obj_id, decal_slot, decal_sub);
        }
    } else if (WaveIsFirstLane()) {
        gs_first_meta[wave_id] = uint3(0u, 0u, 0u);
    }

    // Barrier 1 (sole barrier in entire shader; top-level uniform).
    GroupMemoryBarrierWithGroupSync();

    uint total_in_bounds = 0u;
    uint total_active = 0u;
    uint best_gi = 64u;
    uint3 tile_meta = uint3(0u, 0u, 0u);
    for (uint w = 0u; w < num_waves; ++w) {
        total_in_bounds += gs_in_bounds_cnt[w];
        total_active += gs_active_cnt[w];
        uint fgi = gs_first_gi[w];
        if (fgi < best_gi) {
            best_gi = fgi;
            tile_meta = gs_first_meta[w];
        }
    }

    if (total_active == 0u) {
        return;
    }

    bool all_active = (total_active == total_in_bounds);

    uint t_obj_id = tile_meta.x;
    uint t_slot   = tile_meta.y;
    uint t_sub    = tile_meta.z;

    uint obj_base = t_obj_id * 0x5c0u;
    uint4 obj_cand_mask = srv_raw_load4(e_obj_buf, sh_obj_buf, obj_base + 0x1c0u + (t_slot << 4u));
    uint decal_base = srv_raw_load(e_obj_buf, sh_obj_buf, obj_base + 0xa0u);
    float4 q_origin = asfloat(srv_raw_load4(e_obj_buf, sh_obj_buf, obj_base + 0x80u));
    float4 q_extent = asfloat(srv_raw_load4(e_obj_buf, sh_obj_buf, obj_base + 0x90u));
    float obj_weight_override = asfloat(srv_raw_load(e_obj_buf, sh_obj_buf, obj_base + 0xc0u + (t_slot << 2u)));

    float q_scale_x = mul_legacy(asfloat(0x3a001002u), q_extent.x);
    float q_scale_y = mul_legacy(asfloat(0x3a802008u), q_extent.y);
    float q_scale_z = mul_legacy(asfloat(0x3a001002u), q_extent.z);

    uint sub_base = t_sub * 0x5cu;
    float sub_not_one = (t_sub != 1u) ? 1.0f : 0.0f;

    uint4 active_mask = tile_mask & obj_cand_mask;
    Texture2D<uint4> center_tex = tex_u4(e_center_tex);

    // Precompute cotangent perpendiculars once (depend only on wpos derivatives and vb_normal).
    float3 dp1_perp = float3(
        fmad(ddx_wpos.y, vb_normal.z, -mul_legacy(ddx_wpos.z, vb_normal.y)),
        fmad(ddx_wpos.z, vb_normal.x, -mul_legacy(ddx_wpos.x, vb_normal.z)),
        fmad(ddx_wpos.x, vb_normal.y, -mul_legacy(ddx_wpos.y, vb_normal.x)));
    float3 dp2_perp = float3(
        fmad(ddy_wpos.z, vb_normal.y, -mul_legacy(ddy_wpos.y, vb_normal.z)),
        fmad(ddy_wpos.x, vb_normal.z, -mul_legacy(ddy_wpos.z, vb_normal.x)),
        fmad(ddy_wpos.y, vb_normal.x, -mul_legacy(ddy_wpos.x, vb_normal.y)));

    // Per-pixel decal accumulators.
    float3 acc_albedo = gb_albedo_lin;
    float acc_trans_rgb = 1.0f;
    float acc_metallic = 0.0f;
    float acc_roughness = 0.0f;
    float acc_trans_rm = 1.0f;
    float acc_min_ao = 1.0f;
    float3 acc_normal = float3(0.0f, 0.0f, 0.0f);
    float acc_trans_n = 1.0f;

    // ---- Uniform 128-Bit Active Decal Loop (ZERO barriers, ZERO LDS!) ----
    for (uint word_i = 0u; word_i < 4u; ++word_i) {
        uint word_mask = (word_i == 0u) ? active_mask.x
                       : (word_i == 1u) ? active_mask.y
                       : (word_i == 2u) ? active_mask.z
                       : active_mask.w;

        while (word_mask != 0u) {
            uint bit = firstbitlow(word_mask);
            word_mask ^= (1u << bit);
            uint decal_bit = (word_i << 5u) + bit;
            uint d_byte = (decal_base + decal_bit) * 420u;

            float tex_x_f = asfloat(srv_raw_load(e_decal_data, sh_decal_data, d_byte + 0u));
            float d_radius_scale = asfloat(srv_raw_load(e_decal_data, sh_decal_data, d_byte + 12u));
            uint4 d_hdr_a0 = srv_raw_load4(e_decal_data, sh_decal_data, d_byte + sub_base + 0xa0u);
            uint4 d_hdr_b0 = srv_raw_load4(e_decal_data, sh_decal_data, d_byte + sub_base + 0xb0u);
            uint4 d_hdr_c0 = srv_raw_load4(e_decal_data, sh_decal_data, d_byte + sub_base + 0xc0u);
            uint4 d_hdr_d0 = srv_raw_load4(e_decal_data, sh_decal_data, d_byte + sub_base + 0xd0u);

            uint q_pos = center_tex.Load(int3(int(tex_x_f), int(t_obj_id), 0)).x;
            float qy = fadd(0.5f, float((q_pos >> 11u) & 0x000003ffu));
            float qx = fadd(0.5f, float(q_pos >> 21u));
            float qz = fadd(0.5f, float(q_pos & 0x000007ffu));

            float3 d_center = float3(
                fmad(q_scale_x, qx, q_origin.x),
                fmad(q_scale_y, qy, q_origin.y),
                fmad(q_scale_z, qz, q_origin.z));

            float d_radius = fmad(f16tof32(d_hdr_c0.x & 0x0000ffffu), d_radius_scale, 0.0f);
            float inv_d_radius = rcp_(d_radius);

            float3 rel = float3(
                fsub(pos.x, d_center.x),
                fsub(pos.y, d_center.y),
                fsub(pos.z, d_center.z));
            float3 rel_n = float3(
                mul_legacy(rel.x, inv_d_radius),
                mul_legacy(rel.y, inv_d_radius),
                mul_legacy(rel.z, inv_d_radius));
            float dist2 = fmad(rel_n.z, rel_n.z, fmad(rel_n.x, rel_n.x, mul_legacy(rel_n.y, rel_n.y)));

            bool hit_sphere = active_pixel && (dist2 < 1.0f);
            if (!WaveActiveAnyTrue(hit_sphere)) {
                continue;
            }

            if (hit_sphere) {
                uint d_mat_id = srv_raw_load(e_decal_data, sh_decal_data, d_byte + sub_base + 0x90u);
                float4 proj_u = asfloat(srv_raw_load4(e_decal_data, sh_decal_data, d_byte + 32u));
                float4 proj_v = asfloat(srv_raw_load4(e_decal_data, sh_decal_data, d_byte + 48u));
                float4 uv_org_scl = asfloat(srv_raw_load4(e_decal_data, sh_decal_data, d_byte + sub_base + 0xdcu));
                uint atlas_pack = srv_raw_load(e_decal_data, sh_decal_data, d_byte + sub_base + 0x98u);

                uint4 mat_w0 = srv_raw_load4(e_decal_mat, sh_decal_mat, (d_mat_id << 5u) + 0u);
                uint4 mat_w1 = srv_raw_load4(e_decal_mat, sh_decal_mat, (d_mat_id << 5u) + 16u);

                float3 p_origin = float3(
                    fmad(uv_org_scl.x, proj_v.x, fmad(-uv_org_scl.y, proj_u.x, d_center.x)),
                    fmad(uv_org_scl.x, proj_v.y, fmad(-uv_org_scl.y, proj_u.y, d_center.y)),
                    fmad(uv_org_scl.x, proj_v.z, fmad(-uv_org_scl.y, proj_u.z, d_center.z)));

                float3 dp = float3(fsub(pos.x, p_origin.x), fsub(pos.y, p_origin.y), fsub(pos.z, p_origin.z));
                float3 dp_dx = float3(fadd(dp.x, ddx_pos.x), fadd(dp.y, ddx_pos.y), fadd(dp.z, ddx_pos.z));
                float3 dp_dy = float3(fadd(dp.x, ddy_pos.x), fadd(dp.y, ddy_pos.y), fadd(dp.z, ddy_pos.z));

                float raw_u = fmad(proj_u.z, dp.z, fmad(proj_u.x, dp.x, mul_legacy(proj_u.y, dp.y)));
                float raw_v = fmad(proj_v.z, -dp.z, -fmad(proj_v.x, dp.x, mul_legacy(proj_v.y, dp.y)));
                float u_clamped = saturate(mul_legacy(raw_u, uv_org_scl.z));
                float v_clamped = saturate(mul_legacy(uv_org_scl.w, raw_v));

                float raw_u_dx = fmad(proj_u.z, dp_dx.z, fmad(proj_u.x, dp_dx.x, mul_legacy(proj_u.y, dp_dx.y)));
                float raw_v_dx = fmad(proj_v.z, dp_dx.z, fmad(proj_v.x, dp_dx.x, mul_legacy(proj_v.y, dp_dx.y)));
                float raw_u_dy = fmad(proj_u.z, dp_dy.z, fmad(proj_u.x, dp_dy.x, mul_legacy(proj_u.y, dp_dy.y)));
                float raw_v_dy = fmad(proj_v.z, dp_dy.z, fmad(proj_v.x, dp_dy.x, mul_legacy(proj_v.y, dp_dy.y)));

                // Exact console TBN UV derivatives (0x0020ec..0x002104).
                float du_dx = fmad(raw_u_dx, uv_org_scl.z, -u_clamped);
                float dv_dx = fmad(-uv_org_scl.w, raw_v_dx, -v_clamped);
                float du_dy = fmad(raw_u_dy, uv_org_scl.z, -u_clamped);
                float dv_dy = fmad(-uv_org_scl.w, raw_v_dy, -v_clamped);

                // Clamped-UV analytical gradients for SampleGrad (exact match to quad derivatives).
                float gu_dx = fsub(saturate(mul_legacy(raw_u_dx, uv_org_scl.z)), u_clamped);
                float gv_dx = fsub(saturate(mul_legacy(-uv_org_scl.w, raw_v_dx)), v_clamped);
                float gu_dy = fsub(saturate(mul_legacy(raw_u_dy, uv_org_scl.z)), u_clamped);
                float gv_dy = fsub(saturate(mul_legacy(-uv_org_scl.w, raw_v_dy)), v_clamped);

                uint a_bits = mat_w1.z & 31u;
                uint a_idx = atlas_pack & 0x000000ffu;
                uint a_row = a_idx >> a_bits;
                uint a_col = (a_bits == 0u) ? 0u : (a_idx & ((1u << a_bits) - 1u));
                float a_scale_u = mul_legacy(asfloat(0x3b808081u), float((mat_w1.z >> 16u) & 0x000000ffu));
                float a_scale_v = mul_legacy(asfloat(0x3b808081u), float(mat_w1.z >> 24u));

                float2 atlas_uv = float2(
                    mul_legacy(a_scale_u, fadd(u_clamped, float(a_col & 0x000000ffu))),
                    mul_legacy(a_scale_v, fadd(v_clamped, float(a_row))));
                float2 atlas_ddx = float2(mul_legacy(gu_dx, a_scale_u), mul_legacy(gv_dx, a_scale_v));
                float2 atlas_ddy = float2(mul_legacy(gu_dy, a_scale_u), mul_legacy(gv_dy, a_scale_v));

                // Sample albedo texture (mat_w0.x).
                float4 albedo_s = sample_decal_2d(tex_heap_f4(mat_w0.x), atlas_uv, atlas_ddx, atlas_ddy, all_active);

                // Sample mask atlas (mat_w1.x) or fall back to albedo alpha.
                uint mask_flag0 = srv_raw_load(e_decal_data, sh_decal_data, d_byte + sub_base + 0x94u);
                bool use_mask_tex = ((mask_flag0 & 1u) == 0u);

                uint m_bits = mat_w1.w & 31u;
                uint m_col_mask = (1u << m_bits) - 1u;
                float m_scale_u = mul_legacy(asfloat(0x3b808081u), float((mat_w1.w >> 16u) & 0x000000ffu));
                float m_scale_v = mul_legacy(asfloat(0x3b808081u), float(mat_w1.w >> 24u));
                float2 mask_ddx = float2(mul_legacy(gu_dx, m_scale_u), mul_legacy(gv_dx, m_scale_v));
                float2 mask_ddy = float2(mul_legacy(gu_dy, m_scale_u), mul_legacy(gv_dy, m_scale_v));

                Texture2D<float4> mask_tex = tex_heap_f4(mat_w1.x);

                float mask0_raw = albedo_s.a;
                if (use_mask_tex) {
                    uint m_idx0 = (atlas_pack >> 8u) & 0x000000ffu;
                    float2 m0_uv = float2(
                        mul_legacy(m_scale_u, fadd(u_clamped, float((m_idx0 & m_col_mask) & 0x000000ffu))),
                        mul_legacy(m_scale_v, fadd(v_clamped, float(m_idx0 >> m_bits))));
                    mask0_raw = sample_decal_2d(mask_tex, m0_uv, mask_ddx, mask_ddy, all_active).x;
                }

                float m0_width = f16tof32(d_hdr_b0.x & 0x0000ffffu);
                float m0_lo = f16tof32(d_hdr_b0.x >> 16u);
                float m0_hi = f16tof32(d_hdr_b0.y & 0x0000ffffu);
                float m0 = saturate(mul_legacy(fadd(fadd(-1.0f, m0_width), mask0_raw), rcp_(m0_width)));
                m0 = saturate(mul_legacy(fsub(m0, m0_lo), rcp_(fsub(m0_hi, m0_lo))));

                float m1 = 1.0f;
                float m1_enable = f16tof32(d_hdr_b0.w >> 16u);
                if (m1_enable != 0.0f) {
                    uint m_idx1 = (atlas_pack >> 16u) & 0x000000ffu;
                    float2 m1_uv = float2(
                        mul_legacy(m_scale_u, fadd(u_clamped, float((m_idx1 & m_col_mask) & 0x000000ffu))),
                        mul_legacy(m_scale_v, fadd(v_clamped, float(m_idx1 >> m_bits))));
                    float mask1_raw = sample_decal_2d(mask_tex, m1_uv, mask_ddx, mask_ddy, all_active).x;

                    float m1_width = f16tof32(d_hdr_b0.z & 0x0000ffffu);
                    float m1_lo = f16tof32(d_hdr_b0.z >> 16u);
                    float m1_hi = f16tof32(d_hdr_b0.w & 0x0000ffffu);
                    m1 = saturate(mul_legacy(fadd(fadd(m1_width, -1.0f), mask1_raw), rcp_(m1_width)));
                    m1 = saturate(mul_legacy(fsub(m1, m1_lo), rcp_(fsub(m1_hi, m1_lo))));
                }
                float mask01 = mul_legacy(m1, m0);

                float mask2_raw = albedo_s.a;
                if (use_mask_tex) {
                    uint m_idx2 = atlas_pack >> 24u;
                    float2 m2_uv = float2(
                        mul_legacy(m_scale_u, fadd(u_clamped, float((m_idx2 & m_col_mask) & 0x000000ffu))),
                        mul_legacy(m_scale_v, fadd(v_clamped, float(m_idx2 >> m_bits))));
                    mask2_raw = sample_decal_2d(mask_tex, m2_uv, mask_ddx, mask_ddy, all_active).x;
                }

                float er1_thr = f16tof32(d_hdr_c0.y & 0x0000ffffu);
                float er_str = f16tof32(d_hdr_c0.w >> 16u);
                float er1 = 1.0f;
                if (!(er1_thr <= mul_legacy(asfloat(0x3f733333u), er1_thr))) {
                    er1 = saturate(mul_legacy(fsub(er1_thr, mask2_raw), rcp_(mul_legacy(asfloat(0x3d4cccd0u), er1_thr))));
                }
                float fade1 = fmad(-er1, er_str, 1.0f);

                uint4 d_hdr_10 = srv_raw_load4(e_decal_data, sh_decal_data, d_byte + 16u);
                float3 d_facing_dir = asfloat(d_hdr_10.xyz);
                uint d_flags = d_hdr_10.w;

                float normal_w_scale = f16tof32(d_hdr_c0.w & 0x0000ffffu);
                if ((d_flags & 8u) != 0u) {
                    normal_w_scale = mul_legacy(obj_weight_override, normal_w_scale);
                }

                // Sample RM (mat_w0.z) and Decal Normal (mat_w0.y).
                float2 rm_s = sample_decal_2d(tex_heap_f4(mat_w0.z), atlas_uv, atlas_ddx, atlas_ddy, all_active).xy;
                float d_metallic = saturate(fadd(f16tof32(d_hdr_a0.z & 0x0000ffffu), rm_s.x));
                float d_roughness = saturate(fadd(f16tof32(d_hdr_a0.z >> 16u), rm_s.y));

                float2 dn_s = sample_decal_2d(tex_heap_f4(mat_w0.y), atlas_uv, atlas_ddx, atlas_ddy, all_active).xy;
                float dn_x = fmad(dn_s.x, 2.0f, -1.0f);
                float dn_y = fmad(dn_s.y, 2.0f, -1.0f);

                float sphere_fade = saturate(mad_legacy(asfloat(0x4036db6eu), -fadd(asfloat(0xbf266666u), dist2), 1.0f));
                float base_alpha = mul_legacy(
                    mul_legacy(mul_legacy(albedo_s.a, f16tof32(d_hdr_b0.y >> 16u)), mask01),
                    sphere_fade);

                // Cotangent TBN normal perturbation.
                float3 T = float3(
                    fmad(dp2_perp.x, du_dx, mul_legacy(dp1_perp.x, du_dy)),
                    fmad(dp2_perp.y, du_dx, mul_legacy(dp1_perp.y, du_dy)),
                    fmad(dp2_perp.z, du_dx, mul_legacy(dp1_perp.z, du_dy)));
                float3 B = float3(
                    fmad(dp2_perp.x, dv_dx, mul_legacy(dp1_perp.x, dv_dy)),
                    fmad(dp2_perp.y, dv_dx, mul_legacy(dp1_perp.y, dv_dy)),
                    fmad(dp2_perp.z, dv_dx, mul_legacy(dp1_perp.z, dv_dy)));

                float t_len2 = fmad(T.z, T.z, fmad(T.x, T.x, mul_legacy(T.y, T.y)));
                float b_len2 = fmad(B.z, B.z, fmad(B.x, B.x, mul_legacy(B.y, B.y)));
                float invmax = rsq_(vmax(t_len2, b_len2));
                if (isinf(invmax)) {
                    invmax = 0.0f;
                }

                float n_strength = f16tof32(d_hdr_d0.x & 0x0000ffffu);
                float dn_z = sqrt_(vmax(asfloat(0x38d1b717u), fmad(-dn_x, dn_x, fmad(-dn_y, dn_y, 1.0f))));
                dn_z = vmax(asfloat(0x38d1b717u), mul_legacy(dn_z, mask01));
                float dn_xs = mul_legacy(dn_x, n_strength);
                float dn_ys = mul_legacy(dn_y, n_strength);

                float3 pert_n = float3(
                    fmad(dn_z, vb_normal.x, fmad(dn_ys, mul_legacy(invmax, B.x), mul_legacy(mul_legacy(T.x, dn_xs), invmax))),
                    fmad(dn_z, vb_normal.y, fmad(dn_ys, mul_legacy(invmax, B.y), mul_legacy(mul_legacy(T.y, dn_xs), invmax))),
                    fmad(dn_z, vb_normal.z, fmad(dn_ys, mul_legacy(invmax, B.z), mul_legacy(mul_legacy(T.z, dn_xs), invmax))));
                float pn_rsq = rsq_(fmad(pert_n.z, pert_n.z, fmad(pert_n.x, pert_n.x, mul_legacy(pert_n.y, pert_n.y))));
                float3 decal_n = float3(
                    mul_legacy(pn_rsq, pert_n.x),
                    mul_legacy(pn_rsq, pert_n.y),
                    mul_legacy(pn_rsq, pert_n.z));

                // Facing angle attenuation.
                float ndot = saturate(fmad(d_facing_dir.z, tri_n.z, fmad(d_facing_dir.x, tri_n.x, mul_legacy(d_facing_dir.y, tri_n.y))));
                float facing_fade = saturate(fadd(ndot, ndot));
                base_alpha = mul_legacy(base_alpha, facing_fade);

                // Albedo tinting and color blend.
                uint d_tint_u8 = srv_raw_load(e_decal_data, sh_decal_data, d_byte + 0x8cu);
                float3 mul_rgb = float3(
                    mul_legacy(mul_legacy(asfloat(0x3b808081u), f16tof32(d_hdr_a0.x & 0x0000ffffu)), albedo_s.r),
                    mul_legacy(mul_legacy(asfloat(0x3b808081u), f16tof32(d_hdr_a0.x >> 16u)), albedo_s.g),
                    mul_legacy(mul_legacy(asfloat(0x3b808081u), f16tof32(d_hdr_a0.y & 0x0000ffffu)), albedo_s.b));
                float3 base_rgb = float3(
                    mul_legacy(mul_rgb.r, float(d_tint_u8 & 0x000000ffu)),
                    mul_legacy(mul_rgb.g, float((d_tint_u8 >> 8u) & 0x000000ffu)),
                    mul_legacy(mul_rgb.b, float((d_tint_u8 >> 16u) & 0x000000ffu)));

                float3 tint_col = float3(
                    mul_legacy(asfloat(0x3b808081u), float(d_hdr_d0.z & 0x000000ffu)),
                    mul_legacy(asfloat(0x3b808081u), float((d_hdr_d0.z >> 8u) & 0x000000ffu)),
                    mul_legacy(asfloat(0x3b808081u), float((d_hdr_d0.z >> 16u) & 0x000000ffu)));
                float tint_w = mul_legacy(asfloat(0x3b808081u), float(d_hdr_d0.z >> 24u));
                float3 decal_rgb = float3(
                    fmad(tint_w, fsub(tint_col.r, base_rgb.r), base_rgb.r),
                    fmad(tint_w, fsub(tint_col.g, base_rgb.g), base_rgb.g),
                    fmad(tint_w, fsub(tint_col.b, base_rgb.b), base_rgb.b));

                float rm_scale = f16tof32(d_hdr_c0.z >> 16u);
                float decal_rough = mul_legacy(d_roughness, rm_scale);
                float decal_metal = mul_legacy(d_metallic, rm_scale);
                float rm_alpha_pre = mul_legacy(base_alpha, rm_scale);
                float decal_alpha_n = mul_legacy(base_alpha, normal_w_scale);

                // Sample height/cutout texture (mat_w1.y).
                float h_s = sample_decal_2d(tex_heap_f4(mat_w1.y), atlas_uv, atlas_ddx, atlas_ddy, all_active).x;
                float one_minus_h = fsub(1.0f, h_s);

                float decal_ao = fmad(-mul_legacy(mask01, f16tof32(d_hdr_c0.y >> 16u)), fade1, 1.0f);
                float decal_alpha_rm = ((d_flags & 16u) != 0u) ? mul_legacy(one_minus_h, rm_alpha_pre) : rm_alpha_pre;
                float decal_alpha_rgb = mul_legacy(
                    mul_legacy(
                        mul_legacy(f16tof32(d_hdr_c0.z & 0x0000ffffu), f16tof32(d_hdr_a0.y >> 16u)),
                        base_alpha),
                    one_minus_h);

                // Erosion factor 2 & underlying surface-luma albedo modulation.
                float er2_thr = f16tof32(d_hdr_d0.y >> 16u);
                float er2 = 1.0f;
                if (!(er2_thr <= mul_legacy(asfloat(0x3f733333u), er2_thr))) {
                    er2 = saturate(mul_legacy(fsub(er2_thr, mask2_raw), rcp_(mul_legacy(asfloat(0x3d4cccd0u), er2_thr))));
                }
                float fade2 = fmad(-fmad(-er2, er_str, 1.0f), mask01, 1.0f);
                float tint_t = mul_legacy(sub_not_one, fade2);

                uint2 d_12c = srv_raw_load2(e_decal_data, sh_decal_data, d_byte + 0x12cu);
                float s0_hi = f16tof32(d_12c.x >> 16u);
                float s1_lo = f16tof32(d_12c.y & 0x0000ffffu);
                float mod_denom = fmad(tint_t, fsub(f16tof32(d_hdr_d0.x >> 16u), s0_hi), s0_hi);
                float mod_base = fmad(tint_t, fsub(f16tof32(d_hdr_d0.y & 0x0000ffffu), s1_lo), s1_lo);

                if (mod_denom > 0.0f) {
                    float bc_g = fmad(tint_t, albedo_minus_inv_tint.g, inv_tint.g);
                    float bc_r = fmad(tint_t, albedo_minus_inv_tint.r, inv_tint.r);
                    float bc_b = fmad(tint_t, albedo_minus_inv_tint.b, inv_tint.b);
                    float luma = saturate(fmad(
                        asfloat(0x3d93a92au),
                        bc_b,
                        fmad(asfloat(0x3e59999au), bc_r, mul_legacy(asfloat(0x3f372474u), bc_g))));
                    float k = fmad(saturate(mul_legacy(rcp_(mod_denom), luma)), fsub(1.0f, mod_base), mod_base);
                    decal_rgb = float3(
                        mul_legacy(k, decal_rgb.r),
                        mul_legacy(k, decal_rgb.g),
                        mul_legacy(k, decal_rgb.b));
                }

                // Accumulate decal contribution into per-pixel blend state (0x001c38..0x001c90).
                acc_albedo = float3(
                    fmad(decal_alpha_rgb, fsub(decal_rgb.r, acc_albedo.r), acc_albedo.r),
                    fmad(decal_alpha_rgb, fsub(decal_rgb.g, acc_albedo.g), acc_albedo.g),
                    fmad(decal_alpha_rgb, fsub(decal_rgb.b, acc_albedo.b), acc_albedo.b));
                acc_trans_rgb = mul_legacy(fsub(1.0f, decal_alpha_rgb), acc_trans_rgb);

                acc_metallic = fmad(decal_alpha_rm, fsub(decal_metal, acc_metallic), acc_metallic);
                acc_roughness = fmad(decal_alpha_rm, fsub(decal_rough, acc_roughness), acc_roughness);
                acc_trans_rm = mul_legacy(fsub(1.0f, decal_alpha_rm), acc_trans_rm);

                acc_min_ao = vmin(acc_min_ao, decal_ao);

                acc_normal = float3(
                    fmad(decal_alpha_n, fsub(decal_n.x, acc_normal.x), acc_normal.x),
                    fmad(decal_alpha_n, fsub(decal_n.y, acc_normal.y), acc_normal.y),
                    fmad(decal_alpha_n, fsub(decal_n.z, acc_normal.z), acc_normal.z));
                acc_trans_n = mul_legacy(fsub(1.0f, decal_alpha_n), acc_trans_n);
            }
        }
    }

    // ---- Post-loop Normal Rotation, Specular AA (Toksvig), & 6 GBuffer UAV RMWs ----
    float w_albedo = mul_legacy(fsub(1.0f, acc_trans_rgb), vtx_alpha);
    float w_rm = mul_legacy(fsub(1.0f, acc_trans_rm), vtx_alpha);
    float w_norm = mul_legacy(fsub(1.0f, acc_trans_n), vtx_alpha);
    float w_ao = mul_legacy(acc_min_ao, vtx_alpha);
    float one_minus_w_ao = fsub(1.0f, w_ao);

    float3 norm_d = float3(0.0f, 0.0f, 0.0f);
    if (active_pixel) {
        float n_len2 = fmad(acc_normal.z, acc_normal.z, fmad(acc_normal.x, acc_normal.x, mul_legacy(acc_normal.y, acc_normal.y)));
        if (n_len2 > asfloat(0x3727c5acu)) {
            float rn = rsq_(n_len2);
            norm_d = float3(
                mul_legacy(rn, acc_normal.x),
                mul_legacy(rn, acc_normal.y),
                mul_legacy(rn, acc_normal.z));
        }

        // Shortest-arc quaternion rotation from vb_normal to gb_normal scaled by w_ao.
        float d_vg = fmad(vb_normal.z, gb_normal.z, fmad(vb_normal.x, gb_normal.x, mul_legacy(vb_normal.y, gb_normal.y)));
        float q_w_off = 0.0f;
        float3 q_axis = float3(0.0f, 0.0f, 0.0f);
        if (abs(fadd(-1.0f, d_vg)) >= asfloat(0x38d1b717u)) {
            float one_plus_d = fadd(1.0f, d_vg);
            float3 target_v = gb_normal;
            if (abs(one_plus_d) < asfloat(0x38d1b717u)) {
                bool z_dom = (abs(vb_normal.z) > abs(vb_normal.x)) && (abs(vb_normal.z) > abs(vb_normal.y));
                target_v = z_dom ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f);
            }
            q_w_off = fadd(-1.0f, one_plus_d);
            q_axis = float3(
                fmad(target_v.z, vb_normal.y, -mul_legacy(target_v.y, vb_normal.z)),
                fmad(target_v.x, vb_normal.z, -mul_legacy(target_v.z, vb_normal.x)),
                fmad(target_v.y, vb_normal.x, -mul_legacy(target_v.x, vb_normal.y)));
        }

        float qx = mul_legacy(q_axis.x, w_ao);
        float qy = mul_legacy(q_axis.y, w_ao);
        float qz = mul_legacy(q_axis.z, w_ao);
        float qw = fmad(q_w_off, w_ao, 1.0f);
        float q_rsq = rsq_(fmad(qz, qz, fmad(qw, qw, fmad(qx, qx, mul_legacy(qy, qy)))));
        qx = mul_legacy(q_rsq, qx);
        qy = mul_legacy(q_rsq, qy);
        qz = mul_legacy(q_rsq, qz);
        qw = mul_legacy(qw, q_rsq);

        // Rotate norm_d by unit quaternion (qx, qy, qz, qw).
        float tx = fmad(qw, norm_d.x, fmad(qy, norm_d.z, -mul_legacy(qz, norm_d.y)));
        float ty = fmad(qw, norm_d.y, fmad(qz, norm_d.x, -mul_legacy(qx, norm_d.z)));
        float tz = fmad(qw, norm_d.z, fmad(qx, norm_d.y, -mul_legacy(qy, norm_d.x)));

        norm_d = float3(
            fmad(2.0f, fmad(tz, qy, -mul_legacy(ty, qz)), norm_d.x),
            fmad(2.0f, fmad(tx, qz, -mul_legacy(tz, qx)), norm_d.y),
            fmad(2.0f, fmad(ty, qx, -mul_legacy(tx, qy)), norm_d.z));
    }

    // Uniform 2x2 quad normal derivatives for Toksvig specular AA (inactive lanes are 0, matching ds_swizzle_b32).
    float3 nd_q0 = QuadReadLaneAt(norm_d, 0);
    float3 dn_dx = float3(
        fsub(QuadReadLaneAt(norm_d.x, 1), nd_q0.x),
        fsub(QuadReadLaneAt(norm_d.y, 1), nd_q0.y),
        fsub(QuadReadLaneAt(norm_d.z, 1), nd_q0.z));
    float3 dn_dy = float3(
        fsub(QuadReadLaneAt(norm_d.x, 2), nd_q0.x),
        fsub(QuadReadLaneAt(norm_d.y, 2), nd_q0.y),
        fsub(QuadReadLaneAt(norm_d.z, 2), nd_q0.z));

    if (!active_pixel) {
        return;
    }

    // Global specular/roughness parameters (Table 0 +0x2e0).
    float toksvig_k = asfloat(srv_raw_load(e_global_buf, sh_global_buf, 0x620u));
    float2 met_range = asfloat(srv_raw_load2(e_global_buf, sh_global_buf, 0x6c0u));
    float scale_134 = asfloat(srv_raw_load(e_global_buf, sh_global_buf, 0x134u));

    // Exact 12-bit octahedral quantize-decode roundtrip matching console GBuffer normal precision.
    float inv_l1 = rcp_(fadd(fadd(abs(norm_d.y), abs(norm_d.x)), abs(norm_d.z)));
    float enc_x = mul_legacy(norm_d.x, inv_l1);
    float enc_y = mul_legacy(norm_d.y, inv_l1);
    float enc_nz = saturate(mul_legacy(norm_d.z, -inv_l1));
    float ox_f = fmad(norm_d.x, inv_l1, enc_x >= 0.0f ? enc_nz : -enc_nz);
    float oy_f = fmad(norm_d.y, inv_l1, enc_y >= 0.0f ? enc_nz : -enc_nz);

    float c20475 = asfloat(0x44fff000u);
    uint qx12 = uint(fmad(c20475, ox_f, c20475));
    uint qy12 = uint(fmad(c20475, oy_f, c20475));
    uint pk24 = (qy12 << 12u) | qx12;
    uint b0 = qx12 & 0x000000ffu;
    uint b1 = (pk24 >> 8u) & 0x000000ffu;
    uint b2 = (pk24 >> 16u) & 0x000000ffu;
    uint pk24_rt = (b2 << 16u) | (b1 << 8u) | b0;

    float rtx = fmad(asfloat(0x3a000801u), float(pk24_rt & 0x00000fffu), -1.0f);
    float rty = fmad(asfloat(0x3a000801u), float((pk24_rt >> 12u) & 0x00000fffu), -1.0f);
    float rtz = fsub(fsub(1.0f, abs(rtx)), abs(rty));
    float rtt = saturate(vmax(-rtz, -rtz));
    float qnx = fadd(rtx >= 0.0f ? -rtt : rtt, rtx);
    float qny = fadd(rty >= 0.0f ? -rtt : rtt, rty);
    float qn_rsq = rsq_(fmad(rtz, rtz, fmad(qnx, qnx, mul_legacy(qny, qny))));
    float half_rsq = mul_legacy(0.5f, qn_rsq);
    float3 norm_01 = float3(
        fmad(half_rsq, qnx, 0.5f),
        fmad(half_rsq, qny, 0.5f),
        fmad(mul_legacy(0.5f, rtz), qn_rsq, 0.5f));

    // Toksvig specular anti-aliasing roughness adjustment.
    float dx_len2 = fmad(dn_dx.z, dn_dx.z, fmad(dn_dx.x, dn_dx.x, mul_legacy(dn_dx.y, dn_dx.y)));
    float dy_len2 = fmad(dn_dy.z, dn_dy.z, fmad(dn_dy.x, dn_dy.x, mul_legacy(dn_dy.y, dn_dy.y)));
    float d2_sum = fadd(dy_len2, dx_len2);
    float var_r = vmin(
        asfloat(0x3e3851ecu),
        mul_legacy(mul_legacy(asfloat(0x3e22f983u), d2_sum), fadd(toksvig_k, 1.0f)));
    float out_smoothness = saturate(fsub(1.0f, fadd(sqrt_(var_r), acc_roughness)));

    // Diffuse & specular F0 split.
    float inv_met_span = rcp_(fsub(met_range.y, met_range.x));
    if (isinf(inv_met_span)) {
        inv_met_span = abs(inv_met_span);
    }
    float max_rgb = vmax(vmax(acc_albedo.r, acc_albedo.g), acc_albedo.b);
    float met_t = saturate(mul_legacy(inv_met_span, fsub(max_rgb, met_range.x)));
    float one_minus_met = saturate(fsub(1.0f, acc_metallic));

    float3 diffuse_lin = float3(
        mul_legacy(one_minus_met, acc_albedo.r),
        mul_legacy(one_minus_met, acc_albedo.g),
        mul_legacy(one_minus_met, acc_albedo.b));
    float3 diffuse_srgb = float3(
        linear_to_srgb_ch(diffuse_lin.r),
        linear_to_srgb_ch(diffuse_lin.g),
        linear_to_srgb_ch(diffuse_lin.b));

    float c_neg = asfloat(0xbd2a64c3u);
    float f0_base = fmad(c_neg, met_t, 1.0f);
    float3 f0_a = float3(
        fmad(c_neg, met_t, acc_albedo.r),
        fmad(c_neg, met_t, acc_albedo.g),
        fmad(c_neg, met_t, acc_albedo.b));
    float3 spec_out = float3(
        sqrt_(fsub(1.0f, sqrt_(fmad(acc_metallic, -f0_a.r, f0_base)))),
        sqrt_(fsub(1.0f, sqrt_(fmad(acc_metallic, -f0_a.g, f0_base)))),
        sqrt_(fsub(1.0f, sqrt_(fmad(acc_metallic, -f0_a.b, f0_base)))));

    // 6 GBuffer UAV Read-Modify-Writes (Table 1 +0x160, +0x140, +0x0e0, +0x100, +0x0c0, +0x120).
    uint2 pix = uint2(px, py);

    // 1. Albedo (sRGB) + preserved material ID alpha (+0x160).
    uav_f4(e_gb_albedo)[pix] = float4(diffuse_srgb, gb_albedo_a);

    // 2. Smoothness blend in .x (+0x140).
    RWTexture2D<float4> rw_140 = uav_f4(e_gb_norm_rgh);
    float4 g140 = rw_140[pix];
    g140.x = fmad(fsub(out_smoothness, g140.x), w_rm, g140.x);
    rw_140[pix] = g140;

    // 3. Specular F0 blend in .xyz (+0x0e0).
    RWTexture2D<float4> rw_0e0 = uav_f4(e_gb_spec);
    float4 g0e0 = rw_0e0[pix];
    g0e0.x = fmad(fsub(spec_out.r, g0e0.x), w_albedo, g0e0.x);
    g0e0.y = fmad(fsub(spec_out.g, g0e0.y), w_albedo, g0e0.y);
    g0e0.z = fmad(fsub(spec_out.b, g0e0.z), w_albedo, g0e0.z);
    rw_0e0[pix] = g0e0;

    // 4. Signed-square attenuation in .x (+0x100).
    RWTexture2D<float4> rw_100 = uav_f4(e_gb_height);
    float4 g100 = rw_100[pix];
    float x7 = fmad(g100.x, 2.0f, -1.0f);
    x7 = mul_legacy(mul_legacy(asfloat(0x40384a12u), abs(x7)), x7);
    float inv_s134 = rcp_(mul_legacy(asfloat(0x40384a12u), scale_134));
    float ao_mod = is_special_mat ? 0.0f : one_minus_w_ao;
    float term = mul_legacy(mul_legacy(scale_134, x7), ao_mod);
    x7 = mul_legacy(fmad(x7, scale_134, -term), inv_s134);
    float sq = sqrt_(abs(x7));
    float signed_sq = asfloat((asuint(x7) & 0x80000000u) | (asuint(sq) & 0x7fffffffu));
    g100.x = saturate(fmad(signed_sq, 0.5f, 0.5f));
    rw_100[pix] = g100;

    // 5. Normal blend in .xyz + alpha attenuation in .w (+0x0c0).
    RWTexture2D<float4> rw_0c0 = uav_f4(e_gb_norm_out);
    float4 g0c0 = rw_0c0[pix];
    g0c0.x = fmad(fsub(norm_01.x, g0c0.x), w_norm, g0c0.x);
    g0c0.y = fmad(fsub(norm_01.y, g0c0.y), w_norm, g0c0.y);
    g0c0.z = fmad(fsub(norm_01.z, g0c0.z), w_norm, g0c0.z);
    g0c0.w = mul_legacy(g0c0.w, fsub(1.0f, w_norm));
    rw_0c0[pix] = g0c0;

    // 6. Emissive / secondary target attenuation (+0x120).
    RWTexture2D<float4> rw_120 = uav_f4(e_gb_emis);
    float4 g120 = rw_120[pix];
    g120.x = fmad(w_rm, -g120.x, g120.x);
    g120.y = fmad(w_rm, -g120.y, g120.y);
    g120.z = fmad(w_rm, -g120.z, g120.z);
    g120.w = mul_legacy(g120.w, fsub(1.0f, w_rm));
    rw_120[pix] = g120;
}
