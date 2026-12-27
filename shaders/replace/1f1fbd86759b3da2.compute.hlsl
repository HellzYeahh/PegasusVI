// 1f1fbd86759b3da2, compute: CS_ProjDecalReduceClassification_Scalarized
// Clean-room PegasusVI SM 6.6 replacement (dual-heap 1M / 2M, wave-agnostic).
//
// Reverse-engineered directly from console RDNA2 container 1f1fbd86759b3da2.cdxil:
// - [numthreads(64, 1, 1)]: one 8x8 pixel tile per threadgroup (local_x = gi & 7,
//   local_y = gi >> 3), dispatched 1D with group_x = group_id.x + ud[1].w.
// - Replaces all console bindless descriptor waterfall loops (v_readfirstlane +
//   v_cmpx_eq + s_load_dwordx4) with native SM 6.6 NonUniformResourceIndex loads.
// - Replaces Wave64 DPP/permlane/readlane centroid + max-radius reductions and
//   per-lane LDS mask accumulation with wave-agnostic WaveActive* intrinsics +
//   compact 4-wave groupshared combine (works natively on Wave16/Wave32/Wave64,
//   zero [WaveSize] attribute).
// - Strictly 3 top-level uniform GroupMemoryBarrierWithGroupSync() calls total,
//   ZERO barriers inside loops or divergent control flow.
// - Interface matches translated HostShader: b0 space0 (8 dwords: ud[1].x=tbl0,
//   ud[1].y=tbl1, ud[1].w=USER_GROUP_BASE), t252/t253 space1, 0 static samplers.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint MAX_BYTE = 2147483584u;

// Wave-agnostic cross-wave combine storage (supports up to 8 waves per 64-thread group:
// 1 wave on Wave64, 2 waves on Wave32, 4 waves on Wave16, 8 waves on Intel Arc SIMD8).
groupshared float3 gs_pos_sum[8];
groupshared uint gs_valid_cnt[8];
groupshared uint gs_first_gi[8];
groupshared uint3 gs_first_meta[8];
groupshared float gs_max_dist2[8];
groupshared uint gs_decal_mask[4];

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

uint cbv_load(uint e, uint off)
{
    bool placed = (e >> 31u) != 0u;
    uint slot = min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT);
    uint addr = placed ? min((e << 4u) + off, MAX_BYTE) : min(off, MAX_BYTE);
    ByteAddressBuffer b = ResourceDescriptorHeap[slot];
    return b.Load(addr);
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

void uav_raw_store(uint slot, uint sh, uint off, uint val)
{
    RWByteAddressBuffer b = ResourceDescriptorHeap[min(slot, NULL_SLOT)];
    b.Store(safe_byte_addr(sh, off), val);
}

Texture2D<uint4> tex_u4(uint slot)
{
    Texture2D<uint4> t = ResourceDescriptorHeap[min(slot, NULL_SLOT)];
    return t;
}

float fadd(float a, float b) { precise float r = a + b; return r; }
float fsub(float a, float b) { precise float r = a - b; return r; }
float fmad(float a, float b, float c) { precise float r = mad(a, b, c); return r; }
float mul_legacy(float a, float b) { precise float p = a * b; return (a == 0.0f || b == 0.0f) ? 0.0f : p; }
float mad_legacy(float a, float b, float c) { return fadd(mul_legacy(a, b), c); }
float rcp_(float a) { precise float r = 1.0f / a; return r; }
float sqrt_(float a) { precise float r = sqrt(a); return r; }
float vmax(float a, float b)
{
    precise float r = max(a, b);
    uint ia = asuint(a);
    uint ib = asuint(b);
    return ((ia | ib) & 0x7fffffffu) == 0u ? asfloat(ia & ib) : r;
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

[numthreads(64, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint tbl0 = ud[1].x;
    uint tbl1 = ud[1].y;
    uint group_x = group_id.x + ud[1].w;

    // Uniform tile coordinate load (Table 1 +0x60, UAV stride 4).
    uint e_tile_coord = table_word(tbl1, 0x60u);
    uint sh_tile_coord = slot_shift(e_tile_coord);
    uint tile_word = uav_raw_load(e_tile_coord, sh_tile_coord, group_x << 2u);
    if (tile_word == 0xffffffffu) {
        return;
    }

    // Hoist table words and raw shifts used across the group.
    uint e_cb_cfg     = table_word(tbl1, 0x80u);
    uint e_vbuf       = table_word(tbl1, 0x20u);
    uint e_out_mask   = table_word(tbl1, 0x40u);
    uint e_decal_data = table_word(tbl0, 0x220u);
    uint e_obj_map    = table_word(tbl0, 0x3c0u);
    uint e_obj_buf    = table_word(tbl0, 0x500u);
    uint e_draw_buf   = table_word(tbl0, 0x560u);
    uint e_center_tex = table_word(tbl0, 0x760u);
    uint e_geom_buf   = table_word(tbl0, 0xd80u);

    uint sh_out_mask   = slot_shift(e_out_mask);
    uint sh_decal_data = slot_shift(e_decal_data);
    uint sh_obj_map    = slot_shift(e_obj_map);
    uint sh_obj_buf    = slot_shift(e_obj_buf);
    uint sh_draw_buf   = slot_shift(e_draw_buf);
    uint sh_geom_buf   = slot_shift(e_geom_buf);

    uint2 screen_dim = cbv_load2(e_cb_cfg, 0x00u);
    uint2 mask_cfg   = cbv_load2(e_cb_cfg, 0x10u);

    uint tile_x = (tile_word << 3u) & 0x0007fff8u;
    uint tile_y = (tile_word >> 16u) << 3u;
    uint px = tile_x | (gi & 7u);
    uint py = tile_y + (gi >> 3u);
    bool in_bounds = (px < screen_dim.x) && (py < screen_dim.y);

    bool valid_pixel = false;
    float3 pos = float3(0.0f, 0.0f, 0.0f);
    uint decal_obj_id = 0u;
    uint decal_slot = 0u;
    uint decal_sub = 0u;

    if (in_bounds) {
        uint4 vb = tex_u4(e_vbuf).Load(int3(int(px), int(py), 0));
        if (vb.y != 0u) {
            uint draw_id = vb.y >> 16u;
            uint geom_idx = (vb.y & 0x0000ffffu) - 1u;

            uint draw_w32 = srv_raw_load(e_draw_buf, sh_draw_buf, draw_id * 48u + 32u);
            uint obj_lookup = draw_w32 & 0x0000ffffu;
            uint obj_id = srv_raw_load(e_obj_map, sh_obj_map, obj_lookup << 3u);
            uint geom_flags = uav_raw_load(e_geom_buf, sh_geom_buf, geom_idx * 12u + 8u);

            uint shift_lo = firstbitlow(mask_cfg.x) & 31u;
            uint d_slot = (geom_flags & mask_cfg.x) >> shift_lo;

            if (obj_lookup != 0u && obj_id != 0xffffffffu && d_slot < 64u) {
                valid_pixel = true;
                decal_obj_id = obj_id;
                decal_slot = d_slot;
                uint shift_hi = firstbitlow(mask_cfg.y) & 31u;
                decal_sub = (geom_flags & mask_cfg.y) >> shift_hi;

                uint idx_buf_raw = uav_raw_load(e_geom_buf, sh_geom_buf, geom_idx * 12u + 0u);
                uint vtx_buf_raw = uav_raw_load(e_geom_buf, sh_geom_buf, geom_idx * 12u + 4u);

                float inv24 = asfloat(0x33800001u);
                float b0_raw = float(vb.z & 0x00ffffffu);
                float b1_raw = float(vb.w & 0x00ffffffu);
                float bary0 = saturate(mul_legacy(inv24, b0_raw));
                float bary1 = saturate(mul_legacy(inv24, b1_raw));
                float bary2 = fsub(saturate(mad_legacy(-b0_raw, inv24, 1.0f)), bary1);

                uint tri_id = vb.x & 0x0007ffffu;
                uint3 vidx = decode_triangle_indices(idx_buf_raw, tri_id);

                uint vtx_slot = min(vtx_buf_raw & 0x07ffffffu, TITLE_LIMIT);
                uint v_sh = slot_shift(vtx_slot);
                ByteAddressBuffer vbuf = ResourceDescriptorHeap[NonUniformResourceIndex(vtx_slot)];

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

                pos = float3(
                    fmad(p2.x, bary2, fmad(p1.x, bary1, mul_legacy(p0.x, bary0))),
                    fmad(p2.y, bary2, fmad(p1.y, bary1, mul_legacy(p0.y, bary0))),
                    fmad(p2.z, bary2, fmad(p1.z, bary1, mul_legacy(p0.z, bary0))));
            }
        }
    }

    // ---- Top-level Wave-Agnostic 64-Lane Reduction Part 1: Centroid & First Active Metadata ----
    uint wave_lanes = max(WaveGetLaneCount(), 8u);
    uint num_waves = min(64u / wave_lanes, 8u);
    uint wave_id = min(gi / wave_lanes, 7u);

    float3 w_sum = WaveActiveSum(valid_pixel ? pos : float3(0.0f, 0.0f, 0.0f));
    uint w_cnt = WaveActiveCountBits(valid_pixel);
    uint w_first = WaveActiveMin(valid_pixel ? gi : 64u);

    if (gi < 4u) {
        gs_decal_mask[gi] = 0u;
    }
    if (WaveIsFirstLane()) {
        gs_pos_sum[wave_id] = w_sum;
        gs_valid_cnt[wave_id] = w_cnt;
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

    // Barrier 1 (top-level uniform): publish wave sums, counts, first-lane metadata, and zeroed mask.
    GroupMemoryBarrierWithGroupSync();

    float3 total_sum = float3(0.0f, 0.0f, 0.0f);
    uint total_cnt = 0u;
    uint best_gi = 64u;
    uint3 tile_meta = uint3(0u, 0u, 0u);
    for (uint w = 0u; w < num_waves; ++w) {
        total_sum = float3(
            fadd(total_sum.x, gs_pos_sum[w].x),
            fadd(total_sum.y, gs_pos_sum[w].y),
            fadd(total_sum.z, gs_pos_sum[w].z));
        total_cnt += gs_valid_cnt[w];
        uint fgi = gs_first_gi[w];
        if (fgi < best_gi) {
            best_gi = fgi;
            tile_meta = gs_first_meta[w];
        }
    }

    float3 center = float3(0.0f, 0.0f, 0.0f);
    float lane_dist2 = asfloat(0xff800000u); // -inf for inactive lanes
    if (total_cnt > 0u) {
        float inv_cnt = rcp_(float(total_cnt));
        center = float3(
            mul_legacy(total_sum.x, inv_cnt),
            mul_legacy(total_sum.y, inv_cnt),
            mul_legacy(total_sum.z, inv_cnt));
        if (valid_pixel) {
            float dx = fsub(pos.x, center.x);
            float dy = fsub(pos.y, center.y);
            float dz = fsub(pos.z, center.z);
            lane_dist2 = fmad(dz, dz, fmad(dx, dx, mul_legacy(dy, dy)));
        }
    }

    // ---- Top-level Wave-Agnostic 64-Lane Reduction Part 2: Bounding Sphere Max Radius ----
    float w_max_d2 = WaveActiveMax(lane_dist2);
    if (WaveIsFirstLane()) {
        gs_max_dist2[wave_id] = w_max_d2;
    }

    // Barrier 2 (top-level uniform): publish per-wave max squared radius.
    GroupMemoryBarrierWithGroupSync();

    // ---- 128-Decal Sphere-Sphere Overlap Test (2 iterations per lane, ZERO barriers inside!) ----
    if (total_cnt > 0u) {
        float max_d2 = asfloat(0xff800000u);
        for (uint w = 0u; w < num_waves; ++w) {
            max_d2 = vmax(max_d2, gs_max_dist2[w]);
        }
        float tile_radius = sqrt_(max_d2);

        uint t_obj_id = tile_meta.x;
        uint t_slot   = tile_meta.y;
        uint t_sub    = tile_meta.z;

        uint obj_base = t_obj_id * 0x5c0u;
        float4 q_origin = asfloat(srv_raw_load4(e_obj_buf, sh_obj_buf, obj_base + 0x80u));
        float4 q_extent = asfloat(srv_raw_load4(e_obj_buf, sh_obj_buf, obj_base + 0x90u));
        uint decal_base = srv_raw_load(e_obj_buf, sh_obj_buf, obj_base + 0xa0u);
        uint4 cand_mask = srv_raw_load4(e_obj_buf, sh_obj_buf, obj_base + 0x1c0u + (t_slot << 4u));

        float scale_x = mul_legacy(asfloat(0x3a001002u), q_extent.x);
        float scale_y = mul_legacy(asfloat(0x3a802008u), q_extent.y);
        float scale_z = mul_legacy(asfloat(0x3a001002u), q_extent.z);

        float3 rel_center = float3(
            fsub(center.x, q_origin.x),
            fsub(center.y, q_origin.y),
            fsub(center.z, q_origin.z));

        uint sub_off = 0xc0u + t_sub * 0x5cu;
        Texture2D<uint4> center_tex = tex_u4(e_center_tex);

        uint hit_lo = 0u;
        uint hit_hi = 0u;

        if (in_bounds) {
            [unroll]
            for (uint pass_i = 0u; pass_i < 2u; ++pass_i) {
                uint d = gi + (pass_i << 6u);
                uint word_idx = d >> 5u;
                uint bit_mask = 1u << (d & 31u);
                uint cw = (word_idx == 0u) ? cand_mask.x
                        : (word_idx == 1u) ? cand_mask.y
                        : (word_idx == 2u) ? cand_mask.z
                        : cand_mask.w;
                if ((cw & bit_mask) != 0u) {
                    uint d_idx = decal_base + d;
                    uint d_byte = d_idx * 420u;
                    float tex_x_f = asfloat(srv_raw_load(e_decal_data, sh_decal_data, d_byte + 0u));
                    uint r_half_u = srv_raw_load(e_decal_data, sh_decal_data, d_byte + sub_off);
                    float r_scale = asfloat(srv_raw_load(e_decal_data, sh_decal_data, d_byte + 12u));

                    float sum_r = fmad(f16tof32(r_half_u & 0x0000ffffu), r_scale, tile_radius);
                    float sum_r2 = mul_legacy(sum_r, sum_r);

                    uint q_pos = center_tex.Load(int3(int(tex_x_f), int(t_obj_id), 0)).x;
                    float qy = fadd(0.5f, float((q_pos >> 11u) & 0x000003ffu));
                    float qx = fadd(0.5f, float(q_pos >> 21u));
                    float qz = fadd(0.5f, float(q_pos & 0x000007ffu));

                    float dy = fmad(qy, -scale_y, rel_center.y);
                    float dx = fmad(qx, -scale_x, rel_center.x);
                    float dz = fmad(qz, -scale_z, rel_center.z);
                    float d2 = fmad(dz, dz, fmad(dx, dx, mul_legacy(dy, dy)));

                    if (d2 <= sum_r2) {
                        if (pass_i == 0u) {
                            hit_lo = bit_mask;
                        } else {
                            hit_hi = bit_mask;
                        }
                    }
                }
            }
        }

        // Combine surviving decal bits per 32-bit word within each wave before a single LDS atomic.
        uint m0 = WaveActiveBitOr(gi < 32u ? hit_lo : 0u);
        uint m1 = WaveActiveBitOr(gi >= 32u ? hit_lo : 0u);
        uint m2 = WaveActiveBitOr(gi < 32u ? hit_hi : 0u);
        uint m3 = WaveActiveBitOr(gi >= 32u ? hit_hi : 0u);

        if (WaveIsFirstLane()) {
            if (m0 != 0u) InterlockedOr(gs_decal_mask[0], m0);
            if (m1 != 0u) InterlockedOr(gs_decal_mask[1], m1);
            if (m2 != 0u) InterlockedOr(gs_decal_mask[2], m2);
            if (m3 != 0u) InterlockedOr(gs_decal_mask[3], m3);
        }
    }

    // Barrier 3 (top-level uniform): publish final reduced 128-bit decal mask.
    GroupMemoryBarrierWithGroupSync();

    if (in_bounds && gi < 4u) {
        uav_raw_store(e_out_mask, sh_out_mask, (group_x << 4u) + (gi << 2u), gs_decal_mask[gi]);
    }

    bool any_hit = ((gs_decal_mask[0] | gs_decal_mask[1] | gs_decal_mask[2] | gs_decal_mask[3]) != 0u);
    if (in_bounds && gi == 0u && !any_hit) {
        uav_raw_store(e_tile_coord, sh_tile_coord, group_x << 2u, 0xffffffffu);
    }
}
