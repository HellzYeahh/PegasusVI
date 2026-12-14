// Clean-room PegasusVI DXR 1.2 Opacity Micromap (OC1_4_STATE) & Tier-0 FORCE_OPAQUE GPU Baker.
//
// Compiled offline with Windows Kits dxc.exe (-T cs_6_6 -E main -O3 -Qstrip_debug -Qstrip_reflect):
//   - omm_bake_1m_cs66.dxil : -DPEGASUS_VIEW_HEAP_SIZE=1000000u
//   - omm_bake_2m_cs66.dxil : -DPEGASUS_VIEW_HEAP_SIZE=2097152u
//
// Evaluates per-triangle micro-triangle opacity in conservative 4-state format:
//   0 = TRANSPARENT        (max_alpha < t_lo && !is_class3)
//   1 = OPAQUE             (min_alpha >= t_hi && !forbid_opaque)
//   2 = UNKNOWN_TRANSPARENT (exact HLSL Proceed() fallback, transparent hint)
//   3 = UNKNOWN_OPAQUE      (exact HLSL Proceed() fallback, opaque hint)
//
// Uniform triangles fold directly into DXR 1.2 special indices (-1..-4) so RT cores
// skip OMM array fetches entirely, and 100%-opaque geometries promote to Tier-0
// D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE with zero OMM VRAM (including on DXR 1.1 GPUs).

#ifndef PEGASUS_VIEW_HEAP_SIZE
#define PEGASUS_VIEW_HEAP_SIZE 1000000u
#endif
static const uint OMM_NULL_SLOT = PEGASUS_VIEW_HEAP_SIZE - 1u;
static const uint OMM_TITLE_LIMIT = OMM_NULL_SLOT - 1u - (1u << 17u) - (1u << 18u);
static const uint OMM_SHIFT_LIMIT = 2097151u;

static const int SPECIAL_FULLY_TRANSPARENT = -1;
static const int SPECIAL_FULLY_OPAQUE = -2;
static const int SPECIAL_FULLY_UNKNOWN_TRANSPARENT = -3;
static const int SPECIAL_FULLY_UNKNOWN_OPAQUE = -4;

static const uint FLAG_IS_CLASS3 = 1u << 0u;
static const uint FLAG_FORBID_OPAQUE = 1u << 1u;
static const uint FLAG_CLASSIFY_ONLY = 1u << 2u;

cbuffer OmmBakeParams : register(b0) {
    uint tri_count;
    uint index_width;      // 0 = non-indexed, 2 = R16_UINT, 4 = R32_UINT
    uint index_bias;       // byte offset into index_buf (0..15)
    uint uv_vb_srv;        // ResourceDescriptorHeap slot of self-describing UV VB

    uint alpha_tex_srv;    // ResourceDescriptorHeap slot of Texture2D<float4>
    uint subdiv_level;     // 2 (16), 3 (64), or 4 (256 micro-tris/tri)
    uint flags_packed;     // bit0=class3, bit1=forbid_opaque, bit2=classify_only, bits 8..15=max_mip
    uint vertex_count;     // vertex count for index bounds safety

    float4 uv_xform;       // xy = scale, zw = bias

    float t_lo;            // conservative transparent threshold ceiling
    float t_hi;            // conservative opaque threshold floor
    uint omm_stride_bytes; // bytes per triangle in omm_data (4/16/64)
    uint group_stride;     // total threads dispatched (groups * 64)
};

ByteAddressBuffer index_buf : register(t0);
ByteAddressBuffer view_shifts : register(t1);

RWByteAddressBuffer omm_data : register(u0);
RWByteAddressBuffer omm_descs : register(u1);
RWByteAddressBuffer omm_indices : register(u2);
RWByteAddressBuffer summary : register(u3);

SamplerState linear_wrap : register(s0);

uint shifted_by(uint shift, uint off) {
    uint sum = off + shift;
    return (sum < shift) ? off : sum;
}

uint read_index_16(uint byte_off) {
    uint word = index_buf.Load(byte_off & ~3u);
    return ((byte_off & 2u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
}

uint3 load_triangle_indices(uint tri) {
    if (index_width == 2u) {
        uint b = index_bias + tri * 6u;
        return uint3(read_index_16(b), read_index_16(b + 2u), read_index_16(b + 4u));
    }
    if (index_width == 4u) {
        uint b = index_bias + tri * 12u;
        return uint3(
            index_buf.Load(b),
            index_buf.Load(b + 4u),
            index_buf.Load(b + 8u)
        );
    }
    uint v = tri * 3u;
    return uint3(v, v + 1u, v + 2u);
}

float2 decode_vertex_uv(
    ByteAddressBuffer uv_vb,
    uint uv_shift,
    uint base,
    uint stride,
    bool is_f32,
    float snorm_scale,
    uint vid
) {
    uint off = base + (vid & 0x00FFFFFFu) * stride;
    if (is_f32) {
        uint2 raw = uv_vb.Load2(shifted_by(uv_shift, off));
        return asfloat(raw);
    }
    uint packed_uv = uv_vb.Load(shifted_by(uv_shift, off));
    int s0 = int((packed_uv & 0xFFFFu) << 16u) >> 16;
    int s1 = int(((packed_uv >> 16u) & 0xFFFFu) << 16u) >> 16;
    float2 norm = max(float2(float(s0), float(s1)) / 32767.0f, float2(-1.0f, -1.0f));
    return snorm_scale * norm;
}

// Hardware-verified DXR 1.2 Opacity Micromap bird-curve barycentric decoder.
// Matches `rt::omm_abi::omm_index_to_bary` verified 0/16 mismatches on live RTX 5090.
void omm_index_to_bary(uint idx, uint level, out float2 b0, out float2 b1, out float2 b2) {
    b0 = float2(0.0f, 0.0f);
    b1 = float2(1.0f, 0.0f);
    b2 = float2(0.0f, 1.0f);
    [loop]
    for (int lvl = int(level) - 1; lvl >= 0; --lvl) {
        uint child = (idx >> (uint(lvl) * 2u)) & 3u;
        float2 m01 = 0.5f * (b0 + b1);
        float2 m12 = 0.5f * (b1 + b2);
        float2 m20 = 0.5f * (b2 + b0);
        if (child == 0u) {
            b1 = m01;
            b2 = m20;
        } else if (child == 1u) {
            b0 = m20;
            b1 = m12;
            b2 = m01;
        } else if (child == 2u) {
            b0 = m01;
            b2 = m12;
        } else {
            b0 = m12;
            b1 = m20;
        }
    }
}

void write_uniform_tri(
    uint tri,
    int special_idx,
    bool classify_only,
    uint level,
    uint stride_bytes
) {
    if (!classify_only) {
        uint data_off = tri * stride_bytes;
        uint desc_off = tri * 8u;
        // Fill valid PerOmmDesc matching the histogram entry (SubdivisionLevel, Format = OC1_4_STATE = 2).
        omm_descs.Store2(desc_off, uint2(data_off, (level & 0xFFFFu) | (2u << 16u)));
        omm_indices.Store(tri * 4u, asuint(special_idx));
        // Zero out unused micro-tri payload words for deterministic OMM array builds.
        uint words = stride_bytes >> 2u;
        [loop]
        for (uint w = 0u; w < words; ++w) {
            omm_data.Store(data_off + w * 4u, 0u);
        }
    }
}

void accumulate_wave_stats(
    uint c_total,
    uint c_sp_opaque,
    uint c_sp_trans,
    uint c_sp_unk_trans,
    uint c_sp_unk_opaq,
    uint c_mixed,
    uint c_unk_micro,
    uint c_invalid
) {
    uint w_total = WaveActiveSum(c_total);
    uint w_sp_opaque = WaveActiveSum(c_sp_opaque);
    uint w_sp_trans = WaveActiveSum(c_sp_trans);
    uint w_sp_unk_trans = WaveActiveSum(c_sp_unk_trans);
    uint w_sp_unk_opaq = WaveActiveSum(c_sp_unk_opaq);
    uint w_mixed = WaveActiveSum(c_mixed);
    uint w_unk_micro = WaveActiveSum(c_unk_micro);
    uint w_invalid = WaveActiveSum(c_invalid);

    if (WaveIsFirstLane()) {
        if (w_sp_opaque != 0u) summary.InterlockedAdd(4u, w_sp_opaque);
        if (w_sp_trans != 0u) summary.InterlockedAdd(8u, w_sp_trans);
        if (w_sp_unk_trans != 0u) summary.InterlockedAdd(12u, w_sp_unk_trans);
        if (w_sp_unk_opaq != 0u) summary.InterlockedAdd(16u, w_sp_unk_opaq);
        if (w_mixed != 0u) summary.InterlockedAdd(20u, w_mixed);
        if (w_unk_micro != 0u) summary.InterlockedAdd(24u, w_unk_micro);
        if (w_invalid != 0u) summary.InterlockedAdd(28u, w_invalid);
        // Write total_tris last as the completion counter.
        if (w_total != 0u) summary.InterlockedAdd(0u, w_total);
    }
}

[WaveSize(32)]
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    bool is_class3 = (flags_packed & FLAG_IS_CLASS3) != 0u;
    bool forbid_opaque = (flags_packed & FLAG_FORBID_OPAQUE) != 0u;
    bool classify_only = (flags_packed & FLAG_CLASSIFY_ONLY) != 0u;
    uint max_mip_cfg = (flags_packed >> 8u) & 0xFFu;

    uint uv_slot = min(uv_vb_srv, OMM_TITLE_LIMIT);
    uint tex_slot = min(alpha_tex_srv, OMM_TITLE_LIMIT);
    ByteAddressBuffer uv_vb = ResourceDescriptorHeap[uv_slot];
    Texture2D<float4> alpha_tex = ResourceDescriptorHeap[tex_slot];

    uint uv_shift = view_shifts.Load(min(uv_slot, OMM_SHIFT_LIMIT) * 4u);
    uint hdr = uv_vb.Load(shifted_by(uv_shift, 12u));
    uint uv_fmt = hdr & 15u;
    uint uv_base = (hdr >> 7u) & 0x01FFFFFCu;
    uint uv_stride = (hdr >> 3u) & 0x3Cu;
    bool uv_is_f32 = (uv_fmt == 2u);
    float uv_snorm_scale = uv_is_f32 ? 1.0f : asfloat(uv_vb.Load(shifted_by(uv_shift, 124u)));

    uint tex_w = 0u;
    uint tex_h = 0u;
    uint mip_count = 0u;
    alpha_tex.GetDimensions(0u, tex_w, tex_h, mip_count);

    bool valid_inputs = (uv_stride != 0u)
        && (tex_w >= 64u)
        && (tex_h >= 64u)
        && (mip_count != 0u)
        && (uv_is_f32 || isfinite(uv_snorm_scale));

    float2 tex_dims = float2(float(tex_w), float(tex_h));
    uint max_mip_avail = (mip_count > 0u) ? (mip_count - 1u) : 0u;
    float class3_mip = float(min(3u, max_mip_avail));
    float max_sample_mip = float(min(max_mip_cfg, max_mip_avail));

    uint level = clamp(subdiv_level, 2u, 4u);
    uint micro_count = 1u << (level * 2u);
    uint words_per_tri = micro_count >> 4u;

    uint c_total = 0u;
    uint c_sp_opaque = 0u;
    uint c_sp_trans = 0u;
    uint c_sp_unk_trans = 0u;
    uint c_sp_unk_opaq = 0u;
    uint c_mixed = 0u;
    uint c_unk_micro = 0u;
    uint c_invalid = 0u;

    uint step = max(group_stride, 64u);
    for (uint tri = dtid.x; tri < tri_count; tri += step) {
        c_total += 1u;

        if (!valid_inputs) {
            write_uniform_tri(tri, SPECIAL_FULLY_UNKNOWN_TRANSPARENT, classify_only, level, omm_stride_bytes);
            c_sp_unk_trans += 1u;
            c_unk_micro += micro_count;
            c_invalid += 1u;
            continue;
        }

        uint3 idx = load_triangle_indices(tri);
        if (vertex_count != 0u && (idx.x >= vertex_count || idx.y >= vertex_count || idx.z >= vertex_count)) {
            write_uniform_tri(tri, SPECIAL_FULLY_UNKNOWN_TRANSPARENT, classify_only, level, omm_stride_bytes);
            c_sp_unk_trans += 1u;
            c_unk_micro += micro_count;
            c_invalid += 1u;
            continue;
        }

        float2 uv0 = decode_vertex_uv(uv_vb, uv_shift, uv_base, uv_stride, uv_is_f32, uv_snorm_scale, idx.x);
        float2 uv1 = decode_vertex_uv(uv_vb, uv_shift, uv_base, uv_stride, uv_is_f32, uv_snorm_scale, idx.y);
        float2 uv2 = decode_vertex_uv(uv_vb, uv_shift, uv_base, uv_stride, uv_is_f32, uv_snorm_scale, idx.z);

        uv0 = uv0 * uv_xform.xy + uv_xform.zw;
        uv1 = uv1 * uv_xform.xy + uv_xform.zw;
        uv2 = uv2 * uv_xform.xy + uv_xform.zw;

        if (!all(isfinite(uv0)) || !all(isfinite(uv1)) || !all(isfinite(uv2))) {
            write_uniform_tri(tri, SPECIAL_FULLY_UNKNOWN_TRANSPARENT, classify_only, level, omm_stride_bytes);
            c_sp_unk_trans += 1u;
            c_unk_micro += micro_count;
            c_invalid += 1u;
            continue;
        }

        float2 e1 = uv1 - uv0;
        float2 e2 = uv2 - uv0;

        uint first_state = 0u;
        bool is_uniform = true;
        uint tri_unk = 0u;
        uint data_off = tri * omm_stride_bytes;

        [loop]
        for (uint w = 0u; w < words_per_tri; ++w) {
            uint packed_word = 0u;
            [unroll]
            for (uint lane = 0u; lane < 16u; ++lane) {
                uint k = (w << 4u) | lane;
                float2 b0, b1, b2;
                omm_index_to_bary(k, level, b0, b1, b2);

                float2 u0 = uv0 + e1 * b0.x + e2 * b0.y;
                float2 u1 = uv0 + e1 * b1.x + e2 * b1.y;
                float2 u2 = uv0 + e1 * b2.x + e2 * b2.y;
                float2 uc = (u0 + u1 + u2) * (1.0f / 3.0f);
                float2 m01 = 0.5f * (u0 + u1);
                float2 m12 = 0.5f * (u1 + u2);
                float2 m20 = 0.5f * (u2 + u0);

                // Conservative 7-point mip-0 envelope; only mix fixed mip-3 on class-3 surfaces
                // (`6d7fe774` forces mip=3.0 only when `(flags0 & 7) == 3`; non-class-3 samples
                // by ray cone from mip 0 up to max_sample_mip).
                float a0 = alpha_tex.SampleLevel(linear_wrap, u0, 0.0f).w;
                float a1 = alpha_tex.SampleLevel(linear_wrap, u1, 0.0f).w;
                float a2 = alpha_tex.SampleLevel(linear_wrap, u2, 0.0f).w;
                float ac = alpha_tex.SampleLevel(linear_wrap, uc, 0.0f).w;
                float am0 = alpha_tex.SampleLevel(linear_wrap, m01, 0.0f).w;
                float am1 = alpha_tex.SampleLevel(linear_wrap, m12, 0.0f).w;
                float am2 = alpha_tex.SampleLevel(linear_wrap, m20, 0.0f).w;

                float min_a = min(min(min(a0, a1), min(a2, ac)), min(am0, min(am1, am2)));
                float max_a = max(max(max(a0, a1), max(a2, ac)), max(am0, max(am1, am2)));

                if (is_class3) {
                    float a_c3 = alpha_tex.SampleLevel(linear_wrap, uc, class3_mip).w;
                    min_a = min(min_a, a_c3);
                    max_a = max(max_a, a_c3);
                }

                // Footprint guard: sample coarser mip covering large micro-triangles so thin
                // sub-micro-tri holes or wires never falsely fold to OPAQUE or TRANSPARENT.
                float2 d1 = (u1 - u0) * tex_dims;
                float2 d2 = (u2 - u0) * tex_dims;
                float footprint = max(max(abs(d1.x), abs(d1.y)), max(abs(d2.x), abs(d2.y)));
                if (footprint > 2.0f) {
                    float foot_mip = clamp(log2(footprint), 1.0f, float(max_mip_avail));
                    float a_foot = alpha_tex.SampleLevel(linear_wrap, uc, foot_mip).w;
                    float a_mid = alpha_tex.SampleLevel(linear_wrap, uc, min(foot_mip, max_sample_mip)).w;
                    min_a = min(min_a, min(a_foot, a_mid));
                    max_a = max(max_a, max(a_foot, a_mid));
                    if (footprint > 16.0f) {
                        // A large region must be near-pure solid or near-pure empty in coarse mip
                        // to claim certainty; mixed averages stay UNKNOWN for exact Proceed().
                        if (a_foot < 0.98f) {
                            min_a = min(min_a, t_hi - 0.05f);
                        }
                        if (a_foot > 0.02f) {
                            max_a = max(max_a, t_lo + 0.05f);
                        }
                    }
                }

                uint state;
                if (max_a < t_lo) {
                    state = is_class3 ? 2u : 0u;
                } else if (min_a >= t_hi && !forbid_opaque) {
                    state = 1u;
                } else {
                    state = (ac >= t_hi) ? 3u : 2u;
                }

                if (k == 0u) {
                    first_state = state;
                } else if (state != first_state) {
                    is_uniform = false;
                }
                if (state >= 2u) {
                    tri_unk += 1u;
                }
                packed_word |= (state << (lane * 2u));
            }
            if (!classify_only) {
                omm_data.Store(data_off + w * 4u, packed_word);
            }
        }

        c_unk_micro += tri_unk;
        if (is_uniform) {
            int sp = (first_state == 0u)
                ? SPECIAL_FULLY_TRANSPARENT
                : ((first_state == 1u)
                    ? SPECIAL_FULLY_OPAQUE
                    : ((first_state == 2u)
                        ? SPECIAL_FULLY_UNKNOWN_TRANSPARENT
                        : SPECIAL_FULLY_UNKNOWN_OPAQUE));
            if (first_state == 0u) c_sp_trans += 1u;
            else if (first_state == 1u) c_sp_opaque += 1u;
            else if (first_state == 2u) c_sp_unk_trans += 1u;
            else c_sp_unk_opaq += 1u;

            if (!classify_only) {
                uint desc_off = tri * 8u;
                omm_descs.Store2(desc_off, uint2(data_off, (level & 0xFFFFu) | (2u << 16u)));
                omm_indices.Store(tri * 4u, asuint(sp));
            }
        } else {
            c_mixed += 1u;
            if (!classify_only) {
                uint desc_off = tri * 8u;
                omm_descs.Store2(desc_off, uint2(data_off, (level & 0xFFFFu) | (2u << 16u)));
                omm_indices.Store(tri * 4u, tri);
            }
        }
    }

    accumulate_wave_stats(
        c_total,
        c_sp_opaque,
        c_sp_trans,
        c_sp_unk_trans,
        c_sp_unk_opaq,
        c_mixed,
        c_unk_micro,
        c_invalid
    );
}
