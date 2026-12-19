// 65de113e23fa4fdd, compute: CS_ShadowRenderTiledMisc (Xbox Series 1.0.2.1, clean-room HLSL 6.6).
// Dual-heap (1M / 2M) via view_heap_layout.hlsli; portable Wave32/Wave64 (zero [WaveSize] assumption).
//
// Structure & verified wave-safety invariants (4,112 RDNA2 insts, 0 back-edges, 0 B console LDS):
// - [numthreads(256, 1, 1)]: one 16x16 pixel tile per threadgroup (x = gi & 15, y = gi >> 4).
// - Prologue (0x00000..0x00110): tile word read from table 0 +0x780 at (table 1 +0x20[(tbl1 +0xc0 & 0x1f) << 3] + group_x);
//   every thread loads the identical uniform tile word directly (no Wave64 v_readfirstlane needed).
// - Body (0x000fc..0x05458): 100% forward DAG (0 loops, 0 ambiguous reaching descriptor definitions across
//   all 167 live memory accesses; strict subset of 191ecaed66eea3b1's opcode set, zero comparison samplers,
//   zero v_med3_f32). Preserves exact precise FP32, mul_legacy (0*x=+0), vmax/vmin signed-zero ordering,
//   fract_, sin_turns/cos_turns, and output modifiers (mul:2/div:2 before saturate).
// - Console Wave64 s_bcnt1 reductions (0x02aac and 0x04cc0): both depth-march early-out checks emulate
//   the console's 4x64-lane waves (gi >> 6) using top-level groupshared wave_flags[8] +
//   GroupMemoryBarrierWithGroupSync() (3 top-level barriers total, zero barriers inside branches).
// - Epilogue (0x05424..0x05508): mathematically proven dead code in 65de113e23fa4fdd (0x05424 sets
//   s[0:1] = 0 -> s_and_b64 -> s_bcnt1 = 0 -> s_cbranch_scc0 label_550C always taken; no branch targets
//   0x05460..0x05508). Both live 2D UAV writes (table 0 +0x7e0 & +0x7c0 at 0x0544c/0x05454) execute cleanly.
// - Interface: matches the translator's interface for 65de113e23fa4fdd (b0 space0 8 dwords: ud[1].x=tbl0,
//   ud[1].y=tbl1, ud[1].w=Other(260) group-base; t252/t253 space1; s0..s2 space0 static samplers).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; }

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

SamplerState samp_0 : register(s0, space0); // 00000000 00c00000 18500000 00000000
SamplerState samp_1 : register(s1, space0); // 00000092 00c00000 14500000 00000000
SamplerState samp_2 : register(s2, space0); // 000001b6 00c00000 14000000 00000000
#define SAMPLER_00000000_00c00000_18500000_00000000 samp_0
#define SAMPLER_00000092_00c00000_14500000_00000000 samp_1
#define SAMPLER_000001b6_00c00000_14000000_00000000 samp_2

static const uint TITLE_SLOTS_END = TITLE_LIMIT;
static const uint MAX_BYTE = 2147483584u;
static const uint MAX_INDEX = 134217727u;

groupshared uint wave_flags[8];

uint table_base(uint t) { return t == 0u ? ud[1].x : ud[1].y; }
uint list_word(uint t, uint b) { return table_lists.Load(((table_base(t) + b) >> 5u) << 2u); }
uint view_shift(uint e) { return view_shifts.Load(min(e, 2097151u) << 2u); }

ByteAddressBuffer heap_bab(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
Buffer<uint> heap_buffer(uint i) { Buffer<uint> r = ResourceDescriptorHeap[i]; return r; }
RWBuffer<float4> heap_rwbuffer(uint i) { RWBuffer<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4> heap_texture(uint i) { Texture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2DArray<float4> heap_texture_array(uint i) { Texture2DArray<float4> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2D<float4> heap_rwtexture(uint i) { RWTexture2D<float4> r = ResourceDescriptorHeap[i]; return r; }

uint2 cbv_at(uint e, uint off)
{
    bool placed = (e >> 31u) != 0u;
    return uint2(min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT), (placed ? min((e << 4u) + off, MAX_BYTE) : off) >> 2u);
}
uint2 raw_const(uint e, uint sh, uint off) { return uint2(min(e, NULL_SLOT), (off + sh) >> 2u); }
uint2 raw_at(uint e, uint sh, uint off)
{
    uint x = off + sh;
    return uint2(min(e, NULL_SLOT), min(x < sh ? off : x, MAX_BYTE) >> 2u);
}
uint view_dword(uint2 w, uint k) { return heap_bab(w.x).Load((w.y + k) << 2u); }

uint typed_x(uint e, uint i) { return heap_buffer(min(e, NULL_SLOT)).Load(min(i, MAX_INDEX)); }
uint typed_rw_x(uint e, uint i) { return asuint(heap_rwbuffer(min(e, NULL_SLOT))[min(i, MAX_INDEX)].x); }

Texture2D<float4> tex(uint e) { return heap_texture(min(e, NULL_SLOT)); }
Texture2DArray<float4> tex_array(uint e) { return heap_texture_array(min(e, NULL_SLOT)); }
RWTexture2D<float4> rwtex(uint e) { return heap_rwtexture(min(e, NULL_SLOT)); }
Texture2D<float4> heap_tex(uint x) { return heap_texture(min(x >> 5u, TITLE_SLOTS_END)); }

float fadd(float a, float b) { precise float r = a + b; return r; }
float fsub(float a, float b) { precise float r = a - b; return r; }
float fmul(float a, float b) { precise float r = a * b; return r; }
float fneg(float a) { precise float r = -0.0f - a; return r; }
float fmad(float a, float b, float c) { precise float r = mad(a, b, c); return r; }
float mul_legacy(float a, float b) { precise float p = a * b; return (a == 0.0f || b == 0.0f) ? 0.0f : p; }
float vmax(float a, float b)
{
    precise float r = max(a, b);
    uint ia = asuint(a), ib = asuint(b);
    return ((ia | ib) & 0x7fffffffu) == 0u ? asfloat(ia & ib) : r;
}
float vmin(float a, float b)
{
    precise float r = min(a, b);
    uint ia = asuint(a), ib = asuint(b);
    return ((ia | ib) & 0x7fffffffu) == 0u ? asfloat(ia | ib) : r;
}
float rcp_(float a) { precise float r = 1.0f / a; return r; }
float rsq_(float a) { precise float r = rsqrt(a); return r; }
float sqrt_(float a) { precise float r = sqrt(a); return r; }
float exp2_(float a) { precise float r = exp2(a); return r; }
float log2_(float a) { precise float r = log2(a); return r; }
float trunc_(float a) { precise float r = trunc(a); return r; }
float fract_(float a) { precise float r = frac(a); return r >= 1.0f ? asfloat(0x3f7fffffu) : r; }
float sin_turns(float x)
{
    precise float part = (x == 0.0f) ? x : x - round(x);
    precise float r = sin(part * 6.28318548f);
    return abs(part) == 0.5f ? 0.0f : r;
}
float cos_turns(float x)
{
    precise float part = (x == 0.0f) ? x : x - round(x);
    precise float r = cos(part * 6.28318548f);
    return abs(part) == 0.25f ? 0.0f : r;
}
uint bfe_u32(uint a, uint off, uint w)
{
    uint m = w >= 32u ? 0xffffffffu : ((1u << (w & 31u)) - 1u);
    return (a >> (off & 31u)) & m;
}
int med3_i32_(int a, int b, int c) { int lo = min(a, b), hi = max(a, b); return max(lo, min(hi, c)); }
uint med3_i32(uint a, uint b, uint c) { return uint(med3_i32_(int(a), int(b), int(c))); }
uint mul_hi_u32(uint a, uint b) { return uint((uint64_t(a) * uint64_t(b)) >> 32u); }

[numthreads(256, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u, v4 = 0u, v5 = 0u, v6 = 0u, v7 = 0u, v8 = 0u, v9 = 0u,
        v10 = 0u, v11 = 0u, v12 = 0u, v13 = 0u, v14 = 0u, v15 = 0u, v16 = 0u, v17 = 0u, v18 = 0u, v19 = 0u,
        v20 = 0u, v21 = 0u, v22 = 0u, v23 = 0u, v24 = 0u, v25 = 0u, v26 = 0u, v27 = 0u, v28 = 0u, v29 = 0u,
        v30 = 0u, v31 = 0u, v32 = 0u, v33 = 0u, v34 = 0u, v35 = 0u, v36 = 0u, v37 = 0u, v38 = 0u, v39 = 0u,
        v40 = 0u, v41 = 0u, v42 = 0u, v43 = 0u, v44 = 0u, v45 = 0u, v46 = 0u, v47 = 0u, v48 = 0u, v49 = 0u,
        v50 = 0u, v51 = 0u;
    uint s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u, s7 = 0u, s8 = 0u, s9 = 0u, s10 = 0u, s11 = 0u, s12 = 0u,
        s13 = 0u, s14 = 0u, s15 = 0u, s16 = 0u, s17 = 0u, s18 = 0u, s19 = 0u, s20 = 0u, s21 = 0u, s22 = 0u,
        s23 = 0u, s32 = 0u, s33 = 0u, s34 = 0u, s35 = 0u, s36 = 0u, s37 = 0u, s38 = 0u, s39 = 0u, s42 = 0u,
        s43 = 0u, s48 = 0u, s49 = 0u, s50 = 0u, s51 = 0u, s52 = 0u, s53 = 0u, s56 = 0u, s57 = 0u, s58 = 0u,
        s59 = 0u, s72 = 0u, s73 = 0u, s74 = 0u, s75 = 0u, s82 = 0u, s83 = 0u;
    bool m0 = false, m2 = false, m6 = false, m8 = false, m10 = false, m12 = false, m14 = false, m16 = false, m18 = false, m20 = false,
        m22 = false, m32 = false, m34 = false, m36 = false, m38 = false, m40 = false, m42 = false, m50 = false, m52 = false, m54 = false,
        m56 = false, m58 = false, m62 = false, m64 = false, m66 = false, m68 = false, m70 = false, m72 = false, m74 = false, m76 = false,
        m78 = false, m80 = false;
    bool ex = true, vcc = false, scc = false, live = true;
    bool j_00584 = false, j_008d0 = false, j_0090c = false, j_00910 = false, j_00958 = false, j_00960 = false, j_0096c = false, j_00978 = false,
        j_0097c = false, j_00cd0 = false, j_00e40 = false, j_00e4c = false, j_00e54 = false, j_00ef8 = false, j_00f00 = false, j_00f5c = false,
        j_00f64 = false, j_01188 = false, j_011bc = false, j_01270 = false, j_012bc = false, j_0166c = false, j_01698 = false, j_0172c = false,
        j_01748 = false, j_0176c = false, j_01784 = false, j_017a0 = false, j_017b4 = false, j_017d0 = false, j_017ec = false, j_01854 = false,
        j_0187c = false, j_018dc = false, j_01944 = false, j_01990 = false, j_019d4 = false, j_01a3c = false, j_01cb0 = false, j_01d94 = false,
        j_01e80 = false, j_01f6c = false, j_02074 = false, j_02170 = false, j_0226c = false, j_02368 = false, j_02464 = false, j_02560 = false,
        j_02658 = false, j_0273c = false, j_0276c = false, j_027bc = false, j_0288c = false, j_02964 = false, j_02a3c = false, j_02b50 = false,
        j_02c34 = false, j_02d18 = false, j_02dfc = false, j_02ee0 = false, j_02fc4 = false, j_030ac = false, j_03184 = false, j_031b0 = false,
        j_031d8 = false, j_031f4 = false, j_031f8 = false, j_0339c = false, j_033d0 = false, j_03484 = false, j_034d0 = false, j_03880 = false,
        j_038b0 = false, j_03944 = false, j_03960 = false, j_03984 = false, j_0399c = false, j_039b8 = false, j_039cc = false, j_039e8 = false,
        j_03a04 = false, j_03a6c = false, j_03a94 = false, j_03af4 = false, j_03b5c = false, j_03ba8 = false, j_03bec = false, j_03c54 = false,
        j_03ec8 = false, j_03fac = false, j_04098 = false, j_04180 = false, j_04288 = false, j_04384 = false, j_04480 = false, j_0457c = false,
        j_04678 = false, j_04774 = false, j_0486c = false, j_04950 = false, j_04980 = false, j_049d0 = false, j_04aa0 = false, j_04b78 = false,
        j_04c50 = false, j_04d68 = false, j_04e4c = false, j_04f30 = false, j_05014 = false, j_050f8 = false, j_051dc = false, j_052c4 = false,
        j_05398 = false, j_053c4 = false, j_053ec = false, j_05408 = false, j_0550c = false;
    uint heap0 = 0u, heap1 = 0u;

    // Hoisted per-dispatch table list words and raw-buffer shifts (t252 / t253).
    uint e_0_60 = list_word(0u, 0x60u);
    uint e_0_a0 = list_word(0u, 0xa0u);
    uint e_0_120 = list_word(0u, 0x120u);
    uint e_0_140 = list_word(0u, 0x140u);
    uint e_0_1e0 = list_word(0u, 0x1e0u);
    uint e_0_260 = list_word(0u, 0x260u);
    uint e_0_2c0 = list_word(0u, 0x2c0u);
    uint e_0_320 = list_word(0u, 0x320u);
    uint e_0_3c0 = list_word(0u, 0x3c0u);
    uint e_0_440 = list_word(0u, 0x440u);
    uint e_0_480 = list_word(0u, 0x480u);
    uint e_0_4a0 = list_word(0u, 0x4a0u);
    uint e_0_4e0 = list_word(0u, 0x4e0u);
    uint e_0_540 = list_word(0u, 0x540u);
    uint e_0_560 = list_word(0u, 0x560u);
    uint e_0_5e0 = list_word(0u, 0x5e0u);
    uint e_0_680 = list_word(0u, 0x680u);
    uint e_0_6a0 = list_word(0u, 0x6a0u);
    uint e_0_6e0 = list_word(0u, 0x6e0u);
    uint e_0_740 = list_word(0u, 0x740u);
    uint e_0_780 = list_word(0u, 0x780u);
    uint e_0_7c0 = list_word(0u, 0x7c0u);
    uint e_0_7e0 = list_word(0u, 0x7e0u);
    uint e_0_840 = list_word(0u, 0x840u);
    uint e_0_880 = list_word(0u, 0x880u);
    uint e_1_0 = list_word(1u, 0x0u);
    uint e_1_20 = list_word(1u, 0x20u);
    uint e_1_80 = list_word(1u, 0x80u);
    uint e_1_c0 = list_word(1u, 0xc0u);
    uint e_1_e0 = list_word(1u, 0xe0u);
    uint e_1_100 = list_word(1u, 0x100u);
    uint e_1_120 = list_word(1u, 0x120u);
    uint sh_0_60 = view_shift(e_0_60);
    uint sh_0_120 = view_shift(e_0_120);
    uint sh_0_140 = view_shift(e_0_140);
    uint sh_0_1e0 = view_shift(e_0_1e0);
    uint sh_0_260 = view_shift(e_0_260);
    uint sh_1_0 = view_shift(e_1_0);
    uint sh_1_20 = view_shift(e_1_20);
    uint sh_1_80 = view_shift(e_1_80);

    // Clear top-level wave reduction flags for both 64-lane s_bcnt1 exchange sites (0x02aac, 0x04cc0).
    if (gi < 8u) wave_flags[gi] = 0u;
    GroupMemoryBarrierWithGroupSync();

    // ---- 0x00000..0x00110: uniform tile fetch (identical across all 256 threads in group) ----
    v0 = gi & 15u;
    v1 = gi >> 4u;
    uint group_x = group_id.x + ud[1].w;
    uint list_sel = bfe_u32(view_dword(cbv_at(e_1_c0, 0u), 0u), 0u, 5u) << 3u;
    uint tile_idx = view_dword(raw_const(e_1_20, sh_1_20, list_sel), 0u) + group_x;
    uint tile_word = typed_rw_x(e_0_780, tile_idx);
    s83 = bfe_u32(tile_word, 0u, 8u) << 4u;
    s82 = bfe_u32(tile_word, 8u, 8u) << 4u;
    s52 = bfe_u32(tile_word, 16u, 16u);

    // ---- 0x000fc..0x05458: exact instruction-faithful forward DAG ----
    if (live) {
        { uint2 w = raw_const(e_1_80, sh_1_80, 0x44u); s48 = view_dword(w, 0u); s49 = view_dword(w, 1u); s50 = view_dword(w, 2u); s51 = view_dword(w, 3u); } // 000fc
        s7 = 0x00000000u; // 00110
        if (ex) v0 = s83 + v0; // 00114
        if (ex) v1 = s82 + v1; // 00118
        if (ex) v3 = asuint(float(v0)); // 0011c
        if (ex) v4 = asuint(float(v1)); // 00120
        vcc = ex && (asfloat(s48) > asfloat(v3)); // 00128
        m0 = ex && (asfloat(s49) > asfloat(v4)); // 0012c
        m0 = vcc && m0; scc = m0; // 00134
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 00138
        j_0550c = j_0550c || (!ex); live = !(!ex); // 0013c
    }
    if (live) {
        if (ex) v20 = asuint(float(int(v1))); // 00148
        if (ex) v9 = asuint(float(int(v0))); // 0014c
        if (ex) v14 = uint(asfloat(v20)); // 00160
        if (ex) v19 = uint(asfloat(v9)); // 00164
        if (ex) v8 = asuint(fadd(0.5f, asfloat(v20))); // 00168
        if (ex) { float4 t = tex(e_0_680).Load(int3(int(v19), int(v14), 0)); v30 = asuint(t.x); v31 = asuint(t.y); v32 = asuint(t.z); v33 = asuint(t.w); } // 00170
        if (ex) { float4 t = tex(e_0_3c0).Load(int3(int(v19), int(v14), 0)); v2 = asuint(t.w); } // 00198
        if (ex) { float4 t = tex(e_0_560).Load(int3(int(v19), int(v14), 0)); v21 = asuint(t.x); v22 = asuint(t.z); v23 = asuint(t.w); } // 001a4
        if (ex) { float4 t = tex(e_0_540).Load(int3(int(v19), int(v14), 0)); v3 = asuint(t.x); } // 001b4
        if (ex) { float4 t = tex(e_0_320).Load(int3(int(v19), int(v14), 0)); v10 = asuint(t.y); } // 001c0
        if (ex) { float4 t = tex(e_0_440).Load(int3(int(v19), int(v14), 0)); v26 = asuint(t.y); v27 = asuint(t.z); v28 = asuint(t.w); } // 001cc
        { uint2 w = cbv_at(e_1_120, 0u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); s10 = view_dword(w, 2u); s11 = view_dword(w, 3u); s12 = view_dword(w, 4u); s13 = view_dword(w, 5u); s14 = view_dword(w, 6u); s15 = view_dword(w, 7u); } // 001e8
        { uint2 w = cbv_at(e_1_120, 0x40u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); } // 001f0
        { uint2 w = cbv_at(e_1_120, 0x20u); s0 = view_dword(w, 0u); s1 = view_dword(w, 1u); s2 = view_dword(w, 2u); s3 = view_dword(w, 3u); } // 001f8
        s3 = s52 & 0x00002004u; scc = (s3 != 0u); // 00204
        scc = (s3 == 0x00000000u); // 0020c
        m62 = scc ? ex : false; // 00210
        s3 = s52 & 0x00000008u; scc = (s3 != 0u); // 00214
        scc = (s3 == 0x00000000u); // 00218
        m64 = scc ? ex : false; // 0021c
        if (ex) v4 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v31))); // 00224
        if (ex) v5 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v32))); // 0022c
        if (ex) v6 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v33))); // 00234
        if (ex) v2 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v2))); // 00240
        if (ex) v4 = uint(asfloat(v4)); // 00248
        if (ex) v5 = uint(asfloat(v5)); // 0024c
        if (ex) v6 = uint(asfloat(v6)); // 00250
        if (ex) v17 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v23))); // 00258
        if (ex) v4 = (v5 << (0x00000008u & 31u)) | v4; // 00260
        if (ex) v17 = uint(asfloat(v17)); // 00268
        if (ex) v5 = (v6 << (0x00000010u & 31u)) | v4; // 0026c
        if (ex) v4 = 0x00000fffu & v4; // 00274
        if (ex) v5 = bfe_u32(v5, 0x0000000cu, 0x0000000cu); // 0027c
        if (ex) v4 = asuint(float(v4)); // 00284
        if (ex) v5 = asuint(float(v5)); // 00288
        if (ex) v6 = asuint(fmad(asfloat(0x3a000801u), asfloat(v4), -1.0f)); // 0028c
        if (ex) v7 = asuint(fmad(asfloat(0x3a000801u), asfloat(v5), -1.0f)); // 00298
        if (ex) v4 = asuint(fsub(1.0f, abs(asfloat(v6)))); // 002a4
        if (ex) v5 = asuint(fadd(0.5f, asfloat(v9))); // 002ac
        vcc = ex && (0.0f <= asfloat(v7)); // 002b0
        if (ex) v11 = asuint(fsub(asfloat(v4), abs(asfloat(v7)))); // 002b4
        if (ex) v4 = asuint(mul_legacy(asfloat(s50), asfloat(v5))); // 002bc
        if (ex) v5 = asuint(mul_legacy(asfloat(s51), asfloat(v8))); // 002c0
        if (ex) v12 = asuint(saturate(vmax(fneg(asfloat(v11)), fneg(asfloat(v11))))); // 002c4
        if (ex) v8 = asuint(fmad(asfloat(v4), 2.0f, -1.0f)); // 002cc
        if (ex) v15 = asuint(fmad(asfloat(v5), -2.0f, 1.0f)); // 002d4
        if (ex) v13 = vcc ? asuint(fneg(asfloat(v12))) : v12; // 002dc
        vcc = ex && (0.0f <= asfloat(v6)); // 002e4
        if (ex) v8 = asuint(fadd(asfloat(s16), asfloat(v8))); // 002e8
        if (ex) v13 = asuint(fadd(asfloat(v13), asfloat(v7))); // 002ec
        if (ex) v12 = vcc ? asuint(fneg(asfloat(v12))) : v12; // 002f0
        if (ex) v7 = asuint(fadd(asfloat(s17), asfloat(v15))); // 002f8
        if (ex) v8 = asuint(mul_legacy(asfloat(s11), asfloat(v8))); // 002fc
        if (ex) v6 = asuint(fadd(asfloat(v12), asfloat(v6))); // 00300
        if (ex) v12 = asuint(mul_legacy(asfloat(v13), asfloat(v13))); // 00304
        if (ex) v18 = asuint(mul_legacy(asfloat(s15), asfloat(v7))); // 00308
        if (ex) v15 = asuint(mul_legacy(asfloat(s8), asfloat(v8))); // 0030c
        if (ex) v16 = asuint(mul_legacy(asfloat(s9), asfloat(v8))); // 00310
        if (ex) v8 = asuint(mul_legacy(asfloat(s10), asfloat(v8))); // 00314
        if (ex) v12 = asuint(fmad(asfloat(v6), asfloat(v6), asfloat(v12))); // 00318
        if (ex) v7 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v22))); // 0031c
        if (ex) v15 = asuint(fmad(asfloat(s12), asfloat(v18), asfloat(v15))); // 00324
        if (ex) v16 = asuint(fmad(asfloat(s13), asfloat(v18), asfloat(v16))); // 00328
        if (ex) v8 = asuint(fmad(asfloat(s14), asfloat(v18), asfloat(v8))); // 0032c
        if (ex) v12 = asuint(fmad(asfloat(v11), asfloat(v11), asfloat(v12))); // 00330
        if (ex) v7 = uint(asfloat(v7)); // 00334
        if (ex) v24 = asuint(fsub(asfloat(v15), asfloat(s0))); // 00338
        if (ex) v15 = uint(asfloat(v2)); // 0033c
        if (ex) v23 = asuint(fsub(asfloat(v16), asfloat(s1))); // 00340
        if (ex) v12 = asuint(rsq_(asfloat(v12))); // 00344
        if (ex) v25 = asuint(fsub(asfloat(v8), asfloat(s2))); // 00348
        if (ex) v2 = 0x7fffffffu & v3; // 00350
        if (ex) v3 = 0x0000001fu & v15; // 00358
        if (ex) v22 = (v17 << (0x00000008u & 31u)) | v7; // 0035c
        if (ex) v15 = 0x00000000u; // 00364
        m0 = ex; // 00368
        if (ex) v7 = asuint(mul_legacy(asfloat(v6), asfloat(v12))); // 0036c
        if (ex) v8 = asuint(mul_legacy(asfloat(v13), asfloat(v12))); // 00370
        if (ex) v6 = asuint(mul_legacy(asfloat(v12), asfloat(v11))); // 00374
        ex = ex && (0x00000000u != v3); // 00378
        j_00584 = j_00584 || (!ex); live = !(!ex); // 0037c
    }
    if (live) {
        if (ex) v15 = 0x00000001u; // 00380
        m2 = ex; // 00384
        ex = ex && (0x00000001u != v3); // 00388
        j_00584 = j_00584 || (!ex); live = !(!ex); // 0038c
    }
    if (live) {
        if (ex) v15 = 0x00000004u; // 00390
        m8 = ex; // 00394
        ex = ex && (0x00000002u != v3); // 00398
        j_00584 = j_00584 || (!ex); live = !(!ex); // 0039c
    }
    if (live) {
        if (ex) v15 = 0x00000002u; // 003a0
        m10 = ex; // 003a4
        ex = ex && (0x00000003u != v3); // 003a8
        j_00584 = j_00584 || (!ex); live = !(!ex); // 003ac
    }
    if (live) {
        if (ex) v15 = 0x00000040u; // 003b0
        m12 = ex; // 003b4
        ex = ex && (0x00000004u != v3); // 003b8
        j_00584 = j_00584 || (!ex); live = !(!ex); // 003bc
    }
    if (live) {
        if (ex) v15 = 0x00000010u; // 003c0
        m14 = ex; // 003c4
        ex = ex && (0x00000005u != v3); // 003c8
        j_00584 = j_00584 || (!ex); live = !(!ex); // 003cc
    }
    if (live) {
        if (ex) v15 = 0x00000080u; // 003d0
        m16 = ex; // 003d8
        ex = ex && (0x00000006u != v3); // 003dc
        j_00584 = j_00584 || (!ex); live = !(!ex); // 003e0
    }
    if (live) {
        if (ex) v15 = 0x00000008u; // 003e4
        m18 = ex; // 003e8
        ex = ex && (0x00000007u != v3); // 003ec
        j_00584 = j_00584 || (!ex); live = !(!ex); // 003f0
    }
    if (live) {
        if (ex) v15 = 0x00001000u; // 003f4
        m20 = ex; // 003fc
        ex = ex && (0x00000008u != v3); // 00400
        j_00584 = j_00584 || (!ex); live = !(!ex); // 00404
    }
    if (live) {
        if (ex) v15 = 0x00000200u; // 00408
        m22 = ex; // 00410
        ex = ex && (0x00000009u != v3); // 00414
        j_00584 = j_00584 || (!ex); live = !(!ex); // 00418
    }
    if (live) {
        if (ex) v15 = 0x00004000u; // 0041c
        m32 = ex; // 00424
        ex = ex && (0x0000000au != v3); // 00428
        j_00584 = j_00584 || (!ex); live = !(!ex); // 0042c
    }
    if (live) {
        if (ex) v15 = 0x00008000u; // 00430
        m34 = ex; // 00438
        ex = ex && (0x0000000bu != v3); // 0043c
        j_00584 = j_00584 || (!ex); live = !(!ex); // 00440
    }
    if (live) {
        if (ex) v15 = 0x00018000u; // 00444
        m36 = ex; // 0044c
        ex = ex && (0x0000000cu != v3); // 00450
        j_00584 = j_00584 || (!ex); live = !(!ex); // 00454
    }
    if (live) {
        if (ex) v15 = 0x00040000u; // 00458
        m38 = ex; // 00460
        ex = ex && (0x0000001cu != v3); // 00464
        j_00584 = j_00584 || (!ex); live = !(!ex); // 00468
    }
    if (live) {
        if (ex) v15 = 0x00002020u; // 0046c
        m40 = ex; // 00474
        ex = ex && (0x0000001du != v3); // 00478
        j_00584 = j_00584 || (!ex); live = !(!ex); // 0047c
    }
    if (live) {
        if (ex) v15 = 0x00000005u; // 00480
        m42 = ex; // 00484
        ex = ex && (0x0000000du != v3); // 00488
        j_00584 = j_00584 || (!ex); live = !(!ex); // 0048c
    }
    if (live) {
        if (ex) v15 = 0x00008001u; // 00490
        m52 = ex; // 00498
        ex = ex && (0x0000000eu != v3); // 0049c
        j_00584 = j_00584 || (!ex); live = !(!ex); // 004a0
    }
    if (live) {
        if (ex) v15 = 0x00018001u; // 004a4
        m54 = ex; // 004ac
        ex = ex && (0x0000000fu != v3); // 004b0
        j_00584 = j_00584 || (!ex); live = !(!ex); // 004b4
    }
    if (live) {
        if (ex) v15 = 0x00000003u; // 004b8
        m56 = ex; // 004bc
        ex = ex && (0x00000010u != v3); // 004c0
        j_00584 = j_00584 || (!ex); live = !(!ex); // 004c4
    }
    if (live) {
        if (ex) v15 = 0x00001001u; // 004c8
        m58 = ex; // 004d0
        ex = ex && (0x00000011u != v3); // 004d4
        j_00584 = j_00584 || (!ex); live = !(!ex); // 004d8
    }
    if (live) {
        if (ex) v15 = 0x0000000cu; // 004dc
        m66 = ex; // 004e0
        ex = ex && (0x00000012u != v3); // 004e4
        j_00584 = j_00584 || (!ex); live = !(!ex); // 004e8
    }
    if (live) {
        if (ex) v15 = 0x0000002cu; // 004ec
        m68 = ex; // 004f0
        ex = ex && (0x00000013u != v3); // 004f4
        j_00584 = j_00584 || (!ex); live = !(!ex); // 004f8
    }
    if (live) {
        if (ex) v15 = 0x0000000au; // 004fc
        m70 = ex; // 00500
        ex = ex && (0x00000014u != v3); // 00504
        j_00584 = j_00584 || (!ex); live = !(!ex); // 00508
    }
    if (live) {
        if (ex) v15 = 0x00000422u; // 0050c
        m72 = ex; // 00514
        ex = ex && (0x00000015u != v3); // 00518
        j_00584 = j_00584 || (!ex); live = !(!ex); // 0051c
    }
    if (live) {
        if (ex) v15 = 0x00000622u; // 00520
        m74 = ex; // 00528
        ex = ex && (0x00000016u != v3); // 0052c
        j_00584 = j_00584 || (!ex); live = !(!ex); // 00530
    }
    if (live) {
        if (ex) v15 = 0x00000240u; // 00534
        m76 = ex; // 0053c
        ex = ex && (0x00000017u != v3); // 00540
        j_00584 = j_00584 || (!ex); live = !(!ex); // 00544
    }
    if (live) {
        if (ex) v15 = 0x00008040u; // 00548
        m78 = ex; // 00550
        ex = ex && (0x00000018u != v3); // 00554
        if (ex) v15 = 0x00008200u; // 00558
        m80 = ex; // 00560
        ex = ex && (0x00000019u != v3); // 00564
        vcc = ex && (0x0000001bu == v3); // 00568
        if (ex) v11 = vcc ? 0x00021010u : 0x00000000u; // 0056c
        vcc = ex && (0x0000001au != v3); // 00578
        if (ex) v15 = vcc ? v11 : 0x00021000u; // 0057c
    }
    live = live || j_00584; // 00584
    if (live) {
        ex = m0; // 00584
        if (ex) v11 = asuint(float(int(v19))); // 00588
        if (ex) v12 = asuint(fadd(asfloat(s48), -1.0f)); // 0058c
        if (ex) v13 = asuint(fadd(asfloat(s49), -1.0f)); // 00594
        if (ex) v31 = v28; // 005a8
        if (ex) v30 = asuint(fsub(1.0f, asfloat(v30))); // 005ac
        vcc = ex && (asfloat(v11) == asfloat(v12)); // 005b0
        if (ex) v17 = uint(int(asfloat(v13))); // 005b4
        if (ex) v12 = uint(int(asfloat(v12))); // 005b8
        if (ex) v11 = asuint(fmul(fadd(asfloat(v11), 0.5f), 2.0f)); // 005bc
        if (ex) v16 = vcc ? 0xffffffffu : 0x00000001u; // 005c4
        if (ex) v29 = med3_i32(v14, 0x00000000u, v17); // 005cc
        if (ex) v11 = asuint(fmad(asfloat(v11), asfloat(s50), -1.0f)); // 005d4
        if (ex) v18 = v16 + v19; // 005dc
        if (ex) v18 = med3_i32(v18, 0x00000000u, v12); // 005e0
        if (ex) v12 = med3_i32(v19, 0x00000000u, v12); // 005e8
        { uint2 w = raw_const(e_1_80, sh_1_80, 0x8u); s32 = view_dword(w, 0u); s33 = view_dword(w, 1u); s34 = view_dword(w, 2u); s35 = view_dword(w, 3u); s36 = view_dword(w, 4u); s37 = view_dword(w, 5u); s38 = view_dword(w, 6u); s39 = view_dword(w, 7u); } // 005f4
        { uint2 w = raw_const(e_1_80, sh_1_80, 0x28u); s0 = view_dword(w, 0u); s1 = view_dword(w, 1u); s2 = view_dword(w, 2u); s3 = view_dword(w, 3u); } // 005fc
        if (ex) { float4 t = tex(e_0_540).Load(int3(int(v18), int(v29), 0)); v18 = asuint(t.x); } // 00604
        if (ex) v29 = asuint(float(int(v14))); // 00610
        vcc = ex && (asfloat(v29) == asfloat(v13)); // 00614
        if (ex) v32 = vcc ? 0xffffffffu : 0x00000001u; // 00618
        if (ex) v13 = v32 + v14; // 00620
        vcc = ex && (v16 != v32); // 00624
        if (ex) v13 = med3_i32(v13, 0x00000000u, v17); // 00628
        if (ex) { float4 t = tex(e_0_540).Load(int3(int(v12), int(v13), 0)); v17 = asuint(t.x); } // 00630
        if (ex) v12 = asuint(fmul(fadd(asfloat(v29), 0.5f), 2.0f)); // 00638
        if (ex) v13 = asuint(fmul(float(int(v32)), 2.0f)); // 00640
        if (ex) v29 = asuint(fadd(asfloat(s33), 1.0f)); // 0064c
        if (ex) v32 = vcc ? 0xbf800000u : 0x3f800000u; // 00654
        if (ex) v12 = asuint(fmad(fneg(asfloat(v12)), asfloat(s51), 1.0f)); // 0065c
        if (ex) v2 = asuint(fsub(asfloat(v29), asfloat(v2))); // 00664
        if (ex) v33 = asuint(fmad(asfloat(s35), asfloat(v12), asfloat(s36))); // 00668
        if (ex) v34 = asuint(fmad(asfloat(s38), asfloat(v12), asfloat(s39))); // 00670
        if (ex) v35 = asuint(fmad(asfloat(v12), asfloat(s1), asfloat(s2))); // 00678
        if (ex) v12 = asuint(fmad(fneg(asfloat(v13)), asfloat(s51), asfloat(v12))); // 00680
        if (ex) v13 = asuint(fmul(float(int(v16)), 2.0f)); // 00688
        if (ex) v2 = asuint(rcp_(asfloat(v2))); // 00690
        if (ex) v36 = asuint(fmad(asfloat(s35), asfloat(v12), asfloat(s36))); // 00694
        if (ex) v37 = asuint(fmad(asfloat(s38), asfloat(v12), asfloat(s39))); // 0069c
        if (ex) v38 = asuint(fmad(asfloat(v12), asfloat(s1), asfloat(s2))); // 006a4
        if (ex) v13 = asuint(fmad(asfloat(v13), asfloat(s50), asfloat(v11))); // 006ac
        if (ex) v36 = asuint(fmad(asfloat(s34), asfloat(v11), asfloat(v36))); // 006b4
        if (ex) v37 = asuint(fmad(asfloat(s37), asfloat(v11), asfloat(v37))); // 006b8
        if (ex) v38 = asuint(fmad(asfloat(s0), asfloat(v11), asfloat(v38))); // 006bc
        if (ex) v2 = asuint(mul_legacy(asfloat(s32), asfloat(v2))); // 006c0
        if (ex) v33 = asuint(fmad(asfloat(s34), asfloat(v13), asfloat(v33))); // 006c4
        if (ex) v34 = asuint(fmad(asfloat(s37), asfloat(v13), asfloat(v34))); // 006c8
        if (ex) v35 = asuint(fmad(asfloat(s0), asfloat(v13), asfloat(v35))); // 006cc
        m34 = ex; // 006d0
        if (ex) v13 = asuint(mul_legacy(asfloat(v2), asfloat(v24))); // 006d4
        if (ex) v12 = asuint(mul_legacy(asfloat(v2), asfloat(v25))); // 006d8
        if (ex) v11 = asuint(fsub(asfloat(v29), abs(asfloat(v18)))); // 006e0
        if (ex) v11 = asuint(rcp_(asfloat(v11))); // 006e8
        if (ex) v18 = asuint(mul_legacy(asfloat(s32), asfloat(v11))); // 006ec
        if (ex) v11 = asuint(mul_legacy(asfloat(v2), asfloat(v23))); // 006f0
        if (ex) v33 = asuint(fmad(asfloat(v33), asfloat(v18), fneg(asfloat(v13)))); // 006f4
        if (ex) v34 = asuint(fmad(asfloat(v34), asfloat(v18), fneg(asfloat(v11)))); // 006fc
        if (ex) v18 = asuint(fmad(asfloat(v35), asfloat(v18), fneg(asfloat(v12)))); // 00704
        if (ex) v17 = asuint(fsub(asfloat(v29), abs(asfloat(v17)))); // 00710
        if (ex) v17 = asuint(rcp_(asfloat(v17))); // 00718
        if (ex) v17 = asuint(mul_legacy(asfloat(s32), asfloat(v17))); // 0071c
        if (ex) v35 = asuint(fmad(asfloat(v38), asfloat(v17), fneg(asfloat(v12)))); // 00720
        if (ex) v36 = asuint(fmad(asfloat(v36), asfloat(v17), fneg(asfloat(v13)))); // 00728
        if (ex) v17 = asuint(fmad(asfloat(v37), asfloat(v17), fneg(asfloat(v11)))); // 00730
        if (ex) v37 = asuint(mul_legacy(asfloat(v35), asfloat(v34))); // 00738
        if (ex) v37 = asuint(fmad(asfloat(v17), asfloat(v18), fneg(asfloat(v37)))); // 0073c
        if (ex) v18 = asuint(mul_legacy(asfloat(v36), asfloat(v18))); // 00744
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v33))); // 00748
        if (ex) v18 = asuint(fmad(asfloat(v35), asfloat(v33), fneg(asfloat(v18)))); // 0074c
        if (ex) v17 = asuint(fmad(asfloat(v36), asfloat(v34), fneg(asfloat(v17)))); // 00754
        if (ex) v35 = 0x00000080u & v15; // 0075c
        if (ex) v16 = asuint(mul_legacy(asfloat(v18), asfloat(v18))); // 00764
        if (ex) v16 = asuint(fmad(asfloat(v37), asfloat(v37), asfloat(v16))); // 00768
        if (ex) v16 = asuint(fmad(asfloat(v17), asfloat(v17), asfloat(v16))); // 0076c
        if (ex) v16 = asuint(rsq_(asfloat(v16))); // 00770
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v32))); // 00774
        if (ex) v18 = asuint(mul_legacy(asfloat(v16), asfloat(v18))); // 00778
        if (ex) v32 = asuint(mul_legacy(asfloat(v16), asfloat(v37))); // 0077c
        if (ex) v34 = asuint(mul_legacy(asfloat(v16), asfloat(v17))); // 00780
        if (ex) v33 = asuint(mul_legacy(asfloat(v18), asfloat(v18))); // 00784
        if (ex) v33 = asuint(fmad(asfloat(v32), asfloat(v32), asfloat(v33))); // 00788
        if (ex) v33 = asuint(fmad(asfloat(v34), asfloat(v34), asfloat(v33))); // 0078c
        if (ex) v33 = asuint(rsq_(asfloat(v33))); // 00790
        if (ex) v16 = asuint(mul_legacy(asfloat(v18), asfloat(v33))); // 00794
        if (ex) v17 = asuint(mul_legacy(asfloat(v32), asfloat(v33))); // 00798
        if (ex) v18 = asuint(mul_legacy(asfloat(v34), asfloat(v33))); // 0079c
        ex = ex && (0x00000000u == v35); // 007a0
        j_00f64 = j_00f64 || (!ex); live = !(!ex); // 007a4
    }
    if (live) {
        if (ex) v32 = 0x00002400u & v15; // 007a8
        m36 = ex; // 007b0
        ex = ex && (0x00000000u == v32); // 007b4
        j_0097c = j_0097c || (!ex); live = !(!ex); // 007b8
    }
    if (live) {
        if (ex) v26 = 0x00000005u & v15; // 007bc
        if (ex) v21 = 0x00000000u; // 007c0
        m8 = ex; // 007c4
        ex = ex && (0x00000005u != v26); // 007c8
        j_00978 = j_00978 || (!ex); live = !(!ex); // 007cc
    }
    if (live) {
        if (ex) v21 = 0x00008001u & v15; // 007d0
        if (ex) v26 = 0x00000003u & v15; // 007d8
        if (ex) v27 = 0x00001001u & v15; // 007dc
        m2 = ex && (0x00008001u == v21); // 007e4
        vcc = ex && (0x00000003u == v26); // 007f0
        m0 = ex && (0x00001001u == v27); // 007f4
        if (ex) v21 = 0x00000000u; // 00800
        m2 = m2 || vcc; scc = m2; // 00804
        m0 = m0 || m2; scc = m0; // 00808
        m0 = (m0 != true); scc = m0; // 0080c
        m2 = ex; ex = ex && m0; scc = ex; // 00810
        j_00978 = j_00978 || (!ex); live = !(!ex); // 00814
    }
    if (live) {
        if (ex) v21 = 0x0000000cu & v15; // 00818
        m10 = ex; // 0081c
        ex = ex && (0x0000000cu == v21); // 00820
        if (ex) v21 = 0x00000010u | v15; // 00824
        vcc = ex && (0.0f < asfloat(v28)); // 00828
        if (ex) v3 = vcc ? v21 : v15; // 0082c
        ex = m10 && !ex; scc = ex; // 00830
        j_0096c = j_0096c || (!ex); live = !(!ex); // 00834
    }
    if (live) {
        if (ex) v21 = 0x0000000au & v15; // 00838
        m12 = ex; // 0083c
        ex = ex && (0x0000000au == v21); // 00840
        if (ex) v21 = 0x00000010u | v15; // 00844
        vcc = ex && (0.0f < asfloat(v28)); // 00848
        if (ex) v3 = vcc ? v21 : v15; // 0084c
        ex = m12 && !ex; scc = ex; // 00850
        j_0096c = j_0096c || (!ex); live = !(!ex); // 00854
    }
    if (live) {
        if (ex) v26 = 0x00008040u & v15; // 00858
        if (ex) v21 = 0x00000000u; // 00860
        m14 = ex; // 00864
        ex = ex && (0x00008040u != v26); // 00868
        j_00960 = j_00960 || (!ex); live = !(!ex); // 00870
    }
    if (live) {
        if (ex) v21 = 0x00001000u & v15; // 00874
        m16 = ex; // 0087c
        ex = ex && (0x00000000u == v21); // 00880
        j_00910 = j_00910 || (!ex); live = !(!ex); // 00884
    }
    if (live) {
        if (ex) v21 = 0x00000010u & v15; // 00888
        m18 = ex; // 0088c
        ex = ex && (0x00000000u == v21); // 00890
        j_008d0 = j_008d0 || (!ex); live = !(!ex); // 00894
    }
    if (live) {
        if (ex) v26 = 0x00004201u & v15; // 00898
        if (ex) v21 = 0x00000000u; // 008a0
        if (ex) v3 = v15; // 008a4
        m20 = ex; // 008a8
        ex = ex && (0x00000000u == v26); // 008ac
        vcc = ex && (0x00000000u != v15); // 008b0
        m0 = ex && (0.0f < asfloat(v28)); // 008b4
        if (ex) v3 = 0x00000010u | v15; // 008bc
        vcc = m0 && vcc; scc = vcc; // 008c0
        if (ex) v21 = vcc ? v28 : 0x00000000u; // 008c4
        if (ex) v3 = vcc ? v3 : v15; // 008c8
        ex = m20; // 008cc
    }
    live = live || j_008d0; // 008d0
    if (live) {
        ex = m18 && !ex; scc = ex; // 008d0
        j_0090c = j_0090c || (!ex); live = !(!ex); // 008d4
    }
    if (live) {
        m0 = ex; // 008d8
        ex = ex && (0x0000001bu == v3); // 008dc
        if (ex) v3 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v28))); // 008e0
        if (ex) v3 = uint(asfloat(v3)); // 008e8
        if (ex) v3 = bfe_u32(v3, 0x00000004u, 0x00000004u); // 008ec
        if (ex) v3 = asuint(float(v3 & 0xffu)); // 008f4
        if (ex) v31 = asuint(mul_legacy(asfloat(0x3d888889u), asfloat(v3))); // 008f8
        ex = m0; // 00900
        if (ex) v3 = v15; // 00904
        if (ex) v21 = v31; // 00908
    }
    live = live || j_0090c; // 0090c
    if (live) {
        ex = m18; // 0090c
    }
    live = live || j_00910; // 00910
    if (live) {
        ex = m16 && !ex; scc = ex; // 00910
        j_00958 = j_00958 || (!ex); live = !(!ex); // 00914
    }
    if (live) {
        if (ex) v3 = 0x00020010u & v15; // 00918
        if (ex) v21 = 0x00000000u; // 00920
        m0 = ex; // 00924
        ex = ex && (0x00020010u == v3); // 00928
        if (ex) v3 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v28))); // 00930
        if (ex) v3 = uint(asfloat(v3)); // 00938
        if (ex) v3 = bfe_u32(v3, 0x00000004u, 0x00000004u); // 0093c
        if (ex) v3 = asuint(float(v3 & 0xffu)); // 00944
        if (ex) v21 = asuint(mul_legacy(asfloat(0x3d888889u), asfloat(v3))); // 00948
        ex = m0; // 00950
        if (ex) v3 = v15; // 00954
    }
    live = live || j_00958; // 00958
    if (live) {
        ex = m16; // 00958
        if (ex) v15 = v3; // 0095c
    }
    live = live || j_00960; // 00960
    if (live) {
        ex = m14; // 00960
        if (ex) v3 = v15; // 00964
        if (ex) v31 = v21; // 00968
    }
    live = live || j_0096c; // 0096c
    if (live) {
        ex = m10; // 0096c
        if (ex) v15 = v3; // 00970
        if (ex) v21 = v31; // 00974
    }
    live = live || j_00978; // 00978
    if (live) {
        ex = m8; // 00978
    }
    live = live || j_0097c; // 0097c
    if (live) {
        ex = m36 && !ex; scc = ex; // 0097c
        j_00f5c = j_00f5c || (!ex); live = !(!ex); // 00980
    }
    if (live) {
        if (ex) v3 = asuint(float(v14)); // 0099c
        if (ex) v28 = asuint(float(v19)); // 009a0
        if (ex) v39 = 0x00002000u & v15; // 009a4
        if (ex) v28 = asuint(fmad(asfloat(s48), asfloat(v3), asfloat(v28))); // 009ac
        if (ex) v3 = uint(asfloat(v28)); // 009b0
        if (ex) v28 = v3 >> (0x00000005u & 31u); // 009b4
        if (ex) v3 = 0x00000001u << (v3 & 31u); // 009b8
        if (ex) { float4 t = tex(e_0_480).Load(int3(int(v19), int(v14), 0)); v31 = asuint(t.x); v32 = asuint(t.y); v33 = asuint(t.z); v34 = asuint(t.w); } // 009c4
        m20 = ex; // 009d4
        if (ex) v40 = typed_x(e_0_a0, v28); // 009d8
        if (ex) { float4 t = tex(e_0_740).Load(int3(int(v19), int(v14), 0)); v35 = asuint(t.x); v36 = asuint(t.y); v37 = asuint(t.z); v38 = asuint(t.w); } // 009e0
        if (ex) v28 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v31))); // 009f0
        if (ex) v31 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v32))); // 009f8
        if (ex) v32 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v33))); // 00a00
        if (ex) v3 = v3 & v40; // 00a0c
        if (ex) v28 = uint(asfloat(v28)); // 00a10
        if (ex) v31 = uint(asfloat(v31)); // 00a14
        if (ex) v32 = uint(asfloat(v32)); // 00a18
        if (ex) v28 = (v31 << (0x00000008u & 31u)) | v28; // 00a1c
        if (ex) v31 = (v32 << (0x00000010u & 31u)) | v28; // 00a24
        if (ex) v28 = 0x00000fffu & v28; // 00a2c
        if (ex) v31 = bfe_u32(v31, 0x0000000cu, 0x0000000cu); // 00a34
        if (ex) v28 = asuint(float(v28)); // 00a3c
        if (ex) v31 = asuint(float(v31)); // 00a40
        if (ex) v28 = asuint(fmad(asfloat(0x3a000801u), asfloat(v28), -1.0f)); // 00a44
        if (ex) v31 = asuint(fmad(asfloat(0x3a000801u), asfloat(v31), -1.0f)); // 00a50
        if (ex) v32 = asuint(fsub(1.0f, abs(asfloat(v28)))); // 00a5c
        vcc = ex && (0.0f <= asfloat(v31)); // 00a64
        if (ex) v41 = asuint(fsub(asfloat(v32), abs(asfloat(v31)))); // 00a68
        if (ex) v32 = asuint(saturate(vmax(fneg(asfloat(v41)), fneg(asfloat(v41))))); // 00a70
        if (ex) v33 = vcc ? asuint(fneg(asfloat(v32))) : v32; // 00a78
        vcc = ex && (0.0f <= asfloat(v28)); // 00a80
        if (ex) v31 = asuint(fadd(asfloat(v33), asfloat(v31))); // 00a84
        if (ex) v32 = vcc ? asuint(fneg(asfloat(v32))) : v32; // 00a88
        if (ex) v33 = asuint(fsub(1.0f, asfloat(v34))); // 00a90
        if (ex) v28 = asuint(fadd(asfloat(v32), asfloat(v28))); // 00a94
        if (ex) v32 = asuint(mul_legacy(asfloat(v31), asfloat(v31))); // 00a98
        if (ex) v32 = asuint(fmad(asfloat(v28), asfloat(v28), asfloat(v32))); // 00a9c
        if (ex) v32 = asuint(fmad(asfloat(v41), asfloat(v41), asfloat(v32))); // 00aa0
        if (ex) v42 = asuint(rsq_(asfloat(v32))); // 00aa4
        if (ex) v32 = asuint(mul_legacy(asfloat(v28), asfloat(v42))); // 00aa8
        if (ex) v28 = asuint(mul_legacy(asfloat(v31), asfloat(v42))); // 00aac
        if (ex) v31 = asuint(mul_legacy(asfloat(v42), asfloat(v41))); // 00ab0
        ex = ex && (0x00000000u == v39); // 00ab4
        j_00e54 = j_00e54 || (!ex); live = !(!ex); // 00ab8
    }
    if (live) {
        if (ex) v34 = v15 >> (0x0000000au & 31u); // 00abc
        if (ex) v39 = 0x00000000u; // 00ac0
        m22 = ex; // 00ac4
        if (ex) v38 = 0x00000001u & v34; // 00acc
        if (ex) v34 = 0x00000000u; // 00ad0
        ex = ex && (0x00000001u == v38); // 00ad4
        j_00e4c = j_00e4c || (!ex); live = !(!ex); // 00ad8
    }
    if (live) {
        if (ex) v21 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v21))); // 00adc
        if (ex) v41 = 0x00000000u; // 00aec
        if (ex) v43 = 0x3f800000u; // 00af0
        if (ex) v46 = v6; // 00af4
        if (ex) v34 = uint(asfloat(v21)); // 00af8
        if (ex) v21 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v35))); // 00afc
        if (ex) v35 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v36))); // 00b04
        if (ex) v40 = v43; // 00b0c
        if (ex) v39 = v41; // 00b10
        if (ex) v34 = bfe_u32(v34, 0x00000006u, 0x00000001u); // 00b14
        if (ex) v21 = uint(asfloat(v21)); // 00b1c
        if (ex) v36 = uint(asfloat(v35)); // 00b20
        if (ex) v38 = v41; // 00b24
        if (ex) v44 = v41; // 00b28
        if (ex) v42 = v41; // 00b2c
        if (ex) v45 = v43; // 00b30
        if (ex) v35 = v36 << (0x00000008u & 31u); // 00b34
        if (ex) v47 = v8; // 00b38
        if (ex) v48 = v7; // 00b3c
        m38 = ex; // 00b40
        if (ex) v35 = (v35 & 0x00000700u) | v21; // 00b44
        if (ex) v21 = 0x00000008u & v36; // 00b50
        if (ex) v36 = v41; // 00b54
        vcc = ex && (0x00000000u == v21); // 00b58
        if (ex) v21 = vcc ? v37 : 0x00000000u; // 00b5c
        ex = ex && (0x000007ffu != v35); // 00b60
        j_00cd0 = j_00cd0 || (!ex); live = !(!ex); // 00b68
    }
    if (live) {
        if (ex) v46 = v6; // 00b74
        if (ex) v47 = v8; // 00b78
        if (ex) v48 = v7; // 00b7c
        m40 = ex; // 00b80
        if (ex) { uint2 w = raw_at(e_0_1e0, sh_0_1e0, v35 * 32u); v49 = view_dword(w, 0u); v50 = view_dword(w, 1u); v51 = view_dword(w, 2u); } // 00b88
        if (ex) { uint2 w = raw_at(e_0_1e0, sh_0_1e0, (v35 * 32u + 12u)); v38 = view_dword(w, 0u); v39 = view_dword(w, 1u); v40 = view_dword(w, 2u); } // 00b90
        if (ex) v36 = asuint(mul_legacy(asfloat(v50), asfloat(v39))); // 00b9c
        if (ex) v36 = asuint(fmad(asfloat(v49), asfloat(v38), asfloat(v36))); // 00ba0
        if (ex) v36 = asuint(fmad(asfloat(v51), asfloat(v40), asfloat(v36))); // 00ba4
        if (ex) v41 = asuint(fmad(asfloat(v39), fneg(asfloat(v36)), asfloat(v50))); // 00ba8
        if (ex) v43 = asuint(fmad(asfloat(v38), fneg(asfloat(v36)), asfloat(v49))); // 00bb0
        if (ex) v36 = asuint(fmad(asfloat(v40), fneg(asfloat(v36)), asfloat(v51))); // 00bb8
        if (ex) v42 = asuint(mul_legacy(asfloat(v41), asfloat(v41))); // 00bc0
        if (ex) v42 = asuint(fmad(asfloat(v43), asfloat(v43), asfloat(v42))); // 00bc4
        if (ex) v42 = asuint(fmad(asfloat(v36), asfloat(v36), asfloat(v42))); // 00bc8
        if (ex) v44 = asuint(rsq_(asfloat(v42))); // 00bcc
        if (ex) v45 = asuint(mul_legacy(asfloat(v43), asfloat(v44))); // 00bd0
        if (ex) v43 = asuint(mul_legacy(asfloat(v40), asfloat(v49))); // 00bd4
        if (ex) v42 = asuint(mul_legacy(asfloat(v41), asfloat(v44))); // 00bd8
        if (ex) v41 = asuint(mul_legacy(asfloat(v39), asfloat(v51))); // 00bdc
        if (ex) v36 = asuint(mul_legacy(asfloat(v36), asfloat(v44))); // 00be0
        if (ex) v43 = asuint(fmad(asfloat(v38), asfloat(v51), fneg(asfloat(v43)))); // 00be4
        if (ex) v41 = asuint(fmad(asfloat(v40), asfloat(v50), fneg(asfloat(v41)))); // 00bec
        if (ex) v50 = asuint(mul_legacy(asfloat(v38), asfloat(v50))); // 00bf4
        if (ex) v44 = asuint(mul_legacy(asfloat(v43), asfloat(v43))); // 00bf8
        if (ex) v49 = asuint(fmad(asfloat(v39), asfloat(v49), fneg(asfloat(v50)))); // 00bfc
        if (ex) v44 = asuint(fmad(asfloat(v41), asfloat(v41), asfloat(v44))); // 00c04
        if (ex) v44 = asuint(fmad(asfloat(v49), asfloat(v49), asfloat(v44))); // 00c08
        if (ex) v50 = asuint(rsq_(asfloat(v44))); // 00c0c
        if (ex) v44 = asuint(mul_legacy(asfloat(v41), asfloat(v50))); // 00c10
        if (ex) v43 = asuint(mul_legacy(asfloat(v43), asfloat(v50))); // 00c14
        if (ex) v41 = asuint(mul_legacy(asfloat(v49), asfloat(v50))); // 00c18
        ex = ex && (1.0f > asfloat(v37)); // 00c1c
        j_00cd0 = j_00cd0 || (!ex); live = !(!ex); // 00c20
    }
    if (live) {
        { uint2 w = cbv_at(e_0_840, 0x38u); s42 = view_dword(w, 0u); s43 = view_dword(w, 1u); } // 00c24
        s0 = 0x00000000u; // 00c34
        s1 = 0x00c00000u; // 00c38
        s2 = 0x18500000u; // 00c40
        s3 = 0x00000000u; // 00c48
        if (ex) v37 = asuint(fsub(1.0f, asfloat(v37))); // 00c4c
        if (ex) v46 = asuint(mul_legacy(asfloat(s43), asfloat(v26))); // 00c54
        if (ex) v47 = asuint(mul_legacy(asfloat(s43), asfloat(v27))); // 00c58
        if (ex) { float4 t = tex(e_0_2c0).SampleLevel(SAMPLER_00000000_00c00000_18500000_00000000, float2(asfloat(v46), asfloat(v47)), 0.0f); v46 = asuint(t.x); v47 = asuint(t.y); } // 00c5c
        if (ex) v47 = asuint(fmad(asfloat(v47), 2.0f, -1.0f)); // 00c6c
        if (ex) v46 = asuint(fmad(asfloat(v46), 2.0f, -1.0f)); // 00c74
        if (ex) v47 = asuint(mul_legacy(asfloat(s42), asfloat(v47))); // 00c7c
        if (ex) v46 = asuint(mul_legacy(asfloat(s42), asfloat(v46))); // 00c80
        if (ex) v48 = asuint(mul_legacy(asfloat(v47), asfloat(v43))); // 00c84
        if (ex) v49 = asuint(mul_legacy(asfloat(v47), asfloat(v44))); // 00c88
        if (ex) v47 = asuint(mul_legacy(asfloat(v47), asfloat(v41))); // 00c8c
        if (ex) v48 = asuint(fmad(asfloat(v46), asfloat(v42), asfloat(v48))); // 00c90
        if (ex) v49 = asuint(fmad(asfloat(v46), asfloat(v45), asfloat(v49))); // 00c94
        if (ex) v47 = asuint(fmad(asfloat(v46), asfloat(v36), asfloat(v47))); // 00c98
        if (ex) v50 = asuint(fmad(asfloat(v48), asfloat(v37), asfloat(v8))); // 00c9c
        if (ex) v46 = asuint(fmad(asfloat(v49), asfloat(v37), asfloat(v7))); // 00ca4
        if (ex) v37 = asuint(fmad(asfloat(v47), asfloat(v37), asfloat(v6))); // 00cac
        if (ex) v48 = asuint(mul_legacy(asfloat(v50), asfloat(v50))); // 00cb4
        if (ex) v48 = asuint(fmad(asfloat(v46), asfloat(v46), asfloat(v48))); // 00cb8
        if (ex) v48 = asuint(fmad(asfloat(v37), asfloat(v37), asfloat(v48))); // 00cbc
        if (ex) v49 = asuint(rsq_(asfloat(v48))); // 00cc0
        if (ex) v48 = asuint(mul_legacy(asfloat(v46), asfloat(v49))); // 00cc4
        if (ex) v47 = asuint(mul_legacy(asfloat(v50), asfloat(v49))); // 00cc8
        if (ex) v46 = asuint(mul_legacy(asfloat(v37), asfloat(v49))); // 00ccc
    }
    live = live || j_00cd0; // 00cd0
    if (live) {
        ex = m38; // 00cd0
        if (ex) v28 = asuint(fsub(asfloat(v28), asfloat(v47))); // 00cd4
        if (ex) v32 = asuint(fsub(asfloat(v32), asfloat(v48))); // 00cd8
        vcc = ex && (0x000007ffu != v35); // 00cdc
        m0 = ex && (asfloat(0x3ca0a0a1u) < asfloat(v21)); // 00ce4
        if (ex) v35 = 0x00000001u | v15; // 00cf0
        if (ex) v47 = asuint(fmad(asfloat(v28), asfloat(v33), asfloat(v47))); // 00cf4
        if (ex) v28 = asuint(fsub(asfloat(v31), asfloat(v46))); // 00cf8
        if (ex) v48 = asuint(fmad(asfloat(v32), asfloat(v33), asfloat(v48))); // 00cfc
        m0 = m0 && vcc; scc = m0; // 00d00
        if (ex) v31 = asuint(mul_legacy(asfloat(v47), asfloat(v47))); // 00d04
        if (ex) v46 = asuint(fmad(asfloat(v28), asfloat(v33), asfloat(v46))); // 00d08
        if (ex) v31 = asuint(fmad(asfloat(v48), asfloat(v48), asfloat(v31))); // 00d0c
        if (ex) v31 = asuint(fmad(asfloat(v46), asfloat(v46), asfloat(v31))); // 00d10
        if (ex) v31 = asuint(rsq_(asfloat(v31))); // 00d14
        if (ex) v32 = asuint(mul_legacy(asfloat(v31), asfloat(v48))); // 00d18
        if (ex) v28 = asuint(mul_legacy(asfloat(v31), asfloat(v47))); // 00d1c
        if (ex) v31 = asuint(mul_legacy(asfloat(v31), asfloat(v46))); // 00d20
        m8 = ex; ex = ex && m0; scc = ex; // 00d24
        j_00e40 = j_00e40 || (!ex); live = !(!ex); // 00d28
    }
    if (live) {
        if (ex) v27 = asuint(fmad(asfloat(v27), 2.0f, -1.0f)); // 00d2c
        if (ex) v26 = asuint(fmad(asfloat(v26), 2.0f, -1.0f)); // 00d34
        { uint2 w = cbv_at(e_0_840, 0x50u); s0 = view_dword(w, 0u); s1 = view_dword(w, 1u); s2 = view_dword(w, 2u); s3 = view_dword(w, 3u); } // 00d40
        if (ex) v35 = 0x00000805u | v15; // 00d48
        { uint2 w = cbv_at(e_0_840, 0x40u); s10 = view_dword(w, 0u); } // 00d50
        if (ex) v30 = asuint(mul_legacy(asfloat(v27), asfloat(v27))); // 00d58
        if (ex) v37 = asuint(mul_legacy(asfloat(v42), asfloat(v26))); // 00d5c
        if (ex) v15 = asuint(mul_legacy(asfloat(v45), asfloat(v26))); // 00d60
        if (ex) v30 = asuint(fmad(asfloat(v26), asfloat(v26), asfloat(v30))); // 00d64
        if (ex) v37 = asuint(fmad(asfloat(v43), asfloat(v27), asfloat(v37))); // 00d68
        if (ex) v26 = asuint(mul_legacy(asfloat(v36), asfloat(v26))); // 00d6c
        if (ex) v15 = asuint(fmad(asfloat(v44), asfloat(v27), asfloat(v15))); // 00d70
        if (ex) v30 = asuint(sqrt_(asfloat(v30))); // 00d74
        if (ex) v42 = asuint(mul_legacy(asfloat(v37), asfloat(v37))); // 00d78
        if (ex) v26 = asuint(fmad(asfloat(v41), asfloat(v27), asfloat(v26))); // 00d7c
        if (ex) v42 = asuint(fmad(asfloat(v15), asfloat(v15), asfloat(v42))); // 00d80
        if (ex) v30 = asuint(saturate(mul_legacy(asfloat(s0), asfloat(v30)))); // 00d88
        if (ex) v42 = asuint(fmad(asfloat(v26), asfloat(v26), asfloat(v42))); // 00d90
        if (ex) v30 = asuint(log2_(asfloat(v30))); // 00d94
        if (ex) v27 = asuint(rsq_(asfloat(v42))); // 00d98
        if (ex) v30 = asuint(mul_legacy(asfloat(s2), asfloat(v30))); // 00d9c
        if (ex) v15 = asuint(fmad(fneg(asfloat(v15)), asfloat(v27), fneg(asfloat(v38)))); // 00da0
        if (ex) v30 = asuint(exp2_(asfloat(v30))); // 00da8
        if (ex) v26 = asuint(fmad(fneg(asfloat(v26)), asfloat(v27), fneg(asfloat(v40)))); // 00dac
        if (ex) v36 = asuint(mul_legacy(asfloat(s1), asfloat(v15))); // 00db4
        if (ex) v38 = asuint(fmad(asfloat(s1), asfloat(v15), asfloat(v38))); // 00db8
        if (ex) v15 = asuint(fmad(fneg(asfloat(v37)), asfloat(v27), fneg(asfloat(v39)))); // 00dbc
        if (ex) v27 = asuint(mul_legacy(asfloat(s1), asfloat(v26))); // 00dc4
        if (ex) v40 = asuint(fmad(asfloat(s1), asfloat(v26), asfloat(v40))); // 00dc8
        if (ex) v38 = asuint(fmad(fneg(asfloat(v30)), asfloat(v36), asfloat(v38))); // 00dcc
        if (ex) v36 = asuint(mul_legacy(asfloat(s1), asfloat(v15))); // 00dd4
        if (ex) v39 = asuint(fmad(asfloat(s1), asfloat(v15), asfloat(v39))); // 00dd8
        if (ex) v40 = asuint(fmad(fneg(asfloat(v30)), asfloat(v27), asfloat(v40))); // 00ddc
        if (ex) v39 = asuint(fmad(fneg(asfloat(v30)), asfloat(v36), asfloat(v39))); // 00de4
        if (ex) v30 = s10; // 00dec
        if (ex) v15 = asuint(mul_legacy(asfloat(v39), asfloat(v39))); // 00df0
        if (ex) v15 = asuint(fmad(asfloat(v38), asfloat(v38), asfloat(v15))); // 00df4
        if (ex) v15 = asuint(fmad(asfloat(v40), asfloat(v40), asfloat(v15))); // 00df8
        if (ex) v15 = asuint(rsq_(asfloat(v15))); // 00dfc
        if (ex) v26 = asuint(fmad(asfloat(v38), asfloat(v15), fneg(asfloat(v7)))); // 00e00
        if (ex) v7 = asuint(fmad(asfloat(v26), asfloat(v21), asfloat(v7))); // 00e08
        if (ex) v26 = asuint(fmad(asfloat(v39), asfloat(v15), fneg(asfloat(v8)))); // 00e0c
        if (ex) v15 = asuint(fmad(asfloat(v40), asfloat(v15), fneg(asfloat(v6)))); // 00e14
        if (ex) v8 = asuint(fmad(asfloat(v26), asfloat(v21), asfloat(v8))); // 00e1c
        if (ex) v6 = asuint(fmad(asfloat(v15), asfloat(v21), asfloat(v6))); // 00e20
        if (ex) v26 = asuint(mul_legacy(asfloat(v8), asfloat(v8))); // 00e24
        if (ex) v26 = asuint(fmad(asfloat(v7), asfloat(v7), asfloat(v26))); // 00e28
        if (ex) v26 = asuint(fmad(asfloat(v6), asfloat(v6), asfloat(v26))); // 00e2c
        if (ex) v21 = asuint(rsq_(asfloat(v26))); // 00e30
        if (ex) v7 = asuint(mul_legacy(asfloat(v7), asfloat(v21))); // 00e34
        if (ex) v8 = asuint(mul_legacy(asfloat(v8), asfloat(v21))); // 00e38
        if (ex) v6 = asuint(mul_legacy(asfloat(v6), asfloat(v21))); // 00e3c
    }
    live = live || j_00e40; // 00e40
    if (live) {
        ex = m8; // 00e40
        if (ex) v39 = v33; // 00e44
        if (ex) v15 = v35; // 00e48
    }
    live = live || j_00e4c; // 00e4c
    if (live) {
        ex = m22; // 00e4c
        if (ex) v21 = 0x00000000u; // 00e50
    }
    live = live || j_00e54; // 00e54
    if (live) {
        ex = m20 && !ex; scc = ex; // 00e54
        j_00f00 = j_00f00 || (!ex); live = !(!ex); // 00e58
    }
    if (live) {
        if (ex) v26 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v35))); // 00e60
        vcc = ex && (0x00000000u != v3); // 00e68
        if (ex) v15 = 0x00000010u | v15; // 00e6c
        if (ex) v34 = 0x00000000u; // 00e70
        m0 = ex; // 00e74
        if (ex) v27 = uint(asfloat(v26)); // 00e78
        if (ex) v26 = vcc ? v33 : 0x00000000u; // 00e7c
        if (ex) v27 = (v27 & 0x00000080u) | v3; // 00e80
        ex = ex && (0x00000000u != v27); // 00e8c
        if (ex) v21 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v21))); // 00e90
        if (ex) v21 = uint(asfloat(v21)); // 00e98
        if (ex) v34 = bfe_u32(v21, 0x00000006u, 0x00000001u); // 00e9c
        ex = m0; // 00ea4
        if (ex) v39 = 0x00000000u; // 00ea8
        m0 = ex; ex = ex && vcc; scc = ex; // 00eac
        j_00ef8 = j_00ef8 || (!ex); live = !(!ex); // 00eb0
    }
    if (live) {
        if (ex) v21 = asuint(fsub(asfloat(v28), asfloat(v8))); // 00eb4
        if (ex) v27 = asuint(fsub(asfloat(v32), asfloat(v7))); // 00eb8
        if (ex) v28 = asuint(fsub(asfloat(v31), asfloat(v6))); // 00ebc
        if (ex) v39 = v33; // 00ec0
        if (ex) v21 = asuint(fmad(asfloat(v26), asfloat(v21), asfloat(v8))); // 00ec4
        if (ex) v27 = asuint(fmad(asfloat(v26), asfloat(v27), asfloat(v7))); // 00ecc
        if (ex) v26 = asuint(fmad(asfloat(v26), asfloat(v28), asfloat(v6))); // 00ed4
        if (ex) v31 = asuint(mul_legacy(asfloat(v21), asfloat(v21))); // 00edc
        if (ex) v31 = asuint(fmad(asfloat(v27), asfloat(v27), asfloat(v31))); // 00ee0
        if (ex) v31 = asuint(fmad(asfloat(v26), asfloat(v26), asfloat(v31))); // 00ee4
        if (ex) v31 = asuint(rsq_(asfloat(v31))); // 00ee8
        if (ex) v32 = asuint(mul_legacy(asfloat(v31), asfloat(v27))); // 00eec
        if (ex) v28 = asuint(mul_legacy(asfloat(v31), asfloat(v21))); // 00ef0
        if (ex) v31 = asuint(mul_legacy(asfloat(v31), asfloat(v26))); // 00ef4
    }
    live = live || j_00ef8; // 00ef8
    if (live) {
        ex = m0; // 00ef8
        if (ex) v21 = v38; // 00efc
    }
    live = live || j_00f00; // 00f00
    if (live) {
        ex = m20; // 00f00
        if (ex) v3 = (v15 & 0x00000400u) | v3; // 00f04
        m0 = ex && (0x00000000u != v34); // 00f10
        vcc = ex && (0x00000000u != v3); // 00f18
        m0 = vcc && m0; scc = m0; // 00f1c
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 00f20
        j_00f5c = j_00f5c || (!ex); live = !(!ex); // 00f24
    }
    if (live) {
        if (ex) v3 = asuint(fsub(asfloat(v28), asfloat(v8))); // 00f28
        if (ex) v26 = asuint(fsub(asfloat(v32), asfloat(v7))); // 00f2c
        if (ex) v8 = asuint(fmad(asfloat(v39), asfloat(v3), asfloat(v8))); // 00f30
        if (ex) v3 = asuint(fsub(asfloat(v31), asfloat(v6))); // 00f34
        if (ex) v7 = asuint(fmad(asfloat(v39), asfloat(v26), asfloat(v7))); // 00f38
        if (ex) v26 = asuint(mul_legacy(asfloat(v8), asfloat(v8))); // 00f3c
        if (ex) v6 = asuint(fmad(asfloat(v39), asfloat(v3), asfloat(v6))); // 00f40
        if (ex) v26 = asuint(fmad(asfloat(v7), asfloat(v7), asfloat(v26))); // 00f44
        if (ex) v26 = asuint(fmad(asfloat(v6), asfloat(v6), asfloat(v26))); // 00f48
        if (ex) v3 = asuint(rsq_(asfloat(v26))); // 00f4c
        if (ex) v7 = asuint(mul_legacy(asfloat(v3), asfloat(v7))); // 00f50
        if (ex) v8 = asuint(mul_legacy(asfloat(v3), asfloat(v8))); // 00f54
        if (ex) v6 = asuint(mul_legacy(asfloat(v3), asfloat(v6))); // 00f58
    }
    live = live || j_00f5c; // 00f5c
    if (live) {
        ex = m36; // 00f5c
        if (ex) v31 = v21; // 00f60
    }
    live = live || j_00f64; // 00f64
    if (live) {
        ex = m34; // 00f64
        if (ex) v26 = 0x00000000u; // 00f68
        if (ex) v21 = 0x00000007u & v10; // 00f6c
        m34 = ex; // 00f70
        if (ex) v3 = v26; // 00f74
        ex = ex && (0x00000007u != v21); // 00f78
        j_05408 = j_05408 || (!ex); live = !(!ex); // 00f7c
    }
    if (live) {
        if (ex) v3 = 0x00000490u & v15; // 00f90
        m50 = ex; // 00f98
        ex = ex && (0x00000000u == v3); // 00f9c
        j_031f8 = j_031f8 || (!ex); live = !(!ex); // 00fa0
    }
    if (live) {
        { uint2 w = raw_const(e_1_0, sh_1_0, 0x110u); s0 = view_dword(w, 0u); s1 = view_dword(w, 1u); s2 = view_dword(w, 2u); s3 = view_dword(w, 3u); } // 00fa8
        if (ex) v26 = 0x00000000u; // 00fb0
        m66 = ex; // 00fb4
        if (ex) v3 = asuint(mul_legacy(asfloat(s1), asfloat(v8))); // 00fbc
        if (ex) v3 = asuint(fmad(asfloat(v7), fneg(asfloat(s0)), fneg(asfloat(v3)))); // 00fc0
        if (ex) v3 = asuint(fmad(fneg(asfloat(v6)), asfloat(s2), asfloat(v3))); // 00fc8
        if (ex) v27 = asuint(fadd(asfloat(0x3c23d70au), asfloat(v3))); // 00fd0
        if (ex) v3 = v26; // 00fd8
        ex = ex && (0.0f <= asfloat(v27)); // 00fdc
        j_031f4 = j_031f4 || (!ex); live = !(!ex); // 00fe0
    }
    if (live) {
        if (ex) { float4 t = tex(e_0_4a0).Load(int3(int(v19), int(v14), 0)); v26 = asuint(t.x); } // 00ff0
        if (ex) v27 = v15 >> (0x00000006u & 31u); // 00ffc
        { uint2 w = cbv_at(e_1_120, 0x30u); s56 = view_dword(w, 0u); s57 = view_dword(w, 1u); s58 = view_dword(w, 2u); s59 = view_dword(w, 3u); } // 01000
        { uint2 w = cbv_at(e_1_120, 0x118u); s33 = view_dword(w, 0u); } // 01008
        vcc = ex && (0.0f == asfloat(v30)); // 01010
        if (ex) v3 = 0x3f800000u; // 01014
        if (ex) v27 = 0x00000001u & v27; // 01018
        m0 = ex && (0x00000001u == v27); // 0101c
        vcc = vcc && m0; scc = vcc; // 01024
        s2 = s33 >> (0x00000001u & 31u); scc = (s2 != 0u); // 0102c
        s2 = 0x00000001u & s2; scc = (s2 != 0u); // 01030
        scc = (s2 == 0x00000001u); // 01034
        m20 = scc ? ex : false; // 01038
        if (ex) v26 = asuint(fsub(asfloat(v29), asfloat(v26))); // 01040
        if (ex) v26 = asuint(rcp_(asfloat(v26))); // 01044
        if (ex) v26 = asuint(mul_legacy(asfloat(s32), asfloat(v26))); // 01048
        if (ex) v26 = vcc ? v26 : v2; // 0104c
        vcc = ex && !m64; scc = vcc; // 01050
        if (ex) v27 = asuint(fadd(asfloat(0xc2960000u), asfloat(v26))); // 01054
        if (ex) v27 = asuint(saturate(mul_legacy(asfloat(0x3dcccccdu), asfloat(v27)))); // 0105c
        if (ex) v27 = m20 ? v27 : 0x3f800000u; // 01068
        j_011bc = j_011bc || (!vcc); live = !(!vcc); // 01070
    }
    if (live) {
        if (ex) v3 = asuint(fmad(asfloat(v26), asfloat(v24), asfloat(s56))); // 01084
        if (ex) v24 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(s57))); // 0108c
        if (ex) v25 = asuint(fmad(asfloat(v26), asfloat(v25), asfloat(s58))); // 01094
        if (ex) v23 = 0x00000000u; // 0109c
        if (ex) v30 = 0x3f800000u; // 010a0
        { uint2 w = raw_const(e_0_120, sh_0_120, 0x244u); s22 = view_dword(w, 0u); s23 = view_dword(w, 1u); } // 010a8
        { uint2 w = cbv_at(e_1_e0, 0x210u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); s10 = view_dword(w, 2u); s11 = view_dword(w, 3u); s12 = view_dword(w, 4u); s13 = view_dword(w, 5u); s14 = view_dword(w, 6u); s15 = view_dword(w, 7u); } // 010b0
        { uint2 w = cbv_at(e_1_e0, 0x230u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 010b8
        if (ex) v28 = asuint(mul_legacy(asfloat(s8), asfloat(v3))); // 010c4
        if (ex) v29 = asuint(mul_legacy(asfloat(s12), asfloat(v3))); // 010c8
        if (ex) v3 = asuint(mul_legacy(asfloat(s16), asfloat(v3))); // 010cc
        if (ex) v28 = asuint(fmad(asfloat(s9), asfloat(v24), asfloat(v28))); // 010d0
        if (ex) v29 = asuint(fmad(asfloat(s13), asfloat(v24), asfloat(v29))); // 010d4
        if (ex) v3 = asuint(fmad(asfloat(s17), asfloat(v24), asfloat(v3))); // 010d8
        if (ex) v28 = asuint(fmad(asfloat(s10), asfloat(v25), asfloat(v28))); // 010dc
        if (ex) v29 = asuint(fmad(asfloat(s14), asfloat(v25), asfloat(v29))); // 010e0
        if (ex) v3 = asuint(fmad(asfloat(s18), asfloat(v25), asfloat(v3))); // 010e4
        if (ex) v28 = asuint(fadd(asfloat(s11), asfloat(v28))); // 010e8
        if (ex) v29 = asuint(fadd(asfloat(s15), asfloat(v29))); // 010ec
        if (ex) v3 = asuint(fadd(asfloat(s19), asfloat(v3))); // 010f0
        if (ex) v24 = asuint(fmad(asfloat(v28), 2.0f, -1.0f)); // 010f4
        if (ex) v25 = asuint(fmad(asfloat(v29), 2.0f, -1.0f)); // 010fc
        m0 = ex && (abs(asfloat(v24)) <= 1.0f); // 01108
        m2 = ex && (abs(asfloat(v25)) <= 1.0f); // 01110
        if (ex) v32 = 0x7fffffffu & v24; // 01118
        if (ex) v33 = 0x7fffffffu & v25; // 01120
        if (ex) v24 = v23; // 01128
        if (ex) v25 = v23; // 0112c
        m0 = m0 && m2; scc = m0; // 01130
        m16 = ex; ex = ex && m0; scc = ex; // 01134
        j_01188 = j_01188 || (!ex); live = !(!ex); // 01138
    }
    if (live) {
        if (ex) v23 = 0x3f800000u; // 01144
        s0 = 0x00000092u; // 01148
        s1 = 0x00c00000u; // 0114c
        s2 = 0x14500000u; // 01154
        s3 = 0x00000000u; // 0115c
        if (ex) { float4 t = tex(e_0_4e0).SampleLevel(SAMPLER_00000092_00c00000_14500000_00000000, float2(asfloat(v28), asfloat(v29)), asfloat(v23)); v23 = asuint(t.x); v24 = asuint(t.y); v25 = asuint(t.z); } // 01164
        if (ex) v28 = asuint(vmax(asfloat(v32), asfloat(v33))); // 01170
        if (ex) v28 = asuint(fadd(asfloat(0xbf666666u), asfloat(v28))); // 01174
        if (ex) v30 = asuint(saturate(mul_legacy(asfloat(0x41200000u), asfloat(v28)))); // 0117c
    }
    live = live || j_01188; // 01188
    if (live) {
        ex = m16; // 01188
        if (ex) v3 = asuint(fmad(asfloat(v24), asfloat(v3), fneg(asfloat(v23)))); // 01190
        if (ex) v3 = asuint(vmax(0.0f, asfloat(v3))); // 01198
        if (ex) v3 = asuint(vmin(asfloat(v25), asfloat(v3))); // 0119c
        if (ex) v3 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v3))); // 011a0
        if (ex) v3 = asuint(exp2_(asfloat(v3))); // 011a8
        if (ex) v3 = asuint(saturate(fadd(asfloat(v3), asfloat(s23)))); // 011ac
        if (ex) v23 = asuint(fsub(asfloat(s22), asfloat(v3))); // 011b4
        if (ex) v3 = asuint(fmad(asfloat(v23), asfloat(v30), asfloat(v3))); // 011b8
    }
    live = live || j_011bc; // 011bc
    if (live) {
        if (ex) v9 = uint(int(asfloat(v9))); // 011c4
        if (ex) v20 = uint(int(asfloat(v20))); // 011c8
        vcc = ex && (0x00000000u == v21); // 011d4
        s23 = s33 & 0x00000002u; scc = (s23 != 0u); // 011d8
        if (ex) v9 = 0x0000003fu & v9; // 011dc
        if (ex) v23 = 0x0000003fu & v20; // 011e0
        if (ex) v20 = 0x00000000u; // 011e4
        if (ex) { float4 t = tex_array(e_0_5e0).Load(int4(int(v9), int(v23), int(v20), 0)); v9 = asuint(t.x); } // 011ec
        { uint2 w = raw_const(e_0_140, sh_0_140, 0x5f0u); s22 = view_dword(w, 0u); } // 011f8
        s0 = s22 & 0x0000003fu; scc = (s0 != 0u); // 01204
        if (ex) v23 = asuint(float(s0 & 0xffu)); // 01208
        m0 = ex && (0.0f < asfloat(v31)); // 0120c
        m2 = vcc && m0; scc = m2; // 01214
        if (ex) v9 = asuint(fmad(asfloat(0x3f1e377au), asfloat(v23), asfloat(v9))); // 0121c
        if (ex) v9 = asuint(fract_(asfloat(v9))); // 01224
        { bool t = m2; m2 = ex; ex = ex && t; scc = ex; } // 01228
        j_01270 = j_01270 || (!ex); live = !(!ex); // 0122c
    }
    if (live) {
        if (ex) { uint2 w = raw_at(e_0_260, sh_0_260, (v22 * 48u + 12u)); v20 = view_dword(w, 0u); } // 0123c
        if (ex) v20 = v20 >> (0x00000010u & 31u); // 01254
        if (ex) { uint2 w = raw_at(e_0_60, sh_0_60, (v20 * 32u + 24u)); v20 = view_dword(w, 0u); } // 0125c
        if (ex) v20 = bfe_u32(v20, 0x00000014u, 0x00000001u); // 01268
    }
    live = live || j_01270; // 01270
    if (live) {
        ex = m2; // 01270
        if (ex) v22 = 0x3f800000u; // 01274
        m2 = ex; // 01278
        ex = ex && (0x00000000u != v20); // 0127c
        j_012bc = j_012bc || (!ex); live = !(!ex); // 01280
    }
    if (live) {
        { uint2 w = raw_const(e_1_0, sh_1_0, 0x110u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); s10 = view_dword(w, 2u); s11 = view_dword(w, 3u); } // 01284
        if (ex) v20 = asuint(mul_legacy(asfloat(s9), asfloat(v8))); // 01290
        if (ex) v20 = asuint(fmad(asfloat(s8), asfloat(v7), asfloat(v20))); // 01294
        if (ex) v20 = asuint(fmad(asfloat(s10), asfloat(v6), asfloat(v20))); // 01298
        if (ex) v20 = asuint(saturate(mul_legacy(asfloat(0x40a00000u), asfloat(v20)))); // 0129c
        if (ex) v22 = asuint(fadd(fmul(-2.0f, asfloat(v20)), asfloat(0x40400000u))); // 012a8
        if (ex) v20 = asuint(mul_legacy(asfloat(v20), asfloat(v20))); // 012b0
        if (ex) v22 = asuint(saturate(fmad(fneg(asfloat(v20)), asfloat(v22), 1.0f))); // 012b4
    }
    live = live || j_012bc; // 012bc
    if (live) {
        ex = m2; // 012bc
        if (ex) v3 = asuint(mul_legacy(asfloat(v22), asfloat(v3))); // 012c0
        vcc = ex && (asfloat(0x38d1b717u) < asfloat(v22)); // 012c4
        m56 = ex; // 012cc
        if (ex) v3 = vcc ? v3 : v22; // 012d0
        ex = ex && (asfloat(0x38d1b717u) < asfloat(v3)); // 012d4
        j_031d8 = j_031d8 || (!ex); live = !(!ex); // 012dc
    }
    if (live) {
        if (ex) v20 = asuint(fsub(1.0f, asfloat(v27))); // 012e0
        vcc = ex && !m62; scc = vcc; // 012e4
        j_01698 = j_01698 || (!vcc); live = !(!vcc); // 012e8
    }
    if (live) {
        if (ex) v22 = m20 ? 0x00000000u : v20; // 012f4
        scc = (s23 == 0x00000000u); // 012fc
        j_0166c = j_0166c || (!scc); live = !(!scc); // 01300
    }
    if (live) {
        { uint2 w = raw_const(e_0_140, sh_0_140, 0x5fcu); s2 = view_dword(w, 0u); s3 = view_dword(w, 1u); } // 01304
        if (ex) v23 = s2 + v19; // 01310
        if (ex) v24 = s3 + v14; // 01314
        m2 = ex; // 01318
        if (ex) v23 = asuint(float(v23)); // 0131c
        if (ex) v24 = asuint(float(v24)); // 01320
        if (ex) v23 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v23))); // 01324
        if (ex) v24 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v24))); // 0132c
        if (ex) v25 = asuint(fract_(asfloat(v23))); // 01334
        vcc = ex && (asfloat(v23) >= fneg(asfloat(v23))); // 01338
        if (ex) v23 = vcc ? v25 : asuint(fneg(asfloat(v25))); // 01340
        if (ex) v25 = asuint(fract_(asfloat(v24))); // 01348
        vcc = ex && (asfloat(v24) >= fneg(asfloat(v24))); // 0134c
        if (ex) v23 = asuint(mul_legacy(asfloat(0x40400000u), asfloat(v23))); // 01354
        if (ex) v24 = vcc ? v25 : asuint(fneg(asfloat(v25))); // 0135c
        if (ex) v23 = asuint(fmad(asfloat(0x41100000u), asfloat(v24), asfloat(v23))); // 01364
        if (ex) v23 = uint(int(asfloat(v23))); // 0136c
        if (ex) v23 = s22 + v23; // 01370
        if (ex) v24 = mul_hi_u32(0x38e38e39u, v23); // 01374
        if (ex) v24 = v24 >> (0x00000001u & 31u); // 01380
        if (ex) v24 = (v24 << (0x00000003u & 31u)) + v24; // 01384
        if (ex) v24 = v23 - v24; // 0138c
        if (ex) v23 = 0x3f666666u; // 01390
        ex = ex && (0x00000000u != v24); // 01398
        if (ex) v23 = (v24 << (0x00000002u & 31u)) + 0x0000001cu; // 0139c
        if (ex) v23 = 0x0000001cu & v23; // 013a4
        if (ex) v23 = bfe_u32(0x18476352u, v23, 0x00000004u); // 013a8
        if (ex) v23 = asuint(float(v23 & 0xffu)); // 013b4
        if (ex) v23 = asuint(mul_legacy(asfloat(0x3dcccccdu), asfloat(v23))); // 013b8
        ex = m2; // 013c0
        if (ex) v24 = asuint(mul_legacy(0.5f, asfloat(v23))); // 013c4
        if (ex) v25 = asuint(float(v19)); // 013c8
        if (ex) v19 = v19 >> (0x00000001u & 31u); // 013d4
        if (ex) v24 = asuint(trunc_(asfloat(v24))); // 013d8
        if (ex) v28 = v25; // 013dc
        if (ex) v30 = v25; // 013e0
        if (ex) v23 = asuint(fmad(asfloat(v23), 0.5f, fneg(asfloat(v24)))); // 013e4
        if (ex) v24 = asuint(float(v14)); // 013ec
        if (ex) v14 = v14 >> (0x00000001u & 31u); // 013f0
        if (ex) v27 = asuint(sin_turns(asfloat(v23))); // 013f4
        if (ex) v29 = v24; // 013f8
        if (ex) v31 = v24; // 013fc
        if (ex) v23 = asuint(cos_turns(asfloat(v23))); // 01400
        if (ex) v30 = asuint(fmad(asfloat(0x3f866666u), asfloat(v27), asfloat(v30))); // 01404
        if (ex) v29 = asuint(fmad(asfloat(0x3f866666u), asfloat(v27), asfloat(v29))); // 0140c
        if (ex) v24 = asuint(fmad(asfloat(0xbf866666u), asfloat(v27), asfloat(v24))); // 01414
        if (ex) v31 = asuint(fmad(asfloat(0x3f866666u), asfloat(v23), asfloat(v31))); // 0141c
        if (ex) v28 = asuint(fmad(asfloat(0xbf866666u), asfloat(v23), asfloat(v28))); // 01424
        if (ex) v25 = asuint(fmad(asfloat(0x3f866666u), asfloat(v23), asfloat(v25))); // 0142c
        if (ex) v27 = uint(asfloat(v29)); // 01434
        if (ex) v24 = uint(asfloat(v24)); // 01438
        if (ex) v29 = uint(asfloat(v31)); // 0143c
        if (ex) v23 = uint(asfloat(v28)); // 01440
        if (ex) v28 = uint(asfloat(v30)); // 01444
        if (ex) v25 = uint(asfloat(v25)); // 01448
        if (ex) v27 = v27 >> (0x00000001u & 31u); // 0144c
        if (ex) v29 = v29 >> (0x00000001u & 31u); // 01450
        if (ex) v23 = v23 >> (0x00000001u & 31u); // 01454
        if (ex) v28 = v28 >> (0x00000001u & 31u); // 01458
        if (ex) v24 = v24 >> (0x00000001u & 31u); // 0145c
        if (ex) v25 = v25 >> (0x00000001u & 31u); // 01460
        if (ex) { float4 t = tex(e_0_6a0).Load(int3(int(v23), int(v27), 0)); v30 = asuint(t.x); } // 01468
        if (ex) { float4 t = tex(e_0_6a0).Load(int3(int(v28), int(v29), 0)); v31 = asuint(t.x); } // 01474
        if (ex) { float4 t = tex(e_0_6a0).Load(int3(int(v25), int(v24), 0)); v32 = asuint(t.x); } // 01480
        if (ex) { float4 t = tex(e_0_6a0).Load(int3(int(v23), int(v24), 0)); v33 = asuint(t.x); } // 0148c
        if (ex) { float4 t = tex(e_0_6e0).Load(int3(int(v28), int(v29), 0)); v28 = asuint(t.x); } // 01498
        if (ex) { float4 t = tex(e_0_6e0).Load(int3(int(v23), int(v27), 0)); v27 = asuint(t.x); } // 014a4
        if (ex) { float4 t = tex(e_0_6e0).Load(int3(int(v25), int(v24), 0)); v25 = asuint(t.x); } // 014b0
        if (ex) { float4 t = tex(e_0_6e0).Load(int3(int(v23), int(v24), 0)); v23 = asuint(t.x); } // 014bc
        if (ex) { float4 t = tex(e_0_6e0).Load(int3(int(v19), int(v14), 0)); v14 = asuint(t.x); } // 014c8
        if (ex) v24 = asuint(rcp_(abs(asfloat(v30)))); // 014d8
        if (ex) v19 = asuint(rcp_(abs(asfloat(v31)))); // 014e4
        if (ex) v31 = asuint(float(v28 & 0xffu)); // 014f0
        if (ex) v28 = bfe_u32(v28, 0x0000000du, 0x00000001u); // 014f4
        if (ex) v34 = bfe_u32(v23, 0x0000000du, 0x00000001u); // 01500
        if (ex) v23 = asuint(float(v23 & 0xffu)); // 01508
        if (ex) v29 = asuint(rcp_(abs(asfloat(v32)))); // 0150c
        if (ex) v24 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v24), 1.0f)); // 01514
        if (ex) v32 = bfe_u32(v27, 0x0000000du, 0x00000001u); // 0151c
        if (ex) v28 = asuint(float(v28 & 0xffu)); // 01524
        if (ex) v23 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v23))); // 01528
        if (ex) v30 = asuint(rcp_(abs(asfloat(v33)))); // 01530
        if (ex) v19 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v19), 1.0f)); // 01538
        m8 = ex && (asfloat(0x3d99999au) > abs(asfloat(v24))); // 01540
        if (ex) v24 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v31))); // 0154c
        if (ex) v33 = bfe_u32(v25, 0x0000000du, 0x00000001u); // 01554
        if (ex) v32 = asuint(float(v32 & 0xffu)); // 0155c
        m2 = ex && (asfloat(0x3d99999au) > abs(asfloat(v19))); // 01560
        if (ex) v19 = asuint(float(v27 & 0xffu)); // 0156c
        if (ex) v27 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v29), 1.0f)); // 01570
        if (ex) v29 = m8 ? 0x3f800000u : 0x00000000u; // 01578
        if (ex) v26 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v30), 1.0f)); // 01580
        if (ex) v31 = m2 ? 0x3f800000u : 0x00000000u; // 01588
        if (ex) v25 = asuint(float(v25 & 0xffu)); // 01590
        m2 = ex && (asfloat(0x3d99999au) > abs(asfloat(v27))); // 01594
        if (ex) v19 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v19))); // 015a0
        if (ex) v24 = asuint(mul_legacy(asfloat(v24), asfloat(v24))); // 015a8
        if (ex) v27 = asuint(fadd(asfloat(v29), asfloat(v31))); // 015ac
        if (ex) v28 = asuint(fadd(asfloat(v32), asfloat(v28))); // 015b0
        if (ex) v30 = m2 ? 0x3f800000u : 0x00000000u; // 015b4
        m2 = ex && (asfloat(0x3d99999au) > abs(asfloat(v26))); // 015bc
        if (ex) v32 = asuint(float(v33 & 0xffu)); // 015c8
        if (ex) v25 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v25))); // 015cc
        if (ex) v24 = asuint(mul_legacy(asfloat(v24), asfloat(v31))); // 015d4
        if (ex) v19 = asuint(mul_legacy(asfloat(v19), asfloat(v19))); // 015d8
        if (ex) v26 = m2 ? 0x3f800000u : 0x00000000u; // 015dc
        if (ex) v27 = asuint(fadd(asfloat(v27), asfloat(v30))); // 015e4
        if (ex) v31 = v14 >> (0x0000000du & 31u); // 015ec
        if (ex) v33 = asuint(float(v34 & 0xffu)); // 015f0
        if (ex) v28 = asuint(fadd(asfloat(v28), asfloat(v32))); // 015f4
        if (ex) v14 = asuint(float(v14 & 0xffu)); // 015f8
        if (ex) v24 = asuint(fmad(asfloat(v19), asfloat(v29), asfloat(v24))); // 015fc
        if (ex) v19 = asuint(fadd(asfloat(v27), asfloat(v26))); // 01600
        if (ex) v25 = asuint(mul_legacy(asfloat(v25), asfloat(v25))); // 01604
        if (ex) v27 = 0x00000001u & v31; // 01608
        if (ex) v28 = asuint(fadd(asfloat(v28), asfloat(v33))); // 0160c
        if (ex) v14 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v14))); // 01610
        if (ex) v23 = asuint(mul_legacy(asfloat(v23), asfloat(v23))); // 01618
        if (ex) v24 = asuint(fmad(asfloat(v25), asfloat(v30), asfloat(v24))); // 0161c
        if (ex) v29 = asuint(rcp_(asfloat(v19))); // 01620
        vcc = ex && (0x00000001u == v27); // 01624
        m2 = ex && (0.0f < asfloat(v28)); // 01628
        if (ex) v14 = asuint(mul_legacy(asfloat(v14), asfloat(v14))); // 01630
        if (ex) v24 = asuint(fmad(asfloat(v23), asfloat(v26), asfloat(v24))); // 01634
        vcc = vcc || m2; scc = vcc; // 01638
        m2 = ex && (0.0f == asfloat(v19)); // 0163c
        if (ex) v14 = vcc ? 0x00000000u : v14; // 01644
        if (ex) v23 = asuint(mul_legacy(asfloat(v24), asfloat(v29))); // 0164c
        if (ex) v14 = m2 ? v14 : v23; // 01650
        if (ex) v19 = asuint(saturate(fadd(asfloat(v14), asfloat(v22)))); // 01658
        if (ex) v14 = vcc ? v14 : v19; // 01660
        if (ex) v3 = asuint(mul_legacy(asfloat(v14), asfloat(v3))); // 01664
        j_01698 = true; live = false; // 01668
    }
    live = live || j_0166c; // 0166c
    if (live) {
        if (ex) { float4 t = tex(e_0_6e0).Load(int3(int(v19), int(v14), 0)); v14 = asuint(t.x); } // 01670
        if (ex) v14 = asuint(float(v14 & 0xffu)); // 01680
        if (ex) v19 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v14))); // 01684
        if (ex) v22 = asuint(saturate(fmad(asfloat(v19), asfloat(v19), asfloat(v22)))); // 0168c
        if (ex) v3 = asuint(mul_legacy(asfloat(v22), asfloat(v3))); // 01694
    }
    live = live || j_01698; // 01698
    if (live) {
        m68 = ex; // 01698
        ex = ex && (asfloat(0x38d1b717u) < asfloat(v3)); // 0169c
        j_031d8 = j_031d8 || (!ex); live = !(!ex); // 016a4
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x60u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 016a8
        { uint2 w = cbv_at(e_1_120, 0x128u); s20 = view_dword(w, 0u); } // 016b0
        if (ex) v14 = v10 >> (0x00000003u & 31u); // 016b8
        { uint2 w = raw_const(e_1_0, sh_1_0, 0x110u); s12 = view_dword(w, 0u); s13 = view_dword(w, 1u); s14 = view_dword(w, 2u); s15 = view_dword(w, 3u); } // 016bc
        if (ex) v19 = 0x00000003u & v10; // 016c4
        if (ex) v20 = asuint(saturate(fadd(fmul(asfloat(v20), -2.0f), 1.0f))); // 016c8
        if (ex) v22 = asuint(mul_legacy(asfloat(v6), asfloat(v2))); // 016d0
        if (ex) v14 = 0x00000001u & v14; // 016d4
        vcc = ex && (0x00000001u == v19); // 016d8
        if (ex) v19 = asuint(mul_legacy(asfloat(v8), asfloat(v2))); // 016dc
        m2 = ex && (0.0f == asfloat(v20)); // 016e0
        m8 = ex && (0x00000001u == v14); // 016e8
        if (ex) v14 = asuint(mul_legacy(asfloat(v7), asfloat(v2))); // 016f0
        m10 = vcc || m8; scc = m10; // 016f4
        vcc = m10 && m2; scc = vcc; // 016f8
        if (ex) v12 = asuint(fmad(asfloat(s19), asfloat(v22), asfloat(v12))); // 01700
        if (ex) v11 = asuint(fmad(asfloat(s19), asfloat(v19), asfloat(v11))); // 01704
        if (ex) v13 = asuint(fmad(asfloat(s19), asfloat(v14), asfloat(v13))); // 01708
        scc = (s20 != 0x00000000u); // 0170c
        m70 = scc ? ex : false; // 01710
        m10 = ex; ex = ex && vcc; scc = ex; // 01714
        j_0172c = j_0172c || (!ex); live = !(!ex); // 01718
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0xb8u); s15 = view_dword(w, 0u); } // 0171c
        if (ex) v14 = s15; // 01728
    }
    live = live || j_0172c; // 0172c
    if (live) {
        ex = m10 && !ex; scc = ex; // 0172c
        j_01748 = j_01748 || (!ex); live = !(!ex); // 01730
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x74u); s15 = view_dword(w, 0u); } // 01734
        if (ex) v14 = asuint(fmad(asfloat(s15), asfloat(v20), asfloat(s17))); // 01740
    }
    live = live || j_01748; // 01748
    if (live) {
        ex = m10; // 01748
        if (ex) v22 = s16; // 0174c
        if (ex) v23 = s18; // 01750
        m10 = ex; ex = ex && vcc; scc = ex; // 01754
        j_0176c = j_0176c || (!ex); live = !(!ex); // 01758
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x98u); s15 = view_dword(w, 0u); } // 0175c
        if (ex) v23 = s15; // 01768
    }
    live = live || j_0176c; // 0176c
    if (live) {
        ex = m10 && !ex; scc = ex; // 0176c
        j_01784 = j_01784 || (!ex); live = !(!ex); // 01770
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x78u); s15 = view_dword(w, 0u); } // 01774
        if (ex) v23 = asuint(fmad(asfloat(s15), asfloat(v20), asfloat(v23))); // 01780
    }
    live = live || j_01784; // 01784
    if (live) {
        ex = m10; // 01784
        { uint2 w = cbv_at(e_1_120, 0xf0u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 01788
        m10 = ex; ex = ex && vcc; scc = ex; // 01790
        j_017a0 = j_017a0 || (!ex); live = !(!ex); // 01794
    }
    if (live) {
        if (ex) v19 = s18; // 0179c
    }
    live = live || j_017a0; // 017a0
    if (live) {
        ex = m10 && !ex; scc = ex; // 017a0
        j_017b4 = j_017b4 || (!ex); live = !(!ex); // 017a4
    }
    if (live) {
        if (ex) v19 = asuint(fmad(asfloat(s17), asfloat(v20), asfloat(s16))); // 017ac
    }
    live = live || j_017b4; // 017b4
    if (live) {
        ex = m10; // 017b4
        m10 = ex; ex = ex && vcc; scc = ex; // 017b8
        j_017d0 = j_017d0 || (!ex); live = !(!ex); // 017bc
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0xb4u); s15 = view_dword(w, 0u); } // 017c0
        if (ex) v24 = s15; // 017cc
    }
    live = live || j_017d0; // 017d0
    if (live) {
        ex = m10 && !ex; scc = ex; // 017d0
        j_017ec = j_017ec || (!ex); live = !(!ex); // 017d4
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x70u); s15 = view_dword(w, 0u); } // 017d8
        if (ex) v24 = asuint(fmad(asfloat(s15), asfloat(v20), asfloat(v22))); // 017e4
    }
    live = live || j_017ec; // 017ec
    if (live) {
        ex = m10; // 017ec
        m10 = (m2 != true); scc = m10; // 017f0
        { bool t = m10; m10 = ex; ex = ex && t; scc = ex; } // 017f4
        j_01854 = j_01854 || (!ex); live = !(!ex); // 017f8
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x100u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 01800
        { uint2 w = cbv_at(e_1_120, 0x110u); s15 = view_dword(w, 0u); } // 01808
        if (ex) v22 = asuint(fsub(asfloat(s17), asfloat(s16))); // 01814
        if (ex) v25 = asuint(fsub(asfloat(v2), asfloat(s16))); // 0181c
        if (ex) v26 = asuint(fsub(asfloat(s18), asfloat(v19))); // 01820
        if (ex) v27 = asuint(fsub(asfloat(s15), asfloat(v23))); // 01824
        if (ex) v22 = asuint(rcp_(asfloat(v22))); // 01828
        if (ex) v22 = asuint(saturate(mul_legacy(asfloat(v25), asfloat(v22)))); // 0182c
        if (ex) v25 = asuint(fadd(fmul(-2.0f, asfloat(v22)), asfloat(0x40400000u))); // 01834
        if (ex) v22 = asuint(mul_legacy(asfloat(v22), asfloat(v22))); // 0183c
        if (ex) v22 = asuint(mul_legacy(asfloat(v22), asfloat(v25))); // 01840
        if (ex) v25 = asuint(fsub(asfloat(s19), asfloat(v24))); // 01844
        if (ex) v19 = asuint(fmad(asfloat(v22), asfloat(v26), asfloat(v19))); // 01848
        if (ex) v24 = asuint(fmad(asfloat(v25), asfloat(v22), asfloat(v24))); // 0184c
        if (ex) v23 = asuint(fmad(asfloat(v27), asfloat(v22), asfloat(v23))); // 01850
    }
    live = live || j_01854; // 01854
    if (live) {
        ex = m10; // 01854
        if (ex) v22 = 0x3f666666u; // 01858
        m8 = (m8 != true); scc = m8; // 01860
        { bool t = m8; m8 = ex; ex = ex && t; scc = ex; } // 01864
        j_0187c = j_0187c || (!ex); live = !(!ex); // 01868
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x114u); s10 = view_dword(w, 0u); } // 0186c
        if (ex) v22 = s10; // 01878
    }
    live = live || j_0187c; // 0187c
    if (live) {
        ex = m8; // 0187c
        if (ex) v10 = v10 >> (0x00000006u & 31u); // 01880
        if (ex) v10 = 0x00000001u & v10; // 01884
        m8 = ex && (0x00000001u == v10); // 01888
        m8 = m8 || vcc; scc = m8; // 01890
        m16 = ex; ex = ex && m8; scc = ex; // 01898
        j_018dc = j_018dc || (!ex); live = !(!ex); // 0189c
    }
    if (live) {
        if (ex) v10 = asuint(mul_legacy(asfloat(v16), asfloat(v8))); // 018a0
        s8 = 0x3ba3d70au; // 018a4
        if (ex) v25 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v9), asfloat(s8))); // 018ac
        if (ex) v10 = asuint(fmad(asfloat(v17), asfloat(v7), asfloat(v10))); // 018b8
        if (ex) v10 = asuint(fmad(asfloat(v18), asfloat(v6), asfloat(v10))); // 018bc
        if (ex) v10 = asuint(mul_legacy(asfloat(v10), asfloat(v10))); // 018c0
        if (ex) v10 = asuint(saturate(fmad(fneg(asfloat(v10)), asfloat(v10), 1.0f))); // 018c4
        if (ex) v10 = asuint(mul_legacy(asfloat(v10), asfloat(v25))); // 018cc
        if (ex) v13 = asuint(fmad(asfloat(v10), asfloat(v17), asfloat(v13))); // 018d0
        if (ex) v11 = asuint(fmad(asfloat(v10), asfloat(v16), asfloat(v11))); // 018d4
        if (ex) v12 = asuint(fmad(asfloat(v10), asfloat(v18), asfloat(v12))); // 018d8
    }
    live = live || j_018dc; // 018dc
    if (live) {
        ex = m16 && !ex; scc = ex; // 018dc
        j_01944 = j_01944 || (!ex); live = !(!ex); // 018e0
    }
    if (live) {
        if (ex) v10 = 0x00000c20u & v15; // 018e4
        m10 = ex && (0x00000005u != v21); // 018ec
        m8 = ex && (0x00000000u == v10); // 018f4
        m0 = m0 && m8; scc = m0; // 018fc
        m0 = m0 && m10; scc = m0; // 01900
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 01904
        if (ex) v10 = asuint(mul_legacy(asfloat(v16), asfloat(v8))); // 01908
        s8 = 0x3ba3d70au; // 0190c
        if (ex) v15 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v9), asfloat(s8))); // 01914
        if (ex) v10 = asuint(fmad(asfloat(v17), asfloat(v7), asfloat(v10))); // 01920
        if (ex) v10 = asuint(fmad(asfloat(v18), asfloat(v6), asfloat(v10))); // 01924
        if (ex) v10 = asuint(mul_legacy(asfloat(v10), asfloat(v10))); // 01928
        if (ex) v10 = asuint(saturate(fmad(fneg(asfloat(v10)), asfloat(v10), 1.0f))); // 0192c
        if (ex) v10 = asuint(mul_legacy(asfloat(v10), asfloat(v15))); // 01934
        if (ex) v13 = asuint(fmad(asfloat(v10), asfloat(v17), asfloat(v13))); // 01938
        if (ex) v11 = asuint(fmad(asfloat(v10), asfloat(v16), asfloat(v11))); // 0193c
        if (ex) v12 = asuint(fmad(asfloat(v10), asfloat(v18), asfloat(v12))); // 01940
    }
    live = live || j_01944; // 01944
    if (live) {
        ex = m16; // 01944
        if (ex) v10 = 0x3ecccccdu; // 01948
        { uint2 w = cbv_at(e_1_120, 0xfcu); s8 = view_dword(w, 0u); } // 01950
        if (ex) v15 = vcc ? v10 : 0x40200000u; // 01958
        if (ex) v10 = asuint(sqrt_(asfloat(v23))); // 01960
        if (ex) v15 = asuint(vmax(asfloat(v2), asfloat(v15))); // 01964
        if (ex) v15 = asuint(mul_legacy(asfloat(v15), asfloat(v24))); // 01968
        { bool t = m2; m2 = ex; ex = ex && t; scc = ex; } // 0196c
        j_01990 = j_01990 || (!ex); live = !(!ex); // 01970
    }
    if (live) {
        if (ex) v16 = 0x3e4ccccdu; // 01974
        if (ex) v16 = vcc ? v16 : 0x41000000u; // 0197c
        if (ex) v15 = asuint(vmin(asfloat(v16), asfloat(v15))); // 01984
        if (ex) v16 = s8; // 0198c
    }
    live = live || j_01990; // 01990
    if (live) {
        ex = m2 && !ex; scc = ex; // 01990
        j_019d4 = j_019d4 || (!ex); live = !(!ex); // 01994
    }
    if (live) {
        if (ex) v16 = asuint(fmad(asfloat(0x3f266666u), asfloat(v20), 1.0f)); // 01998
        s0 = s8 & 0xffffffefu; scc = (s0 != 0u); // 019a8
        if (ex) v17 = s0; // 019b0
        m0 = ex && (asfloat(v20) > asfloat(v9)); // 019b4
        if (ex) v15 = asuint(fmad(asfloat(v15), asfloat(v16), asfloat(0xc1000000u))); // 019bc
        if (ex) v16 = m0 ? v17 : s8; // 019c4
        if (ex) v15 = asuint(fmad(asfloat(v15), asfloat(v20), asfloat(0x41000000u))); // 019cc
    }
    live = live || j_019d4; // 019d4
    if (live) {
        ex = m2; // 019d4
        if (ex) v20 = asuint(mul_legacy(asfloat(s13), asfloat(v8))); // 019d8
        if (ex) v8 = asuint(mul_legacy(asfloat(s12), asfloat(v15))); // 019dc
        if (ex) v17 = asuint(mul_legacy(asfloat(s13), asfloat(v15))); // 019e0
        if (ex) v15 = asuint(mul_legacy(asfloat(s14), asfloat(v15))); // 019e4
        m8 = (vcc != true); scc = m8; // 019ec
        if (ex) v20 = asuint(fmad(asfloat(s12), asfloat(v7), asfloat(v20))); // 019f0
        if (ex) v7 = 0xfffffffdu + v21; // 019f4
        if (ex) v20 = asuint(fmad(asfloat(s14), asfloat(v6), asfloat(v20))); // 019f8
        m0 = ex && (0x00000001u < v7); // 019fc
        if (ex) v7 = 0x3c4ccccdu; // 01a04
        m2 = ex && (asfloat(0x80000000u) > asfloat(v20)); // 01a0c
        m0 = m0 && m8; scc = m0; // 01a18
        if (ex) v6 = m2 ? 0x3f800000u : 0x00000000u; // 01a1c
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 01a24
        j_01a3c = j_01a3c || (!ex); live = !(!ex); // 01a28
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x9cu); s2 = view_dword(w, 0u); } // 01a2c
        if (ex) v7 = s2; // 01a38
    }
    live = live || j_01a3c; // 01a3c
    if (live) {
        ex = m0; // 01a3c
        { uint2 w = cbv_at(e_1_120, 0x1f0u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); s10 = view_dword(w, 2u); s11 = view_dword(w, 3u); s12 = view_dword(w, 4u); s13 = view_dword(w, 5u); s14 = view_dword(w, 6u); s15 = view_dword(w, 7u); s16 = view_dword(w, 8u); s17 = view_dword(w, 9u); s18 = view_dword(w, 10u); s19 = view_dword(w, 11u); s20 = view_dword(w, 12u); s21 = view_dword(w, 13u); s22 = view_dword(w, 14u); s23 = view_dword(w, 15u); } // 01a48
        if (ex) v8 = asuint(fsub(asfloat(v13), asfloat(v8))); // 01a50
        if (ex) v17 = asuint(fsub(asfloat(v11), asfloat(v17))); // 01a54
        if (ex) v15 = asuint(fsub(asfloat(v12), asfloat(v15))); // 01a58
        if (ex) v23 = 0x40c00000u; // 01a5c
        if (ex) v23 = vcc ? v23 : 0x42000000u; // 01a64
        { uint2 w = cbv_at(e_1_100, 0x168u); s74 = view_dword(w, 0u); s75 = view_dword(w, 1u); } // 01a70
        if (ex) v18 = asuint(mul_legacy(asfloat(s11), asfloat(v8))); // 01a78
        if (ex) v20 = asuint(mul_legacy(asfloat(s9), asfloat(v8))); // 01a7c
        { uint2 w = cbv_at(e_1_100, 0x178u); s72 = view_dword(w, 0u); s73 = view_dword(w, 1u); } // 01a80
        if (ex) v21 = asuint(mul_legacy(asfloat(s8), asfloat(v8))); // 01a88
        { uint2 w = cbv_at(e_1_100, 0x188u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); } // 01a8c
        if (ex) v18 = asuint(fmad(asfloat(s15), asfloat(v17), asfloat(v18))); // 01a94
        if (ex) v20 = asuint(fmad(asfloat(s13), asfloat(v17), asfloat(v20))); // 01a98
        { uint2 w = cbv_at(e_1_100, 0x198u); s0 = view_dword(w, 0u); s1 = view_dword(w, 1u); } // 01a9c
        if (ex) v21 = asuint(fmad(asfloat(s12), asfloat(v17), asfloat(v21))); // 01aa4
        if (ex) v8 = asuint(mul_legacy(asfloat(s10), asfloat(v8))); // 01aa8
        if (ex) v18 = asuint(fmad(asfloat(s19), asfloat(v15), asfloat(v18))); // 01aac
        if (ex) v20 = asuint(fmad(asfloat(s17), asfloat(v15), asfloat(v20))); // 01ab0
        if (ex) v21 = asuint(fmad(asfloat(s16), asfloat(v15), asfloat(v21))); // 01ab4
        if (ex) v8 = asuint(fmad(asfloat(s14), asfloat(v17), asfloat(v8))); // 01ab8
        if (ex) v18 = asuint(fadd(asfloat(s23), asfloat(v18))); // 01abc
        if (ex) v24 = asuint(fsub(fneg(asfloat(s21)), asfloat(v20))); // 01ac0
        if (ex) v20 = asuint(rcp_(asfloat(v23))); // 01ac8
        if (ex) v21 = asuint(fadd(asfloat(s20), asfloat(v21))); // 01acc
        if (ex) v26 = asuint(mul_legacy(asfloat(s75), asfloat(v13))); // 01ad4
        if (ex) v13 = asuint(mul_legacy(asfloat(s74), asfloat(v13))); // 01ad8
        if (ex) v28 = asuint(fmul(fadd(asfloat(v24), asfloat(v18)), 0.5f)); // 01adc
        if (ex) v27 = asuint(rcp_(asfloat(v18))); // 01ae4
        if (ex) v18 = asuint(fmul(fadd(asfloat(v21), asfloat(v18)), 0.5f)); // 01ae8
        if (ex) v26 = asuint(fmad(asfloat(s73), asfloat(v11), asfloat(v26))); // 01af0
        if (ex) v8 = asuint(fmad(asfloat(s18), asfloat(v15), asfloat(v8))); // 01af4
        if (ex) v13 = asuint(fmad(asfloat(s72), asfloat(v11), asfloat(v13))); // 01af8
        if (ex) v26 = asuint(fmad(asfloat(s9), asfloat(v12), asfloat(v26))); // 01afc
        if (ex) v8 = asuint(fadd(asfloat(s22), asfloat(v8))); // 01b00
        if (ex) v13 = asuint(fmad(asfloat(s8), asfloat(v12), asfloat(v13))); // 01b04
        if (ex) v17 = asuint(fmad(asfloat(v28), asfloat(v27), fneg(asfloat(v5)))); // 01b08
        if (ex) v15 = asuint(fmad(asfloat(v18), asfloat(v27), fneg(asfloat(v4)))); // 01b10
        if (ex) v11 = asuint(fadd(asfloat(s1), asfloat(v26))); // 01b18
        if (ex) v26 = asuint(mul_legacy(asfloat(v8), asfloat(v27))); // 01b1c
        if (ex) v13 = asuint(fadd(asfloat(s0), asfloat(v13))); // 01b20
        if (ex) v25 = asuint(mul_legacy(asfloat(v17), asfloat(v20))); // 01b24
        if (ex) v24 = asuint(mul_legacy(asfloat(v15), asfloat(v20))); // 01b28
        if (ex) v11 = asuint(rcp_(asfloat(v11))); // 01b2c
        if (ex) v15 = v16 >> (0x00000002u & 31u); // 01b30
        if (ex) v17 = m70 ? 0x40000000u : 0x3f800000u; // 01b34
        if (ex) v12 = asuint(mul_legacy(asfloat(s49), asfloat(v25))); // 01b3c
        if (ex) v23 = asuint(mul_legacy(asfloat(s48), asfloat(v24))); // 01b40
        if (ex) v8 = v16 >> (0x00000009u & 31u); // 01b44
        if (ex) v15 = 0x00000001u & v15; // 01b48
        if (ex) v30 = asuint(mul_legacy(asfloat(v24), asfloat(v17))); // 01b4c
        if (ex) v12 = asuint(mul_legacy(asfloat(v12), asfloat(v12))); // 01b50
        if (ex) v31 = asuint(mul_legacy(asfloat(v25), asfloat(v17))); // 01b54
        if (ex) v33 = 0x00000001u & v8; // 01b58
        m0 = ex && (0x00000001u == v15); // 01b60
        if (ex) v8 = 0x3f800000u; // 01b68
        if (ex) v12 = asuint(fmad(asfloat(v23), asfloat(v23), asfloat(v12))); // 01b6c
        if (ex) v23 = asuint(fmad(asfloat(v11), fneg(asfloat(v13)), asfloat(v26))); // 01b70
        if (ex) v18 = asuint(mul_legacy(asfloat(v18), asfloat(v27))); // 01b78
        if (ex) v15 = m0 ? v22 : v10; // 01b7c
        if (ex) v29 = asuint(rsq_(asfloat(v12))); // 01b84
        if (ex) v21 = asuint(mul_legacy(asfloat(v23), asfloat(v20))); // 01b88
        if (ex) v23 = asuint(mul_legacy(asfloat(v13), asfloat(v11))); // 01b8c
        if (ex) v12 = 0x3f933333u; // 01b90
        if (ex) v13 = 0xffffffffu; // 01b98
        if (ex) v32 = asuint(mul_legacy(asfloat(v21), asfloat(v17))); // 01b9c
        if (ex) v17 = asuint(mul_legacy(asfloat(v28), asfloat(v27))); // 01ba0
        if (ex) v11 = vcc ? v12 : 0x3fa00000u; // 01ba4
        if (ex) v12 = m0 ? v19 : v14; // 01bac
        if (ex) v5 = asuint(fmad(asfloat(v31), asfloat(v29), asfloat(v5))); // 01bb4
        if (ex) v23 = asuint(fmad(asfloat(v32), asfloat(v29), asfloat(v23))); // 01bb8
        if (ex) v4 = asuint(fmad(asfloat(v30), asfloat(v29), asfloat(v4))); // 01bbc
        m0 = ex; // 01bc0
        ex = ex && (0x00000001u == v33); // 01bc4
        if (ex) v8 = asuint(fsub(asfloat(v26), asfloat(v23))); // 01bc8
        if (ex) v13 = asuint(fsub(asfloat(v23), asfloat(v8))); // 01bcc
        if (ex) v8 = asuint(vmax(abs(asfloat(v8)), asfloat(v13))); // 01bd0
        if (ex) v13 = 0x00000000u; // 01bd8
        ex = m0; // 01bdc
        if (ex) v22 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v4))); // 01be8
        if (ex) v26 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v5))); // 01bf0
        if (ex) v27 = 0x00000020u & v16; // 01bf8
        if (ex) v19 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v23))); // 01bfc
        m20 = ex; // 01c04
        { uint2 w = cbv_at(e_0_880, 0x218u); s0 = view_dword(w, 0u); } // 01c0c
        s1 = 0x00c00000u; // 01c14
        s2 = reversebits(0x00000028u); // 01c1c
        s3 = 0x00000000u; // 01c20
        s0 = s0 << (0x00000005u & 31u); scc = (s0 != 0u); // 01c28
        heap0 = s0; // 01c2c
        s0 = 0x000001b6u; // 01c34
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v26)), 0.0f); v22 = asuint(t.x); } // 01c3c
        vcc = ex && (0.0f > asfloat(v22)); // 01c4c
        if (ex) v22 = 0x7fffffffu & v22; // 01c50
        if (ex) v26 = vcc ? v10 : v15; // 01c58
        ex = ex && (0x00000000u == v27); // 01c5c
        j_0276c = j_0276c || (!ex); live = !(!ex); // 01c60
    }
    if (live) {
        m2 = ex; // 01c64
        ex = ex && (0xffffffffu == v13); // 01c68
        j_01cb0 = j_01cb0 || (!ex); live = !(!ex); // 01c6c
    }
    if (live) {
        if (ex) v17 = asuint(fadd(asfloat(s59), 1.0f)); // 01c70
        if (ex) v18 = vcc ? v12 : v14; // 01c78
        m16 = ex; // 01c7c
        if (ex) v27 = asuint(fsub(asfloat(v17), asfloat(v22))); // 01c80
        if (ex) v28 = asuint(fsub(asfloat(v17), asfloat(v19))); // 01c84
        if (ex) v17 = 0x3f800000u; // 01c88
        if (ex) v18 = asuint(mul_legacy(asfloat(v18), asfloat(v27))); // 01c8c
        ex = ex && (asfloat(v28) < asfloat(v18)); // 01c90
        m0 = ex && (asfloat(v22) < asfloat(v19)); // 01c94
        if (ex) v17 = m0 ? 0x00000000u : 0xbf800000u; // 01c9c
        if (ex) v17 = asuint(fmad(asfloat(v17), asfloat(v26), 1.0f)); // 01ca4
        ex = m16; // 01cac
    }
    live = live || j_01cb0; // 01cb0
    if (live) {
        ex = m2 && !ex; scc = ex; // 01cb0
        if (ex) v19 = asuint(fmad(asfloat(v8), asfloat(v20), asfloat(v19))); // 01cb4
        if (ex) v17 = asuint(mul_legacy(asfloat(v8), asfloat(v20))); // 01cb8
        if (ex) v18 = asuint(fsub(asfloat(v19), asfloat(v22))); // 01cbc
        if (ex) v19 = asuint(fsub(1.0f, asfloat(v26))); // 01cc0
        m0 = ex && (abs(asfloat(v18)) < asfloat(v17)); // 01cc4
        if (ex) v17 = m0 ? v19 : 0x3f800000u; // 01ccc
        ex = m2; // 01cd4
        if (ex) v18 = asuint(fadd(asfloat(v4), asfloat(v24))); // 01cd8
        if (ex) v22 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 01cdc
        if (ex) v19 = asuint(fadd(asfloat(v5), asfloat(v25))); // 01ce0
        if (ex) v24 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 01ce4
        s0 = 0x000001b6u; // 01ce8
        s1 = 0x00c00000u; // 01cec
        if (ex) v4 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v18))); // 01cf4
        s2 = reversebits(0x00000028u); // 01cfc
        if (ex) v5 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v19))); // 01d00
        s3 = 0x00000000u; // 01d08
        if (ex) v23 = asuint(fadd(asfloat(v23), asfloat(v21))); // 01d0c
        if (ex) v25 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 01d10
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v4), asfloat(v5)), 0.0f); v5 = asuint(t.x); } // 01d14
        if (ex) v4 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 01d1c
        m2 = ex; // 01d20
        if (ex) v20 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v23))); // 01d24
        m0 = ex && (0.0f > asfloat(v5)); // 01d30
        if (ex) v21 = 0x7fffffffu & v5; // 01d38
        if (ex) v5 = m0 ? v10 : v15; // 01d40
        ex = ex && (0xffffffffu == v13); // 01d48
        j_01d94 = j_01d94 || (!ex); live = !(!ex); // 01d4c
    }
    if (live) {
        if (ex) v26 = asuint(fadd(asfloat(s59), 1.0f)); // 01d50
        if (ex) v27 = m0 ? v12 : v14; // 01d58
        m16 = ex; // 01d60
        if (ex) v28 = asuint(fsub(asfloat(v26), asfloat(v21))); // 01d64
        if (ex) v29 = asuint(fsub(asfloat(v26), asfloat(v20))); // 01d68
        if (ex) v26 = 0x3f800000u; // 01d6c
        if (ex) v27 = asuint(mul_legacy(asfloat(v27), asfloat(v28))); // 01d70
        ex = ex && (asfloat(v29) < asfloat(v27)); // 01d74
        m0 = ex && (asfloat(v21) < asfloat(v20)); // 01d78
        if (ex) v20 = m0 ? 0x00000000u : 0xbf800000u; // 01d80
        if (ex) v26 = asuint(fmad(asfloat(v20), asfloat(v5), 1.0f)); // 01d88
        ex = m16; // 01d90
    }
    live = live || j_01d94; // 01d94
    if (live) {
        ex = m2 && !ex; scc = ex; // 01d94
        if (ex) v20 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v20))); // 01d98
        if (ex) v26 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 01d9c
        if (ex) v5 = asuint(fsub(1.0f, asfloat(v5))); // 01da0
        if (ex) v20 = asuint(fsub(asfloat(v20), asfloat(v21))); // 01da4
        m0 = ex && (abs(asfloat(v20)) < asfloat(v26)); // 01da8
        if (ex) v26 = m0 ? v5 : 0x3f800000u; // 01db0
        ex = m2; // 01db8
        if (ex) v5 = asuint(fadd(asfloat(v18), asfloat(v22))); // 01dbc
        if (ex) v21 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 01dc0
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v24))); // 01dc4
        if (ex) v22 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 01dc8
        s0 = 0x000001b6u; // 01dcc
        s1 = 0x00c00000u; // 01dd0
        if (ex) v18 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v5))); // 01dd8
        s2 = reversebits(0x00000028u); // 01de0
        if (ex) v20 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v19))); // 01de4
        s3 = 0x00000000u; // 01dec
        if (ex) v24 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 01df0
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v18), asfloat(v20)), 0.0f); v27 = asuint(t.x); } // 01df4
        if (ex) v20 = asuint(fadd(asfloat(v23), asfloat(v25))); // 01e00
        if (ex) v23 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 01e04
        if (ex) v18 = asuint(mul_legacy(asfloat(v26), asfloat(v17))); // 01e08
        m2 = ex; // 01e0c
        if (ex) v26 = asuint(fmad(asfloat(v23), asfloat(v9), asfloat(v20))); // 01e10
        m0 = ex && (0.0f > asfloat(v27)); // 01e1c
        if (ex) v25 = 0x7fffffffu & v27; // 01e24
        if (ex) v17 = m0 ? v10 : v15; // 01e2c
        ex = ex && (0xffffffffu == v13); // 01e34
        j_01e80 = j_01e80 || (!ex); live = !(!ex); // 01e38
    }
    if (live) {
        if (ex) v4 = asuint(fadd(asfloat(s59), 1.0f)); // 01e3c
        if (ex) v27 = m0 ? v12 : v14; // 01e44
        m16 = ex; // 01e4c
        if (ex) v28 = asuint(fsub(asfloat(v4), asfloat(v25))); // 01e50
        if (ex) v29 = asuint(fsub(asfloat(v4), asfloat(v26))); // 01e54
        if (ex) v4 = 0x3f800000u; // 01e58
        if (ex) v27 = asuint(mul_legacy(asfloat(v27), asfloat(v28))); // 01e5c
        ex = ex && (asfloat(v29) < asfloat(v27)); // 01e60
        m0 = ex && (asfloat(v25) < asfloat(v26)); // 01e64
        if (ex) v4 = m0 ? 0x00000000u : 0xbf800000u; // 01e6c
        if (ex) v4 = asuint(fmad(asfloat(v4), asfloat(v17), 1.0f)); // 01e74
        ex = m16; // 01e7c
    }
    live = live || j_01e80; // 01e80
    if (live) {
        ex = m2 && !ex; scc = ex; // 01e80
        if (ex) v26 = asuint(fmad(asfloat(v8), asfloat(v24), asfloat(v26))); // 01e84
        if (ex) v4 = asuint(mul_legacy(asfloat(v8), asfloat(v24))); // 01e88
        if (ex) v17 = asuint(fsub(1.0f, asfloat(v17))); // 01e8c
        if (ex) v25 = asuint(fsub(asfloat(v26), asfloat(v25))); // 01e90
        m0 = ex && (abs(asfloat(v25)) < asfloat(v4)); // 01e94
        if (ex) v4 = m0 ? v17 : 0x3f800000u; // 01e9c
        ex = m2; // 01ea4
        if (ex) v25 = asuint(fadd(asfloat(v5), asfloat(v21))); // 01ea8
        if (ex) v26 = asuint(fadd(asfloat(v19), asfloat(v22))); // 01eac
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 01eb0
        if (ex) v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 01eb4
        s0 = 0x000001b6u; // 01eb8
        s1 = 0x00c00000u; // 01ebc
        s2 = reversebits(0x00000028u); // 01ec4
        if (ex) v19 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v25))); // 01ec8
        if (ex) v17 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v26))); // 01ed0
        s3 = 0x00000000u; // 01ed8
        if (ex) v5 = asuint(fadd(asfloat(v20), asfloat(v23))); // 01edc
        if (ex) v4 = asuint(mul_legacy(asfloat(v18), asfloat(v4))); // 01ee0
        if (ex) v18 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 01ee4
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v19), asfloat(v17)), 0.0f); v19 = asuint(t.x); } // 01ee8
        if (ex) v17 = asuint(mul_legacy(asfloat(v23), asfloat(v11))); // 01ef4
        m2 = ex; // 01ef8
        if (ex) v20 = asuint(fmad(asfloat(v17), asfloat(v9), asfloat(v5))); // 01efc
        m0 = ex && (0.0f > asfloat(v19)); // 01f08
        if (ex) v24 = 0x7fffffffu & v19; // 01f10
        if (ex) v19 = m0 ? v10 : v15; // 01f18
        ex = ex && (0xffffffffu == v13); // 01f20
        j_01f6c = j_01f6c || (!ex); live = !(!ex); // 01f24
    }
    if (live) {
        if (ex) v23 = asuint(fadd(asfloat(s59), 1.0f)); // 01f28
        if (ex) v27 = m0 ? v12 : v14; // 01f30
        m16 = ex; // 01f38
        if (ex) v28 = asuint(fsub(asfloat(v23), asfloat(v24))); // 01f3c
        if (ex) v29 = asuint(fsub(asfloat(v23), asfloat(v20))); // 01f40
        if (ex) v23 = 0x3f800000u; // 01f44
        if (ex) v27 = asuint(mul_legacy(asfloat(v27), asfloat(v28))); // 01f48
        ex = ex && (asfloat(v29) < asfloat(v27)); // 01f4c
        m0 = ex && (asfloat(v24) < asfloat(v20)); // 01f50
        if (ex) v20 = m0 ? 0x00000000u : 0xbf800000u; // 01f58
        if (ex) v23 = asuint(fmad(asfloat(v20), asfloat(v19), 1.0f)); // 01f60
        ex = m16; // 01f68
    }
    live = live || j_01f6c; // 01f6c
    if (live) {
        ex = m2 && !ex; scc = ex; // 01f6c
        if (ex) v20 = asuint(fmad(asfloat(v8), asfloat(v18), asfloat(v20))); // 01f70
        if (ex) v23 = asuint(mul_legacy(asfloat(v8), asfloat(v18))); // 01f74
        if (ex) v19 = asuint(fsub(1.0f, asfloat(v19))); // 01f78
        if (ex) v20 = asuint(fsub(asfloat(v20), asfloat(v24))); // 01f7c
        m0 = ex && (abs(asfloat(v20)) < asfloat(v23)); // 01f80
        if (ex) v23 = m0 ? v19 : 0x3f800000u; // 01f88
        ex = m2; // 01f90
        if (ex) v19 = asuint(fadd(asfloat(v25), asfloat(v21))); // 01f94
        if (ex) v20 = asuint(fadd(asfloat(v26), asfloat(v22))); // 01f98
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 01f9c
        if (ex) v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 01fa0
        s0 = 0x000001b6u; // 01fa4
        s1 = 0x00c00000u; // 01fa8
        s2 = reversebits(0x00000028u); // 01fb0
        if (ex) v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 01fb4
        if (ex) v25 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v20))); // 01fbc
        s3 = 0x00000000u; // 01fc4
        if (ex) v16 = 0x00000010u & v16; // 01fc8
        if (ex) v5 = asuint(fadd(asfloat(v5), asfloat(v17))); // 01fcc
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v23))); // 01fd0
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v24), asfloat(v25)), 0.0f); v24 = asuint(t.x); } // 01fd4
        m0 = ex && (0x00000000u == v16); // 01fe0
        if (ex) v16 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 01fe8
        if (ex) v17 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 01fec
        m2 = ex && (0.0f > asfloat(v24)); // 01ff4
        if (ex) v24 = 0x7fffffffu & v24; // 01ffc
        m16 = m0 || m2; scc = m16; // 02004
        if (ex) v25 = m16 ? 0x3f800000u : 0x00000000u; // 02008
        m16 = ex; // 02010
        if (ex) v26 = asuint(mul_legacy(asfloat(v25), asfloat(v15))); // 02014
        if (ex) v25 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 02018
        if (ex) v18 = m2 ? v10 : v26; // 02020
        ex = ex && (0xffffffffu == v13); // 02028
        j_02074 = j_02074 || (!ex); live = !(!ex); // 0202c
    }
    if (live) {
        if (ex) v23 = asuint(fadd(asfloat(s59), 1.0f)); // 02030
        if (ex) v26 = m2 ? v12 : v14; // 02038
        m18 = ex; // 02040
        if (ex) v27 = asuint(fsub(asfloat(v23), asfloat(v24))); // 02044
        if (ex) v28 = asuint(fsub(asfloat(v23), asfloat(v25))); // 02048
        if (ex) v23 = 0x3f800000u; // 0204c
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 02050
        ex = ex && (asfloat(v28) < asfloat(v26)); // 02054
        m2 = ex && (asfloat(v24) < asfloat(v25)); // 02058
        if (ex) v23 = m2 ? 0x00000000u : 0xbf800000u; // 02060
        if (ex) v23 = asuint(fmad(asfloat(v18), asfloat(v23), 1.0f)); // 02068
        ex = m18; // 02070
    }
    live = live || j_02074; // 02074
    if (live) {
        ex = m16 && !ex; scc = ex; // 02074
        if (ex) v25 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v25))); // 02078
        if (ex) v23 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 0207c
        if (ex) v18 = asuint(fsub(1.0f, asfloat(v18))); // 02080
        if (ex) v24 = asuint(fsub(asfloat(v25), asfloat(v24))); // 02084
        m2 = ex && (abs(asfloat(v24)) < asfloat(v23)); // 02088
        if (ex) v23 = m2 ? v18 : 0x3f800000u; // 02090
        ex = m16; // 02098
        if (ex) v18 = asuint(fadd(asfloat(v19), asfloat(v21))); // 0209c
        if (ex) v19 = asuint(fadd(asfloat(v20), asfloat(v22))); // 020a0
        if (ex) v20 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 020a4
        if (ex) v21 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 020a8
        s16 = 0x000001b6u; // 020ac
        s17 = 0x00c00000u; // 020b0
        s18 = reversebits(0x00000028u); // 020b8
        if (ex) v22 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 020bc
        if (ex) v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 020c4
        s19 = 0x00000000u; // 020cc
        if (ex) v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 020d0
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 020d4
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v23))); // 020d8
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v24)), 0.0f); v22 = asuint(t.x); } // 020dc
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 020e8
        m2 = ex && (0.0f > asfloat(v22)); // 020f0
        if (ex) v25 = 0x7fffffffu & v22; // 020f8
        m16 = m0 || m2; scc = m16; // 02100
        if (ex) v24 = m16 ? 0x3f800000u : 0x00000000u; // 02104
        m16 = ex; // 0210c
        if (ex) v26 = asuint(mul_legacy(asfloat(v24), asfloat(v15))); // 02110
        if (ex) v24 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 02114
        if (ex) v23 = m2 ? v10 : v26; // 0211c
        ex = ex && (0xffffffffu == v13); // 02124
        j_02170 = j_02170 || (!ex); live = !(!ex); // 02128
    }
    if (live) {
        if (ex) v22 = asuint(fadd(asfloat(s59), 1.0f)); // 0212c
        if (ex) v26 = m2 ? v12 : v14; // 02134
        m18 = ex; // 0213c
        if (ex) v27 = asuint(fsub(asfloat(v22), asfloat(v25))); // 02140
        if (ex) v28 = asuint(fsub(asfloat(v22), asfloat(v24))); // 02144
        if (ex) v22 = 0x3f800000u; // 02148
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 0214c
        ex = ex && (asfloat(v28) < asfloat(v26)); // 02150
        m2 = ex && (asfloat(v25) < asfloat(v24)); // 02154
        if (ex) v22 = m2 ? 0x00000000u : 0xbf800000u; // 0215c
        if (ex) v22 = asuint(fmad(asfloat(v23), asfloat(v22), 1.0f)); // 02164
        ex = m18; // 0216c
    }
    live = live || j_02170; // 02170
    if (live) {
        ex = m16 && !ex; scc = ex; // 02170
        if (ex) v24 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v24))); // 02174
        if (ex) v22 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 02178
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 0217c
        if (ex) v24 = asuint(fsub(asfloat(v24), asfloat(v25))); // 02180
        m2 = ex && (abs(asfloat(v24)) < asfloat(v22)); // 02184
        if (ex) v22 = m2 ? v23 : 0x3f800000u; // 0218c
        ex = m16; // 02194
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 02198
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 0219c
        if (ex) v20 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 021a0
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 021a4
        s16 = 0x000001b6u; // 021a8
        s17 = 0x00c00000u; // 021ac
        s18 = reversebits(0x00000028u); // 021b4
        if (ex) v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 021b8
        if (ex) v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 021c0
        s19 = 0x00000000u; // 021c8
        if (ex) v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 021cc
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 021d0
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v22))); // 021d4
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 021d8
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 021e4
        m2 = ex && (0.0f > asfloat(v23)); // 021ec
        if (ex) v25 = 0x7fffffffu & v23; // 021f4
        m16 = m0 || m2; scc = m16; // 021fc
        if (ex) v24 = m16 ? 0x3f800000u : 0x00000000u; // 02200
        m16 = ex; // 02208
        if (ex) v26 = asuint(mul_legacy(asfloat(v24), asfloat(v15))); // 0220c
        if (ex) v24 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 02210
        if (ex) v23 = m2 ? v10 : v26; // 02218
        ex = ex && (0xffffffffu == v13); // 02220
        j_0226c = j_0226c || (!ex); live = !(!ex); // 02224
    }
    if (live) {
        if (ex) v22 = asuint(fadd(asfloat(s59), 1.0f)); // 02228
        if (ex) v26 = m2 ? v12 : v14; // 02230
        m18 = ex; // 02238
        if (ex) v27 = asuint(fsub(asfloat(v22), asfloat(v25))); // 0223c
        if (ex) v28 = asuint(fsub(asfloat(v22), asfloat(v24))); // 02240
        if (ex) v22 = 0x3f800000u; // 02244
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 02248
        ex = ex && (asfloat(v28) < asfloat(v26)); // 0224c
        m2 = ex && (asfloat(v25) < asfloat(v24)); // 02250
        if (ex) v22 = m2 ? 0x00000000u : 0xbf800000u; // 02258
        if (ex) v22 = asuint(fmad(asfloat(v23), asfloat(v22), 1.0f)); // 02260
        ex = m18; // 02268
    }
    live = live || j_0226c; // 0226c
    if (live) {
        ex = m16 && !ex; scc = ex; // 0226c
        if (ex) v24 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v24))); // 02270
        if (ex) v22 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 02274
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 02278
        if (ex) v24 = asuint(fsub(asfloat(v24), asfloat(v25))); // 0227c
        m2 = ex && (abs(asfloat(v24)) < asfloat(v22)); // 02280
        if (ex) v22 = m2 ? v23 : 0x3f800000u; // 02288
        ex = m16; // 02290
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 02294
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 02298
        if (ex) v20 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 0229c
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 022a0
        s16 = 0x000001b6u; // 022a4
        s17 = 0x00c00000u; // 022a8
        s18 = reversebits(0x00000028u); // 022b0
        if (ex) v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 022b4
        if (ex) v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 022bc
        s19 = 0x00000000u; // 022c4
        if (ex) v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 022c8
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 022cc
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v22))); // 022d0
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 022d4
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 022e0
        if (ex) v25 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 022e4
        m2 = ex && (0.0f > asfloat(v23)); // 022f0
        m16 = m0 || m2; scc = m16; // 022f8
        if (ex) v24 = m16 ? 0x3f800000u : 0x00000000u; // 022fc
        m16 = ex; // 02304
        if (ex) v26 = asuint(mul_legacy(asfloat(v24), asfloat(v15))); // 02308
        if (ex) v24 = 0x7fffffffu & v23; // 0230c
        if (ex) v23 = m2 ? v10 : v26; // 02314
        ex = ex && (0xffffffffu == v13); // 0231c
        j_02368 = j_02368 || (!ex); live = !(!ex); // 02320
    }
    if (live) {
        if (ex) v22 = asuint(fadd(asfloat(s59), 1.0f)); // 02324
        if (ex) v26 = m2 ? v12 : v14; // 0232c
        m18 = ex; // 02334
        if (ex) v27 = asuint(fsub(asfloat(v22), asfloat(v24))); // 02338
        if (ex) v28 = asuint(fsub(asfloat(v22), asfloat(v25))); // 0233c
        if (ex) v22 = 0x3f800000u; // 02340
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 02344
        ex = ex && (asfloat(v28) < asfloat(v26)); // 02348
        m2 = ex && (asfloat(v24) < asfloat(v25)); // 0234c
        if (ex) v22 = m2 ? 0x00000000u : 0xbf800000u; // 02354
        if (ex) v22 = asuint(fmad(asfloat(v23), asfloat(v22), 1.0f)); // 0235c
        ex = m18; // 02364
    }
    live = live || j_02368; // 02368
    if (live) {
        ex = m16 && !ex; scc = ex; // 02368
        if (ex) v25 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v25))); // 0236c
        if (ex) v22 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 02370
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 02374
        if (ex) v24 = asuint(fsub(asfloat(v25), asfloat(v24))); // 02378
        m2 = ex && (abs(asfloat(v24)) < asfloat(v22)); // 0237c
        if (ex) v22 = m2 ? v23 : 0x3f800000u; // 02384
        ex = m16; // 0238c
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 02390
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 02394
        if (ex) v20 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 02398
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 0239c
        s16 = 0x000001b6u; // 023a0
        s17 = 0x00c00000u; // 023a4
        s18 = reversebits(0x00000028u); // 023ac
        if (ex) v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 023b0
        if (ex) v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 023b8
        s19 = 0x00000000u; // 023c0
        if (ex) v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 023c4
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 023c8
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v22))); // 023cc
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v24 = asuint(t.x); } // 023d0
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 023dc
        m2 = ex && (0.0f > asfloat(v24)); // 023e4
        if (ex) v25 = 0x7fffffffu & v24; // 023ec
        m16 = m0 || m2; scc = m16; // 023f4
        if (ex) v23 = m16 ? 0x3f800000u : 0x00000000u; // 023f8
        m16 = ex; // 02400
        if (ex) v26 = asuint(mul_legacy(asfloat(v23), asfloat(v15))); // 02404
        if (ex) v23 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 02408
        if (ex) v22 = m2 ? v10 : v26; // 02410
        ex = ex && (0xffffffffu == v13); // 02418
        j_02464 = j_02464 || (!ex); live = !(!ex); // 0241c
    }
    if (live) {
        if (ex) v24 = asuint(fadd(asfloat(s59), 1.0f)); // 02420
        if (ex) v26 = m2 ? v12 : v14; // 02428
        m18 = ex; // 02430
        if (ex) v27 = asuint(fsub(asfloat(v24), asfloat(v25))); // 02434
        if (ex) v28 = asuint(fsub(asfloat(v24), asfloat(v23))); // 02438
        if (ex) v24 = 0x3f800000u; // 0243c
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 02440
        ex = ex && (asfloat(v28) < asfloat(v26)); // 02444
        m2 = ex && (asfloat(v25) < asfloat(v23)); // 02448
        if (ex) v23 = m2 ? 0x00000000u : 0xbf800000u; // 02450
        if (ex) v24 = asuint(fmad(asfloat(v22), asfloat(v23), 1.0f)); // 02458
        ex = m18; // 02460
    }
    live = live || j_02464; // 02464
    if (live) {
        ex = m16 && !ex; scc = ex; // 02464
        if (ex) v23 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v23))); // 02468
        if (ex) v24 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 0246c
        if (ex) v22 = asuint(fsub(1.0f, asfloat(v22))); // 02470
        if (ex) v23 = asuint(fsub(asfloat(v23), asfloat(v25))); // 02474
        m2 = ex && (abs(asfloat(v23)) < asfloat(v24)); // 02478
        if (ex) v24 = m2 ? v22 : 0x3f800000u; // 02480
        ex = m16; // 02488
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 0248c
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 02490
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 02494
        if (ex) v22 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 02498
        s16 = 0x000001b6u; // 0249c
        s17 = 0x00c00000u; // 024a0
        if (ex) v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 024a8
        s18 = reversebits(0x00000028u); // 024b0
        if (ex) v20 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v18))); // 024b4
        s19 = 0x00000000u; // 024bc
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v24))); // 024c0
        if (ex) v24 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 024c4
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v20), asfloat(v23)), 0.0f); v25 = asuint(t.x); } // 024c8
        if (ex) v20 = asuint(fadd(asfloat(v5), asfloat(v16))); // 024d4
        if (ex) v23 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 024d8
        if (ex) v17 = asuint(fmad(asfloat(v23), asfloat(v9), asfloat(v20))); // 024dc
        m2 = ex && (0.0f > asfloat(v25)); // 024e8
        if (ex) v16 = 0x7fffffffu & v25; // 024f0
        m16 = m0 || m2; scc = m16; // 024f8
        if (ex) v26 = m16 ? 0x3f800000u : 0x00000000u; // 024fc
        m16 = ex; // 02504
        if (ex) v5 = asuint(mul_legacy(asfloat(v26), asfloat(v15))); // 02508
        if (ex) v5 = m2 ? v10 : v5; // 0250c
        ex = ex && (0xffffffffu == v13); // 02514
        j_02560 = j_02560 || (!ex); live = !(!ex); // 02518
    }
    if (live) {
        if (ex) v25 = asuint(fadd(asfloat(s59), 1.0f)); // 0251c
        if (ex) v26 = m2 ? v12 : v14; // 02524
        m18 = ex; // 0252c
        if (ex) v27 = asuint(fsub(asfloat(v25), asfloat(v16))); // 02530
        if (ex) v28 = asuint(fsub(asfloat(v25), asfloat(v17))); // 02534
        if (ex) v25 = 0x3f800000u; // 02538
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 0253c
        ex = ex && (asfloat(v28) < asfloat(v26)); // 02540
        m2 = ex && (asfloat(v16) < asfloat(v17)); // 02544
        if (ex) v16 = m2 ? 0x00000000u : 0xbf800000u; // 0254c
        if (ex) v25 = asuint(fmad(asfloat(v5), asfloat(v16), 1.0f)); // 02554
        ex = m18; // 0255c
    }
    live = live || j_02560; // 02560
    if (live) {
        ex = m16 && !ex; scc = ex; // 02560
        if (ex) v17 = asuint(fmad(asfloat(v8), asfloat(v24), asfloat(v17))); // 02564
        if (ex) v25 = asuint(mul_legacy(asfloat(v8), asfloat(v24))); // 02568
        if (ex) v5 = asuint(fsub(1.0f, asfloat(v5))); // 0256c
        if (ex) v16 = asuint(fsub(asfloat(v17), asfloat(v16))); // 02570
        m2 = ex && (abs(asfloat(v16)) < asfloat(v25)); // 02574
        if (ex) v25 = m2 ? v5 : 0x3f800000u; // 0257c
        ex = m16; // 02584
        if (ex) v16 = asuint(fadd(asfloat(v18), asfloat(v22))); // 02588
        if (ex) v5 = asuint(fadd(asfloat(v19), asfloat(v21))); // 0258c
        if (ex) v18 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 02590
        if (ex) v17 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 02594
        s16 = 0x000001b6u; // 02598
        s17 = 0x00c00000u; // 0259c
        s18 = reversebits(0x00000028u); // 025a4
        if (ex) v21 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(v16))); // 025a8
        if (ex) v22 = asuint(fmad(asfloat(v17), asfloat(v9), asfloat(v5))); // 025b0
        s19 = 0x00000000u; // 025b8
        if (ex) v20 = asuint(fadd(asfloat(v20), asfloat(v23))); // 025bc
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v21), asfloat(v22)), 0.0f); v22 = asuint(t.x); } // 025c0
        if (ex) v21 = asuint(mul_legacy(asfloat(v23), asfloat(v11))); // 025c8
        if (ex) v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v20))); // 025cc
        m2 = ex && (0.0f > asfloat(v22)); // 025d8
        m16 = m0 || m2; scc = m16; // 025e0
        if (ex) v19 = m16 ? 0x3f800000u : 0x00000000u; // 025e4
        m16 = ex; // 025ec
        if (ex) v26 = asuint(mul_legacy(asfloat(v19), asfloat(v15))); // 025f0
        if (ex) v19 = asuint(mul_legacy(asfloat(v4), asfloat(v25))); // 025f4
        if (ex) v4 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 025f8
        if (ex) v24 = 0x7fffffffu & v22; // 025fc
        if (ex) v22 = m2 ? v10 : v26; // 02604
        ex = ex && (0xffffffffu == v13); // 0260c
        j_02658 = j_02658 || (!ex); live = !(!ex); // 02610
    }
    if (live) {
        if (ex) v25 = asuint(fadd(asfloat(s59), 1.0f)); // 02614
        if (ex) v26 = m2 ? v12 : v14; // 0261c
        m18 = ex; // 02624
        if (ex) v27 = asuint(fsub(asfloat(v25), asfloat(v24))); // 02628
        if (ex) v28 = asuint(fsub(asfloat(v25), asfloat(v23))); // 0262c
        if (ex) v25 = 0x3f800000u; // 02630
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 02634
        ex = ex && (asfloat(v28) < asfloat(v26)); // 02638
        m2 = ex && (asfloat(v24) < asfloat(v23)); // 0263c
        if (ex) v23 = m2 ? 0x00000000u : 0xbf800000u; // 02644
        if (ex) v25 = asuint(fmad(asfloat(v22), asfloat(v23), 1.0f)); // 0264c
        ex = m18; // 02654
    }
    live = live || j_02658; // 02658
    if (live) {
        ex = m16 && !ex; scc = ex; // 02658
        if (ex) v23 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v23))); // 0265c
        if (ex) v25 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 02660
        if (ex) v22 = asuint(fsub(1.0f, asfloat(v22))); // 02664
        if (ex) v23 = asuint(fsub(asfloat(v23), asfloat(v24))); // 02668
        m2 = ex && (abs(asfloat(v23)) < asfloat(v25)); // 0266c
        if (ex) v25 = m2 ? v22 : 0x3f800000u; // 02674
        ex = m16; // 0267c
        if (ex) v23 = asuint(mul_legacy(asfloat(v11), asfloat(v9))); // 02680
        s16 = 0x000001b6u; // 02684
        s17 = 0x00c00000u; // 02688
        s18 = reversebits(0x00000028u); // 02690
        s19 = 0x00000000u; // 02694
        if (ex) v17 = asuint(fmad(asfloat(v23), asfloat(v17), asfloat(v17))); // 02698
        if (ex) v18 = asuint(fmad(asfloat(v23), asfloat(v18), asfloat(v18))); // 0269c
        if (ex) v21 = asuint(fmad(asfloat(v23), asfloat(v21), asfloat(v21))); // 026a0
        if (ex) v19 = asuint(mul_legacy(asfloat(v19), asfloat(v25))); // 026a4
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v5))); // 026a8
        if (ex) v16 = asuint(fadd(asfloat(v18), asfloat(v16))); // 026ac
        if (ex) v5 = asuint(fadd(asfloat(v21), asfloat(v20))); // 026b0
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v16), asfloat(v17)), 0.0f); v9 = asuint(t.x); } // 026b4
        m16 = ex; // 026c0
        m2 = ex && (0.0f > asfloat(v9)); // 026c8
        if (ex) v16 = 0x7fffffffu & v9; // 026d0
        m0 = m0 || m2; scc = m0; // 026d8
        if (ex) v17 = m0 ? 0x3f800000u : 0x00000000u; // 026dc
        if (ex) v9 = asuint(mul_legacy(asfloat(v17), asfloat(v15))); // 026e4
        if (ex) v9 = m2 ? v10 : v9; // 026e8
        ex = ex && (0xffffffffu == v13); // 026f0
        j_0273c = j_0273c || (!ex); live = !(!ex); // 026f4
    }
    if (live) {
        if (ex) v15 = asuint(fadd(asfloat(s59), 1.0f)); // 026f8
        if (ex) v10 = m2 ? v12 : v14; // 02700
        if (ex) v4 = 0x3f800000u; // 02708
        m2 = ex; // 0270c
        if (ex) v12 = asuint(fsub(asfloat(v15), asfloat(v16))); // 02710
        if (ex) v13 = asuint(fsub(asfloat(v15), asfloat(v5))); // 02714
        if (ex) v10 = asuint(mul_legacy(asfloat(v10), asfloat(v12))); // 02718
        ex = ex && (asfloat(v13) < asfloat(v10)); // 0271c
        m0 = ex && (asfloat(v16) < asfloat(v5)); // 02720
        if (ex) v4 = m0 ? 0x00000000u : 0xbf800000u; // 02728
        if (ex) v4 = asuint(fmad(asfloat(v9), asfloat(v4), 1.0f)); // 02730
        ex = m2; // 02738
    }
    live = live || j_0273c; // 0273c
    if (live) {
        ex = m16 && !ex; scc = ex; // 0273c
        if (ex) v11 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 02740
        if (ex) v5 = asuint(fmad(asfloat(v8), asfloat(v11), asfloat(v5))); // 02744
        if (ex) v4 = asuint(mul_legacy(asfloat(v8), asfloat(v11))); // 02748
        if (ex) v8 = asuint(fsub(1.0f, asfloat(v9))); // 0274c
        if (ex) v5 = asuint(fsub(asfloat(v5), asfloat(v16))); // 02750
        m0 = ex && (abs(asfloat(v5)) < asfloat(v4)); // 02754
        if (ex) v4 = m0 ? v8 : 0x3f800000u; // 0275c
        ex = m16; // 02764
        if (ex) v4 = asuint(mul_legacy(asfloat(v19), asfloat(v4))); // 02768
    }
    live = live || j_0276c; // 0276c
    if (live) {
        ex = m20 && !ex; scc = ex; // 0276c
        j_031b0 = j_031b0 || (!ex); live = !(!ex); // 02770
    }
    if (live) {
        m0 = ex; // 02774
        ex = ex && (0xffffffffu == v13); // 02778
        j_027bc = j_027bc || (!ex); live = !(!ex); // 0277c
    }
    if (live) {
        if (ex) v16 = asuint(fadd(asfloat(s59), 1.0f)); // 02780
        if (ex) v27 = vcc ? v12 : v14; // 02788
        m2 = ex; // 0278c
        if (ex) v28 = asuint(fsub(asfloat(v16), asfloat(v22))); // 02790
        if (ex) v29 = asuint(fsub(asfloat(v16), asfloat(v19))); // 02794
        if (ex) v16 = 0x3f800000u; // 02798
        if (ex) v27 = asuint(mul_legacy(asfloat(v27), asfloat(v28))); // 0279c
        ex = ex && (asfloat(v29) < asfloat(v27)); // 027a0
        vcc = ex && (asfloat(v22) < asfloat(v19)); // 027a4
        if (ex) v16 = vcc ? 0x00000000u : 0xbf800000u; // 027a8
        if (ex) v16 = asuint(fmad(asfloat(v16), asfloat(v26), 1.0f)); // 027b0
        ex = m2; // 027b8
    }
    live = live || j_027bc; // 027bc
    if (live) {
        ex = m0 && !ex; scc = ex; // 027bc
        if (ex) v19 = asuint(fmad(asfloat(v8), asfloat(v20), asfloat(v19))); // 027c0
        if (ex) v16 = asuint(mul_legacy(asfloat(v8), asfloat(v20))); // 027c4
        if (ex) v19 = asuint(fsub(asfloat(v19), asfloat(v22))); // 027c8
        if (ex) v22 = asuint(fsub(1.0f, asfloat(v26))); // 027cc
        vcc = ex && (abs(asfloat(v19)) < asfloat(v16)); // 027d0
        if (ex) v16 = vcc ? v22 : 0x3f800000u; // 027d8
        ex = m0; // 027dc
        if (ex) v19 = asuint(fadd(asfloat(v4), asfloat(v24))); // 027e0
        if (ex) v22 = asuint(fadd(asfloat(v5), asfloat(v25))); // 027e4
        if (ex) v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 027e8
        if (ex) v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 027ec
        s0 = 0x000001b6u; // 027f0
        s1 = 0x00c00000u; // 027f4
        s2 = reversebits(0x00000028u); // 027fc
        if (ex) v4 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v19))); // 02800
        if (ex) v5 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v22))); // 02808
        s3 = 0x00000000u; // 02810
        if (ex) v23 = asuint(fadd(asfloat(v23), asfloat(v21))); // 02814
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 02818
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v4), asfloat(v5)), 0.0f); v5 = asuint(t.x); } // 0281c
        if (ex) v4 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 02824
        m0 = ex; // 02828
        if (ex) v20 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v23))); // 0282c
        vcc = ex && (0.0f > asfloat(v5)); // 02838
        if (ex) v26 = 0x7fffffffu & v5; // 0283c
        if (ex) v5 = vcc ? v10 : v15; // 02844
        ex = ex && (0xffffffffu == v13); // 02848
        j_0288c = j_0288c || (!ex); live = !(!ex); // 0284c
    }
    if (live) {
        if (ex) v27 = asuint(fadd(asfloat(s59), 1.0f)); // 02850
        if (ex) v28 = vcc ? v12 : v14; // 02858
        m2 = ex; // 0285c
        if (ex) v29 = asuint(fsub(asfloat(v27), asfloat(v26))); // 02860
        if (ex) v30 = asuint(fsub(asfloat(v27), asfloat(v20))); // 02864
        if (ex) v27 = 0x3f800000u; // 02868
        if (ex) v28 = asuint(mul_legacy(asfloat(v28), asfloat(v29))); // 0286c
        ex = ex && (asfloat(v30) < asfloat(v28)); // 02870
        vcc = ex && (asfloat(v26) < asfloat(v20)); // 02874
        if (ex) v20 = vcc ? 0x00000000u : 0xbf800000u; // 02878
        if (ex) v27 = asuint(fmad(asfloat(v20), asfloat(v5), 1.0f)); // 02880
        ex = m2; // 02888
    }
    live = live || j_0288c; // 0288c
    if (live) {
        ex = m0 && !ex; scc = ex; // 0288c
        if (ex) v20 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v20))); // 02890
        if (ex) v27 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 02894
        if (ex) v5 = asuint(fsub(1.0f, asfloat(v5))); // 02898
        if (ex) v20 = asuint(fsub(asfloat(v20), asfloat(v26))); // 0289c
        vcc = ex && (abs(asfloat(v20)) < asfloat(v27)); // 028a0
        if (ex) v27 = vcc ? v5 : 0x3f800000u; // 028a8
        ex = m0; // 028ac
        if (ex) v5 = asuint(fadd(asfloat(v19), asfloat(v24))); // 028b0
        if (ex) v19 = asuint(fadd(asfloat(v22), asfloat(v25))); // 028b4
        if (ex) v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 028b8
        if (ex) v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 028bc
        s0 = 0x000001b6u; // 028c0
        s1 = 0x00c00000u; // 028c4
        s2 = reversebits(0x00000028u); // 028cc
        if (ex) v20 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v5))); // 028d0
        if (ex) v22 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v19))); // 028d8
        s3 = 0x00000000u; // 028e0
        if (ex) v26 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 028e4
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 028e8
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v20), asfloat(v22)), 0.0f); v22 = asuint(t.x); } // 028ec
        if (ex) v20 = asuint(fadd(asfloat(v23), asfloat(v21))); // 028f8
        if (ex) v21 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 028fc
        m0 = ex; // 02900
        if (ex) v23 = asuint(fmad(asfloat(v26), asfloat(v9), asfloat(v20))); // 02904
        vcc = ex && (0.0f > asfloat(v22)); // 02910
        if (ex) v22 = 0x7fffffffu & v22; // 02914
        if (ex) v16 = vcc ? v10 : v15; // 0291c
        ex = ex && (0xffffffffu == v13); // 02920
        j_02964 = j_02964 || (!ex); live = !(!ex); // 02924
    }
    if (live) {
        if (ex) v27 = asuint(fadd(asfloat(s59), 1.0f)); // 02928
        if (ex) v28 = vcc ? v12 : v14; // 02930
        m2 = ex; // 02934
        if (ex) v29 = asuint(fsub(asfloat(v27), asfloat(v22))); // 02938
        if (ex) v30 = asuint(fsub(asfloat(v27), asfloat(v23))); // 0293c
        if (ex) v27 = 0x3f800000u; // 02940
        if (ex) v28 = asuint(mul_legacy(asfloat(v28), asfloat(v29))); // 02944
        ex = ex && (asfloat(v30) < asfloat(v28)); // 02948
        vcc = ex && (asfloat(v22) < asfloat(v23)); // 0294c
        if (ex) v22 = vcc ? 0x00000000u : 0xbf800000u; // 02950
        if (ex) v27 = asuint(fmad(asfloat(v22), asfloat(v16), 1.0f)); // 02958
        ex = m2; // 02960
    }
    live = live || j_02964; // 02964
    if (live) {
        ex = m0 && !ex; scc = ex; // 02964
        if (ex) v23 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v23))); // 02968
        if (ex) v27 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 0296c
        if (ex) v16 = asuint(fsub(1.0f, asfloat(v16))); // 02970
        if (ex) v22 = asuint(fsub(asfloat(v23), asfloat(v22))); // 02974
        vcc = ex && (abs(asfloat(v22)) < asfloat(v27)); // 02978
        if (ex) v27 = vcc ? v16 : 0x3f800000u; // 02980
        ex = m0; // 02984
        if (ex) v22 = asuint(fadd(asfloat(v5), asfloat(v24))); // 02988
        if (ex) v23 = asuint(fadd(asfloat(v19), asfloat(v25))); // 0298c
        if (ex) v5 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 02990
        if (ex) v16 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 02994
        s0 = 0x000001b6u; // 02998
        s1 = 0x00c00000u; // 0299c
        s2 = reversebits(0x00000028u); // 029a4
        if (ex) v19 = asuint(fmad(asfloat(v5), asfloat(v9), asfloat(v22))); // 029a8
        if (ex) v24 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v23))); // 029b0
        s3 = 0x00000000u; // 029b8
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v19), asfloat(v24)), 0.0f); v28 = asuint(t.x); } // 029bc
        if (ex) v19 = asuint(fadd(asfloat(v20), asfloat(v26))); // 029c8
        if (ex) v20 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 029cc
        if (ex) v24 = asuint(mul_legacy(asfloat(v21), asfloat(v27))); // 029d0
        if (ex) v21 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 029d4
        m0 = ex; // 029d8
        if (ex) v25 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v19))); // 029dc
        vcc = ex && (0.0f > asfloat(v28)); // 029e8
        if (ex) v26 = 0x7fffffffu & v28; // 029ec
        if (ex) v4 = vcc ? v10 : v15; // 029f4
        ex = ex && (0xffffffffu == v13); // 029f8
        j_02a3c = j_02a3c || (!ex); live = !(!ex); // 029fc
    }
    if (live) {
        if (ex) v27 = asuint(fadd(asfloat(s59), 1.0f)); // 02a00
        if (ex) v28 = vcc ? v12 : v14; // 02a08
        m2 = ex; // 02a0c
        if (ex) v29 = asuint(fsub(asfloat(v27), asfloat(v26))); // 02a10
        if (ex) v30 = asuint(fsub(asfloat(v27), asfloat(v25))); // 02a14
        if (ex) v27 = 0x3f800000u; // 02a18
        if (ex) v28 = asuint(mul_legacy(asfloat(v28), asfloat(v29))); // 02a1c
        ex = ex && (asfloat(v30) < asfloat(v28)); // 02a20
        vcc = ex && (asfloat(v26) < asfloat(v25)); // 02a24
        if (ex) v25 = vcc ? 0x00000000u : 0xbf800000u; // 02a28
        if (ex) v27 = asuint(fmad(asfloat(v25), asfloat(v4), 1.0f)); // 02a30
        ex = m2; // 02a38
    }
    live = live || j_02a3c; // 02a3c
    if (live) {
        ex = m0 && !ex; scc = ex; // 02a3c
        if (ex) v25 = asuint(fmad(asfloat(v8), asfloat(v21), asfloat(v25))); // 02a40
        if (ex) v27 = asuint(mul_legacy(asfloat(v8), asfloat(v21))); // 02a44
        if (ex) v4 = asuint(fsub(1.0f, asfloat(v4))); // 02a48
        if (ex) v25 = asuint(fsub(asfloat(v25), asfloat(v26))); // 02a4c
        vcc = ex && (abs(asfloat(v25)) < asfloat(v27)); // 02a50
        if (ex) v27 = vcc ? v4 : 0x3f800000u; // 02a58
        ex = m0; // 02a5c
        if (ex) v22 = asuint(fadd(asfloat(v22), asfloat(v5))); // 02a60
        if (ex) v23 = asuint(fadd(asfloat(v23), asfloat(v16))); // 02a64
        s0 = 0x000001b6u; // 02a68
        s1 = 0x00c00000u; // 02a6c
        s2 = reversebits(0x00000028u); // 02a74
        if (ex) v18 = asuint(fsub(asfloat(v18), asfloat(v22))); // 02a78
        if (ex) v17 = asuint(fsub(asfloat(v17), asfloat(v23))); // 02a7c
        s3 = 0x00000000u; // 02a80
        if (ex) v4 = asuint(mul_legacy(asfloat(v24), asfloat(v27))); // 02a84
        if (ex) v18 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(v22))); // 02a88
        if (ex) v17 = asuint(fmad(asfloat(v17), asfloat(v9), asfloat(v23))); // 02a90
        if (ex) { float4 t = tex(e_0_540).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v18), asfloat(v17)), 0.0f); v17 = asuint(t.x); } // 02a98
        vcc = ex && (0.0f > asfloat(v17)); // 02aa8
    }
    // ---- 0x2aac: console wave s_bcnt1(vcc) across 64-lane wave via top-level wave_flags ----
    if (live && vcc) wave_flags[0u + (gi >> 6u)] = 1u; // 02aac
    GroupMemoryBarrierWithGroupSync();
    if (live) { scc = wave_flags[0u + (gi >> 6u)] != 0u; s16 = scc ? 1u : 0u; j_031b0 = j_031b0 || (!scc); live = !(!scc); } // 02ab0
    if (live) {
        if (ex) v24 = asuint(fmul(asfloat(v11), asfloat(v16))); // 02ab4
        if (ex) v25 = asuint(fmul(asfloat(v11), asfloat(v5))); // 02ab8
        if (ex) v18 = asuint(fadd(asfloat(v19), asfloat(v20))); // 02abc
        if (ex) v19 = asuint(fmul(asfloat(v11), asfloat(v20))); // 02ac0
        if (ex) v17 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v23))); // 02ac4
        if (ex) v16 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v22))); // 02acc
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v16), asfloat(v17)), 0.0f); v17 = asuint(t.x); } // 02ad4
        if (ex) v16 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 02adc
        m0 = ex; // 02ae4
        vcc = ex && (0.0f > asfloat(v17)); // 02aec
        if (ex) v20 = 0x7fffffffu & v17; // 02af0
        if (ex) v5 = vcc ? 0x3f800000u : 0x00000000u; // 02af8
        if (ex) v26 = asuint(mul_legacy(asfloat(v5), asfloat(v15))); // 02b00
        if (ex) v5 = asuint(fmul(asfloat(v11), asfloat(v21))); // 02b04
        if (ex) v17 = vcc ? v10 : v26; // 02b08
        ex = ex && (0xffffffffu == v13); // 02b0c
        j_02b50 = j_02b50 || (!ex); live = !(!ex); // 02b10
    }
    if (live) {
        if (ex) v21 = asuint(fadd(asfloat(s59), 1.0f)); // 02b14
        if (ex) v26 = vcc ? v12 : v14; // 02b1c
        m2 = ex; // 02b20
        if (ex) v27 = asuint(fsub(asfloat(v21), asfloat(v20))); // 02b24
        if (ex) v21 = asuint(fsub(asfloat(v21), asfloat(v16))); // 02b28
        if (ex) v27 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 02b2c
        if (ex) v26 = 0x3f800000u; // 02b30
        ex = ex && (asfloat(v21) < asfloat(v27)); // 02b34
        vcc = ex && (asfloat(v20) < asfloat(v16)); // 02b38
        if (ex) v16 = vcc ? 0x00000000u : 0xbf800000u; // 02b3c
        if (ex) v26 = asuint(fmad(asfloat(v17), asfloat(v16), 1.0f)); // 02b44
        ex = m2; // 02b4c
    }
    live = live || j_02b50; // 02b50
    if (live) {
        ex = m0 && !ex; scc = ex; // 02b50
        if (ex) v16 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v16))); // 02b54
        if (ex) v21 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 02b58
        if (ex) v17 = asuint(fsub(1.0f, asfloat(v17))); // 02b5c
        if (ex) v16 = asuint(fsub(asfloat(v16), asfloat(v20))); // 02b60
        vcc = ex && (abs(asfloat(v16)) < asfloat(v21)); // 02b64
        if (ex) v26 = vcc ? v17 : 0x3f800000u; // 02b6c
        ex = m0; // 02b70
        if (ex) v16 = asuint(fadd(asfloat(v22), asfloat(v25))); // 02b74
        if (ex) v21 = asuint(fmul(asfloat(v11), asfloat(v25))); // 02b78
        if (ex) v17 = asuint(fadd(asfloat(v23), asfloat(v24))); // 02b7c
        if (ex) v20 = asuint(fmul(asfloat(v11), asfloat(v24))); // 02b80
        s0 = 0x000001b6u; // 02b84
        s1 = 0x00c00000u; // 02b88
        if (ex) v22 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 02b90
        s2 = reversebits(0x00000028u); // 02b98
        if (ex) v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 02b9c
        s3 = 0x00000000u; // 02ba4
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 02ba8
        if (ex) v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 02bac
        if (ex) v4 = asuint(mul_legacy(asfloat(v26), asfloat(v4))); // 02bb0
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v23)), 0.0f); v22 = asuint(t.x); } // 02bb4
        if (ex) v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 02bc0
        m0 = ex; // 02bc4
        if (ex) v25 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 02bc8
        vcc = ex && (0.0f > asfloat(v22)); // 02bd4
        if (ex) v24 = 0x7fffffffu & v22; // 02bd8
        if (ex) v23 = vcc ? 0x3f800000u : 0x00000000u; // 02be0
        if (ex) v23 = asuint(mul_legacy(asfloat(v23), asfloat(v15))); // 02be8
        if (ex) v23 = vcc ? v10 : v23; // 02bec
        ex = ex && (0xffffffffu == v13); // 02bf0
        j_02c34 = j_02c34 || (!ex); live = !(!ex); // 02bf4
    }
    if (live) {
        if (ex) v22 = asuint(fadd(asfloat(s59), 1.0f)); // 02bf8
        if (ex) v26 = vcc ? v12 : v14; // 02c00
        m2 = ex; // 02c04
        if (ex) v27 = asuint(fsub(asfloat(v22), asfloat(v24))); // 02c08
        if (ex) v28 = asuint(fsub(asfloat(v22), asfloat(v25))); // 02c0c
        if (ex) v22 = 0x3f800000u; // 02c10
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 02c14
        ex = ex && (asfloat(v28) < asfloat(v26)); // 02c18
        vcc = ex && (asfloat(v24) < asfloat(v25)); // 02c1c
        if (ex) v22 = vcc ? 0x00000000u : 0xbf800000u; // 02c20
        if (ex) v22 = asuint(fmad(asfloat(v23), asfloat(v22), 1.0f)); // 02c28
        ex = m2; // 02c30
    }
    live = live || j_02c34; // 02c34
    if (live) {
        ex = m0 && !ex; scc = ex; // 02c34
        if (ex) v25 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v25))); // 02c38
        if (ex) v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 02c3c
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 02c40
        if (ex) v24 = asuint(fsub(asfloat(v25), asfloat(v24))); // 02c44
        vcc = ex && (abs(asfloat(v24)) < asfloat(v22)); // 02c48
        if (ex) v22 = vcc ? v23 : 0x3f800000u; // 02c50
        ex = m0; // 02c54
        if (ex) v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 02c58
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 02c5c
        if (ex) v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 02c60
        if (ex) v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 02c64
        s0 = 0x000001b6u; // 02c68
        s1 = 0x00c00000u; // 02c6c
        s2 = reversebits(0x00000028u); // 02c74
        if (ex) v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 02c78
        if (ex) v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 02c80
        s3 = 0x00000000u; // 02c88
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 02c8c
        if (ex) v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 02c90
        if (ex) v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 02c94
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 02c98
        if (ex) v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 02ca4
        m0 = ex; // 02ca8
        if (ex) v25 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 02cac
        vcc = ex && (0.0f > asfloat(v23)); // 02cb8
        if (ex) v24 = vcc ? 0x3f800000u : 0x00000000u; // 02cbc
        if (ex) v26 = asuint(mul_legacy(asfloat(v24), asfloat(v15))); // 02cc4
        if (ex) v24 = 0x7fffffffu & v23; // 02cc8
        if (ex) v23 = vcc ? v10 : v26; // 02cd0
        ex = ex && (0xffffffffu == v13); // 02cd4
        j_02d18 = j_02d18 || (!ex); live = !(!ex); // 02cd8
    }
    if (live) {
        if (ex) v22 = asuint(fadd(asfloat(s59), 1.0f)); // 02cdc
        if (ex) v26 = vcc ? v12 : v14; // 02ce4
        m2 = ex; // 02ce8
        if (ex) v27 = asuint(fsub(asfloat(v22), asfloat(v24))); // 02cec
        if (ex) v28 = asuint(fsub(asfloat(v22), asfloat(v25))); // 02cf0
        if (ex) v22 = 0x3f800000u; // 02cf4
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 02cf8
        ex = ex && (asfloat(v28) < asfloat(v26)); // 02cfc
        vcc = ex && (asfloat(v24) < asfloat(v25)); // 02d00
        if (ex) v22 = vcc ? 0x00000000u : 0xbf800000u; // 02d04
        if (ex) v22 = asuint(fmad(asfloat(v23), asfloat(v22), 1.0f)); // 02d0c
        ex = m2; // 02d14
    }
    live = live || j_02d18; // 02d18
    if (live) {
        ex = m0 && !ex; scc = ex; // 02d18
        if (ex) v25 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v25))); // 02d1c
        if (ex) v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 02d20
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 02d24
        if (ex) v24 = asuint(fsub(asfloat(v25), asfloat(v24))); // 02d28
        vcc = ex && (abs(asfloat(v24)) < asfloat(v22)); // 02d2c
        if (ex) v22 = vcc ? v23 : 0x3f800000u; // 02d34
        ex = m0; // 02d38
        if (ex) v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 02d3c
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 02d40
        if (ex) v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 02d44
        if (ex) v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 02d48
        s0 = 0x000001b6u; // 02d4c
        s1 = 0x00c00000u; // 02d50
        s2 = reversebits(0x00000028u); // 02d58
        if (ex) v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 02d5c
        if (ex) v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 02d64
        s3 = 0x00000000u; // 02d6c
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 02d70
        if (ex) v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 02d74
        if (ex) v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 02d78
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 02d7c
        if (ex) v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 02d88
        m0 = ex; // 02d8c
        vcc = ex && (0.0f > asfloat(v23)); // 02d94
        if (ex) v25 = 0x7fffffffu & v23; // 02d98
        if (ex) v24 = vcc ? 0x3f800000u : 0x00000000u; // 02da0
        if (ex) v26 = asuint(mul_legacy(asfloat(v24), asfloat(v15))); // 02da8
        if (ex) v24 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 02dac
        if (ex) v23 = vcc ? v10 : v26; // 02db4
        ex = ex && (0xffffffffu == v13); // 02db8
        j_02dfc = j_02dfc || (!ex); live = !(!ex); // 02dbc
    }
    if (live) {
        if (ex) v22 = asuint(fadd(asfloat(s59), 1.0f)); // 02dc0
        if (ex) v26 = vcc ? v12 : v14; // 02dc8
        m2 = ex; // 02dcc
        if (ex) v27 = asuint(fsub(asfloat(v22), asfloat(v25))); // 02dd0
        if (ex) v28 = asuint(fsub(asfloat(v22), asfloat(v24))); // 02dd4
        if (ex) v22 = 0x3f800000u; // 02dd8
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 02ddc
        ex = ex && (asfloat(v28) < asfloat(v26)); // 02de0
        vcc = ex && (asfloat(v25) < asfloat(v24)); // 02de4
        if (ex) v22 = vcc ? 0x00000000u : 0xbf800000u; // 02de8
        if (ex) v22 = asuint(fmad(asfloat(v23), asfloat(v22), 1.0f)); // 02df0
        ex = m2; // 02df8
    }
    live = live || j_02dfc; // 02dfc
    if (live) {
        ex = m0 && !ex; scc = ex; // 02dfc
        if (ex) v24 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v24))); // 02e00
        if (ex) v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 02e04
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 02e08
        if (ex) v24 = asuint(fsub(asfloat(v24), asfloat(v25))); // 02e0c
        vcc = ex && (abs(asfloat(v24)) < asfloat(v22)); // 02e10
        if (ex) v22 = vcc ? v23 : 0x3f800000u; // 02e18
        ex = m0; // 02e1c
        if (ex) v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 02e20
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 02e24
        if (ex) v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 02e28
        if (ex) v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 02e2c
        s0 = 0x000001b6u; // 02e30
        s1 = 0x00c00000u; // 02e34
        s2 = reversebits(0x00000028u); // 02e3c
        if (ex) v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 02e40
        if (ex) v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 02e48
        s3 = 0x00000000u; // 02e50
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 02e54
        if (ex) v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 02e58
        if (ex) v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 02e5c
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 02e60
        if (ex) v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 02e6c
        m0 = ex; // 02e70
        vcc = ex && (0.0f > asfloat(v23)); // 02e78
        if (ex) v25 = 0x7fffffffu & v23; // 02e7c
        if (ex) v24 = vcc ? 0x3f800000u : 0x00000000u; // 02e84
        if (ex) v26 = asuint(mul_legacy(asfloat(v24), asfloat(v15))); // 02e8c
        if (ex) v24 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 02e90
        if (ex) v23 = vcc ? v10 : v26; // 02e98
        ex = ex && (0xffffffffu == v13); // 02e9c
        j_02ee0 = j_02ee0 || (!ex); live = !(!ex); // 02ea0
    }
    if (live) {
        if (ex) v22 = asuint(fadd(asfloat(s59), 1.0f)); // 02ea4
        if (ex) v26 = vcc ? v12 : v14; // 02eac
        m2 = ex; // 02eb0
        if (ex) v27 = asuint(fsub(asfloat(v22), asfloat(v25))); // 02eb4
        if (ex) v28 = asuint(fsub(asfloat(v22), asfloat(v24))); // 02eb8
        if (ex) v22 = 0x3f800000u; // 02ebc
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 02ec0
        ex = ex && (asfloat(v28) < asfloat(v26)); // 02ec4
        vcc = ex && (asfloat(v25) < asfloat(v24)); // 02ec8
        if (ex) v22 = vcc ? 0x00000000u : 0xbf800000u; // 02ecc
        if (ex) v22 = asuint(fmad(asfloat(v23), asfloat(v22), 1.0f)); // 02ed4
        ex = m2; // 02edc
    }
    live = live || j_02ee0; // 02ee0
    if (live) {
        ex = m0 && !ex; scc = ex; // 02ee0
        if (ex) v24 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v24))); // 02ee4
        if (ex) v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 02ee8
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 02eec
        if (ex) v24 = asuint(fsub(asfloat(v24), asfloat(v25))); // 02ef0
        vcc = ex && (abs(asfloat(v24)) < asfloat(v22)); // 02ef4
        if (ex) v22 = vcc ? v23 : 0x3f800000u; // 02efc
        ex = m0; // 02f00
        if (ex) v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 02f04
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 02f08
        if (ex) v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 02f0c
        if (ex) v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 02f10
        s0 = 0x000001b6u; // 02f14
        s1 = 0x00c00000u; // 02f18
        s2 = reversebits(0x00000028u); // 02f20
        if (ex) v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 02f24
        if (ex) v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 02f2c
        s3 = 0x00000000u; // 02f34
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 02f38
        if (ex) v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 02f3c
        if (ex) v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 02f40
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 02f44
        if (ex) v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 02f50
        m0 = ex; // 02f54
        vcc = ex && (0.0f > asfloat(v23)); // 02f5c
        if (ex) v25 = 0x7fffffffu & v23; // 02f60
        if (ex) v24 = vcc ? 0x3f800000u : 0x00000000u; // 02f68
        if (ex) v26 = asuint(mul_legacy(asfloat(v24), asfloat(v15))); // 02f70
        if (ex) v24 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 02f74
        if (ex) v22 = vcc ? v10 : v26; // 02f7c
        ex = ex && (0xffffffffu == v13); // 02f80
        j_02fc4 = j_02fc4 || (!ex); live = !(!ex); // 02f84
    }
    if (live) {
        if (ex) v23 = asuint(fadd(asfloat(s59), 1.0f)); // 02f88
        if (ex) v26 = vcc ? v12 : v14; // 02f90
        m2 = ex; // 02f94
        if (ex) v27 = asuint(fsub(asfloat(v23), asfloat(v25))); // 02f98
        if (ex) v28 = asuint(fsub(asfloat(v23), asfloat(v24))); // 02f9c
        if (ex) v23 = 0x3f800000u; // 02fa0
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 02fa4
        ex = ex && (asfloat(v28) < asfloat(v26)); // 02fa8
        vcc = ex && (asfloat(v25) < asfloat(v24)); // 02fac
        if (ex) v23 = vcc ? 0x00000000u : 0xbf800000u; // 02fb0
        if (ex) v23 = asuint(fmad(asfloat(v22), asfloat(v23), 1.0f)); // 02fb8
        ex = m2; // 02fc0
    }
    live = live || j_02fc4; // 02fc4
    if (live) {
        ex = m0 && !ex; scc = ex; // 02fc4
        if (ex) v24 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v24))); // 02fc8
        if (ex) v23 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 02fcc
        if (ex) v22 = asuint(fsub(1.0f, asfloat(v22))); // 02fd0
        if (ex) v24 = asuint(fsub(asfloat(v24), asfloat(v25))); // 02fd4
        vcc = ex && (abs(asfloat(v24)) < asfloat(v23)); // 02fd8
        if (ex) v23 = vcc ? v22 : 0x3f800000u; // 02fe0
        ex = m0; // 02fe4
        if (ex) v22 = asuint(fadd(asfloat(v16), asfloat(v21))); // 02fe8
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 02fec
        if (ex) v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 02ff0
        if (ex) v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 02ff4
        s0 = 0x000001b6u; // 02ff8
        s1 = 0x00c00000u; // 02ffc
        s2 = reversebits(0x00000028u); // 03004
        if (ex) v16 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v22))); // 03008
        if (ex) v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 03010
        s3 = 0x00000000u; // 03018
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 0301c
        if (ex) v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 03020
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v16), asfloat(v24)), 0.0f); v24 = asuint(t.x); } // 03024
        m0 = ex; // 03034
        if (ex) v25 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 03038
        vcc = ex && (0.0f > asfloat(v24)); // 03044
        if (ex) v24 = 0x7fffffffu & v24; // 03048
        if (ex) v16 = vcc ? 0x3f800000u : 0x00000000u; // 03050
        if (ex) v26 = asuint(mul_legacy(asfloat(v16), asfloat(v15))); // 03058
        if (ex) v16 = asuint(mul_legacy(asfloat(v23), asfloat(v4))); // 0305c
        if (ex) v4 = asuint(fmul(asfloat(v11), asfloat(v5))); // 03060
        if (ex) v23 = vcc ? v10 : v26; // 03064
        ex = ex && (0xffffffffu == v13); // 03068
        j_030ac = j_030ac || (!ex); live = !(!ex); // 0306c
    }
    if (live) {
        if (ex) v5 = asuint(fadd(asfloat(s59), 1.0f)); // 03070
        if (ex) v26 = vcc ? v12 : v14; // 03078
        m2 = ex; // 0307c
        if (ex) v27 = asuint(fsub(asfloat(v5), asfloat(v24))); // 03080
        if (ex) v28 = asuint(fsub(asfloat(v5), asfloat(v25))); // 03084
        if (ex) v5 = 0x3f800000u; // 03088
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 0308c
        ex = ex && (asfloat(v28) < asfloat(v26)); // 03090
        vcc = ex && (asfloat(v24) < asfloat(v25)); // 03094
        if (ex) v5 = vcc ? 0x00000000u : 0xbf800000u; // 03098
        if (ex) v5 = asuint(fmad(asfloat(v23), asfloat(v5), 1.0f)); // 030a0
        ex = m2; // 030a8
    }
    live = live || j_030ac; // 030ac
    if (live) {
        ex = m0 && !ex; scc = ex; // 030ac
        if (ex) v25 = asuint(fmad(asfloat(v4), asfloat(v8), asfloat(v25))); // 030b0
        if (ex) v5 = asuint(mul_legacy(asfloat(v4), asfloat(v8))); // 030b4
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 030b8
        if (ex) v24 = asuint(fsub(asfloat(v25), asfloat(v24))); // 030bc
        vcc = ex && (abs(asfloat(v24)) < asfloat(v5)); // 030c0
        if (ex) v5 = vcc ? v23 : 0x3f800000u; // 030c8
        ex = m0; // 030cc
        if (ex) v23 = asuint(fadd(asfloat(v17), asfloat(v20))); // 030d0
        if (ex) v22 = asuint(fadd(asfloat(v22), asfloat(v21))); // 030d4
        if (ex) v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 030d8
        if (ex) v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 030dc
        s0 = 0x000001b6u; // 030e0
        s1 = 0x00c00000u; // 030e4
        s2 = reversebits(0x00000028u); // 030ec
        if (ex) v22 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v22))); // 030f0
        if (ex) v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v23))); // 030f4
        s3 = 0x00000000u; // 030f8
        if (ex) v17 = asuint(fadd(asfloat(v18), asfloat(v19))); // 030fc
        if (ex) v18 = asuint(fmul(asfloat(v11), asfloat(v19))); // 03100
        if (ex) v5 = asuint(mul_legacy(asfloat(v5), asfloat(v16))); // 03104
        if (ex) { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v23)), 0.0f); v20 = asuint(t.x); } // 03108
        m0 = ex; // 03118
        if (ex) v17 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(v17))); // 0311c
        vcc = ex && (0.0f > asfloat(v20)); // 03124
        if (ex) v21 = vcc ? 0x3f800000u : 0x00000000u; // 03128
        if (ex) v19 = asuint(mul_legacy(asfloat(v21), asfloat(v15))); // 03130
        if (ex) v15 = 0x7fffffffu & v20; // 03134
        if (ex) v9 = vcc ? v10 : v19; // 0313c
        ex = ex && (0xffffffffu == v13); // 03140
        j_03184 = j_03184 || (!ex); live = !(!ex); // 03144
    }
    if (live) {
        if (ex) v4 = asuint(fadd(asfloat(s59), 1.0f)); // 03148
        if (ex) v8 = vcc ? v12 : v14; // 03150
        m2 = ex; // 03154
        if (ex) v10 = asuint(fsub(asfloat(v4), asfloat(v15))); // 03158
        if (ex) v11 = asuint(fsub(asfloat(v4), asfloat(v17))); // 0315c
        if (ex) v4 = 0x3f800000u; // 03160
        if (ex) v8 = asuint(mul_legacy(asfloat(v8), asfloat(v10))); // 03164
        ex = ex && (asfloat(v11) < asfloat(v8)); // 03168
        vcc = ex && (asfloat(v15) < asfloat(v17)); // 0316c
        if (ex) v4 = vcc ? 0x00000000u : 0xbf800000u; // 03170
        if (ex) v4 = asuint(fmad(asfloat(v9), asfloat(v4), 1.0f)); // 03178
        ex = m2; // 03180
    }
    live = live || j_03184; // 03184
    if (live) {
        ex = m0 && !ex; scc = ex; // 03184
        if (ex) v11 = asuint(fmul(asfloat(v11), asfloat(v4))); // 03188
        if (ex) v9 = asuint(fsub(1.0f, asfloat(v9))); // 0318c
        if (ex) v17 = asuint(fmad(asfloat(v11), asfloat(v8), asfloat(v17))); // 03190
        if (ex) v11 = asuint(mul_legacy(asfloat(v11), asfloat(v8))); // 03194
        if (ex) v8 = asuint(fsub(asfloat(v17), asfloat(v15))); // 03198
        vcc = ex && (abs(asfloat(v8)) < asfloat(v11)); // 0319c
        if (ex) v4 = vcc ? v9 : 0x3f800000u; // 031a4
        ex = m0; // 031a8
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v5))); // 031ac
    }
    live = live || j_031b0; // 031b0
    if (live) {
        ex = m20; // 031b0
        if (ex) v5 = asuint(fadd(-1.0f, asfloat(v4))); // 031b4
        if (ex) v2 = asuint(saturate(mul_legacy(asfloat(v7), asfloat(v2)))); // 031b8
        if (ex) v5 = asuint(fmad(asfloat(v5), asfloat(v6), 1.0f)); // 031c0
        if (ex) v4 = asuint(fsub(asfloat(v4), asfloat(v5))); // 031c8
        if (ex) v5 = asuint(saturate(fmad(asfloat(v4), asfloat(v2), asfloat(v5)))); // 031cc
        if (ex) v3 = asuint(mul_legacy(asfloat(v5), asfloat(v3))); // 031d4
    }
    live = live || j_031d8; // 031d8
    if (live) {
        ex = m56; // 031d8
        { uint2 w = cbv_at(e_1_120, 0x58u); s0 = view_dword(w, 0u); } // 031dc
        if (ex) v2 = asuint(fsub(1.0f, asfloat(v3))); // 031e4
        if (ex) v26 = 0x3f800000u; // 031e8
        if (ex) v3 = asuint(fmad(asfloat(s0), asfloat(v2), asfloat(v3))); // 031f0
    }
    live = live || j_031f4; // 031f4
    if (live) {
        ex = m66; // 031f4
    }
    live = live || j_031f8; // 031f8
    if (live) {
        ex = m50 && !ex; scc = ex; // 031f8
        j_05408 = j_05408 || (!ex); live = !(!ex); // 031fc
    }
    if (live) {
        if (ex) { float4 t = tex(e_0_4a0).Load(int3(int(v19), int(v14), 0)); v26 = asuint(t.x); } // 03204
        if (ex) v27 = v15 >> (0x00000006u & 31u); // 03210
        { uint2 w = cbv_at(e_1_120, 0x30u); s36 = view_dword(w, 0u); s37 = view_dword(w, 1u); s38 = view_dword(w, 2u); s39 = view_dword(w, 3u); } // 03214
        { uint2 w = cbv_at(e_1_120, 0x118u); s33 = view_dword(w, 0u); } // 0321c
        vcc = ex && (0.0f == asfloat(v30)); // 03224
        if (ex) v3 = 0x3f800000u; // 03228
        if (ex) v27 = 0x00000001u & v27; // 0322c
        m0 = ex && (0x00000001u == v27); // 03230
        vcc = vcc && m0; scc = vcc; // 03238
        s2 = s33 >> (0x00000001u & 31u); scc = (s2 != 0u); // 03240
        s2 = 0x00000001u & s2; scc = (s2 != 0u); // 03244
        scc = (s2 == 0x00000001u); // 03248
        m20 = scc ? ex : false; // 0324c
        if (ex) v26 = asuint(fsub(asfloat(v29), asfloat(v26))); // 03254
        if (ex) v26 = asuint(rcp_(asfloat(v26))); // 03258
        if (ex) v26 = asuint(mul_legacy(asfloat(s32), asfloat(v26))); // 0325c
        if (ex) v26 = vcc ? v26 : v2; // 03260
        vcc = ex && !m64; scc = vcc; // 03264
        if (ex) v27 = asuint(fadd(asfloat(0xc2960000u), asfloat(v26))); // 03268
        if (ex) v27 = asuint(saturate(mul_legacy(asfloat(0x3dcccccdu), asfloat(v27)))); // 03270
        if (ex) v27 = m20 ? v27 : 0x3f800000u; // 0327c
        j_033d0 = j_033d0 || (!vcc); live = !(!vcc); // 03284
    }
    if (live) {
        if (ex) v3 = asuint(fmad(asfloat(v26), asfloat(v24), asfloat(s36))); // 03298
        if (ex) v24 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(s37))); // 032a0
        if (ex) v25 = asuint(fmad(asfloat(v26), asfloat(v25), asfloat(s38))); // 032a8
        if (ex) v23 = 0x00000000u; // 032b0
        if (ex) v30 = 0x3f800000u; // 032b4
        { uint2 w = raw_const(e_0_120, sh_0_120, 0x244u); s22 = view_dword(w, 0u); s23 = view_dword(w, 1u); } // 032bc
        { uint2 w = cbv_at(e_1_e0, 0x210u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); s10 = view_dword(w, 2u); s11 = view_dword(w, 3u); s12 = view_dword(w, 4u); s13 = view_dword(w, 5u); s14 = view_dword(w, 6u); s15 = view_dword(w, 7u); } // 032c4
        { uint2 w = cbv_at(e_1_e0, 0x230u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 032cc
        if (ex) v28 = asuint(mul_legacy(asfloat(s8), asfloat(v3))); // 032d8
        if (ex) v29 = asuint(mul_legacy(asfloat(s12), asfloat(v3))); // 032dc
        if (ex) v3 = asuint(mul_legacy(asfloat(s16), asfloat(v3))); // 032e0
        if (ex) v28 = asuint(fmad(asfloat(s9), asfloat(v24), asfloat(v28))); // 032e4
        if (ex) v29 = asuint(fmad(asfloat(s13), asfloat(v24), asfloat(v29))); // 032e8
        if (ex) v3 = asuint(fmad(asfloat(s17), asfloat(v24), asfloat(v3))); // 032ec
        if (ex) v28 = asuint(fmad(asfloat(s10), asfloat(v25), asfloat(v28))); // 032f0
        if (ex) v29 = asuint(fmad(asfloat(s14), asfloat(v25), asfloat(v29))); // 032f4
        if (ex) v3 = asuint(fmad(asfloat(s18), asfloat(v25), asfloat(v3))); // 032f8
        if (ex) v28 = asuint(fadd(asfloat(s11), asfloat(v28))); // 032fc
        if (ex) v29 = asuint(fadd(asfloat(s15), asfloat(v29))); // 03300
        if (ex) v3 = asuint(fadd(asfloat(s19), asfloat(v3))); // 03304
        if (ex) v24 = asuint(fmad(asfloat(v28), 2.0f, -1.0f)); // 03308
        if (ex) v25 = asuint(fmad(asfloat(v29), 2.0f, -1.0f)); // 03310
        m0 = ex && (abs(asfloat(v24)) <= 1.0f); // 0331c
        m2 = ex && (abs(asfloat(v25)) <= 1.0f); // 03324
        if (ex) v32 = 0x7fffffffu & v24; // 0332c
        if (ex) v33 = 0x7fffffffu & v25; // 03334
        if (ex) v24 = v23; // 0333c
        if (ex) v25 = v23; // 03340
        m0 = m0 && m2; scc = m0; // 03344
        m16 = ex; ex = ex && m0; scc = ex; // 03348
        j_0339c = j_0339c || (!ex); live = !(!ex); // 0334c
    }
    if (live) {
        if (ex) v23 = 0x3f800000u; // 03358
        s0 = 0x00000092u; // 0335c
        s1 = 0x00c00000u; // 03360
        s2 = 0x14500000u; // 03368
        s3 = 0x00000000u; // 03370
        if (ex) { float4 t = tex(e_0_4e0).SampleLevel(SAMPLER_00000092_00c00000_14500000_00000000, float2(asfloat(v28), asfloat(v29)), asfloat(v23)); v23 = asuint(t.x); v24 = asuint(t.y); v25 = asuint(t.z); } // 03378
        if (ex) v28 = asuint(vmax(asfloat(v32), asfloat(v33))); // 03384
        if (ex) v28 = asuint(fadd(asfloat(0xbf666666u), asfloat(v28))); // 03388
        if (ex) v30 = asuint(saturate(mul_legacy(asfloat(0x41200000u), asfloat(v28)))); // 03390
    }
    live = live || j_0339c; // 0339c
    if (live) {
        ex = m16; // 0339c
        if (ex) v3 = asuint(fmad(asfloat(v24), asfloat(v3), fneg(asfloat(v23)))); // 033a4
        if (ex) v3 = asuint(vmax(0.0f, asfloat(v3))); // 033ac
        if (ex) v3 = asuint(vmin(asfloat(v25), asfloat(v3))); // 033b0
        if (ex) v3 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v3))); // 033b4
        if (ex) v3 = asuint(exp2_(asfloat(v3))); // 033bc
        if (ex) v3 = asuint(saturate(fadd(asfloat(v3), asfloat(s23)))); // 033c0
        if (ex) v23 = asuint(fsub(asfloat(s22), asfloat(v3))); // 033c8
        if (ex) v3 = asuint(fmad(asfloat(v23), asfloat(v30), asfloat(v3))); // 033cc
    }
    live = live || j_033d0; // 033d0
    if (live) {
        if (ex) v9 = uint(int(asfloat(v9))); // 033d8
        if (ex) v20 = uint(int(asfloat(v20))); // 033dc
        vcc = ex && (0x00000000u == v21); // 033e8
        s23 = s33 & 0x00000002u; scc = (s23 != 0u); // 033ec
        if (ex) v9 = 0x0000003fu & v9; // 033f0
        if (ex) v23 = 0x0000003fu & v20; // 033f4
        if (ex) v20 = 0x00000000u; // 033f8
        if (ex) { float4 t = tex_array(e_0_5e0).Load(int4(int(v9), int(v23), int(v20), 0)); v9 = asuint(t.x); } // 03400
        { uint2 w = raw_const(e_0_140, sh_0_140, 0x5f0u); s22 = view_dword(w, 0u); } // 0340c
        s0 = s22 & 0x0000003fu; scc = (s0 != 0u); // 03418
        if (ex) v23 = asuint(float(s0 & 0xffu)); // 0341c
        m0 = ex && (0.0f < asfloat(v31)); // 03420
        m2 = vcc && m0; scc = m2; // 03428
        if (ex) v9 = asuint(fmad(asfloat(0x3f1e377au), asfloat(v23), asfloat(v9))); // 03430
        if (ex) v9 = asuint(fract_(asfloat(v9))); // 03438
        { bool t = m2; m2 = ex; ex = ex && t; scc = ex; } // 0343c
        j_03484 = j_03484 || (!ex); live = !(!ex); // 03440
    }
    if (live) {
        if (ex) { uint2 w = raw_at(e_0_260, sh_0_260, (v22 * 48u + 12u)); v20 = view_dword(w, 0u); } // 03450
        if (ex) v20 = v20 >> (0x00000010u & 31u); // 03468
        if (ex) { uint2 w = raw_at(e_0_60, sh_0_60, (v20 * 32u + 24u)); v20 = view_dword(w, 0u); } // 03470
        if (ex) v20 = bfe_u32(v20, 0x00000014u, 0x00000001u); // 0347c
    }
    live = live || j_03484; // 03484
    if (live) {
        ex = m2; // 03484
        if (ex) v22 = 0x3f800000u; // 03488
        m2 = ex; // 0348c
        ex = ex && (0x00000000u != v20); // 03490
        j_034d0 = j_034d0 || (!ex); live = !(!ex); // 03494
    }
    if (live) {
        { uint2 w = raw_const(e_1_0, sh_1_0, 0x110u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); s10 = view_dword(w, 2u); s11 = view_dword(w, 3u); } // 03498
        if (ex) v20 = asuint(mul_legacy(asfloat(s9), asfloat(v8))); // 034a4
        if (ex) v20 = asuint(fmad(asfloat(s8), asfloat(v7), asfloat(v20))); // 034a8
        if (ex) v20 = asuint(fmad(asfloat(s10), asfloat(v6), asfloat(v20))); // 034ac
        if (ex) v20 = asuint(saturate(mul_legacy(asfloat(0x40a00000u), asfloat(v20)))); // 034b0
        if (ex) v22 = asuint(fadd(fmul(-2.0f, asfloat(v20)), asfloat(0x40400000u))); // 034bc
        if (ex) v20 = asuint(mul_legacy(asfloat(v20), asfloat(v20))); // 034c4
        if (ex) v22 = asuint(saturate(fmad(fneg(asfloat(v20)), asfloat(v22), 1.0f))); // 034c8
    }
    live = live || j_034d0; // 034d0
    if (live) {
        ex = m2; // 034d0
        if (ex) v3 = asuint(mul_legacy(asfloat(v22), asfloat(v3))); // 034d4
        vcc = ex && (asfloat(0x38d1b717u) < asfloat(v22)); // 034d8
        m32 = ex; // 034e0
        if (ex) v3 = vcc ? v3 : v22; // 034e4
        ex = ex && (asfloat(0x38d1b717u) < asfloat(v3)); // 034e8
        j_053ec = j_053ec || (!ex); live = !(!ex); // 034f0
    }
    if (live) {
        if (ex) v20 = asuint(fsub(1.0f, asfloat(v27))); // 034f4
        vcc = ex && !m62; scc = vcc; // 034f8
        j_038b0 = j_038b0 || (!vcc); live = !(!vcc); // 034fc
    }
    if (live) {
        if (ex) v22 = m20 ? 0x00000000u : v20; // 03508
        scc = (s23 == 0x00000000u); // 03510
        j_03880 = j_03880 || (!scc); live = !(!scc); // 03514
    }
    if (live) {
        { uint2 w = raw_const(e_0_140, sh_0_140, 0x5fcu); s2 = view_dword(w, 0u); s3 = view_dword(w, 1u); } // 03518
        if (ex) v23 = s2 + v19; // 03524
        if (ex) v24 = s3 + v14; // 03528
        m2 = ex; // 0352c
        if (ex) v23 = asuint(float(v23)); // 03530
        if (ex) v24 = asuint(float(v24)); // 03534
        if (ex) v23 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v23))); // 03538
        if (ex) v24 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v24))); // 03540
        if (ex) v25 = asuint(fract_(asfloat(v23))); // 03548
        vcc = ex && (asfloat(v23) >= fneg(asfloat(v23))); // 0354c
        if (ex) v23 = vcc ? v25 : asuint(fneg(asfloat(v25))); // 03554
        if (ex) v25 = asuint(fract_(asfloat(v24))); // 0355c
        vcc = ex && (asfloat(v24) >= fneg(asfloat(v24))); // 03560
        if (ex) v23 = asuint(mul_legacy(asfloat(0x40400000u), asfloat(v23))); // 03568
        if (ex) v24 = vcc ? v25 : asuint(fneg(asfloat(v25))); // 03570
        if (ex) v23 = asuint(fmad(asfloat(0x41100000u), asfloat(v24), asfloat(v23))); // 03578
        if (ex) v23 = uint(int(asfloat(v23))); // 03580
        if (ex) v23 = s22 + v23; // 03584
        if (ex) v24 = mul_hi_u32(0x38e38e39u, v23); // 03588
        if (ex) v24 = v24 >> (0x00000001u & 31u); // 03594
        if (ex) v24 = (v24 << (0x00000003u & 31u)) + v24; // 03598
        if (ex) v24 = v23 - v24; // 035a0
        if (ex) v23 = 0x3f666666u; // 035a4
        ex = ex && (0x00000000u != v24); // 035ac
        if (ex) v23 = (v24 << (0x00000002u & 31u)) + 0x0000001cu; // 035b0
        if (ex) v23 = 0x0000001cu & v23; // 035b8
        if (ex) v23 = bfe_u32(0x18476352u, v23, 0x00000004u); // 035bc
        if (ex) v23 = asuint(float(v23 & 0xffu)); // 035c8
        if (ex) v23 = asuint(mul_legacy(asfloat(0x3dcccccdu), asfloat(v23))); // 035cc
        ex = m2; // 035d4
        if (ex) v24 = asuint(mul_legacy(0.5f, asfloat(v23))); // 035d8
        if (ex) v25 = asuint(float(v19)); // 035dc
        if (ex) v19 = v19 >> (0x00000001u & 31u); // 035e8
        if (ex) v24 = asuint(trunc_(asfloat(v24))); // 035ec
        if (ex) v28 = v25; // 035f0
        if (ex) v30 = v25; // 035f4
        if (ex) v23 = asuint(fmad(asfloat(v23), 0.5f, fneg(asfloat(v24)))); // 035f8
        if (ex) v24 = asuint(float(v14)); // 03600
        if (ex) v14 = v14 >> (0x00000001u & 31u); // 03604
        if (ex) v27 = asuint(sin_turns(asfloat(v23))); // 03608
        if (ex) v29 = v24; // 0360c
        if (ex) v31 = v24; // 03610
        if (ex) v23 = asuint(cos_turns(asfloat(v23))); // 03614
        if (ex) v30 = asuint(fmad(asfloat(0x3f866666u), asfloat(v27), asfloat(v30))); // 03618
        if (ex) v29 = asuint(fmad(asfloat(0x3f866666u), asfloat(v27), asfloat(v29))); // 03620
        if (ex) v24 = asuint(fmad(asfloat(0xbf866666u), asfloat(v27), asfloat(v24))); // 03628
        if (ex) v31 = asuint(fmad(asfloat(0x3f866666u), asfloat(v23), asfloat(v31))); // 03630
        if (ex) v28 = asuint(fmad(asfloat(0xbf866666u), asfloat(v23), asfloat(v28))); // 03638
        if (ex) v25 = asuint(fmad(asfloat(0x3f866666u), asfloat(v23), asfloat(v25))); // 03640
        if (ex) v27 = uint(asfloat(v29)); // 03648
        if (ex) v24 = uint(asfloat(v24)); // 0364c
        if (ex) v29 = uint(asfloat(v31)); // 03650
        if (ex) v23 = uint(asfloat(v28)); // 03654
        if (ex) v28 = uint(asfloat(v30)); // 03658
        if (ex) v25 = uint(asfloat(v25)); // 0365c
        if (ex) v27 = v27 >> (0x00000001u & 31u); // 03660
        if (ex) v29 = v29 >> (0x00000001u & 31u); // 03664
        if (ex) v23 = v23 >> (0x00000001u & 31u); // 03668
        if (ex) v28 = v28 >> (0x00000001u & 31u); // 0366c
        if (ex) v24 = v24 >> (0x00000001u & 31u); // 03670
        if (ex) v25 = v25 >> (0x00000001u & 31u); // 03674
        if (ex) { float4 t = tex(e_0_6a0).Load(int3(int(v23), int(v27), 0)); v30 = asuint(t.x); } // 0367c
        if (ex) { float4 t = tex(e_0_6a0).Load(int3(int(v28), int(v29), 0)); v31 = asuint(t.x); } // 03688
        if (ex) { float4 t = tex(e_0_6a0).Load(int3(int(v25), int(v24), 0)); v32 = asuint(t.x); } // 03694
        if (ex) { float4 t = tex(e_0_6a0).Load(int3(int(v23), int(v24), 0)); v33 = asuint(t.x); } // 036a0
        if (ex) { float4 t = tex(e_0_6e0).Load(int3(int(v28), int(v29), 0)); v28 = asuint(t.x); } // 036ac
        if (ex) { float4 t = tex(e_0_6e0).Load(int3(int(v23), int(v27), 0)); v27 = asuint(t.x); } // 036b8
        if (ex) { float4 t = tex(e_0_6e0).Load(int3(int(v25), int(v24), 0)); v25 = asuint(t.x); } // 036c4
        if (ex) { float4 t = tex(e_0_6e0).Load(int3(int(v23), int(v24), 0)); v23 = asuint(t.x); } // 036d0
        if (ex) { float4 t = tex(e_0_6e0).Load(int3(int(v19), int(v14), 0)); v14 = asuint(t.x); } // 036dc
        if (ex) v24 = asuint(rcp_(abs(asfloat(v30)))); // 036ec
        if (ex) v19 = asuint(rcp_(abs(asfloat(v31)))); // 036f8
        if (ex) v31 = asuint(float(v28 & 0xffu)); // 03704
        if (ex) v28 = bfe_u32(v28, 0x0000000du, 0x00000001u); // 03708
        if (ex) v34 = bfe_u32(v23, 0x0000000du, 0x00000001u); // 03714
        if (ex) v23 = asuint(float(v23 & 0xffu)); // 0371c
        if (ex) v29 = asuint(rcp_(abs(asfloat(v32)))); // 03720
        if (ex) v24 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v24), 1.0f)); // 03728
        if (ex) v32 = bfe_u32(v27, 0x0000000du, 0x00000001u); // 03730
        if (ex) v28 = asuint(float(v28 & 0xffu)); // 03738
        if (ex) v23 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v23))); // 0373c
        if (ex) v30 = asuint(rcp_(abs(asfloat(v33)))); // 03744
        if (ex) v19 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v19), 1.0f)); // 0374c
        m8 = ex && (asfloat(0x3d99999au) > abs(asfloat(v24))); // 03754
        if (ex) v24 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v31))); // 03760
        if (ex) v33 = bfe_u32(v25, 0x0000000du, 0x00000001u); // 03768
        if (ex) v32 = asuint(float(v32 & 0xffu)); // 03770
        m2 = ex && (asfloat(0x3d99999au) > abs(asfloat(v19))); // 03774
        if (ex) v19 = asuint(float(v27 & 0xffu)); // 03780
        if (ex) v27 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v29), 1.0f)); // 03784
        if (ex) v29 = m8 ? 0x3f800000u : 0x00000000u; // 0378c
        if (ex) v26 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v30), 1.0f)); // 03794
        if (ex) v31 = m2 ? 0x3f800000u : 0x00000000u; // 0379c
        if (ex) v25 = asuint(float(v25 & 0xffu)); // 037a4
        m2 = ex && (asfloat(0x3d99999au) > abs(asfloat(v27))); // 037a8
        if (ex) v19 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v19))); // 037b4
        if (ex) v24 = asuint(mul_legacy(asfloat(v24), asfloat(v24))); // 037bc
        if (ex) v27 = asuint(fadd(asfloat(v29), asfloat(v31))); // 037c0
        if (ex) v28 = asuint(fadd(asfloat(v32), asfloat(v28))); // 037c4
        if (ex) v30 = m2 ? 0x3f800000u : 0x00000000u; // 037c8
        m2 = ex && (asfloat(0x3d99999au) > abs(asfloat(v26))); // 037d0
        if (ex) v32 = asuint(float(v33 & 0xffu)); // 037dc
        if (ex) v25 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v25))); // 037e0
        if (ex) v24 = asuint(mul_legacy(asfloat(v24), asfloat(v31))); // 037e8
        if (ex) v19 = asuint(mul_legacy(asfloat(v19), asfloat(v19))); // 037ec
        if (ex) v26 = m2 ? 0x3f800000u : 0x00000000u; // 037f0
        if (ex) v27 = asuint(fadd(asfloat(v27), asfloat(v30))); // 037f8
        if (ex) v31 = v14 >> (0x0000000du & 31u); // 03800
        if (ex) v33 = asuint(float(v34 & 0xffu)); // 03804
        if (ex) v28 = asuint(fadd(asfloat(v28), asfloat(v32))); // 03808
        if (ex) v14 = asuint(float(v14 & 0xffu)); // 0380c
        if (ex) v24 = asuint(fmad(asfloat(v19), asfloat(v29), asfloat(v24))); // 03810
        if (ex) v19 = asuint(fadd(asfloat(v27), asfloat(v26))); // 03814
        if (ex) v25 = asuint(mul_legacy(asfloat(v25), asfloat(v25))); // 03818
        if (ex) v27 = 0x00000001u & v31; // 0381c
        if (ex) v28 = asuint(fadd(asfloat(v28), asfloat(v33))); // 03820
        if (ex) v14 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v14))); // 03824
        if (ex) v23 = asuint(mul_legacy(asfloat(v23), asfloat(v23))); // 0382c
        if (ex) v24 = asuint(fmad(asfloat(v25), asfloat(v30), asfloat(v24))); // 03830
        if (ex) v29 = asuint(rcp_(asfloat(v19))); // 03834
        vcc = ex && (0x00000001u == v27); // 03838
        m2 = ex && (0.0f < asfloat(v28)); // 0383c
        if (ex) v14 = asuint(mul_legacy(asfloat(v14), asfloat(v14))); // 03844
        if (ex) v24 = asuint(fmad(asfloat(v23), asfloat(v26), asfloat(v24))); // 03848
        vcc = vcc || m2; scc = vcc; // 0384c
        m2 = ex && (0.0f == asfloat(v19)); // 03850
        if (ex) v14 = vcc ? 0x00000000u : v14; // 03858
        if (ex) v23 = asuint(mul_legacy(asfloat(v24), asfloat(v29))); // 03860
        if (ex) v14 = m2 ? v14 : v23; // 03864
        if (ex) v19 = asuint(saturate(fadd(asfloat(v14), asfloat(v22)))); // 0386c
        if (ex) v14 = vcc ? v14 : v19; // 03874
        if (ex) v3 = asuint(mul_legacy(asfloat(v14), asfloat(v3))); // 03878
        j_038b0 = true; live = false; // 0387c
    }
    live = live || j_03880; // 03880
    if (live) {
        if (ex) { float4 t = tex(e_0_6e0).Load(int3(int(v19), int(v14), 0)); v14 = asuint(t.x); } // 03884
        if (ex) v14 = asuint(float(v14 & 0xffu)); // 03894
        if (ex) v19 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v14))); // 03898
        if (ex) v22 = asuint(saturate(fmad(asfloat(v19), asfloat(v19), asfloat(v22)))); // 038a0
        if (ex) v3 = asuint(mul_legacy(asfloat(v22), asfloat(v3))); // 038a8
    }
    live = live || j_038b0; // 038b0
    if (live) {
        m36 = ex; // 038b0
        ex = ex && (asfloat(0x38d1b717u) < asfloat(v3)); // 038b4
        j_053ec = j_053ec || (!ex); live = !(!ex); // 038bc
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x60u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 038c0
        { uint2 w = cbv_at(e_1_120, 0x128u); s20 = view_dword(w, 0u); } // 038c8
        if (ex) v14 = v10 >> (0x00000003u & 31u); // 038d0
        { uint2 w = raw_const(e_1_0, sh_1_0, 0x110u); s12 = view_dword(w, 0u); s13 = view_dword(w, 1u); s14 = view_dword(w, 2u); s15 = view_dword(w, 3u); } // 038d4
        if (ex) v19 = 0x00000003u & v10; // 038dc
        if (ex) v20 = asuint(saturate(fadd(fmul(asfloat(v20), -2.0f), 1.0f))); // 038e0
        if (ex) v22 = asuint(mul_legacy(asfloat(v6), asfloat(v2))); // 038e8
        if (ex) v14 = 0x00000001u & v14; // 038ec
        vcc = ex && (0x00000001u == v19); // 038f0
        if (ex) v19 = asuint(mul_legacy(asfloat(v8), asfloat(v2))); // 038f4
        m2 = ex && (0.0f == asfloat(v20)); // 038f8
        m8 = ex && (0x00000001u == v14); // 03900
        if (ex) v14 = asuint(mul_legacy(asfloat(v7), asfloat(v2))); // 03908
        m10 = vcc || m8; scc = m10; // 0390c
        vcc = m10 && m2; scc = vcc; // 03910
        if (ex) v12 = asuint(fmad(asfloat(s19), asfloat(v22), asfloat(v12))); // 03918
        if (ex) v11 = asuint(fmad(asfloat(s19), asfloat(v19), asfloat(v11))); // 0391c
        if (ex) v13 = asuint(fmad(asfloat(s19), asfloat(v14), asfloat(v13))); // 03920
        scc = (s20 != 0x00000000u); // 03924
        m40 = scc ? ex : false; // 03928
        m10 = ex; ex = ex && vcc; scc = ex; // 0392c
        j_03944 = j_03944 || (!ex); live = !(!ex); // 03930
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0xb8u); s15 = view_dword(w, 0u); } // 03934
        if (ex) v14 = s15; // 03940
    }
    live = live || j_03944; // 03944
    if (live) {
        ex = m10 && !ex; scc = ex; // 03944
        j_03960 = j_03960 || (!ex); live = !(!ex); // 03948
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x74u); s15 = view_dword(w, 0u); } // 0394c
        if (ex) v14 = asuint(fmad(asfloat(s15), asfloat(v20), asfloat(s17))); // 03958
    }
    live = live || j_03960; // 03960
    if (live) {
        ex = m10; // 03960
        if (ex) v22 = s16; // 03964
        if (ex) v23 = s18; // 03968
        m10 = ex; ex = ex && vcc; scc = ex; // 0396c
        j_03984 = j_03984 || (!ex); live = !(!ex); // 03970
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x98u); s15 = view_dword(w, 0u); } // 03974
        if (ex) v23 = s15; // 03980
    }
    live = live || j_03984; // 03984
    if (live) {
        ex = m10 && !ex; scc = ex; // 03984
        j_0399c = j_0399c || (!ex); live = !(!ex); // 03988
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x78u); s15 = view_dword(w, 0u); } // 0398c
        if (ex) v23 = asuint(fmad(asfloat(s15), asfloat(v20), asfloat(v23))); // 03998
    }
    live = live || j_0399c; // 0399c
    if (live) {
        ex = m10; // 0399c
        { uint2 w = cbv_at(e_1_120, 0xf0u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 039a0
        m10 = ex; ex = ex && vcc; scc = ex; // 039a8
        j_039b8 = j_039b8 || (!ex); live = !(!ex); // 039ac
    }
    if (live) {
        if (ex) v19 = s18; // 039b4
    }
    live = live || j_039b8; // 039b8
    if (live) {
        ex = m10 && !ex; scc = ex; // 039b8
        j_039cc = j_039cc || (!ex); live = !(!ex); // 039bc
    }
    if (live) {
        if (ex) v19 = asuint(fmad(asfloat(s17), asfloat(v20), asfloat(s16))); // 039c4
    }
    live = live || j_039cc; // 039cc
    if (live) {
        ex = m10; // 039cc
        m10 = ex; ex = ex && vcc; scc = ex; // 039d0
        j_039e8 = j_039e8 || (!ex); live = !(!ex); // 039d4
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0xb4u); s15 = view_dword(w, 0u); } // 039d8
        if (ex) v24 = s15; // 039e4
    }
    live = live || j_039e8; // 039e8
    if (live) {
        ex = m10 && !ex; scc = ex; // 039e8
        j_03a04 = j_03a04 || (!ex); live = !(!ex); // 039ec
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x70u); s15 = view_dword(w, 0u); } // 039f0
        if (ex) v24 = asuint(fmad(asfloat(s15), asfloat(v20), asfloat(v22))); // 039fc
    }
    live = live || j_03a04; // 03a04
    if (live) {
        ex = m10; // 03a04
        m10 = (m2 != true); scc = m10; // 03a08
        { bool t = m10; m10 = ex; ex = ex && t; scc = ex; } // 03a0c
        j_03a6c = j_03a6c || (!ex); live = !(!ex); // 03a10
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x100u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 03a18
        { uint2 w = cbv_at(e_1_120, 0x110u); s15 = view_dword(w, 0u); } // 03a20
        if (ex) v22 = asuint(fsub(asfloat(s17), asfloat(s16))); // 03a2c
        if (ex) v25 = asuint(fsub(asfloat(v2), asfloat(s16))); // 03a34
        if (ex) v26 = asuint(fsub(asfloat(s18), asfloat(v19))); // 03a38
        if (ex) v27 = asuint(fsub(asfloat(s15), asfloat(v23))); // 03a3c
        if (ex) v22 = asuint(rcp_(asfloat(v22))); // 03a40
        if (ex) v22 = asuint(saturate(mul_legacy(asfloat(v25), asfloat(v22)))); // 03a44
        if (ex) v25 = asuint(fadd(fmul(-2.0f, asfloat(v22)), asfloat(0x40400000u))); // 03a4c
        if (ex) v22 = asuint(mul_legacy(asfloat(v22), asfloat(v22))); // 03a54
        if (ex) v22 = asuint(mul_legacy(asfloat(v22), asfloat(v25))); // 03a58
        if (ex) v25 = asuint(fsub(asfloat(s19), asfloat(v24))); // 03a5c
        if (ex) v19 = asuint(fmad(asfloat(v22), asfloat(v26), asfloat(v19))); // 03a60
        if (ex) v24 = asuint(fmad(asfloat(v25), asfloat(v22), asfloat(v24))); // 03a64
        if (ex) v23 = asuint(fmad(asfloat(v27), asfloat(v22), asfloat(v23))); // 03a68
    }
    live = live || j_03a6c; // 03a6c
    if (live) {
        ex = m10; // 03a6c
        if (ex) v22 = 0x3f666666u; // 03a70
        m8 = (m8 != true); scc = m8; // 03a78
        { bool t = m8; m8 = ex; ex = ex && t; scc = ex; } // 03a7c
        j_03a94 = j_03a94 || (!ex); live = !(!ex); // 03a80
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x114u); s10 = view_dword(w, 0u); } // 03a84
        if (ex) v22 = s10; // 03a90
    }
    live = live || j_03a94; // 03a94
    if (live) {
        ex = m8; // 03a94
        if (ex) v10 = v10 >> (0x00000006u & 31u); // 03a98
        if (ex) v10 = 0x00000001u & v10; // 03a9c
        m8 = ex && (0x00000001u == v10); // 03aa0
        m8 = m8 || vcc; scc = m8; // 03aa8
        m16 = ex; ex = ex && m8; scc = ex; // 03ab0
        j_03af4 = j_03af4 || (!ex); live = !(!ex); // 03ab4
    }
    if (live) {
        if (ex) v10 = asuint(mul_legacy(asfloat(v16), asfloat(v8))); // 03ab8
        s8 = 0x3ba3d70au; // 03abc
        if (ex) v15 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v9), asfloat(s8))); // 03ac4
        if (ex) v10 = asuint(fmad(asfloat(v17), asfloat(v7), asfloat(v10))); // 03ad0
        if (ex) v10 = asuint(fmad(asfloat(v18), asfloat(v6), asfloat(v10))); // 03ad4
        if (ex) v10 = asuint(mul_legacy(asfloat(v10), asfloat(v10))); // 03ad8
        if (ex) v10 = asuint(saturate(fmad(fneg(asfloat(v10)), asfloat(v10), 1.0f))); // 03adc
        if (ex) v10 = asuint(mul_legacy(asfloat(v10), asfloat(v15))); // 03ae4
        if (ex) v13 = asuint(fmad(asfloat(v10), asfloat(v17), asfloat(v13))); // 03ae8
        if (ex) v11 = asuint(fmad(asfloat(v10), asfloat(v16), asfloat(v11))); // 03aec
        if (ex) v12 = asuint(fmad(asfloat(v10), asfloat(v18), asfloat(v12))); // 03af0
    }
    live = live || j_03af4; // 03af4
    if (live) {
        ex = m16 && !ex; scc = ex; // 03af4
        j_03b5c = j_03b5c || (!ex); live = !(!ex); // 03af8
    }
    if (live) {
        if (ex) v10 = 0x00000c20u & v15; // 03afc
        m10 = ex && (0x00000005u != v21); // 03b04
        m8 = ex && (0x00000000u == v10); // 03b0c
        m0 = m0 && m8; scc = m0; // 03b14
        m0 = m0 && m10; scc = m0; // 03b18
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 03b1c
        if (ex) v10 = asuint(mul_legacy(asfloat(v16), asfloat(v8))); // 03b20
        s8 = 0x3ba3d70au; // 03b24
        if (ex) v15 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v9), asfloat(s8))); // 03b2c
        if (ex) v10 = asuint(fmad(asfloat(v17), asfloat(v7), asfloat(v10))); // 03b38
        if (ex) v10 = asuint(fmad(asfloat(v18), asfloat(v6), asfloat(v10))); // 03b3c
        if (ex) v10 = asuint(mul_legacy(asfloat(v10), asfloat(v10))); // 03b40
        if (ex) v10 = asuint(saturate(fmad(fneg(asfloat(v10)), asfloat(v10), 1.0f))); // 03b44
        if (ex) v10 = asuint(mul_legacy(asfloat(v10), asfloat(v15))); // 03b4c
        if (ex) v13 = asuint(fmad(asfloat(v10), asfloat(v17), asfloat(v13))); // 03b50
        if (ex) v11 = asuint(fmad(asfloat(v10), asfloat(v16), asfloat(v11))); // 03b54
        if (ex) v12 = asuint(fmad(asfloat(v10), asfloat(v18), asfloat(v12))); // 03b58
    }
    live = live || j_03b5c; // 03b5c
    if (live) {
        ex = m16; // 03b5c
        if (ex) v10 = 0x3ecccccdu; // 03b60
        { uint2 w = cbv_at(e_1_120, 0xfcu); s8 = view_dword(w, 0u); } // 03b68
        if (ex) v15 = vcc ? v10 : 0x40200000u; // 03b70
        if (ex) v10 = asuint(sqrt_(asfloat(v23))); // 03b78
        if (ex) v15 = asuint(vmax(asfloat(v2), asfloat(v15))); // 03b7c
        if (ex) v15 = asuint(mul_legacy(asfloat(v15), asfloat(v24))); // 03b80
        { bool t = m2; m2 = ex; ex = ex && t; scc = ex; } // 03b84
        j_03ba8 = j_03ba8 || (!ex); live = !(!ex); // 03b88
    }
    if (live) {
        if (ex) v16 = 0x3e4ccccdu; // 03b8c
        if (ex) v16 = vcc ? v16 : 0x41000000u; // 03b94
        if (ex) v15 = asuint(vmin(asfloat(v16), asfloat(v15))); // 03b9c
        if (ex) v16 = s8; // 03ba4
    }
    live = live || j_03ba8; // 03ba8
    if (live) {
        ex = m2 && !ex; scc = ex; // 03ba8
        j_03bec = j_03bec || (!ex); live = !(!ex); // 03bac
    }
    if (live) {
        if (ex) v16 = asuint(fmad(asfloat(0x3f266666u), asfloat(v20), 1.0f)); // 03bb0
        s0 = s8 & 0xffffffefu; scc = (s0 != 0u); // 03bc0
        if (ex) v17 = s0; // 03bc8
        m0 = ex && (asfloat(v20) > asfloat(v9)); // 03bcc
        if (ex) v15 = asuint(fmad(asfloat(v15), asfloat(v16), asfloat(0xc1000000u))); // 03bd4
        if (ex) v16 = m0 ? v17 : s8; // 03bdc
        if (ex) v15 = asuint(fmad(asfloat(v15), asfloat(v20), asfloat(0x41000000u))); // 03be4
    }
    live = live || j_03bec; // 03bec
    if (live) {
        ex = m2; // 03bec
        if (ex) v20 = asuint(mul_legacy(asfloat(s13), asfloat(v8))); // 03bf0
        if (ex) v8 = asuint(mul_legacy(asfloat(s12), asfloat(v15))); // 03bf4
        if (ex) v17 = asuint(mul_legacy(asfloat(s13), asfloat(v15))); // 03bf8
        if (ex) v15 = asuint(mul_legacy(asfloat(s14), asfloat(v15))); // 03bfc
        m8 = (vcc != true); scc = m8; // 03c04
        if (ex) v20 = asuint(fmad(asfloat(s12), asfloat(v7), asfloat(v20))); // 03c08
        if (ex) v7 = 0xfffffffdu + v21; // 03c0c
        if (ex) v20 = asuint(fmad(asfloat(s14), asfloat(v6), asfloat(v20))); // 03c10
        m0 = ex && (0x00000001u < v7); // 03c14
        if (ex) v7 = 0x3c4ccccdu; // 03c1c
        m2 = ex && (asfloat(0x80000000u) > asfloat(v20)); // 03c24
        m0 = m0 && m8; scc = m0; // 03c30
        if (ex) v6 = m2 ? 0x3f800000u : 0x00000000u; // 03c34
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 03c3c
        j_03c54 = j_03c54 || (!ex); live = !(!ex); // 03c40
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 0x9cu); s2 = view_dword(w, 0u); } // 03c44
        if (ex) v7 = s2; // 03c50
    }
    live = live || j_03c54; // 03c54
    if (live) {
        ex = m0; // 03c54
        { uint2 w = cbv_at(e_1_120, 0x1f0u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); s10 = view_dword(w, 2u); s11 = view_dword(w, 3u); s12 = view_dword(w, 4u); s13 = view_dword(w, 5u); s14 = view_dword(w, 6u); s15 = view_dword(w, 7u); s16 = view_dword(w, 8u); s17 = view_dword(w, 9u); s18 = view_dword(w, 10u); s19 = view_dword(w, 11u); s20 = view_dword(w, 12u); s21 = view_dword(w, 13u); s22 = view_dword(w, 14u); s23 = view_dword(w, 15u); } // 03c60
        if (ex) v8 = asuint(fsub(asfloat(v13), asfloat(v8))); // 03c68
        if (ex) v17 = asuint(fsub(asfloat(v11), asfloat(v17))); // 03c6c
        if (ex) v15 = asuint(fsub(asfloat(v12), asfloat(v15))); // 03c70
        if (ex) v23 = 0x40c00000u; // 03c74
        if (ex) v23 = vcc ? v23 : 0x42000000u; // 03c7c
        { uint2 w = cbv_at(e_1_100, 0x168u); s52 = view_dword(w, 0u); s53 = view_dword(w, 1u); } // 03c88
        if (ex) v18 = asuint(mul_legacy(asfloat(s11), asfloat(v8))); // 03c90
        if (ex) v20 = asuint(mul_legacy(asfloat(s9), asfloat(v8))); // 03c94
        { uint2 w = cbv_at(e_1_100, 0x178u); s42 = view_dword(w, 0u); s43 = view_dword(w, 1u); } // 03c98
        if (ex) v21 = asuint(mul_legacy(asfloat(s8), asfloat(v8))); // 03ca0
        { uint2 w = cbv_at(e_1_100, 0x188u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); } // 03ca4
        if (ex) v18 = asuint(fmad(asfloat(s15), asfloat(v17), asfloat(v18))); // 03cac
        if (ex) v20 = asuint(fmad(asfloat(s13), asfloat(v17), asfloat(v20))); // 03cb0
        { uint2 w = cbv_at(e_1_100, 0x198u); s0 = view_dword(w, 0u); s1 = view_dword(w, 1u); } // 03cb4
        if (ex) v21 = asuint(fmad(asfloat(s12), asfloat(v17), asfloat(v21))); // 03cbc
        if (ex) v8 = asuint(mul_legacy(asfloat(s10), asfloat(v8))); // 03cc0
        if (ex) v18 = asuint(fmad(asfloat(s19), asfloat(v15), asfloat(v18))); // 03cc4
        if (ex) v20 = asuint(fmad(asfloat(s17), asfloat(v15), asfloat(v20))); // 03cc8
        if (ex) v21 = asuint(fmad(asfloat(s16), asfloat(v15), asfloat(v21))); // 03ccc
        if (ex) v8 = asuint(fmad(asfloat(s14), asfloat(v17), asfloat(v8))); // 03cd0
        if (ex) v18 = asuint(fadd(asfloat(s23), asfloat(v18))); // 03cd4
        if (ex) v24 = asuint(fsub(fneg(asfloat(s21)), asfloat(v20))); // 03cd8
        if (ex) v20 = asuint(rcp_(asfloat(v23))); // 03ce0
        if (ex) v21 = asuint(fadd(asfloat(s20), asfloat(v21))); // 03ce4
        if (ex) v26 = asuint(mul_legacy(asfloat(s53), asfloat(v13))); // 03cec
        if (ex) v13 = asuint(mul_legacy(asfloat(s52), asfloat(v13))); // 03cf0
        if (ex) v28 = asuint(fmul(fadd(asfloat(v24), asfloat(v18)), 0.5f)); // 03cf4
        if (ex) v27 = asuint(rcp_(asfloat(v18))); // 03cfc
        if (ex) v18 = asuint(fmul(fadd(asfloat(v21), asfloat(v18)), 0.5f)); // 03d00
        if (ex) v26 = asuint(fmad(asfloat(s43), asfloat(v11), asfloat(v26))); // 03d08
        if (ex) v8 = asuint(fmad(asfloat(s18), asfloat(v15), asfloat(v8))); // 03d0c
        if (ex) v13 = asuint(fmad(asfloat(s42), asfloat(v11), asfloat(v13))); // 03d10
        if (ex) v26 = asuint(fmad(asfloat(s9), asfloat(v12), asfloat(v26))); // 03d14
        if (ex) v8 = asuint(fadd(asfloat(s22), asfloat(v8))); // 03d18
        if (ex) v13 = asuint(fmad(asfloat(s8), asfloat(v12), asfloat(v13))); // 03d1c
        if (ex) v17 = asuint(fmad(asfloat(v28), asfloat(v27), fneg(asfloat(v5)))); // 03d20
        if (ex) v15 = asuint(fmad(asfloat(v18), asfloat(v27), fneg(asfloat(v4)))); // 03d28
        if (ex) v11 = asuint(fadd(asfloat(s1), asfloat(v26))); // 03d30
        if (ex) v26 = asuint(mul_legacy(asfloat(v8), asfloat(v27))); // 03d34
        if (ex) v13 = asuint(fadd(asfloat(s0), asfloat(v13))); // 03d38
        if (ex) v25 = asuint(mul_legacy(asfloat(v17), asfloat(v20))); // 03d3c
        if (ex) v23 = asuint(mul_legacy(asfloat(v15), asfloat(v20))); // 03d40
        if (ex) v11 = asuint(rcp_(asfloat(v11))); // 03d44
        if (ex) v15 = v16 >> (0x00000002u & 31u); // 03d48
        if (ex) v8 = v16 >> (0x00000009u & 31u); // 03d4c
        if (ex) v12 = asuint(mul_legacy(asfloat(s49), asfloat(v25))); // 03d50
        if (ex) v17 = asuint(mul_legacy(asfloat(s48), asfloat(v23))); // 03d54
        if (ex) v18 = asuint(mul_legacy(asfloat(v18), asfloat(v27))); // 03d58
        if (ex) v15 = 0x00000001u & v15; // 03d5c
        if (ex) v33 = 0x00000001u & v8; // 03d60
        if (ex) v12 = asuint(mul_legacy(asfloat(v12), asfloat(v12))); // 03d64
        if (ex) v8 = 0x3f800000u; // 03d68
        if (ex) v21 = asuint(fmad(asfloat(v11), fneg(asfloat(v13)), asfloat(v26))); // 03d6c
        m0 = ex && (0x00000001u == v15); // 03d78
        if (ex) v24 = asuint(mul_legacy(asfloat(v13), asfloat(v11))); // 03d80
        if (ex) v12 = asuint(fmad(asfloat(v17), asfloat(v17), asfloat(v12))); // 03d84
        if (ex) v17 = m40 ? 0x40000000u : 0x3f800000u; // 03d88
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v20))); // 03d90
        if (ex) v15 = 0xffffffffu; // 03d94
        if (ex) v13 = m0 ? v22 : v10; // 03d98
        if (ex) v29 = asuint(rsq_(asfloat(v12))); // 03da0
        if (ex) v12 = 0x3f933333u; // 03da4
        if (ex) v30 = asuint(mul_legacy(asfloat(v23), asfloat(v17))); // 03dac
        if (ex) v31 = asuint(mul_legacy(asfloat(v25), asfloat(v17))); // 03db0
        if (ex) v32 = asuint(mul_legacy(asfloat(v21), asfloat(v17))); // 03db4
        if (ex) v17 = asuint(mul_legacy(asfloat(v28), asfloat(v27))); // 03db8
        if (ex) v11 = vcc ? v12 : 0x3fa00000u; // 03dbc
        if (ex) v12 = m0 ? v19 : v14; // 03dc4
        m0 = ex; // 03dcc
        if (ex) v24 = asuint(fmad(asfloat(v32), asfloat(v29), asfloat(v24))); // 03dd0
        if (ex) v5 = asuint(fmad(asfloat(v31), asfloat(v29), asfloat(v5))); // 03dd4
        if (ex) v4 = asuint(fmad(asfloat(v30), asfloat(v29), asfloat(v4))); // 03dd8
        ex = ex && (0x00000001u == v33); // 03ddc
        if (ex) v22 = asuint(fsub(asfloat(v26), asfloat(v24))); // 03de0
        if (ex) v15 = asuint(fsub(asfloat(v24), asfloat(v22))); // 03de4
        if (ex) v8 = asuint(vmax(abs(asfloat(v22)), asfloat(v15))); // 03de8
        if (ex) v15 = 0x00000000u; // 03df0
        ex = m0; // 03df4
        if (ex) v22 = asuint(fmad(asfloat(v23), asfloat(v9), asfloat(v4))); // 03e00
        if (ex) v26 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v5))); // 03e08
        if (ex) v27 = 0x00000020u & v16; // 03e10
        if (ex) v19 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v24))); // 03e14
        { uint2 w = cbv_at(e_0_880, 0x218u); s0 = view_dword(w, 0u); } // 03e20
        s1 = 0x00c00000u; // 03e28
        s2 = reversebits(0x00000028u); // 03e30
        s3 = 0x00000000u; // 03e34
        s0 = s0 << (0x00000005u & 31u); scc = (s0 != 0u); // 03e3c
        heap1 = s0; // 03e40
        s0 = 0x000001b6u; // 03e48
        m6 = ex; // 03e4c
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v26)), 0.0f); v22 = asuint(t.x); } // 03e54
        vcc = ex && (0.0f > asfloat(v22)); // 03e64
        if (ex) v26 = 0x7fffffffu & v22; // 03e68
        if (ex) v22 = vcc ? v10 : v13; // 03e70
        ex = ex && (0x00000000u == v27); // 03e74
        j_04980 = j_04980 || (!ex); live = !(!ex); // 03e78
    }
    if (live) {
        m2 = ex; // 03e7c
        ex = ex && (0xffffffffu == v15); // 03e80
        j_03ec8 = j_03ec8 || (!ex); live = !(!ex); // 03e84
    }
    if (live) {
        if (ex) v17 = asuint(fadd(asfloat(s39), 1.0f)); // 03e88
        if (ex) v18 = vcc ? v12 : v14; // 03e90
        m16 = ex; // 03e94
        if (ex) v27 = asuint(fsub(asfloat(v17), asfloat(v26))); // 03e98
        if (ex) v28 = asuint(fsub(asfloat(v17), asfloat(v19))); // 03e9c
        if (ex) v17 = 0x3f800000u; // 03ea0
        if (ex) v18 = asuint(mul_legacy(asfloat(v18), asfloat(v27))); // 03ea4
        ex = ex && (asfloat(v28) < asfloat(v18)); // 03ea8
        m0 = ex && (asfloat(v26) < asfloat(v19)); // 03eac
        if (ex) v17 = m0 ? 0x00000000u : 0xbf800000u; // 03eb4
        if (ex) v17 = asuint(fmad(asfloat(v17), asfloat(v22), 1.0f)); // 03ebc
        ex = m16; // 03ec4
    }
    live = live || j_03ec8; // 03ec8
    if (live) {
        ex = m2 && !ex; scc = ex; // 03ec8
        if (ex) v19 = asuint(fmad(asfloat(v8), asfloat(v20), asfloat(v19))); // 03ecc
        if (ex) v17 = asuint(mul_legacy(asfloat(v8), asfloat(v20))); // 03ed0
        if (ex) v18 = asuint(fsub(asfloat(v19), asfloat(v26))); // 03ed4
        if (ex) v19 = asuint(fsub(1.0f, asfloat(v22))); // 03ed8
        m0 = ex && (abs(asfloat(v18)) < asfloat(v17)); // 03edc
        if (ex) v17 = m0 ? v19 : 0x3f800000u; // 03ee4
        ex = m2; // 03eec
        if (ex) v19 = asuint(fadd(asfloat(v5), asfloat(v25))); // 03ef0
        if (ex) v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 03ef4
        if (ex) v18 = asuint(fadd(asfloat(v4), asfloat(v23))); // 03ef8
        if (ex) v22 = asuint(mul_legacy(asfloat(v23), asfloat(v11))); // 03efc
        s0 = 0x000001b6u; // 03f00
        s1 = 0x00c00000u; // 03f04
        if (ex) v5 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v19))); // 03f0c
        s2 = reversebits(0x00000028u); // 03f14
        if (ex) v4 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v18))); // 03f18
        s3 = 0x00000000u; // 03f20
        if (ex) v23 = asuint(fadd(asfloat(v24), asfloat(v21))); // 03f24
        if (ex) v24 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 03f28
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v4), asfloat(v5)), 0.0f); v5 = asuint(t.x); } // 03f2c
        if (ex) v4 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 03f34
        m2 = ex; // 03f38
        if (ex) v20 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v23))); // 03f3c
        m0 = ex && (0.0f > asfloat(v5)); // 03f48
        if (ex) v21 = 0x7fffffffu & v5; // 03f50
        if (ex) v5 = m0 ? v10 : v13; // 03f58
        ex = ex && (0xffffffffu == v15); // 03f60
        j_03fac = j_03fac || (!ex); live = !(!ex); // 03f64
    }
    if (live) {
        if (ex) v26 = asuint(fadd(asfloat(s39), 1.0f)); // 03f68
        if (ex) v27 = m0 ? v12 : v14; // 03f70
        m16 = ex; // 03f78
        if (ex) v28 = asuint(fsub(asfloat(v26), asfloat(v21))); // 03f7c
        if (ex) v29 = asuint(fsub(asfloat(v26), asfloat(v20))); // 03f80
        if (ex) v26 = 0x3f800000u; // 03f84
        if (ex) v27 = asuint(mul_legacy(asfloat(v27), asfloat(v28))); // 03f88
        ex = ex && (asfloat(v29) < asfloat(v27)); // 03f8c
        m0 = ex && (asfloat(v21) < asfloat(v20)); // 03f90
        if (ex) v20 = m0 ? 0x00000000u : 0xbf800000u; // 03f98
        if (ex) v26 = asuint(fmad(asfloat(v20), asfloat(v5), 1.0f)); // 03fa0
        ex = m16; // 03fa8
    }
    live = live || j_03fac; // 03fac
    if (live) {
        ex = m2 && !ex; scc = ex; // 03fac
        if (ex) v20 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v20))); // 03fb0
        if (ex) v26 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 03fb4
        if (ex) v5 = asuint(fsub(1.0f, asfloat(v5))); // 03fb8
        if (ex) v20 = asuint(fsub(asfloat(v20), asfloat(v21))); // 03fbc
        m0 = ex && (abs(asfloat(v20)) < asfloat(v26)); // 03fc0
        if (ex) v26 = m0 ? v5 : 0x3f800000u; // 03fc8
        ex = m2; // 03fd0
        if (ex) v5 = asuint(fadd(asfloat(v18), asfloat(v22))); // 03fd4
        if (ex) v21 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 03fd8
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v25))); // 03fdc
        if (ex) v22 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 03fe0
        s0 = 0x000001b6u; // 03fe4
        s1 = 0x00c00000u; // 03fe8
        if (ex) v18 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v5))); // 03ff0
        s2 = reversebits(0x00000028u); // 03ff8
        if (ex) v20 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v19))); // 03ffc
        s3 = 0x00000000u; // 04004
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v18), asfloat(v20)), 0.0f); v25 = asuint(t.x); } // 04008
        if (ex) v20 = asuint(fadd(asfloat(v23), asfloat(v24))); // 04014
        if (ex) v23 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 04018
        if (ex) v18 = asuint(mul_legacy(asfloat(v26), asfloat(v17))); // 0401c
        if (ex) v24 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 04020
        m2 = ex; // 04024
        if (ex) v17 = asuint(fmad(asfloat(v23), asfloat(v9), asfloat(v20))); // 04028
        m0 = ex && (0.0f > asfloat(v25)); // 04034
        if (ex) v25 = 0x7fffffffu & v25; // 0403c
        if (ex) v4 = m0 ? v10 : v13; // 04044
        ex = ex && (0xffffffffu == v15); // 0404c
        j_04098 = j_04098 || (!ex); live = !(!ex); // 04050
    }
    if (live) {
        if (ex) v26 = asuint(fadd(asfloat(s39), 1.0f)); // 04054
        if (ex) v27 = m0 ? v12 : v14; // 0405c
        m16 = ex; // 04064
        if (ex) v28 = asuint(fsub(asfloat(v26), asfloat(v25))); // 04068
        if (ex) v26 = asuint(fsub(asfloat(v26), asfloat(v17))); // 0406c
        if (ex) v28 = asuint(mul_legacy(asfloat(v27), asfloat(v28))); // 04070
        if (ex) v27 = 0x3f800000u; // 04074
        ex = ex && (asfloat(v26) < asfloat(v28)); // 04078
        m0 = ex && (asfloat(v25) < asfloat(v17)); // 0407c
        if (ex) v17 = m0 ? 0x00000000u : 0xbf800000u; // 04084
        if (ex) v27 = asuint(fmad(asfloat(v17), asfloat(v4), 1.0f)); // 0408c
        ex = m16; // 04094
    }
    live = live || j_04098; // 04098
    if (live) {
        ex = m2 && !ex; scc = ex; // 04098
        if (ex) v17 = asuint(fmad(asfloat(v8), asfloat(v24), asfloat(v17))); // 0409c
        if (ex) v26 = asuint(mul_legacy(asfloat(v8), asfloat(v24))); // 040a0
        if (ex) v4 = asuint(fsub(1.0f, asfloat(v4))); // 040a4
        if (ex) v17 = asuint(fsub(asfloat(v17), asfloat(v25))); // 040a8
        m0 = ex && (abs(asfloat(v17)) < asfloat(v26)); // 040ac
        if (ex) v27 = m0 ? v4 : 0x3f800000u; // 040b4
        ex = m2; // 040bc
        if (ex) v25 = asuint(fadd(asfloat(v5), asfloat(v21))); // 040c0
        if (ex) v26 = asuint(fadd(asfloat(v19), asfloat(v22))); // 040c4
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 040c8
        if (ex) v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 040cc
        s0 = 0x000001b6u; // 040d0
        s1 = 0x00c00000u; // 040d4
        s2 = reversebits(0x00000028u); // 040dc
        if (ex) v4 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v25))); // 040e0
        if (ex) v5 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v26))); // 040e8
        s3 = 0x00000000u; // 040f0
        if (ex) v17 = asuint(mul_legacy(asfloat(v23), asfloat(v11))); // 040f4
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v4), asfloat(v5)), 0.0f); v19 = asuint(t.x); } // 040f8
        if (ex) v5 = asuint(fadd(asfloat(v20), asfloat(v23))); // 04100
        if (ex) v4 = asuint(mul_legacy(asfloat(v18), asfloat(v27))); // 04104
        if (ex) v18 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 04108
        m2 = ex; // 0410c
        if (ex) v24 = asuint(fmad(asfloat(v17), asfloat(v9), asfloat(v5))); // 04110
        m0 = ex && (0.0f > asfloat(v19)); // 0411c
        if (ex) v20 = 0x7fffffffu & v19; // 04124
        if (ex) v19 = m0 ? v10 : v13; // 0412c
        ex = ex && (0xffffffffu == v15); // 04134
        j_04180 = j_04180 || (!ex); live = !(!ex); // 04138
    }
    if (live) {
        if (ex) v23 = asuint(fadd(asfloat(s39), 1.0f)); // 0413c
        if (ex) v27 = m0 ? v12 : v14; // 04144
        m16 = ex; // 0414c
        if (ex) v28 = asuint(fsub(asfloat(v23), asfloat(v20))); // 04150
        if (ex) v29 = asuint(fsub(asfloat(v23), asfloat(v24))); // 04154
        if (ex) v23 = 0x3f800000u; // 04158
        if (ex) v27 = asuint(mul_legacy(asfloat(v27), asfloat(v28))); // 0415c
        ex = ex && (asfloat(v29) < asfloat(v27)); // 04160
        m0 = ex && (asfloat(v20) < asfloat(v24)); // 04164
        if (ex) v20 = m0 ? 0x00000000u : 0xbf800000u; // 0416c
        if (ex) v23 = asuint(fmad(asfloat(v20), asfloat(v19), 1.0f)); // 04174
        ex = m16; // 0417c
    }
    live = live || j_04180; // 04180
    if (live) {
        ex = m2 && !ex; scc = ex; // 04180
        if (ex) v24 = asuint(fmad(asfloat(v8), asfloat(v18), asfloat(v24))); // 04184
        if (ex) v23 = asuint(mul_legacy(asfloat(v8), asfloat(v18))); // 04188
        if (ex) v19 = asuint(fsub(1.0f, asfloat(v19))); // 0418c
        if (ex) v20 = asuint(fsub(asfloat(v24), asfloat(v20))); // 04190
        m0 = ex && (abs(asfloat(v20)) < asfloat(v23)); // 04194
        if (ex) v23 = m0 ? v19 : 0x3f800000u; // 0419c
        ex = m2; // 041a4
        if (ex) v19 = asuint(fadd(asfloat(v25), asfloat(v21))); // 041a8
        if (ex) v20 = asuint(fadd(asfloat(v26), asfloat(v22))); // 041ac
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 041b0
        if (ex) v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 041b4
        s0 = 0x000001b6u; // 041b8
        s1 = 0x00c00000u; // 041bc
        s2 = reversebits(0x00000028u); // 041c4
        if (ex) v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 041c8
        if (ex) v25 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v20))); // 041d0
        s3 = 0x00000000u; // 041d8
        if (ex) v16 = 0x00000010u & v16; // 041dc
        if (ex) v5 = asuint(fadd(asfloat(v5), asfloat(v17))); // 041e0
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v23))); // 041e4
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v24), asfloat(v25)), 0.0f); v25 = asuint(t.x); } // 041e8
        m0 = ex && (0x00000000u == v16); // 041f4
        if (ex) v16 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 041fc
        if (ex) v17 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 04200
        m2 = ex && (0.0f > asfloat(v25)); // 04208
        if (ex) v25 = 0x7fffffffu & v25; // 04210
        m16 = m0 || m2; scc = m16; // 04218
        if (ex) v24 = m16 ? 0x3f800000u : 0x00000000u; // 0421c
        m16 = ex; // 04224
        if (ex) v26 = asuint(mul_legacy(asfloat(v24), asfloat(v13))); // 04228
        if (ex) v24 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 0422c
        if (ex) v18 = m2 ? v10 : v26; // 04234
        ex = ex && (0xffffffffu == v15); // 0423c
        j_04288 = j_04288 || (!ex); live = !(!ex); // 04240
    }
    if (live) {
        if (ex) v23 = asuint(fadd(asfloat(s39), 1.0f)); // 04244
        if (ex) v26 = m2 ? v12 : v14; // 0424c
        m18 = ex; // 04254
        if (ex) v27 = asuint(fsub(asfloat(v23), asfloat(v25))); // 04258
        if (ex) v28 = asuint(fsub(asfloat(v23), asfloat(v24))); // 0425c
        if (ex) v23 = 0x3f800000u; // 04260
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 04264
        ex = ex && (asfloat(v28) < asfloat(v26)); // 04268
        m2 = ex && (asfloat(v25) < asfloat(v24)); // 0426c
        if (ex) v23 = m2 ? 0x00000000u : 0xbf800000u; // 04274
        if (ex) v23 = asuint(fmad(asfloat(v18), asfloat(v23), 1.0f)); // 0427c
        ex = m18; // 04284
    }
    live = live || j_04288; // 04288
    if (live) {
        ex = m16 && !ex; scc = ex; // 04288
        if (ex) v24 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v24))); // 0428c
        if (ex) v23 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 04290
        if (ex) v18 = asuint(fsub(1.0f, asfloat(v18))); // 04294
        if (ex) v24 = asuint(fsub(asfloat(v24), asfloat(v25))); // 04298
        m2 = ex && (abs(asfloat(v24)) < asfloat(v23)); // 0429c
        if (ex) v23 = m2 ? v18 : 0x3f800000u; // 042a4
        ex = m16; // 042ac
        if (ex) v18 = asuint(fadd(asfloat(v19), asfloat(v21))); // 042b0
        if (ex) v19 = asuint(fadd(asfloat(v20), asfloat(v22))); // 042b4
        if (ex) v20 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 042b8
        if (ex) v21 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 042bc
        s16 = 0x000001b6u; // 042c0
        s17 = 0x00c00000u; // 042c4
        s18 = reversebits(0x00000028u); // 042cc
        if (ex) v22 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 042d0
        if (ex) v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 042d8
        s19 = 0x00000000u; // 042e0
        if (ex) v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 042e4
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 042e8
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v23))); // 042ec
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v24)), 0.0f); v22 = asuint(t.x); } // 042f0
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 042fc
        if (ex) v25 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 04300
        m2 = ex && (0.0f > asfloat(v22)); // 0430c
        m16 = m0 || m2; scc = m16; // 04314
        if (ex) v24 = m16 ? 0x3f800000u : 0x00000000u; // 04318
        m16 = ex; // 04320
        if (ex) v26 = asuint(mul_legacy(asfloat(v24), asfloat(v13))); // 04324
        if (ex) v24 = 0x7fffffffu & v22; // 04328
        if (ex) v23 = m2 ? v10 : v26; // 04330
        ex = ex && (0xffffffffu == v15); // 04338
        j_04384 = j_04384 || (!ex); live = !(!ex); // 0433c
    }
    if (live) {
        if (ex) v22 = asuint(fadd(asfloat(s39), 1.0f)); // 04340
        if (ex) v26 = m2 ? v12 : v14; // 04348
        m18 = ex; // 04350
        if (ex) v27 = asuint(fsub(asfloat(v22), asfloat(v24))); // 04354
        if (ex) v28 = asuint(fsub(asfloat(v22), asfloat(v25))); // 04358
        if (ex) v22 = 0x3f800000u; // 0435c
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 04360
        ex = ex && (asfloat(v28) < asfloat(v26)); // 04364
        m2 = ex && (asfloat(v24) < asfloat(v25)); // 04368
        if (ex) v22 = m2 ? 0x00000000u : 0xbf800000u; // 04370
        if (ex) v22 = asuint(fmad(asfloat(v23), asfloat(v22), 1.0f)); // 04378
        ex = m18; // 04380
    }
    live = live || j_04384; // 04384
    if (live) {
        ex = m16 && !ex; scc = ex; // 04384
        if (ex) v25 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v25))); // 04388
        if (ex) v22 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 0438c
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 04390
        if (ex) v24 = asuint(fsub(asfloat(v25), asfloat(v24))); // 04394
        m2 = ex && (abs(asfloat(v24)) < asfloat(v22)); // 04398
        if (ex) v22 = m2 ? v23 : 0x3f800000u; // 043a0
        ex = m16; // 043a8
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 043ac
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 043b0
        if (ex) v20 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 043b4
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 043b8
        s16 = 0x000001b6u; // 043bc
        s17 = 0x00c00000u; // 043c0
        s18 = reversebits(0x00000028u); // 043c8
        if (ex) v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 043cc
        if (ex) v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 043d4
        s19 = 0x00000000u; // 043dc
        if (ex) v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 043e0
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 043e4
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v22))); // 043e8
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 043ec
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 043f8
        m2 = ex && (0.0f > asfloat(v23)); // 04400
        if (ex) v25 = 0x7fffffffu & v23; // 04408
        m16 = m0 || m2; scc = m16; // 04410
        if (ex) v24 = m16 ? 0x3f800000u : 0x00000000u; // 04414
        m16 = ex; // 0441c
        if (ex) v26 = asuint(mul_legacy(asfloat(v24), asfloat(v13))); // 04420
        if (ex) v24 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 04424
        if (ex) v23 = m2 ? v10 : v26; // 0442c
        ex = ex && (0xffffffffu == v15); // 04434
        j_04480 = j_04480 || (!ex); live = !(!ex); // 04438
    }
    if (live) {
        if (ex) v22 = asuint(fadd(asfloat(s39), 1.0f)); // 0443c
        if (ex) v26 = m2 ? v12 : v14; // 04444
        m18 = ex; // 0444c
        if (ex) v27 = asuint(fsub(asfloat(v22), asfloat(v25))); // 04450
        if (ex) v28 = asuint(fsub(asfloat(v22), asfloat(v24))); // 04454
        if (ex) v22 = 0x3f800000u; // 04458
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 0445c
        ex = ex && (asfloat(v28) < asfloat(v26)); // 04460
        m2 = ex && (asfloat(v25) < asfloat(v24)); // 04464
        if (ex) v22 = m2 ? 0x00000000u : 0xbf800000u; // 0446c
        if (ex) v22 = asuint(fmad(asfloat(v23), asfloat(v22), 1.0f)); // 04474
        ex = m18; // 0447c
    }
    live = live || j_04480; // 04480
    if (live) {
        ex = m16 && !ex; scc = ex; // 04480
        if (ex) v24 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v24))); // 04484
        if (ex) v22 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 04488
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 0448c
        if (ex) v24 = asuint(fsub(asfloat(v24), asfloat(v25))); // 04490
        m2 = ex && (abs(asfloat(v24)) < asfloat(v22)); // 04494
        if (ex) v22 = m2 ? v23 : 0x3f800000u; // 0449c
        ex = m16; // 044a4
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 044a8
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 044ac
        if (ex) v20 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 044b0
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 044b4
        s16 = 0x000001b6u; // 044b8
        s17 = 0x00c00000u; // 044bc
        s18 = reversebits(0x00000028u); // 044c4
        if (ex) v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 044c8
        if (ex) v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 044d0
        s19 = 0x00000000u; // 044d8
        if (ex) v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 044dc
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 044e0
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v22))); // 044e4
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 044e8
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 044f4
        if (ex) v25 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 044f8
        m2 = ex && (0.0f > asfloat(v23)); // 04504
        m16 = m0 || m2; scc = m16; // 0450c
        if (ex) v24 = m16 ? 0x3f800000u : 0x00000000u; // 04510
        m16 = ex; // 04518
        if (ex) v26 = asuint(mul_legacy(asfloat(v24), asfloat(v13))); // 0451c
        if (ex) v24 = 0x7fffffffu & v23; // 04520
        if (ex) v23 = m2 ? v10 : v26; // 04528
        ex = ex && (0xffffffffu == v15); // 04530
        j_0457c = j_0457c || (!ex); live = !(!ex); // 04534
    }
    if (live) {
        if (ex) v22 = asuint(fadd(asfloat(s39), 1.0f)); // 04538
        if (ex) v26 = m2 ? v12 : v14; // 04540
        m18 = ex; // 04548
        if (ex) v27 = asuint(fsub(asfloat(v22), asfloat(v24))); // 0454c
        if (ex) v28 = asuint(fsub(asfloat(v22), asfloat(v25))); // 04550
        if (ex) v22 = 0x3f800000u; // 04554
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 04558
        ex = ex && (asfloat(v28) < asfloat(v26)); // 0455c
        m2 = ex && (asfloat(v24) < asfloat(v25)); // 04560
        if (ex) v22 = m2 ? 0x00000000u : 0xbf800000u; // 04568
        if (ex) v22 = asuint(fmad(asfloat(v23), asfloat(v22), 1.0f)); // 04570
        ex = m18; // 04578
    }
    live = live || j_0457c; // 0457c
    if (live) {
        ex = m16 && !ex; scc = ex; // 0457c
        if (ex) v25 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v25))); // 04580
        if (ex) v22 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 04584
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 04588
        if (ex) v24 = asuint(fsub(asfloat(v25), asfloat(v24))); // 0458c
        m2 = ex && (abs(asfloat(v24)) < asfloat(v22)); // 04590
        if (ex) v22 = m2 ? v23 : 0x3f800000u; // 04598
        ex = m16; // 045a0
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 045a4
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 045a8
        if (ex) v20 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 045ac
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 045b0
        s16 = 0x000001b6u; // 045b4
        s17 = 0x00c00000u; // 045b8
        s18 = reversebits(0x00000028u); // 045c0
        if (ex) v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 045c4
        if (ex) v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 045cc
        s19 = 0x00000000u; // 045d4
        if (ex) v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 045d8
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 045dc
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v22))); // 045e0
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v24 = asuint(t.x); } // 045e4
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 045f0
        m2 = ex && (0.0f > asfloat(v24)); // 045f8
        if (ex) v25 = 0x7fffffffu & v24; // 04600
        m16 = m0 || m2; scc = m16; // 04608
        if (ex) v23 = m16 ? 0x3f800000u : 0x00000000u; // 0460c
        m16 = ex; // 04614
        if (ex) v26 = asuint(mul_legacy(asfloat(v23), asfloat(v13))); // 04618
        if (ex) v23 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 0461c
        if (ex) v22 = m2 ? v10 : v26; // 04624
        ex = ex && (0xffffffffu == v15); // 0462c
        j_04678 = j_04678 || (!ex); live = !(!ex); // 04630
    }
    if (live) {
        if (ex) v24 = asuint(fadd(asfloat(s39), 1.0f)); // 04634
        if (ex) v26 = m2 ? v12 : v14; // 0463c
        m18 = ex; // 04644
        if (ex) v27 = asuint(fsub(asfloat(v24), asfloat(v25))); // 04648
        if (ex) v28 = asuint(fsub(asfloat(v24), asfloat(v23))); // 0464c
        if (ex) v24 = 0x3f800000u; // 04650
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 04654
        ex = ex && (asfloat(v28) < asfloat(v26)); // 04658
        m2 = ex && (asfloat(v25) < asfloat(v23)); // 0465c
        if (ex) v23 = m2 ? 0x00000000u : 0xbf800000u; // 04664
        if (ex) v24 = asuint(fmad(asfloat(v22), asfloat(v23), 1.0f)); // 0466c
        ex = m18; // 04674
    }
    live = live || j_04678; // 04678
    if (live) {
        ex = m16 && !ex; scc = ex; // 04678
        if (ex) v23 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v23))); // 0467c
        if (ex) v24 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 04680
        if (ex) v22 = asuint(fsub(1.0f, asfloat(v22))); // 04684
        if (ex) v23 = asuint(fsub(asfloat(v23), asfloat(v25))); // 04688
        m2 = ex && (abs(asfloat(v23)) < asfloat(v24)); // 0468c
        if (ex) v24 = m2 ? v22 : 0x3f800000u; // 04694
        ex = m16; // 0469c
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 046a0
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 046a4
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 046a8
        if (ex) v22 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 046ac
        s16 = 0x000001b6u; // 046b0
        s17 = 0x00c00000u; // 046b4
        if (ex) v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 046bc
        s18 = reversebits(0x00000028u); // 046c4
        if (ex) v20 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v18))); // 046c8
        s19 = 0x00000000u; // 046d0
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v24))); // 046d4
        if (ex) v24 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 046d8
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v20), asfloat(v23)), 0.0f); v25 = asuint(t.x); } // 046dc
        if (ex) v20 = asuint(fadd(asfloat(v5), asfloat(v16))); // 046e8
        if (ex) v23 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 046ec
        if (ex) v16 = asuint(fmad(asfloat(v23), asfloat(v9), asfloat(v20))); // 046f0
        m2 = ex && (0.0f > asfloat(v25)); // 046fc
        if (ex) v17 = 0x7fffffffu & v25; // 04704
        m16 = m0 || m2; scc = m16; // 0470c
        if (ex) v26 = m16 ? 0x3f800000u : 0x00000000u; // 04710
        m16 = ex; // 04718
        if (ex) v5 = asuint(mul_legacy(asfloat(v26), asfloat(v13))); // 0471c
        if (ex) v5 = m2 ? v10 : v5; // 04720
        ex = ex && (0xffffffffu == v15); // 04728
        j_04774 = j_04774 || (!ex); live = !(!ex); // 0472c
    }
    if (live) {
        if (ex) v25 = asuint(fadd(asfloat(s39), 1.0f)); // 04730
        if (ex) v26 = m2 ? v12 : v14; // 04738
        m18 = ex; // 04740
        if (ex) v27 = asuint(fsub(asfloat(v25), asfloat(v17))); // 04744
        if (ex) v28 = asuint(fsub(asfloat(v25), asfloat(v16))); // 04748
        if (ex) v25 = 0x3f800000u; // 0474c
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 04750
        ex = ex && (asfloat(v28) < asfloat(v26)); // 04754
        m2 = ex && (asfloat(v17) < asfloat(v16)); // 04758
        if (ex) v16 = m2 ? 0x00000000u : 0xbf800000u; // 04760
        if (ex) v25 = asuint(fmad(asfloat(v5), asfloat(v16), 1.0f)); // 04768
        ex = m18; // 04770
    }
    live = live || j_04774; // 04774
    if (live) {
        ex = m16 && !ex; scc = ex; // 04774
        if (ex) v16 = asuint(fmad(asfloat(v8), asfloat(v24), asfloat(v16))); // 04778
        if (ex) v25 = asuint(mul_legacy(asfloat(v8), asfloat(v24))); // 0477c
        if (ex) v5 = asuint(fsub(1.0f, asfloat(v5))); // 04780
        if (ex) v16 = asuint(fsub(asfloat(v16), asfloat(v17))); // 04784
        m2 = ex && (abs(asfloat(v16)) < asfloat(v25)); // 04788
        if (ex) v25 = m2 ? v5 : 0x3f800000u; // 04790
        ex = m16; // 04798
        if (ex) v16 = asuint(fadd(asfloat(v18), asfloat(v22))); // 0479c
        if (ex) v5 = asuint(fadd(asfloat(v19), asfloat(v21))); // 047a0
        if (ex) v18 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 047a4
        if (ex) v17 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 047a8
        s16 = 0x000001b6u; // 047ac
        s17 = 0x00c00000u; // 047b0
        s18 = reversebits(0x00000028u); // 047b8
        if (ex) v21 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(v16))); // 047bc
        if (ex) v22 = asuint(fmad(asfloat(v17), asfloat(v9), asfloat(v5))); // 047c4
        s19 = 0x00000000u; // 047cc
        if (ex) v20 = asuint(fadd(asfloat(v20), asfloat(v23))); // 047d0
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v21), asfloat(v22)), 0.0f); v22 = asuint(t.x); } // 047d4
        if (ex) v21 = asuint(mul_legacy(asfloat(v23), asfloat(v11))); // 047dc
        m2 = ex && (0.0f > asfloat(v22)); // 047e4
        if (ex) v23 = 0x7fffffffu & v22; // 047ec
        m16 = m0 || m2; scc = m16; // 047f4
        if (ex) v19 = m16 ? 0x3f800000u : 0x00000000u; // 047f8
        m16 = ex; // 04800
        if (ex) v26 = asuint(mul_legacy(asfloat(v19), asfloat(v13))); // 04804
        if (ex) v19 = asuint(mul_legacy(asfloat(v4), asfloat(v25))); // 04808
        if (ex) v4 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 0480c
        if (ex) v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v20))); // 04810
        if (ex) v22 = m2 ? v10 : v26; // 04818
        ex = ex && (0xffffffffu == v15); // 04820
        j_0486c = j_0486c || (!ex); live = !(!ex); // 04824
    }
    if (live) {
        if (ex) v25 = asuint(fadd(asfloat(s39), 1.0f)); // 04828
        if (ex) v26 = m2 ? v12 : v14; // 04830
        m18 = ex; // 04838
        if (ex) v27 = asuint(fsub(asfloat(v25), asfloat(v23))); // 0483c
        if (ex) v28 = asuint(fsub(asfloat(v25), asfloat(v24))); // 04840
        if (ex) v25 = 0x3f800000u; // 04844
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 04848
        ex = ex && (asfloat(v28) < asfloat(v26)); // 0484c
        m2 = ex && (asfloat(v23) < asfloat(v24)); // 04850
        if (ex) v23 = m2 ? 0x00000000u : 0xbf800000u; // 04858
        if (ex) v25 = asuint(fmad(asfloat(v22), asfloat(v23), 1.0f)); // 04860
        ex = m18; // 04868
    }
    live = live || j_0486c; // 0486c
    if (live) {
        ex = m16 && !ex; scc = ex; // 0486c
        if (ex) v24 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v24))); // 04870
        if (ex) v25 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 04874
        if (ex) v22 = asuint(fsub(1.0f, asfloat(v22))); // 04878
        if (ex) v23 = asuint(fsub(asfloat(v24), asfloat(v23))); // 0487c
        m2 = ex && (abs(asfloat(v23)) < asfloat(v25)); // 04880
        if (ex) v25 = m2 ? v22 : 0x3f800000u; // 04888
        ex = m16; // 04890
        if (ex) v23 = asuint(mul_legacy(asfloat(v11), asfloat(v9))); // 04894
        s16 = 0x000001b6u; // 04898
        s17 = 0x00c00000u; // 0489c
        s18 = reversebits(0x00000028u); // 048a4
        s19 = 0x00000000u; // 048a8
        if (ex) v17 = asuint(fmad(asfloat(v23), asfloat(v17), asfloat(v17))); // 048ac
        if (ex) v18 = asuint(fmad(asfloat(v23), asfloat(v18), asfloat(v18))); // 048b0
        if (ex) v21 = asuint(fmad(asfloat(v23), asfloat(v21), asfloat(v21))); // 048b4
        if (ex) v19 = asuint(mul_legacy(asfloat(v19), asfloat(v25))); // 048b8
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v5))); // 048bc
        if (ex) v16 = asuint(fadd(asfloat(v18), asfloat(v16))); // 048c0
        if (ex) v5 = asuint(fadd(asfloat(v21), asfloat(v20))); // 048c4
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v16), asfloat(v17)), 0.0f); v9 = asuint(t.x); } // 048c8
        m16 = ex; // 048d4
        m2 = ex && (0.0f > asfloat(v9)); // 048dc
        if (ex) v16 = 0x7fffffffu & v9; // 048e4
        m0 = m0 || m2; scc = m0; // 048ec
        if (ex) v23 = m0 ? 0x3f800000u : 0x00000000u; // 048f0
        if (ex) v9 = asuint(mul_legacy(asfloat(v23), asfloat(v13))); // 048f8
        if (ex) v9 = m2 ? v10 : v9; // 048fc
        ex = ex && (0xffffffffu == v15); // 04904
        j_04950 = j_04950 || (!ex); live = !(!ex); // 04908
    }
    if (live) {
        if (ex) v15 = asuint(fadd(asfloat(s39), 1.0f)); // 0490c
        if (ex) v10 = m2 ? v12 : v14; // 04914
        if (ex) v4 = 0x3f800000u; // 0491c
        m2 = ex; // 04920
        if (ex) v12 = asuint(fsub(asfloat(v15), asfloat(v16))); // 04924
        if (ex) v13 = asuint(fsub(asfloat(v15), asfloat(v5))); // 04928
        if (ex) v10 = asuint(mul_legacy(asfloat(v10), asfloat(v12))); // 0492c
        ex = ex && (asfloat(v13) < asfloat(v10)); // 04930
        m0 = ex && (asfloat(v16) < asfloat(v5)); // 04934
        if (ex) v4 = m0 ? 0x00000000u : 0xbf800000u; // 0493c
        if (ex) v4 = asuint(fmad(asfloat(v9), asfloat(v4), 1.0f)); // 04944
        ex = m2; // 0494c
    }
    live = live || j_04950; // 04950
    if (live) {
        ex = m16 && !ex; scc = ex; // 04950
        if (ex) v11 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 04954
        if (ex) v5 = asuint(fmad(asfloat(v8), asfloat(v11), asfloat(v5))); // 04958
        if (ex) v4 = asuint(mul_legacy(asfloat(v8), asfloat(v11))); // 0495c
        if (ex) v8 = asuint(fsub(1.0f, asfloat(v9))); // 04960
        if (ex) v5 = asuint(fsub(asfloat(v5), asfloat(v16))); // 04964
        m0 = ex && (abs(asfloat(v5)) < asfloat(v4)); // 04968
        if (ex) v4 = m0 ? v8 : 0x3f800000u; // 04970
        ex = m16; // 04978
        if (ex) v4 = asuint(mul_legacy(asfloat(v19), asfloat(v4))); // 0497c
    }
    live = live || j_04980; // 04980
    if (live) {
        ex = m6 && !ex; scc = ex; // 04980
        j_053c4 = j_053c4 || (!ex); live = !(!ex); // 04984
    }
    if (live) {
        m0 = ex; // 04988
        ex = ex && (0xffffffffu == v15); // 0498c
        j_049d0 = j_049d0 || (!ex); live = !(!ex); // 04990
    }
    if (live) {
        if (ex) v16 = asuint(fadd(asfloat(s39), 1.0f)); // 04994
        if (ex) v27 = vcc ? v12 : v14; // 0499c
        m2 = ex; // 049a0
        if (ex) v28 = asuint(fsub(asfloat(v16), asfloat(v26))); // 049a4
        if (ex) v29 = asuint(fsub(asfloat(v16), asfloat(v19))); // 049a8
        if (ex) v16 = 0x3f800000u; // 049ac
        if (ex) v27 = asuint(mul_legacy(asfloat(v27), asfloat(v28))); // 049b0
        ex = ex && (asfloat(v29) < asfloat(v27)); // 049b4
        vcc = ex && (asfloat(v26) < asfloat(v19)); // 049b8
        if (ex) v16 = vcc ? 0x00000000u : 0xbf800000u; // 049bc
        if (ex) v16 = asuint(fmad(asfloat(v16), asfloat(v22), 1.0f)); // 049c4
        ex = m2; // 049cc
    }
    live = live || j_049d0; // 049d0
    if (live) {
        ex = m0 && !ex; scc = ex; // 049d0
        if (ex) v19 = asuint(fmad(asfloat(v8), asfloat(v20), asfloat(v19))); // 049d4
        if (ex) v16 = asuint(mul_legacy(asfloat(v8), asfloat(v20))); // 049d8
        if (ex) v22 = asuint(fsub(1.0f, asfloat(v22))); // 049dc
        if (ex) v19 = asuint(fsub(asfloat(v19), asfloat(v26))); // 049e0
        vcc = ex && (abs(asfloat(v19)) < asfloat(v16)); // 049e4
        if (ex) v16 = vcc ? v22 : 0x3f800000u; // 049ec
        ex = m0; // 049f0
        if (ex) v22 = asuint(fadd(asfloat(v5), asfloat(v25))); // 049f4
        if (ex) v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 049f8
        if (ex) v19 = asuint(fadd(asfloat(v4), asfloat(v23))); // 049fc
        if (ex) v26 = asuint(mul_legacy(asfloat(v23), asfloat(v11))); // 04a00
        s0 = 0x000001b6u; // 04a04
        s1 = 0x00c00000u; // 04a08
        if (ex) v5 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v22))); // 04a10
        s2 = reversebits(0x00000028u); // 04a18
        if (ex) v4 = asuint(fmad(asfloat(v26), asfloat(v9), asfloat(v19))); // 04a1c
        s3 = 0x00000000u; // 04a24
        if (ex) v23 = asuint(fadd(asfloat(v24), asfloat(v21))); // 04a28
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 04a2c
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v4), asfloat(v5)), 0.0f); v5 = asuint(t.x); } // 04a30
        if (ex) v4 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 04a38
        m0 = ex; // 04a3c
        if (ex) v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v23))); // 04a40
        vcc = ex && (0.0f > asfloat(v5)); // 04a4c
        if (ex) v20 = 0x7fffffffu & v5; // 04a50
        if (ex) v5 = vcc ? v10 : v13; // 04a58
        ex = ex && (0xffffffffu == v15); // 04a5c
        j_04aa0 = j_04aa0 || (!ex); live = !(!ex); // 04a60
    }
    if (live) {
        if (ex) v27 = asuint(fadd(asfloat(s39), 1.0f)); // 04a64
        if (ex) v28 = vcc ? v12 : v14; // 04a6c
        m2 = ex; // 04a70
        if (ex) v29 = asuint(fsub(asfloat(v27), asfloat(v20))); // 04a74
        if (ex) v30 = asuint(fsub(asfloat(v27), asfloat(v24))); // 04a78
        if (ex) v27 = 0x3f800000u; // 04a7c
        if (ex) v28 = asuint(mul_legacy(asfloat(v28), asfloat(v29))); // 04a80
        ex = ex && (asfloat(v30) < asfloat(v28)); // 04a84
        vcc = ex && (asfloat(v20) < asfloat(v24)); // 04a88
        if (ex) v20 = vcc ? 0x00000000u : 0xbf800000u; // 04a8c
        if (ex) v27 = asuint(fmad(asfloat(v20), asfloat(v5), 1.0f)); // 04a94
        ex = m2; // 04a9c
    }
    live = live || j_04aa0; // 04aa0
    if (live) {
        ex = m0 && !ex; scc = ex; // 04aa0
        if (ex) v24 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v24))); // 04aa4
        if (ex) v27 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 04aa8
        if (ex) v5 = asuint(fsub(1.0f, asfloat(v5))); // 04aac
        if (ex) v20 = asuint(fsub(asfloat(v24), asfloat(v20))); // 04ab0
        vcc = ex && (abs(asfloat(v20)) < asfloat(v27)); // 04ab4
        if (ex) v27 = vcc ? v5 : 0x3f800000u; // 04abc
        ex = m0; // 04ac0
        if (ex) v5 = asuint(fadd(asfloat(v19), asfloat(v26))); // 04ac4
        if (ex) v24 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 04ac8
        if (ex) v19 = asuint(fadd(asfloat(v22), asfloat(v25))); // 04acc
        if (ex) v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 04ad0
        s0 = 0x000001b6u; // 04ad4
        s1 = 0x00c00000u; // 04ad8
        if (ex) v20 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v5))); // 04ae0
        s2 = reversebits(0x00000028u); // 04ae8
        if (ex) v22 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v19))); // 04aec
        s3 = 0x00000000u; // 04af4
        if (ex) v26 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 04af8
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 04afc
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v20), asfloat(v22)), 0.0f); v28 = asuint(t.x); } // 04b00
        if (ex) v20 = asuint(fadd(asfloat(v23), asfloat(v21))); // 04b0c
        if (ex) v21 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 04b10
        m0 = ex; // 04b14
        if (ex) v22 = asuint(fmad(asfloat(v26), asfloat(v9), asfloat(v20))); // 04b18
        vcc = ex && (0.0f > asfloat(v28)); // 04b24
        if (ex) v23 = 0x7fffffffu & v28; // 04b28
        if (ex) v16 = vcc ? v10 : v13; // 04b30
        ex = ex && (0xffffffffu == v15); // 04b34
        j_04b78 = j_04b78 || (!ex); live = !(!ex); // 04b38
    }
    if (live) {
        if (ex) v27 = asuint(fadd(asfloat(s39), 1.0f)); // 04b3c
        if (ex) v28 = vcc ? v12 : v14; // 04b44
        m2 = ex; // 04b48
        if (ex) v29 = asuint(fsub(asfloat(v27), asfloat(v23))); // 04b4c
        if (ex) v30 = asuint(fsub(asfloat(v27), asfloat(v22))); // 04b50
        if (ex) v27 = 0x3f800000u; // 04b54
        if (ex) v28 = asuint(mul_legacy(asfloat(v28), asfloat(v29))); // 04b58
        ex = ex && (asfloat(v30) < asfloat(v28)); // 04b5c
        vcc = ex && (asfloat(v23) < asfloat(v22)); // 04b60
        if (ex) v22 = vcc ? 0x00000000u : 0xbf800000u; // 04b64
        if (ex) v27 = asuint(fmad(asfloat(v22), asfloat(v16), 1.0f)); // 04b6c
        ex = m2; // 04b74
    }
    live = live || j_04b78; // 04b78
    if (live) {
        ex = m0 && !ex; scc = ex; // 04b78
        if (ex) v22 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v22))); // 04b7c
        if (ex) v27 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 04b80
        if (ex) v16 = asuint(fsub(1.0f, asfloat(v16))); // 04b84
        if (ex) v22 = asuint(fsub(asfloat(v22), asfloat(v23))); // 04b88
        vcc = ex && (abs(asfloat(v22)) < asfloat(v27)); // 04b8c
        if (ex) v27 = vcc ? v16 : 0x3f800000u; // 04b94
        ex = m0; // 04b98
        if (ex) v22 = asuint(fadd(asfloat(v5), asfloat(v24))); // 04b9c
        if (ex) v23 = asuint(fadd(asfloat(v19), asfloat(v25))); // 04ba0
        if (ex) v5 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 04ba4
        if (ex) v16 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 04ba8
        s0 = 0x000001b6u; // 04bac
        s1 = 0x00c00000u; // 04bb0
        s2 = reversebits(0x00000028u); // 04bb8
        if (ex) v19 = asuint(fmad(asfloat(v5), asfloat(v9), asfloat(v22))); // 04bbc
        if (ex) v24 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v23))); // 04bc4
        s3 = 0x00000000u; // 04bcc
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v19), asfloat(v24)), 0.0f); v25 = asuint(t.x); } // 04bd0
        if (ex) v19 = asuint(fadd(asfloat(v20), asfloat(v26))); // 04bdc
        if (ex) v20 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 04be0
        if (ex) v24 = asuint(mul_legacy(asfloat(v21), asfloat(v27))); // 04be4
        if (ex) v21 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 04be8
        m0 = ex; // 04bec
        if (ex) v4 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v19))); // 04bf0
        vcc = ex && (0.0f > asfloat(v25)); // 04bfc
        if (ex) v26 = 0x7fffffffu & v25; // 04c00
        if (ex) v25 = vcc ? v10 : v13; // 04c08
        ex = ex && (0xffffffffu == v15); // 04c0c
        j_04c50 = j_04c50 || (!ex); live = !(!ex); // 04c10
    }
    if (live) {
        if (ex) v27 = asuint(fadd(asfloat(s39), 1.0f)); // 04c14
        if (ex) v28 = vcc ? v12 : v14; // 04c1c
        m2 = ex; // 04c20
        if (ex) v29 = asuint(fsub(asfloat(v27), asfloat(v26))); // 04c24
        if (ex) v30 = asuint(fsub(asfloat(v27), asfloat(v4))); // 04c28
        if (ex) v27 = 0x3f800000u; // 04c2c
        if (ex) v28 = asuint(mul_legacy(asfloat(v28), asfloat(v29))); // 04c30
        ex = ex && (asfloat(v30) < asfloat(v28)); // 04c34
        vcc = ex && (asfloat(v26) < asfloat(v4)); // 04c38
        if (ex) v4 = vcc ? 0x00000000u : 0xbf800000u; // 04c3c
        if (ex) v27 = asuint(fmad(asfloat(v4), asfloat(v25), 1.0f)); // 04c44
        ex = m2; // 04c4c
    }
    live = live || j_04c50; // 04c50
    if (live) {
        ex = m0 && !ex; scc = ex; // 04c50
        if (ex) v4 = asuint(fmad(asfloat(v8), asfloat(v21), asfloat(v4))); // 04c54
        if (ex) v27 = asuint(mul_legacy(asfloat(v8), asfloat(v21))); // 04c58
        if (ex) v25 = asuint(fsub(1.0f, asfloat(v25))); // 04c5c
        if (ex) v4 = asuint(fsub(asfloat(v4), asfloat(v26))); // 04c60
        vcc = ex && (abs(asfloat(v4)) < asfloat(v27)); // 04c64
        if (ex) v27 = vcc ? v25 : 0x3f800000u; // 04c6c
        ex = m0; // 04c70
        if (ex) v22 = asuint(fadd(asfloat(v22), asfloat(v5))); // 04c74
        if (ex) v23 = asuint(fadd(asfloat(v23), asfloat(v16))); // 04c78
        s0 = 0x000001b6u; // 04c7c
        s1 = 0x00c00000u; // 04c80
        s2 = reversebits(0x00000028u); // 04c88
        if (ex) v18 = asuint(fsub(asfloat(v18), asfloat(v22))); // 04c8c
        if (ex) v17 = asuint(fsub(asfloat(v17), asfloat(v23))); // 04c90
        s3 = 0x00000000u; // 04c94
        if (ex) v4 = asuint(mul_legacy(asfloat(v24), asfloat(v27))); // 04c98
        if (ex) v18 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(v22))); // 04c9c
        if (ex) v17 = asuint(fmad(asfloat(v17), asfloat(v9), asfloat(v23))); // 04ca4
        if (ex) { float4 t = tex(e_0_540).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v18), asfloat(v17)), 0.0f); v17 = asuint(t.x); } // 04cac
        vcc = ex && (0.0f > asfloat(v17)); // 04cbc
    }
    // ---- 0x4cc0: console wave s_bcnt1(vcc) across 64-lane wave via top-level wave_flags ----
    if (live && vcc) wave_flags[4u + (gi >> 6u)] = 1u; // 04cc0
    GroupMemoryBarrierWithGroupSync();
    if (live) { scc = wave_flags[4u + (gi >> 6u)] != 0u; s16 = scc ? 1u : 0u; j_053c4 = j_053c4 || (!scc); live = !(!scc); } // 04cc4
    if (live) {
        if (ex) v24 = asuint(fmul(asfloat(v11), asfloat(v16))); // 04cc8
        if (ex) v25 = asuint(fmul(asfloat(v11), asfloat(v5))); // 04ccc
        if (ex) v18 = asuint(fadd(asfloat(v19), asfloat(v20))); // 04cd0
        if (ex) v19 = asuint(fmul(asfloat(v11), asfloat(v20))); // 04cd4
        if (ex) v17 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v23))); // 04cd8
        if (ex) v16 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v22))); // 04ce0
        if (ex) v20 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 04ce8
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v16), asfloat(v17)), 0.0f); v16 = asuint(t.x); } // 04cf0
        m0 = ex; // 04cfc
        vcc = ex && (0.0f > asfloat(v16)); // 04d04
        if (ex) v17 = 0x7fffffffu & v16; // 04d08
        if (ex) v5 = vcc ? 0x3f800000u : 0x00000000u; // 04d10
        if (ex) v26 = asuint(mul_legacy(asfloat(v5), asfloat(v13))); // 04d18
        if (ex) v5 = asuint(fmul(asfloat(v11), asfloat(v21))); // 04d1c
        if (ex) v16 = vcc ? v10 : v26; // 04d20
        ex = ex && (0xffffffffu == v15); // 04d24
        j_04d68 = j_04d68 || (!ex); live = !(!ex); // 04d28
    }
    if (live) {
        if (ex) v21 = asuint(fadd(asfloat(s39), 1.0f)); // 04d2c
        if (ex) v26 = vcc ? v12 : v14; // 04d34
        m2 = ex; // 04d38
        if (ex) v27 = asuint(fsub(asfloat(v21), asfloat(v17))); // 04d3c
        if (ex) v21 = asuint(fsub(asfloat(v21), asfloat(v20))); // 04d40
        if (ex) v27 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 04d44
        if (ex) v26 = 0x3f800000u; // 04d48
        ex = ex && (asfloat(v21) < asfloat(v27)); // 04d4c
        vcc = ex && (asfloat(v17) < asfloat(v20)); // 04d50
        if (ex) v17 = vcc ? 0x00000000u : 0xbf800000u; // 04d54
        if (ex) v26 = asuint(fmad(asfloat(v16), asfloat(v17), 1.0f)); // 04d5c
        ex = m2; // 04d64
    }
    live = live || j_04d68; // 04d68
    if (live) {
        ex = m0 && !ex; scc = ex; // 04d68
        if (ex) v20 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v20))); // 04d6c
        if (ex) v21 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 04d70
        if (ex) v16 = asuint(fsub(1.0f, asfloat(v16))); // 04d74
        if (ex) v20 = asuint(fsub(asfloat(v20), asfloat(v17))); // 04d78
        vcc = ex && (abs(asfloat(v20)) < asfloat(v21)); // 04d7c
        if (ex) v26 = vcc ? v16 : 0x3f800000u; // 04d84
        ex = m0; // 04d88
        if (ex) v16 = asuint(fadd(asfloat(v22), asfloat(v25))); // 04d8c
        if (ex) v21 = asuint(fmul(asfloat(v11), asfloat(v25))); // 04d90
        if (ex) v17 = asuint(fadd(asfloat(v23), asfloat(v24))); // 04d94
        if (ex) v20 = asuint(fmul(asfloat(v11), asfloat(v24))); // 04d98
        s0 = 0x000001b6u; // 04d9c
        s1 = 0x00c00000u; // 04da0
        if (ex) v22 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 04da8
        s2 = reversebits(0x00000028u); // 04db0
        if (ex) v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 04db4
        s3 = 0x00000000u; // 04dbc
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 04dc0
        if (ex) v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 04dc4
        if (ex) v4 = asuint(mul_legacy(asfloat(v26), asfloat(v4))); // 04dc8
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v23)), 0.0f); v22 = asuint(t.x); } // 04dcc
        if (ex) v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 04dd8
        m0 = ex; // 04ddc
        if (ex) v24 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 04de0
        vcc = ex && (0.0f > asfloat(v22)); // 04dec
        if (ex) v25 = 0x7fffffffu & v22; // 04df0
        if (ex) v23 = vcc ? 0x3f800000u : 0x00000000u; // 04df8
        if (ex) v23 = asuint(mul_legacy(asfloat(v23), asfloat(v13))); // 04e00
        if (ex) v23 = vcc ? v10 : v23; // 04e04
        ex = ex && (0xffffffffu == v15); // 04e08
        j_04e4c = j_04e4c || (!ex); live = !(!ex); // 04e0c
    }
    if (live) {
        if (ex) v22 = asuint(fadd(asfloat(s39), 1.0f)); // 04e10
        if (ex) v26 = vcc ? v12 : v14; // 04e18
        m2 = ex; // 04e1c
        if (ex) v27 = asuint(fsub(asfloat(v22), asfloat(v25))); // 04e20
        if (ex) v28 = asuint(fsub(asfloat(v22), asfloat(v24))); // 04e24
        if (ex) v22 = 0x3f800000u; // 04e28
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 04e2c
        ex = ex && (asfloat(v28) < asfloat(v26)); // 04e30
        vcc = ex && (asfloat(v25) < asfloat(v24)); // 04e34
        if (ex) v22 = vcc ? 0x00000000u : 0xbf800000u; // 04e38
        if (ex) v22 = asuint(fmad(asfloat(v23), asfloat(v22), 1.0f)); // 04e40
        ex = m2; // 04e48
    }
    live = live || j_04e4c; // 04e4c
    if (live) {
        ex = m0 && !ex; scc = ex; // 04e4c
        if (ex) v24 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v24))); // 04e50
        if (ex) v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 04e54
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 04e58
        if (ex) v24 = asuint(fsub(asfloat(v24), asfloat(v25))); // 04e5c
        vcc = ex && (abs(asfloat(v24)) < asfloat(v22)); // 04e60
        if (ex) v22 = vcc ? v23 : 0x3f800000u; // 04e68
        ex = m0; // 04e6c
        if (ex) v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 04e70
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 04e74
        if (ex) v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 04e78
        if (ex) v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 04e7c
        s0 = 0x000001b6u; // 04e80
        s1 = 0x00c00000u; // 04e84
        s2 = reversebits(0x00000028u); // 04e8c
        if (ex) v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 04e90
        if (ex) v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 04e98
        s3 = 0x00000000u; // 04ea0
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 04ea4
        if (ex) v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 04ea8
        if (ex) v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 04eac
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 04eb0
        if (ex) v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 04ebc
        m0 = ex; // 04ec0
        if (ex) v25 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 04ec4
        vcc = ex && (0.0f > asfloat(v23)); // 04ed0
        if (ex) v24 = vcc ? 0x3f800000u : 0x00000000u; // 04ed4
        if (ex) v26 = asuint(mul_legacy(asfloat(v24), asfloat(v13))); // 04edc
        if (ex) v24 = 0x7fffffffu & v23; // 04ee0
        if (ex) v23 = vcc ? v10 : v26; // 04ee8
        ex = ex && (0xffffffffu == v15); // 04eec
        j_04f30 = j_04f30 || (!ex); live = !(!ex); // 04ef0
    }
    if (live) {
        if (ex) v22 = asuint(fadd(asfloat(s39), 1.0f)); // 04ef4
        if (ex) v26 = vcc ? v12 : v14; // 04efc
        m2 = ex; // 04f00
        if (ex) v27 = asuint(fsub(asfloat(v22), asfloat(v24))); // 04f04
        if (ex) v28 = asuint(fsub(asfloat(v22), asfloat(v25))); // 04f08
        if (ex) v22 = 0x3f800000u; // 04f0c
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 04f10
        ex = ex && (asfloat(v28) < asfloat(v26)); // 04f14
        vcc = ex && (asfloat(v24) < asfloat(v25)); // 04f18
        if (ex) v22 = vcc ? 0x00000000u : 0xbf800000u; // 04f1c
        if (ex) v22 = asuint(fmad(asfloat(v23), asfloat(v22), 1.0f)); // 04f24
        ex = m2; // 04f2c
    }
    live = live || j_04f30; // 04f30
    if (live) {
        ex = m0 && !ex; scc = ex; // 04f30
        if (ex) v25 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v25))); // 04f34
        if (ex) v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 04f38
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 04f3c
        if (ex) v24 = asuint(fsub(asfloat(v25), asfloat(v24))); // 04f40
        vcc = ex && (abs(asfloat(v24)) < asfloat(v22)); // 04f44
        if (ex) v22 = vcc ? v23 : 0x3f800000u; // 04f4c
        ex = m0; // 04f50
        if (ex) v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 04f54
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 04f58
        if (ex) v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 04f5c
        if (ex) v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 04f60
        s0 = 0x000001b6u; // 04f64
        s1 = 0x00c00000u; // 04f68
        s2 = reversebits(0x00000028u); // 04f70
        if (ex) v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 04f74
        if (ex) v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 04f7c
        s3 = 0x00000000u; // 04f84
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 04f88
        if (ex) v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 04f8c
        if (ex) v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 04f90
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 04f94
        if (ex) v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 04fa0
        m0 = ex; // 04fa4
        vcc = ex && (0.0f > asfloat(v23)); // 04fac
        if (ex) v25 = 0x7fffffffu & v23; // 04fb0
        if (ex) v24 = vcc ? 0x3f800000u : 0x00000000u; // 04fb8
        if (ex) v26 = asuint(mul_legacy(asfloat(v24), asfloat(v13))); // 04fc0
        if (ex) v24 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 04fc4
        if (ex) v23 = vcc ? v10 : v26; // 04fcc
        ex = ex && (0xffffffffu == v15); // 04fd0
        j_05014 = j_05014 || (!ex); live = !(!ex); // 04fd4
    }
    if (live) {
        if (ex) v22 = asuint(fadd(asfloat(s39), 1.0f)); // 04fd8
        if (ex) v26 = vcc ? v12 : v14; // 04fe0
        m2 = ex; // 04fe4
        if (ex) v27 = asuint(fsub(asfloat(v22), asfloat(v25))); // 04fe8
        if (ex) v28 = asuint(fsub(asfloat(v22), asfloat(v24))); // 04fec
        if (ex) v22 = 0x3f800000u; // 04ff0
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 04ff4
        ex = ex && (asfloat(v28) < asfloat(v26)); // 04ff8
        vcc = ex && (asfloat(v25) < asfloat(v24)); // 04ffc
        if (ex) v22 = vcc ? 0x00000000u : 0xbf800000u; // 05000
        if (ex) v22 = asuint(fmad(asfloat(v23), asfloat(v22), 1.0f)); // 05008
        ex = m2; // 05010
    }
    live = live || j_05014; // 05014
    if (live) {
        ex = m0 && !ex; scc = ex; // 05014
        if (ex) v24 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v24))); // 05018
        if (ex) v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 0501c
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 05020
        if (ex) v24 = asuint(fsub(asfloat(v24), asfloat(v25))); // 05024
        vcc = ex && (abs(asfloat(v24)) < asfloat(v22)); // 05028
        if (ex) v22 = vcc ? v23 : 0x3f800000u; // 05030
        ex = m0; // 05034
        if (ex) v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 05038
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 0503c
        if (ex) v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 05040
        if (ex) v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 05044
        s0 = 0x000001b6u; // 05048
        s1 = 0x00c00000u; // 0504c
        s2 = reversebits(0x00000028u); // 05054
        if (ex) v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 05058
        if (ex) v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 05060
        s3 = 0x00000000u; // 05068
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 0506c
        if (ex) v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 05070
        if (ex) v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 05074
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v24 = asuint(t.x); } // 05078
        if (ex) v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 05084
        m0 = ex; // 05088
        vcc = ex && (0.0f > asfloat(v24)); // 05090
        if (ex) v25 = 0x7fffffffu & v24; // 05094
        if (ex) v23 = vcc ? 0x3f800000u : 0x00000000u; // 0509c
        if (ex) v26 = asuint(mul_legacy(asfloat(v23), asfloat(v13))); // 050a4
        if (ex) v23 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 050a8
        if (ex) v24 = vcc ? v10 : v26; // 050b0
        ex = ex && (0xffffffffu == v15); // 050b4
        j_050f8 = j_050f8 || (!ex); live = !(!ex); // 050b8
    }
    if (live) {
        if (ex) v22 = asuint(fadd(asfloat(s39), 1.0f)); // 050bc
        if (ex) v26 = vcc ? v12 : v14; // 050c4
        m2 = ex; // 050c8
        if (ex) v27 = asuint(fsub(asfloat(v22), asfloat(v25))); // 050cc
        if (ex) v28 = asuint(fsub(asfloat(v22), asfloat(v23))); // 050d0
        if (ex) v22 = 0x3f800000u; // 050d4
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 050d8
        ex = ex && (asfloat(v28) < asfloat(v26)); // 050dc
        vcc = ex && (asfloat(v25) < asfloat(v23)); // 050e0
        if (ex) v22 = vcc ? 0x00000000u : 0xbf800000u; // 050e4
        if (ex) v22 = asuint(fmad(asfloat(v24), asfloat(v22), 1.0f)); // 050ec
        ex = m2; // 050f4
    }
    live = live || j_050f8; // 050f8
    if (live) {
        ex = m0 && !ex; scc = ex; // 050f8
        if (ex) v23 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v23))); // 050fc
        if (ex) v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 05100
        if (ex) v24 = asuint(fsub(1.0f, asfloat(v24))); // 05104
        if (ex) v23 = asuint(fsub(asfloat(v23), asfloat(v25))); // 05108
        vcc = ex && (abs(asfloat(v23)) < asfloat(v22)); // 0510c
        if (ex) v22 = vcc ? v24 : 0x3f800000u; // 05114
        ex = m0; // 05118
        if (ex) v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 0511c
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 05120
        if (ex) v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 05124
        if (ex) v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 05128
        s0 = 0x000001b6u; // 0512c
        s1 = 0x00c00000u; // 05130
        s2 = reversebits(0x00000028u); // 05138
        if (ex) v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 0513c
        if (ex) v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 05144
        s3 = 0x00000000u; // 0514c
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 05150
        if (ex) v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 05154
        if (ex) v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 05158
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 0515c
        if (ex) v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 05168
        m0 = ex; // 0516c
        if (ex) v25 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 05170
        vcc = ex && (0.0f > asfloat(v23)); // 0517c
        if (ex) v24 = vcc ? 0x3f800000u : 0x00000000u; // 05180
        if (ex) v26 = asuint(mul_legacy(asfloat(v24), asfloat(v13))); // 05188
        if (ex) v24 = 0x7fffffffu & v23; // 0518c
        if (ex) v22 = vcc ? v10 : v26; // 05194
        ex = ex && (0xffffffffu == v15); // 05198
        j_051dc = j_051dc || (!ex); live = !(!ex); // 0519c
    }
    if (live) {
        if (ex) v23 = asuint(fadd(asfloat(s39), 1.0f)); // 051a0
        if (ex) v26 = vcc ? v12 : v14; // 051a8
        m2 = ex; // 051ac
        if (ex) v27 = asuint(fsub(asfloat(v23), asfloat(v24))); // 051b0
        if (ex) v28 = asuint(fsub(asfloat(v23), asfloat(v25))); // 051b4
        if (ex) v23 = 0x3f800000u; // 051b8
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 051bc
        ex = ex && (asfloat(v28) < asfloat(v26)); // 051c0
        vcc = ex && (asfloat(v24) < asfloat(v25)); // 051c4
        if (ex) v23 = vcc ? 0x00000000u : 0xbf800000u; // 051c8
        if (ex) v23 = asuint(fmad(asfloat(v22), asfloat(v23), 1.0f)); // 051d0
        ex = m2; // 051d8
    }
    live = live || j_051dc; // 051dc
    if (live) {
        ex = m0 && !ex; scc = ex; // 051dc
        if (ex) v25 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v25))); // 051e0
        if (ex) v23 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 051e4
        if (ex) v22 = asuint(fsub(1.0f, asfloat(v22))); // 051e8
        if (ex) v24 = asuint(fsub(asfloat(v25), asfloat(v24))); // 051ec
        vcc = ex && (abs(asfloat(v24)) < asfloat(v23)); // 051f0
        if (ex) v23 = vcc ? v22 : 0x3f800000u; // 051f8
        ex = m0; // 051fc
        if (ex) v22 = asuint(fadd(asfloat(v16), asfloat(v21))); // 05200
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 05204
        if (ex) v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 05208
        if (ex) v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 0520c
        s0 = 0x000001b6u; // 05210
        s1 = 0x00c00000u; // 05214
        s2 = reversebits(0x00000028u); // 0521c
        if (ex) v16 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v22))); // 05220
        if (ex) v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 05228
        s3 = 0x00000000u; // 05230
        if (ex) v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 05234
        if (ex) v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 05238
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v16), asfloat(v24)), 0.0f); v25 = asuint(t.x); } // 0523c
        m0 = ex; // 0524c
        if (ex) v24 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 05250
        vcc = ex && (0.0f > asfloat(v25)); // 0525c
        if (ex) v25 = 0x7fffffffu & v25; // 05260
        if (ex) v16 = vcc ? 0x3f800000u : 0x00000000u; // 05268
        if (ex) v26 = asuint(mul_legacy(asfloat(v16), asfloat(v13))); // 05270
        if (ex) v16 = asuint(mul_legacy(asfloat(v23), asfloat(v4))); // 05274
        if (ex) v4 = asuint(fmul(asfloat(v11), asfloat(v5))); // 05278
        if (ex) v23 = vcc ? v10 : v26; // 0527c
        ex = ex && (0xffffffffu == v15); // 05280
        j_052c4 = j_052c4 || (!ex); live = !(!ex); // 05284
    }
    if (live) {
        if (ex) v5 = asuint(fadd(asfloat(s39), 1.0f)); // 05288
        if (ex) v26 = vcc ? v12 : v14; // 05290
        m2 = ex; // 05294
        if (ex) v27 = asuint(fsub(asfloat(v5), asfloat(v25))); // 05298
        if (ex) v28 = asuint(fsub(asfloat(v5), asfloat(v24))); // 0529c
        if (ex) v5 = 0x3f800000u; // 052a0
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v27))); // 052a4
        ex = ex && (asfloat(v28) < asfloat(v26)); // 052a8
        vcc = ex && (asfloat(v25) < asfloat(v24)); // 052ac
        if (ex) v5 = vcc ? 0x00000000u : 0xbf800000u; // 052b0
        if (ex) v5 = asuint(fmad(asfloat(v23), asfloat(v5), 1.0f)); // 052b8
        ex = m2; // 052c0
    }
    live = live || j_052c4; // 052c4
    if (live) {
        ex = m0 && !ex; scc = ex; // 052c4
        if (ex) v24 = asuint(fmad(asfloat(v4), asfloat(v8), asfloat(v24))); // 052c8
        if (ex) v5 = asuint(mul_legacy(asfloat(v4), asfloat(v8))); // 052cc
        if (ex) v23 = asuint(fsub(1.0f, asfloat(v23))); // 052d0
        if (ex) v24 = asuint(fsub(asfloat(v24), asfloat(v25))); // 052d4
        vcc = ex && (abs(asfloat(v24)) < asfloat(v5)); // 052d8
        if (ex) v5 = vcc ? v23 : 0x3f800000u; // 052e0
        ex = m0; // 052e4
        if (ex) v22 = asuint(fadd(asfloat(v22), asfloat(v21))); // 052e8
        if (ex) v23 = asuint(fadd(asfloat(v17), asfloat(v20))); // 052ec
        if (ex) v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 052f0
        if (ex) v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 052f4
        s0 = 0x000001b6u; // 052f8
        s1 = 0x00c00000u; // 052fc
        s2 = reversebits(0x00000028u); // 05304
        if (ex) v22 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v22))); // 05308
        if (ex) v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v23))); // 0530c
        s3 = 0x00000000u; // 05310
        if (ex) v5 = asuint(mul_legacy(asfloat(v5), asfloat(v16))); // 05314
        if (ex) { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v23)), 0.0f); v20 = asuint(t.x); } // 05318
        if (ex) v22 = asuint(fadd(asfloat(v18), asfloat(v19))); // 05324
        if (ex) v18 = asuint(fmul(asfloat(v11), asfloat(v19))); // 05328
        m0 = ex; // 0532c
        if (ex) v22 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(v22))); // 05330
        vcc = ex && (0.0f > asfloat(v20)); // 05338
        if (ex) v23 = vcc ? 0x3f800000u : 0x00000000u; // 0533c
        if (ex) v19 = asuint(mul_legacy(asfloat(v23), asfloat(v13))); // 05344
        if (ex) v13 = 0x7fffffffu & v20; // 05348
        if (ex) v9 = vcc ? v10 : v19; // 05350
        ex = ex && (0xffffffffu == v15); // 05354
        j_05398 = j_05398 || (!ex); live = !(!ex); // 05358
    }
    if (live) {
        if (ex) v4 = asuint(fadd(asfloat(s39), 1.0f)); // 0535c
        if (ex) v8 = vcc ? v12 : v14; // 05364
        m2 = ex; // 05368
        if (ex) v10 = asuint(fsub(asfloat(v4), asfloat(v13))); // 0536c
        if (ex) v11 = asuint(fsub(asfloat(v4), asfloat(v22))); // 05370
        if (ex) v4 = 0x3f800000u; // 05374
        if (ex) v8 = asuint(mul_legacy(asfloat(v8), asfloat(v10))); // 05378
        ex = ex && (asfloat(v11) < asfloat(v8)); // 0537c
        vcc = ex && (asfloat(v13) < asfloat(v22)); // 05380
        if (ex) v4 = vcc ? 0x00000000u : 0xbf800000u; // 05384
        if (ex) v4 = asuint(fmad(asfloat(v9), asfloat(v4), 1.0f)); // 0538c
        ex = m2; // 05394
    }
    live = live || j_05398; // 05398
    if (live) {
        ex = m0 && !ex; scc = ex; // 05398
        if (ex) v11 = asuint(fmul(asfloat(v11), asfloat(v4))); // 0539c
        if (ex) v9 = asuint(fsub(1.0f, asfloat(v9))); // 053a0
        if (ex) v22 = asuint(fmad(asfloat(v11), asfloat(v8), asfloat(v22))); // 053a4
        if (ex) v11 = asuint(mul_legacy(asfloat(v11), asfloat(v8))); // 053a8
        if (ex) v8 = asuint(fsub(asfloat(v22), asfloat(v13))); // 053ac
        vcc = ex && (abs(asfloat(v8)) < asfloat(v11)); // 053b0
        if (ex) v4 = vcc ? v9 : 0x3f800000u; // 053b8
        ex = m0; // 053bc
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v5))); // 053c0
    }
    live = live || j_053c4; // 053c4
    if (live) {
        ex = m6; // 053c4
        if (ex) v5 = asuint(fadd(-1.0f, asfloat(v4))); // 053c8
        if (ex) v2 = asuint(saturate(mul_legacy(asfloat(v7), asfloat(v2)))); // 053cc
        if (ex) v5 = asuint(fmad(asfloat(v5), asfloat(v6), 1.0f)); // 053d4
        if (ex) v4 = asuint(fsub(asfloat(v4), asfloat(v5))); // 053dc
        if (ex) v5 = asuint(saturate(fmad(asfloat(v4), asfloat(v2), asfloat(v5)))); // 053e0
        if (ex) v3 = asuint(mul_legacy(asfloat(v5), asfloat(v3))); // 053e8
    }
    live = live || j_053ec; // 053ec
    if (live) {
        ex = m32; // 053ec
        { uint2 w = cbv_at(e_1_120, 0x58u); s0 = view_dword(w, 0u); } // 053f0
        if (ex) v2 = asuint(fsub(1.0f, asfloat(v3))); // 053f8
        if (ex) v26 = 0x3f800000u; // 053fc
        if (ex) v3 = asuint(fmad(asfloat(s0), asfloat(v2), asfloat(v3))); // 05404
    }
    live = live || j_05408; // 05408
    if (live) {
        ex = m34; // 05408
        if (ex) v2 = asuint(sqrt_(asfloat(v3))); // 05420
        if (ex) v27 = v26; // 05428
        if (ex) v28 = v26; // 0542c
        if (ex) v29 = v26; // 05430
        if (ex) v3 = v2; // 0543c
        if (ex) v4 = v2; // 05440
        if (ex) v5 = v2; // 05444
        if (ex) rwtex(e_0_7e0)[uint2(v0, v1)] = asfloat(uint4(v2, v3, v4, v5)); // 0544c
        if (ex) rwtex(e_0_7c0)[uint2(v0, v1)] = asfloat(uint4(v26, v27, v28, v29)); // 05454
    }
    // j_0550c: exit target past 0x05458 (epilogue 0x05460..0x05508 proven dead: s[0:1] == 0).
}
