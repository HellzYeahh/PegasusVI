// 65de113e23fa4fdd, compute: CS_ShadowRenderTiledMisc (Xbox Series 1.0.2.1, clean-room HLSL 6.6).
// Structured-CFG & branchless-predication diet (Pass 20C): eliminates per-instruction if(ex) and
// short-circuit -HV 2021 helper branches while preserving bit-exact math, memory ops, and 3 uniform barriers.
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
Texture2D<uint4> heap_utexture(uint i) { Texture2D<uint4> r = ResourceDescriptorHeap[i]; return r; }
Texture2DArray<float4> heap_texture_array(uint i) { Texture2DArray<float4> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2D<float4> heap_rwtexture(uint i) { RWTexture2D<float4> r = ResourceDescriptorHeap[i]; return r; }

uint2 cbv_at(uint e, uint off)
{
    bool placed = (e >> 31u) != 0u;
    return uint2(min(select(placed, HEAP_VIEW_SLOT, e), NULL_SLOT), select(placed, min((e << 4u) + off, MAX_BYTE), off) >> 2u);
}
uint2 raw_const(uint e, uint sh, uint off) { return uint2(min(e, NULL_SLOT), (off + sh) >> 2u); }
uint2 raw_at(uint e, uint sh, uint off)
{
    uint x = off + sh;
    return uint2(min(e, NULL_SLOT), min(select(x < sh, off, x), MAX_BYTE) >> 2u);
}
uint view_dword(uint2 w, uint k) { return heap_bab(w.x).Load((w.y + k) << 2u); }

uint typed_x(uint e, uint i) { return heap_buffer(min(e, NULL_SLOT)).Load(min(i, MAX_INDEX)); }
uint typed_rw_x(uint e, uint i) { return asuint(heap_rwbuffer(min(e, NULL_SLOT))[min(i, MAX_INDEX)].x); }

Texture2D<float4> tex(uint e) { return heap_texture(min(e, NULL_SLOT)); }
Texture2D<uint4> tex_u(uint e) { return heap_utexture(min(e, NULL_SLOT)); }
Texture2DArray<float4> tex_array(uint e) { return heap_texture_array(min(e, NULL_SLOT)); }
RWTexture2D<float4> rwtex(uint e) { return heap_rwtexture(min(e, NULL_SLOT)); }
Texture2D<float4> heap_tex(uint x) { return heap_texture(min(x >> 5u, TITLE_SLOTS_END)); }

float fadd(float a, float b) { precise float r = a + b; return r; }
float fsub(float a, float b) { precise float r = a - b; return r; }
float fmul(float a, float b) { precise float r = a * b; return r; }
float fneg(float a) { precise float r = -0.0f - a; return r; }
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
float rcp_(float a) { precise float r = 1.0f / a; return r; }
float rsq_(float a) { precise float r = rsqrt(a); return r; }
float sqrt_(float a) { precise float r = sqrt(a); return r; }
float exp2_(float a) { precise float r = exp2(a); return r; }
float log2_(float a) { precise float r = log2(a); return r; }
float trunc_(float a) { precise float r = trunc(a); return r; }
float fract_(float a) { precise float r = frac(a); return select(r >= 1.0f, asfloat(0x3f7fffffu), r); }
float sin_turns(float x)
{
    precise float rx = x - round(x); precise float part = select(x == 0.0f, x, rx);
    precise float r = sin(part * 6.28318548f);
    return select(abs(part) == 0.5f, 0.0f, r);
}
float cos_turns(float x)
{
    precise float rx = x - round(x); precise float part = select(x == 0.0f, x, rx);
    precise float r = cos(part * 6.28318548f);
    return select(abs(part) == 0.25f, 0.0f, r);
}
uint bfe_u32(uint a, uint off, uint w)
{
    uint m = select(w >= 32u, 0xffffffffu, (1u << (w & 31u)) - 1u);
    return (a >> (off & 31u)) & m;
}
int med3_i32_(int a, int b, int c) { int lo = min(a, b), hi = max(a, b); return max(lo, min(hi, c)); }
uint med3_i32(uint a, uint b, uint c) { return uint(med3_i32_(int(a), int(b), int(c))); }
uint mul_hi_u32(uint a, uint b) { return uint((uint64_t(a) * uint64_t(b)) >> 32u); }

static const uint kShadingModelFlags[32] = {
    0x00000000u, 0x00000001u, 0x00000004u, 0x00000002u, 0x00000040u, 0x00000010u, 0x00000080u, 0x00000008u,
    0x00001000u, 0x00000200u, 0x00004000u, 0x00008000u, 0x00018000u, 0x00000005u, 0x00008001u, 0x00018001u,
    0x00000003u, 0x00001001u, 0x0000000cu, 0x0000002cu, 0x0000000au, 0x00000422u, 0x00000622u, 0x00000240u,
    0x00008040u, 0x00008200u, 0x00021000u, 0x00021010u, 0x00040000u, 0x00002020u, 0x00000000u, 0x00000000u
};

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
    bool m0 = false, m2 = false, m8 = false, m10 = false, m16 = false, m20 = false, m40 = false, m62 = false, m64 = false, m70 = false;
    bool vcc = false, scc = false;
    bool in_bounds = false, do_half1_ray2 = false, do_half1_blend = false, do_half1_final = false;
    bool do_half2 = false, do_half2_ray2 = false, do_half2_blend = false, do_half2_final = false;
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


    // ---- 0x000fc..0x0013c: screen-bounds check (all 256 threads still reach top-level barriers) ----
    { uint2 w = raw_const(e_1_80, sh_1_80, 0x44u); s48 = view_dword(w, 0u); s49 = view_dword(w, 1u); s50 = view_dword(w, 2u); s51 = view_dword(w, 3u); } // 000fc
    s7 = 0x00000000u; // 00110
    v0 = s83 + v0; // 00114
    v1 = s82 + v1; // 00118
    v3 = asuint(float(v0)); // 0011c
    v4 = asuint(float(v1)); // 00120
    vcc = (asfloat(s48) > asfloat(v3)); // 00128
    m0 = (asfloat(s49) > asfloat(v4)); // 0012c
    m0 = and(vcc, m0); scc = m0; // 00134
    in_bounds = m0; // 0013c

    if (in_bounds) {
        v20 = asuint(float(int(v1))); // 00148
        v9 = asuint(float(int(v0))); // 0014c
        v14 = uint(asfloat(v20)); // 00160
        v19 = uint(asfloat(v9)); // 00164
        v8 = asuint(fadd(0.5f, asfloat(v20))); // 00168
        { float4 t = tex(e_0_680).Load(int3(int(v19), int(v14), 0)); v30 = asuint(t.x); v31 = asuint(t.y); v32 = asuint(t.z); v33 = asuint(t.w); } // 00170
        { float4 t = tex(e_0_3c0).Load(int3(int(v19), int(v14), 0)); v2 = asuint(t.w); } // 00198
        { float4 t = tex(e_0_560).Load(int3(int(v19), int(v14), 0)); v21 = asuint(t.x); v22 = asuint(t.z); v23 = asuint(t.w); } // 001a4
        { float4 t = tex(e_0_540).Load(int3(int(v19), int(v14), 0)); v3 = asuint(t.x); } // 001b4
        { uint4 t = tex_u(e_0_320).Load(int3(int(v19), int(v14), 0)); v10 = t.y; } // 001c0
        { float4 t = tex(e_0_440).Load(int3(int(v19), int(v14), 0)); v26 = asuint(t.y); v27 = asuint(t.z); v28 = asuint(t.w); } // 001cc
        { uint2 w = cbv_at(e_1_120, 0u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); s10 = view_dword(w, 2u); s11 = view_dword(w, 3u); s12 = view_dword(w, 4u); s13 = view_dword(w, 5u); s14 = view_dword(w, 6u); s15 = view_dword(w, 7u); } // 001e8
        { uint2 w = cbv_at(e_1_120, 0x40u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); } // 001f0
        { uint2 w = cbv_at(e_1_120, 0x20u); s0 = view_dword(w, 0u); s1 = view_dword(w, 1u); s2 = view_dword(w, 2u); s3 = view_dword(w, 3u); } // 001f8
        s3 = s52 & 0x00002004u; scc = (s3 != 0u); // 00204
        scc = (s3 == 0x00000000u); // 0020c
        m62 = scc; // 00210
        s3 = s52 & 0x00000008u; scc = (s3 != 0u); // 00214
        scc = (s3 == 0x00000000u); // 00218
        m64 = scc; // 0021c
        v4 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v31))); // 00224
        v5 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v32))); // 0022c
        v6 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v33))); // 00234
        v2 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v2))); // 00240
        v4 = uint(asfloat(v4)); // 00248
        v5 = uint(asfloat(v5)); // 0024c
        v6 = uint(asfloat(v6)); // 00250
        v17 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v23))); // 00258
        v4 = (v5 << (0x00000008u & 31u)) | v4; // 00260
        v17 = uint(asfloat(v17)); // 00268
        v5 = (v6 << (0x00000010u & 31u)) | v4; // 0026c
        v4 = 0x00000fffu & v4; // 00274
        v5 = bfe_u32(v5, 0x0000000cu, 0x0000000cu); // 0027c
        v4 = asuint(float(v4)); // 00284
        v5 = asuint(float(v5)); // 00288
        v6 = asuint(fmad(asfloat(0x3a000801u), asfloat(v4), -1.0f)); // 0028c
        v7 = asuint(fmad(asfloat(0x3a000801u), asfloat(v5), -1.0f)); // 00298
        v4 = asuint(fsub(1.0f, abs(asfloat(v6)))); // 002a4
        v5 = asuint(fadd(0.5f, asfloat(v9))); // 002ac
        vcc = (0.0f <= asfloat(v7)); // 002b0
        v11 = asuint(fsub(asfloat(v4), abs(asfloat(v7)))); // 002b4
        v4 = asuint(mul_legacy(asfloat(s50), asfloat(v5))); // 002bc
        v5 = asuint(mul_legacy(asfloat(s51), asfloat(v8))); // 002c0
        v12 = asuint(saturate(vmax(fneg(asfloat(v11)), fneg(asfloat(v11))))); // 002c4
        v8 = asuint(fmad(asfloat(v4), 2.0f, -1.0f)); // 002cc
        v15 = asuint(fmad(asfloat(v5), -2.0f, 1.0f)); // 002d4
        v13 = select(vcc, asuint(fneg(asfloat(v12))), v12); // 002dc
        vcc = (0.0f <= asfloat(v6)); // 002e4
        v8 = asuint(fadd(asfloat(s16), asfloat(v8))); // 002e8
        v13 = asuint(fadd(asfloat(v13), asfloat(v7))); // 002ec
        v12 = select(vcc, asuint(fneg(asfloat(v12))), v12); // 002f0
        v7 = asuint(fadd(asfloat(s17), asfloat(v15))); // 002f8
        v8 = asuint(mul_legacy(asfloat(s11), asfloat(v8))); // 002fc
        v6 = asuint(fadd(asfloat(v12), asfloat(v6))); // 00300
        v12 = asuint(mul_legacy(asfloat(v13), asfloat(v13))); // 00304
        v18 = asuint(mul_legacy(asfloat(s15), asfloat(v7))); // 00308
        v15 = asuint(mul_legacy(asfloat(s8), asfloat(v8))); // 0030c
        v16 = asuint(mul_legacy(asfloat(s9), asfloat(v8))); // 00310
        v8 = asuint(mul_legacy(asfloat(s10), asfloat(v8))); // 00314
        v12 = asuint(fmad(asfloat(v6), asfloat(v6), asfloat(v12))); // 00318
        v7 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v22))); // 0031c
        v15 = asuint(fmad(asfloat(s12), asfloat(v18), asfloat(v15))); // 00324
        v16 = asuint(fmad(asfloat(s13), asfloat(v18), asfloat(v16))); // 00328
        v8 = asuint(fmad(asfloat(s14), asfloat(v18), asfloat(v8))); // 0032c
        v12 = asuint(fmad(asfloat(v11), asfloat(v11), asfloat(v12))); // 00330
        v7 = uint(asfloat(v7)); // 00334
        v24 = asuint(fsub(asfloat(v15), asfloat(s0))); // 00338
        v15 = uint(asfloat(v2)); // 0033c
        v23 = asuint(fsub(asfloat(v16), asfloat(s1))); // 00340
        v12 = asuint(rsq_(asfloat(v12))); // 00344
        v25 = asuint(fsub(asfloat(v8), asfloat(s2))); // 00348
        v2 = 0x7fffffffu & v3; // 00350
        v3 = 0x0000001fu & v15; // 00358
        v22 = (v17 << (0x00000008u & 31u)) | v7; // 0035c
        v7 = asuint(mul_legacy(asfloat(v6), asfloat(v12))); // 0036c
        v8 = asuint(mul_legacy(asfloat(v13), asfloat(v12))); // 00370
        v6 = asuint(mul_legacy(asfloat(v12), asfloat(v11))); // 00374
        v15 = kShadingModelFlags[v3]; // 00364..0057c (28-way switch LUT)
        v11 = asuint(float(int(v19))); // 00588
        v12 = asuint(fadd(asfloat(s48), -1.0f)); // 0058c
        v13 = asuint(fadd(asfloat(s49), -1.0f)); // 00594
        v31 = v28; // 005a8
        v30 = asuint(fsub(1.0f, asfloat(v30))); // 005ac
        vcc = (asfloat(v11) == asfloat(v12)); // 005b0
        v17 = uint(int(asfloat(v13))); // 005b4
        v12 = uint(int(asfloat(v12))); // 005b8
        v11 = asuint(fmul(fadd(asfloat(v11), 0.5f), 2.0f)); // 005bc
        v16 = select(vcc, 0xffffffffu, 0x00000001u); // 005c4
        v29 = med3_i32(v14, 0x00000000u, v17); // 005cc
        v11 = asuint(fmad(asfloat(v11), asfloat(s50), -1.0f)); // 005d4
        v18 = v16 + v19; // 005dc
        v18 = med3_i32(v18, 0x00000000u, v12); // 005e0
        v12 = med3_i32(v19, 0x00000000u, v12); // 005e8
        { uint2 w = raw_const(e_1_80, sh_1_80, 0x8u); s32 = view_dword(w, 0u); s33 = view_dword(w, 1u); s34 = view_dword(w, 2u); s35 = view_dword(w, 3u); s36 = view_dword(w, 4u); s37 = view_dword(w, 5u); s38 = view_dword(w, 6u); s39 = view_dword(w, 7u); } // 005f4
        { uint2 w = raw_const(e_1_80, sh_1_80, 0x28u); s0 = view_dword(w, 0u); s1 = view_dword(w, 1u); s2 = view_dword(w, 2u); s3 = view_dword(w, 3u); } // 005fc
        { float4 t = tex(e_0_540).Load(int3(int(v18), int(v29), 0)); v18 = asuint(t.x); } // 00604
        v29 = asuint(float(int(v14))); // 00610
        vcc = (asfloat(v29) == asfloat(v13)); // 00614
        v32 = select(vcc, 0xffffffffu, 0x00000001u); // 00618
        v13 = v32 + v14; // 00620
        vcc = (v16 != v32); // 00624
        v13 = med3_i32(v13, 0x00000000u, v17); // 00628
        { float4 t = tex(e_0_540).Load(int3(int(v12), int(v13), 0)); v17 = asuint(t.x); } // 00630
        v12 = asuint(fmul(fadd(asfloat(v29), 0.5f), 2.0f)); // 00638
        v13 = asuint(fmul(float(int(v32)), 2.0f)); // 00640
        v29 = asuint(fadd(asfloat(s33), 1.0f)); // 0064c
        v32 = select(vcc, 0xbf800000u, 0x3f800000u); // 00654
        v12 = asuint(fmad(fneg(asfloat(v12)), asfloat(s51), 1.0f)); // 0065c
        v2 = asuint(fsub(asfloat(v29), asfloat(v2))); // 00664
        v33 = asuint(fmad(asfloat(s35), asfloat(v12), asfloat(s36))); // 00668
        v34 = asuint(fmad(asfloat(s38), asfloat(v12), asfloat(s39))); // 00670
        v35 = asuint(fmad(asfloat(v12), asfloat(s1), asfloat(s2))); // 00678
        v12 = asuint(fmad(fneg(asfloat(v13)), asfloat(s51), asfloat(v12))); // 00680
        v13 = asuint(fmul(float(int(v16)), 2.0f)); // 00688
        v2 = asuint(rcp_(asfloat(v2))); // 00690
        v36 = asuint(fmad(asfloat(s35), asfloat(v12), asfloat(s36))); // 00694
        v37 = asuint(fmad(asfloat(s38), asfloat(v12), asfloat(s39))); // 0069c
        v38 = asuint(fmad(asfloat(v12), asfloat(s1), asfloat(s2))); // 006a4
        v13 = asuint(fmad(asfloat(v13), asfloat(s50), asfloat(v11))); // 006ac
        v36 = asuint(fmad(asfloat(s34), asfloat(v11), asfloat(v36))); // 006b4
        v37 = asuint(fmad(asfloat(s37), asfloat(v11), asfloat(v37))); // 006b8
        v38 = asuint(fmad(asfloat(s0), asfloat(v11), asfloat(v38))); // 006bc
        v2 = asuint(mul_legacy(asfloat(s32), asfloat(v2))); // 006c0
        v33 = asuint(fmad(asfloat(s34), asfloat(v13), asfloat(v33))); // 006c4
        v34 = asuint(fmad(asfloat(s37), asfloat(v13), asfloat(v34))); // 006c8
        v35 = asuint(fmad(asfloat(s0), asfloat(v13), asfloat(v35))); // 006cc
        v13 = asuint(mul_legacy(asfloat(v2), asfloat(v24))); // 006d4
        v12 = asuint(mul_legacy(asfloat(v2), asfloat(v25))); // 006d8
        v11 = asuint(fsub(asfloat(v29), abs(asfloat(v18)))); // 006e0
        v11 = asuint(rcp_(asfloat(v11))); // 006e8
        v18 = asuint(mul_legacy(asfloat(s32), asfloat(v11))); // 006ec
        v11 = asuint(mul_legacy(asfloat(v2), asfloat(v23))); // 006f0
        v33 = asuint(fmad(asfloat(v33), asfloat(v18), fneg(asfloat(v13)))); // 006f4
        v34 = asuint(fmad(asfloat(v34), asfloat(v18), fneg(asfloat(v11)))); // 006fc
        v18 = asuint(fmad(asfloat(v35), asfloat(v18), fneg(asfloat(v12)))); // 00704
        v17 = asuint(fsub(asfloat(v29), abs(asfloat(v17)))); // 00710
        v17 = asuint(rcp_(asfloat(v17))); // 00718
        v17 = asuint(mul_legacy(asfloat(s32), asfloat(v17))); // 0071c
        v35 = asuint(fmad(asfloat(v38), asfloat(v17), fneg(asfloat(v12)))); // 00720
        v36 = asuint(fmad(asfloat(v36), asfloat(v17), fneg(asfloat(v13)))); // 00728
        v17 = asuint(fmad(asfloat(v37), asfloat(v17), fneg(asfloat(v11)))); // 00730
        v37 = asuint(mul_legacy(asfloat(v35), asfloat(v34))); // 00738
        v37 = asuint(fmad(asfloat(v17), asfloat(v18), fneg(asfloat(v37)))); // 0073c
        v18 = asuint(mul_legacy(asfloat(v36), asfloat(v18))); // 00744
        v17 = asuint(mul_legacy(asfloat(v17), asfloat(v33))); // 00748
        v18 = asuint(fmad(asfloat(v35), asfloat(v33), fneg(asfloat(v18)))); // 0074c
        v17 = asuint(fmad(asfloat(v36), asfloat(v34), fneg(asfloat(v17)))); // 00754
        v35 = 0x00000080u & v15; // 0075c
        v16 = asuint(mul_legacy(asfloat(v18), asfloat(v18))); // 00764
        v16 = asuint(fmad(asfloat(v37), asfloat(v37), asfloat(v16))); // 00768
        v16 = asuint(fmad(asfloat(v17), asfloat(v17), asfloat(v16))); // 0076c
        v16 = asuint(rsq_(asfloat(v16))); // 00770
        v16 = asuint(mul_legacy(asfloat(v16), asfloat(v32))); // 00774
        v18 = asuint(mul_legacy(asfloat(v16), asfloat(v18))); // 00778
        v32 = asuint(mul_legacy(asfloat(v16), asfloat(v37))); // 0077c
        v34 = asuint(mul_legacy(asfloat(v16), asfloat(v17))); // 00780
        v33 = asuint(mul_legacy(asfloat(v18), asfloat(v18))); // 00784
        v33 = asuint(fmad(asfloat(v32), asfloat(v32), asfloat(v33))); // 00788
        v33 = asuint(fmad(asfloat(v34), asfloat(v34), asfloat(v33))); // 0078c
        v33 = asuint(rsq_(asfloat(v33))); // 00790
        v16 = asuint(mul_legacy(asfloat(v18), asfloat(v33))); // 00794
        v17 = asuint(mul_legacy(asfloat(v32), asfloat(v33))); // 00798
        v18 = asuint(mul_legacy(asfloat(v34), asfloat(v33))); // 0079c
        if (0x00000000u == v35) { // 007a4
            v32 = 0x00002400u & v15; // 007a8
            if (0x00000000u == v32) { // 007b8
                v26 = 0x00000005u & v15; // 007bc
                v21 = 0x00000000u; // 007c0
                if (0x00000005u != v26) { // 007cc
                    v21 = 0x00008001u & v15; // 007d0
                    v26 = 0x00000003u & v15; // 007d8
                    v27 = 0x00001001u & v15; // 007dc
                    m2 = (0x00008001u == v21); // 007e4
                    vcc = (0x00000003u == v26); // 007f0
                    m0 = (0x00001001u == v27); // 007f4
                    v21 = 0x00000000u; // 00800
                    m2 = or(m2, vcc); scc = m2; // 00804
                    m0 = or(m0, m2); scc = m0; // 00808
                    m0 = (m0 != true); scc = m0; // 0080c
                    if (m0) { // 00814
                        v21 = 0x0000000cu & v15; // 00818
                        if (0x0000000cu == v21) { // 00820
                            v21 = 0x00000010u | v15; // 00824
                            vcc = (0.0f < asfloat(v28)); // 00828
                            v3 = select(vcc, v21, v15); // 0082c
                        } else {
                            v21 = 0x0000000au & v15; // 00838
                            if (0x0000000au == v21) { // 00840
                                v21 = 0x00000010u | v15; // 00844
                                vcc = (0.0f < asfloat(v28)); // 00848
                                v3 = select(vcc, v21, v15); // 0084c
                            } else {
                                v26 = 0x00008040u & v15; // 00858
                                v21 = 0x00000000u; // 00860
                                if (0x00008040u != v26) { // 00870
                                    v21 = 0x00001000u & v15; // 00874
                                    if (0x00000000u == v21) { // 00884
                                        v21 = 0x00000010u & v15; // 00888
                                        if (0x00000000u == v21) { // 00894
                                            v26 = 0x00004201u & v15; // 00898
                                            v21 = 0x00000000u; // 008a0
                                            v3 = v15; // 008a4
                                            if (0x00000000u == v26) { // 008ac
                                                vcc = (0x00000000u != v15); // 008b0
                                                m0 = (0.0f < asfloat(v28)); // 008b4
                                                v3 = 0x00000010u | v15; // 008bc
                                                vcc = and(m0, vcc); scc = vcc; // 008c0
                                                v21 = select(vcc, v28, 0x00000000u); // 008c4
                                                v3 = select(vcc, v3, v15); // 008c8
                                            }
                                        } else {
                                            if (0x0000001bu == v3) { // 008dc
                                                v3 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v28))); // 008e0
                                                v3 = uint(asfloat(v3)); // 008e8
                                                v3 = bfe_u32(v3, 0x00000004u, 0x00000004u); // 008ec
                                                v3 = asuint(float(v3 & 0xffu)); // 008f4
                                                v31 = asuint(mul_legacy(asfloat(0x3d888889u), asfloat(v3))); // 008f8
                                            }
                                            v3 = v15; // 00904
                                            v21 = v31; // 00908
                                        }
                                    } else {
                                        v3 = 0x00020010u & v15; // 00918
                                        v21 = 0x00000000u; // 00920
                                        if (0x00020010u == v3) { // 00928
                                            v3 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v28))); // 00930
                                            v3 = uint(asfloat(v3)); // 00938
                                            v3 = bfe_u32(v3, 0x00000004u, 0x00000004u); // 0093c
                                            v3 = asuint(float(v3 & 0xffu)); // 00944
                                            v21 = asuint(mul_legacy(asfloat(0x3d888889u), asfloat(v3))); // 00948
                                        }
                                        v3 = v15; // 00954
                                    }
                                    v15 = v3; // 0095c
                                }
                                v3 = v15; // 00964
                                v31 = v21; // 00968
                            }
                        }
                        v15 = v3; // 00970
                        v21 = v31; // 00974
                    }
                }
            } else {
                v3 = asuint(float(v14)); // 0099c
                v28 = asuint(float(v19)); // 009a0
                v39 = 0x00002000u & v15; // 009a4
                v28 = asuint(fmad(asfloat(s48), asfloat(v3), asfloat(v28))); // 009ac
                v3 = uint(asfloat(v28)); // 009b0
                v28 = v3 >> (0x00000005u & 31u); // 009b4
                v3 = 0x00000001u << (v3 & 31u); // 009b8
                { float4 t = tex(e_0_480).Load(int3(int(v19), int(v14), 0)); v31 = asuint(t.x); v32 = asuint(t.y); v33 = asuint(t.z); v34 = asuint(t.w); } // 009c4
                v40 = typed_x(e_0_a0, v28); // 009d8
                { float4 t = tex(e_0_740).Load(int3(int(v19), int(v14), 0)); v35 = asuint(t.x); v36 = asuint(t.y); v37 = asuint(t.z); v38 = asuint(t.w); } // 009e0
                v28 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v31))); // 009f0
                v31 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v32))); // 009f8
                v32 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v33))); // 00a00
                v3 = v3 & v40; // 00a0c
                v28 = uint(asfloat(v28)); // 00a10
                v31 = uint(asfloat(v31)); // 00a14
                v32 = uint(asfloat(v32)); // 00a18
                v28 = (v31 << (0x00000008u & 31u)) | v28; // 00a1c
                v31 = (v32 << (0x00000010u & 31u)) | v28; // 00a24
                v28 = 0x00000fffu & v28; // 00a2c
                v31 = bfe_u32(v31, 0x0000000cu, 0x0000000cu); // 00a34
                v28 = asuint(float(v28)); // 00a3c
                v31 = asuint(float(v31)); // 00a40
                v28 = asuint(fmad(asfloat(0x3a000801u), asfloat(v28), -1.0f)); // 00a44
                v31 = asuint(fmad(asfloat(0x3a000801u), asfloat(v31), -1.0f)); // 00a50
                v32 = asuint(fsub(1.0f, abs(asfloat(v28)))); // 00a5c
                vcc = (0.0f <= asfloat(v31)); // 00a64
                v41 = asuint(fsub(asfloat(v32), abs(asfloat(v31)))); // 00a68
                v32 = asuint(saturate(vmax(fneg(asfloat(v41)), fneg(asfloat(v41))))); // 00a70
                v33 = select(vcc, asuint(fneg(asfloat(v32))), v32); // 00a78
                vcc = (0.0f <= asfloat(v28)); // 00a80
                v31 = asuint(fadd(asfloat(v33), asfloat(v31))); // 00a84
                v32 = select(vcc, asuint(fneg(asfloat(v32))), v32); // 00a88
                v33 = asuint(fsub(1.0f, asfloat(v34))); // 00a90
                v28 = asuint(fadd(asfloat(v32), asfloat(v28))); // 00a94
                v32 = asuint(mul_legacy(asfloat(v31), asfloat(v31))); // 00a98
                v32 = asuint(fmad(asfloat(v28), asfloat(v28), asfloat(v32))); // 00a9c
                v32 = asuint(fmad(asfloat(v41), asfloat(v41), asfloat(v32))); // 00aa0
                v42 = asuint(rsq_(asfloat(v32))); // 00aa4
                v32 = asuint(mul_legacy(asfloat(v28), asfloat(v42))); // 00aa8
                v28 = asuint(mul_legacy(asfloat(v31), asfloat(v42))); // 00aac
                v31 = asuint(mul_legacy(asfloat(v42), asfloat(v41))); // 00ab0
                if (0x00000000u == v39) { // 00ab8
                    v34 = v15 >> (0x0000000au & 31u); // 00abc
                    v39 = 0x00000000u; // 00ac0
                    v38 = 0x00000001u & v34; // 00acc
                    v34 = 0x00000000u; // 00ad0
                    if (0x00000001u == v38) { // 00ad8
                        v21 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v21))); // 00adc
                        v41 = 0x00000000u; // 00aec
                        v43 = 0x3f800000u; // 00af0
                        v46 = v6; // 00af4
                        v34 = uint(asfloat(v21)); // 00af8
                        v21 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v35))); // 00afc
                        v35 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v36))); // 00b04
                        v40 = v43; // 00b0c
                        v39 = v41; // 00b10
                        v34 = bfe_u32(v34, 0x00000006u, 0x00000001u); // 00b14
                        v21 = uint(asfloat(v21)); // 00b1c
                        v36 = uint(asfloat(v35)); // 00b20
                        v38 = v41; // 00b24
                        v44 = v41; // 00b28
                        v42 = v41; // 00b2c
                        v45 = v43; // 00b30
                        v35 = v36 << (0x00000008u & 31u); // 00b34
                        v47 = v8; // 00b38
                        v48 = v7; // 00b3c
                        v35 = (v35 & 0x00000700u) | v21; // 00b44
                        v21 = 0x00000008u & v36; // 00b50
                        v36 = v41; // 00b54
                        vcc = (0x00000000u == v21); // 00b58
                        v21 = select(vcc, v37, 0x00000000u); // 00b5c
                        if (0x000007ffu != v35) { // 00b68
                            v46 = v6; // 00b74
                            v47 = v8; // 00b78
                            v48 = v7; // 00b7c
                            { uint2 w = raw_at(e_0_1e0, sh_0_1e0, v35 * 32u); v49 = view_dword(w, 0u); v50 = view_dword(w, 1u); v51 = view_dword(w, 2u); } // 00b88
                            { uint2 w = raw_at(e_0_1e0, sh_0_1e0, (v35 * 32u + 12u)); v38 = view_dword(w, 0u); v39 = view_dword(w, 1u); v40 = view_dword(w, 2u); } // 00b90
                            v36 = asuint(mul_legacy(asfloat(v50), asfloat(v39))); // 00b9c
                            v36 = asuint(fmad(asfloat(v49), asfloat(v38), asfloat(v36))); // 00ba0
                            v36 = asuint(fmad(asfloat(v51), asfloat(v40), asfloat(v36))); // 00ba4
                            v41 = asuint(fmad(asfloat(v39), fneg(asfloat(v36)), asfloat(v50))); // 00ba8
                            v43 = asuint(fmad(asfloat(v38), fneg(asfloat(v36)), asfloat(v49))); // 00bb0
                            v36 = asuint(fmad(asfloat(v40), fneg(asfloat(v36)), asfloat(v51))); // 00bb8
                            v42 = asuint(mul_legacy(asfloat(v41), asfloat(v41))); // 00bc0
                            v42 = asuint(fmad(asfloat(v43), asfloat(v43), asfloat(v42))); // 00bc4
                            v42 = asuint(fmad(asfloat(v36), asfloat(v36), asfloat(v42))); // 00bc8
                            v44 = asuint(rsq_(asfloat(v42))); // 00bcc
                            v45 = asuint(mul_legacy(asfloat(v43), asfloat(v44))); // 00bd0
                            v43 = asuint(mul_legacy(asfloat(v40), asfloat(v49))); // 00bd4
                            v42 = asuint(mul_legacy(asfloat(v41), asfloat(v44))); // 00bd8
                            v41 = asuint(mul_legacy(asfloat(v39), asfloat(v51))); // 00bdc
                            v36 = asuint(mul_legacy(asfloat(v36), asfloat(v44))); // 00be0
                            v43 = asuint(fmad(asfloat(v38), asfloat(v51), fneg(asfloat(v43)))); // 00be4
                            v41 = asuint(fmad(asfloat(v40), asfloat(v50), fneg(asfloat(v41)))); // 00bec
                            v50 = asuint(mul_legacy(asfloat(v38), asfloat(v50))); // 00bf4
                            v44 = asuint(mul_legacy(asfloat(v43), asfloat(v43))); // 00bf8
                            v49 = asuint(fmad(asfloat(v39), asfloat(v49), fneg(asfloat(v50)))); // 00bfc
                            v44 = asuint(fmad(asfloat(v41), asfloat(v41), asfloat(v44))); // 00c04
                            v44 = asuint(fmad(asfloat(v49), asfloat(v49), asfloat(v44))); // 00c08
                            v50 = asuint(rsq_(asfloat(v44))); // 00c0c
                            v44 = asuint(mul_legacy(asfloat(v41), asfloat(v50))); // 00c10
                            v43 = asuint(mul_legacy(asfloat(v43), asfloat(v50))); // 00c14
                            v41 = asuint(mul_legacy(asfloat(v49), asfloat(v50))); // 00c18
                            if (1.0f > asfloat(v37)) { // 00c20
                                { uint2 w = cbv_at(e_0_840, 0x38u); s42 = view_dword(w, 0u); s43 = view_dword(w, 1u); } // 00c24
                                v37 = asuint(fsub(1.0f, asfloat(v37))); // 00c4c
                                v46 = asuint(mul_legacy(asfloat(s43), asfloat(v26))); // 00c54
                                v47 = asuint(mul_legacy(asfloat(s43), asfloat(v27))); // 00c58
                                { float4 t = tex(e_0_2c0).SampleLevel(SAMPLER_00000000_00c00000_18500000_00000000, float2(asfloat(v46), asfloat(v47)), 0.0f); v46 = asuint(t.x); v47 = asuint(t.y); } // 00c5c
                                v47 = asuint(fmad(asfloat(v47), 2.0f, -1.0f)); // 00c6c
                                v46 = asuint(fmad(asfloat(v46), 2.0f, -1.0f)); // 00c74
                                v47 = asuint(mul_legacy(asfloat(s42), asfloat(v47))); // 00c7c
                                v46 = asuint(mul_legacy(asfloat(s42), asfloat(v46))); // 00c80
                                v48 = asuint(mul_legacy(asfloat(v47), asfloat(v43))); // 00c84
                                v49 = asuint(mul_legacy(asfloat(v47), asfloat(v44))); // 00c88
                                v47 = asuint(mul_legacy(asfloat(v47), asfloat(v41))); // 00c8c
                                v48 = asuint(fmad(asfloat(v46), asfloat(v42), asfloat(v48))); // 00c90
                                v49 = asuint(fmad(asfloat(v46), asfloat(v45), asfloat(v49))); // 00c94
                                v47 = asuint(fmad(asfloat(v46), asfloat(v36), asfloat(v47))); // 00c98
                                v50 = asuint(fmad(asfloat(v48), asfloat(v37), asfloat(v8))); // 00c9c
                                v46 = asuint(fmad(asfloat(v49), asfloat(v37), asfloat(v7))); // 00ca4
                                v37 = asuint(fmad(asfloat(v47), asfloat(v37), asfloat(v6))); // 00cac
                                v48 = asuint(mul_legacy(asfloat(v50), asfloat(v50))); // 00cb4
                                v48 = asuint(fmad(asfloat(v46), asfloat(v46), asfloat(v48))); // 00cb8
                                v48 = asuint(fmad(asfloat(v37), asfloat(v37), asfloat(v48))); // 00cbc
                                v49 = asuint(rsq_(asfloat(v48))); // 00cc0
                                v48 = asuint(mul_legacy(asfloat(v46), asfloat(v49))); // 00cc4
                                v47 = asuint(mul_legacy(asfloat(v50), asfloat(v49))); // 00cc8
                                v46 = asuint(mul_legacy(asfloat(v37), asfloat(v49))); // 00ccc
                            }
                        }
                        v28 = asuint(fsub(asfloat(v28), asfloat(v47))); // 00cd4
                        v32 = asuint(fsub(asfloat(v32), asfloat(v48))); // 00cd8
                        vcc = (0x000007ffu != v35); // 00cdc
                        m0 = (asfloat(0x3ca0a0a1u) < asfloat(v21)); // 00ce4
                        v35 = 0x00000001u | v15; // 00cf0
                        v47 = asuint(fmad(asfloat(v28), asfloat(v33), asfloat(v47))); // 00cf4
                        v28 = asuint(fsub(asfloat(v31), asfloat(v46))); // 00cf8
                        v48 = asuint(fmad(asfloat(v32), asfloat(v33), asfloat(v48))); // 00cfc
                        m0 = and(m0, vcc); scc = m0; // 00d00
                        v31 = asuint(mul_legacy(asfloat(v47), asfloat(v47))); // 00d04
                        v46 = asuint(fmad(asfloat(v28), asfloat(v33), asfloat(v46))); // 00d08
                        v31 = asuint(fmad(asfloat(v48), asfloat(v48), asfloat(v31))); // 00d0c
                        v31 = asuint(fmad(asfloat(v46), asfloat(v46), asfloat(v31))); // 00d10
                        v31 = asuint(rsq_(asfloat(v31))); // 00d14
                        v32 = asuint(mul_legacy(asfloat(v31), asfloat(v48))); // 00d18
                        v28 = asuint(mul_legacy(asfloat(v31), asfloat(v47))); // 00d1c
                        v31 = asuint(mul_legacy(asfloat(v31), asfloat(v46))); // 00d20
                        if (m0) { // 00d28
                            v27 = asuint(fmad(asfloat(v27), 2.0f, -1.0f)); // 00d2c
                            v26 = asuint(fmad(asfloat(v26), 2.0f, -1.0f)); // 00d34
                            { uint2 w = cbv_at(e_0_840, 0x50u); s0 = view_dword(w, 0u); s1 = view_dword(w, 1u); s2 = view_dword(w, 2u); s3 = view_dword(w, 3u); } // 00d40
                            v35 = 0x00000805u | v15; // 00d48
                            { uint2 w = cbv_at(e_0_840, 0x40u); s10 = view_dword(w, 0u); } // 00d50
                            v30 = asuint(mul_legacy(asfloat(v27), asfloat(v27))); // 00d58
                            v37 = asuint(mul_legacy(asfloat(v42), asfloat(v26))); // 00d5c
                            v15 = asuint(mul_legacy(asfloat(v45), asfloat(v26))); // 00d60
                            v30 = asuint(fmad(asfloat(v26), asfloat(v26), asfloat(v30))); // 00d64
                            v37 = asuint(fmad(asfloat(v43), asfloat(v27), asfloat(v37))); // 00d68
                            v26 = asuint(mul_legacy(asfloat(v36), asfloat(v26))); // 00d6c
                            v15 = asuint(fmad(asfloat(v44), asfloat(v27), asfloat(v15))); // 00d70
                            v30 = asuint(sqrt_(asfloat(v30))); // 00d74
                            v42 = asuint(mul_legacy(asfloat(v37), asfloat(v37))); // 00d78
                            v26 = asuint(fmad(asfloat(v41), asfloat(v27), asfloat(v26))); // 00d7c
                            v42 = asuint(fmad(asfloat(v15), asfloat(v15), asfloat(v42))); // 00d80
                            v30 = asuint(saturate(mul_legacy(asfloat(s0), asfloat(v30)))); // 00d88
                            v42 = asuint(fmad(asfloat(v26), asfloat(v26), asfloat(v42))); // 00d90
                            v30 = asuint(log2_(asfloat(v30))); // 00d94
                            v27 = asuint(rsq_(asfloat(v42))); // 00d98
                            v30 = asuint(mul_legacy(asfloat(s2), asfloat(v30))); // 00d9c
                            v15 = asuint(fmad(fneg(asfloat(v15)), asfloat(v27), fneg(asfloat(v38)))); // 00da0
                            v30 = asuint(exp2_(asfloat(v30))); // 00da8
                            v26 = asuint(fmad(fneg(asfloat(v26)), asfloat(v27), fneg(asfloat(v40)))); // 00dac
                            v36 = asuint(mul_legacy(asfloat(s1), asfloat(v15))); // 00db4
                            v38 = asuint(fmad(asfloat(s1), asfloat(v15), asfloat(v38))); // 00db8
                            v15 = asuint(fmad(fneg(asfloat(v37)), asfloat(v27), fneg(asfloat(v39)))); // 00dbc
                            v27 = asuint(mul_legacy(asfloat(s1), asfloat(v26))); // 00dc4
                            v40 = asuint(fmad(asfloat(s1), asfloat(v26), asfloat(v40))); // 00dc8
                            v38 = asuint(fmad(fneg(asfloat(v30)), asfloat(v36), asfloat(v38))); // 00dcc
                            v36 = asuint(mul_legacy(asfloat(s1), asfloat(v15))); // 00dd4
                            v39 = asuint(fmad(asfloat(s1), asfloat(v15), asfloat(v39))); // 00dd8
                            v40 = asuint(fmad(fneg(asfloat(v30)), asfloat(v27), asfloat(v40))); // 00ddc
                            v39 = asuint(fmad(fneg(asfloat(v30)), asfloat(v36), asfloat(v39))); // 00de4
                            v30 = s10; // 00dec
                            v15 = asuint(mul_legacy(asfloat(v39), asfloat(v39))); // 00df0
                            v15 = asuint(fmad(asfloat(v38), asfloat(v38), asfloat(v15))); // 00df4
                            v15 = asuint(fmad(asfloat(v40), asfloat(v40), asfloat(v15))); // 00df8
                            v15 = asuint(rsq_(asfloat(v15))); // 00dfc
                            v26 = asuint(fmad(asfloat(v38), asfloat(v15), fneg(asfloat(v7)))); // 00e00
                            v7 = asuint(fmad(asfloat(v26), asfloat(v21), asfloat(v7))); // 00e08
                            v26 = asuint(fmad(asfloat(v39), asfloat(v15), fneg(asfloat(v8)))); // 00e0c
                            v15 = asuint(fmad(asfloat(v40), asfloat(v15), fneg(asfloat(v6)))); // 00e14
                            v8 = asuint(fmad(asfloat(v26), asfloat(v21), asfloat(v8))); // 00e1c
                            v6 = asuint(fmad(asfloat(v15), asfloat(v21), asfloat(v6))); // 00e20
                            v26 = asuint(mul_legacy(asfloat(v8), asfloat(v8))); // 00e24
                            v26 = asuint(fmad(asfloat(v7), asfloat(v7), asfloat(v26))); // 00e28
                            v26 = asuint(fmad(asfloat(v6), asfloat(v6), asfloat(v26))); // 00e2c
                            v21 = asuint(rsq_(asfloat(v26))); // 00e30
                            v7 = asuint(mul_legacy(asfloat(v7), asfloat(v21))); // 00e34
                            v8 = asuint(mul_legacy(asfloat(v8), asfloat(v21))); // 00e38
                            v6 = asuint(mul_legacy(asfloat(v6), asfloat(v21))); // 00e3c
                        }
                        v39 = v33; // 00e44
                        v15 = v35; // 00e48
                    }
                    v21 = 0x00000000u; // 00e50
                } else {
                    v26 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v35))); // 00e60
                    vcc = (0x00000000u != v3); // 00e68
                    v15 = 0x00000010u | v15; // 00e6c
                    v34 = 0x00000000u; // 00e70
                    v27 = uint(asfloat(v26)); // 00e78
                    v26 = select(vcc, v33, 0x00000000u); // 00e7c
                    v27 = (v27 & 0x00000080u) | v3; // 00e80
                    { bool _p = (0x00000000u != v27); uint _t21 = uint(asfloat(asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v21)))));
                      v21 = select(_p, _t21, v21); v34 = select(_p, bfe_u32(_t21, 0x00000006u, 0x00000001u), v34); } // 00e8c..00e9c
                    v39 = 0x00000000u; // 00ea8
                    if (vcc) { // 00eb0
                        v21 = asuint(fsub(asfloat(v28), asfloat(v8))); // 00eb4
                        v27 = asuint(fsub(asfloat(v32), asfloat(v7))); // 00eb8
                        v28 = asuint(fsub(asfloat(v31), asfloat(v6))); // 00ebc
                        v39 = v33; // 00ec0
                        v21 = asuint(fmad(asfloat(v26), asfloat(v21), asfloat(v8))); // 00ec4
                        v27 = asuint(fmad(asfloat(v26), asfloat(v27), asfloat(v7))); // 00ecc
                        v26 = asuint(fmad(asfloat(v26), asfloat(v28), asfloat(v6))); // 00ed4
                        v31 = asuint(mul_legacy(asfloat(v21), asfloat(v21))); // 00edc
                        v31 = asuint(fmad(asfloat(v27), asfloat(v27), asfloat(v31))); // 00ee0
                        v31 = asuint(fmad(asfloat(v26), asfloat(v26), asfloat(v31))); // 00ee4
                        v31 = asuint(rsq_(asfloat(v31))); // 00ee8
                        v32 = asuint(mul_legacy(asfloat(v31), asfloat(v27))); // 00eec
                        v28 = asuint(mul_legacy(asfloat(v31), asfloat(v21))); // 00ef0
                        v31 = asuint(mul_legacy(asfloat(v31), asfloat(v26))); // 00ef4
                    }
                    v21 = v38; // 00efc
                }
                v3 = (v15 & 0x00000400u) | v3; // 00f04
                m0 = (0x00000000u != v34); // 00f10
                vcc = (0x00000000u != v3); // 00f18
                m0 = and(vcc, m0); scc = m0; // 00f1c
                if (m0) { // 00f24
                    v3 = asuint(fsub(asfloat(v28), asfloat(v8))); // 00f28
                    v26 = asuint(fsub(asfloat(v32), asfloat(v7))); // 00f2c
                    v8 = asuint(fmad(asfloat(v39), asfloat(v3), asfloat(v8))); // 00f30
                    v3 = asuint(fsub(asfloat(v31), asfloat(v6))); // 00f34
                    v7 = asuint(fmad(asfloat(v39), asfloat(v26), asfloat(v7))); // 00f38
                    v26 = asuint(mul_legacy(asfloat(v8), asfloat(v8))); // 00f3c
                    v6 = asuint(fmad(asfloat(v39), asfloat(v3), asfloat(v6))); // 00f40
                    v26 = asuint(fmad(asfloat(v7), asfloat(v7), asfloat(v26))); // 00f44
                    v26 = asuint(fmad(asfloat(v6), asfloat(v6), asfloat(v26))); // 00f48
                    v3 = asuint(rsq_(asfloat(v26))); // 00f4c
                    v7 = asuint(mul_legacy(asfloat(v3), asfloat(v7))); // 00f50
                    v8 = asuint(mul_legacy(asfloat(v3), asfloat(v8))); // 00f54
                    v6 = asuint(mul_legacy(asfloat(v3), asfloat(v6))); // 00f58
                }
            }
            v31 = v21; // 00f60
        }
        v26 = 0x00000000u; // 00f68
        v21 = 0x00000007u & v10; // 00f6c
        v3 = v26; // 00f74
        if (0x00000007u != v21) { // 00f7c
            v3 = 0x00000490u & v15; // 00f90
            if (0x00000000u == v3) { // 00fa0 (Half 1 vs Half 2)
                { uint2 w = raw_const(e_1_0, sh_1_0, 0x110u); s0 = view_dword(w, 0u); s1 = view_dword(w, 1u); s2 = view_dword(w, 2u); s3 = view_dword(w, 3u); } // 00fa8
                v26 = 0x00000000u; // 00fb0
                v3 = asuint(mul_legacy(asfloat(s1), asfloat(v8))); // 00fbc
                v3 = asuint(fmad(asfloat(v7), fneg(asfloat(s0)), fneg(asfloat(v3)))); // 00fc0
                v3 = asuint(fmad(fneg(asfloat(v6)), asfloat(s2), asfloat(v3))); // 00fc8
                v27 = asuint(fadd(asfloat(0x3c23d70au), asfloat(v3))); // 00fd0
                v3 = v26; // 00fd8
                if (0.0f <= asfloat(v27)) { // 00fe0
                    { float4 t = tex(e_0_4a0).Load(int3(int(v19), int(v14), 0)); v26 = asuint(t.x); } // 00ff0
                    v27 = v15 >> (0x00000006u & 31u); // 00ffc
                    { uint2 w = cbv_at(e_1_120, 0x30u); s56 = view_dword(w, 0u); s57 = view_dword(w, 1u); s58 = view_dword(w, 2u); s59 = view_dword(w, 3u); } // 01000
                    { uint2 w = cbv_at(e_1_120, 0x118u); s33 = view_dword(w, 0u); } // 01008
                    vcc = (0.0f == asfloat(v30)); // 01010
                    v3 = 0x3f800000u; // 01014
                    v27 = 0x00000001u & v27; // 01018
                    m0 = (0x00000001u == v27); // 0101c
                    vcc = and(vcc, m0); scc = vcc; // 01024
                    s2 = s33 >> (0x00000001u & 31u); scc = (s2 != 0u); // 0102c
                    s2 = 0x00000001u & s2; scc = (s2 != 0u); // 01030
                    scc = (s2 == 0x00000001u); // 01034
                    m20 = scc; // 01038
                    v26 = asuint(fsub(asfloat(v29), asfloat(v26))); // 01040
                    v26 = asuint(rcp_(asfloat(v26))); // 01044
                    v26 = asuint(mul_legacy(asfloat(s32), asfloat(v26))); // 01048
                    v26 = select(vcc, v26, v2); // 0104c
                    vcc = !m64; scc = vcc; // 01050
                    v27 = asuint(fadd(asfloat(0xc2960000u), asfloat(v26))); // 01054
                    v27 = asuint(saturate(mul_legacy(asfloat(0x3dcccccdu), asfloat(v27)))); // 0105c
                    v27 = select(m20, v27, 0x3f800000u); // 01068
                    if (vcc) { // 01070
                        v3 = asuint(fmad(asfloat(v26), asfloat(v24), asfloat(s56))); // 01084
                        v24 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(s57))); // 0108c
                        v25 = asuint(fmad(asfloat(v26), asfloat(v25), asfloat(s58))); // 01094
                        v23 = 0x00000000u; // 0109c
                        v30 = 0x3f800000u; // 010a0
                        { uint2 w = raw_const(e_0_120, sh_0_120, 0x244u); s22 = view_dword(w, 0u); s23 = view_dword(w, 1u); } // 010a8
                        { uint2 w = cbv_at(e_1_e0, 0x210u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); s10 = view_dword(w, 2u); s11 = view_dword(w, 3u); s12 = view_dword(w, 4u); s13 = view_dword(w, 5u); s14 = view_dword(w, 6u); s15 = view_dword(w, 7u); } // 010b0
                        { uint2 w = cbv_at(e_1_e0, 0x230u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 010b8
                        v28 = asuint(mul_legacy(asfloat(s8), asfloat(v3))); // 010c4
                        v29 = asuint(mul_legacy(asfloat(s12), asfloat(v3))); // 010c8
                        v3 = asuint(mul_legacy(asfloat(s16), asfloat(v3))); // 010cc
                        v28 = asuint(fmad(asfloat(s9), asfloat(v24), asfloat(v28))); // 010d0
                        v29 = asuint(fmad(asfloat(s13), asfloat(v24), asfloat(v29))); // 010d4
                        v3 = asuint(fmad(asfloat(s17), asfloat(v24), asfloat(v3))); // 010d8
                        v28 = asuint(fmad(asfloat(s10), asfloat(v25), asfloat(v28))); // 010dc
                        v29 = asuint(fmad(asfloat(s14), asfloat(v25), asfloat(v29))); // 010e0
                        v3 = asuint(fmad(asfloat(s18), asfloat(v25), asfloat(v3))); // 010e4
                        v28 = asuint(fadd(asfloat(s11), asfloat(v28))); // 010e8
                        v29 = asuint(fadd(asfloat(s15), asfloat(v29))); // 010ec
                        v3 = asuint(fadd(asfloat(s19), asfloat(v3))); // 010f0
                        v24 = asuint(fmad(asfloat(v28), 2.0f, -1.0f)); // 010f4
                        v25 = asuint(fmad(asfloat(v29), 2.0f, -1.0f)); // 010fc
                        m0 = (abs(asfloat(v24)) <= 1.0f); // 01108
                        m2 = (abs(asfloat(v25)) <= 1.0f); // 01110
                        v32 = 0x7fffffffu & v24; // 01118
                        v33 = 0x7fffffffu & v25; // 01120
                        v24 = v23; // 01128
                        v25 = v23; // 0112c
                        m0 = and(m0, m2); scc = m0; // 01130
                        if (m0) { // 01138
                            v23 = 0x3f800000u; // 01144
                            { float4 t = tex(e_0_4e0).SampleLevel(SAMPLER_00000092_00c00000_14500000_00000000, float2(asfloat(v28), asfloat(v29)), asfloat(v23)); v23 = asuint(t.x); v24 = asuint(t.y); v25 = asuint(t.z); } // 01164
                            v28 = asuint(vmax(asfloat(v32), asfloat(v33))); // 01170
                            v28 = asuint(fadd(asfloat(0xbf666666u), asfloat(v28))); // 01174
                            v30 = asuint(saturate(mul_legacy(asfloat(0x41200000u), asfloat(v28)))); // 0117c
                        }
                        v3 = asuint(fmad(asfloat(v24), asfloat(v3), fneg(asfloat(v23)))); // 01190
                        v3 = asuint(vmax(0.0f, asfloat(v3))); // 01198
                        v3 = asuint(vmin(asfloat(v25), asfloat(v3))); // 0119c
                        v3 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v3))); // 011a0
                        v3 = asuint(exp2_(asfloat(v3))); // 011a8
                        v3 = asuint(saturate(fadd(asfloat(v3), asfloat(s23)))); // 011ac
                        v23 = asuint(fsub(asfloat(s22), asfloat(v3))); // 011b4
                        v3 = asuint(fmad(asfloat(v23), asfloat(v30), asfloat(v3))); // 011b8
                    }
                    v9 = uint(int(asfloat(v9))); // 011c4
                    v20 = uint(int(asfloat(v20))); // 011c8
                    vcc = (0x00000000u == v21); // 011d4
                    s23 = s33 & 0x00000002u; scc = (s23 != 0u); // 011d8
                    v9 = 0x0000003fu & v9; // 011dc
                    v23 = 0x0000003fu & v20; // 011e0
                    v20 = 0x00000000u; // 011e4
                    { float4 t = tex_array(e_0_5e0).Load(int4(int(v9), int(v23), int(v20), 0)); v9 = asuint(t.x); } // 011ec
                    { uint2 w = raw_const(e_0_140, sh_0_140, 0x5f0u); s22 = view_dword(w, 0u); } // 011f8
                    s0 = s22 & 0x0000003fu; scc = (s0 != 0u); // 01204
                    v23 = asuint(float(s0 & 0xffu)); // 01208
                    m0 = (0.0f < asfloat(v31)); // 0120c
                    m2 = and(vcc, m0); scc = m2; // 01214
                    v9 = asuint(fmad(asfloat(0x3f1e377au), asfloat(v23), asfloat(v9))); // 0121c
                    v9 = asuint(fract_(asfloat(v9))); // 01224
                    if (m2) { // 0122c
                        { uint2 w = raw_at(e_0_260, sh_0_260, (v22 * 48u + 12u)); v20 = view_dword(w, 0u); } // 0123c
                        v20 = v20 >> (0x00000010u & 31u); // 01254
                        { uint2 w = raw_at(e_0_60, sh_0_60, (v20 * 32u + 24u)); v20 = view_dword(w, 0u); } // 0125c
                        v20 = bfe_u32(v20, 0x00000014u, 0x00000001u); // 01268
                    }
                    v22 = 0x3f800000u; // 01274
                    if (0x00000000u != v20) { // 01280
                        { uint2 w = raw_const(e_1_0, sh_1_0, 0x110u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); s10 = view_dword(w, 2u); s11 = view_dword(w, 3u); } // 01284
                        v20 = asuint(mul_legacy(asfloat(s9), asfloat(v8))); // 01290
                        v20 = asuint(fmad(asfloat(s8), asfloat(v7), asfloat(v20))); // 01294
                        v20 = asuint(fmad(asfloat(s10), asfloat(v6), asfloat(v20))); // 01298
                        v20 = asuint(saturate(mul_legacy(asfloat(0x40a00000u), asfloat(v20)))); // 0129c
                        v22 = asuint(fadd(fmul(-2.0f, asfloat(v20)), asfloat(0x40400000u))); // 012a8
                        v20 = asuint(mul_legacy(asfloat(v20), asfloat(v20))); // 012b0
                        v22 = asuint(saturate(fmad(fneg(asfloat(v20)), asfloat(v22), 1.0f))); // 012b4
                    }
                    v3 = asuint(mul_legacy(asfloat(v22), asfloat(v3))); // 012c0
                    vcc = (asfloat(0x38d1b717u) < asfloat(v22)); // 012c4
                    v3 = select(vcc, v3, v22); // 012d0
                    do_half1_final = true;
                    if (asfloat(0x38d1b717u) < asfloat(v3)) { // 012dc
                        v20 = asuint(fsub(1.0f, asfloat(v27))); // 012e0
                        vcc = !m62; scc = vcc; // 012e4
                        if (vcc) { // 012e8
                            v22 = select(m20, 0x00000000u, v20); // 012f4
                            scc = (s23 == 0x00000000u); // 012fc
                            if (scc) { // 01300
                                { uint2 w = raw_const(e_0_140, sh_0_140, 0x5fcu); s2 = view_dword(w, 0u); s3 = view_dword(w, 1u); } // 01304
                                v23 = s2 + v19; // 01310
                                v24 = s3 + v14; // 01314
                                v23 = asuint(float(v23)); // 0131c
                                v24 = asuint(float(v24)); // 01320
                                v23 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v23))); // 01324
                                v24 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v24))); // 0132c
                                v25 = asuint(fract_(asfloat(v23))); // 01334
                                vcc = (asfloat(v23) >= fneg(asfloat(v23))); // 01338
                                v23 = select(vcc, v25, asuint(fneg(asfloat(v25)))); // 01340
                                v25 = asuint(fract_(asfloat(v24))); // 01348
                                vcc = (asfloat(v24) >= fneg(asfloat(v24))); // 0134c
                                v23 = asuint(mul_legacy(asfloat(0x40400000u), asfloat(v23))); // 01354
                                v24 = select(vcc, v25, asuint(fneg(asfloat(v25)))); // 0135c
                                v23 = asuint(fmad(asfloat(0x41100000u), asfloat(v24), asfloat(v23))); // 01364
                                v23 = uint(int(asfloat(v23))); // 0136c
                                v23 = s22 + v23; // 01370
                                v24 = mul_hi_u32(0x38e38e39u, v23); // 01374
                                v24 = v24 >> (0x00000001u & 31u); // 01380
                                v24 = (v24 << (0x00000003u & 31u)) + v24; // 01384
                                v24 = v23 - v24; // 0138c
                                v23 = 0x3f666666u; // 01390
                                { uint _j = bfe_u32(0x18476352u, 0x0000001cu & ((v24 << 2u) + 0x0000001cu), 4u);
                                  v23 = select(0x00000000u != v24, asuint(mul_legacy(asfloat(0x3dcccccdu), float(_j & 0xffu))), v23); } // 01398
                                v24 = asuint(mul_legacy(0.5f, asfloat(v23))); // 013c4
                                v25 = asuint(float(v19)); // 013c8
                                v19 = v19 >> (0x00000001u & 31u); // 013d4
                                v24 = asuint(trunc_(asfloat(v24))); // 013d8
                                v28 = v25; // 013dc
                                v30 = v25; // 013e0
                                v23 = asuint(fmad(asfloat(v23), 0.5f, fneg(asfloat(v24)))); // 013e4
                                v24 = asuint(float(v14)); // 013ec
                                v14 = v14 >> (0x00000001u & 31u); // 013f0
                                v27 = asuint(sin_turns(asfloat(v23))); // 013f4
                                v29 = v24; // 013f8
                                v31 = v24; // 013fc
                                v23 = asuint(cos_turns(asfloat(v23))); // 01400
                                v30 = asuint(fmad(asfloat(0x3f866666u), asfloat(v27), asfloat(v30))); // 01404
                                v29 = asuint(fmad(asfloat(0x3f866666u), asfloat(v27), asfloat(v29))); // 0140c
                                v24 = asuint(fmad(asfloat(0xbf866666u), asfloat(v27), asfloat(v24))); // 01414
                                v31 = asuint(fmad(asfloat(0x3f866666u), asfloat(v23), asfloat(v31))); // 0141c
                                v28 = asuint(fmad(asfloat(0xbf866666u), asfloat(v23), asfloat(v28))); // 01424
                                v25 = asuint(fmad(asfloat(0x3f866666u), asfloat(v23), asfloat(v25))); // 0142c
                                v27 = uint(asfloat(v29)); // 01434
                                v24 = uint(asfloat(v24)); // 01438
                                v29 = uint(asfloat(v31)); // 0143c
                                v23 = uint(asfloat(v28)); // 01440
                                v28 = uint(asfloat(v30)); // 01444
                                v25 = uint(asfloat(v25)); // 01448
                                v27 = v27 >> (0x00000001u & 31u); // 0144c
                                v29 = v29 >> (0x00000001u & 31u); // 01450
                                v23 = v23 >> (0x00000001u & 31u); // 01454
                                v28 = v28 >> (0x00000001u & 31u); // 01458
                                v24 = v24 >> (0x00000001u & 31u); // 0145c
                                v25 = v25 >> (0x00000001u & 31u); // 01460
                                { float4 t = tex(e_0_6a0).Load(int3(int(v23), int(v27), 0)); v30 = asuint(t.x); } // 01468
                                { float4 t = tex(e_0_6a0).Load(int3(int(v28), int(v29), 0)); v31 = asuint(t.x); } // 01474
                                { float4 t = tex(e_0_6a0).Load(int3(int(v25), int(v24), 0)); v32 = asuint(t.x); } // 01480
                                { float4 t = tex(e_0_6a0).Load(int3(int(v23), int(v24), 0)); v33 = asuint(t.x); } // 0148c
                                { uint4 t = tex_u(e_0_6e0).Load(int3(int(v28), int(v29), 0)); v28 = t.x; } // 01498
                                { uint4 t = tex_u(e_0_6e0).Load(int3(int(v23), int(v27), 0)); v27 = t.x; } // 014a4
                                { uint4 t = tex_u(e_0_6e0).Load(int3(int(v25), int(v24), 0)); v25 = t.x; } // 014b0
                                { uint4 t = tex_u(e_0_6e0).Load(int3(int(v23), int(v24), 0)); v23 = t.x; } // 014bc
                                { uint4 t = tex_u(e_0_6e0).Load(int3(int(v19), int(v14), 0)); v14 = t.x; } // 014c8
                                v24 = asuint(rcp_(abs(asfloat(v30)))); // 014d8
                                v19 = asuint(rcp_(abs(asfloat(v31)))); // 014e4
                                v31 = asuint(float(v28 & 0xffu)); // 014f0
                                v28 = bfe_u32(v28, 0x0000000du, 0x00000001u); // 014f4
                                v34 = bfe_u32(v23, 0x0000000du, 0x00000001u); // 01500
                                v23 = asuint(float(v23 & 0xffu)); // 01508
                                v29 = asuint(rcp_(abs(asfloat(v32)))); // 0150c
                                v24 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v24), 1.0f)); // 01514
                                v32 = bfe_u32(v27, 0x0000000du, 0x00000001u); // 0151c
                                v28 = asuint(float(v28 & 0xffu)); // 01524
                                v23 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v23))); // 01528
                                v30 = asuint(rcp_(abs(asfloat(v33)))); // 01530
                                v19 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v19), 1.0f)); // 01538
                                m8 = (asfloat(0x3d99999au) > abs(asfloat(v24))); // 01540
                                v24 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v31))); // 0154c
                                v33 = bfe_u32(v25, 0x0000000du, 0x00000001u); // 01554
                                v32 = asuint(float(v32 & 0xffu)); // 0155c
                                m2 = (asfloat(0x3d99999au) > abs(asfloat(v19))); // 01560
                                v19 = asuint(float(v27 & 0xffu)); // 0156c
                                v27 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v29), 1.0f)); // 01570
                                v29 = select(m8, 0x3f800000u, 0x00000000u); // 01578
                                v26 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v30), 1.0f)); // 01580
                                v31 = select(m2, 0x3f800000u, 0x00000000u); // 01588
                                v25 = asuint(float(v25 & 0xffu)); // 01590
                                m2 = (asfloat(0x3d99999au) > abs(asfloat(v27))); // 01594
                                v19 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v19))); // 015a0
                                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v24))); // 015a8
                                v27 = asuint(fadd(asfloat(v29), asfloat(v31))); // 015ac
                                v28 = asuint(fadd(asfloat(v32), asfloat(v28))); // 015b0
                                v30 = select(m2, 0x3f800000u, 0x00000000u); // 015b4
                                m2 = (asfloat(0x3d99999au) > abs(asfloat(v26))); // 015bc
                                v32 = asuint(float(v33 & 0xffu)); // 015c8
                                v25 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v25))); // 015cc
                                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v31))); // 015d4
                                v19 = asuint(mul_legacy(asfloat(v19), asfloat(v19))); // 015d8
                                v26 = select(m2, 0x3f800000u, 0x00000000u); // 015dc
                                v27 = asuint(fadd(asfloat(v27), asfloat(v30))); // 015e4
                                v31 = v14 >> (0x0000000du & 31u); // 015ec
                                v33 = asuint(float(v34 & 0xffu)); // 015f0
                                v28 = asuint(fadd(asfloat(v28), asfloat(v32))); // 015f4
                                v14 = asuint(float(v14 & 0xffu)); // 015f8
                                v24 = asuint(fmad(asfloat(v19), asfloat(v29), asfloat(v24))); // 015fc
                                v19 = asuint(fadd(asfloat(v27), asfloat(v26))); // 01600
                                v25 = asuint(mul_legacy(asfloat(v25), asfloat(v25))); // 01604
                                v27 = 0x00000001u & v31; // 01608
                                v28 = asuint(fadd(asfloat(v28), asfloat(v33))); // 0160c
                                v14 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v14))); // 01610
                                v23 = asuint(mul_legacy(asfloat(v23), asfloat(v23))); // 01618
                                v24 = asuint(fmad(asfloat(v25), asfloat(v30), asfloat(v24))); // 0161c
                                v29 = asuint(rcp_(asfloat(v19))); // 01620
                                vcc = (0x00000001u == v27); // 01624
                                m2 = (0.0f < asfloat(v28)); // 01628
                                v14 = asuint(mul_legacy(asfloat(v14), asfloat(v14))); // 01630
                                v24 = asuint(fmad(asfloat(v23), asfloat(v26), asfloat(v24))); // 01634
                                vcc = or(vcc, m2); scc = vcc; // 01638
                                m2 = (0.0f == asfloat(v19)); // 0163c
                                v14 = select(vcc, 0x00000000u, v14); // 01644
                                v23 = asuint(mul_legacy(asfloat(v24), asfloat(v29))); // 0164c
                                v14 = select(m2, v14, v23); // 01650
                                v19 = asuint(saturate(fadd(asfloat(v14), asfloat(v22)))); // 01658
                                v14 = select(vcc, v14, v19); // 01660
                                v3 = asuint(mul_legacy(asfloat(v14), asfloat(v3))); // 01664
                            } else {
                                { uint4 t = tex_u(e_0_6e0).Load(int3(int(v19), int(v14), 0)); v14 = t.x; } // 01670
                                v14 = asuint(float(v14 & 0xffu)); // 01680
                                v19 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v14))); // 01684
                                v22 = asuint(saturate(fmad(asfloat(v19), asfloat(v19), asfloat(v22)))); // 0168c
                                v3 = asuint(mul_legacy(asfloat(v22), asfloat(v3))); // 01694
                            }
                        }
                        if (asfloat(0x38d1b717u) < asfloat(v3)) { // 016a4
                            { uint2 w = cbv_at(e_1_120, 0x60u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 016a8
                            { uint2 w = cbv_at(e_1_120, 0x128u); s20 = view_dword(w, 0u); } // 016b0
                            v14 = v10 >> (0x00000003u & 31u); // 016b8
                            { uint2 w = raw_const(e_1_0, sh_1_0, 0x110u); s12 = view_dword(w, 0u); s13 = view_dword(w, 1u); s14 = view_dword(w, 2u); s15 = view_dword(w, 3u); } // 016bc
                            v19 = 0x00000003u & v10; // 016c4
                            v20 = asuint(saturate(fadd(fmul(asfloat(v20), -2.0f), 1.0f))); // 016c8
                            v22 = asuint(mul_legacy(asfloat(v6), asfloat(v2))); // 016d0
                            v14 = 0x00000001u & v14; // 016d4
                            vcc = (0x00000001u == v19); // 016d8
                            v19 = asuint(mul_legacy(asfloat(v8), asfloat(v2))); // 016dc
                            m2 = (0.0f == asfloat(v20)); // 016e0
                            m8 = (0x00000001u == v14); // 016e8
                            v14 = asuint(mul_legacy(asfloat(v7), asfloat(v2))); // 016f0
                            m10 = or(vcc, m8); scc = m10; // 016f4
                            vcc = and(m10, m2); scc = vcc; // 016f8
                            v12 = asuint(fmad(asfloat(s19), asfloat(v22), asfloat(v12))); // 01700
                            v11 = asuint(fmad(asfloat(s19), asfloat(v19), asfloat(v11))); // 01704
                            v13 = asuint(fmad(asfloat(s19), asfloat(v14), asfloat(v13))); // 01708
                            scc = (s20 != 0x00000000u); // 0170c
                            m70 = scc; // 01710
                            v22 = s16;
                            v23 = s18;
                            { uint _s17_prev = s17;
                              { uint2 w = cbv_at(e_1_120, 0xf0u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 01788
                              if (vcc) { // 01718 (fused 4x vcc CBV select)
                                  { uint2 w = cbv_at(e_1_120, 0xb8u); s15 = view_dword(w, 0u); } v14 = s15;
                                  { uint2 w = cbv_at(e_1_120, 0x98u); s15 = view_dword(w, 0u); } v23 = s15;
                                  v19 = s18;
                                  { uint2 w = cbv_at(e_1_120, 0xb4u); s15 = view_dword(w, 0u); } v24 = s15;
                              } else {
                                  { uint2 w = cbv_at(e_1_120, 0x74u); s15 = view_dword(w, 0u); } v14 = asuint(fmad(asfloat(s15), asfloat(v20), asfloat(_s17_prev)));
                                  { uint2 w = cbv_at(e_1_120, 0x78u); s15 = view_dword(w, 0u); } v23 = asuint(fmad(asfloat(s15), asfloat(v20), asfloat(v23)));
                                  v19 = asuint(fmad(asfloat(s17), asfloat(v20), asfloat(s16)));
                                  { uint2 w = cbv_at(e_1_120, 0x70u); s15 = view_dword(w, 0u); } v24 = asuint(fmad(asfloat(s15), asfloat(v20), asfloat(v22)));
                              } }
                            m10 = (m2 != true); scc = m10; // 017f0
                            if (m10) { // 017f8
                                { uint2 w = cbv_at(e_1_120, 0x100u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 01800
                                { uint2 w = cbv_at(e_1_120, 0x110u); s15 = view_dword(w, 0u); } // 01808
                                v22 = asuint(fsub(asfloat(s17), asfloat(s16))); // 01814
                                v25 = asuint(fsub(asfloat(v2), asfloat(s16))); // 0181c
                                v26 = asuint(fsub(asfloat(s18), asfloat(v19))); // 01820
                                v27 = asuint(fsub(asfloat(s15), asfloat(v23))); // 01824
                                v22 = asuint(rcp_(asfloat(v22))); // 01828
                                v22 = asuint(saturate(mul_legacy(asfloat(v25), asfloat(v22)))); // 0182c
                                v25 = asuint(fadd(fmul(-2.0f, asfloat(v22)), asfloat(0x40400000u))); // 01834
                                v22 = asuint(mul_legacy(asfloat(v22), asfloat(v22))); // 0183c
                                v22 = asuint(mul_legacy(asfloat(v22), asfloat(v25))); // 01840
                                v25 = asuint(fsub(asfloat(s19), asfloat(v24))); // 01844
                                v19 = asuint(fmad(asfloat(v22), asfloat(v26), asfloat(v19))); // 01848
                                v24 = asuint(fmad(asfloat(v25), asfloat(v22), asfloat(v24))); // 0184c
                                v23 = asuint(fmad(asfloat(v27), asfloat(v22), asfloat(v23))); // 01850
                            }
                            v22 = 0x3f666666u; // 01858
                            m8 = (m8 != true); scc = m8; // 01860
                            if (m8) { // 01868
                                { uint2 w = cbv_at(e_1_120, 0x114u); s10 = view_dword(w, 0u); } // 0186c
                                v22 = s10; // 01878
                            }
                            v10 = v10 >> (0x00000006u & 31u); // 01880
                            v10 = 0x00000001u & v10; // 01884
                            m8 = (0x00000001u == v10); // 01888
                            m8 = or(m8, vcc); scc = m8; // 01890
                            if (m8) { // 0189c
                                v10 = asuint(mul_legacy(asfloat(v16), asfloat(v8))); // 018a0
                                s8 = 0x3ba3d70au; // 018a4
                                v25 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v9), asfloat(s8))); // 018ac
                                v10 = asuint(fmad(asfloat(v17), asfloat(v7), asfloat(v10))); // 018b8
                                v10 = asuint(fmad(asfloat(v18), asfloat(v6), asfloat(v10))); // 018bc
                                v10 = asuint(mul_legacy(asfloat(v10), asfloat(v10))); // 018c0
                                v10 = asuint(saturate(fmad(fneg(asfloat(v10)), asfloat(v10), 1.0f))); // 018c4
                                v10 = asuint(mul_legacy(asfloat(v10), asfloat(v25))); // 018cc
                                v13 = asuint(fmad(asfloat(v10), asfloat(v17), asfloat(v13))); // 018d0
                                v11 = asuint(fmad(asfloat(v10), asfloat(v16), asfloat(v11))); // 018d4
                                v12 = asuint(fmad(asfloat(v10), asfloat(v18), asfloat(v12))); // 018d8
                            } else {
                                v10 = 0x00000c20u & v15; // 018e4
                                m10 = (0x00000005u != v21); // 018ec
                                m8 = (0x00000000u == v10); // 018f4
                                m0 = and(m0, m8); scc = m0; // 018fc
                                m0 = and(m0, m10); scc = m0; // 01900
                                if (m0) { // 01904
                                    v10 = asuint(mul_legacy(asfloat(v16), asfloat(v8))); // 01908
                                    s8 = 0x3ba3d70au; // 0190c
                                    v15 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v9), asfloat(s8))); // 01914
                                    v10 = asuint(fmad(asfloat(v17), asfloat(v7), asfloat(v10))); // 01920
                                    v10 = asuint(fmad(asfloat(v18), asfloat(v6), asfloat(v10))); // 01924
                                    v10 = asuint(mul_legacy(asfloat(v10), asfloat(v10))); // 01928
                                    v10 = asuint(saturate(fmad(fneg(asfloat(v10)), asfloat(v10), 1.0f))); // 0192c
                                    v10 = asuint(mul_legacy(asfloat(v10), asfloat(v15))); // 01934
                                    v13 = asuint(fmad(asfloat(v10), asfloat(v17), asfloat(v13))); // 01938
                                    v11 = asuint(fmad(asfloat(v10), asfloat(v16), asfloat(v11))); // 0193c
                                    v12 = asuint(fmad(asfloat(v10), asfloat(v18), asfloat(v12))); // 01940
                                }
                            }
                            v10 = 0x3ecccccdu; // 01948
                            { uint2 w = cbv_at(e_1_120, 0xfcu); s8 = view_dword(w, 0u); } // 01950
                            v15 = select(vcc, v10, 0x40200000u); // 01958
                            v10 = asuint(sqrt_(asfloat(v23))); // 01960
                            v15 = asuint(vmax(asfloat(v2), asfloat(v15))); // 01964
                            v15 = asuint(mul_legacy(asfloat(v15), asfloat(v24))); // 01968
                            if (m2) { // 01970
                                v16 = 0x3e4ccccdu; // 01974
                                v16 = select(vcc, v16, 0x41000000u); // 0197c
                                v15 = asuint(vmin(asfloat(v16), asfloat(v15))); // 01984
                                v16 = s8; // 0198c
                            } else {
                                v16 = asuint(fmad(asfloat(0x3f266666u), asfloat(v20), 1.0f)); // 01998
                                s0 = s8 & 0xffffffefu; scc = (s0 != 0u); // 019a8
                                v17 = s0; // 019b0
                                m0 = (asfloat(v20) > asfloat(v9)); // 019b4
                                v15 = asuint(fmad(asfloat(v15), asfloat(v16), asfloat(0xc1000000u))); // 019bc
                                v16 = select(m0, v17, s8); // 019c4
                                v15 = asuint(fmad(asfloat(v15), asfloat(v20), asfloat(0x41000000u))); // 019cc
                            }
                            v20 = asuint(mul_legacy(asfloat(s13), asfloat(v8))); // 019d8
                            v8 = asuint(mul_legacy(asfloat(s12), asfloat(v15))); // 019dc
                            v17 = asuint(mul_legacy(asfloat(s13), asfloat(v15))); // 019e0
                            v15 = asuint(mul_legacy(asfloat(s14), asfloat(v15))); // 019e4
                            m8 = (vcc != true); scc = m8; // 019ec
                            v20 = asuint(fmad(asfloat(s12), asfloat(v7), asfloat(v20))); // 019f0
                            v7 = 0xfffffffdu + v21; // 019f4
                            v20 = asuint(fmad(asfloat(s14), asfloat(v6), asfloat(v20))); // 019f8
                            m0 = (0x00000001u < v7); // 019fc
                            v7 = 0x3c4ccccdu; // 01a04
                            m2 = (asfloat(0x80000000u) > asfloat(v20)); // 01a0c
                            m0 = and(m0, m8); scc = m0; // 01a18
                            v6 = select(m2, 0x3f800000u, 0x00000000u); // 01a1c
                            if (m0) { // 01a28
                                { uint2 w = cbv_at(e_1_120, 0x9cu); s2 = view_dword(w, 0u); } // 01a2c
                                v7 = s2; // 01a38
                            }
                            { uint2 w = cbv_at(e_1_120, 0x1f0u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); s10 = view_dword(w, 2u); s11 = view_dword(w, 3u); s12 = view_dword(w, 4u); s13 = view_dword(w, 5u); s14 = view_dword(w, 6u); s15 = view_dword(w, 7u); s16 = view_dword(w, 8u); s17 = view_dword(w, 9u); s18 = view_dword(w, 10u); s19 = view_dword(w, 11u); s20 = view_dword(w, 12u); s21 = view_dword(w, 13u); s22 = view_dword(w, 14u); s23 = view_dword(w, 15u); } // 01a48
                            v8 = asuint(fsub(asfloat(v13), asfloat(v8))); // 01a50
                            v17 = asuint(fsub(asfloat(v11), asfloat(v17))); // 01a54
                            v15 = asuint(fsub(asfloat(v12), asfloat(v15))); // 01a58
                            v23 = 0x40c00000u; // 01a5c
                            v23 = select(vcc, v23, 0x42000000u); // 01a64
                            { uint2 w = cbv_at(e_1_100, 0x168u); s74 = view_dword(w, 0u); s75 = view_dword(w, 1u); } // 01a70
                            v18 = asuint(mul_legacy(asfloat(s11), asfloat(v8))); // 01a78
                            v20 = asuint(mul_legacy(asfloat(s9), asfloat(v8))); // 01a7c
                            { uint2 w = cbv_at(e_1_100, 0x178u); s72 = view_dword(w, 0u); s73 = view_dword(w, 1u); } // 01a80
                            v21 = asuint(mul_legacy(asfloat(s8), asfloat(v8))); // 01a88
                            { uint2 w = cbv_at(e_1_100, 0x188u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); } // 01a8c
                            v18 = asuint(fmad(asfloat(s15), asfloat(v17), asfloat(v18))); // 01a94
                            v20 = asuint(fmad(asfloat(s13), asfloat(v17), asfloat(v20))); // 01a98
                            { uint2 w = cbv_at(e_1_100, 0x198u); s0 = view_dword(w, 0u); s1 = view_dword(w, 1u); } // 01a9c
                            v21 = asuint(fmad(asfloat(s12), asfloat(v17), asfloat(v21))); // 01aa4
                            v8 = asuint(mul_legacy(asfloat(s10), asfloat(v8))); // 01aa8
                            v18 = asuint(fmad(asfloat(s19), asfloat(v15), asfloat(v18))); // 01aac
                            v20 = asuint(fmad(asfloat(s17), asfloat(v15), asfloat(v20))); // 01ab0
                            v21 = asuint(fmad(asfloat(s16), asfloat(v15), asfloat(v21))); // 01ab4
                            v8 = asuint(fmad(asfloat(s14), asfloat(v17), asfloat(v8))); // 01ab8
                            v18 = asuint(fadd(asfloat(s23), asfloat(v18))); // 01abc
                            v24 = asuint(fsub(fneg(asfloat(s21)), asfloat(v20))); // 01ac0
                            v20 = asuint(rcp_(asfloat(v23))); // 01ac8
                            v21 = asuint(fadd(asfloat(s20), asfloat(v21))); // 01acc
                            v26 = asuint(mul_legacy(asfloat(s75), asfloat(v13))); // 01ad4
                            v13 = asuint(mul_legacy(asfloat(s74), asfloat(v13))); // 01ad8
                            v28 = asuint(fmul(fadd(asfloat(v24), asfloat(v18)), 0.5f)); // 01adc
                            v27 = asuint(rcp_(asfloat(v18))); // 01ae4
                            v18 = asuint(fmul(fadd(asfloat(v21), asfloat(v18)), 0.5f)); // 01ae8
                            v26 = asuint(fmad(asfloat(s73), asfloat(v11), asfloat(v26))); // 01af0
                            v8 = asuint(fmad(asfloat(s18), asfloat(v15), asfloat(v8))); // 01af4
                            v13 = asuint(fmad(asfloat(s72), asfloat(v11), asfloat(v13))); // 01af8
                            v26 = asuint(fmad(asfloat(s9), asfloat(v12), asfloat(v26))); // 01afc
                            v8 = asuint(fadd(asfloat(s22), asfloat(v8))); // 01b00
                            v13 = asuint(fmad(asfloat(s8), asfloat(v12), asfloat(v13))); // 01b04
                            v17 = asuint(fmad(asfloat(v28), asfloat(v27), fneg(asfloat(v5)))); // 01b08
                            v15 = asuint(fmad(asfloat(v18), asfloat(v27), fneg(asfloat(v4)))); // 01b10
                            v11 = asuint(fadd(asfloat(s1), asfloat(v26))); // 01b18
                            v26 = asuint(mul_legacy(asfloat(v8), asfloat(v27))); // 01b1c
                            v13 = asuint(fadd(asfloat(s0), asfloat(v13))); // 01b20
                            v25 = asuint(mul_legacy(asfloat(v17), asfloat(v20))); // 01b24
                            v24 = asuint(mul_legacy(asfloat(v15), asfloat(v20))); // 01b28
                            v11 = asuint(rcp_(asfloat(v11))); // 01b2c
                            v15 = v16 >> (0x00000002u & 31u); // 01b30
                            v17 = select(m70, 0x40000000u, 0x3f800000u); // 01b34
                            v12 = asuint(mul_legacy(asfloat(s49), asfloat(v25))); // 01b3c
                            v23 = asuint(mul_legacy(asfloat(s48), asfloat(v24))); // 01b40
                            v8 = v16 >> (0x00000009u & 31u); // 01b44
                            v15 = 0x00000001u & v15; // 01b48
                            v30 = asuint(mul_legacy(asfloat(v24), asfloat(v17))); // 01b4c
                            v12 = asuint(mul_legacy(asfloat(v12), asfloat(v12))); // 01b50
                            v31 = asuint(mul_legacy(asfloat(v25), asfloat(v17))); // 01b54
                            v33 = 0x00000001u & v8; // 01b58
                            m0 = (0x00000001u == v15); // 01b60
                            v8 = 0x3f800000u; // 01b68
                            v12 = asuint(fmad(asfloat(v23), asfloat(v23), asfloat(v12))); // 01b6c
                            v23 = asuint(fmad(asfloat(v11), fneg(asfloat(v13)), asfloat(v26))); // 01b70
                            v18 = asuint(mul_legacy(asfloat(v18), asfloat(v27))); // 01b78
                            v15 = select(m0, v22, v10); // 01b7c
                            v29 = asuint(rsq_(asfloat(v12))); // 01b84
                            v21 = asuint(mul_legacy(asfloat(v23), asfloat(v20))); // 01b88
                            v23 = asuint(mul_legacy(asfloat(v13), asfloat(v11))); // 01b8c
                            v12 = 0x3f933333u; // 01b90
                            v13 = 0xffffffffu; // 01b98
                            v32 = asuint(mul_legacy(asfloat(v21), asfloat(v17))); // 01b9c
                            v17 = asuint(mul_legacy(asfloat(v28), asfloat(v27))); // 01ba0
                            v11 = select(vcc, v12, 0x3fa00000u); // 01ba4
                            v12 = select(m0, v19, v14); // 01bac
                            v5 = asuint(fmad(asfloat(v31), asfloat(v29), asfloat(v5))); // 01bb4
                            v23 = asuint(fmad(asfloat(v32), asfloat(v29), asfloat(v23))); // 01bb8
                            v4 = asuint(fmad(asfloat(v30), asfloat(v29), asfloat(v4))); // 01bbc
                            { bool _p = (0x00000001u == v33); uint _d = asuint(fsub(asfloat(v26), asfloat(v23)));
                              uint _m = asuint(fsub(asfloat(v23), asfloat(_d)));
                              v8 = select(_p, asuint(vmax(abs(asfloat(_d)), asfloat(_m))), v8); v13 = select(_p, 0x00000000u, v13); } // 01bc4..01bd8
                            v22 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v4))); // 01be8
                            v26 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v5))); // 01bf0
                            v27 = 0x00000020u & v16; // 01bf8
                            v19 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v23))); // 01bfc
                            { uint2 w = cbv_at(e_0_880, 0x218u); s0 = view_dword(w, 0u); } // 01c0c
                            s0 = s0 << (0x00000005u & 31u); scc = (s0 != 0u); // 01c28
                            heap0 = s0; // 01c2c
                            { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v26)), 0.0f); v22 = asuint(t.x); } // 01c3c
                            vcc = (0.0f > asfloat(v22)); // 01c4c
                            v22 = 0x7fffffffu & v22; // 01c50
                            v26 = select(vcc, v10, v15); // 01c58
                            if (0x00000000u == v27) { // 01c60 (12-step vs 4+8-step raymarch)
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v17 = asuint(fadd(asfloat(s59), 1.0f)); // 01c70
                                    uint _t_v18 = select(vcc, v12, v14); // 01c78
                                    uint _t_v27 = asuint(fsub(asfloat(_t_v17), asfloat(v22))); // 01c80
                                    uint _t_v28 = asuint(fsub(asfloat(_t_v17), asfloat(v19))); // 01c84
                                    _t_v18 = asuint(mul_legacy(asfloat(_t_v18), asfloat(_t_v27))); // 01c8c
                                    bool _hit = (asfloat(_t_v28) < asfloat(_t_v18)); bool _c_in = and(_hit, asfloat(v22) < asfloat(v19)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v26), 1.0f)), 0x3f800000u); // 01ca4
                                    uint _e_v19 = asuint(fmad(asfloat(v8), asfloat(v20), asfloat(v19))); // 01cb4
                                    uint _e_v17 = asuint(mul_legacy(asfloat(v8), asfloat(v20))); // 01cb8
                                    uint _e_v18 = asuint(fsub(asfloat(_e_v19), asfloat(v22))); // 01cbc
                                    _e_v19 = asuint(fsub(1.0f, asfloat(v26))); // 01cc0
                                    bool _ec = (abs(asfloat(_e_v18)) < asfloat(_e_v17)); // 01cc4
                                    uint _e_res = select(_ec, _e_v19, 0x3f800000u); // 01ccc
                                    v17 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v18 = asuint(fadd(asfloat(v4), asfloat(v24))); // 01cd8
                                v22 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 01cdc
                                v19 = asuint(fadd(asfloat(v5), asfloat(v25))); // 01ce0
                                v24 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 01ce4
                                v4 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v18))); // 01cf4
                                v5 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v19))); // 01d00
                                v23 = asuint(fadd(asfloat(v23), asfloat(v21))); // 01d0c
                                v25 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 01d10
                                { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v4), asfloat(v5)), 0.0f); v5 = asuint(t.x); } // 01d14
                                v4 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 01d1c
                                v20 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v23))); // 01d24
                                m0 = (0.0f > asfloat(v5)); // 01d30
                                v21 = 0x7fffffffu & v5; // 01d38
                                v5 = select(m0, v10, v15); // 01d40
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v26 = asuint(fadd(asfloat(s59), 1.0f)); // 01d50
                                    uint _t_v27 = select(m0, v12, v14); // 01d58
                                    uint _t_v28 = asuint(fsub(asfloat(_t_v26), asfloat(v21))); // 01d64
                                    uint _t_v29 = asuint(fsub(asfloat(_t_v26), asfloat(v20))); // 01d68
                                    _t_v27 = asuint(mul_legacy(asfloat(_t_v27), asfloat(_t_v28))); // 01d70
                                    bool _hit = (asfloat(_t_v29) < asfloat(_t_v27)); bool _c_in = and(_hit, asfloat(v21) < asfloat(v20)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v5), 1.0f)), 0x3f800000u); // 01d88
                                    uint _e_v20 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v20))); // 01d98
                                    uint _e_v26 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 01d9c
                                    uint _e_v5 = asuint(fsub(1.0f, asfloat(v5))); // 01da0
                                    _e_v20 = asuint(fsub(asfloat(_e_v20), asfloat(v21))); // 01da4
                                    bool _ec = (abs(asfloat(_e_v20)) < asfloat(_e_v26)); // 01da8
                                    uint _e_res = select(_ec, _e_v5, 0x3f800000u); // 01db0
                                    v26 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v5 = asuint(fadd(asfloat(v18), asfloat(v22))); // 01dbc
                                v21 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 01dc0
                                v19 = asuint(fadd(asfloat(v19), asfloat(v24))); // 01dc4
                                v22 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 01dc8
                                v18 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v5))); // 01dd8
                                v20 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v19))); // 01de4
                                v24 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 01df0
                                { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v18), asfloat(v20)), 0.0f); v27 = asuint(t.x); } // 01df4
                                v20 = asuint(fadd(asfloat(v23), asfloat(v25))); // 01e00
                                v23 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 01e04
                                v18 = asuint(mul_legacy(asfloat(v26), asfloat(v17))); // 01e08
                                v26 = asuint(fmad(asfloat(v23), asfloat(v9), asfloat(v20))); // 01e10
                                m0 = (0.0f > asfloat(v27)); // 01e1c
                                v25 = 0x7fffffffu & v27; // 01e24
                                v17 = select(m0, v10, v15); // 01e2c
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v4 = asuint(fadd(asfloat(s59), 1.0f)); // 01e3c
                                    uint _t_v27 = select(m0, v12, v14); // 01e44
                                    uint _t_v28 = asuint(fsub(asfloat(_t_v4), asfloat(v25))); // 01e50
                                    uint _t_v29 = asuint(fsub(asfloat(_t_v4), asfloat(v26))); // 01e54
                                    _t_v27 = asuint(mul_legacy(asfloat(_t_v27), asfloat(_t_v28))); // 01e5c
                                    bool _hit = (asfloat(_t_v29) < asfloat(_t_v27)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v26)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v17), 1.0f)), 0x3f800000u); // 01e74
                                    uint _e_v26 = asuint(fmad(asfloat(v8), asfloat(v24), asfloat(v26))); // 01e84
                                    uint _e_v4 = asuint(mul_legacy(asfloat(v8), asfloat(v24))); // 01e88
                                    uint _e_v17 = asuint(fsub(1.0f, asfloat(v17))); // 01e8c
                                    uint _e_v25 = asuint(fsub(asfloat(_e_v26), asfloat(v25))); // 01e90
                                    bool _ec = (abs(asfloat(_e_v25)) < asfloat(_e_v4)); // 01e94
                                    uint _e_res = select(_ec, _e_v17, 0x3f800000u); // 01e9c
                                    v4 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v25 = asuint(fadd(asfloat(v5), asfloat(v21))); // 01ea8
                                v26 = asuint(fadd(asfloat(v19), asfloat(v22))); // 01eac
                                v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 01eb0
                                v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 01eb4
                                v19 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v25))); // 01ec8
                                v17 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v26))); // 01ed0
                                v5 = asuint(fadd(asfloat(v20), asfloat(v23))); // 01edc
                                v4 = asuint(mul_legacy(asfloat(v18), asfloat(v4))); // 01ee0
                                v18 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 01ee4
                                { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v19), asfloat(v17)), 0.0f); v19 = asuint(t.x); } // 01ee8
                                v17 = asuint(mul_legacy(asfloat(v23), asfloat(v11))); // 01ef4
                                v20 = asuint(fmad(asfloat(v17), asfloat(v9), asfloat(v5))); // 01efc
                                m0 = (0.0f > asfloat(v19)); // 01f08
                                v24 = 0x7fffffffu & v19; // 01f10
                                v19 = select(m0, v10, v15); // 01f18
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v23 = asuint(fadd(asfloat(s59), 1.0f)); // 01f28
                                    uint _t_v27 = select(m0, v12, v14); // 01f30
                                    uint _t_v28 = asuint(fsub(asfloat(_t_v23), asfloat(v24))); // 01f3c
                                    uint _t_v29 = asuint(fsub(asfloat(_t_v23), asfloat(v20))); // 01f40
                                    _t_v27 = asuint(mul_legacy(asfloat(_t_v27), asfloat(_t_v28))); // 01f48
                                    bool _hit = (asfloat(_t_v29) < asfloat(_t_v27)); bool _c_in = and(_hit, asfloat(v24) < asfloat(v20)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v19), 1.0f)), 0x3f800000u); // 01f60
                                    uint _e_v20 = asuint(fmad(asfloat(v8), asfloat(v18), asfloat(v20))); // 01f70
                                    uint _e_v23 = asuint(mul_legacy(asfloat(v8), asfloat(v18))); // 01f74
                                    uint _e_v19 = asuint(fsub(1.0f, asfloat(v19))); // 01f78
                                    _e_v20 = asuint(fsub(asfloat(_e_v20), asfloat(v24))); // 01f7c
                                    bool _ec = (abs(asfloat(_e_v20)) < asfloat(_e_v23)); // 01f80
                                    uint _e_res = select(_ec, _e_v19, 0x3f800000u); // 01f88
                                    v23 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v19 = asuint(fadd(asfloat(v25), asfloat(v21))); // 01f94
                                v20 = asuint(fadd(asfloat(v26), asfloat(v22))); // 01f98
                                v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 01f9c
                                v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 01fa0
                                v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 01fb4
                                v25 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v20))); // 01fbc
                                v16 = 0x00000010u & v16; // 01fc8
                                v5 = asuint(fadd(asfloat(v5), asfloat(v17))); // 01fcc
                                v4 = asuint(mul_legacy(asfloat(v4), asfloat(v23))); // 01fd0
                                { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v24), asfloat(v25)), 0.0f); v24 = asuint(t.x); } // 01fd4
                                m0 = (0x00000000u == v16); // 01fe0
                                v16 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 01fe8
                                v17 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 01fec
                                m2 = (0.0f > asfloat(v24)); // 01ff4
                                v24 = 0x7fffffffu & v24; // 01ffc
                                m16 = or(m0, m2); scc = m16; // 02004
                                v25 = select(m16, 0x3f800000u, 0x00000000u); // 02008
                                v26 = asuint(mul_legacy(asfloat(v25), asfloat(v15))); // 02014
                                v25 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 02018
                                v18 = select(m2, v10, v26); // 02020
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v23 = asuint(fadd(asfloat(s59), 1.0f)); // 02030
                                    uint _t_v26 = select(m2, v12, v14); // 02038
                                    uint _t_v27 = asuint(fsub(asfloat(_t_v23), asfloat(v24))); // 02044
                                    uint _t_v28 = asuint(fsub(asfloat(_t_v23), asfloat(v25))); // 02048
                                    _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 02050
                                    bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v24) < asfloat(v25)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(v18), asfloat(_sgn), 1.0f)), 0x3f800000u); // 02068
                                    uint _e_v25 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v25))); // 02078
                                    uint _e_v23 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 0207c
                                    uint _e_v18 = asuint(fsub(1.0f, asfloat(v18))); // 02080
                                    uint _e_v24 = asuint(fsub(asfloat(_e_v25), asfloat(v24))); // 02084
                                    bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v23)); // 02088
                                    uint _e_res = select(_ec, _e_v18, 0x3f800000u); // 02090
                                    v23 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v18 = asuint(fadd(asfloat(v19), asfloat(v21))); // 0209c
                                v19 = asuint(fadd(asfloat(v20), asfloat(v22))); // 020a0
                                v20 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 020a4
                                v21 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 020a8
                                v22 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 020bc
                                v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 020c4
                                v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 020d0
                                v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 020d4
                                v4 = asuint(mul_legacy(asfloat(v4), asfloat(v23))); // 020d8
                                { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v24)), 0.0f); v22 = asuint(t.x); } // 020dc
                                v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 020e8
                                m2 = (0.0f > asfloat(v22)); // 020f0
                                v25 = 0x7fffffffu & v22; // 020f8
                                m16 = or(m0, m2); scc = m16; // 02100
                                v24 = select(m16, 0x3f800000u, 0x00000000u); // 02104
                                v26 = asuint(mul_legacy(asfloat(v24), asfloat(v15))); // 02110
                                v24 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 02114
                                v23 = select(m2, v10, v26); // 0211c
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v22 = asuint(fadd(asfloat(s59), 1.0f)); // 0212c
                                    uint _t_v26 = select(m2, v12, v14); // 02134
                                    uint _t_v27 = asuint(fsub(asfloat(_t_v22), asfloat(v25))); // 02140
                                    uint _t_v28 = asuint(fsub(asfloat(_t_v22), asfloat(v24))); // 02144
                                    _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 0214c
                                    bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v24)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 02164
                                    uint _e_v24 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v24))); // 02174
                                    uint _e_v22 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 02178
                                    uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 0217c
                                    _e_v24 = asuint(fsub(asfloat(_e_v24), asfloat(v25))); // 02180
                                    bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v22)); // 02184
                                    uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 0218c
                                    v22 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 02198
                                v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 0219c
                                v20 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 021a0
                                v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 021a4
                                v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 021b8
                                v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 021c0
                                v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 021cc
                                v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 021d0
                                v4 = asuint(mul_legacy(asfloat(v4), asfloat(v22))); // 021d4
                                { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 021d8
                                v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 021e4
                                m2 = (0.0f > asfloat(v23)); // 021ec
                                v25 = 0x7fffffffu & v23; // 021f4
                                m16 = or(m0, m2); scc = m16; // 021fc
                                v24 = select(m16, 0x3f800000u, 0x00000000u); // 02200
                                v26 = asuint(mul_legacy(asfloat(v24), asfloat(v15))); // 0220c
                                v24 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 02210
                                v23 = select(m2, v10, v26); // 02218
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v22 = asuint(fadd(asfloat(s59), 1.0f)); // 02228
                                    uint _t_v26 = select(m2, v12, v14); // 02230
                                    uint _t_v27 = asuint(fsub(asfloat(_t_v22), asfloat(v25))); // 0223c
                                    uint _t_v28 = asuint(fsub(asfloat(_t_v22), asfloat(v24))); // 02240
                                    _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 02248
                                    bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v24)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 02260
                                    uint _e_v24 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v24))); // 02270
                                    uint _e_v22 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 02274
                                    uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 02278
                                    _e_v24 = asuint(fsub(asfloat(_e_v24), asfloat(v25))); // 0227c
                                    bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v22)); // 02280
                                    uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 02288
                                    v22 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 02294
                                v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 02298
                                v20 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 0229c
                                v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 022a0
                                v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 022b4
                                v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 022bc
                                v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 022c8
                                v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 022cc
                                v4 = asuint(mul_legacy(asfloat(v4), asfloat(v22))); // 022d0
                                { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 022d4
                                v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 022e0
                                v25 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 022e4
                                m2 = (0.0f > asfloat(v23)); // 022f0
                                m16 = or(m0, m2); scc = m16; // 022f8
                                v24 = select(m16, 0x3f800000u, 0x00000000u); // 022fc
                                v26 = asuint(mul_legacy(asfloat(v24), asfloat(v15))); // 02308
                                v24 = 0x7fffffffu & v23; // 0230c
                                v23 = select(m2, v10, v26); // 02314
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v22 = asuint(fadd(asfloat(s59), 1.0f)); // 02324
                                    uint _t_v26 = select(m2, v12, v14); // 0232c
                                    uint _t_v27 = asuint(fsub(asfloat(_t_v22), asfloat(v24))); // 02338
                                    uint _t_v28 = asuint(fsub(asfloat(_t_v22), asfloat(v25))); // 0233c
                                    _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 02344
                                    bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v24) < asfloat(v25)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 0235c
                                    uint _e_v25 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v25))); // 0236c
                                    uint _e_v22 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 02370
                                    uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 02374
                                    uint _e_v24 = asuint(fsub(asfloat(_e_v25), asfloat(v24))); // 02378
                                    bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v22)); // 0237c
                                    uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 02384
                                    v22 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 02390
                                v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 02394
                                v20 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 02398
                                v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 0239c
                                v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 023b0
                                v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 023b8
                                v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 023c4
                                v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 023c8
                                v4 = asuint(mul_legacy(asfloat(v4), asfloat(v22))); // 023cc
                                { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v24 = asuint(t.x); } // 023d0
                                v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 023dc
                                m2 = (0.0f > asfloat(v24)); // 023e4
                                v25 = 0x7fffffffu & v24; // 023ec
                                m16 = or(m0, m2); scc = m16; // 023f4
                                v23 = select(m16, 0x3f800000u, 0x00000000u); // 023f8
                                v26 = asuint(mul_legacy(asfloat(v23), asfloat(v15))); // 02404
                                v23 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 02408
                                v22 = select(m2, v10, v26); // 02410
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v24 = asuint(fadd(asfloat(s59), 1.0f)); // 02420
                                    uint _t_v26 = select(m2, v12, v14); // 02428
                                    uint _t_v27 = asuint(fsub(asfloat(_t_v24), asfloat(v25))); // 02434
                                    uint _t_v28 = asuint(fsub(asfloat(_t_v24), asfloat(v23))); // 02438
                                    _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 02440
                                    bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v23)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(v22), asfloat(_sgn), 1.0f)), 0x3f800000u); // 02458
                                    uint _e_v23 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v23))); // 02468
                                    uint _e_v24 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 0246c
                                    uint _e_v22 = asuint(fsub(1.0f, asfloat(v22))); // 02470
                                    _e_v23 = asuint(fsub(asfloat(_e_v23), asfloat(v25))); // 02474
                                    bool _ec = (abs(asfloat(_e_v23)) < asfloat(_e_v24)); // 02478
                                    uint _e_res = select(_ec, _e_v22, 0x3f800000u); // 02480
                                    v24 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 0248c
                                v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 02490
                                v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 02494
                                v22 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 02498
                                v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 024a8
                                v20 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v18))); // 024b4
                                v4 = asuint(mul_legacy(asfloat(v4), asfloat(v24))); // 024c0
                                v24 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 024c4
                                { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v20), asfloat(v23)), 0.0f); v25 = asuint(t.x); } // 024c8
                                v20 = asuint(fadd(asfloat(v5), asfloat(v16))); // 024d4
                                v23 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 024d8
                                v17 = asuint(fmad(asfloat(v23), asfloat(v9), asfloat(v20))); // 024dc
                                m2 = (0.0f > asfloat(v25)); // 024e8
                                v16 = 0x7fffffffu & v25; // 024f0
                                m16 = or(m0, m2); scc = m16; // 024f8
                                v26 = select(m16, 0x3f800000u, 0x00000000u); // 024fc
                                v5 = asuint(mul_legacy(asfloat(v26), asfloat(v15))); // 02508
                                v5 = select(m2, v10, v5); // 0250c
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v25 = asuint(fadd(asfloat(s59), 1.0f)); // 0251c
                                    uint _t_v26 = select(m2, v12, v14); // 02524
                                    uint _t_v27 = asuint(fsub(asfloat(_t_v25), asfloat(v16))); // 02530
                                    uint _t_v28 = asuint(fsub(asfloat(_t_v25), asfloat(v17))); // 02534
                                    _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 0253c
                                    bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v16) < asfloat(v17)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(v5), asfloat(_sgn), 1.0f)), 0x3f800000u); // 02554
                                    uint _e_v17 = asuint(fmad(asfloat(v8), asfloat(v24), asfloat(v17))); // 02564
                                    uint _e_v25 = asuint(mul_legacy(asfloat(v8), asfloat(v24))); // 02568
                                    uint _e_v5 = asuint(fsub(1.0f, asfloat(v5))); // 0256c
                                    uint _e_v16 = asuint(fsub(asfloat(_e_v17), asfloat(v16))); // 02570
                                    bool _ec = (abs(asfloat(_e_v16)) < asfloat(_e_v25)); // 02574
                                    uint _e_res = select(_ec, _e_v5, 0x3f800000u); // 0257c
                                    v25 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v16 = asuint(fadd(asfloat(v18), asfloat(v22))); // 02588
                                v5 = asuint(fadd(asfloat(v19), asfloat(v21))); // 0258c
                                v18 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 02590
                                v17 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 02594
                                v21 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(v16))); // 025a8
                                v22 = asuint(fmad(asfloat(v17), asfloat(v9), asfloat(v5))); // 025b0
                                v20 = asuint(fadd(asfloat(v20), asfloat(v23))); // 025bc
                                { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v21), asfloat(v22)), 0.0f); v22 = asuint(t.x); } // 025c0
                                v21 = asuint(mul_legacy(asfloat(v23), asfloat(v11))); // 025c8
                                v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v20))); // 025cc
                                m2 = (0.0f > asfloat(v22)); // 025d8
                                m16 = or(m0, m2); scc = m16; // 025e0
                                v19 = select(m16, 0x3f800000u, 0x00000000u); // 025e4
                                v26 = asuint(mul_legacy(asfloat(v19), asfloat(v15))); // 025f0
                                v19 = asuint(mul_legacy(asfloat(v4), asfloat(v25))); // 025f4
                                v4 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 025f8
                                v24 = 0x7fffffffu & v22; // 025fc
                                v22 = select(m2, v10, v26); // 02604
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v25 = asuint(fadd(asfloat(s59), 1.0f)); // 02614
                                    uint _t_v26 = select(m2, v12, v14); // 0261c
                                    uint _t_v27 = asuint(fsub(asfloat(_t_v25), asfloat(v24))); // 02628
                                    uint _t_v28 = asuint(fsub(asfloat(_t_v25), asfloat(v23))); // 0262c
                                    _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 02634
                                    bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v24) < asfloat(v23)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(v22), asfloat(_sgn), 1.0f)), 0x3f800000u); // 0264c
                                    uint _e_v23 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v23))); // 0265c
                                    uint _e_v25 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 02660
                                    uint _e_v22 = asuint(fsub(1.0f, asfloat(v22))); // 02664
                                    _e_v23 = asuint(fsub(asfloat(_e_v23), asfloat(v24))); // 02668
                                    bool _ec = (abs(asfloat(_e_v23)) < asfloat(_e_v25)); // 0266c
                                    uint _e_res = select(_ec, _e_v22, 0x3f800000u); // 02674
                                    v25 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v23 = asuint(mul_legacy(asfloat(v11), asfloat(v9))); // 02680
                                v17 = asuint(fmad(asfloat(v23), asfloat(v17), asfloat(v17))); // 02698
                                v18 = asuint(fmad(asfloat(v23), asfloat(v18), asfloat(v18))); // 0269c
                                v21 = asuint(fmad(asfloat(v23), asfloat(v21), asfloat(v21))); // 026a0
                                v19 = asuint(mul_legacy(asfloat(v19), asfloat(v25))); // 026a4
                                v17 = asuint(fadd(asfloat(v17), asfloat(v5))); // 026a8
                                v16 = asuint(fadd(asfloat(v18), asfloat(v16))); // 026ac
                                v5 = asuint(fadd(asfloat(v21), asfloat(v20))); // 026b0
                                { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v16), asfloat(v17)), 0.0f); v9 = asuint(t.x); } // 026b4
                                m2 = (0.0f > asfloat(v9)); // 026c8
                                v16 = 0x7fffffffu & v9; // 026d0
                                m0 = or(m0, m2); scc = m0; // 026d8
                                v17 = select(m0, 0x3f800000u, 0x00000000u); // 026dc
                                v9 = asuint(mul_legacy(asfloat(v17), asfloat(v15))); // 026e4
                                v9 = select(m2, v10, v9); // 026e8
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v15 = asuint(fadd(asfloat(s59), 1.0f)); // 026f8
                                    uint _t_v10 = select(m2, v12, v14); // 02700
                                    uint _t_v12 = asuint(fsub(asfloat(_t_v15), asfloat(v16))); // 02710
                                    uint _t_v13 = asuint(fsub(asfloat(_t_v15), asfloat(v5))); // 02714
                                    _t_v10 = asuint(mul_legacy(asfloat(_t_v10), asfloat(_t_v12))); // 02718
                                    bool _hit = (asfloat(_t_v13) < asfloat(_t_v10)); bool _c_in = and(_hit, asfloat(v16) < asfloat(v5)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(v9), asfloat(_sgn), 1.0f)), 0x3f800000u); // 02730
                                    uint _e_v11 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 02740
                                    uint _e_v5 = asuint(fmad(asfloat(v8), asfloat(_e_v11), asfloat(v5))); // 02744
                                    uint _e_v4 = asuint(mul_legacy(asfloat(v8), asfloat(_e_v11))); // 02748
                                    uint _e_v8 = asuint(fsub(1.0f, asfloat(v9))); // 0274c
                                    _e_v5 = asuint(fsub(asfloat(_e_v5), asfloat(v16))); // 02750
                                    bool _ec = (abs(asfloat(_e_v5)) < asfloat(_e_v4)); // 02754
                                    uint _e_res = select(_ec, _e_v8, 0x3f800000u); // 0275c
                                    v4 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v4 = asuint(mul_legacy(asfloat(v19), asfloat(v4))); // 02768
                                do_half1_blend = true;
                            } else {
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v16 = asuint(fadd(asfloat(s59), 1.0f)); // 02780
                                    uint _t_v27 = select(vcc, v12, v14); // 02788
                                    uint _t_v28 = asuint(fsub(asfloat(_t_v16), asfloat(v22))); // 02790
                                    uint _t_v29 = asuint(fsub(asfloat(_t_v16), asfloat(v19))); // 02794
                                    _t_v27 = asuint(mul_legacy(asfloat(_t_v27), asfloat(_t_v28))); // 0279c
                                    bool _hit = (asfloat(_t_v29) < asfloat(_t_v27)); bool _c_in = and(_hit, asfloat(v22) < asfloat(v19)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v26), 1.0f)), 0x3f800000u); // 027b0
                                    uint _e_v19 = asuint(fmad(asfloat(v8), asfloat(v20), asfloat(v19))); // 027c0
                                    uint _e_v16 = asuint(mul_legacy(asfloat(v8), asfloat(v20))); // 027c4
                                    _e_v19 = asuint(fsub(asfloat(_e_v19), asfloat(v22))); // 027c8
                                    uint _e_v22 = asuint(fsub(1.0f, asfloat(v26))); // 027cc
                                    bool _ec = (abs(asfloat(_e_v19)) < asfloat(_e_v16)); // 027d0
                                    uint _e_res = select(_ec, _e_v22, 0x3f800000u); // 027d8
                                    v16 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v19 = asuint(fadd(asfloat(v4), asfloat(v24))); // 027e0
                                v22 = asuint(fadd(asfloat(v5), asfloat(v25))); // 027e4
                                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 027e8
                                v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 027ec
                                v4 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v19))); // 02800
                                v5 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v22))); // 02808
                                v23 = asuint(fadd(asfloat(v23), asfloat(v21))); // 02814
                                v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 02818
                                { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v4), asfloat(v5)), 0.0f); v5 = asuint(t.x); } // 0281c
                                v4 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 02824
                                v20 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v23))); // 0282c
                                vcc = (0.0f > asfloat(v5)); // 02838
                                v26 = 0x7fffffffu & v5; // 0283c
                                v5 = select(vcc, v10, v15); // 02844
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v27 = asuint(fadd(asfloat(s59), 1.0f)); // 02850
                                    uint _t_v28 = select(vcc, v12, v14); // 02858
                                    uint _t_v29 = asuint(fsub(asfloat(_t_v27), asfloat(v26))); // 02860
                                    uint _t_v30 = asuint(fsub(asfloat(_t_v27), asfloat(v20))); // 02864
                                    _t_v28 = asuint(mul_legacy(asfloat(_t_v28), asfloat(_t_v29))); // 0286c
                                    bool _hit = (asfloat(_t_v30) < asfloat(_t_v28)); bool _c_in = and(_hit, asfloat(v26) < asfloat(v20)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v5), 1.0f)), 0x3f800000u); // 02880
                                    uint _e_v20 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v20))); // 02890
                                    uint _e_v27 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 02894
                                    uint _e_v5 = asuint(fsub(1.0f, asfloat(v5))); // 02898
                                    _e_v20 = asuint(fsub(asfloat(_e_v20), asfloat(v26))); // 0289c
                                    bool _ec = (abs(asfloat(_e_v20)) < asfloat(_e_v27)); // 028a0
                                    uint _e_res = select(_ec, _e_v5, 0x3f800000u); // 028a8
                                    v27 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v5 = asuint(fadd(asfloat(v19), asfloat(v24))); // 028b0
                                v19 = asuint(fadd(asfloat(v22), asfloat(v25))); // 028b4
                                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 028b8
                                v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 028bc
                                v20 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v5))); // 028d0
                                v22 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v19))); // 028d8
                                v26 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 028e4
                                v4 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 028e8
                                { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v20), asfloat(v22)), 0.0f); v22 = asuint(t.x); } // 028ec
                                v20 = asuint(fadd(asfloat(v23), asfloat(v21))); // 028f8
                                v21 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 028fc
                                v23 = asuint(fmad(asfloat(v26), asfloat(v9), asfloat(v20))); // 02904
                                vcc = (0.0f > asfloat(v22)); // 02910
                                v22 = 0x7fffffffu & v22; // 02914
                                v16 = select(vcc, v10, v15); // 0291c
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v27 = asuint(fadd(asfloat(s59), 1.0f)); // 02928
                                    uint _t_v28 = select(vcc, v12, v14); // 02930
                                    uint _t_v29 = asuint(fsub(asfloat(_t_v27), asfloat(v22))); // 02938
                                    uint _t_v30 = asuint(fsub(asfloat(_t_v27), asfloat(v23))); // 0293c
                                    _t_v28 = asuint(mul_legacy(asfloat(_t_v28), asfloat(_t_v29))); // 02944
                                    bool _hit = (asfloat(_t_v30) < asfloat(_t_v28)); bool _c_in = and(_hit, asfloat(v22) < asfloat(v23)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v16), 1.0f)), 0x3f800000u); // 02958
                                    uint _e_v23 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v23))); // 02968
                                    uint _e_v27 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 0296c
                                    uint _e_v16 = asuint(fsub(1.0f, asfloat(v16))); // 02970
                                    uint _e_v22 = asuint(fsub(asfloat(_e_v23), asfloat(v22))); // 02974
                                    bool _ec = (abs(asfloat(_e_v22)) < asfloat(_e_v27)); // 02978
                                    uint _e_res = select(_ec, _e_v16, 0x3f800000u); // 02980
                                    v27 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v22 = asuint(fadd(asfloat(v5), asfloat(v24))); // 02988
                                v23 = asuint(fadd(asfloat(v19), asfloat(v25))); // 0298c
                                v5 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 02990
                                v16 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 02994
                                v19 = asuint(fmad(asfloat(v5), asfloat(v9), asfloat(v22))); // 029a8
                                v24 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v23))); // 029b0
                                { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v19), asfloat(v24)), 0.0f); v28 = asuint(t.x); } // 029bc
                                v19 = asuint(fadd(asfloat(v20), asfloat(v26))); // 029c8
                                v20 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 029cc
                                v24 = asuint(mul_legacy(asfloat(v21), asfloat(v27))); // 029d0
                                v21 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 029d4
                                v25 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v19))); // 029dc
                                vcc = (0.0f > asfloat(v28)); // 029e8
                                v26 = 0x7fffffffu & v28; // 029ec
                                v4 = select(vcc, v10, v15); // 029f4
                                { // branchless raymarch step (v13 == 0xffffffffu)
                                    uint _t_v27 = asuint(fadd(asfloat(s59), 1.0f)); // 02a00
                                    uint _t_v28 = select(vcc, v12, v14); // 02a08
                                    uint _t_v29 = asuint(fsub(asfloat(_t_v27), asfloat(v26))); // 02a10
                                    uint _t_v30 = asuint(fsub(asfloat(_t_v27), asfloat(v25))); // 02a14
                                    _t_v28 = asuint(mul_legacy(asfloat(_t_v28), asfloat(_t_v29))); // 02a1c
                                    bool _hit = (asfloat(_t_v30) < asfloat(_t_v28)); bool _c_in = and(_hit, asfloat(v26) < asfloat(v25)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                                    uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v4), 1.0f)), 0x3f800000u); // 02a30
                                    uint _e_v25 = asuint(fmad(asfloat(v8), asfloat(v21), asfloat(v25))); // 02a40
                                    uint _e_v27 = asuint(mul_legacy(asfloat(v8), asfloat(v21))); // 02a44
                                    uint _e_v4 = asuint(fsub(1.0f, asfloat(v4))); // 02a48
                                    _e_v25 = asuint(fsub(asfloat(_e_v25), asfloat(v26))); // 02a4c
                                    bool _ec = (abs(asfloat(_e_v25)) < asfloat(_e_v27)); // 02a50
                                    uint _e_res = select(_ec, _e_v4, 0x3f800000u); // 02a58
                                    v27 = select(0xffffffffu == v13, _t_res, _e_res);
                                }
                                v22 = asuint(fadd(asfloat(v22), asfloat(v5))); // 02a60
                                v23 = asuint(fadd(asfloat(v23), asfloat(v16))); // 02a64
                                v18 = asuint(fsub(asfloat(v18), asfloat(v22))); // 02a78
                                v17 = asuint(fsub(asfloat(v17), asfloat(v23))); // 02a7c
                                v4 = asuint(mul_legacy(asfloat(v24), asfloat(v27))); // 02a84
                                v18 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(v22))); // 02a88
                                v17 = asuint(fmad(asfloat(v17), asfloat(v9), asfloat(v23))); // 02a90
                                { float4 t = tex(e_0_540).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v18), asfloat(v17)), 0.0f); v17 = asuint(t.x); } // 02a98
                                vcc = (0.0f > asfloat(v17)); // 02aa8
                                do_half1_ray2 = true;
                            }
                        }
                    }
                }
            } else {
                do_half2 = true;
            }
        }
    }

    // ---- 0x2aac: console wave s_bcnt1(vcc) across 64-lane wave via top-level wave_flags ----
    if (and(do_half1_ray2, vcc)) wave_flags[0u + (gi >> 6u)] = 1u; // 02aac
    GroupMemoryBarrierWithGroupSync();
    if (do_half1_ray2) {
        scc = wave_flags[0u + (gi >> 6u)] != 0u; // 02ab0
        if (scc) {
            v24 = asuint(fmul(asfloat(v11), asfloat(v16))); // 02ab4
            v25 = asuint(fmul(asfloat(v11), asfloat(v5))); // 02ab8
            v18 = asuint(fadd(asfloat(v19), asfloat(v20))); // 02abc
            v19 = asuint(fmul(asfloat(v11), asfloat(v20))); // 02ac0
            v17 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v23))); // 02ac4
            v16 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v22))); // 02acc
            { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v16), asfloat(v17)), 0.0f); v17 = asuint(t.x); } // 02ad4
            v16 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 02adc
            vcc = (0.0f > asfloat(v17)); // 02aec
            v20 = 0x7fffffffu & v17; // 02af0
            v5 = select(vcc, 0x3f800000u, 0x00000000u); // 02af8
            v26 = asuint(mul_legacy(asfloat(v5), asfloat(v15))); // 02b00
            v5 = asuint(fmul(asfloat(v11), asfloat(v21))); // 02b04
            v17 = select(vcc, v10, v26); // 02b08
            { // branchless raymarch step (v13 == 0xffffffffu)
                uint _t_v21 = asuint(fadd(asfloat(s59), 1.0f)); // 02b14
                uint _t_v26 = select(vcc, v12, v14); // 02b1c
                uint _t_v27 = asuint(fsub(asfloat(_t_v21), asfloat(v20))); // 02b24
                _t_v21 = asuint(fsub(asfloat(_t_v21), asfloat(v16))); // 02b28
                _t_v27 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 02b2c
                bool _hit = (asfloat(_t_v21) < asfloat(_t_v27)); bool _c_in = and(_hit, asfloat(v20) < asfloat(v16)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v17), asfloat(_sgn), 1.0f)), 0x3f800000u); // 02b44
                uint _e_v16 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v16))); // 02b54
                uint _e_v21 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 02b58
                uint _e_v17 = asuint(fsub(1.0f, asfloat(v17))); // 02b5c
                _e_v16 = asuint(fsub(asfloat(_e_v16), asfloat(v20))); // 02b60
                bool _ec = (abs(asfloat(_e_v16)) < asfloat(_e_v21)); // 02b64
                uint _e_res = select(_ec, _e_v17, 0x3f800000u); // 02b6c
                v26 = select(0xffffffffu == v13, _t_res, _e_res);
            }
            v16 = asuint(fadd(asfloat(v22), asfloat(v25))); // 02b74
            v21 = asuint(fmul(asfloat(v11), asfloat(v25))); // 02b78
            v17 = asuint(fadd(asfloat(v23), asfloat(v24))); // 02b7c
            v20 = asuint(fmul(asfloat(v11), asfloat(v24))); // 02b80
            v22 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 02b90
            v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 02b9c
            v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 02ba8
            v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 02bac
            v4 = asuint(mul_legacy(asfloat(v26), asfloat(v4))); // 02bb0
            { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v23)), 0.0f); v22 = asuint(t.x); } // 02bb4
            v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 02bc0
            v25 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 02bc8
            vcc = (0.0f > asfloat(v22)); // 02bd4
            v24 = 0x7fffffffu & v22; // 02bd8
            v23 = select(vcc, 0x3f800000u, 0x00000000u); // 02be0
            v23 = asuint(mul_legacy(asfloat(v23), asfloat(v15))); // 02be8
            v23 = select(vcc, v10, v23); // 02bec
            { // branchless raymarch step (v13 == 0xffffffffu)
                uint _t_v22 = asuint(fadd(asfloat(s59), 1.0f)); // 02bf8
                uint _t_v26 = select(vcc, v12, v14); // 02c00
                uint _t_v27 = asuint(fsub(asfloat(_t_v22), asfloat(v24))); // 02c08
                uint _t_v28 = asuint(fsub(asfloat(_t_v22), asfloat(v25))); // 02c0c
                _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 02c14
                bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v24) < asfloat(v25)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 02c28
                uint _e_v25 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v25))); // 02c38
                uint _e_v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 02c3c
                uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 02c40
                uint _e_v24 = asuint(fsub(asfloat(_e_v25), asfloat(v24))); // 02c44
                bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v22)); // 02c48
                uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 02c50
                v22 = select(0xffffffffu == v13, _t_res, _e_res);
            }
            v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 02c58
            v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 02c5c
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 02c60
            v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 02c64
            v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 02c78
            v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 02c80
            v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 02c8c
            v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 02c90
            v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 02c94
            { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 02c98
            v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 02ca4
            v25 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 02cac
            vcc = (0.0f > asfloat(v23)); // 02cb8
            v24 = select(vcc, 0x3f800000u, 0x00000000u); // 02cbc
            v26 = asuint(mul_legacy(asfloat(v24), asfloat(v15))); // 02cc4
            v24 = 0x7fffffffu & v23; // 02cc8
            v23 = select(vcc, v10, v26); // 02cd0
            { // branchless raymarch step (v13 == 0xffffffffu)
                uint _t_v22 = asuint(fadd(asfloat(s59), 1.0f)); // 02cdc
                uint _t_v26 = select(vcc, v12, v14); // 02ce4
                uint _t_v27 = asuint(fsub(asfloat(_t_v22), asfloat(v24))); // 02cec
                uint _t_v28 = asuint(fsub(asfloat(_t_v22), asfloat(v25))); // 02cf0
                _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 02cf8
                bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v24) < asfloat(v25)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 02d0c
                uint _e_v25 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v25))); // 02d1c
                uint _e_v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 02d20
                uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 02d24
                uint _e_v24 = asuint(fsub(asfloat(_e_v25), asfloat(v24))); // 02d28
                bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v22)); // 02d2c
                uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 02d34
                v22 = select(0xffffffffu == v13, _t_res, _e_res);
            }
            v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 02d3c
            v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 02d40
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 02d44
            v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 02d48
            v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 02d5c
            v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 02d64
            v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 02d70
            v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 02d74
            v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 02d78
            { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 02d7c
            v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 02d88
            vcc = (0.0f > asfloat(v23)); // 02d94
            v25 = 0x7fffffffu & v23; // 02d98
            v24 = select(vcc, 0x3f800000u, 0x00000000u); // 02da0
            v26 = asuint(mul_legacy(asfloat(v24), asfloat(v15))); // 02da8
            v24 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 02dac
            v23 = select(vcc, v10, v26); // 02db4
            { // branchless raymarch step (v13 == 0xffffffffu)
                uint _t_v22 = asuint(fadd(asfloat(s59), 1.0f)); // 02dc0
                uint _t_v26 = select(vcc, v12, v14); // 02dc8
                uint _t_v27 = asuint(fsub(asfloat(_t_v22), asfloat(v25))); // 02dd0
                uint _t_v28 = asuint(fsub(asfloat(_t_v22), asfloat(v24))); // 02dd4
                _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 02ddc
                bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v24)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 02df0
                uint _e_v24 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v24))); // 02e00
                uint _e_v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 02e04
                uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 02e08
                _e_v24 = asuint(fsub(asfloat(_e_v24), asfloat(v25))); // 02e0c
                bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v22)); // 02e10
                uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 02e18
                v22 = select(0xffffffffu == v13, _t_res, _e_res);
            }
            v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 02e20
            v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 02e24
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 02e28
            v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 02e2c
            v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 02e40
            v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 02e48
            v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 02e54
            v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 02e58
            v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 02e5c
            { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 02e60
            v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 02e6c
            vcc = (0.0f > asfloat(v23)); // 02e78
            v25 = 0x7fffffffu & v23; // 02e7c
            v24 = select(vcc, 0x3f800000u, 0x00000000u); // 02e84
            v26 = asuint(mul_legacy(asfloat(v24), asfloat(v15))); // 02e8c
            v24 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 02e90
            v23 = select(vcc, v10, v26); // 02e98
            { // branchless raymarch step (v13 == 0xffffffffu)
                uint _t_v22 = asuint(fadd(asfloat(s59), 1.0f)); // 02ea4
                uint _t_v26 = select(vcc, v12, v14); // 02eac
                uint _t_v27 = asuint(fsub(asfloat(_t_v22), asfloat(v25))); // 02eb4
                uint _t_v28 = asuint(fsub(asfloat(_t_v22), asfloat(v24))); // 02eb8
                _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 02ec0
                bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v24)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 02ed4
                uint _e_v24 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v24))); // 02ee4
                uint _e_v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 02ee8
                uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 02eec
                _e_v24 = asuint(fsub(asfloat(_e_v24), asfloat(v25))); // 02ef0
                bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v22)); // 02ef4
                uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 02efc
                v22 = select(0xffffffffu == v13, _t_res, _e_res);
            }
            v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 02f04
            v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 02f08
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 02f0c
            v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 02f10
            v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 02f24
            v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 02f2c
            v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 02f38
            v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 02f3c
            v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 02f40
            { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 02f44
            v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 02f50
            vcc = (0.0f > asfloat(v23)); // 02f5c
            v25 = 0x7fffffffu & v23; // 02f60
            v24 = select(vcc, 0x3f800000u, 0x00000000u); // 02f68
            v26 = asuint(mul_legacy(asfloat(v24), asfloat(v15))); // 02f70
            v24 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 02f74
            v22 = select(vcc, v10, v26); // 02f7c
            { // branchless raymarch step (v13 == 0xffffffffu)
                uint _t_v23 = asuint(fadd(asfloat(s59), 1.0f)); // 02f88
                uint _t_v26 = select(vcc, v12, v14); // 02f90
                uint _t_v27 = asuint(fsub(asfloat(_t_v23), asfloat(v25))); // 02f98
                uint _t_v28 = asuint(fsub(asfloat(_t_v23), asfloat(v24))); // 02f9c
                _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 02fa4
                bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v24)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v22), asfloat(_sgn), 1.0f)), 0x3f800000u); // 02fb8
                uint _e_v24 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v24))); // 02fc8
                uint _e_v23 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 02fcc
                uint _e_v22 = asuint(fsub(1.0f, asfloat(v22))); // 02fd0
                _e_v24 = asuint(fsub(asfloat(_e_v24), asfloat(v25))); // 02fd4
                bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v23)); // 02fd8
                uint _e_res = select(_ec, _e_v22, 0x3f800000u); // 02fe0
                v23 = select(0xffffffffu == v13, _t_res, _e_res);
            }
            v22 = asuint(fadd(asfloat(v16), asfloat(v21))); // 02fe8
            v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 02fec
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 02ff0
            v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 02ff4
            v16 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v22))); // 03008
            v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 03010
            v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 0301c
            v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 03020
            { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v16), asfloat(v24)), 0.0f); v24 = asuint(t.x); } // 03024
            v25 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 03038
            vcc = (0.0f > asfloat(v24)); // 03044
            v24 = 0x7fffffffu & v24; // 03048
            v16 = select(vcc, 0x3f800000u, 0x00000000u); // 03050
            v26 = asuint(mul_legacy(asfloat(v16), asfloat(v15))); // 03058
            v16 = asuint(mul_legacy(asfloat(v23), asfloat(v4))); // 0305c
            v4 = asuint(fmul(asfloat(v11), asfloat(v5))); // 03060
            v23 = select(vcc, v10, v26); // 03064
            { // branchless raymarch step (v13 == 0xffffffffu)
                uint _t_v5 = asuint(fadd(asfloat(s59), 1.0f)); // 03070
                uint _t_v26 = select(vcc, v12, v14); // 03078
                uint _t_v27 = asuint(fsub(asfloat(_t_v5), asfloat(v24))); // 03080
                uint _t_v28 = asuint(fsub(asfloat(_t_v5), asfloat(v25))); // 03084
                _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 0308c
                bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v24) < asfloat(v25)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 030a0
                uint _e_v25 = asuint(fmad(asfloat(v4), asfloat(v8), asfloat(v25))); // 030b0
                uint _e_v5 = asuint(mul_legacy(asfloat(v4), asfloat(v8))); // 030b4
                uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 030b8
                uint _e_v24 = asuint(fsub(asfloat(_e_v25), asfloat(v24))); // 030bc
                bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v5)); // 030c0
                uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 030c8
                v5 = select(0xffffffffu == v13, _t_res, _e_res);
            }
            v23 = asuint(fadd(asfloat(v17), asfloat(v20))); // 030d0
            v22 = asuint(fadd(asfloat(v22), asfloat(v21))); // 030d4
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 030d8
            v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 030dc
            v22 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v22))); // 030f0
            v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v23))); // 030f4
            v17 = asuint(fadd(asfloat(v18), asfloat(v19))); // 030fc
            v18 = asuint(fmul(asfloat(v11), asfloat(v19))); // 03100
            v5 = asuint(mul_legacy(asfloat(v5), asfloat(v16))); // 03104
            { float4 t = heap_tex(heap0).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v23)), 0.0f); v20 = asuint(t.x); } // 03108
            v17 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(v17))); // 0311c
            vcc = (0.0f > asfloat(v20)); // 03124
            v21 = select(vcc, 0x3f800000u, 0x00000000u); // 03128
            v19 = asuint(mul_legacy(asfloat(v21), asfloat(v15))); // 03130
            v15 = 0x7fffffffu & v20; // 03134
            v9 = select(vcc, v10, v19); // 0313c
            { // branchless raymarch step (v13 == 0xffffffffu)
                uint _t_v4 = asuint(fadd(asfloat(s59), 1.0f)); // 03148
                uint _t_v8 = select(vcc, v12, v14); // 03150
                uint _t_v10 = asuint(fsub(asfloat(_t_v4), asfloat(v15))); // 03158
                uint _t_v11 = asuint(fsub(asfloat(_t_v4), asfloat(v17))); // 0315c
                _t_v8 = asuint(mul_legacy(asfloat(_t_v8), asfloat(_t_v10))); // 03164
                bool _hit = (asfloat(_t_v11) < asfloat(_t_v8)); bool _c_in = and(_hit, asfloat(v15) < asfloat(v17)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v9), asfloat(_sgn), 1.0f)), 0x3f800000u); // 03178
                uint _e_v11 = asuint(fmul(asfloat(v11), asfloat(v4))); // 03188
                uint _e_v9 = asuint(fsub(1.0f, asfloat(v9))); // 0318c
                uint _e_v17 = asuint(fmad(asfloat(_e_v11), asfloat(v8), asfloat(v17))); // 03190
                _e_v11 = asuint(mul_legacy(asfloat(_e_v11), asfloat(v8))); // 03194
                uint _e_v8 = asuint(fsub(asfloat(_e_v17), asfloat(v15))); // 03198
                bool _ec = (abs(asfloat(_e_v8)) < asfloat(_e_v11)); // 0319c
                uint _e_res = select(_ec, _e_v9, 0x3f800000u); // 031a4
                v4 = select(0xffffffffu == v13, _t_res, _e_res);
            }
            v4 = asuint(mul_legacy(asfloat(v4), asfloat(v5))); // 031ac
        }
        do_half1_blend = true;
    }
    if (do_half1_blend) {
        v5 = asuint(fadd(-1.0f, asfloat(v4))); // 031b4
        v2 = asuint(saturate(mul_legacy(asfloat(v7), asfloat(v2)))); // 031b8
        v5 = asuint(fmad(asfloat(v5), asfloat(v6), 1.0f)); // 031c0
        v4 = asuint(fsub(asfloat(v4), asfloat(v5))); // 031c8
        v5 = asuint(saturate(fmad(asfloat(v4), asfloat(v2), asfloat(v5)))); // 031cc
        v3 = asuint(mul_legacy(asfloat(v5), asfloat(v3))); // 031d4
    }
    if (do_half1_final) {
        { uint2 w = cbv_at(e_1_120, 0x58u); s0 = view_dword(w, 0u); } // 031dc
        v2 = asuint(fsub(1.0f, asfloat(v3))); // 031e4
        v26 = 0x3f800000u; // 031e8
        v3 = asuint(fmad(asfloat(s0), asfloat(v2), asfloat(v3))); // 031f0
    }

    if (do_half2) {
        { float4 t = tex(e_0_4a0).Load(int3(int(v19), int(v14), 0)); v26 = asuint(t.x); } // 03204
        v27 = v15 >> (0x00000006u & 31u); // 03210
        { uint2 w = cbv_at(e_1_120, 0x30u); s36 = view_dword(w, 0u); s37 = view_dword(w, 1u); s38 = view_dword(w, 2u); s39 = view_dword(w, 3u); } // 03214
        { uint2 w = cbv_at(e_1_120, 0x118u); s33 = view_dword(w, 0u); } // 0321c
        vcc = (0.0f == asfloat(v30)); // 03224
        v3 = 0x3f800000u; // 03228
        v27 = 0x00000001u & v27; // 0322c
        m0 = (0x00000001u == v27); // 03230
        vcc = and(vcc, m0); scc = vcc; // 03238
        s2 = s33 >> (0x00000001u & 31u); scc = (s2 != 0u); // 03240
        s2 = 0x00000001u & s2; scc = (s2 != 0u); // 03244
        scc = (s2 == 0x00000001u); // 03248
        m20 = scc; // 0324c
        v26 = asuint(fsub(asfloat(v29), asfloat(v26))); // 03254
        v26 = asuint(rcp_(asfloat(v26))); // 03258
        v26 = asuint(mul_legacy(asfloat(s32), asfloat(v26))); // 0325c
        v26 = select(vcc, v26, v2); // 03260
        vcc = !m64; scc = vcc; // 03264
        v27 = asuint(fadd(asfloat(0xc2960000u), asfloat(v26))); // 03268
        v27 = asuint(saturate(mul_legacy(asfloat(0x3dcccccdu), asfloat(v27)))); // 03270
        v27 = select(m20, v27, 0x3f800000u); // 0327c
        if (vcc) { // 03284
            v3 = asuint(fmad(asfloat(v26), asfloat(v24), asfloat(s36))); // 03298
            v24 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(s37))); // 032a0
            v25 = asuint(fmad(asfloat(v26), asfloat(v25), asfloat(s38))); // 032a8
            v23 = 0x00000000u; // 032b0
            v30 = 0x3f800000u; // 032b4
            { uint2 w = raw_const(e_0_120, sh_0_120, 0x244u); s22 = view_dword(w, 0u); s23 = view_dword(w, 1u); } // 032bc
            { uint2 w = cbv_at(e_1_e0, 0x210u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); s10 = view_dword(w, 2u); s11 = view_dword(w, 3u); s12 = view_dword(w, 4u); s13 = view_dword(w, 5u); s14 = view_dword(w, 6u); s15 = view_dword(w, 7u); } // 032c4
            { uint2 w = cbv_at(e_1_e0, 0x230u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 032cc
            v28 = asuint(mul_legacy(asfloat(s8), asfloat(v3))); // 032d8
            v29 = asuint(mul_legacy(asfloat(s12), asfloat(v3))); // 032dc
            v3 = asuint(mul_legacy(asfloat(s16), asfloat(v3))); // 032e0
            v28 = asuint(fmad(asfloat(s9), asfloat(v24), asfloat(v28))); // 032e4
            v29 = asuint(fmad(asfloat(s13), asfloat(v24), asfloat(v29))); // 032e8
            v3 = asuint(fmad(asfloat(s17), asfloat(v24), asfloat(v3))); // 032ec
            v28 = asuint(fmad(asfloat(s10), asfloat(v25), asfloat(v28))); // 032f0
            v29 = asuint(fmad(asfloat(s14), asfloat(v25), asfloat(v29))); // 032f4
            v3 = asuint(fmad(asfloat(s18), asfloat(v25), asfloat(v3))); // 032f8
            v28 = asuint(fadd(asfloat(s11), asfloat(v28))); // 032fc
            v29 = asuint(fadd(asfloat(s15), asfloat(v29))); // 03300
            v3 = asuint(fadd(asfloat(s19), asfloat(v3))); // 03304
            v24 = asuint(fmad(asfloat(v28), 2.0f, -1.0f)); // 03308
            v25 = asuint(fmad(asfloat(v29), 2.0f, -1.0f)); // 03310
            m0 = (abs(asfloat(v24)) <= 1.0f); // 0331c
            m2 = (abs(asfloat(v25)) <= 1.0f); // 03324
            v32 = 0x7fffffffu & v24; // 0332c
            v33 = 0x7fffffffu & v25; // 03334
            v24 = v23; // 0333c
            v25 = v23; // 03340
            m0 = and(m0, m2); scc = m0; // 03344
            if (m0) { // 0334c
                v23 = 0x3f800000u; // 03358
                { float4 t = tex(e_0_4e0).SampleLevel(SAMPLER_00000092_00c00000_14500000_00000000, float2(asfloat(v28), asfloat(v29)), asfloat(v23)); v23 = asuint(t.x); v24 = asuint(t.y); v25 = asuint(t.z); } // 03378
                v28 = asuint(vmax(asfloat(v32), asfloat(v33))); // 03384
                v28 = asuint(fadd(asfloat(0xbf666666u), asfloat(v28))); // 03388
                v30 = asuint(saturate(mul_legacy(asfloat(0x41200000u), asfloat(v28)))); // 03390
            }
            v3 = asuint(fmad(asfloat(v24), asfloat(v3), fneg(asfloat(v23)))); // 033a4
            v3 = asuint(vmax(0.0f, asfloat(v3))); // 033ac
            v3 = asuint(vmin(asfloat(v25), asfloat(v3))); // 033b0
            v3 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v3))); // 033b4
            v3 = asuint(exp2_(asfloat(v3))); // 033bc
            v3 = asuint(saturate(fadd(asfloat(v3), asfloat(s23)))); // 033c0
            v23 = asuint(fsub(asfloat(s22), asfloat(v3))); // 033c8
            v3 = asuint(fmad(asfloat(v23), asfloat(v30), asfloat(v3))); // 033cc
        }
        v9 = uint(int(asfloat(v9))); // 033d8
        v20 = uint(int(asfloat(v20))); // 033dc
        vcc = (0x00000000u == v21); // 033e8
        s23 = s33 & 0x00000002u; scc = (s23 != 0u); // 033ec
        v9 = 0x0000003fu & v9; // 033f0
        v23 = 0x0000003fu & v20; // 033f4
        v20 = 0x00000000u; // 033f8
        { float4 t = tex_array(e_0_5e0).Load(int4(int(v9), int(v23), int(v20), 0)); v9 = asuint(t.x); } // 03400
        { uint2 w = raw_const(e_0_140, sh_0_140, 0x5f0u); s22 = view_dword(w, 0u); } // 0340c
        s0 = s22 & 0x0000003fu; scc = (s0 != 0u); // 03418
        v23 = asuint(float(s0 & 0xffu)); // 0341c
        m0 = (0.0f < asfloat(v31)); // 03420
        m2 = and(vcc, m0); scc = m2; // 03428
        v9 = asuint(fmad(asfloat(0x3f1e377au), asfloat(v23), asfloat(v9))); // 03430
        v9 = asuint(fract_(asfloat(v9))); // 03438
        if (m2) { // 03440
            { uint2 w = raw_at(e_0_260, sh_0_260, (v22 * 48u + 12u)); v20 = view_dword(w, 0u); } // 03450
            v20 = v20 >> (0x00000010u & 31u); // 03468
            { uint2 w = raw_at(e_0_60, sh_0_60, (v20 * 32u + 24u)); v20 = view_dword(w, 0u); } // 03470
            v20 = bfe_u32(v20, 0x00000014u, 0x00000001u); // 0347c
        }
        v22 = 0x3f800000u; // 03488
        if (0x00000000u != v20) { // 03494
            { uint2 w = raw_const(e_1_0, sh_1_0, 0x110u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); s10 = view_dword(w, 2u); s11 = view_dword(w, 3u); } // 03498
            v20 = asuint(mul_legacy(asfloat(s9), asfloat(v8))); // 034a4
            v20 = asuint(fmad(asfloat(s8), asfloat(v7), asfloat(v20))); // 034a8
            v20 = asuint(fmad(asfloat(s10), asfloat(v6), asfloat(v20))); // 034ac
            v20 = asuint(saturate(mul_legacy(asfloat(0x40a00000u), asfloat(v20)))); // 034b0
            v22 = asuint(fadd(fmul(-2.0f, asfloat(v20)), asfloat(0x40400000u))); // 034bc
            v20 = asuint(mul_legacy(asfloat(v20), asfloat(v20))); // 034c4
            v22 = asuint(saturate(fmad(fneg(asfloat(v20)), asfloat(v22), 1.0f))); // 034c8
        }
        v3 = asuint(mul_legacy(asfloat(v22), asfloat(v3))); // 034d4
        vcc = (asfloat(0x38d1b717u) < asfloat(v22)); // 034d8
        v3 = select(vcc, v3, v22); // 034e4
        do_half2_final = true;
        if (asfloat(0x38d1b717u) < asfloat(v3)) { // 034f0
            v20 = asuint(fsub(1.0f, asfloat(v27))); // 034f4
            vcc = !m62; scc = vcc; // 034f8
            if (vcc) { // 034fc
                v22 = select(m20, 0x00000000u, v20); // 03508
                scc = (s23 == 0x00000000u); // 03510
                if (scc) { // 03514
                    { uint2 w = raw_const(e_0_140, sh_0_140, 0x5fcu); s2 = view_dword(w, 0u); s3 = view_dword(w, 1u); } // 03518
                    v23 = s2 + v19; // 03524
                    v24 = s3 + v14; // 03528
                    v23 = asuint(float(v23)); // 03530
                    v24 = asuint(float(v24)); // 03534
                    v23 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v23))); // 03538
                    v24 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v24))); // 03540
                    v25 = asuint(fract_(asfloat(v23))); // 03548
                    vcc = (asfloat(v23) >= fneg(asfloat(v23))); // 0354c
                    v23 = select(vcc, v25, asuint(fneg(asfloat(v25)))); // 03554
                    v25 = asuint(fract_(asfloat(v24))); // 0355c
                    vcc = (asfloat(v24) >= fneg(asfloat(v24))); // 03560
                    v23 = asuint(mul_legacy(asfloat(0x40400000u), asfloat(v23))); // 03568
                    v24 = select(vcc, v25, asuint(fneg(asfloat(v25)))); // 03570
                    v23 = asuint(fmad(asfloat(0x41100000u), asfloat(v24), asfloat(v23))); // 03578
                    v23 = uint(int(asfloat(v23))); // 03580
                    v23 = s22 + v23; // 03584
                    v24 = mul_hi_u32(0x38e38e39u, v23); // 03588
                    v24 = v24 >> (0x00000001u & 31u); // 03594
                    v24 = (v24 << (0x00000003u & 31u)) + v24; // 03598
                    v24 = v23 - v24; // 035a0
                    v23 = 0x3f666666u; // 035a4
                    { uint _j = bfe_u32(0x18476352u, 0x0000001cu & ((v24 << 2u) + 0x0000001cu), 4u);
                      v23 = select(0x00000000u != v24, asuint(mul_legacy(asfloat(0x3dcccccdu), float(_j & 0xffu))), v23); } // 035ac
                    v24 = asuint(mul_legacy(0.5f, asfloat(v23))); // 035d8
                    v25 = asuint(float(v19)); // 035dc
                    v19 = v19 >> (0x00000001u & 31u); // 035e8
                    v24 = asuint(trunc_(asfloat(v24))); // 035ec
                    v28 = v25; // 035f0
                    v30 = v25; // 035f4
                    v23 = asuint(fmad(asfloat(v23), 0.5f, fneg(asfloat(v24)))); // 035f8
                    v24 = asuint(float(v14)); // 03600
                    v14 = v14 >> (0x00000001u & 31u); // 03604
                    v27 = asuint(sin_turns(asfloat(v23))); // 03608
                    v29 = v24; // 0360c
                    v31 = v24; // 03610
                    v23 = asuint(cos_turns(asfloat(v23))); // 03614
                    v30 = asuint(fmad(asfloat(0x3f866666u), asfloat(v27), asfloat(v30))); // 03618
                    v29 = asuint(fmad(asfloat(0x3f866666u), asfloat(v27), asfloat(v29))); // 03620
                    v24 = asuint(fmad(asfloat(0xbf866666u), asfloat(v27), asfloat(v24))); // 03628
                    v31 = asuint(fmad(asfloat(0x3f866666u), asfloat(v23), asfloat(v31))); // 03630
                    v28 = asuint(fmad(asfloat(0xbf866666u), asfloat(v23), asfloat(v28))); // 03638
                    v25 = asuint(fmad(asfloat(0x3f866666u), asfloat(v23), asfloat(v25))); // 03640
                    v27 = uint(asfloat(v29)); // 03648
                    v24 = uint(asfloat(v24)); // 0364c
                    v29 = uint(asfloat(v31)); // 03650
                    v23 = uint(asfloat(v28)); // 03654
                    v28 = uint(asfloat(v30)); // 03658
                    v25 = uint(asfloat(v25)); // 0365c
                    v27 = v27 >> (0x00000001u & 31u); // 03660
                    v29 = v29 >> (0x00000001u & 31u); // 03664
                    v23 = v23 >> (0x00000001u & 31u); // 03668
                    v28 = v28 >> (0x00000001u & 31u); // 0366c
                    v24 = v24 >> (0x00000001u & 31u); // 03670
                    v25 = v25 >> (0x00000001u & 31u); // 03674
                    { float4 t = tex(e_0_6a0).Load(int3(int(v23), int(v27), 0)); v30 = asuint(t.x); } // 0367c
                    { float4 t = tex(e_0_6a0).Load(int3(int(v28), int(v29), 0)); v31 = asuint(t.x); } // 03688
                    { float4 t = tex(e_0_6a0).Load(int3(int(v25), int(v24), 0)); v32 = asuint(t.x); } // 03694
                    { float4 t = tex(e_0_6a0).Load(int3(int(v23), int(v24), 0)); v33 = asuint(t.x); } // 036a0
                    { uint4 t = tex_u(e_0_6e0).Load(int3(int(v28), int(v29), 0)); v28 = t.x; } // 036ac
                    { uint4 t = tex_u(e_0_6e0).Load(int3(int(v23), int(v27), 0)); v27 = t.x; } // 036b8
                    { uint4 t = tex_u(e_0_6e0).Load(int3(int(v25), int(v24), 0)); v25 = t.x; } // 036c4
                    { uint4 t = tex_u(e_0_6e0).Load(int3(int(v23), int(v24), 0)); v23 = t.x; } // 036d0
                    { uint4 t = tex_u(e_0_6e0).Load(int3(int(v19), int(v14), 0)); v14 = t.x; } // 036dc
                    v24 = asuint(rcp_(abs(asfloat(v30)))); // 036ec
                    v19 = asuint(rcp_(abs(asfloat(v31)))); // 036f8
                    v31 = asuint(float(v28 & 0xffu)); // 03704
                    v28 = bfe_u32(v28, 0x0000000du, 0x00000001u); // 03708
                    v34 = bfe_u32(v23, 0x0000000du, 0x00000001u); // 03714
                    v23 = asuint(float(v23 & 0xffu)); // 0371c
                    v29 = asuint(rcp_(abs(asfloat(v32)))); // 03720
                    v24 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v24), 1.0f)); // 03728
                    v32 = bfe_u32(v27, 0x0000000du, 0x00000001u); // 03730
                    v28 = asuint(float(v28 & 0xffu)); // 03738
                    v23 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v23))); // 0373c
                    v30 = asuint(rcp_(abs(asfloat(v33)))); // 03744
                    v19 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v19), 1.0f)); // 0374c
                    m8 = (asfloat(0x3d99999au) > abs(asfloat(v24))); // 03754
                    v24 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v31))); // 03760
                    v33 = bfe_u32(v25, 0x0000000du, 0x00000001u); // 03768
                    v32 = asuint(float(v32 & 0xffu)); // 03770
                    m2 = (asfloat(0x3d99999au) > abs(asfloat(v19))); // 03774
                    v19 = asuint(float(v27 & 0xffu)); // 03780
                    v27 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v29), 1.0f)); // 03784
                    v29 = select(m8, 0x3f800000u, 0x00000000u); // 0378c
                    v26 = asuint(fmad(fneg(abs(asfloat(v26))), asfloat(v30), 1.0f)); // 03794
                    v31 = select(m2, 0x3f800000u, 0x00000000u); // 0379c
                    v25 = asuint(float(v25 & 0xffu)); // 037a4
                    m2 = (asfloat(0x3d99999au) > abs(asfloat(v27))); // 037a8
                    v19 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v19))); // 037b4
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v24))); // 037bc
                    v27 = asuint(fadd(asfloat(v29), asfloat(v31))); // 037c0
                    v28 = asuint(fadd(asfloat(v32), asfloat(v28))); // 037c4
                    v30 = select(m2, 0x3f800000u, 0x00000000u); // 037c8
                    m2 = (asfloat(0x3d99999au) > abs(asfloat(v26))); // 037d0
                    v32 = asuint(float(v33 & 0xffu)); // 037dc
                    v25 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v25))); // 037e0
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v31))); // 037e8
                    v19 = asuint(mul_legacy(asfloat(v19), asfloat(v19))); // 037ec
                    v26 = select(m2, 0x3f800000u, 0x00000000u); // 037f0
                    v27 = asuint(fadd(asfloat(v27), asfloat(v30))); // 037f8
                    v31 = v14 >> (0x0000000du & 31u); // 03800
                    v33 = asuint(float(v34 & 0xffu)); // 03804
                    v28 = asuint(fadd(asfloat(v28), asfloat(v32))); // 03808
                    v14 = asuint(float(v14 & 0xffu)); // 0380c
                    v24 = asuint(fmad(asfloat(v19), asfloat(v29), asfloat(v24))); // 03810
                    v19 = asuint(fadd(asfloat(v27), asfloat(v26))); // 03814
                    v25 = asuint(mul_legacy(asfloat(v25), asfloat(v25))); // 03818
                    v27 = 0x00000001u & v31; // 0381c
                    v28 = asuint(fadd(asfloat(v28), asfloat(v33))); // 03820
                    v14 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v14))); // 03824
                    v23 = asuint(mul_legacy(asfloat(v23), asfloat(v23))); // 0382c
                    v24 = asuint(fmad(asfloat(v25), asfloat(v30), asfloat(v24))); // 03830
                    v29 = asuint(rcp_(asfloat(v19))); // 03834
                    vcc = (0x00000001u == v27); // 03838
                    m2 = (0.0f < asfloat(v28)); // 0383c
                    v14 = asuint(mul_legacy(asfloat(v14), asfloat(v14))); // 03844
                    v24 = asuint(fmad(asfloat(v23), asfloat(v26), asfloat(v24))); // 03848
                    vcc = or(vcc, m2); scc = vcc; // 0384c
                    m2 = (0.0f == asfloat(v19)); // 03850
                    v14 = select(vcc, 0x00000000u, v14); // 03858
                    v23 = asuint(mul_legacy(asfloat(v24), asfloat(v29))); // 03860
                    v14 = select(m2, v14, v23); // 03864
                    v19 = asuint(saturate(fadd(asfloat(v14), asfloat(v22)))); // 0386c
                    v14 = select(vcc, v14, v19); // 03874
                    v3 = asuint(mul_legacy(asfloat(v14), asfloat(v3))); // 03878
                } else {
                    { uint4 t = tex_u(e_0_6e0).Load(int3(int(v19), int(v14), 0)); v14 = t.x; } // 03884
                    v14 = asuint(float(v14 & 0xffu)); // 03894
                    v19 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v14))); // 03898
                    v22 = asuint(saturate(fmad(asfloat(v19), asfloat(v19), asfloat(v22)))); // 038a0
                    v3 = asuint(mul_legacy(asfloat(v22), asfloat(v3))); // 038a8
                }
            }
            if (asfloat(0x38d1b717u) < asfloat(v3)) { // 038bc
                { uint2 w = cbv_at(e_1_120, 0x60u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 038c0
                { uint2 w = cbv_at(e_1_120, 0x128u); s20 = view_dword(w, 0u); } // 038c8
                v14 = v10 >> (0x00000003u & 31u); // 038d0
                { uint2 w = raw_const(e_1_0, sh_1_0, 0x110u); s12 = view_dword(w, 0u); s13 = view_dword(w, 1u); s14 = view_dword(w, 2u); s15 = view_dword(w, 3u); } // 038d4
                v19 = 0x00000003u & v10; // 038dc
                v20 = asuint(saturate(fadd(fmul(asfloat(v20), -2.0f), 1.0f))); // 038e0
                v22 = asuint(mul_legacy(asfloat(v6), asfloat(v2))); // 038e8
                v14 = 0x00000001u & v14; // 038ec
                vcc = (0x00000001u == v19); // 038f0
                v19 = asuint(mul_legacy(asfloat(v8), asfloat(v2))); // 038f4
                m2 = (0.0f == asfloat(v20)); // 038f8
                m8 = (0x00000001u == v14); // 03900
                v14 = asuint(mul_legacy(asfloat(v7), asfloat(v2))); // 03908
                m10 = or(vcc, m8); scc = m10; // 0390c
                vcc = and(m10, m2); scc = vcc; // 03910
                v12 = asuint(fmad(asfloat(s19), asfloat(v22), asfloat(v12))); // 03918
                v11 = asuint(fmad(asfloat(s19), asfloat(v19), asfloat(v11))); // 0391c
                v13 = asuint(fmad(asfloat(s19), asfloat(v14), asfloat(v13))); // 03920
                scc = (s20 != 0x00000000u); // 03924
                m40 = scc; // 03928
                v22 = s16;
                v23 = s18;
                { uint _s17_prev = s17;
                  { uint2 w = cbv_at(e_1_120, 0xf0u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 039a0
                  if (vcc) { // 03930 (fused 4x vcc CBV select)
                      { uint2 w = cbv_at(e_1_120, 0xb8u); s15 = view_dword(w, 0u); } v14 = s15;
                      { uint2 w = cbv_at(e_1_120, 0x98u); s15 = view_dword(w, 0u); } v23 = s15;
                      v19 = s18;
                      { uint2 w = cbv_at(e_1_120, 0xb4u); s15 = view_dword(w, 0u); } v24 = s15;
                  } else {
                      { uint2 w = cbv_at(e_1_120, 0x74u); s15 = view_dword(w, 0u); } v14 = asuint(fmad(asfloat(s15), asfloat(v20), asfloat(_s17_prev)));
                      { uint2 w = cbv_at(e_1_120, 0x78u); s15 = view_dword(w, 0u); } v23 = asuint(fmad(asfloat(s15), asfloat(v20), asfloat(v23)));
                      v19 = asuint(fmad(asfloat(s17), asfloat(v20), asfloat(s16)));
                      { uint2 w = cbv_at(e_1_120, 0x70u); s15 = view_dword(w, 0u); } v24 = asuint(fmad(asfloat(s15), asfloat(v20), asfloat(v22)));
                  } }
                m10 = (m2 != true); scc = m10; // 03a08
                if (m10) { // 03a10
                    { uint2 w = cbv_at(e_1_120, 0x100u); s16 = view_dword(w, 0u); s17 = view_dword(w, 1u); s18 = view_dword(w, 2u); s19 = view_dword(w, 3u); } // 03a18
                    { uint2 w = cbv_at(e_1_120, 0x110u); s15 = view_dword(w, 0u); } // 03a20
                    v22 = asuint(fsub(asfloat(s17), asfloat(s16))); // 03a2c
                    v25 = asuint(fsub(asfloat(v2), asfloat(s16))); // 03a34
                    v26 = asuint(fsub(asfloat(s18), asfloat(v19))); // 03a38
                    v27 = asuint(fsub(asfloat(s15), asfloat(v23))); // 03a3c
                    v22 = asuint(rcp_(asfloat(v22))); // 03a40
                    v22 = asuint(saturate(mul_legacy(asfloat(v25), asfloat(v22)))); // 03a44
                    v25 = asuint(fadd(fmul(-2.0f, asfloat(v22)), asfloat(0x40400000u))); // 03a4c
                    v22 = asuint(mul_legacy(asfloat(v22), asfloat(v22))); // 03a54
                    v22 = asuint(mul_legacy(asfloat(v22), asfloat(v25))); // 03a58
                    v25 = asuint(fsub(asfloat(s19), asfloat(v24))); // 03a5c
                    v19 = asuint(fmad(asfloat(v22), asfloat(v26), asfloat(v19))); // 03a60
                    v24 = asuint(fmad(asfloat(v25), asfloat(v22), asfloat(v24))); // 03a64
                    v23 = asuint(fmad(asfloat(v27), asfloat(v22), asfloat(v23))); // 03a68
                }
                v22 = 0x3f666666u; // 03a70
                m8 = (m8 != true); scc = m8; // 03a78
                if (m8) { // 03a80
                    { uint2 w = cbv_at(e_1_120, 0x114u); s10 = view_dword(w, 0u); } // 03a84
                    v22 = s10; // 03a90
                }
                v10 = v10 >> (0x00000006u & 31u); // 03a98
                v10 = 0x00000001u & v10; // 03a9c
                m8 = (0x00000001u == v10); // 03aa0
                m8 = or(m8, vcc); scc = m8; // 03aa8
                if (m8) { // 03ab4
                    v10 = asuint(mul_legacy(asfloat(v16), asfloat(v8))); // 03ab8
                    s8 = 0x3ba3d70au; // 03abc
                    v15 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v9), asfloat(s8))); // 03ac4
                    v10 = asuint(fmad(asfloat(v17), asfloat(v7), asfloat(v10))); // 03ad0
                    v10 = asuint(fmad(asfloat(v18), asfloat(v6), asfloat(v10))); // 03ad4
                    v10 = asuint(mul_legacy(asfloat(v10), asfloat(v10))); // 03ad8
                    v10 = asuint(saturate(fmad(fneg(asfloat(v10)), asfloat(v10), 1.0f))); // 03adc
                    v10 = asuint(mul_legacy(asfloat(v10), asfloat(v15))); // 03ae4
                    v13 = asuint(fmad(asfloat(v10), asfloat(v17), asfloat(v13))); // 03ae8
                    v11 = asuint(fmad(asfloat(v10), asfloat(v16), asfloat(v11))); // 03aec
                    v12 = asuint(fmad(asfloat(v10), asfloat(v18), asfloat(v12))); // 03af0
                } else {
                    v10 = 0x00000c20u & v15; // 03afc
                    m10 = (0x00000005u != v21); // 03b04
                    m8 = (0x00000000u == v10); // 03b0c
                    m0 = and(m0, m8); scc = m0; // 03b14
                    m0 = and(m0, m10); scc = m0; // 03b18
                    if (m0) { // 03b1c
                        v10 = asuint(mul_legacy(asfloat(v16), asfloat(v8))); // 03b20
                        s8 = 0x3ba3d70au; // 03b24
                        v15 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v9), asfloat(s8))); // 03b2c
                        v10 = asuint(fmad(asfloat(v17), asfloat(v7), asfloat(v10))); // 03b38
                        v10 = asuint(fmad(asfloat(v18), asfloat(v6), asfloat(v10))); // 03b3c
                        v10 = asuint(mul_legacy(asfloat(v10), asfloat(v10))); // 03b40
                        v10 = asuint(saturate(fmad(fneg(asfloat(v10)), asfloat(v10), 1.0f))); // 03b44
                        v10 = asuint(mul_legacy(asfloat(v10), asfloat(v15))); // 03b4c
                        v13 = asuint(fmad(asfloat(v10), asfloat(v17), asfloat(v13))); // 03b50
                        v11 = asuint(fmad(asfloat(v10), asfloat(v16), asfloat(v11))); // 03b54
                        v12 = asuint(fmad(asfloat(v10), asfloat(v18), asfloat(v12))); // 03b58
                    }
                }
                v10 = 0x3ecccccdu; // 03b60
                { uint2 w = cbv_at(e_1_120, 0xfcu); s8 = view_dword(w, 0u); } // 03b68
                v15 = select(vcc, v10, 0x40200000u); // 03b70
                v10 = asuint(sqrt_(asfloat(v23))); // 03b78
                v15 = asuint(vmax(asfloat(v2), asfloat(v15))); // 03b7c
                v15 = asuint(mul_legacy(asfloat(v15), asfloat(v24))); // 03b80
                if (m2) { // 03b88
                    v16 = 0x3e4ccccdu; // 03b8c
                    v16 = select(vcc, v16, 0x41000000u); // 03b94
                    v15 = asuint(vmin(asfloat(v16), asfloat(v15))); // 03b9c
                    v16 = s8; // 03ba4
                } else {
                    v16 = asuint(fmad(asfloat(0x3f266666u), asfloat(v20), 1.0f)); // 03bb0
                    s0 = s8 & 0xffffffefu; scc = (s0 != 0u); // 03bc0
                    v17 = s0; // 03bc8
                    m0 = (asfloat(v20) > asfloat(v9)); // 03bcc
                    v15 = asuint(fmad(asfloat(v15), asfloat(v16), asfloat(0xc1000000u))); // 03bd4
                    v16 = select(m0, v17, s8); // 03bdc
                    v15 = asuint(fmad(asfloat(v15), asfloat(v20), asfloat(0x41000000u))); // 03be4
                }
                v20 = asuint(mul_legacy(asfloat(s13), asfloat(v8))); // 03bf0
                v8 = asuint(mul_legacy(asfloat(s12), asfloat(v15))); // 03bf4
                v17 = asuint(mul_legacy(asfloat(s13), asfloat(v15))); // 03bf8
                v15 = asuint(mul_legacy(asfloat(s14), asfloat(v15))); // 03bfc
                m8 = (vcc != true); scc = m8; // 03c04
                v20 = asuint(fmad(asfloat(s12), asfloat(v7), asfloat(v20))); // 03c08
                v7 = 0xfffffffdu + v21; // 03c0c
                v20 = asuint(fmad(asfloat(s14), asfloat(v6), asfloat(v20))); // 03c10
                m0 = (0x00000001u < v7); // 03c14
                v7 = 0x3c4ccccdu; // 03c1c
                m2 = (asfloat(0x80000000u) > asfloat(v20)); // 03c24
                m0 = and(m0, m8); scc = m0; // 03c30
                v6 = select(m2, 0x3f800000u, 0x00000000u); // 03c34
                if (m0) { // 03c40
                    { uint2 w = cbv_at(e_1_120, 0x9cu); s2 = view_dword(w, 0u); } // 03c44
                    v7 = s2; // 03c50
                }
                { uint2 w = cbv_at(e_1_120, 0x1f0u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); s10 = view_dword(w, 2u); s11 = view_dword(w, 3u); s12 = view_dword(w, 4u); s13 = view_dword(w, 5u); s14 = view_dword(w, 6u); s15 = view_dword(w, 7u); s16 = view_dword(w, 8u); s17 = view_dword(w, 9u); s18 = view_dword(w, 10u); s19 = view_dword(w, 11u); s20 = view_dword(w, 12u); s21 = view_dword(w, 13u); s22 = view_dword(w, 14u); s23 = view_dword(w, 15u); } // 03c60
                v8 = asuint(fsub(asfloat(v13), asfloat(v8))); // 03c68
                v17 = asuint(fsub(asfloat(v11), asfloat(v17))); // 03c6c
                v15 = asuint(fsub(asfloat(v12), asfloat(v15))); // 03c70
                v23 = 0x40c00000u; // 03c74
                v23 = select(vcc, v23, 0x42000000u); // 03c7c
                { uint2 w = cbv_at(e_1_100, 0x168u); s52 = view_dword(w, 0u); s53 = view_dword(w, 1u); } // 03c88
                v18 = asuint(mul_legacy(asfloat(s11), asfloat(v8))); // 03c90
                v20 = asuint(mul_legacy(asfloat(s9), asfloat(v8))); // 03c94
                { uint2 w = cbv_at(e_1_100, 0x178u); s42 = view_dword(w, 0u); s43 = view_dword(w, 1u); } // 03c98
                v21 = asuint(mul_legacy(asfloat(s8), asfloat(v8))); // 03ca0
                { uint2 w = cbv_at(e_1_100, 0x188u); s8 = view_dword(w, 0u); s9 = view_dword(w, 1u); } // 03ca4
                v18 = asuint(fmad(asfloat(s15), asfloat(v17), asfloat(v18))); // 03cac
                v20 = asuint(fmad(asfloat(s13), asfloat(v17), asfloat(v20))); // 03cb0
                { uint2 w = cbv_at(e_1_100, 0x198u); s0 = view_dword(w, 0u); s1 = view_dword(w, 1u); } // 03cb4
                v21 = asuint(fmad(asfloat(s12), asfloat(v17), asfloat(v21))); // 03cbc
                v8 = asuint(mul_legacy(asfloat(s10), asfloat(v8))); // 03cc0
                v18 = asuint(fmad(asfloat(s19), asfloat(v15), asfloat(v18))); // 03cc4
                v20 = asuint(fmad(asfloat(s17), asfloat(v15), asfloat(v20))); // 03cc8
                v21 = asuint(fmad(asfloat(s16), asfloat(v15), asfloat(v21))); // 03ccc
                v8 = asuint(fmad(asfloat(s14), asfloat(v17), asfloat(v8))); // 03cd0
                v18 = asuint(fadd(asfloat(s23), asfloat(v18))); // 03cd4
                v24 = asuint(fsub(fneg(asfloat(s21)), asfloat(v20))); // 03cd8
                v20 = asuint(rcp_(asfloat(v23))); // 03ce0
                v21 = asuint(fadd(asfloat(s20), asfloat(v21))); // 03ce4
                v26 = asuint(mul_legacy(asfloat(s53), asfloat(v13))); // 03cec
                v13 = asuint(mul_legacy(asfloat(s52), asfloat(v13))); // 03cf0
                v28 = asuint(fmul(fadd(asfloat(v24), asfloat(v18)), 0.5f)); // 03cf4
                v27 = asuint(rcp_(asfloat(v18))); // 03cfc
                v18 = asuint(fmul(fadd(asfloat(v21), asfloat(v18)), 0.5f)); // 03d00
                v26 = asuint(fmad(asfloat(s43), asfloat(v11), asfloat(v26))); // 03d08
                v8 = asuint(fmad(asfloat(s18), asfloat(v15), asfloat(v8))); // 03d0c
                v13 = asuint(fmad(asfloat(s42), asfloat(v11), asfloat(v13))); // 03d10
                v26 = asuint(fmad(asfloat(s9), asfloat(v12), asfloat(v26))); // 03d14
                v8 = asuint(fadd(asfloat(s22), asfloat(v8))); // 03d18
                v13 = asuint(fmad(asfloat(s8), asfloat(v12), asfloat(v13))); // 03d1c
                v17 = asuint(fmad(asfloat(v28), asfloat(v27), fneg(asfloat(v5)))); // 03d20
                v15 = asuint(fmad(asfloat(v18), asfloat(v27), fneg(asfloat(v4)))); // 03d28
                v11 = asuint(fadd(asfloat(s1), asfloat(v26))); // 03d30
                v26 = asuint(mul_legacy(asfloat(v8), asfloat(v27))); // 03d34
                v13 = asuint(fadd(asfloat(s0), asfloat(v13))); // 03d38
                v25 = asuint(mul_legacy(asfloat(v17), asfloat(v20))); // 03d3c
                v23 = asuint(mul_legacy(asfloat(v15), asfloat(v20))); // 03d40
                v11 = asuint(rcp_(asfloat(v11))); // 03d44
                v15 = v16 >> (0x00000002u & 31u); // 03d48
                v8 = v16 >> (0x00000009u & 31u); // 03d4c
                v12 = asuint(mul_legacy(asfloat(s49), asfloat(v25))); // 03d50
                v17 = asuint(mul_legacy(asfloat(s48), asfloat(v23))); // 03d54
                v18 = asuint(mul_legacy(asfloat(v18), asfloat(v27))); // 03d58
                v15 = 0x00000001u & v15; // 03d5c
                v33 = 0x00000001u & v8; // 03d60
                v12 = asuint(mul_legacy(asfloat(v12), asfloat(v12))); // 03d64
                v8 = 0x3f800000u; // 03d68
                v21 = asuint(fmad(asfloat(v11), fneg(asfloat(v13)), asfloat(v26))); // 03d6c
                m0 = (0x00000001u == v15); // 03d78
                v24 = asuint(mul_legacy(asfloat(v13), asfloat(v11))); // 03d80
                v12 = asuint(fmad(asfloat(v17), asfloat(v17), asfloat(v12))); // 03d84
                v17 = select(m40, 0x40000000u, 0x3f800000u); // 03d88
                v21 = asuint(mul_legacy(asfloat(v21), asfloat(v20))); // 03d90
                v15 = 0xffffffffu; // 03d94
                v13 = select(m0, v22, v10); // 03d98
                v29 = asuint(rsq_(asfloat(v12))); // 03da0
                v12 = 0x3f933333u; // 03da4
                v30 = asuint(mul_legacy(asfloat(v23), asfloat(v17))); // 03dac
                v31 = asuint(mul_legacy(asfloat(v25), asfloat(v17))); // 03db0
                v32 = asuint(mul_legacy(asfloat(v21), asfloat(v17))); // 03db4
                v17 = asuint(mul_legacy(asfloat(v28), asfloat(v27))); // 03db8
                v11 = select(vcc, v12, 0x3fa00000u); // 03dbc
                v12 = select(m0, v19, v14); // 03dc4
                v24 = asuint(fmad(asfloat(v32), asfloat(v29), asfloat(v24))); // 03dd0
                v5 = asuint(fmad(asfloat(v31), asfloat(v29), asfloat(v5))); // 03dd4
                v4 = asuint(fmad(asfloat(v30), asfloat(v29), asfloat(v4))); // 03dd8
                { bool _p = (0x00000001u == v33); uint _d = asuint(fsub(asfloat(v26), asfloat(v24)));
                  uint _m = asuint(fsub(asfloat(v24), asfloat(_d)));
                  v22 = select(_p, _d, v22); v8 = select(_p, asuint(vmax(abs(asfloat(_d)), asfloat(_m))), v8); v15 = select(_p, 0x00000000u, v15); } // 03ddc..03df0
                v22 = asuint(fmad(asfloat(v23), asfloat(v9), asfloat(v4))); // 03e00
                v26 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v5))); // 03e08
                v27 = 0x00000020u & v16; // 03e10
                v19 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v24))); // 03e14
                { uint2 w = cbv_at(e_0_880, 0x218u); s0 = view_dword(w, 0u); } // 03e20
                s0 = s0 << (0x00000005u & 31u); scc = (s0 != 0u); // 03e3c
                heap1 = s0; // 03e40
                { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v26)), 0.0f); v22 = asuint(t.x); } // 03e54
                vcc = (0.0f > asfloat(v22)); // 03e64
                v26 = 0x7fffffffu & v22; // 03e68
                v22 = select(vcc, v10, v13); // 03e70
                if (0x00000000u == v27) { // 03e78 (12-step vs 4+8-step raymarch)
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v17 = asuint(fadd(asfloat(s39), 1.0f)); // 03e88
                        uint _t_v18 = select(vcc, v12, v14); // 03e90
                        uint _t_v27 = asuint(fsub(asfloat(_t_v17), asfloat(v26))); // 03e98
                        uint _t_v28 = asuint(fsub(asfloat(_t_v17), asfloat(v19))); // 03e9c
                        _t_v18 = asuint(mul_legacy(asfloat(_t_v18), asfloat(_t_v27))); // 03ea4
                        bool _hit = (asfloat(_t_v28) < asfloat(_t_v18)); bool _c_in = and(_hit, asfloat(v26) < asfloat(v19)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v22), 1.0f)), 0x3f800000u); // 03ebc
                        uint _e_v19 = asuint(fmad(asfloat(v8), asfloat(v20), asfloat(v19))); // 03ecc
                        uint _e_v17 = asuint(mul_legacy(asfloat(v8), asfloat(v20))); // 03ed0
                        uint _e_v18 = asuint(fsub(asfloat(_e_v19), asfloat(v26))); // 03ed4
                        _e_v19 = asuint(fsub(1.0f, asfloat(v22))); // 03ed8
                        bool _ec = (abs(asfloat(_e_v18)) < asfloat(_e_v17)); // 03edc
                        uint _e_res = select(_ec, _e_v19, 0x3f800000u); // 03ee4
                        v17 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v19 = asuint(fadd(asfloat(v5), asfloat(v25))); // 03ef0
                    v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 03ef4
                    v18 = asuint(fadd(asfloat(v4), asfloat(v23))); // 03ef8
                    v22 = asuint(mul_legacy(asfloat(v23), asfloat(v11))); // 03efc
                    v5 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v19))); // 03f0c
                    v4 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v18))); // 03f18
                    v23 = asuint(fadd(asfloat(v24), asfloat(v21))); // 03f24
                    v24 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 03f28
                    { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v4), asfloat(v5)), 0.0f); v5 = asuint(t.x); } // 03f2c
                    v4 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 03f34
                    v20 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v23))); // 03f3c
                    m0 = (0.0f > asfloat(v5)); // 03f48
                    v21 = 0x7fffffffu & v5; // 03f50
                    v5 = select(m0, v10, v13); // 03f58
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v26 = asuint(fadd(asfloat(s39), 1.0f)); // 03f68
                        uint _t_v27 = select(m0, v12, v14); // 03f70
                        uint _t_v28 = asuint(fsub(asfloat(_t_v26), asfloat(v21))); // 03f7c
                        uint _t_v29 = asuint(fsub(asfloat(_t_v26), asfloat(v20))); // 03f80
                        _t_v27 = asuint(mul_legacy(asfloat(_t_v27), asfloat(_t_v28))); // 03f88
                        bool _hit = (asfloat(_t_v29) < asfloat(_t_v27)); bool _c_in = and(_hit, asfloat(v21) < asfloat(v20)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v5), 1.0f)), 0x3f800000u); // 03fa0
                        uint _e_v20 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v20))); // 03fb0
                        uint _e_v26 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 03fb4
                        uint _e_v5 = asuint(fsub(1.0f, asfloat(v5))); // 03fb8
                        _e_v20 = asuint(fsub(asfloat(_e_v20), asfloat(v21))); // 03fbc
                        bool _ec = (abs(asfloat(_e_v20)) < asfloat(_e_v26)); // 03fc0
                        uint _e_res = select(_ec, _e_v5, 0x3f800000u); // 03fc8
                        v26 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v5 = asuint(fadd(asfloat(v18), asfloat(v22))); // 03fd4
                    v21 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 03fd8
                    v19 = asuint(fadd(asfloat(v19), asfloat(v25))); // 03fdc
                    v22 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 03fe0
                    v18 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v5))); // 03ff0
                    v20 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v19))); // 03ffc
                    { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v18), asfloat(v20)), 0.0f); v25 = asuint(t.x); } // 04008
                    v20 = asuint(fadd(asfloat(v23), asfloat(v24))); // 04014
                    v23 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 04018
                    v18 = asuint(mul_legacy(asfloat(v26), asfloat(v17))); // 0401c
                    v24 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 04020
                    v17 = asuint(fmad(asfloat(v23), asfloat(v9), asfloat(v20))); // 04028
                    m0 = (0.0f > asfloat(v25)); // 04034
                    v25 = 0x7fffffffu & v25; // 0403c
                    v4 = select(m0, v10, v13); // 04044
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v26 = asuint(fadd(asfloat(s39), 1.0f)); // 04054
                        uint _t_v27 = select(m0, v12, v14); // 0405c
                        uint _t_v28 = asuint(fsub(asfloat(_t_v26), asfloat(v25))); // 04068
                        _t_v26 = asuint(fsub(asfloat(_t_v26), asfloat(v17))); // 0406c
                        _t_v28 = asuint(mul_legacy(asfloat(_t_v27), asfloat(_t_v28))); // 04070
                        bool _hit = (asfloat(_t_v26) < asfloat(_t_v28)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v17)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v4), 1.0f)), 0x3f800000u); // 0408c
                        uint _e_v17 = asuint(fmad(asfloat(v8), asfloat(v24), asfloat(v17))); // 0409c
                        uint _e_v26 = asuint(mul_legacy(asfloat(v8), asfloat(v24))); // 040a0
                        uint _e_v4 = asuint(fsub(1.0f, asfloat(v4))); // 040a4
                        _e_v17 = asuint(fsub(asfloat(_e_v17), asfloat(v25))); // 040a8
                        bool _ec = (abs(asfloat(_e_v17)) < asfloat(_e_v26)); // 040ac
                        uint _e_res = select(_ec, _e_v4, 0x3f800000u); // 040b4
                        v27 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v25 = asuint(fadd(asfloat(v5), asfloat(v21))); // 040c0
                    v26 = asuint(fadd(asfloat(v19), asfloat(v22))); // 040c4
                    v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 040c8
                    v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 040cc
                    v4 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v25))); // 040e0
                    v5 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v26))); // 040e8
                    v17 = asuint(mul_legacy(asfloat(v23), asfloat(v11))); // 040f4
                    { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v4), asfloat(v5)), 0.0f); v19 = asuint(t.x); } // 040f8
                    v5 = asuint(fadd(asfloat(v20), asfloat(v23))); // 04100
                    v4 = asuint(mul_legacy(asfloat(v18), asfloat(v27))); // 04104
                    v18 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 04108
                    v24 = asuint(fmad(asfloat(v17), asfloat(v9), asfloat(v5))); // 04110
                    m0 = (0.0f > asfloat(v19)); // 0411c
                    v20 = 0x7fffffffu & v19; // 04124
                    v19 = select(m0, v10, v13); // 0412c
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v23 = asuint(fadd(asfloat(s39), 1.0f)); // 0413c
                        uint _t_v27 = select(m0, v12, v14); // 04144
                        uint _t_v28 = asuint(fsub(asfloat(_t_v23), asfloat(v20))); // 04150
                        uint _t_v29 = asuint(fsub(asfloat(_t_v23), asfloat(v24))); // 04154
                        _t_v27 = asuint(mul_legacy(asfloat(_t_v27), asfloat(_t_v28))); // 0415c
                        bool _hit = (asfloat(_t_v29) < asfloat(_t_v27)); bool _c_in = and(_hit, asfloat(v20) < asfloat(v24)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v19), 1.0f)), 0x3f800000u); // 04174
                        uint _e_v24 = asuint(fmad(asfloat(v8), asfloat(v18), asfloat(v24))); // 04184
                        uint _e_v23 = asuint(mul_legacy(asfloat(v8), asfloat(v18))); // 04188
                        uint _e_v19 = asuint(fsub(1.0f, asfloat(v19))); // 0418c
                        uint _e_v20 = asuint(fsub(asfloat(_e_v24), asfloat(v20))); // 04190
                        bool _ec = (abs(asfloat(_e_v20)) < asfloat(_e_v23)); // 04194
                        uint _e_res = select(_ec, _e_v19, 0x3f800000u); // 0419c
                        v23 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v19 = asuint(fadd(asfloat(v25), asfloat(v21))); // 041a8
                    v20 = asuint(fadd(asfloat(v26), asfloat(v22))); // 041ac
                    v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 041b0
                    v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 041b4
                    v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 041c8
                    v25 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v20))); // 041d0
                    v16 = 0x00000010u & v16; // 041dc
                    v5 = asuint(fadd(asfloat(v5), asfloat(v17))); // 041e0
                    v4 = asuint(mul_legacy(asfloat(v4), asfloat(v23))); // 041e4
                    { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v24), asfloat(v25)), 0.0f); v25 = asuint(t.x); } // 041e8
                    m0 = (0x00000000u == v16); // 041f4
                    v16 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 041fc
                    v17 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 04200
                    m2 = (0.0f > asfloat(v25)); // 04208
                    v25 = 0x7fffffffu & v25; // 04210
                    m16 = or(m0, m2); scc = m16; // 04218
                    v24 = select(m16, 0x3f800000u, 0x00000000u); // 0421c
                    v26 = asuint(mul_legacy(asfloat(v24), asfloat(v13))); // 04228
                    v24 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 0422c
                    v18 = select(m2, v10, v26); // 04234
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v23 = asuint(fadd(asfloat(s39), 1.0f)); // 04244
                        uint _t_v26 = select(m2, v12, v14); // 0424c
                        uint _t_v27 = asuint(fsub(asfloat(_t_v23), asfloat(v25))); // 04258
                        uint _t_v28 = asuint(fsub(asfloat(_t_v23), asfloat(v24))); // 0425c
                        _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 04264
                        bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v24)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(v18), asfloat(_sgn), 1.0f)), 0x3f800000u); // 0427c
                        uint _e_v24 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v24))); // 0428c
                        uint _e_v23 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 04290
                        uint _e_v18 = asuint(fsub(1.0f, asfloat(v18))); // 04294
                        _e_v24 = asuint(fsub(asfloat(_e_v24), asfloat(v25))); // 04298
                        bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v23)); // 0429c
                        uint _e_res = select(_ec, _e_v18, 0x3f800000u); // 042a4
                        v23 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v18 = asuint(fadd(asfloat(v19), asfloat(v21))); // 042b0
                    v19 = asuint(fadd(asfloat(v20), asfloat(v22))); // 042b4
                    v20 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 042b8
                    v21 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 042bc
                    v22 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 042d0
                    v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 042d8
                    v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 042e4
                    v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 042e8
                    v4 = asuint(mul_legacy(asfloat(v4), asfloat(v23))); // 042ec
                    { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v24)), 0.0f); v22 = asuint(t.x); } // 042f0
                    v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 042fc
                    v25 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 04300
                    m2 = (0.0f > asfloat(v22)); // 0430c
                    m16 = or(m0, m2); scc = m16; // 04314
                    v24 = select(m16, 0x3f800000u, 0x00000000u); // 04318
                    v26 = asuint(mul_legacy(asfloat(v24), asfloat(v13))); // 04324
                    v24 = 0x7fffffffu & v22; // 04328
                    v23 = select(m2, v10, v26); // 04330
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v22 = asuint(fadd(asfloat(s39), 1.0f)); // 04340
                        uint _t_v26 = select(m2, v12, v14); // 04348
                        uint _t_v27 = asuint(fsub(asfloat(_t_v22), asfloat(v24))); // 04354
                        uint _t_v28 = asuint(fsub(asfloat(_t_v22), asfloat(v25))); // 04358
                        _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 04360
                        bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v24) < asfloat(v25)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 04378
                        uint _e_v25 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v25))); // 04388
                        uint _e_v22 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 0438c
                        uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 04390
                        uint _e_v24 = asuint(fsub(asfloat(_e_v25), asfloat(v24))); // 04394
                        bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v22)); // 04398
                        uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 043a0
                        v22 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 043ac
                    v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 043b0
                    v20 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 043b4
                    v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 043b8
                    v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 043cc
                    v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 043d4
                    v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 043e0
                    v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 043e4
                    v4 = asuint(mul_legacy(asfloat(v4), asfloat(v22))); // 043e8
                    { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 043ec
                    v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 043f8
                    m2 = (0.0f > asfloat(v23)); // 04400
                    v25 = 0x7fffffffu & v23; // 04408
                    m16 = or(m0, m2); scc = m16; // 04410
                    v24 = select(m16, 0x3f800000u, 0x00000000u); // 04414
                    v26 = asuint(mul_legacy(asfloat(v24), asfloat(v13))); // 04420
                    v24 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 04424
                    v23 = select(m2, v10, v26); // 0442c
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v22 = asuint(fadd(asfloat(s39), 1.0f)); // 0443c
                        uint _t_v26 = select(m2, v12, v14); // 04444
                        uint _t_v27 = asuint(fsub(asfloat(_t_v22), asfloat(v25))); // 04450
                        uint _t_v28 = asuint(fsub(asfloat(_t_v22), asfloat(v24))); // 04454
                        _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 0445c
                        bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v24)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 04474
                        uint _e_v24 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v24))); // 04484
                        uint _e_v22 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 04488
                        uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 0448c
                        _e_v24 = asuint(fsub(asfloat(_e_v24), asfloat(v25))); // 04490
                        bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v22)); // 04494
                        uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 0449c
                        v22 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 044a8
                    v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 044ac
                    v20 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 044b0
                    v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 044b4
                    v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 044c8
                    v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 044d0
                    v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 044dc
                    v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 044e0
                    v4 = asuint(mul_legacy(asfloat(v4), asfloat(v22))); // 044e4
                    { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 044e8
                    v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 044f4
                    v25 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 044f8
                    m2 = (0.0f > asfloat(v23)); // 04504
                    m16 = or(m0, m2); scc = m16; // 0450c
                    v24 = select(m16, 0x3f800000u, 0x00000000u); // 04510
                    v26 = asuint(mul_legacy(asfloat(v24), asfloat(v13))); // 0451c
                    v24 = 0x7fffffffu & v23; // 04520
                    v23 = select(m2, v10, v26); // 04528
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v22 = asuint(fadd(asfloat(s39), 1.0f)); // 04538
                        uint _t_v26 = select(m2, v12, v14); // 04540
                        uint _t_v27 = asuint(fsub(asfloat(_t_v22), asfloat(v24))); // 0454c
                        uint _t_v28 = asuint(fsub(asfloat(_t_v22), asfloat(v25))); // 04550
                        _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 04558
                        bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v24) < asfloat(v25)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 04570
                        uint _e_v25 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v25))); // 04580
                        uint _e_v22 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 04584
                        uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 04588
                        uint _e_v24 = asuint(fsub(asfloat(_e_v25), asfloat(v24))); // 0458c
                        bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v22)); // 04590
                        uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 04598
                        v22 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 045a4
                    v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 045a8
                    v20 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 045ac
                    v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 045b0
                    v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v18))); // 045c4
                    v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 045cc
                    v5 = asuint(fadd(asfloat(v5), asfloat(v16))); // 045d8
                    v16 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 045dc
                    v4 = asuint(mul_legacy(asfloat(v4), asfloat(v22))); // 045e0
                    { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v24 = asuint(t.x); } // 045e4
                    v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 045f0
                    m2 = (0.0f > asfloat(v24)); // 045f8
                    v25 = 0x7fffffffu & v24; // 04600
                    m16 = or(m0, m2); scc = m16; // 04608
                    v23 = select(m16, 0x3f800000u, 0x00000000u); // 0460c
                    v26 = asuint(mul_legacy(asfloat(v23), asfloat(v13))); // 04618
                    v23 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v5))); // 0461c
                    v22 = select(m2, v10, v26); // 04624
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v24 = asuint(fadd(asfloat(s39), 1.0f)); // 04634
                        uint _t_v26 = select(m2, v12, v14); // 0463c
                        uint _t_v27 = asuint(fsub(asfloat(_t_v24), asfloat(v25))); // 04648
                        uint _t_v28 = asuint(fsub(asfloat(_t_v24), asfloat(v23))); // 0464c
                        _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 04654
                        bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v23)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(v22), asfloat(_sgn), 1.0f)), 0x3f800000u); // 0466c
                        uint _e_v23 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v23))); // 0467c
                        uint _e_v24 = asuint(mul_legacy(asfloat(v8), asfloat(v17))); // 04680
                        uint _e_v22 = asuint(fsub(1.0f, asfloat(v22))); // 04684
                        _e_v23 = asuint(fsub(asfloat(_e_v23), asfloat(v25))); // 04688
                        bool _ec = (abs(asfloat(_e_v23)) < asfloat(_e_v24)); // 0468c
                        uint _e_res = select(_ec, _e_v22, 0x3f800000u); // 04694
                        v24 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 046a0
                    v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 046a4
                    v18 = asuint(fadd(asfloat(v18), asfloat(v20))); // 046a8
                    v22 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 046ac
                    v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v19))); // 046bc
                    v20 = asuint(fmad(asfloat(v22), asfloat(v9), asfloat(v18))); // 046c8
                    v4 = asuint(mul_legacy(asfloat(v4), asfloat(v24))); // 046d4
                    v24 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 046d8
                    { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v20), asfloat(v23)), 0.0f); v25 = asuint(t.x); } // 046dc
                    v20 = asuint(fadd(asfloat(v5), asfloat(v16))); // 046e8
                    v23 = asuint(mul_legacy(asfloat(v16), asfloat(v11))); // 046ec
                    v16 = asuint(fmad(asfloat(v23), asfloat(v9), asfloat(v20))); // 046f0
                    m2 = (0.0f > asfloat(v25)); // 046fc
                    v17 = 0x7fffffffu & v25; // 04704
                    m16 = or(m0, m2); scc = m16; // 0470c
                    v26 = select(m16, 0x3f800000u, 0x00000000u); // 04710
                    v5 = asuint(mul_legacy(asfloat(v26), asfloat(v13))); // 0471c
                    v5 = select(m2, v10, v5); // 04720
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v25 = asuint(fadd(asfloat(s39), 1.0f)); // 04730
                        uint _t_v26 = select(m2, v12, v14); // 04738
                        uint _t_v27 = asuint(fsub(asfloat(_t_v25), asfloat(v17))); // 04744
                        uint _t_v28 = asuint(fsub(asfloat(_t_v25), asfloat(v16))); // 04748
                        _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 04750
                        bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v17) < asfloat(v16)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(v5), asfloat(_sgn), 1.0f)), 0x3f800000u); // 04768
                        uint _e_v16 = asuint(fmad(asfloat(v8), asfloat(v24), asfloat(v16))); // 04778
                        uint _e_v25 = asuint(mul_legacy(asfloat(v8), asfloat(v24))); // 0477c
                        uint _e_v5 = asuint(fsub(1.0f, asfloat(v5))); // 04780
                        _e_v16 = asuint(fsub(asfloat(_e_v16), asfloat(v17))); // 04784
                        bool _ec = (abs(asfloat(_e_v16)) < asfloat(_e_v25)); // 04788
                        uint _e_res = select(_ec, _e_v5, 0x3f800000u); // 04790
                        v25 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v16 = asuint(fadd(asfloat(v18), asfloat(v22))); // 0479c
                    v5 = asuint(fadd(asfloat(v19), asfloat(v21))); // 047a0
                    v18 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 047a4
                    v17 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 047a8
                    v21 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(v16))); // 047bc
                    v22 = asuint(fmad(asfloat(v17), asfloat(v9), asfloat(v5))); // 047c4
                    v20 = asuint(fadd(asfloat(v20), asfloat(v23))); // 047d0
                    { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v21), asfloat(v22)), 0.0f); v22 = asuint(t.x); } // 047d4
                    v21 = asuint(mul_legacy(asfloat(v23), asfloat(v11))); // 047dc
                    m2 = (0.0f > asfloat(v22)); // 047e4
                    v23 = 0x7fffffffu & v22; // 047ec
                    m16 = or(m0, m2); scc = m16; // 047f4
                    v19 = select(m16, 0x3f800000u, 0x00000000u); // 047f8
                    v26 = asuint(mul_legacy(asfloat(v19), asfloat(v13))); // 04804
                    v19 = asuint(mul_legacy(asfloat(v4), asfloat(v25))); // 04808
                    v4 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 0480c
                    v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v20))); // 04810
                    v22 = select(m2, v10, v26); // 04818
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v25 = asuint(fadd(asfloat(s39), 1.0f)); // 04828
                        uint _t_v26 = select(m2, v12, v14); // 04830
                        uint _t_v27 = asuint(fsub(asfloat(_t_v25), asfloat(v23))); // 0483c
                        uint _t_v28 = asuint(fsub(asfloat(_t_v25), asfloat(v24))); // 04840
                        _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 04848
                        bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v23) < asfloat(v24)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(v22), asfloat(_sgn), 1.0f)), 0x3f800000u); // 04860
                        uint _e_v24 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v24))); // 04870
                        uint _e_v25 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 04874
                        uint _e_v22 = asuint(fsub(1.0f, asfloat(v22))); // 04878
                        uint _e_v23 = asuint(fsub(asfloat(_e_v24), asfloat(v23))); // 0487c
                        bool _ec = (abs(asfloat(_e_v23)) < asfloat(_e_v25)); // 04880
                        uint _e_res = select(_ec, _e_v22, 0x3f800000u); // 04888
                        v25 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v23 = asuint(mul_legacy(asfloat(v11), asfloat(v9))); // 04894
                    v17 = asuint(fmad(asfloat(v23), asfloat(v17), asfloat(v17))); // 048ac
                    v18 = asuint(fmad(asfloat(v23), asfloat(v18), asfloat(v18))); // 048b0
                    v21 = asuint(fmad(asfloat(v23), asfloat(v21), asfloat(v21))); // 048b4
                    v19 = asuint(mul_legacy(asfloat(v19), asfloat(v25))); // 048b8
                    v17 = asuint(fadd(asfloat(v17), asfloat(v5))); // 048bc
                    v16 = asuint(fadd(asfloat(v18), asfloat(v16))); // 048c0
                    v5 = asuint(fadd(asfloat(v21), asfloat(v20))); // 048c4
                    { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v16), asfloat(v17)), 0.0f); v9 = asuint(t.x); } // 048c8
                    m2 = (0.0f > asfloat(v9)); // 048dc
                    v16 = 0x7fffffffu & v9; // 048e4
                    m0 = or(m0, m2); scc = m0; // 048ec
                    v23 = select(m0, 0x3f800000u, 0x00000000u); // 048f0
                    v9 = asuint(mul_legacy(asfloat(v23), asfloat(v13))); // 048f8
                    v9 = select(m2, v10, v9); // 048fc
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v15 = asuint(fadd(asfloat(s39), 1.0f)); // 0490c
                        uint _t_v10 = select(m2, v12, v14); // 04914
                        uint _t_v12 = asuint(fsub(asfloat(_t_v15), asfloat(v16))); // 04924
                        uint _t_v13 = asuint(fsub(asfloat(_t_v15), asfloat(v5))); // 04928
                        _t_v10 = asuint(mul_legacy(asfloat(_t_v10), asfloat(_t_v12))); // 0492c
                        bool _hit = (asfloat(_t_v13) < asfloat(_t_v10)); bool _c_in = and(_hit, asfloat(v16) < asfloat(v5)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(v9), asfloat(_sgn), 1.0f)), 0x3f800000u); // 04944
                        uint _e_v11 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 04954
                        uint _e_v5 = asuint(fmad(asfloat(v8), asfloat(_e_v11), asfloat(v5))); // 04958
                        uint _e_v4 = asuint(mul_legacy(asfloat(v8), asfloat(_e_v11))); // 0495c
                        uint _e_v8 = asuint(fsub(1.0f, asfloat(v9))); // 04960
                        _e_v5 = asuint(fsub(asfloat(_e_v5), asfloat(v16))); // 04964
                        bool _ec = (abs(asfloat(_e_v5)) < asfloat(_e_v4)); // 04968
                        uint _e_res = select(_ec, _e_v8, 0x3f800000u); // 04970
                        v4 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v4 = asuint(mul_legacy(asfloat(v19), asfloat(v4))); // 0497c
                    do_half2_blend = true;
                } else {
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v16 = asuint(fadd(asfloat(s39), 1.0f)); // 04994
                        uint _t_v27 = select(vcc, v12, v14); // 0499c
                        uint _t_v28 = asuint(fsub(asfloat(_t_v16), asfloat(v26))); // 049a4
                        uint _t_v29 = asuint(fsub(asfloat(_t_v16), asfloat(v19))); // 049a8
                        _t_v27 = asuint(mul_legacy(asfloat(_t_v27), asfloat(_t_v28))); // 049b0
                        bool _hit = (asfloat(_t_v29) < asfloat(_t_v27)); bool _c_in = and(_hit, asfloat(v26) < asfloat(v19)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v22), 1.0f)), 0x3f800000u); // 049c4
                        uint _e_v19 = asuint(fmad(asfloat(v8), asfloat(v20), asfloat(v19))); // 049d4
                        uint _e_v16 = asuint(mul_legacy(asfloat(v8), asfloat(v20))); // 049d8
                        uint _e_v22 = asuint(fsub(1.0f, asfloat(v22))); // 049dc
                        _e_v19 = asuint(fsub(asfloat(_e_v19), asfloat(v26))); // 049e0
                        bool _ec = (abs(asfloat(_e_v19)) < asfloat(_e_v16)); // 049e4
                        uint _e_res = select(_ec, _e_v22, 0x3f800000u); // 049ec
                        v16 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v22 = asuint(fadd(asfloat(v5), asfloat(v25))); // 049f4
                    v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 049f8
                    v19 = asuint(fadd(asfloat(v4), asfloat(v23))); // 049fc
                    v26 = asuint(mul_legacy(asfloat(v23), asfloat(v11))); // 04a00
                    v5 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v22))); // 04a10
                    v4 = asuint(fmad(asfloat(v26), asfloat(v9), asfloat(v19))); // 04a1c
                    v23 = asuint(fadd(asfloat(v24), asfloat(v21))); // 04a28
                    v21 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 04a2c
                    { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v4), asfloat(v5)), 0.0f); v5 = asuint(t.x); } // 04a30
                    v4 = asuint(mul_legacy(asfloat(v20), asfloat(v11))); // 04a38
                    v24 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v23))); // 04a40
                    vcc = (0.0f > asfloat(v5)); // 04a4c
                    v20 = 0x7fffffffu & v5; // 04a50
                    v5 = select(vcc, v10, v13); // 04a58
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v27 = asuint(fadd(asfloat(s39), 1.0f)); // 04a64
                        uint _t_v28 = select(vcc, v12, v14); // 04a6c
                        uint _t_v29 = asuint(fsub(asfloat(_t_v27), asfloat(v20))); // 04a74
                        uint _t_v30 = asuint(fsub(asfloat(_t_v27), asfloat(v24))); // 04a78
                        _t_v28 = asuint(mul_legacy(asfloat(_t_v28), asfloat(_t_v29))); // 04a80
                        bool _hit = (asfloat(_t_v30) < asfloat(_t_v28)); bool _c_in = and(_hit, asfloat(v20) < asfloat(v24)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v5), 1.0f)), 0x3f800000u); // 04a94
                        uint _e_v24 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v24))); // 04aa4
                        uint _e_v27 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 04aa8
                        uint _e_v5 = asuint(fsub(1.0f, asfloat(v5))); // 04aac
                        uint _e_v20 = asuint(fsub(asfloat(_e_v24), asfloat(v20))); // 04ab0
                        bool _ec = (abs(asfloat(_e_v20)) < asfloat(_e_v27)); // 04ab4
                        uint _e_res = select(_ec, _e_v5, 0x3f800000u); // 04abc
                        v27 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v5 = asuint(fadd(asfloat(v19), asfloat(v26))); // 04ac4
                    v24 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 04ac8
                    v19 = asuint(fadd(asfloat(v22), asfloat(v25))); // 04acc
                    v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 04ad0
                    v20 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v5))); // 04ae0
                    v22 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v19))); // 04aec
                    v26 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 04af8
                    v4 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 04afc
                    { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v20), asfloat(v22)), 0.0f); v28 = asuint(t.x); } // 04b00
                    v20 = asuint(fadd(asfloat(v23), asfloat(v21))); // 04b0c
                    v21 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 04b10
                    v22 = asuint(fmad(asfloat(v26), asfloat(v9), asfloat(v20))); // 04b18
                    vcc = (0.0f > asfloat(v28)); // 04b24
                    v23 = 0x7fffffffu & v28; // 04b28
                    v16 = select(vcc, v10, v13); // 04b30
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v27 = asuint(fadd(asfloat(s39), 1.0f)); // 04b3c
                        uint _t_v28 = select(vcc, v12, v14); // 04b44
                        uint _t_v29 = asuint(fsub(asfloat(_t_v27), asfloat(v23))); // 04b4c
                        uint _t_v30 = asuint(fsub(asfloat(_t_v27), asfloat(v22))); // 04b50
                        _t_v28 = asuint(mul_legacy(asfloat(_t_v28), asfloat(_t_v29))); // 04b58
                        bool _hit = (asfloat(_t_v30) < asfloat(_t_v28)); bool _c_in = and(_hit, asfloat(v23) < asfloat(v22)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v16), 1.0f)), 0x3f800000u); // 04b6c
                        uint _e_v22 = asuint(fmad(asfloat(v8), asfloat(v4), asfloat(v22))); // 04b7c
                        uint _e_v27 = asuint(mul_legacy(asfloat(v8), asfloat(v4))); // 04b80
                        uint _e_v16 = asuint(fsub(1.0f, asfloat(v16))); // 04b84
                        _e_v22 = asuint(fsub(asfloat(_e_v22), asfloat(v23))); // 04b88
                        bool _ec = (abs(asfloat(_e_v22)) < asfloat(_e_v27)); // 04b8c
                        uint _e_res = select(_ec, _e_v16, 0x3f800000u); // 04b94
                        v27 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v22 = asuint(fadd(asfloat(v5), asfloat(v24))); // 04b9c
                    v23 = asuint(fadd(asfloat(v19), asfloat(v25))); // 04ba0
                    v5 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 04ba4
                    v16 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 04ba8
                    v19 = asuint(fmad(asfloat(v5), asfloat(v9), asfloat(v22))); // 04bbc
                    v24 = asuint(fmad(asfloat(v16), asfloat(v9), asfloat(v23))); // 04bc4
                    { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v19), asfloat(v24)), 0.0f); v25 = asuint(t.x); } // 04bd0
                    v19 = asuint(fadd(asfloat(v20), asfloat(v26))); // 04bdc
                    v20 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 04be0
                    v24 = asuint(mul_legacy(asfloat(v21), asfloat(v27))); // 04be4
                    v21 = asuint(mul_legacy(asfloat(v4), asfloat(v11))); // 04be8
                    v4 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v19))); // 04bf0
                    vcc = (0.0f > asfloat(v25)); // 04bfc
                    v26 = 0x7fffffffu & v25; // 04c00
                    v25 = select(vcc, v10, v13); // 04c08
                    { // branchless raymarch step (v15 == 0xffffffffu)
                        uint _t_v27 = asuint(fadd(asfloat(s39), 1.0f)); // 04c14
                        uint _t_v28 = select(vcc, v12, v14); // 04c1c
                        uint _t_v29 = asuint(fsub(asfloat(_t_v27), asfloat(v26))); // 04c24
                        uint _t_v30 = asuint(fsub(asfloat(_t_v27), asfloat(v4))); // 04c28
                        _t_v28 = asuint(mul_legacy(asfloat(_t_v28), asfloat(_t_v29))); // 04c30
                        bool _hit = (asfloat(_t_v30) < asfloat(_t_v28)); bool _c_in = and(_hit, asfloat(v26) < asfloat(v4)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                        uint _t_res = select(_hit, asuint(fmad(asfloat(_sgn), asfloat(v25), 1.0f)), 0x3f800000u); // 04c44
                        uint _e_v4 = asuint(fmad(asfloat(v8), asfloat(v21), asfloat(v4))); // 04c54
                        uint _e_v27 = asuint(mul_legacy(asfloat(v8), asfloat(v21))); // 04c58
                        uint _e_v25 = asuint(fsub(1.0f, asfloat(v25))); // 04c5c
                        _e_v4 = asuint(fsub(asfloat(_e_v4), asfloat(v26))); // 04c60
                        bool _ec = (abs(asfloat(_e_v4)) < asfloat(_e_v27)); // 04c64
                        uint _e_res = select(_ec, _e_v25, 0x3f800000u); // 04c6c
                        v27 = select(0xffffffffu == v15, _t_res, _e_res);
                    }
                    v22 = asuint(fadd(asfloat(v22), asfloat(v5))); // 04c74
                    v23 = asuint(fadd(asfloat(v23), asfloat(v16))); // 04c78
                    v18 = asuint(fsub(asfloat(v18), asfloat(v22))); // 04c8c
                    v17 = asuint(fsub(asfloat(v17), asfloat(v23))); // 04c90
                    v4 = asuint(mul_legacy(asfloat(v24), asfloat(v27))); // 04c98
                    v18 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(v22))); // 04c9c
                    v17 = asuint(fmad(asfloat(v17), asfloat(v9), asfloat(v23))); // 04ca4
                    { float4 t = tex(e_0_540).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v18), asfloat(v17)), 0.0f); v17 = asuint(t.x); } // 04cac
                    vcc = (0.0f > asfloat(v17)); // 04cbc
                    do_half2_ray2 = true;
                }
            }
        }
    }

    // ---- 0x4cc0: console wave s_bcnt1(vcc) across 64-lane wave via top-level wave_flags ----
    if (and(do_half2_ray2, vcc)) wave_flags[4u + (gi >> 6u)] = 1u; // 04cc0
    GroupMemoryBarrierWithGroupSync();
    if (do_half2_ray2) {
        scc = wave_flags[4u + (gi >> 6u)] != 0u; // 04cc4
        if (scc) {
            v24 = asuint(fmul(asfloat(v11), asfloat(v16))); // 04cc8
            v25 = asuint(fmul(asfloat(v11), asfloat(v5))); // 04ccc
            v18 = asuint(fadd(asfloat(v19), asfloat(v20))); // 04cd0
            v19 = asuint(fmul(asfloat(v11), asfloat(v20))); // 04cd4
            v17 = asuint(fmad(asfloat(v24), asfloat(v9), asfloat(v23))); // 04cd8
            v16 = asuint(fmad(asfloat(v25), asfloat(v9), asfloat(v22))); // 04ce0
            v20 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 04ce8
            { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v16), asfloat(v17)), 0.0f); v16 = asuint(t.x); } // 04cf0
            vcc = (0.0f > asfloat(v16)); // 04d04
            v17 = 0x7fffffffu & v16; // 04d08
            v5 = select(vcc, 0x3f800000u, 0x00000000u); // 04d10
            v26 = asuint(mul_legacy(asfloat(v5), asfloat(v13))); // 04d18
            v5 = asuint(fmul(asfloat(v11), asfloat(v21))); // 04d1c
            v16 = select(vcc, v10, v26); // 04d20
            { // branchless raymarch step (v15 == 0xffffffffu)
                uint _t_v21 = asuint(fadd(asfloat(s39), 1.0f)); // 04d2c
                uint _t_v26 = select(vcc, v12, v14); // 04d34
                uint _t_v27 = asuint(fsub(asfloat(_t_v21), asfloat(v17))); // 04d3c
                _t_v21 = asuint(fsub(asfloat(_t_v21), asfloat(v20))); // 04d40
                _t_v27 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 04d44
                bool _hit = (asfloat(_t_v21) < asfloat(_t_v27)); bool _c_in = and(_hit, asfloat(v17) < asfloat(v20)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v16), asfloat(_sgn), 1.0f)), 0x3f800000u); // 04d5c
                uint _e_v20 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v20))); // 04d6c
                uint _e_v21 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 04d70
                uint _e_v16 = asuint(fsub(1.0f, asfloat(v16))); // 04d74
                _e_v20 = asuint(fsub(asfloat(_e_v20), asfloat(v17))); // 04d78
                bool _ec = (abs(asfloat(_e_v20)) < asfloat(_e_v21)); // 04d7c
                uint _e_res = select(_ec, _e_v16, 0x3f800000u); // 04d84
                v26 = select(0xffffffffu == v15, _t_res, _e_res);
            }
            v16 = asuint(fadd(asfloat(v22), asfloat(v25))); // 04d8c
            v21 = asuint(fmul(asfloat(v11), asfloat(v25))); // 04d90
            v17 = asuint(fadd(asfloat(v23), asfloat(v24))); // 04d94
            v20 = asuint(fmul(asfloat(v11), asfloat(v24))); // 04d98
            v22 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 04da8
            v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 04db4
            v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 04dc0
            v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 04dc4
            v4 = asuint(mul_legacy(asfloat(v26), asfloat(v4))); // 04dc8
            { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v23)), 0.0f); v22 = asuint(t.x); } // 04dcc
            v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 04dd8
            v24 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 04de0
            vcc = (0.0f > asfloat(v22)); // 04dec
            v25 = 0x7fffffffu & v22; // 04df0
            v23 = select(vcc, 0x3f800000u, 0x00000000u); // 04df8
            v23 = asuint(mul_legacy(asfloat(v23), asfloat(v13))); // 04e00
            v23 = select(vcc, v10, v23); // 04e04
            { // branchless raymarch step (v15 == 0xffffffffu)
                uint _t_v22 = asuint(fadd(asfloat(s39), 1.0f)); // 04e10
                uint _t_v26 = select(vcc, v12, v14); // 04e18
                uint _t_v27 = asuint(fsub(asfloat(_t_v22), asfloat(v25))); // 04e20
                uint _t_v28 = asuint(fsub(asfloat(_t_v22), asfloat(v24))); // 04e24
                _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 04e2c
                bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v24)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 04e40
                uint _e_v24 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v24))); // 04e50
                uint _e_v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 04e54
                uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 04e58
                _e_v24 = asuint(fsub(asfloat(_e_v24), asfloat(v25))); // 04e5c
                bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v22)); // 04e60
                uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 04e68
                v22 = select(0xffffffffu == v15, _t_res, _e_res);
            }
            v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 04e70
            v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 04e74
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 04e78
            v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 04e7c
            v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 04e90
            v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 04e98
            v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 04ea4
            v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 04ea8
            v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 04eac
            { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 04eb0
            v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 04ebc
            v25 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 04ec4
            vcc = (0.0f > asfloat(v23)); // 04ed0
            v24 = select(vcc, 0x3f800000u, 0x00000000u); // 04ed4
            v26 = asuint(mul_legacy(asfloat(v24), asfloat(v13))); // 04edc
            v24 = 0x7fffffffu & v23; // 04ee0
            v23 = select(vcc, v10, v26); // 04ee8
            { // branchless raymarch step (v15 == 0xffffffffu)
                uint _t_v22 = asuint(fadd(asfloat(s39), 1.0f)); // 04ef4
                uint _t_v26 = select(vcc, v12, v14); // 04efc
                uint _t_v27 = asuint(fsub(asfloat(_t_v22), asfloat(v24))); // 04f04
                uint _t_v28 = asuint(fsub(asfloat(_t_v22), asfloat(v25))); // 04f08
                _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 04f10
                bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v24) < asfloat(v25)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 04f24
                uint _e_v25 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v25))); // 04f34
                uint _e_v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 04f38
                uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 04f3c
                uint _e_v24 = asuint(fsub(asfloat(_e_v25), asfloat(v24))); // 04f40
                bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v22)); // 04f44
                uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 04f4c
                v22 = select(0xffffffffu == v15, _t_res, _e_res);
            }
            v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 04f54
            v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 04f58
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 04f5c
            v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 04f60
            v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 04f74
            v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 04f7c
            v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 04f88
            v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 04f8c
            v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 04f90
            { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 04f94
            v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 04fa0
            vcc = (0.0f > asfloat(v23)); // 04fac
            v25 = 0x7fffffffu & v23; // 04fb0
            v24 = select(vcc, 0x3f800000u, 0x00000000u); // 04fb8
            v26 = asuint(mul_legacy(asfloat(v24), asfloat(v13))); // 04fc0
            v24 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 04fc4
            v23 = select(vcc, v10, v26); // 04fcc
            { // branchless raymarch step (v15 == 0xffffffffu)
                uint _t_v22 = asuint(fadd(asfloat(s39), 1.0f)); // 04fd8
                uint _t_v26 = select(vcc, v12, v14); // 04fe0
                uint _t_v27 = asuint(fsub(asfloat(_t_v22), asfloat(v25))); // 04fe8
                uint _t_v28 = asuint(fsub(asfloat(_t_v22), asfloat(v24))); // 04fec
                _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 04ff4
                bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v24)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 05008
                uint _e_v24 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v24))); // 05018
                uint _e_v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 0501c
                uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 05020
                _e_v24 = asuint(fsub(asfloat(_e_v24), asfloat(v25))); // 05024
                bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v22)); // 05028
                uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 05030
                v22 = select(0xffffffffu == v15, _t_res, _e_res);
            }
            v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 05038
            v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 0503c
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 05040
            v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 05044
            v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 05058
            v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 05060
            v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 0506c
            v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 05070
            v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 05074
            { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v24 = asuint(t.x); } // 05078
            v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 05084
            vcc = (0.0f > asfloat(v24)); // 05090
            v25 = 0x7fffffffu & v24; // 05094
            v23 = select(vcc, 0x3f800000u, 0x00000000u); // 0509c
            v26 = asuint(mul_legacy(asfloat(v23), asfloat(v13))); // 050a4
            v23 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 050a8
            v24 = select(vcc, v10, v26); // 050b0
            { // branchless raymarch step (v15 == 0xffffffffu)
                uint _t_v22 = asuint(fadd(asfloat(s39), 1.0f)); // 050bc
                uint _t_v26 = select(vcc, v12, v14); // 050c4
                uint _t_v27 = asuint(fsub(asfloat(_t_v22), asfloat(v25))); // 050cc
                uint _t_v28 = asuint(fsub(asfloat(_t_v22), asfloat(v23))); // 050d0
                _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 050d8
                bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v23)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v24), asfloat(_sgn), 1.0f)), 0x3f800000u); // 050ec
                uint _e_v23 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v23))); // 050fc
                uint _e_v22 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 05100
                uint _e_v24 = asuint(fsub(1.0f, asfloat(v24))); // 05104
                _e_v23 = asuint(fsub(asfloat(_e_v23), asfloat(v25))); // 05108
                bool _ec = (abs(asfloat(_e_v23)) < asfloat(_e_v22)); // 0510c
                uint _e_res = select(_ec, _e_v24, 0x3f800000u); // 05114
                v22 = select(0xffffffffu == v15, _t_res, _e_res);
            }
            v16 = asuint(fadd(asfloat(v16), asfloat(v21))); // 0511c
            v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 05120
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 05124
            v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 05128
            v23 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v16))); // 0513c
            v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 05144
            v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 05150
            v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 05154
            v4 = asuint(mul_legacy(asfloat(v22), asfloat(v4))); // 05158
            { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v23), asfloat(v24)), 0.0f); v23 = asuint(t.x); } // 0515c
            v5 = asuint(fmul(asfloat(v11), asfloat(v5))); // 05168
            v25 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 05170
            vcc = (0.0f > asfloat(v23)); // 0517c
            v24 = select(vcc, 0x3f800000u, 0x00000000u); // 05180
            v26 = asuint(mul_legacy(asfloat(v24), asfloat(v13))); // 05188
            v24 = 0x7fffffffu & v23; // 0518c
            v22 = select(vcc, v10, v26); // 05194
            { // branchless raymarch step (v15 == 0xffffffffu)
                uint _t_v23 = asuint(fadd(asfloat(s39), 1.0f)); // 051a0
                uint _t_v26 = select(vcc, v12, v14); // 051a8
                uint _t_v27 = asuint(fsub(asfloat(_t_v23), asfloat(v24))); // 051b0
                uint _t_v28 = asuint(fsub(asfloat(_t_v23), asfloat(v25))); // 051b4
                _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 051bc
                bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v24) < asfloat(v25)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v22), asfloat(_sgn), 1.0f)), 0x3f800000u); // 051d0
                uint _e_v25 = asuint(fmad(asfloat(v5), asfloat(v8), asfloat(v25))); // 051e0
                uint _e_v23 = asuint(mul_legacy(asfloat(v5), asfloat(v8))); // 051e4
                uint _e_v22 = asuint(fsub(1.0f, asfloat(v22))); // 051e8
                uint _e_v24 = asuint(fsub(asfloat(_e_v25), asfloat(v24))); // 051ec
                bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v23)); // 051f0
                uint _e_res = select(_ec, _e_v22, 0x3f800000u); // 051f8
                v23 = select(0xffffffffu == v15, _t_res, _e_res);
            }
            v22 = asuint(fadd(asfloat(v16), asfloat(v21))); // 05200
            v17 = asuint(fadd(asfloat(v17), asfloat(v20))); // 05204
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 05208
            v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 0520c
            v16 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v22))); // 05220
            v24 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v17))); // 05228
            v18 = asuint(fadd(asfloat(v18), asfloat(v19))); // 05234
            v19 = asuint(fmul(asfloat(v11), asfloat(v19))); // 05238
            { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v16), asfloat(v24)), 0.0f); v25 = asuint(t.x); } // 0523c
            v24 = asuint(fmad(asfloat(v19), asfloat(v9), asfloat(v18))); // 05250
            vcc = (0.0f > asfloat(v25)); // 0525c
            v25 = 0x7fffffffu & v25; // 05260
            v16 = select(vcc, 0x3f800000u, 0x00000000u); // 05268
            v26 = asuint(mul_legacy(asfloat(v16), asfloat(v13))); // 05270
            v16 = asuint(mul_legacy(asfloat(v23), asfloat(v4))); // 05274
            v4 = asuint(fmul(asfloat(v11), asfloat(v5))); // 05278
            v23 = select(vcc, v10, v26); // 0527c
            { // branchless raymarch step (v15 == 0xffffffffu)
                uint _t_v5 = asuint(fadd(asfloat(s39), 1.0f)); // 05288
                uint _t_v26 = select(vcc, v12, v14); // 05290
                uint _t_v27 = asuint(fsub(asfloat(_t_v5), asfloat(v25))); // 05298
                uint _t_v28 = asuint(fsub(asfloat(_t_v5), asfloat(v24))); // 0529c
                _t_v26 = asuint(mul_legacy(asfloat(_t_v26), asfloat(_t_v27))); // 052a4
                bool _hit = (asfloat(_t_v28) < asfloat(_t_v26)); bool _c_in = and(_hit, asfloat(v25) < asfloat(v24)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v23), asfloat(_sgn), 1.0f)), 0x3f800000u); // 052b8
                uint _e_v24 = asuint(fmad(asfloat(v4), asfloat(v8), asfloat(v24))); // 052c8
                uint _e_v5 = asuint(mul_legacy(asfloat(v4), asfloat(v8))); // 052cc
                uint _e_v23 = asuint(fsub(1.0f, asfloat(v23))); // 052d0
                _e_v24 = asuint(fsub(asfloat(_e_v24), asfloat(v25))); // 052d4
                bool _ec = (abs(asfloat(_e_v24)) < asfloat(_e_v5)); // 052d8
                uint _e_res = select(_ec, _e_v23, 0x3f800000u); // 052e0
                v5 = select(0xffffffffu == v15, _t_res, _e_res);
            }
            v22 = asuint(fadd(asfloat(v22), asfloat(v21))); // 052e8
            v23 = asuint(fadd(asfloat(v17), asfloat(v20))); // 052ec
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 052f0
            v20 = asuint(fmul(asfloat(v11), asfloat(v20))); // 052f4
            v22 = asuint(fmad(asfloat(v21), asfloat(v9), asfloat(v22))); // 05308
            v23 = asuint(fmad(asfloat(v20), asfloat(v9), asfloat(v23))); // 0530c
            v5 = asuint(mul_legacy(asfloat(v5), asfloat(v16))); // 05314
            { float4 t = heap_tex(heap1).SampleLevel(SAMPLER_000001b6_00c00000_14000000_00000000, float2(asfloat(v22), asfloat(v23)), 0.0f); v20 = asuint(t.x); } // 05318
            v22 = asuint(fadd(asfloat(v18), asfloat(v19))); // 05324
            v18 = asuint(fmul(asfloat(v11), asfloat(v19))); // 05328
            v22 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(v22))); // 05330
            vcc = (0.0f > asfloat(v20)); // 05338
            v23 = select(vcc, 0x3f800000u, 0x00000000u); // 0533c
            v19 = asuint(mul_legacy(asfloat(v23), asfloat(v13))); // 05344
            v13 = 0x7fffffffu & v20; // 05348
            v9 = select(vcc, v10, v19); // 05350
            { // branchless raymarch step (v15 == 0xffffffffu)
                uint _t_v4 = asuint(fadd(asfloat(s39), 1.0f)); // 0535c
                uint _t_v8 = select(vcc, v12, v14); // 05364
                uint _t_v10 = asuint(fsub(asfloat(_t_v4), asfloat(v13))); // 0536c
                uint _t_v11 = asuint(fsub(asfloat(_t_v4), asfloat(v22))); // 05370
                _t_v8 = asuint(mul_legacy(asfloat(_t_v8), asfloat(_t_v10))); // 05378
                bool _hit = (asfloat(_t_v11) < asfloat(_t_v8)); bool _c_in = and(_hit, asfloat(v13) < asfloat(v22)); uint _sgn = select(_c_in, 0x00000000u, 0xbf800000u);
                uint _t_res = select(_hit, asuint(fmad(asfloat(v9), asfloat(_sgn), 1.0f)), 0x3f800000u); // 0538c
                uint _e_v11 = asuint(fmul(asfloat(v11), asfloat(v4))); // 0539c
                uint _e_v9 = asuint(fsub(1.0f, asfloat(v9))); // 053a0
                uint _e_v22 = asuint(fmad(asfloat(_e_v11), asfloat(v8), asfloat(v22))); // 053a4
                _e_v11 = asuint(mul_legacy(asfloat(_e_v11), asfloat(v8))); // 053a8
                uint _e_v8 = asuint(fsub(asfloat(_e_v22), asfloat(v13))); // 053ac
                bool _ec = (abs(asfloat(_e_v8)) < asfloat(_e_v11)); // 053b0
                uint _e_res = select(_ec, _e_v9, 0x3f800000u); // 053b8
                v4 = select(0xffffffffu == v15, _t_res, _e_res);
            }
            v4 = asuint(mul_legacy(asfloat(v4), asfloat(v5))); // 053c0
        }
        do_half2_blend = true;
    }
    if (do_half2_blend) {
        v5 = asuint(fadd(-1.0f, asfloat(v4))); // 053c8
        v2 = asuint(saturate(mul_legacy(asfloat(v7), asfloat(v2)))); // 053cc
        v5 = asuint(fmad(asfloat(v5), asfloat(v6), 1.0f)); // 053d4
        v4 = asuint(fsub(asfloat(v4), asfloat(v5))); // 053dc
        v5 = asuint(saturate(fmad(asfloat(v4), asfloat(v2), asfloat(v5)))); // 053e0
        v3 = asuint(mul_legacy(asfloat(v5), asfloat(v3))); // 053e8
    }
    if (do_half2_final) {
        { uint2 w = cbv_at(e_1_120, 0x58u); s0 = view_dword(w, 0u); } // 053f0
        v2 = asuint(fsub(1.0f, asfloat(v3))); // 053f8
        v26 = 0x3f800000u; // 053fc
        v3 = asuint(fmad(asfloat(s0), asfloat(v2), asfloat(v3))); // 05404
    }

    if (in_bounds) {
        v2 = asuint(sqrt_(asfloat(v3))); // 05420
        v27 = v26; // 05428
        v28 = v26; // 0542c
        v29 = v26; // 05430
        v3 = v2; // 0543c
        v4 = v2; // 05440
        v5 = v2; // 05444
        rwtex(e_0_7e0)[uint2(v0, v1)] = asfloat(uint4(v2, v3, v4, v5)); // 0544c
        rwtex(e_0_7c0)[uint2(v0, v1)] = asfloat(uint4(v26, v27, v28, v29)); // 05454
    }
    // Epilogue 0x05460..0x05508 proven dead: s[0:1] == 0.
}
