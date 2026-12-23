// 240cb516c1af0bc3, compute: CS_ShadowRenderTiledMiscHair (Xbox Series 1.0.2.1, clean-room HLSL 6.6).
// Pass 24A Tier-S structured-CFG, branchless-predication & vectorized-load replacement:
// eliminates console Wave64 ballot/readfirstlane overhead, 26-branch shading-model cascade,
// 48+ raymarch/ALU micro-branches, and dead tile-flag epilogue while preserving bit-exact math,
// 64-lane s_bcnt1 penumbra parity, and memory side effects.
// Dual-heap (1M / 2M) via view_heap_layout.hlsli; portable Wave32/Wave64 (zero [WaveSize] lock).
//
// Interface: b0 space0 (8 dwords: ud[1].x=tbl0, ud[1].y=tbl1, ud[1].w=Other(260) group-base),
// t252/t253 space1, static samplers s0..s4 space0 (s2 = SamplerComparisonState for SampleCmpLevelZero).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; }

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

SamplerState           samp_0 : register(s0, space0); // 00000000 00c00000 18500000 00000000 (linear wrap)
SamplerState           samp_1 : register(s1, space0); // 00000092 00c00000 14500000 00000000 (linear/point clamp)
SamplerComparisonState samp_2 : register(s2, space0); // 00003092 00c00000 18500000 00000000 (cmp linear clamp LE)
SamplerState           samp_3 : register(s3, space0); // 00000092 00c00000 14000000 00000000 (point clamp)
SamplerState           samp_4 : register(s4, space0); // 000001b6 00c00000 14000000 00000000 (point border)

static const uint TITLE_SLOTS_END = TITLE_LIMIT;
static const uint MAX_BYTE  = 2147483584u;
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

uint2 cbv_base(uint e)
{
    bool placed = (e >> 31u) != 0u;
    return uint2(min(select(placed, HEAP_VIEW_SLOT, e), NULL_SLOT), select(placed, e << 4u, 0u));
}
uint2 cbv_off(uint2 b, uint off) { return uint2(b.x, min(b.y + off, MAX_BYTE) >> 2u); }
uint2 raw_const(uint s, uint sh, uint off) { return uint2(s, (off + sh) >> 2u); }
uint2 raw_at(uint s, uint sh, uint off)
{
    uint x = off + sh;
    return uint2(s, min(select(x < sh, off, x), MAX_BYTE) >> 2u);
}
uint  view_dword (uint2 w, uint k) { return heap_bab(w.x).Load ((w.y + k) << 2u); }
uint2 view_dword2(uint2 w, uint k) { return heap_bab(w.x).Load2((w.y + k) << 2u); }
uint3 view_dword3(uint2 w, uint k) { return heap_bab(w.x).Load3((w.y + k) << 2u); }
uint4 view_dword4(uint2 w, uint k) { return heap_bab(w.x).Load4((w.y + k) << 2u); }

uint typed_x(uint s, uint i) { return heap_buffer(s).Load(min(i, MAX_INDEX)); }
uint typed_rw_x(uint s, uint i) { return asuint(heap_rwbuffer(s)[min(i, MAX_INDEX)].x); }

Texture2D<float4> tex(uint s) { return heap_texture(s); }
Texture2D<uint4> tex_u(uint s) { return heap_utexture(s); }
Texture2DArray<float4> tex_array(uint s) { return heap_texture_array(s); }
RWTexture2D<float4> rwtex(uint s) { return heap_rwtexture(s); }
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
float med3_f32(float a, float b, float c)
{
    precise float lo = vmin(a, b);
    precise float hi = vmax(a, b);
    precise float med = vmax(lo, vmin(hi, c));
    precise float least = vmin(lo, c);
    bool any_nan = or(or(isnan(a), isnan(b)), isnan(c));
    return select(any_nan, least, med);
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
    uint v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u, v4 = 0u, v5 = 0u, v6 = 0u, v7 = 0u, v8 = 0u, v9 = 0u, v10 = 0u, v11 = 0u;
    uint v12 = 0u, v13 = 0u, v14 = 0u, v15 = 0u, v16 = 0u, v17 = 0u, v18 = 0u, v19 = 0u, v20 = 0u, v21 = 0u, v22 = 0u, v23 = 0u;
    uint v24 = 0u, v25 = 0u, v26 = 0u, v27 = 0u, v28 = 0u, v29 = 0u, v30 = 0u, v31 = 0u, v32 = 0u, v33 = 0u, v34 = 0u, v35 = 0u;
    uint v36 = 0u, v37 = 0u, v38 = 0u, v39 = 0u, v40 = 0u, v41 = 0u, v42 = 0u, v43 = 0u, v44 = 0u, v45 = 0u, v46 = 0u, v47 = 0u;
    uint v48 = 0u, v49 = 0u, v50 = 0u, v51 = 0u, v52 = 0u, v53 = 0u, v54 = 0u, v55 = 0u;
    uint s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u, s7 = 0u, s8 = 0u, s9 = 0u, s10 = 0u, s11 = 0u, s12 = 0u, s13 = 0u, s14 = 0u;
    uint s15 = 0u, s16 = 0u, s17 = 0u, s18 = 0u, s19 = 0u, s20 = 0u, s21 = 0u, s22 = 0u, s23 = 0u, s24 = 0u, s25 = 0u, s26 = 0u;
    uint s27 = 0u, s28 = 0u, s29 = 0u, s30 = 0u, s31 = 0u, s32 = 0u, s33 = 0u, s34 = 0u, s35 = 0u, s36 = 0u, s37 = 0u, s38 = 0u;
    uint s39 = 0u, s40 = 0u, s41 = 0u, s42 = 0u, s43 = 0u, s44 = 0u, s45 = 0u, s46 = 0u, s47 = 0u, s48 = 0u, s49 = 0u, s50 = 0u;
    uint s51 = 0u, s52 = 0u, s53 = 0u, s54 = 0u, s55 = 0u, s56 = 0u, s57 = 0u, s58 = 0u, s59 = 0u, s60 = 0u, s61 = 0u, s62 = 0u;
    uint s63 = 0u, s64 = 0u, s65 = 0u, s66 = 0u, s67 = 0u, s68 = 0u, s69 = 0u, s70 = 0u, s71 = 0u, s72 = 0u, s73 = 0u, s74 = 0u;
    uint s75 = 0u, s82 = 0u, s83 = 0u, s84 = 0u, s85 = 0u, s86 = 0u, s88 = 0u, s89 = 0u, s90 = 0u;
    bool m0 = false, m2 = false, m6 = false, m8 = false, m10 = false, m12 = false, m14 = false, m16 = false, m18 = false, m20 = false, m22 = false, m24 = false, m26 = false, m28 = false, m30 = false, m32 = false, m34 = false, m36 = false, m38 = false, m40 = false, m42 = false, m44 = false, m46 = false, m48 = false, m60 = false, m66 = false, m68 = false, m70 = false, m72 = false, m76 = false, m78 = false, m82 = false, m84 = false, m86 = false;
    bool ex = true, vcc = false, scc = false;
    bool b_013c = false, b_1000 = false, b_101c = false, b_106c = false, b_28b8 = false, b_2cbc = false, b_3e24 = false, b_48dc = false, b_6120 = false, b_6524 = false, b_7690 = false;
    uint heap0 = 0u, heap1 = 0u;

    // Hoisted per-dispatch table list words, clamped view slots, CBV bases, and raw-buffer shifts (t252 / t253).
    uint e_0_60 = list_word(0u, 0x60u);
    uint s_0_60 = min(e_0_60, NULL_SLOT);
    uint sh_0_60 = view_shift(e_0_60);
    uint s_0_a0 = min(list_word(0u, 0xa0u), NULL_SLOT);
    uint e_0_120 = list_word(0u, 0x120u);
    uint s_0_120 = min(e_0_120, NULL_SLOT);
    uint sh_0_120 = view_shift(e_0_120);
    uint e_0_140 = list_word(0u, 0x140u);
    uint s_0_140 = min(e_0_140, NULL_SLOT);
    uint sh_0_140 = view_shift(e_0_140);
    uint e_0_1e0 = list_word(0u, 0x1e0u);
    uint s_0_1e0 = min(e_0_1e0, NULL_SLOT);
    uint sh_0_1e0 = view_shift(e_0_1e0);
    uint e_0_220 = list_word(0u, 0x220u);
    uint s_0_220 = min(e_0_220, NULL_SLOT);
    uint sh_0_220 = view_shift(e_0_220);
    uint e_0_260 = list_word(0u, 0x260u);
    uint s_0_260 = min(e_0_260, NULL_SLOT);
    uint sh_0_260 = view_shift(e_0_260);
    uint s_0_2c0 = min(list_word(0u, 0x2c0u), NULL_SLOT);
    uint s_0_320 = min(list_word(0u, 0x320u), NULL_SLOT);
    uint s_0_340 = min(list_word(0u, 0x340u), NULL_SLOT);
    uint s_0_380 = min(list_word(0u, 0x380u), NULL_SLOT);
    uint s_0_3c0 = min(list_word(0u, 0x3c0u), NULL_SLOT);
    uint s_0_3e0 = min(list_word(0u, 0x3e0u), NULL_SLOT);
    uint s_0_420 = min(list_word(0u, 0x420u), NULL_SLOT);
    uint s_0_440 = min(list_word(0u, 0x440u), NULL_SLOT);
    uint s_0_480 = min(list_word(0u, 0x480u), NULL_SLOT);
    uint s_0_4a0 = min(list_word(0u, 0x4a0u), NULL_SLOT);
    uint s_0_4c0 = min(list_word(0u, 0x4c0u), NULL_SLOT);
    uint s_0_4e0 = min(list_word(0u, 0x4e0u), NULL_SLOT);
    uint s_0_540 = min(list_word(0u, 0x540u), NULL_SLOT);
    uint s_0_560 = min(list_word(0u, 0x560u), NULL_SLOT);
    uint s_0_5c0 = min(list_word(0u, 0x5c0u), NULL_SLOT);
    uint s_0_5e0 = min(list_word(0u, 0x5e0u), NULL_SLOT);
    uint s_0_680 = min(list_word(0u, 0x680u), NULL_SLOT);
    uint s_0_6a0 = min(list_word(0u, 0x6a0u), NULL_SLOT);
    uint s_0_6e0 = min(list_word(0u, 0x6e0u), NULL_SLOT);
    uint s_0_720 = min(list_word(0u, 0x720u), NULL_SLOT);
    uint s_0_740 = min(list_word(0u, 0x740u), NULL_SLOT);
    uint s_0_780 = min(list_word(0u, 0x780u), NULL_SLOT);
    uint s_0_7c0 = min(list_word(0u, 0x7c0u), NULL_SLOT);
    uint s_0_7e0 = min(list_word(0u, 0x7e0u), NULL_SLOT);
    uint2 cb_0_840 = cbv_base(list_word(0u, 0x840u));
    uint2 cb_0_860 = cbv_base(list_word(0u, 0x860u));
    uint2 cb_0_880 = cbv_base(list_word(0u, 0x880u));
    uint2 cb_0_8a0 = cbv_base(list_word(0u, 0x8a0u));
    uint e_1_0 = list_word(1u, 0x0u);
    uint s_1_0 = min(e_1_0, NULL_SLOT);
    uint sh_1_0 = view_shift(e_1_0);
    uint e_1_20 = list_word(1u, 0x20u);
    uint s_1_20 = min(e_1_20, NULL_SLOT);
    uint sh_1_20 = view_shift(e_1_20);
    uint e_1_80 = list_word(1u, 0x80u);
    uint s_1_80 = min(e_1_80, NULL_SLOT);
    uint sh_1_80 = view_shift(e_1_80);
    uint2 cb_1_c0 = cbv_base(list_word(1u, 0xc0u));
    uint2 cb_1_e0 = cbv_base(list_word(1u, 0xe0u));
    uint2 cb_1_100 = cbv_base(list_word(1u, 0x100u));
    uint2 cb_1_120 = cbv_base(list_word(1u, 0x120u));

    // Clear top-level wave reduction flags for 2 console 64-lane s_bcnt1 exchange sites.
    if (gi < 8u) wave_flags[gi] = 0u;
    GroupMemoryBarrierWithGroupSync();

    // ---- 0x00000..0x000f8: uniform tile fetch (identical across all 256 threads in group) ----
    v0 = gi & 15u;
    v1 = gi >> 4u;
    uint group_x = group_id.x + ud[1].w;
    uint list_sel = bfe_u32(view_dword(cbv_off(cb_1_c0, 0u), 0u), 0u, 5u) << 3u;
    uint tile_idx = view_dword(raw_const(s_1_20, sh_1_20, list_sel), 0u) + group_x;
    uint tile_word = typed_rw_x(s_0_780, tile_idx);
    s89 = bfe_u32(tile_word, 0u, 8u) << 4u;
    s88 = bfe_u32(tile_word, 8u, 8u) << 4u;
    s85 = bfe_u32(tile_word, 16u, 16u);
    
    { uint2 w = raw_const(s_1_80, sh_1_80, 0x00000044u); uint4 q0 = view_dword4(w, 0u); s64=q0.x; s65=q0.y; s66=q0.z; s67=q0.w; } // 0000fc
    s7 = 0x00000000u; // 000110
    v0 = (s89 + v0); // 000114
    v1 = (s88 + v1); // 000118
    v3 = asuint(float(v0)); // 00011c
    v4 = asuint(float(v1)); // 000120
    vcc = (asfloat(s64) > asfloat(v3)); // 000128
    m0 = (asfloat(s65) > asfloat(v4)); // 00012c
    m0 = and(vcc, m0); // 000134
    ex = m0; m0 = true; // 000138
    b_013c = ex; // 00013c
    if (b_013c) {
        v23 = asuint(float(int(v0))); // 000158
        v28 = asuint(float(int(v1))); // 00015c
        v2 = asuint(fadd(0.5f, asfloat(v23))); // 000178
        v21 = uint(asfloat(v23)); // 00017c
        v20 = uint(asfloat(v28)); // 000180
        v6 = asuint(mul_legacy(asfloat(s66), asfloat(v2))); // 000194
        v3 = asuint(fadd(0.5f, asfloat(v28))); // 0001a0
        s84 = 0x40b84a12u; // 0001a4
        s86 = s85 & 0x00002004u; scc = (s86 != 0u); // 0001ac
        v13 = asuint(fmad(asfloat(v6), 2.0f, -1.0f)); // 0001b4
        scc = (s86 == 0x00000000u); // 0001bc
        v7 = asuint(mul_legacy(asfloat(s67), asfloat(v3))); // 0001c0
        { uint2 w = cbv_off(cb_1_e0, 0x00000020u); uint4 q0 = view_dword4(w, 0u); s68=q0.x; s69=q0.y; s70=q0.z; s71=q0.w; } // 0001c8
        { float4 t = tex(s_0_680).Load(int3(int(v21), int(v20), 0)); v35 = asuint(t.x); v36 = asuint(t.y); v37 = asuint(t.z); v38 = asuint(t.w); } // 0001d0
        { uint2 w = cbv_off(cb_1_120, 0x00000020u); uint4 q0 = view_dword4(w, 0u); s0=q0.x; s1=q0.y; s2=q0.z; s3=q0.w; } // 0001dc
        { uint2 w = cbv_off(cb_1_120, 0x00000040u); uint2 q0 = view_dword2(w, 0u); s82=q0.x; s83=q0.y; } // 0001e4
        { float4 t = tex(s_0_3c0).Load(int3(int(v21), int(v20), 0)); v2 = asuint(t.w); } // 0001ec
        { float4 t = tex(s_0_560).Load(int3(int(v21), int(v20), 0)); v8 = asuint(t.x); v9 = asuint(t.z); v10 = asuint(t.w); } // 0001f8
        { float4 t = tex(s_0_540).Load(int3(int(v21), int(v20), 0)); v11 = asuint(t.x); } // 000204
        { uint2 w = cbv_off(cb_1_120, 0x00000000u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; } // 000214
        { uint2 w = cbv_off(cb_1_e0, 0x00000000u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; uint4 q4 = view_dword4(w, 4u); s12=q4.x; s13=q4.y; s14=q4.z; s15=q4.w; } // 00021c
        v14 = asuint(fmad(asfloat(v7), -2.0f, 1.0f)); // 000224
        { uint2 w = raw_const(s_0_140, sh_0_140, 0x00000134u); s90 = view_dword(w, 0u); } // 00022c
        { uint4 t = tex_u(s_0_320).Load(int3(int(v21), int(v20), 0)); v12 = t.y; } // 000234
        m76 = select(scc, true, false); // 000240
        { float4 t = tex(s_0_440).Load(int3(int(v21), int(v20), 0)); v3 = asuint(t.y); v4 = asuint(t.z); v5 = asuint(t.w); } // 000244
        s3 = s85 & 0x00000008u; scc = (s3 != 0u); // 000254
        scc = (s3 == 0x00000000u); // 000258
        m78 = select(scc, true, false); // 00025c
        v13 = asuint(fadd(asfloat(s82), asfloat(v13))); // 000260
        v14 = asuint(fadd(asfloat(s83), asfloat(v14))); // 000264
        v13 = asuint(mul_legacy(asfloat(s19), asfloat(v13))); // 000268
        v14 = asuint(mul_legacy(asfloat(s23), asfloat(v14))); // 00026c
        v18 = asuint(mul_legacy(asfloat(s16), asfloat(v13))); // 000270
        v19 = asuint(mul_legacy(asfloat(s17), asfloat(v13))); // 000274
        v13 = asuint(mul_legacy(asfloat(s18), asfloat(v13))); // 000278
        v18 = asuint(fmad(asfloat(s20), asfloat(v14), asfloat(v18))); // 00027c
        v19 = asuint(fmad(asfloat(s21), asfloat(v14), asfloat(v19))); // 000280
        v13 = asuint(fmad(asfloat(s22), asfloat(v14), asfloat(v13))); // 000284
        v26 = asuint(fsub(asfloat(v18), asfloat(s0))); // 000288
        v24 = asuint(fsub(asfloat(v19), asfloat(s1))); // 00028c
        v25 = asuint(fsub(asfloat(v13), asfloat(s2))); // 000290
        m0 = true; // 000294
        v30 = asuint(mul_legacy(asfloat(s8), asfloat(v26))); // 000298
        v31 = asuint(mul_legacy(asfloat(s9), asfloat(v26))); // 00029c
        v32 = asuint(mul_legacy(asfloat(s10), asfloat(v26))); // 0002a0
        v30 = asuint(fmad(asfloat(s12), asfloat(v24), asfloat(v30))); // 0002a4
        v31 = asuint(fmad(asfloat(s13), asfloat(v24), asfloat(v31))); // 0002a8
        v32 = asuint(fmad(asfloat(s14), asfloat(v24), asfloat(v32))); // 0002ac
        v30 = asuint(fmad(asfloat(s68), asfloat(v25), asfloat(v30))); // 0002b0
        v31 = asuint(fmad(asfloat(s69), asfloat(v25), asfloat(v31))); // 0002b4
        v32 = asuint(fmad(asfloat(s70), asfloat(v25), asfloat(v32))); // 0002b8
        v15 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v36))); // 0002c0
        v16 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v37))); // 0002c8
        v17 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v38))); // 0002d0
        v2 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v2))); // 0002dc
        v9 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v9))); // 0002e8
        v15 = uint(asfloat(v15)); // 0002f0
        v16 = uint(asfloat(v16)); // 0002f4
        v17 = uint(asfloat(v17)); // 0002f8
        v10 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v10))); // 0002fc
        v19 = uint(asfloat(v2)); // 000304
        v9 = uint(asfloat(v9)); // 000308
        v15 = ((v16 << (0x00000008u & 31u)) | v15); // 00030c
        v2 = (0x7fffffffu & v11); // 000318
        v10 = uint(asfloat(v10)); // 000320
        v27 = (0x0000001fu & v19); // 000324
        v16 = ((v17 << (0x00000010u & 31u)) | v15); // 000328
        v15 = (0x00000fffu & v15); // 000330
        v29 = ((v10 << (0x00000008u & 31u)) | v9); // 000338
        v16 = bfe_u32(v16, 0x0000000cu, 0x0000000cu); // 000340
        v15 = asuint(float(v15)); // 000348
        v16 = asuint(float(v16)); // 00034c
        v15 = asuint(fmad(asfloat(0x3a000801u), asfloat(v15), -1.0f)); // 000350
        v16 = asuint(fmad(asfloat(0x3a000801u), asfloat(v16), -1.0f)); // 00035c
        v17 = asuint(fsub(1.0f, abs(asfloat(v15)))); // 000368
        vcc = (0.0f <= asfloat(v16)); // 000370
        v17 = asuint(fsub(asfloat(v17), abs(asfloat(v16)))); // 000374
        v22 = asuint(saturate(vmax(fneg(asfloat(v17)), fneg(asfloat(v17))))); // 00037c
        v14 = select(vcc, (v22 ^ 0x80000000u), v22); // 000384
        vcc = (0.0f <= asfloat(v15)); // 00038c
        v14 = asuint(fadd(asfloat(v14), asfloat(v16))); // 000390
        v18 = select(vcc, (v22 ^ 0x80000000u), v22); // 000394
        v16 = asuint(fmad(asfloat(v8), 2.0f, -1.0f)); // 00039c
        v13 = asuint(fadd(asfloat(v18), asfloat(v15))); // 0003a4
        v15 = asuint(mul_legacy(asfloat(v14), asfloat(v14))); // 0003a8
        v18 = asuint(fmad(asfloat(v8), asfloat(s84), asfloat(0xc0384a12u))); // 0003ac
        v15 = asuint(fmad(asfloat(v13), asfloat(v13), asfloat(v15))); // 0003b8
        v16 = asuint(mul_legacy(asfloat(v18), abs(asfloat(v16)))); // 0003bc
        v15 = asuint(fmad(asfloat(v17), asfloat(v17), asfloat(v15))); // 0003c4
        v34 = asuint(mul_legacy(asfloat(s90), asfloat(v16))); // 0003c8
        v16 = 0x00000000u; // 0003cc
        v15 = asuint(rsq_(asfloat(v15))); // 0003d0
        v10 = asuint(mul_legacy(asfloat(v13), asfloat(v15))); // 0003d4
        v11 = asuint(mul_legacy(asfloat(v14), asfloat(v15))); // 0003d8
        v9 = asuint(mul_legacy(asfloat(v15), asfloat(v17))); // 0003dc
        // ---- 0003e0..0005ec: 26-branch shading model LUT ----
        v16 = kShadingModelFlags[min(v27, 31u)]; // 0003e0
        v13 = asuint(float(int(v21))); // 0005f0
        v14 = asuint(fadd(asfloat(s64), -1.0f)); // 0005f4
        v15 = asuint(fadd(asfloat(s65), -1.0f)); // 000604
        v36 = v5; // 000610
        v35 = asuint(fsub(1.0f, asfloat(v35))); // 000614
        vcc = (asfloat(v13) == asfloat(v14)); // 000618
        v14 = uint(int(asfloat(v14))); // 00061c
        v18 = uint(int(asfloat(v15))); // 000620
        v13 = asuint(fmul(fadd(asfloat(v13), 0.5f), 2.0f)); // 000624
        m24 = true; // 00062c
        v17 = select(vcc, 0xffffffffu, 0x00000001u); // 000630
        v22 = med3_i32(v20, 0x00000000u, v18); // 000638
        v13 = asuint(fmad(asfloat(v13), asfloat(s66), -1.0f)); // 000640
        v19 = (v17 + v21); // 000648
        v19 = med3_i32(v19, 0x00000000u, v14); // 00064c
        v14 = med3_i32(v21, 0x00000000u, v14); // 000654
        { float4 t = tex(s_0_540).Load(int3(int(v19), int(v22), 0)); v19 = asuint(t.x); } // 000660
        v22 = asuint(float(int(v20))); // 00066c
        vcc = (asfloat(v22) == asfloat(v15)); // 000670
        v37 = select(vcc, 0xffffffffu, 0x00000001u); // 000674
        v15 = (v37 + v20); // 00067c
        vcc = (v17 != v37); // 000680
        v15 = med3_i32(v15, 0x00000000u, v18); // 000684
        { float4 t = tex(s_0_540).Load(int3(int(v14), int(v15), 0)); v18 = asuint(t.x); } // 00068c
        v14 = asuint(fmul(fadd(asfloat(v22), 0.5f), 2.0f)); // 00069c
        v15 = asuint(fmul(float(int(v37)), 2.0f)); // 0006a4
        v14 = asuint(fmad(fneg(asfloat(v14)), asfloat(s67), 1.0f)); // 0006ac
        { uint2 w = raw_const(s_1_80, sh_1_80, 0x00000008u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; uint4 q4 = view_dword4(w, 4u); s12=q4.x; s13=q4.y; s14=q4.z; s15=q4.w; } // 0006b8
        { uint2 w = raw_const(s_1_80, sh_1_80, 0x00000028u); uint4 q0 = view_dword4(w, 0u); s0=q0.x; s1=q0.y; s2=q0.z; s3=q0.w; } // 0006c0
        v33 = asuint(fadd(asfloat(s9), 1.0f)); // 0006cc
        v22 = asuint(fmad(asfloat(s11), asfloat(v14), asfloat(s12))); // 0006d4
        v38 = asuint(fmad(asfloat(s14), asfloat(v14), asfloat(s15))); // 0006dc
        v39 = asuint(fmad(asfloat(v14), asfloat(s1), asfloat(s2))); // 0006e4
        v14 = asuint(fmad(fneg(asfloat(v15)), asfloat(s67), asfloat(v14))); // 0006ec
        v15 = asuint(fmul(float(int(v17)), 2.0f)); // 0006f4
        v2 = asuint(fsub(asfloat(v33), asfloat(v2))); // 0006fc
        v40 = asuint(fmad(asfloat(s11), asfloat(v14), asfloat(s12))); // 000700
        v41 = asuint(fmad(asfloat(s14), asfloat(v14), asfloat(s15))); // 000708
        v42 = asuint(fmad(asfloat(v14), asfloat(s1), asfloat(s2))); // 000710
        v15 = asuint(fmad(asfloat(v15), asfloat(s66), asfloat(v13))); // 000718
        v2 = asuint(rcp_(asfloat(v2))); // 000720
        v40 = asuint(fmad(asfloat(s10), asfloat(v13), asfloat(v40))); // 000724
        v41 = asuint(fmad(asfloat(s13), asfloat(v13), asfloat(v41))); // 000728
        v42 = asuint(fmad(asfloat(s0), asfloat(v13), asfloat(v42))); // 00072c
        v22 = asuint(fmad(asfloat(s10), asfloat(v15), asfloat(v22))); // 000730
        v38 = asuint(fmad(asfloat(s13), asfloat(v15), asfloat(v38))); // 000734
        v39 = asuint(fmad(asfloat(s0), asfloat(v15), asfloat(v39))); // 000738
        v2 = asuint(mul_legacy(asfloat(s8), asfloat(v2))); // 00073c
        v15 = asuint(mul_legacy(asfloat(v2), asfloat(v26))); // 000740
        v14 = asuint(mul_legacy(asfloat(v2), asfloat(v24))); // 000744
        v13 = asuint(fsub(asfloat(v33), abs(asfloat(v19)))); // 00074c
        v13 = asuint(rcp_(asfloat(v13))); // 000754
        v19 = asuint(mul_legacy(asfloat(s8), asfloat(v13))); // 000758
        v13 = asuint(mul_legacy(asfloat(v2), asfloat(v25))); // 00075c
        v22 = asuint(fmad(asfloat(v22), asfloat(v19), fneg(asfloat(v15)))); // 000760
        v38 = asuint(fmad(asfloat(v38), asfloat(v19), fneg(asfloat(v14)))); // 000768
        v19 = asuint(fmad(asfloat(v39), asfloat(v19), fneg(asfloat(v13)))); // 000770
        v18 = asuint(fsub(asfloat(v33), abs(asfloat(v18)))); // 00077c
        v18 = asuint(rcp_(asfloat(v18))); // 000784
        v18 = asuint(mul_legacy(asfloat(s8), asfloat(v18))); // 000788
        v39 = asuint(fmad(asfloat(v42), asfloat(v18), fneg(asfloat(v13)))); // 00078c
        v40 = asuint(fmad(asfloat(v40), asfloat(v18), fneg(asfloat(v15)))); // 000794
        v18 = asuint(fmad(asfloat(v41), asfloat(v18), fneg(asfloat(v14)))); // 00079c
        v41 = asuint(mul_legacy(asfloat(v39), asfloat(v38))); // 0007a4
        v41 = asuint(fmad(asfloat(v18), asfloat(v19), fneg(asfloat(v41)))); // 0007a8
        v19 = asuint(mul_legacy(asfloat(v40), asfloat(v19))); // 0007b0
        v18 = asuint(mul_legacy(asfloat(v18), asfloat(v22))); // 0007b4
        v19 = asuint(fmad(asfloat(v39), asfloat(v22), fneg(asfloat(v19)))); // 0007b8
        v18 = asuint(fmad(asfloat(v40), asfloat(v38), fneg(asfloat(v18)))); // 0007c0
        v22 = select(vcc, 0xbf800000u, 0x3f800000u); // 0007c8
        v38 = (0x00000080u & v16); // 0007d0
        v17 = asuint(mul_legacy(asfloat(v19), asfloat(v19))); // 0007d8
        v17 = asuint(fmad(asfloat(v41), asfloat(v41), asfloat(v17))); // 0007dc
        v17 = asuint(fmad(asfloat(v18), asfloat(v18), asfloat(v17))); // 0007e0
        v17 = asuint(rsq_(asfloat(v17))); // 0007e4
        v17 = asuint(mul_legacy(asfloat(v17), asfloat(v22))); // 0007e8
        v22 = asuint(mul_legacy(asfloat(v17), asfloat(v19))); // 0007ec
        v19 = asuint(mul_legacy(asfloat(v17), asfloat(v41))); // 0007f0
        v18 = asuint(mul_legacy(asfloat(v17), asfloat(v18))); // 0007f4
        v37 = asuint(mul_legacy(asfloat(v22), asfloat(v22))); // 0007f8
        v37 = asuint(fmad(asfloat(v19), asfloat(v19), asfloat(v37))); // 0007fc
        v37 = asuint(fmad(asfloat(v18), asfloat(v18), asfloat(v37))); // 000800
        v37 = asuint(rsq_(asfloat(v37))); // 000804
        v19 = asuint(mul_legacy(asfloat(v19), asfloat(v37))); // 000808
        v17 = asuint(mul_legacy(asfloat(v22), asfloat(v37))); // 00080c
        v18 = asuint(mul_legacy(asfloat(v18), asfloat(v37))); // 000810
        ex = (0x00000000u == v38); // 000814
        if (ex) { // 000818
            v22 = (0x00002400u & v16); // 00081c
            m26 = true; // 000824
            ex = (0x00000000u == v22); // 000828
            if (ex) { // 00082c
                v4 = (0x00000005u & v16); // 000830
                v3 = 0x00000000u; // 000834
                m8 = true; // 000838
                ex = (0x00000005u != v4); // 00083c
                if (ex) { // 000840
                    v3 = (0x00008001u & v16); // 000844
                    v4 = (0x00000003u & v16); // 00084c
                    v8 = (0x00001001u & v16); // 000850
                    m2 = (0x00008001u == v3); // 000858
                    vcc = (0x00000003u == v4); // 000864
                    m0 = (0x00001001u == v8); // 000868
                    v3 = 0x00000000u; // 000874
                    m2 = or(m2, vcc); // 000878
                    m0 = or(m0, m2); // 00087c
                    m0 = (m0 != true); // 000880
                    m2 = true; ex = m0; // 000884
                    if (ex) { // 000888
                        v3 = (0x0000000cu & v16); // 00088c
                        m10 = true; // 000890
                        ex = (0x0000000cu == v3); // 000894
                        uint _t1 = (0x00000010u | v16); // 000898
                        vcc = and(ex, (0.0f < asfloat(v5))); // 00089c
                        uint _t2 = select(vcc, _t1, v16); // 0008a0
                        v3 = select(ex, _t1, v3);
                        v4 = select(ex, _t2, v4);
                        ex = and(m10, !ex); // 0008a4
                        if (ex) { // 0008a8
                            v3 = (0x0000000au & v16); // 0008ac
                            m12 = true; // 0008b0
                            ex = (0x0000000au == v3); // 0008b4
                            uint _t3 = (0x00000010u | v16); // 0008b8
                            vcc = and(ex, (0.0f < asfloat(v5))); // 0008bc
                            uint _t4 = select(vcc, _t3, v16); // 0008c0
                            v3 = select(ex, _t3, v3);
                            v4 = select(ex, _t4, v4);
                            ex = and(m12, !ex); // 0008c4
                            if (ex) { // 0008c8
                                v4 = (0x00008040u & v16); // 0008cc
                                v3 = 0x00000000u; // 0008d4
                                m14 = true; // 0008d8
                                ex = (0x00008040u != v4); // 0008dc
                                if (ex) { // 0008e4
                                    v3 = (0x00001000u & v16); // 0008e8
                                    m16 = true; // 0008f0
                                    ex = (0x00000000u == v3); // 0008f4
                                    if (ex) { // 0008f8
                                        v3 = (0x00000010u & v16); // 0008fc
                                        m18 = true; // 000900
                                        ex = (0x00000000u == v3); // 000904
                                        uint _t5 = (0x00004201u & v16); // 00090c
                                        uint _t6 = 0x00000000u; // 000914
                                        uint _t7 = v16; // 000918
                                        m20 = ex; // 00091c
                                        v3 = select(ex, _t6, v3);
                                        v4 = select(ex, _t7, v4);
                                        v8 = select(ex, _t5, v8);
                                        ex = and(ex, (0x00000000u == _t5)); // 000920
                                        vcc = and(ex, (0x00000000u != v16)); // 000924
                                        m0 = and(ex, (0.0f < asfloat(v5))); // 000928
                                        uint _t8 = (0x00000010u | v16); // 000930
                                        vcc = and(m0, vcc); // 000934
                                        uint _t9 = select(vcc, v5, 0x00000000u); // 000938
                                        uint _t10 = select(vcc, _t8, v16); // 00093c
                                        v3 = select(ex, _t9, v3);
                                        v4 = select(ex, _t10, v4);
                                        v22 = select(ex, _t8, v22);
                                        ex = m20; // 000940
                                        ex = and(m18, !ex); // 000944
                                        m0 = ex; // 00094c
                                        ex = and(ex, (0x0000001bu == v27)); // 000950
                                        uint _t11 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v5))); // 000954
                                        uint _t12 = uint(asfloat(_t11)); // 00095c
                                        uint _t13 = bfe_u32(_t12, 0x00000004u, 0x00000004u); // 000960
                                        uint _t14 = asuint(float(_t13 & 0xffu)); // 000968
                                        uint _t15 = asuint(mul_legacy(asfloat(0x3d888889u), asfloat(_t14))); // 00096c
                                        v3 = select(ex, _t14, v3);
                                        v36 = select(ex, _t15, v36);
                                        ex = m0; // 000974
                                        uint _t16 = v16; // 000978
                                        uint _t17 = v36; // 00097c
                                        v3 = select(ex, _t17, v3);
                                        v4 = select(ex, _t16, v4);
                                        ex = m18; // 000980
                                    }
                                    ex = and(m16, !ex); // 000984
                                    uint _t18 = (0x00020010u & v16); // 00098c
                                    uint _t19 = 0x00000000u; // 000994
                                    m0 = ex; // 000998
                                    v3 = select(ex, _t19, v3);
                                    v4 = select(ex, _t18, v4);
                                    ex = and(ex, (0x00020010u == _t18)); // 00099c
                                    uint _t20 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v5))); // 0009a4
                                    uint _t21 = uint(asfloat(_t20)); // 0009ac
                                    uint _t22 = bfe_u32(_t21, 0x00000004u, 0x00000004u); // 0009b0
                                    uint _t23 = asuint(float(_t22 & 0xffu)); // 0009b8
                                    uint _t24 = asuint(mul_legacy(asfloat(0x3d888889u), asfloat(_t23))); // 0009bc
                                    v3 = select(ex, _t24, v3);
                                    ex = m0; // 0009c4
                                    uint _t25 = v16; // 0009c8
                                    v4 = select(ex, _t25, v4);
                                    ex = m16; // 0009cc
                                    v16 = v4; // 0009d0
                                }
                                ex = m14; // 0009d4
                                v4 = v16; // 0009d8
                                v36 = v3; // 0009dc
                            }
                        }
                        ex = m10; // 0009e0
                        v16 = v4; // 0009e4
                        v3 = v36; // 0009e8
                    }
                }
                ex = m8; // 0009ec
            }
            ex = and(m26, !ex); // 0009f0
            if (ex) { // 0009f4
                v5 = asuint(float(v20)); // 000a10
                v22 = asuint(float(v21)); // 000a14
                v44 = (0x00002000u & v16); // 000a18
                v22 = asuint(fmad(asfloat(s64), asfloat(v5), asfloat(v22))); // 000a20
                v5 = uint(asfloat(v22)); // 000a24
                v22 = (v5 >> (0x00000005u & 31u)); // 000a28
                v5 = (0x00000001u << (v5 & 31u)); // 000a2c
                { float4 t = tex(s_0_480).Load(int3(int(v21), int(v20), 0)); v36 = asuint(t.x); v37 = asuint(t.y); v38 = asuint(t.z); v39 = asuint(t.w); } // 000a38
                m20 = true; // 000a48
                v45 = typed_x(s_0_a0, v22); // 000a4c
                { float4 t = tex(s_0_740).Load(int3(int(v21), int(v20), 0)); v40 = asuint(t.x); v41 = asuint(t.y); v42 = asuint(t.z); v43 = asuint(t.w); } // 000a54
                v22 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v36))); // 000a64
                v36 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v37))); // 000a6c
                v37 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v38))); // 000a74
                v5 = (v5 & v45); // 000a80
                v22 = uint(asfloat(v22)); // 000a84
                v36 = uint(asfloat(v36)); // 000a88
                v37 = uint(asfloat(v37)); // 000a8c
                v22 = ((v36 << (0x00000008u & 31u)) | v22); // 000a90
                v36 = ((v37 << (0x00000010u & 31u)) | v22); // 000a98
                v22 = (0x00000fffu & v22); // 000aa0
                v36 = bfe_u32(v36, 0x0000000cu, 0x0000000cu); // 000aa8
                v22 = asuint(float(v22)); // 000ab0
                v36 = asuint(float(v36)); // 000ab4
                v22 = asuint(fmad(asfloat(0x3a000801u), asfloat(v22), -1.0f)); // 000ab8
                v36 = asuint(fmad(asfloat(0x3a000801u), asfloat(v36), -1.0f)); // 000ac4
                v37 = asuint(fsub(1.0f, abs(asfloat(v22)))); // 000ad0
                vcc = (0.0f <= asfloat(v36)); // 000ad8
                v46 = asuint(fsub(asfloat(v37), abs(asfloat(v36)))); // 000adc
                v37 = asuint(saturate(vmax(fneg(asfloat(v46)), fneg(asfloat(v46))))); // 000ae4
                v38 = select(vcc, (v37 ^ 0x80000000u), v37); // 000aec
                vcc = (0.0f <= asfloat(v22)); // 000af4
                v38 = asuint(fadd(asfloat(v38), asfloat(v36))); // 000af8
                v37 = select(vcc, (v37 ^ 0x80000000u), v37); // 000afc
                v36 = asuint(mul_legacy(asfloat(v38), asfloat(v38))); // 000b04
                v22 = asuint(fadd(asfloat(v37), asfloat(v22))); // 000b08
                v37 = asuint(fsub(1.0f, asfloat(v39))); // 000b0c
                v36 = asuint(fmad(asfloat(v22), asfloat(v22), asfloat(v36))); // 000b10
                v36 = asuint(fmad(asfloat(v46), asfloat(v46), asfloat(v36))); // 000b14
                v47 = asuint(rsq_(asfloat(v36))); // 000b18
                v36 = asuint(mul_legacy(asfloat(v22), asfloat(v47))); // 000b1c
                v38 = asuint(mul_legacy(asfloat(v38), asfloat(v47))); // 000b20
                v22 = asuint(mul_legacy(asfloat(v47), asfloat(v46))); // 000b24
                ex = (0x00000000u == v44); // 000b28
                if (ex) { // 000b2c
                    v39 = (v16 >> (0x0000000au & 31u)); // 000b30
                    v44 = 0x00000000u; // 000b34
                    m22 = true; // 000b38
                    v43 = (0x00000001u & v39); // 000b40
                    v39 = 0x00000000u; // 000b44
                    ex = (0x00000001u == v43); // 000b48
                    if (ex) { // 000b4c
                        v8 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v8))); // 000b50
                        v34 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v41))); // 000b58
                        v41 = 0x00000000u; // 000b68
                        v47 = 0x3f800000u; // 000b6c
                        v39 = uint(asfloat(v8)); // 000b70
                        v8 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v40))); // 000b74
                        v40 = uint(asfloat(v34)); // 000b7c
                        v44 = v41; // 000b80
                        v45 = v47; // 000b84
                        v39 = bfe_u32(v39, 0x00000006u, 0x00000001u); // 000b88
                        v8 = uint(asfloat(v8)); // 000b90
                        v34 = (v40 << (0x00000008u & 31u)); // 000b94
                        v43 = v41; // 000b98
                        v48 = v41; // 000b9c
                        v46 = v41; // 000ba0
                        v49 = v47; // 000ba4
                        v34 = ((v34 & 0x00000700u) | v8); // 000ba8
                        v8 = (0x00000008u & v40); // 000bb4
                        v40 = v41; // 000bb8
                        v50 = v9; // 000bbc
                        v51 = v11; // 000bc0
                        v52 = v10; // 000bc4
                        vcc = (0x00000000u == v8); // 000bc8
                        m28 = true; // 000bcc
                        v8 = select(vcc, v42, 0x00000000u); // 000bd0
                        ex = (0x000007ffu != v34); // 000bd4
                        if (ex) { // 000bdc
                            v50 = v9; // 000be8
                            v51 = v11; // 000bec
                            v52 = v10; // 000bf0
                            m30 = true; // 000bf4
                            { uint2 w = raw_at(s_0_1e0, sh_0_1e0, (v34 * 32u)); uint3 q0 = view_dword3(w, 0u); v53=q0.x; v54=q0.y; v55=q0.z; } // 000bfc
                            { uint2 w = raw_at(s_0_1e0, sh_0_1e0, (v34 * 32u + 12u)); uint3 q0 = view_dword3(w, 0u); v43=q0.x; v44=q0.y; v45=q0.z; } // 000c04
                            v40 = asuint(mul_legacy(asfloat(v54), asfloat(v44))); // 000c10
                            v40 = asuint(fmad(asfloat(v53), asfloat(v43), asfloat(v40))); // 000c14
                            v40 = asuint(fmad(asfloat(v55), asfloat(v45), asfloat(v40))); // 000c18
                            v41 = asuint(fmad(asfloat(v44), fneg(asfloat(v40)), asfloat(v54))); // 000c1c
                            v47 = asuint(fmad(asfloat(v43), fneg(asfloat(v40)), asfloat(v53))); // 000c24
                            v40 = asuint(fmad(asfloat(v45), fneg(asfloat(v40)), asfloat(v55))); // 000c2c
                            v46 = asuint(mul_legacy(asfloat(v41), asfloat(v41))); // 000c34
                            v46 = asuint(fmad(asfloat(v47), asfloat(v47), asfloat(v46))); // 000c38
                            v46 = asuint(fmad(asfloat(v40), asfloat(v40), asfloat(v46))); // 000c3c
                            v48 = asuint(rsq_(asfloat(v46))); // 000c40
                            v49 = asuint(mul_legacy(asfloat(v47), asfloat(v48))); // 000c44
                            v47 = asuint(mul_legacy(asfloat(v45), asfloat(v53))); // 000c48
                            v46 = asuint(mul_legacy(asfloat(v41), asfloat(v48))); // 000c4c
                            v41 = asuint(mul_legacy(asfloat(v44), asfloat(v55))); // 000c50
                            v40 = asuint(mul_legacy(asfloat(v40), asfloat(v48))); // 000c54
                            v47 = asuint(fmad(asfloat(v43), asfloat(v55), fneg(asfloat(v47)))); // 000c58
                            v41 = asuint(fmad(asfloat(v45), asfloat(v54), fneg(asfloat(v41)))); // 000c60
                            v54 = asuint(mul_legacy(asfloat(v43), asfloat(v54))); // 000c68
                            v48 = asuint(mul_legacy(asfloat(v47), asfloat(v47))); // 000c6c
                            v53 = asuint(fmad(asfloat(v44), asfloat(v53), fneg(asfloat(v54)))); // 000c70
                            v48 = asuint(fmad(asfloat(v41), asfloat(v41), asfloat(v48))); // 000c78
                            v48 = asuint(fmad(asfloat(v53), asfloat(v53), asfloat(v48))); // 000c7c
                            v54 = asuint(rsq_(asfloat(v48))); // 000c80
                            v48 = asuint(mul_legacy(asfloat(v41), asfloat(v54))); // 000c84
                            v47 = asuint(mul_legacy(asfloat(v47), asfloat(v54))); // 000c88
                            v41 = asuint(mul_legacy(asfloat(v53), asfloat(v54))); // 000c8c
                            ex = (1.0f > asfloat(v42)); // 000c90
                            if (ex) { // 000c94
                                { uint2 w = cbv_off(cb_0_840, 0x00000038u); uint2 q0 = view_dword2(w, 0u); s32=q0.x; s33=q0.y; } // 000c98
                                s0 = 0x00000000u; // 000ca8
                                s1 = 0x00c00000u; // 000cac
                                s2 = 0x18500000u; // 000cb4
                                s3 = 0x00000000u; // 000cbc
                                v42 = asuint(fsub(1.0f, asfloat(v42))); // 000cc0
                                v50 = asuint(mul_legacy(asfloat(s33), asfloat(v3))); // 000cc8
                                v51 = asuint(mul_legacy(asfloat(s33), asfloat(v4))); // 000ccc
                                { float4 t = tex(s_0_2c0).SampleLevel(samp_0, float2(asfloat(v50), asfloat(v51)), 0.0f); v50 = asuint(t.x); v51 = asuint(t.y); } // 000cd0
                                v51 = asuint(fmad(asfloat(v51), 2.0f, -1.0f)); // 000ce0
                                v50 = asuint(fmad(asfloat(v50), 2.0f, -1.0f)); // 000ce8
                                v51 = asuint(mul_legacy(asfloat(s32), asfloat(v51))); // 000cf0
                                v50 = asuint(mul_legacy(asfloat(s32), asfloat(v50))); // 000cf4
                                v52 = asuint(mul_legacy(asfloat(v51), asfloat(v47))); // 000cf8
                                v53 = asuint(mul_legacy(asfloat(v51), asfloat(v48))); // 000cfc
                                v51 = asuint(mul_legacy(asfloat(v51), asfloat(v41))); // 000d00
                                v52 = asuint(fmad(asfloat(v50), asfloat(v46), asfloat(v52))); // 000d04
                                v53 = asuint(fmad(asfloat(v50), asfloat(v49), asfloat(v53))); // 000d08
                                v51 = asuint(fmad(asfloat(v50), asfloat(v40), asfloat(v51))); // 000d0c
                                v54 = asuint(fmad(asfloat(v52), asfloat(v42), asfloat(v11))); // 000d10
                                v50 = asuint(fmad(asfloat(v53), asfloat(v42), asfloat(v10))); // 000d18
                                v42 = asuint(fmad(asfloat(v51), asfloat(v42), asfloat(v9))); // 000d20
                                v52 = asuint(mul_legacy(asfloat(v54), asfloat(v54))); // 000d28
                                v52 = asuint(fmad(asfloat(v50), asfloat(v50), asfloat(v52))); // 000d2c
                                v52 = asuint(fmad(asfloat(v42), asfloat(v42), asfloat(v52))); // 000d30
                                v53 = asuint(rsq_(asfloat(v52))); // 000d34
                                v52 = asuint(mul_legacy(asfloat(v50), asfloat(v53))); // 000d38
                                v51 = asuint(mul_legacy(asfloat(v54), asfloat(v53))); // 000d3c
                                v50 = asuint(mul_legacy(asfloat(v42), asfloat(v53))); // 000d40
                            }
                        }
                        ex = m28; // 000d44
                        v38 = asuint(fsub(asfloat(v38), asfloat(v51))); // 000d48
                        v36 = asuint(fsub(asfloat(v36), asfloat(v52))); // 000d4c
                        v22 = asuint(fsub(asfloat(v22), asfloat(v50))); // 000d50
                        vcc = (0x000007ffu != v34); // 000d54
                        m0 = (asfloat(0x3ca0a0a1u) < asfloat(v8)); // 000d5c
                        v51 = asuint(fmad(asfloat(v38), asfloat(v37), asfloat(v51))); // 000d68
                        v52 = asuint(fmad(asfloat(v36), asfloat(v37), asfloat(v52))); // 000d6c
                        v50 = asuint(fmad(asfloat(v22), asfloat(v37), asfloat(v50))); // 000d70
                        v34 = (0x00000001u | v16); // 000d74
                        m0 = and(m0, vcc); // 000d78
                        v36 = asuint(mul_legacy(asfloat(v51), asfloat(v51))); // 000d7c
                        v36 = asuint(fmad(asfloat(v52), asfloat(v52), asfloat(v36))); // 000d80
                        v36 = asuint(fmad(asfloat(v50), asfloat(v50), asfloat(v36))); // 000d84
                        v22 = asuint(rsq_(asfloat(v36))); // 000d88
                        v36 = asuint(mul_legacy(asfloat(v22), asfloat(v52))); // 000d8c
                        v38 = asuint(mul_legacy(asfloat(v22), asfloat(v51))); // 000d90
                        v22 = asuint(mul_legacy(asfloat(v22), asfloat(v50))); // 000d94
                        m8 = true; ex = m0; // 000d98
                        if (ex) { // 000d9c
                            v4 = asuint(fmad(asfloat(v4), 2.0f, -1.0f)); // 000da0
                            v3 = asuint(fmad(asfloat(v3), 2.0f, -1.0f)); // 000da8
                            { uint2 w = cbv_off(cb_0_840, 0x00000050u); uint4 q0 = view_dword4(w, 0u); s0=q0.x; s1=q0.y; s2=q0.z; s3=q0.w; } // 000db4
                            v34 = (0x00000805u | v16); // 000dbc
                            { uint2 w = cbv_off(cb_0_840, 0x00000040u); s10 = view_dword(w, 0u); } // 000dc4
                            v35 = asuint(mul_legacy(asfloat(v4), asfloat(v4))); // 000dcc
                            v42 = asuint(mul_legacy(asfloat(v46), asfloat(v3))); // 000dd0
                            v16 = asuint(mul_legacy(asfloat(v49), asfloat(v3))); // 000dd4
                            v35 = asuint(fmad(asfloat(v3), asfloat(v3), asfloat(v35))); // 000dd8
                            v42 = asuint(fmad(asfloat(v47), asfloat(v4), asfloat(v42))); // 000ddc
                            v3 = asuint(mul_legacy(asfloat(v40), asfloat(v3))); // 000de0
                            v16 = asuint(fmad(asfloat(v48), asfloat(v4), asfloat(v16))); // 000de4
                            v35 = asuint(sqrt_(asfloat(v35))); // 000de8
                            v46 = asuint(mul_legacy(asfloat(v42), asfloat(v42))); // 000dec
                            v3 = asuint(fmad(asfloat(v41), asfloat(v4), asfloat(v3))); // 000df0
                            v46 = asuint(fmad(asfloat(v16), asfloat(v16), asfloat(v46))); // 000df4
                            v35 = asuint(saturate(mul_legacy(asfloat(s0), asfloat(v35)))); // 000dfc
                            v46 = asuint(fmad(asfloat(v3), asfloat(v3), asfloat(v46))); // 000e04
                            v35 = asuint(log2_(asfloat(v35))); // 000e08
                            v4 = asuint(rsq_(asfloat(v46))); // 000e0c
                            v35 = asuint(mul_legacy(asfloat(s2), asfloat(v35))); // 000e10
                            v16 = asuint(fmad(fneg(asfloat(v16)), asfloat(v4), fneg(asfloat(v43)))); // 000e14
                            v35 = asuint(exp2_(asfloat(v35))); // 000e1c
                            v3 = asuint(fmad(fneg(asfloat(v3)), asfloat(v4), fneg(asfloat(v45)))); // 000e20
                            v40 = asuint(mul_legacy(asfloat(s1), asfloat(v16))); // 000e28
                            v43 = asuint(fmad(asfloat(s1), asfloat(v16), asfloat(v43))); // 000e2c
                            v16 = asuint(fmad(fneg(asfloat(v42)), asfloat(v4), fneg(asfloat(v44)))); // 000e30
                            v4 = asuint(mul_legacy(asfloat(s1), asfloat(v3))); // 000e38
                            v45 = asuint(fmad(asfloat(s1), asfloat(v3), asfloat(v45))); // 000e3c
                            v43 = asuint(fmad(fneg(asfloat(v35)), asfloat(v40), asfloat(v43))); // 000e40
                            v40 = asuint(mul_legacy(asfloat(s1), asfloat(v16))); // 000e48
                            v44 = asuint(fmad(asfloat(s1), asfloat(v16), asfloat(v44))); // 000e4c
                            v45 = asuint(fmad(fneg(asfloat(v35)), asfloat(v4), asfloat(v45))); // 000e50
                            v44 = asuint(fmad(fneg(asfloat(v35)), asfloat(v40), asfloat(v44))); // 000e58
                            v35 = s10; // 000e60
                            v16 = asuint(mul_legacy(asfloat(v44), asfloat(v44))); // 000e64
                            v16 = asuint(fmad(asfloat(v43), asfloat(v43), asfloat(v16))); // 000e68
                            v16 = asuint(fmad(asfloat(v45), asfloat(v45), asfloat(v16))); // 000e6c
                            v16 = asuint(rsq_(asfloat(v16))); // 000e70
                            v4 = asuint(fmad(asfloat(v43), asfloat(v16), fneg(asfloat(v10)))); // 000e74
                            v3 = asuint(fmad(asfloat(v45), asfloat(v16), fneg(asfloat(v9)))); // 000e7c
                            v10 = asuint(fmad(asfloat(v4), asfloat(v8), asfloat(v10))); // 000e84
                            v4 = asuint(fmad(asfloat(v44), asfloat(v16), fneg(asfloat(v11)))); // 000e88
                            v9 = asuint(fmad(asfloat(v3), asfloat(v8), asfloat(v9))); // 000e90
                            v11 = asuint(fmad(asfloat(v4), asfloat(v8), asfloat(v11))); // 000e94
                            v4 = asuint(mul_legacy(asfloat(v11), asfloat(v11))); // 000e98
                            v4 = asuint(fmad(asfloat(v10), asfloat(v10), asfloat(v4))); // 000e9c
                            v4 = asuint(fmad(asfloat(v9), asfloat(v9), asfloat(v4))); // 000ea0
                            v4 = asuint(rsq_(asfloat(v4))); // 000ea4
                            v10 = asuint(mul_legacy(asfloat(v10), asfloat(v4))); // 000ea8
                            v11 = asuint(mul_legacy(asfloat(v11), asfloat(v4))); // 000eac
                            v9 = asuint(mul_legacy(asfloat(v9), asfloat(v4))); // 000eb0
                        }
                        ex = m8; // 000eb4
                        v16 = v34; // 000eb8
                        v44 = v37; // 000ebc
                        v34 = 0x00000000u; // 000ec0
                    }
                    ex = m22; // 000ec4
                    v3 = 0x00000000u; // 000ec8
                }
                ex = and(m20, !ex); // 000ecc
                if (ex) { // 000ed0
                    v3 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v40))); // 000ed8
                    vcc = (0x00000000u != v5); // 000ee0
                    v16 = (0x00000010u | v16); // 000ee4
                    v39 = 0x00000000u; // 000ee8
                    m0 = true; // 000eec
                    v4 = uint(asfloat(v3)); // 000ef0
                    v3 = select(vcc, v37, 0x00000000u); // 000ef4
                    v4 = ((v4 & 0x00000080u) | v5); // 000ef8
                    ex = (0x00000000u != v4); // 000f04
                    uint _t26 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v8))); // 000f08
                    uint _t27 = uint(asfloat(_t26)); // 000f10
                    uint _t28 = bfe_u32(_t27, 0x00000006u, 0x00000001u); // 000f14
                    v4 = select(ex, _t27, v4);
                    v39 = select(ex, _t28, v39);
                    ex = m0; // 000f1c
                    v44 = 0x00000000u; // 000f20
                    m0 = true; ex = vcc; // 000f24
                    uint _t29 = asuint(fsub(asfloat(v38), asfloat(v11))); // 000f2c
                    uint _t30 = asuint(fsub(asfloat(v36), asfloat(v10))); // 000f30
                    uint _t31 = asuint(fsub(asfloat(v22), asfloat(v9))); // 000f34
                    uint _t32 = v37; // 000f38
                    uint _t33 = asuint(fmad(asfloat(v3), asfloat(_t29), asfloat(v11))); // 000f3c
                    uint _t34 = asuint(fmad(asfloat(v3), asfloat(_t30), asfloat(v10))); // 000f44
                    uint _t35 = asuint(fmad(asfloat(v3), asfloat(_t31), asfloat(v9))); // 000f4c
                    uint _t36 = asuint(mul_legacy(asfloat(_t33), asfloat(_t33))); // 000f54
                    uint _t37 = asuint(fmad(asfloat(_t34), asfloat(_t34), asfloat(_t36))); // 000f58
                    uint _t38 = asuint(fmad(asfloat(_t35), asfloat(_t35), asfloat(_t37))); // 000f5c
                    uint _t39 = asuint(rsq_(asfloat(_t38))); // 000f60
                    uint _t40 = asuint(mul_legacy(asfloat(_t39), asfloat(_t34))); // 000f64
                    uint _t41 = asuint(mul_legacy(asfloat(_t39), asfloat(_t33))); // 000f68
                    uint _t42 = asuint(mul_legacy(asfloat(_t39), asfloat(_t35))); // 000f6c
                    v3 = select(ex, _t35, v3);
                    v4 = select(ex, _t33, v4);
                    v8 = select(ex, _t34, v8);
                    v22 = select(ex, _t42, v22);
                    v34 = select(ex, _t38, v34);
                    v36 = select(ex, _t40, v36);
                    v38 = select(ex, _t41, v38);
                    v44 = select(ex, _t32, v44);
                    ex = m0; // 000f70
                    v34 = 0x00000000u; // 000f74
                    v3 = v43; // 000f78
                }
                ex = m20; // 000f7c
                v4 = ((v16 & 0x00000400u) | v5); // 000f80
                m0 = (0x00000000u != v39); // 000f8c
                vcc = (0x00000000u != v4); // 000f94
                m0 = and(vcc, m0); // 000f98
                ex = m0; m0 = true; // 000f9c
                uint _t43 = asuint(fsub(asfloat(v38), asfloat(v11))); // 000fa4
                uint _t44 = asuint(fsub(asfloat(v36), asfloat(v10))); // 000fa8
                uint _t45 = asuint(fsub(asfloat(v22), asfloat(v9))); // 000fac
                uint _t46 = asuint(fmad(asfloat(v44), asfloat(_t43), asfloat(v11))); // 000fb0
                uint _t47 = asuint(fmad(asfloat(v44), asfloat(_t44), asfloat(v10))); // 000fb4
                uint _t48 = asuint(fmad(asfloat(v44), asfloat(_t45), asfloat(v9))); // 000fb8
                uint _t49 = asuint(mul_legacy(asfloat(_t46), asfloat(_t46))); // 000fbc
                uint _t50 = asuint(fmad(asfloat(_t47), asfloat(_t47), asfloat(_t49))); // 000fc0
                uint _t51 = asuint(fmad(asfloat(_t48), asfloat(_t48), asfloat(_t50))); // 000fc4
                uint _t52 = asuint(rsq_(asfloat(_t51))); // 000fc8
                uint _t53 = asuint(mul_legacy(asfloat(_t52), asfloat(_t47))); // 000fcc
                uint _t54 = asuint(mul_legacy(asfloat(_t52), asfloat(_t46))); // 000fd0
                uint _t55 = asuint(mul_legacy(asfloat(_t52), asfloat(_t48))); // 000fd4
                v4 = select(ex, _t52, v4);
                v5 = select(ex, _t44, v5);
                v8 = select(ex, _t51, v8);
                v9 = select(ex, _t55, v9);
                v10 = select(ex, _t53, v10);
                v11 = select(ex, _t54, v11);
                v22 = select(ex, _t45, v22);
            }
            ex = m26; // 000fd8
            v36 = v3; // 000fdc
        }
        ex = m24; // 000fe0
        v3 = 0x00000000u; // 000fe4
        v22 = (0x00000007u & v12); // 000fe8
        m66 = true; // 000fec
        v4 = v3; // 000ff0
        v5 = v3; // 000ff4
        v8 = v3; // 000ff8
        ex = (0x00000007u != v22); // 000ffc
        b_1000 = ex; // 001000
        if (b_1000) {
            v3 = (0x00000490u & v16); // 00100c
            m68 = true; // 001014
            ex = (0x00000000u == v3); // 001018
            b_101c = ex; // 00101c
            if (b_101c) {
                m82 = true; // 001028
                { uint2 w = raw_const(s_1_0, sh_1_0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s0=q0.x; s1=q0.y; s2=q0.z; s3=q0.w; } // 001030
                v3 = asuint(mul_legacy(asfloat(s1), asfloat(v11))); // 00103c
                v3 = asuint(fmad(asfloat(v10), fneg(asfloat(s0)), fneg(asfloat(v3)))); // 001040
                v3 = asuint(fmad(fneg(asfloat(v9)), asfloat(s2), asfloat(v3))); // 001048
                v37 = asuint(fadd(asfloat(0x3c23d70au), asfloat(v3))); // 001050
                v3 = 0x00000000u; // 001058
                v4 = v3; // 00105c
                v5 = v3; // 001060
                v8 = v3; // 001064
                ex = (0.0f <= asfloat(v37)); // 001068
                b_106c = ex; // 00106c
                if (b_106c) {
                    { float4 t = tex(s_0_4a0).Load(int3(int(v21), int(v20), 0)); v3 = asuint(t.x); } // 00107c
                    { uint2 w = raw_const(s_1_80, sh_1_80, 0x00000008u); s8 = view_dword(w, 0u); } // 001094
                    v4 = (v16 >> (0x00000006u & 31u)); // 00109c
                    vcc = (0.0f == asfloat(v35)); // 0010a0
                    v8 = 0x3f800000u; // 0010a4
                    v4 = (0x00000001u & v4); // 0010a8
                    { uint2 w = cbv_off(cb_1_120, 0x00000030u); uint4 q0 = view_dword4(w, 0u); s60=q0.x; s61=q0.y; s62=q0.z; s63=q0.w; } // 0010b0
                    m0 = (0x00000001u == v4); // 0010bc
                    vcc = and(vcc, m0); // 0010c4
                    v3 = asuint(fsub(asfloat(v33), asfloat(v3))); // 0010cc
                    v3 = asuint(rcp_(asfloat(v3))); // 0010d0
                    v3 = asuint(mul_legacy(asfloat(s8), asfloat(v3))); // 0010d4
                    v33 = select(vcc, v3, v2); // 0010d8
                    vcc = !m78; // 0010dc
                    v37 = asuint(fmad(asfloat(v33), asfloat(v26), asfloat(s60))); // 0010e4
                    v38 = asuint(fmad(asfloat(v33), asfloat(v24), asfloat(s61))); // 0010ec
                    v39 = asuint(fmad(asfloat(v33), asfloat(v25), asfloat(s62))); // 0010f4
                    if (vcc) { // 0010fc
                        v3 = 0x00000000u; // 001110
                        v41 = 0x3f800000u; // 001114
                        { uint2 w = raw_const(s_0_120, sh_0_120, 0x00000244u); uint2 q0 = view_dword2(w, 0u); s16=q0.x; s17=q0.y; } // 00111c
                        { uint2 w = cbv_off(cb_1_e0, 0x00000210u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; uint4 q4 = view_dword4(w, 4u); s12=q4.x; s13=q4.y; s14=q4.z; s15=q4.w; } // 001124
                        { uint2 w = cbv_off(cb_1_e0, 0x00000230u); uint4 q0 = view_dword4(w, 0u); s0=q0.x; s1=q0.y; s2=q0.z; s3=q0.w; } // 00112c
                        v4 = asuint(mul_legacy(asfloat(s8), asfloat(v37))); // 001138
                        v5 = asuint(mul_legacy(asfloat(s12), asfloat(v37))); // 00113c
                        v8 = asuint(mul_legacy(asfloat(s0), asfloat(v37))); // 001140
                        v4 = asuint(fmad(asfloat(s9), asfloat(v38), asfloat(v4))); // 001144
                        v5 = asuint(fmad(asfloat(s13), asfloat(v38), asfloat(v5))); // 001148
                        v8 = asuint(fmad(asfloat(s1), asfloat(v38), asfloat(v8))); // 00114c
                        v4 = asuint(fmad(asfloat(s10), asfloat(v39), asfloat(v4))); // 001150
                        v5 = asuint(fmad(asfloat(s14), asfloat(v39), asfloat(v5))); // 001154
                        v8 = asuint(fmad(asfloat(s2), asfloat(v39), asfloat(v8))); // 001158
                        v35 = asuint(fadd(asfloat(s11), asfloat(v4))); // 00115c
                        v40 = asuint(fadd(asfloat(s15), asfloat(v5))); // 001160
                        v8 = asuint(fadd(asfloat(s3), asfloat(v8))); // 001164
                        v4 = asuint(fmad(asfloat(v35), 2.0f, -1.0f)); // 001168
                        v5 = asuint(fmad(asfloat(v40), 2.0f, -1.0f)); // 001170
                        m0 = (abs(asfloat(v4)) <= 1.0f); // 00117c
                        m2 = (abs(asfloat(v5)) <= 1.0f); // 001184
                        v42 = (0x7fffffffu & v4); // 00118c
                        v43 = (0x7fffffffu & v5); // 001194
                        v4 = v3; // 00119c
                        v5 = v3; // 0011a0
                        m0 = and(m0, m2); // 0011a4
                        m18 = true; ex = m0; // 0011a8
                        if (ex) { // 0011ac
                            v5 = 0x3f800000u; // 0011b8
                            s0 = 0x00000092u; // 0011bc
                            s1 = 0x00c00000u; // 0011c0
                            s2 = 0x14500000u; // 0011c8
                            s3 = 0x00000000u; // 0011d0
                            { float4 t = tex(s_0_4e0).SampleLevel(samp_1, float2(asfloat(v35), asfloat(v40)), asfloat(v5)); v3 = asuint(t.x); v4 = asuint(t.y); v5 = asuint(t.z); } // 0011d8
                            v35 = asuint(vmax(asfloat(v42), asfloat(v43))); // 0011e4
                            v35 = asuint(fadd(asfloat(0xbf666666u), asfloat(v35))); // 0011e8
                            v41 = asuint(saturate(mul_legacy(asfloat(0x41200000u), asfloat(v35)))); // 0011f0
                        }
                        ex = m18; // 0011fc
                        v3 = asuint(fmad(asfloat(v4), asfloat(v8), fneg(asfloat(v3)))); // 001204
                        v3 = asuint(vmax(0.0f, asfloat(v3))); // 00120c
                        v3 = asuint(vmin(asfloat(v5), asfloat(v3))); // 001210
                        v3 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v3))); // 001214
                        v3 = asuint(exp2_(asfloat(v3))); // 00121c
                        v8 = asuint(saturate(fadd(asfloat(v3), asfloat(s17)))); // 001220
                        v3 = asuint(fsub(asfloat(s16), asfloat(v8))); // 001228
                        v8 = asuint(fmad(asfloat(v3), asfloat(v41), asfloat(v8))); // 00122c
                    }
                    v41 = uint(int(asfloat(v28))); // 001240
                    v40 = uint(int(asfloat(v23))); // 001244
                    v42 = 0x00000000u; // 001248
                    v28 = asuint(mul_legacy(asfloat(v33), asfloat(v30))); // 001254
                    v4 = (0x0000003fu & v41); // 001258
                    v3 = (0x0000003fu & v40); // 00125c
                    m0 = (0.0f < asfloat(v36)); // 001260
                    vcc = (0x00000000u == v22); // 001268
                    v36 = asuint(mul_legacy(asfloat(v33), asfloat(v31))); // 00126c
                    v31 = asuint(mul_legacy(asfloat(v33), asfloat(v32))); // 001270
                    { uint2 w = raw_const(s_0_140, sh_0_140, 0x000005f0u); s62 = view_dword(w, 0u); } // 001278
                    { float4 t = tex_array(s_0_5e0).Load(int4(int(v3), int(v4), int(v42), 0)); v3 = asuint(t.x); } // 001280
                    s2 = s62 & 0x0000003fu; scc = (s2 != 0u); // 001290
                    v4 = asuint(float(s2 & 0xffu)); // 001294
                    { uint2 w = cbv_off(cb_1_e0, 0x00000088u); uint2 q0 = view_dword2(w, 0u); s60=q0.x; s61=q0.y; } // 001298
                    { uint2 w = cbv_off(cb_1_e0, 0x000001c4u); s2 = view_dword(w, 0u); } // 0012a0
                    scc = (s2 != 0x00000000u); // 0012ac
                    m72 = select(scc, true, false); // 0012b0
                    scc = (s60 != 0x00000000u); // 0012b4
                    m84 = select(scc, true, false); // 0012b8
                    m2 = and(vcc, m0); // 0012bc
                    v3 = asuint(fmad(asfloat(0x3f1e377au), asfloat(v4), asfloat(v3))); // 0012c4
                    v4 = v42; // 0012cc
                    v23 = asuint(fract_(asfloat(v3))); // 0012d0
                    v5 = asuint(trunc_(asfloat(v23))); // 0012d4
                    v3 = asuint(fsub(asfloat(v23), asfloat(v5))); // 0012d8
                    v30 = asuint(sin_turns(asfloat(v3))); // 0012dc
                    v35 = asuint(cos_turns(asfloat(v3))); // 0012e0
                    ex = m2; m2 = true; // 0012e4
                    if (ex) { // 0012e8
                        { uint2 w = raw_at(s_0_260, sh_0_260, (v29 * 48u + 12u)); v3 = view_dword(w, 0u); } // 001300
                        v3 = (v3 >> (0x00000010u & 31u)); // 00130c
                        { uint2 w = raw_at(s_0_60, sh_0_60, (v3 * 32u + 24u)); v3 = view_dword(w, 0u); } // 001310
                        v5 = (0x00300000u & v3); // 00131c
                        v4 = bfe_u32(v3, 0x00000014u, 0x00000001u); // 001324
                        vcc = (0x00200000u == v5); // 00132c
                        v42 = select(vcc, 0x00000001u, 0x00000000u); // 001334
                    }
                    ex = m2; // 00133c
                    v3 = 0x3f800000u; // 001348
                    v32 = 0x00000000u; // 00134c
                    m2 = (0x00000000u != v4); // 001350
                    v4 = v3; // 001358
                    v5 = v3; // 00135c
                    v29 = v32; // 001360
                    { uint2 w = cbv_off(cb_1_e0, 0x0000003cu); s8 = view_dword(w, 0u); } // 001368
                    scc = (s8 != 0x00000000u); // 001374
                    if (scc) { // 001378
                        v3 = asuint(mul_legacy(asfloat(v11), asfloat(v24))); // 001384
                        v4 = asuint(mul_legacy(asfloat(s90), 0.5f)); // 001388
                        v5 = asuint(mul_legacy(asfloat(s90), -0.5f)); // 001390
                        vcc = (0x00000006u != v27); // 001398
                        m14 = (0x00000000u != v42); // 00139c
                        v3 = asuint(fmad(asfloat(v10), fneg(asfloat(v26)), fneg(asfloat(v3)))); // 0013a4
                        v3 = asuint(fmad(fneg(asfloat(v9)), asfloat(v25), asfloat(v3))); // 0013ac
                        v3 = asuint(mul_legacy(asfloat(v3), asfloat(v34))); // 0013b4
                        { uint2 w = cbv_off(cb_1_e0, 0x00000060u); uint4 q0 = view_dword4(w, 0u); s52=q0.x; s53=q0.y; s54=q0.z; s55=q0.w; } // 0013bc
                        { uint2 w = cbv_off(cb_1_e0, 0x00000090u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; uint4 q8 = view_dword4(w, 8u); s24=q8.x; s25=q8.y; s26=q8.z; s27=q8.w; uint4 q12 = view_dword4(w, 12u); s28=q12.x; s29=q12.y; s30=q12.z; s31=q12.w; } // 0013c4
                        { uint2 w = cbv_off(cb_1_e0, 0x000000d0u); uint4 q0 = view_dword4(w, 0u); s32=q0.x; s33=q0.y; s34=q0.z; s35=q0.w; uint4 q4 = view_dword4(w, 4u); s36=q4.x; s37=q4.y; s38=q4.z; s39=q4.w; uint4 q8 = view_dword4(w, 8u); s40=q8.x; s41=q8.y; s42=q8.z; s43=q8.w; uint4 q12 = view_dword4(w, 12u); s44=q12.x; s45=q12.y; s46=q12.z; s47=q12.w; } // 0013cc
                        { uint2 w = cbv_off(cb_1_e0, 0x00000150u); uint4 q0 = view_dword4(w, 0u); s48=q0.x; s49=q0.y; s50=q0.z; s51=q0.w; } // 0013d4
                        v3 = asuint(med3_f32(asfloat(v3), asfloat(v5), asfloat(v4))); // 0013dc
                        v4 = asuint(fmul(vmin(abs(asfloat(v34)), asfloat(v4)), 0.5f)); // 0013e4
                        v25 = select(vcc, v4, 0x00000000u); // 0013ec
                        vcc = m72; // 0013f0
                        v25 = asuint(fmad(asfloat(0x3fc00000u), abs(asfloat(v3)), asfloat(v25))); // 0013f4
                        v3 = asuint(fmad(fneg(asfloat(s71)), asfloat(v23), 0.5f)); // 001400
                        v29 = s52; // 00140c
                        v26 = asuint(fmad(asfloat(s16), asfloat(v28), asfloat(s32))); // 001410
                        v32 = asuint(fmad(asfloat(s17), asfloat(v36), asfloat(s33))); // 001418
                        v4 = asuint(fmad(asfloat(s52), fneg(asfloat(s50)), asfloat(v3))); // 001420
                        v5 = asuint(fmad(asfloat(s53), fneg(asfloat(s50)), asfloat(v3))); // 001428
                        v24 = asuint(fmad(asfloat(s54), fneg(asfloat(s50)), asfloat(v3))); // 001430
                        v27 = asuint(fmad(asfloat(s18), asfloat(v31), asfloat(s34))); // 001438
                        v3 = asuint(vmax(abs(asfloat(v26)), abs(asfloat(v32)))); // 001440
                        v54 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(s51))); // 001448
                        if (vcc) { // 001454
                            v34 = asuint(fadd(-0.5f, asfloat(v27))); // 001458
                            v34 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v34)))); // 00145c
                            v34 = asuint(vmax(0.0f, asfloat(v34))); // 001468
                            v34 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v34))); // 00146c
                            v3 = asuint(vmax(asfloat(v34), asfloat(v3))); // 001474
                        }
                        v45 = 0x00000008u; // 001478
                        m12 = true; // 00147c
                        ex = (asfloat(v3) < asfloat(v4)); // 001480
                        if (ex) { // 001484
                            v4 = 0xffffffffu; // 001490
                            { uint2 w = raw_const(s_0_140, sh_0_140, 0x0000052cu); s8 = view_dword(w, 0u); } // 001498
                            scc = (s8 != 0x3f800000u); // 0014a4
                            if (scc) { // 0014a8
                                v4 = uint(asfloat(s64)); // 0014ac
                                v4 = (v4 * v41); // 0014b8
                                v4 = (v4 + v40); // 0014c0
                                v34 = (v4 >> (0x00000005u & 31u)); // 0014c4
                                v4 = (0x00000001u << (v4 & 31u)); // 0014c8
                                { uint2 w = raw_at(s_0_220, sh_0_220, (v34 * 4u)); v34 = view_dword(w, 0u); } // 0014d4
                                v4 = (v4 & v34); // 0014e0
                                vcc = (0x00000000u != v4); // 0014e4
                                v4 = select(vcc, 0xffffffffu, 0x00000000u); // 0014e8
                            }
                            vcc = (0xffffffffu == v4); // 0014f0
                            v45 = select(vcc, 0x00000009u, 0x00000008u); // 0014f4
                        }
                        ex = m12; // 0014fc
                        v34 = asuint(fmad(asfloat(s20), asfloat(v28), asfloat(s36))); // 001500
                        v41 = asuint(fmad(asfloat(s21), asfloat(v36), asfloat(s37))); // 001508
                        v40 = asuint(fmad(asfloat(s22), asfloat(v31), asfloat(s38))); // 001510
                        vcc = m72; // 001518
                        v4 = asuint(vmax(abs(asfloat(v34)), abs(asfloat(v41)))); // 00151c
                        if (vcc) { // 001524
                            v42 = asuint(fadd(-0.5f, asfloat(v40))); // 001528
                            v42 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v42)))); // 00152c
                            v42 = asuint(vmax(0.0f, asfloat(v42))); // 001538
                            v42 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v42))); // 00153c
                            v4 = asuint(vmax(asfloat(v42), asfloat(v4))); // 001544
                        }
                        v46 = (0x00000002u | v45); // 001548
                        vcc = (asfloat(v4) < asfloat(v5)); // 00154c
                        v42 = asuint(fmad(asfloat(s24), asfloat(v28), asfloat(s40))); // 001550
                        v44 = asuint(fmad(asfloat(s25), asfloat(v36), asfloat(s41))); // 001558
                        v43 = asuint(fmad(asfloat(s26), asfloat(v31), asfloat(s42))); // 001560
                        v46 = select(vcc, v46, v45); // 001568
                        vcc = m72; // 00156c
                        v5 = asuint(vmax(abs(asfloat(v42)), abs(asfloat(v44)))); // 001570
                        if (vcc) { // 001578
                            v45 = asuint(fadd(-0.5f, asfloat(v43))); // 00157c
                            v45 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v45)))); // 001580
                            v45 = asuint(vmax(0.0f, asfloat(v45))); // 00158c
                            v45 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v45))); // 001590
                            v5 = asuint(vmax(asfloat(v45), asfloat(v5))); // 001598
                        }
                        v45 = s46; // 00159c
                        v36 = asuint(fmad(asfloat(s29), asfloat(v36), asfloat(s45))); // 0015a0
                        v28 = asuint(fmad(asfloat(s28), asfloat(v28), asfloat(s44))); // 0015a8
                        vcc = (asfloat(v5) < asfloat(v24)); // 0015b0
                        v47 = (0x00000004u | v46); // 0015b4
                        v45 = asuint(fmad(asfloat(s30), asfloat(v31), asfloat(v45))); // 0015b8
                        v24 = asuint(vmax(abs(asfloat(v28)), abs(asfloat(v36)))); // 0015bc
                        v46 = select(vcc, v47, v46); // 0015c4
                        vcc = m72; // 0015c8
                        if (vcc) { // 0015cc
                            v31 = asuint(fadd(-0.5f, asfloat(v45))); // 0015d0
                            v31 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v31)))); // 0015d4
                            v31 = asuint(vmax(0.0f, asfloat(v31))); // 0015e0
                            v31 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v31))); // 0015e4
                            v24 = asuint(vmax(asfloat(v31), asfloat(v24))); // 0015ec
                        }
                        v46 = firstbitlow(v46); // 001600
                        v49 = asuint(fadd(asfloat(0xc20c0000u), asfloat(v33))); // 001604
                        v53 = asuint(rcp_(asfloat(s48))); // 00160c
                        v31 = (0x00000009u + v46); // 001610
                        v48 = asuint(float(int(v46))); // 001614
                        v49 = asuint(saturate(mul_legacy(asfloat(0xbd4ccccdu), asfloat(v49)))); // 001618
                        m12 = (0x00000003u == v46); // 001624
                        v50 = asuint(fadd(asfloat(v48), asfloat(v48))); // 00162c
                        v49 = asuint(fmad(asfloat(v50), asfloat(v49), 1.0f)); // 001630
                        { uint2 w = raw_const(s_1_0, sh_1_0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s28=q0.x; s29=q0.y; s30=q0.z; s31=q0.w; } // 00163c
                        { uint2 w = cbv_off(cb_1_e0, (v31 * 16u + 8u)); v47 = view_dword(w, 0u); } // 001644
                        { uint2 w = cbv_off(cb_1_e0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; } // 00164c
                        { uint2 w = cbv_off(cb_1_e0, 0x00000130u); uint4 q0 = view_dword4(w, 0u); s24=q0.x; s25=q0.y; s26=q0.z; s27=q0.w; } // 001654
                        m8 = (0x00000001u == v46); // 001660
                        m10 = (0x00000002u == v46); // 001668
                        v32 = select(m8, v41, v32); // 001670
                        v26 = select(m8, v34, v26); // 001678
                        v27 = select(m8, v40, v27); // 001680
                        v34 = asuint(rcp_(asfloat(v49))); // 001688
                        v32 = select(m10, v44, v32); // 00168c
                        v26 = select(m10, v42, v26); // 001694
                        v27 = select(m10, v43, v27); // 00169c
                        v42 = asuint(fadd(0.5f, asfloat(v48))); // 0016a4
                        v32 = select(m12, v36, v32); // 0016a8
                        v31 = asuint(mul_legacy(asfloat(s29), asfloat(v11))); // 0016b4
                        v26 = select(m12, v28, v26); // 0016b8
                        v51 = s21; // 0016c0
                        v52 = s17; // 0016c4
                        v32 = asuint(fadd(asfloat(v42), asfloat(v32))); // 0016c8
                        v31 = asuint(fmad(asfloat(s28), asfloat(v10), asfloat(v31))); // 0016cc
                        v42 = asuint(mul_legacy(asfloat(v34), asfloat(v25))); // 0016d0
                        v50 = select(m8, v51, s20); // 0016d4
                        v41 = select(m8, v52, s16); // 0016dc
                        v51 = s25; // 0016e4
                        v31 = asuint(fmad(asfloat(s30), asfloat(v9), asfloat(v31))); // 0016e8
                        v27 = select(m12, v45, v27); // 0016ec
                        v44 = select(m10, s22, v50); // 0016f4
                        v41 = select(m10, s18, v41); // 0016fc
                        v40 = select(m8, v51, s24); // 001704
                        v49 = asuint(saturate(fadd(asfloat(v31), 1.0f))); // 00170c
                        vcc = (0.0f < asfloat(v31)); // 001714
                        m16 = (0x00000000u == v46); // 001718
                        v36 = select(m12, s19, v41); // 001720
                        v40 = select(m10, s26, v40); // 001728
                        v41 = select(m12, s23, v44); // 001730
                        v43 = asuint(mul_legacy(asfloat(v49), asfloat(v53))); // 001738
                        v25 = asuint(fadd(0.5f, asfloat(v26))); // 00173c
                        v28 = v23; // 001740
                        v40 = select(m12, s27, v40); // 001744
                        v26 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(v32))); // 00174c
                        v41 = asuint(fmad(asfloat(v43), asfloat(v41), asfloat(v36))); // 001754
                        v34 = v36; // 00175c
                        m14 = and(m14, vcc); // 001760
                        m14 = and(m16, m14); // 001764
                        v32 = asuint(vmin(asfloat(v41), asfloat(v40))); // 001768
                        v27 = asuint(fmad(fneg(asfloat(v42)), asfloat(v47), asfloat(v27))); // 001770
                        ex = m14; m14 = true; // 001778
                        uint _t56 = asuint(fsub(1.0f, abs(asfloat(v31)))); // 00177c
                        uint _t57 = asuint(fmad(asfloat(0x40e00000u), asfloat(_t56), 2.0f)); // 001784
                        uint _t58 = asuint(fadd(asfloat(_t57), asfloat(v23))); // 001790
                        uint _t59 = asuint(mul_legacy(asfloat(_t57), asfloat(v36))); // 001794
                        v28 = select(ex, _t58, v28);
                        v31 = select(ex, _t57, v31);
                        v34 = select(ex, _t59, v34);
                        ex = m14; // 001798
                        v27 = asuint(fsub(asfloat(v27), asfloat(v34))); // 0017ac
                        v27 = asuint(fmad(fneg(asfloat(v32)), asfloat(v28), asfloat(v27))); // 0017b0
                        v28 = asuint(fsub(1.0f, asfloat(v8))); // 0017b8
                        v28 = asuint(saturate(mul_legacy(asfloat(0x3faaaaabu), asfloat(v28)))); // 0017bc
                        { uint2 w = cbv_off(cb_1_100, 0x000000c0u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 0017cc
                        { uint2 w = cbv_off(cb_0_860, 0x0000073cu); s40 = view_dword(w, 0u); } // 0017d4
                        { uint2 w = cbv_off(cb_0_860, 0x00000740u); uint4 q0 = view_dword4(w, 0u); s28=q0.x; s29=q0.y; s30=q0.z; s31=q0.w; } // 0017dc
                        v31 = asuint(fsub(asfloat(v39), asfloat(s18))); // 0017e8
                        s18 = s40 & 0x00000003u; scc = (s18 != 0u); // 0017ec
                        scc = (s18 != 0x00000000u); // 0017f0
                        m14 = (asfloat(s31) > asfloat(v31)); // 0017f4
                        m18 = select(scc, true, false); // 0017fc
                        m14 = and(m14, m18); // 001800
                        ex = m14; m14 = true; // 001804
                        if (ex) { // 001808
                            v34 = s30; // 001814
                            v40 = s29; // 001818
                            v42 = s28; // 00181c
                            s18 = s40 & 0x00000008u; scc = (s18 != 0u); // 001820
                            scc = (s18 != 0x00000000u); // 001824
                            { uint2 w = cbv_off(cb_0_860, 0x00000730u); uint4 q0 = view_dword4(w, 0u); s32=q0.x; s33=q0.y; s34=q0.z; s35=q0.w; } // 00182c
                            v32 = s34; // 001838
                            v39 = s33; // 00183c
                            v41 = s32; // 001840
                            if (scc) { // 001844
                                v32 = asuint(fsub(asfloat(v37), asfloat(s16))); // 001848
                                v34 = asuint(fsub(asfloat(v38), asfloat(s17))); // 00184c
                                s44 = 0x00000092u; // 001858
                                s45 = 0x00c00000u; // 00185c
                                s46 = 0x14500000u; // 001864
                                s47 = 0x00000000u; // 00186c
                                { uint2 w = cbv_off(cb_0_8a0, 0x00000000u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; } // 001874
                                v39 = asuint(mul_legacy(asfloat(s22), 0.5f)); // 001880
                                v40 = asuint(mul_legacy(asfloat(s23), 0.5f)); // 001888
                                v41 = asuint(fmad(-0.5f, asfloat(s22), asfloat(v32))); // 001890
                                v42 = asuint(fmad(-0.5f, asfloat(s23), asfloat(v34))); // 001898
                                v37 = asuint(rcp_(asfloat(s22))); // 0018a0
                                v41 = asuint(fsub(asfloat(v41), asfloat(s20))); // 0018a4
                                v42 = asuint(fsub(asfloat(v42), asfloat(s21))); // 0018a8
                                v39 = asuint(rcp_(asfloat(v39))); // 0018ac
                                v40 = asuint(rcp_(asfloat(v40))); // 0018b0
                                v39 = asuint(saturate(mul_legacy(abs(asfloat(v41)), asfloat(v39)))); // 0018b4
                                v38 = asuint(rcp_(asfloat(s23))); // 0018bc
                                v40 = asuint(saturate(mul_legacy(abs(asfloat(v42)), asfloat(v40)))); // 0018c0
                                v41 = asuint(rcp_(asfloat(s18))); // 0018c8
                                v45 = asuint(vmax(asfloat(v39), asfloat(v40))); // 0018cc
                                v39 = asuint(fsub(asfloat(v32), asfloat(s20))); // 0018d0
                                v40 = asuint(fsub(asfloat(v34), asfloat(s21))); // 0018d4
                                v32 = asuint(fsub(asfloat(v32), asfloat(s16))); // 0018e0
                                v42 = asuint(rcp_(asfloat(s19))); // 0018e4
                                v46 = asuint(mul_legacy(asfloat(v39), asfloat(v37))); // 0018e8
                                v47 = asuint(fmad(fneg(asfloat(v40)), asfloat(v38), 1.0f)); // 0018ec
                                v34 = asuint(fsub(asfloat(v34), asfloat(s17))); // 0018f4
                                v32 = asuint(mul_legacy(asfloat(v32), asfloat(v41))); // 0018f8
                                v45 = asuint(fadd(asfloat(0xbf4ccccdu), asfloat(v45))); // 0018fc
                                v34 = asuint(fmad(fneg(asfloat(v34)), asfloat(v42), 1.0f)); // 001904
                                v45 = asuint(saturate(mul_legacy(asfloat(0x40a00001u), asfloat(v45)))); // 00190c
                                v48 = asuint(fmad(-2.0f, asfloat(v45), asfloat(0x40400000u))); // 001918
                                v45 = asuint(mul_legacy(asfloat(v45), asfloat(v45))); // 001920
                                { float4 t = tex(s_0_4c0).SampleLevel(samp_1, float2(asfloat(v46), asfloat(v47)), 0.0f); v37 = asuint(t.x); v38 = asuint(t.y); v39 = asuint(t.z); v40 = asuint(t.w); } // 001928
                                v45 = asuint(mul_legacy(asfloat(v45), asfloat(v48))); // 001940
                                { float4 t = tex(s_0_380).SampleLevel(samp_1, float2(asfloat(v32), asfloat(v34)), 0.0f); v41 = asuint(t.x); v42 = asuint(t.y); v43 = asuint(t.z); v44 = asuint(t.w); } // 001948
                                v41 = asuint(fsub(asfloat(v41), asfloat(v37))); // 001964
                                v42 = asuint(fsub(asfloat(v42), asfloat(v38))); // 001968
                                v43 = asuint(fsub(asfloat(v43), asfloat(v39))); // 00196c
                                v44 = asuint(fsub(asfloat(v44), asfloat(v40))); // 001970
                                v48 = asuint(fmad(asfloat(v45), asfloat(v41), asfloat(v37))); // 001974
                                v49 = asuint(fmad(asfloat(v45), asfloat(v42), asfloat(v38))); // 00197c
                                v50 = asuint(fmad(asfloat(v45), asfloat(v43), asfloat(v39))); // 001984
                                v51 = asuint(fmad(asfloat(v45), asfloat(v44), asfloat(v40))); // 00198c
                                { float4 t = tex(s_0_720).SampleLevel(samp_1, float2(asfloat(v46), asfloat(v47)), 0.0f); v37 = asuint(t.x); v38 = asuint(t.y); v39 = asuint(t.z); v40 = asuint(t.w); } // 001998
                                { float4 t = tex(s_0_340).SampleLevel(samp_1, float2(asfloat(v32), asfloat(v34)), 0.0f); v41 = asuint(t.x); v42 = asuint(t.y); v43 = asuint(t.z); v44 = asuint(t.w); } // 0019b4
                                v32 = asuint(fsub(asfloat(v41), asfloat(v37))); // 0019c4
                                v34 = asuint(fsub(asfloat(v42), asfloat(v38))); // 0019c8
                                v41 = asuint(fsub(asfloat(v43), asfloat(v39))); // 0019cc
                                v42 = asuint(fsub(asfloat(v44), asfloat(v40))); // 0019d0
                                v37 = asuint(fmad(asfloat(v45), asfloat(v32), asfloat(v37))); // 0019d4
                                v34 = asuint(fmad(asfloat(v45), asfloat(v34), asfloat(v38))); // 0019d8
                                v38 = asuint(fmad(asfloat(v45), asfloat(v41), asfloat(v39))); // 0019e0
                                v43 = asuint(fmad(asfloat(v45), asfloat(v42), asfloat(v40))); // 0019e8
                                v41 = asuint(mul_legacy(asfloat(v48), asfloat(v51))); // 0019f0
                                v39 = asuint(mul_legacy(asfloat(v49), asfloat(v51))); // 0019f4
                                v32 = asuint(mul_legacy(asfloat(v50), asfloat(v51))); // 0019f8
                                v40 = asuint(mul_legacy(asfloat(v34), asfloat(v43))); // 0019fc
                                v42 = asuint(mul_legacy(asfloat(v37), asfloat(v43))); // 001a00
                                v34 = asuint(mul_legacy(asfloat(v38), asfloat(v43))); // 001a04
                            }
                            s16 = s40 & 0x00000028u; scc = (s16 != 0u); // 001a08
                            scc = (s16 == 0x00000028u); // 001a0c
                            if (scc) { // 001a10
                                v41 = asuint(mul_legacy(asfloat(s32), asfloat(v41))); // 001a14
                                v39 = asuint(mul_legacy(asfloat(s33), asfloat(v39))); // 001a18
                                v32 = asuint(mul_legacy(asfloat(s34), asfloat(v32))); // 001a1c
                                v42 = asuint(mul_legacy(asfloat(s28), asfloat(v42))); // 001a20
                                v40 = asuint(mul_legacy(asfloat(s29), asfloat(v40))); // 001a24
                                v34 = asuint(mul_legacy(asfloat(s30), asfloat(v34))); // 001a28
                            }
                            s16 = s40 & 0x00000010u; scc = (s16 != 0u); // 001a2c
                            scc = (s16 != 0x00000000u); // 001a30
                            if (scc) { // 001a34
                                { uint2 w = cbv_off(cb_0_860, 0x00000700u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; } // 001a44
                                v37 = asuint(fsub(asfloat(s16), asfloat(v41))); // 001a50
                                v38 = asuint(fsub(asfloat(s17), asfloat(v39))); // 001a54
                                v43 = asuint(fsub(asfloat(s18), asfloat(v32))); // 001a58
                                v44 = asuint(fsub(asfloat(s20), asfloat(v42))); // 001a5c
                                v45 = asuint(fsub(asfloat(s21), asfloat(v40))); // 001a60
                                v46 = asuint(fsub(asfloat(s22), asfloat(v34))); // 001a64
                                v41 = asuint(fmad(asfloat(s19), asfloat(v37), asfloat(v41))); // 001a68
                                v39 = asuint(fmad(asfloat(s19), asfloat(v38), asfloat(v39))); // 001a6c
                                v32 = asuint(fmad(asfloat(s19), asfloat(v43), asfloat(v32))); // 001a70
                                v42 = asuint(fmad(asfloat(s19), asfloat(v44), asfloat(v42))); // 001a74
                                v40 = asuint(fmad(asfloat(s19), asfloat(v45), asfloat(v40))); // 001a78
                                v34 = asuint(fmad(asfloat(s19), asfloat(v46), asfloat(v34))); // 001a7c
                            }
                            v37 = asuint(vmax(asfloat(0x38d1b717u), fneg(asfloat(s70)))); // 001a88
                            v38 = asuint(vmax(asfloat(v42), asfloat(v41))); // 001a94
                            v39 = asuint(vmax(asfloat(v40), asfloat(v39))); // 001a98
                            v32 = asuint(vmax(asfloat(v34), asfloat(v32))); // 001a9c
                            v31 = asuint(fsub(asfloat(s31), asfloat(v31))); // 001aa0
                            v37 = asuint(rcp_(asfloat(v37))); // 001aa4
                            v34 = asuint(fadd(asfloat(v39), asfloat(v38))); // 001aa8
                            v32 = asuint(fadd(asfloat(v34), asfloat(v32))); // 001aac
                            v31 = asuint(mul_legacy(asfloat(v31), asfloat(v37))); // 001ab0
                            v32 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v32))); // 001ab4
                            { uint2 w = cbv_off(cb_1_e0, 0x0000004cu); s16 = view_dword(w, 0u); } // 001ac0
                            v31 = asuint(vmax(0.0f, asfloat(v31))); // 001ac8
                            v31 = asuint(mul_legacy(asfloat(v32), asfloat(v31))); // 001acc
                            v31 = asuint(mul_legacy(asfloat(s16), asfloat(v31))); // 001ad4
                            v31 = asuint(exp2_(asfloat(v31))); // 001ad8
                            v31 = asuint(fsub(1.0f, asfloat(v31))); // 001adc
                            v28 = asuint(vmax(asfloat(v28), asfloat(v31))); // 001ae0
                        }
                        ex = m14; // 001ae4
                        v31 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(v30))); // 001af0
                        v32 = asuint(mul_legacy(0.5f, asfloat(v35))); // 001af8
                        v34 = asuint(fadd(asfloat(v30), asfloat(v30))); // 001afc
                        v38 = asuint(mul_legacy(asfloat(0xbe000000u), asfloat(v35))); // 001b00
                        v39 = asuint(mul_legacy(0.5f, asfloat(v30))); // 001b08
                        v31 = asuint(fmad(asfloat(s51), asfloat(v31), asfloat(v26))); // 001b0c
                        v32 = asuint(fmad(asfloat(s51), asfloat(v32), asfloat(v26))); // 001b14
                        v34 = asuint(fmad(asfloat(s50), asfloat(v34), asfloat(v25))); // 001b1c
                        v37 = asuint(fmad(asfloat(s50), fneg(asfloat(v35)), asfloat(v25))); // 001b24
                        s42 = 0x18500000u; // 001b2c
                        s41 = 0x00c00000u; // 001b34
                        s40 = 0x00003092u; // 001b3c
                        s43 = 0x00000000u; // 001b40
                        v39 = asuint(fmad(asfloat(s50), asfloat(v39), asfloat(v25))); // 001b44
                        v38 = asuint(fmad(asfloat(s51), asfloat(v38), asfloat(v26))); // 001b4c
                        s75 = 0x00000000u; // 001b5c
                        s74 = 0x14000000u; // 001b60
                        s73 = 0x00c00000u; // 001b64
                        v37 = asuint(tex(s_0_5c0).SampleCmpLevelZero(samp_2, float2(asfloat(v37), asfloat(v31)), asfloat(v27))); // 001b70
                        v32 = asuint(tex(s_0_5c0).SampleCmpLevelZero(samp_2, float2(asfloat(v34), asfloat(v32)), asfloat(v27))); // 001b7c
                        v34 = asuint(tex(s_0_5c0).SampleCmpLevelZero(samp_2, float2(asfloat(v39), asfloat(v38)), asfloat(v27))); // 001b88
                        s72 = 0x00000092u; // 001b94
                        m16 = (vcc != true); // 001b9c
                        { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v25), asfloat(v26)), 0.0f); v31 = asuint(t.x); } // 001ba0
                        v32 = asuint(fadd(asfloat(v32), asfloat(v37))); // 001bb0
                        v37 = 0x00000000u; // 001bb4
                        v34 = asuint(fadd(asfloat(v32), asfloat(v34))); // 001bbc
                        v32 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v34))); // 001bc0
                        m14 = (asfloat(0x38d1b717u) <= asfloat(v32)); // 001bc8
                        m14 = or(m16, m14); // 001bd4
                        m86 = true; ex = m14; // 001bd8
                        if (ex) { // 001bdc
                            v29 = select(m8, s53, v29); // 001be0
                            v41 = v26; // 001be8
                            v49 = v25; // 001bec
                            v50 = v26; // 001bf0
                            v45 = v25; // 001bf4
                            v29 = select(m10, s54, v29); // 001bf8
                            v46 = v26; // 001c00
                            v47 = v25; // 001c04
                            v51 = v25; // 001c08
                            v28 = asuint(saturate(vmax(asfloat(v28), asfloat(v28)))); // 001c0c
                            v29 = select(m12, s55, v29); // 001c14
                            v34 = asuint(mul_legacy(asfloat(0x39aaaaabu), asfloat(v34))); // 001c1c
                            v30 = asuint(mul_legacy(asfloat(v29), asfloat(v30))); // 001c24
                            v35 = asuint(mul_legacy(asfloat(v29), asfloat(v35))); // 001c28
                            v36 = asuint(mul_legacy(asfloat(v36), asfloat(v29))); // 001c2c
                            v29 = asuint(rcp_(asfloat(v29))); // 001c30
                            v34 = select(vcc, 0x3a800000u, v34); // 001c34
                            v39 = asuint(mul_legacy(asfloat(v30), asfloat(v54))); // 001c40
                            v37 = asuint(mul_legacy(asfloat(v35), asfloat(v54))); // 001c44
                            v35 = asuint(mul_legacy(asfloat(s50), asfloat(v35))); // 001c48
                            v30 = asuint(mul_legacy(asfloat(s50), asfloat(v30))); // 001c4c
                            v40 = asuint(mul_legacy(asfloat(0x3f5db3d7u), asfloat(v39))); // 001c58
                            v38 = asuint(mul_legacy(asfloat(0x3e31d0a7u), asfloat(v37))); // 001c60
                            v48 = asuint(mul_legacy(asfloat(0x3f5db3d7u), asfloat(v35))); // 001c68
                            v42 = asuint(mul_legacy(asfloat(0x3f7c1c5eu), asfloat(v35))); // 001c70
                            v44 = asuint(mul_legacy(asfloat(0x3f708fafu), asfloat(v30))); // 001c78
                            v40 = asuint(fmad(asfloat(0x3f000001u), asfloat(v37), fneg(asfloat(v40)))); // 001c80
                            v38 = asuint(fmad(asfloat(0x3f7c1c5eu), asfloat(v39), fneg(asfloat(v38)))); // 001c8c
                            v48 = asuint(fmad(asfloat(0xbf000001u), asfloat(v30), fneg(asfloat(v48)))); // 001c98
                            v43 = v42; // 001ca4
                            v44 = asuint(fmad(asfloat(0x3eaf1d56u), asfloat(v35), asfloat(v44))); // 001ca8
                            v41 = asuint(fmad(asfloat(0x3d540329u), asfloat(v40), asfloat(v41))); // 001cb0
                            v40 = v25; // 001cb8
                            v42 = asuint(fmad(asfloat(0xbe31d0b9u), asfloat(v30), fneg(asfloat(v42)))); // 001cbc
                            v43 = asuint(fmad(asfloat(0x3e31d0a7u), asfloat(v30), asfloat(v43))); // 001cc8
                            v45 = asuint(fmad(asfloat(0x3e89b4c0u), asfloat(v44), asfloat(v45))); // 001cd0
                            v44 = asuint(mul_legacy(asfloat(0x3f708fafu), asfloat(v37))); // 001cd8
                            v40 = asuint(fmad(asfloat(0x3d540329u), asfloat(v48), asfloat(v40))); // 001ce0
                            v48 = asuint(mul_legacy(asfloat(0x3eaf1d41u), asfloat(v35))); // 001ce8
                            v44 = asuint(fmad(asfloat(0x3eaf1d56u), asfloat(v39), fneg(asfloat(v44)))); // 001cf0
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v40), asfloat(v41)), 0.0f); v40 = asuint(t.x); } // 001d00
                            v48 = asuint(fmad(asfloat(0x3f708fb3u), asfloat(v30), fneg(asfloat(v48)))); // 001d0c
                            v46 = asuint(fmad(asfloat(0x3e89b4c0u), asfloat(v44), asfloat(v46))); // 001d18
                            v49 = asuint(fmad(asfloat(0x3daf9978u), asfloat(v48), asfloat(v49))); // 001d20
                            v48 = asuint(mul_legacy(asfloat(0x3eaf1d41u), asfloat(v39))); // 001d28
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v45), asfloat(v46)), 0.0f); v44 = asuint(t.x); } // 001d30
                            v45 = asuint(mul_legacy(asfloat(0x3f441b7eu), asfloat(v37))); // 001d3c
                            v46 = v26; // 001d44
                            v48 = asuint(fmad(asfloat(0xbf708fb3u), asfloat(v37), fneg(asfloat(v48)))); // 001d48
                            v45 = asuint(fmad(asfloat(0x3f248dbau), asfloat(v39), asfloat(v45))); // 001d54
                            v50 = asuint(fmad(asfloat(0x3daf9978u), asfloat(v48), asfloat(v50))); // 001d5c
                            v46 = asuint(fmad(asfloat(0x3d000000u), asfloat(v45), asfloat(v46))); // 001d64
                            v45 = asuint(mul_legacy(asfloat(0x3f441b7eu), asfloat(v30))); // 001d6c
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v49), asfloat(v50)), 0.0f); v48 = asuint(t.x); } // 001d74
                            v50 = v25; // 001d80
                            v49 = v27; // 001d84
                            v45 = asuint(fmad(asfloat(0x3f248dbau), asfloat(v35), fneg(asfloat(v45)))); // 001d88
                            v50 = asuint(fmad(asfloat(0x3e000000u), asfloat(v43), asfloat(v50))); // 001d94
                            v43 = v26; // 001d9c
                            v49 = asuint(fmad(asfloat(0xbe000000u), asfloat(v36), asfloat(v49))); // 001da0
                            v47 = asuint(fmad(asfloat(0x3d000000u), asfloat(v45), asfloat(v47))); // 001da8
                            v43 = asuint(fmad(asfloat(0x3e000000u), asfloat(v38), asfloat(v43))); // 001db0
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v47), asfloat(v46)), 0.0f); v45 = asuint(t.x); } // 001db8
                            v46 = v27; // 001dc4
                            v47 = v27; // 001dc8
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v50), asfloat(v43)), 0.0f); v38 = asuint(t.x); } // 001dcc
                            v50 = v26; // 001dd8
                            v46 = asuint(fmad(asfloat(0xbd000000u), asfloat(v36), asfloat(v46))); // 001ddc
                            v47 = asuint(fmad(asfloat(0xbd540329u), asfloat(v36), asfloat(v47))); // 001de4
                            m16 = (asfloat(v47) > asfloat(v40)); // 001df0
                            v47 = v27; // 001df8
                            v41 = select(m16, 0x3f72bfcdu, 0x00000000u); // 001dfc
                            v47 = asuint(fmad(asfloat(0xbdaf9978u), asfloat(v36), asfloat(v47))); // 001e08
                            m18 = (asfloat(v47) > asfloat(v48)); // 001e14
                            v47 = select(m18, 0x3f6a0cd1u, 0x00000000u); // 001e1c
                            m14 = (asfloat(v46) > asfloat(v45)); // 001e2c
                            m20 = (asfloat(v49) > asfloat(v38)); // 001e38
                            v49 = v37; // 001e40
                            v46 = select(m14, 0x3f780000u, 0x00000000u); // 001e44
                            v43 = select(m20, 0x3f600000u, 0x00000000u); // 001e50
                            v49 = asuint(fmad(asfloat(0xb4b5563du), asfloat(v39), asfloat(v49))); // 001e5c
                            v45 = asuint(mul_legacy(asfloat(v46), asfloat(v45))); // 001e64
                            v46 = asuint(fadd(asfloat(v41), asfloat(v46))); // 001e68
                            v50 = asuint(fmad(asfloat(0x3e2cf4b2u), asfloat(v49), asfloat(v50))); // 001e6c
                            v49 = asuint(fmad(asfloat(0xb4b5563du), asfloat(v35), fneg(asfloat(v30)))); // 001e74
                            v45 = asuint(fmad(asfloat(v41), asfloat(v40), asfloat(v45))); // 001e80
                            v46 = asuint(fadd(asfloat(v46), asfloat(v47))); // 001e84
                            v41 = v27; // 001e88
                            v51 = asuint(fmad(asfloat(0x3e2cf4b2u), asfloat(v49), asfloat(v51))); // 001e8c
                            v45 = asuint(fmad(asfloat(v47), asfloat(v48), asfloat(v45))); // 001e94
                            v46 = asuint(fadd(asfloat(v46), asfloat(v43))); // 001e98
                            v47 = v26; // 001e9c
                            v41 = asuint(fmad(asfloat(0xbe5e3573u), asfloat(v36), asfloat(v41))); // 001ea0
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v51), asfloat(v50)), 0.0f); v49 = asuint(t.x); } // 001ea8
                            v45 = asuint(fmad(asfloat(v43), asfloat(v38), asfloat(v45))); // 001eb4
                            v38 = v27; // 001eb8
                            v43 = asuint(mul_legacy(asfloat(0x3f7c1c5cu), asfloat(v35))); // 001ebc
                            v48 = v26; // 001ec4
                            v50 = v25; // 001ec8
                            v38 = asuint(fmad(asfloat(0xbe2cf4b2u), asfloat(v36), asfloat(v38))); // 001ecc
                            v43 = asuint(fmad(asfloat(0x3e31d0d3u), asfloat(v30), fneg(asfloat(v43)))); // 001ed4
                            m22 = (asfloat(v38) > asfloat(v49)); // 001ee4
                            v38 = select(m22, 0x3f54c2d4u, 0x00000000u); // 001eec
                            v40 = asuint(fadd(asfloat(v46), asfloat(v38))); // 001ef8
                            v46 = v25; // 001efc
                            v45 = asuint(fmad(asfloat(v38), asfloat(v49), asfloat(v45))); // 001f00
                            v49 = v26; // 001f04
                            v38 = v27; // 001f08
                            v46 = asuint(fmad(asfloat(0x3e5e3573u), asfloat(v43), asfloat(v46))); // 001f0c
                            v43 = asuint(mul_legacy(asfloat(0x3f7c1c5cu), asfloat(v39))); // 001f14
                            v38 = asuint(fmad(asfloat(0xbea62559u), asfloat(v36), asfloat(v38))); // 001f1c
                            v43 = asuint(fmad(asfloat(0xbe31d0d3u), asfloat(v37), fneg(asfloat(v43)))); // 001f24
                            v47 = asuint(fmad(asfloat(0x3e5e3573u), asfloat(v43), asfloat(v47))); // 001f30
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v46), asfloat(v47)), 0.0f); v43 = asuint(t.x); } // 001f38
                            v46 = v27; // 001f44
                            v47 = asuint(mul_legacy(asfloat(0x3f000004u), asfloat(v37))); // 001f48
                            v46 = asuint(fmad(asfloat(0xbe89b4c0u), asfloat(v36), asfloat(v46))); // 001f50
                            v47 = asuint(fmad(asfloat(0x3f5db3d5u), asfloat(v39), asfloat(v47))); // 001f58
                            m26 = (asfloat(v46) > asfloat(v44)); // 001f60
                            v48 = asuint(fmad(asfloat(0x3ea62559u), asfloat(v47), asfloat(v48))); // 001f68
                            v47 = asuint(mul_legacy(asfloat(0x3f000004u), asfloat(v30))); // 001f70
                            v46 = select(m26, 0x3f3b25a0u, 0x00000000u); // 001f78
                            v47 = asuint(fmad(asfloat(0x3f5db3d5u), asfloat(v35), fneg(asfloat(v47)))); // 001f84
                            v50 = asuint(fmad(asfloat(0x3ea62559u), asfloat(v47), asfloat(v50))); // 001f90
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v50), asfloat(v48)), 0.0f); v47 = asuint(t.x); } // 001f98
                            v48 = v25; // 001fa4
                            v50 = v26; // 001fa8
                            m24 = (asfloat(v41) > asfloat(v43)); // 001fb0
                            v41 = select(m24, 0x3f4872a3u, 0x00000000u); // 001fb8
                            v45 = asuint(fmad(asfloat(v41), asfloat(v43), asfloat(v45))); // 001fc4
                            v43 = asuint(mul_legacy(asfloat(0x3f248db9u), asfloat(v35))); // 001fc8
                            v40 = asuint(fadd(asfloat(v40), asfloat(v41))); // 001fd0
                            v41 = v27; // 001fd4
                            v45 = asuint(fmad(asfloat(v46), asfloat(v44), asfloat(v45))); // 001fd8
                            v43 = asuint(fmad(asfloat(0xbf441b7eu), asfloat(v30), fneg(asfloat(v43)))); // 001fdc
                            v44 = v25; // 001fe8
                            v40 = asuint(fadd(asfloat(v40), asfloat(v46))); // 001fec
                            v46 = v26; // 001ff0
                            v41 = asuint(fmad(asfloat(0xbec44fdau), asfloat(v36), asfloat(v41))); // 001ff4
                            v44 = asuint(fmad(asfloat(0x3ec44fdau), asfloat(v43), asfloat(v44))); // 001ffc
                            v43 = asuint(mul_legacy(asfloat(0x3f248db9u), asfloat(v39))); // 002004
                            v43 = asuint(fmad(asfloat(0x3f441b7eu), asfloat(v37), fneg(asfloat(v43)))); // 00200c
                            m28 = (asfloat(v38) > asfloat(v47)); // 00201c
                            v46 = asuint(fmad(asfloat(0x3ec44fdau), asfloat(v43), asfloat(v46))); // 002024
                            v38 = select(m28, 0x3f2ced54u, 0x00000000u); // 00202c
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v44), asfloat(v46)), 0.0f); v43 = asuint(t.x); } // 002038
                            v46 = asuint(mul_legacy(asfloat(0x3f248da8u), asfloat(v35))); // 002044
                            v44 = v27; // 00204c
                            v45 = asuint(fmad(asfloat(v38), asfloat(v47), asfloat(v45))); // 002050
                            v40 = asuint(fadd(asfloat(v40), asfloat(v38))); // 002054
                            v47 = v26; // 002058
                            v46 = asuint(fmad(asfloat(0x3f441b8du), asfloat(v30), fneg(asfloat(v46)))); // 00205c
                            v44 = asuint(fmad(asfloat(0xbee41c45u), asfloat(v36), asfloat(v44))); // 002068
                            v38 = v27; // 002070
                            v48 = asuint(fmad(asfloat(0x3ee41c45u), asfloat(v46), asfloat(v48))); // 002074
                            v46 = asuint(mul_legacy(asfloat(0x3f248da8u), asfloat(v39))); // 00207c
                            v38 = asuint(fmad(asfloat(0xbf02bb17u), asfloat(v36), asfloat(v38))); // 002084
                            v46 = asuint(fmad(asfloat(0xbf441b8du), asfloat(v37), fneg(asfloat(v46)))); // 00208c
                            v49 = asuint(fmad(asfloat(0x3ee41c45u), asfloat(v46), asfloat(v49))); // 002098
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v49)), 0.0f); v46 = asuint(t.x); } // 0020a0
                            v48 = asuint(mul_legacy(asfloat(0x3f00000cu), asfloat(v30))); // 0020ac
                            v49 = v25; // 0020b4
                            v48 = asuint(fmad(asfloat(0x3f5db3d1u), asfloat(v35), asfloat(v48))); // 0020b8
                            v49 = asuint(fmad(asfloat(0x3f02bb17u), asfloat(v48), asfloat(v49))); // 0020c0
                            v48 = asuint(mul_legacy(asfloat(0x3f00000cu), asfloat(v37))); // 0020c8
                            v48 = asuint(fmad(asfloat(0x3f5db3d1u), asfloat(v39), fneg(asfloat(v48)))); // 0020d0
                            v50 = asuint(fmad(asfloat(0x3f02bb17u), asfloat(v48), asfloat(v50))); // 0020dc
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v49), asfloat(v50)), 0.0f); v48 = asuint(t.x); } // 0020e4
                            v49 = v26; // 0020f0
                            v50 = v26; // 0020f4
                            m30 = (asfloat(v41) > asfloat(v43)); // 0020fc
                            v41 = select(m30, 0x3f1dd813u, 0x00000000u); // 002104
                            v45 = asuint(fmad(asfloat(v41), asfloat(v43), asfloat(v45))); // 002110
                            v40 = asuint(fadd(asfloat(v40), asfloat(v41))); // 002114
                            v41 = asuint(mul_legacy(asfloat(0x3f708fb6u), asfloat(v37))); // 002118
                            v43 = v26; // 002120
                            v41 = asuint(fmad(asfloat(0x3eaf1d2cu), asfloat(v39), asfloat(v41))); // 002124
                            v43 = asuint(fmad(asfloat(0x3f1425edu), asfloat(v41), asfloat(v43))); // 00212c
                            v41 = asuint(mul_legacy(asfloat(0x3f708fb6u), asfloat(v30))); // 002134
                            m32 = (asfloat(v44) > asfloat(v46)); // 002140
                            v41 = asuint(fmad(asfloat(0x3eaf1d2cu), asfloat(v35), fneg(asfloat(v41)))); // 002148
                            v44 = select(m32, 0x3f0df1deu, 0x00000000u); // 002154
                            v45 = asuint(fmad(asfloat(v44), asfloat(v46), asfloat(v45))); // 002160
                            v46 = asuint(mul_legacy(asfloat(0x3f7c1c5eu), asfloat(v39))); // 002164
                            v40 = asuint(fadd(asfloat(v40), asfloat(v44))); // 00216c
                            v44 = v25; // 002170
                            v46 = asuint(fmad(asfloat(0x3e31d0b9u), asfloat(v37), fneg(asfloat(v46)))); // 002174
                            v44 = asuint(fmad(asfloat(0x3f1425edu), asfloat(v41), asfloat(v44))); // 002180
                            v47 = asuint(fmad(asfloat(0x3f2646e1u), asfloat(v46), asfloat(v47))); // 002188
                            v46 = v25; // 002190
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v44), asfloat(v43)), 0.0f); v41 = asuint(t.x); } // 002194
                            v43 = v27; // 0021a0
                            v44 = v27; // 0021a4
                            v46 = asuint(fmad(asfloat(0x3f2646e1u), asfloat(v42), asfloat(v46))); // 0021a8
                            m34 = (asfloat(v38) > asfloat(v48)); // 0021b4
                            v43 = asuint(fmad(asfloat(0xbf1425edu), asfloat(v36), asfloat(v43))); // 0021bc
                            v44 = asuint(fmad(asfloat(0xbf2646e1u), asfloat(v36), asfloat(v44))); // 0021c4
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v46), asfloat(v47)), 0.0f); v42 = asuint(t.x); } // 0021cc
                            v38 = select(m34, 0x3efa89d2u, 0x00000000u); // 0021d8
                            v46 = v30; // 0021e4
                            v47 = v25; // 0021e8
                            v45 = asuint(fmad(asfloat(v38), asfloat(v48), asfloat(v45))); // 0021ec
                            v40 = asuint(fadd(asfloat(v40), asfloat(v38))); // 0021f0
                            v46 = asuint(fmad(asfloat(0x33800addu), asfloat(v35), asfloat(v46))); // 0021f4
                            v48 = v26; // 0021fc
                            v38 = v27; // 002200
                            v47 = asuint(fmad(asfloat(0x3f391712u), asfloat(v46), asfloat(v47))); // 002204
                            v46 = asuint(fmad(asfloat(0x33800addu), asfloat(v39), fneg(asfloat(v37)))); // 00220c
                            v38 = asuint(fmad(asfloat(0xbf391712u), asfloat(v36), asfloat(v38))); // 002218
                            v49 = asuint(fmad(asfloat(0x3f391712u), asfloat(v46), asfloat(v49))); // 002220
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v47), asfloat(v49)), 0.0f); v46 = asuint(t.x); } // 002228
                            v47 = v25; // 002234
                            v49 = v25; // 002238
                            m36 = (asfloat(v43) > asfloat(v41)); // 002240
                            v43 = select(m36, 0x3ed7b426u, 0x00000000u); // 002248
                            m38 = (asfloat(v44) > asfloat(v42)); // 002258
                            v45 = asuint(fmad(asfloat(v43), asfloat(v41), asfloat(v45))); // 002260
                            v40 = asuint(fadd(asfloat(v40), asfloat(v43))); // 002264
                            v41 = asuint(mul_legacy(asfloat(0x3e31d13fu), asfloat(v37))); // 002268
                            v43 = v25; // 002270
                            v44 = select(m38, 0x3eb3723eu, 0x00000000u); // 002274
                            v41 = asuint(fmad(asfloat(0x3f7c1c58u), asfloat(v39), asfloat(v41))); // 002280
                            v45 = asuint(fmad(asfloat(v44), asfloat(v42), asfloat(v45))); // 002288
                            v40 = asuint(fadd(asfloat(v40), asfloat(v44))); // 00228c
                            v44 = asuint(mul_legacy(asfloat(0x3eaf1d30u), asfloat(v35))); // 002290
                            v42 = v26; // 002298
                            v44 = asuint(fmad(asfloat(0xbf708fb6u), asfloat(v30), fneg(asfloat(v44)))); // 00229c
                            v42 = asuint(fmad(asfloat(0x3f4c9054u), asfloat(v41), asfloat(v42))); // 0022a8
                            v41 = asuint(mul_legacy(asfloat(0x3e31d13fu), asfloat(v30))); // 0022b0
                            v47 = asuint(fmad(asfloat(0x3f60ad1eu), asfloat(v44), asfloat(v47))); // 0022b8
                            v44 = asuint(mul_legacy(asfloat(0x3eaf1d30u), asfloat(v39))); // 0022c0
                            v41 = asuint(fmad(asfloat(0x3f7c1c58u), asfloat(v35), fneg(asfloat(v41)))); // 0022c8
                            m40 = (asfloat(v38) > asfloat(v46)); // 0022d8
                            v44 = asuint(fmad(asfloat(0x3f708fb6u), asfloat(v37), fneg(asfloat(v44)))); // 0022e0
                            v43 = asuint(fmad(asfloat(0x3f4c9054u), asfloat(v41), asfloat(v43))); // 0022ec
                            v38 = select(m40, 0x3e8dd1dcu, 0x00000000u); // 0022f4
                            v48 = asuint(fmad(asfloat(0x3f60ad1eu), asfloat(v44), asfloat(v48))); // 002300
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v43), asfloat(v42)), 0.0f); v41 = asuint(t.x); } // 002308
                            v42 = v27; // 002314
                            v43 = v27; // 002318
                            v40 = asuint(fadd(asfloat(v40), asfloat(v38))); // 00231c
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v47), asfloat(v48)), 0.0f); v44 = asuint(t.x); } // 002320
                            v48 = asuint(mul_legacy(asfloat(0x3f5db3d0u), asfloat(v35))); // 00232c
                            v42 = asuint(fmad(asfloat(0xbf4c9054u), asfloat(v36), asfloat(v42))); // 002334
                            v47 = v27; // 00233c
                            v43 = asuint(fmad(asfloat(0xbf60ad1eu), asfloat(v36), asfloat(v43))); // 002340
                            v45 = asuint(fmad(asfloat(v38), asfloat(v46), asfloat(v45))); // 002348
                            v48 = asuint(fmad(asfloat(0x3f00000du), asfloat(v30), fneg(asfloat(v48)))); // 00234c
                            v30 = asuint(mul_legacy(asfloat(0x3f441b77u), asfloat(v30))); // 002358
                            v47 = asuint(fmad(asfloat(0xbf756862u), asfloat(v36), asfloat(v47))); // 002360
                            v49 = asuint(fmad(asfloat(0x3f756862u), asfloat(v48), asfloat(v49))); // 002368
                            v48 = asuint(mul_legacy(asfloat(0x3f5db3d0u), asfloat(v39))); // 002370
                            v30 = asuint(fmad(asfloat(0x3f248dc2u), asfloat(v35), asfloat(v30))); // 002378
                            v35 = v25; // 002380
                            v48 = asuint(fmad(asfloat(0xbf00000du), asfloat(v37), fneg(asfloat(v48)))); // 002384
                            v35 = asuint(fmad(asfloat(0x3f855ec6u), asfloat(v30), asfloat(v35))); // 002390
                            v30 = asuint(mul_legacy(asfloat(0x3f441b77u), asfloat(v37))); // 002398
                            v37 = v26; // 0023a0
                            v50 = asuint(fmad(asfloat(0x3f756862u), asfloat(v48), asfloat(v50))); // 0023a4
                            v30 = asuint(fmad(asfloat(0x3f248dc2u), asfloat(v39), fneg(asfloat(v30)))); // 0023ac
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v49), asfloat(v50)), 0.0f); v48 = asuint(t.x); } // 0023b8
                            v37 = asuint(fmad(asfloat(0x3f855ec6u), asfloat(v30), asfloat(v37))); // 0023c4
                            { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v35), asfloat(v37)), 0.0f); v30 = asuint(t.x); } // 0023cc
                            v35 = v27; // 0023e4
                            v35 = asuint(fmad(asfloat(0xbf855ec6u), asfloat(v36), asfloat(v35))); // 0023e8
                            { uint2 w = cbv_off(cb_1_e0, 0x00000050u); uint2 q0 = view_dword2(w, 0u); s50=q0.x; s51=q0.y; } // 0023f4
                            { uint2 w = cbv_off(cb_1_e0, 0x00000070u); uint4 q0 = view_dword4(w, 0u); s52=q0.x; s53=q0.y; s54=q0.z; s55=q0.w; } // 0023fc
                            v28 = asuint(fmad(asfloat(s51), asfloat(v28), asfloat(s50))); // 002408
                            m42 = (asfloat(v42) > asfloat(v41)); // 002414
                            m44 = (asfloat(v43) > asfloat(v44)); // 002420
                            v42 = select(m42, 0x3e4dbeb0u, 0x00000000u); // 002428
                            v43 = select(m44, 0x3dfa9710u, 0x00000000u); // 002434
                            v40 = asuint(fadd(asfloat(v40), asfloat(v42))); // 002440
                            v45 = asuint(fmad(asfloat(v42), asfloat(v41), asfloat(v45))); // 002444
                            v40 = asuint(fadd(asfloat(v40), asfloat(v43))); // 002448
                            v45 = asuint(fmad(asfloat(v43), asfloat(v44), asfloat(v45))); // 00244c
                            m46 = (asfloat(v47) > asfloat(v48)); // 002454
                            v47 = select(m46, 0x3d2979e0u, 0x00000000u); // 00245c
                            m48 = (asfloat(v35) > asfloat(v30)); // 00246c
                            v40 = asuint(fadd(asfloat(v40), asfloat(v47))); // 002474
                            v45 = asuint(fmad(asfloat(v47), asfloat(v48), asfloat(v45))); // 002478
                            v35 = select(m48, 0xbd2bd8c0u, 0x00000000u); // 00247c
                            v36 = asuint(fadd(asfloat(v40), asfloat(v35))); // 002488
                            v45 = asuint(fmad(asfloat(v35), asfloat(v30), asfloat(v45))); // 00248c
                            v35 = s52; // 002490
                            v37 = asuint(vmax(asfloat(0x3727c5acu), asfloat(v36))); // 002494
                            v35 = select(m8, s53, v35); // 00249c
                            m8 = or(0.0f < asfloat(v36), 0.0f > asfloat(v36)); // 0024a4
                            v37 = asuint(rcp_(asfloat(v37))); // 0024ac
                            v35 = select(m10, s54, v35); // 0024b0
                            v35 = select(m12, s55, v35); // 0024b8
                            v30 = asuint(fmad(asfloat(v37), fneg(asfloat(v45)), asfloat(v27))); // 0024c0
                            v28 = asuint(mul_legacy(asfloat(v28), asfloat(v35))); // 0024c8
                            v28 = asuint(mul_legacy(asfloat(v28), asfloat(v30))); // 0024cc
                            v28 = select(m8, v28, 0x00000000u); // 0024d0
                            v30 = asuint(mul_legacy(asfloat(0x3b23d70au), asfloat(v28))); // 0024d8
                            m8 = (asfloat(0x42c80000u) <= asfloat(v28)); // 0024e0
                            v28 = asuint(saturate(mul_legacy(asfloat(v28), asfloat(v29)))); // 0024ec
                            v30 = select(m8, v30, 0x00000000u); // 0024f4
                            v28 = asuint(vmax(asfloat(0x3d000000u), asfloat(v28))); // 0024fc
                            v28 = asuint(mul_legacy(asfloat(v28), asfloat(v28))); // 002504
                            v29 = asuint(vmin(asfloat(0x3a800000u), asfloat(v28))); // 002508
                            v29 = asuint(saturate(fadd(asfloat(0xba800000u), asfloat(v29)))); // 002510
                            v29 = select(m14, 0x00000000u, v29); // 00251c
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 002524
                            v34 = asuint(vmin(asfloat(0x3b2f953cu), asfloat(v28))); // 002528
                            v34 = asuint(saturate(fadd(asfloat(0xba800000u), asfloat(v34)))); // 002530
                            v34 = select(m16, 0x00000000u, v34); // 00253c
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 002544
                            v34 = asuint(vmin(asfloat(0x3bf0e65cu), asfloat(v28))); // 002548
                            v34 = asuint(saturate(fadd(asfloat(0xbb2f953cu), asfloat(v34)))); // 002550
                            v34 = select(m18, 0x00000000u, v34); // 00255c
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 002564
                            v34 = asuint(vmin(asfloat(0x3c800000u), asfloat(v28))); // 002568
                            v34 = asuint(saturate(fadd(asfloat(0xbbf0e65cu), asfloat(v34)))); // 002570
                            v34 = select(m20, 0x00000000u, v34); // 00257c
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 002584
                            v34 = asuint(vmin(asfloat(0x3ce9b372u), asfloat(v28))); // 002588
                            v34 = asuint(saturate(fadd(asfloat(0xbc800000u), asfloat(v34)))); // 002590
                            v34 = select(m22, 0x00000000u, v34); // 00259c
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 0025a4
                            v34 = asuint(vmin(asfloat(0x3d40e0bfu), asfloat(v28))); // 0025a8
                            v34 = asuint(saturate(fadd(asfloat(0xbce9b372u), asfloat(v34)))); // 0025b0
                            v34 = select(m24, 0x00000000u, v34); // 0025bc
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 0025c4
                            v34 = asuint(vmin(asfloat(0x3d9425eau), asfloat(v28))); // 0025c8
                            v34 = asuint(saturate(fadd(asfloat(0xbd40e0bfu), asfloat(v34)))); // 0025d0
                            v34 = select(m26, 0x00000000u, v34); // 0025dc
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 0025e4
                            v34 = asuint(vmin(asfloat(0x3dd7a8eau), asfloat(v28))); // 0025e8
                            v34 = asuint(saturate(fadd(asfloat(0xbd9425eau), asfloat(v34)))); // 0025f0
                            v34 = select(m28, 0x00000000u, v34); // 0025fc
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 002604
                            v34 = asuint(vmin(asfloat(0x3e168a5fu), asfloat(v28))); // 002608
                            v34 = asuint(saturate(fadd(asfloat(0xbdd7a8eau), asfloat(v34)))); // 002610
                            v34 = select(m30, 0x00000000u, v34); // 00261c
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 002624
                            v34 = asuint(vmin(asfloat(0x3e4b425eu), asfloat(v28))); // 002628
                            v34 = asuint(saturate(fadd(asfloat(0xbe168a5fu), asfloat(v34)))); // 002630
                            v34 = select(m32, 0x00000000u, v34); // 00263c
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 002644
                            v34 = asuint(vmin(asfloat(0x3e858518u), asfloat(v28))); // 002648
                            v34 = asuint(saturate(fadd(asfloat(0xbe4b425eu), asfloat(v34)))); // 002650
                            v34 = select(m34, 0x00000000u, v34); // 00265c
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 002664
                            v34 = asuint(vmin(asfloat(0x3eab77bfu), asfloat(v28))); // 002668
                            v34 = asuint(saturate(fadd(asfloat(0xbe858518u), asfloat(v34)))); // 002670
                            v34 = select(m36, 0x00000000u, v34); // 00267c
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 002684
                            v34 = asuint(vmin(asfloat(0x3ed7ffffu), asfloat(v28))); // 002688
                            v34 = asuint(saturate(fadd(asfloat(0xbeab77bfu), asfloat(v34)))); // 002690
                            v34 = select(m38, 0x00000000u, v34); // 00269c
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 0026a4
                            v34 = asuint(vmin(asfloat(0x3f05d25au), asfloat(v28))); // 0026a8
                            v34 = asuint(saturate(fadd(asfloat(0xbed7ffffu), asfloat(v34)))); // 0026b0
                            v34 = select(m40, 0x00000000u, v34); // 0026bc
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 0026c4
                            v34 = asuint(vmin(asfloat(0x3f237657u), asfloat(v28))); // 0026c8
                            v34 = asuint(saturate(fadd(asfloat(0xbf05d25au), asfloat(v34)))); // 0026d0
                            v34 = select(m42, 0x00000000u, v34); // 0026dc
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 0026e4
                            v34 = asuint(vmin(asfloat(0x3f452f6au), asfloat(v28))); // 0026e8
                            v34 = asuint(saturate(fadd(asfloat(0xbf237657u), asfloat(v34)))); // 0026f0
                            v34 = select(m44, 0x00000000u, v34); // 0026fc
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 002704
                            v34 = asuint(vmin(asfloat(0x3f6b40f6u), asfloat(v28))); // 002708
                            v34 = asuint(saturate(fadd(asfloat(0xbf452f6au), asfloat(v34)))); // 002710
                            v34 = select(m46, 0x00000000u, v34); // 00271c
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 002724
                            v34 = asuint(vmin(asfloat(0x3f8af73au), asfloat(v28))); // 002728
                            v28 = asuint(rcp_(asfloat(v28))); // 002730
                            v34 = asuint(saturate(fadd(asfloat(0xbf6b40f6u), asfloat(v34)))); // 002734
                            v34 = select(m48, 0x00000000u, v34); // 002740
                            v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 002748
                            v28 = asuint(mul_legacy(asfloat(v29), asfloat(v28))); // 00274c
                            v29 = asuint(mul_legacy(asfloat(v28), asfloat(v32))); // 002750
                            v28 = select(vcc, v29, v28); // 002754
                            v29 = asuint(fmad(fneg(asfloat(v28)), asfloat(v28), 1.0f)); // 002758
                            v37 = asuint(mul_legacy(asfloat(v28), asfloat(v28))); // 002760
                            v37 = asuint(fmad(asfloat(v29), asfloat(v30), asfloat(v37))); // 002764
                        }
                        ex = m86; // 002768
                        v34 = 0x3f800000u; // 00276c
                        m20 = true; // 002770
                        v35 = v34; // 002774
                        v36 = v34; // 002778
                        ex = (asfloat(v31) < asfloat(v27)); // 002780
                        if (ex) { // 002784
                            s16 = 0x00000092u; // 002790
                            s17 = 0x00c00000u; // 002794
                            s18 = 0x14500000u; // 00279c
                            s19 = 0x00000000u; // 0027a4
                            { float4 t = tex(s_0_3e0).SampleLevel(samp_1, float2(asfloat(v25), asfloat(v26)), 0.0f); v34 = asuint(t.x); v35 = asuint(t.y); v36 = asuint(t.z); } // 0027ac
                        }
                        ex = m20; // 0027b8
                        v29 = 0x3f800000u; // 0027bc
                        v25 = 0x00000000u; // 0027c0
                        vcc = m84; // 0027c4
                        if (vcc) { // 0027c8
                            v3 = asuint(vmin(vmin(asfloat(v3), asfloat(v4)), asfloat(v5))); // 0027cc
                            v4 = uint(int(asfloat(s61))); // 0027d4
                            v3 = asuint(vmin(1.0f, asfloat(v3))); // 0027d8
                            s8 = v4; // 0027dc (uniform SGPR->int, zero wave op)
                            v4 = asuint(vmin(asfloat(v3), asfloat(v24))); // 0027e0
                            scc = (s8 == 0x00000003u); // 0027e4
                            m8 = select(scc, true, false); // 0027e8
                            v3 = select(m8, v3, v4); // 0027ec
                            s8 = 0x41855556u; // 0027f4
                            v4 = asuint(saturate(fmad(asfloat(v3), asfloat(s8), asfloat(0xc0e00000u)))); // 0027fc
                            v29 = asuint(saturate(fmad(asfloat(v3), asfloat(s8), asfloat(0xc0c00000u)))); // 002808
                            v25 = asuint(mul_legacy(asfloat(v4), asfloat(v4))); // 002814
                        }
                        v24 = asuint(saturate(fadd(asfloat(v25), asfloat(v37)))); // 002818
                        v26 = asuint(saturate(fadd(asfloat(v25), 1.0f))); // 002820
                        v3 = asuint(saturate(fadd(asfloat(v25), asfloat(v34)))); // 00282c
                        v4 = asuint(saturate(fadd(asfloat(v25), asfloat(v35)))); // 002834
                        v5 = asuint(saturate(fadd(asfloat(v25), asfloat(v36)))); // 00283c
                        v32 = asuint(mul_legacy(asfloat(v26), asfloat(v24))); // 002844
                    }
                    ex = m2; m2 = true; // 002848
                    if (ex) { // 00284c
                        { uint2 w = raw_const(s_1_0, sh_1_0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; } // 00285c
                        v24 = asuint(mul_legacy(asfloat(s9), asfloat(v11))); // 002868
                        v24 = asuint(fmad(asfloat(s8), asfloat(v10), asfloat(v24))); // 00286c
                        v24 = asuint(fmad(asfloat(s10), asfloat(v9), asfloat(v24))); // 002870
                        v24 = asuint(saturate(mul_legacy(asfloat(0x40a00000u), asfloat(v24)))); // 002874
                        v25 = asuint(fmad(-2.0f, asfloat(v24), asfloat(0x40400000u))); // 002880
                        v24 = asuint(mul_legacy(asfloat(v24), asfloat(v24))); // 002888
                        v24 = asuint(saturate(fmad(fneg(asfloat(v24)), asfloat(v25), 1.0f))); // 00288c
                        v32 = asuint(mul_legacy(asfloat(v24), asfloat(v32))); // 002894
                    }
                    ex = m2; // 002898
                    v8 = asuint(mul_legacy(asfloat(v32), asfloat(v8))); // 00289c
                    vcc = (asfloat(0x38d1b717u) < asfloat(v32)); // 0028a0
                    m24 = true; // 0028a8
                    v8 = select(vcc, v8, v32); // 0028ac
                    ex = (asfloat(0x38d1b717u) < asfloat(v8)); // 0028b0
                    b_28b8 = ex; // 0028b8
                    if (b_28b8) {
                        v24 = asuint(fsub(1.0f, asfloat(v29))); // 0028bc
                        vcc = !m76; // 0028c0
                        if (vcc) { // 0028c4
                            { uint2 w = cbv_off(cb_1_120, 0x00000118u); s2 = view_dword(w, 0u); } // 0028d4
                            s2 = s2 & 0x00000002u; scc = (s2 != 0u); // 0028e8
                            scc = (s2 == 0x00000000u); // 0028ec
                            if (scc) { // 0028f0
                                { uint2 w = raw_const(s_0_140, sh_0_140, 0x000005fcu); uint2 q0 = view_dword2(w, 0u); s2=q0.x; s3=q0.y; } // 002900
                                v25 = (s2 + v21); // 00290c
                                v26 = (s3 + v20); // 002910
                                m2 = true; // 002914
                                v25 = asuint(float(v25)); // 002918
                                v26 = asuint(float(v26)); // 00291c
                                v25 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v25))); // 002920
                                v26 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v26))); // 002928
                                v27 = asuint(fract_(asfloat(v25))); // 002930
                                vcc = (asfloat(v25) >= fneg(asfloat(v25))); // 002934
                                v25 = select(vcc, v27, (v27 ^ 0x80000000u)); // 00293c
                                v27 = asuint(fract_(asfloat(v26))); // 002944
                                vcc = (asfloat(v26) >= fneg(asfloat(v26))); // 002948
                                v25 = asuint(mul_legacy(asfloat(0x40400000u), asfloat(v25))); // 002950
                                v26 = select(vcc, v27, (v27 ^ 0x80000000u)); // 002958
                                v25 = asuint(fmad(asfloat(0x41100000u), asfloat(v26), asfloat(v25))); // 002960
                                v25 = uint(int(asfloat(v25))); // 002968
                                v25 = (s62 + v25); // 00296c
                                v26 = mul_hi_u32(0x38e38e39u, v25); // 002970
                                v26 = (v26 >> (0x00000001u & 31u)); // 00297c
                                v26 = ((v26 << (0x00000003u & 31u)) + v26); // 002980
                                v26 = (v25 - v26); // 002988
                                v25 = 0x3f666666u; // 00298c
                                ex = (0x00000000u != v26); // 002994
                                uint _t60 = ((v26 << (0x00000002u & 31u)) + 0x0000001cu); // 002998
                                uint _t61 = (0x0000001cu & _t60); // 0029a0
                                uint _t62 = bfe_u32(0x18476352u, _t61, 0x00000004u); // 0029a4
                                uint _t63 = asuint(float(_t62 & 0xffu)); // 0029b0
                                uint _t64 = asuint(mul_legacy(asfloat(0x3dcccccdu), asfloat(_t63))); // 0029b4
                                v25 = select(ex, _t64, v25);
                                ex = m2; // 0029bc
                                v26 = asuint(mul_legacy(0.5f, asfloat(v25))); // 0029c0
                                v27 = asuint(float(v21)); // 0029c4
                                v21 = (v21 >> (0x00000001u & 31u)); // 0029d0
                                v26 = asuint(trunc_(asfloat(v26))); // 0029d4
                                v29 = v27; // 0029d8
                                v31 = v27; // 0029dc
                                v25 = asuint(fmad(asfloat(v25), 0.5f, fneg(asfloat(v26)))); // 0029e0
                                v26 = asuint(float(v20)); // 0029e8
                                v20 = (v20 >> (0x00000001u & 31u)); // 0029ec
                                v28 = asuint(sin_turns(asfloat(v25))); // 0029f0
                                v30 = v26; // 0029f4
                                v32 = v26; // 0029f8
                                v25 = asuint(cos_turns(asfloat(v25))); // 0029fc
                                v31 = asuint(fmad(asfloat(0x3f866666u), asfloat(v28), asfloat(v31))); // 002a00
                                v30 = asuint(fmad(asfloat(0x3f866666u), asfloat(v28), asfloat(v30))); // 002a08
                                v26 = asuint(fmad(asfloat(0xbf866666u), asfloat(v28), asfloat(v26))); // 002a10
                                v32 = asuint(fmad(asfloat(0x3f866666u), asfloat(v25), asfloat(v32))); // 002a18
                                v29 = asuint(fmad(asfloat(0xbf866666u), asfloat(v25), asfloat(v29))); // 002a20
                                v27 = asuint(fmad(asfloat(0x3f866666u), asfloat(v25), asfloat(v27))); // 002a28
                                v28 = uint(asfloat(v30)); // 002a30
                                v26 = uint(asfloat(v26)); // 002a34
                                v30 = uint(asfloat(v32)); // 002a38
                                v25 = uint(asfloat(v29)); // 002a3c
                                v29 = uint(asfloat(v31)); // 002a40
                                v27 = uint(asfloat(v27)); // 002a44
                                v28 = (v28 >> (0x00000001u & 31u)); // 002a48
                                v30 = (v30 >> (0x00000001u & 31u)); // 002a4c
                                v25 = (v25 >> (0x00000001u & 31u)); // 002a50
                                v29 = (v29 >> (0x00000001u & 31u)); // 002a54
                                v26 = (v26 >> (0x00000001u & 31u)); // 002a58
                                v27 = (v27 >> (0x00000001u & 31u)); // 002a5c
                                { float4 t = tex(s_0_6a0).Load(int3(int(v25), int(v28), 0)); v31 = asuint(t.x); } // 002a64
                                { float4 t = tex(s_0_6a0).Load(int3(int(v29), int(v30), 0)); v32 = asuint(t.x); } // 002a70
                                { float4 t = tex(s_0_6a0).Load(int3(int(v27), int(v26), 0)); v34 = asuint(t.x); } // 002a7c
                                { float4 t = tex(s_0_6a0).Load(int3(int(v25), int(v26), 0)); v35 = asuint(t.x); } // 002a88
                                { uint4 t = tex_u(s_0_6e0).Load(int3(int(v29), int(v30), 0)); v29 = t.x; } // 002a94
                                { uint4 t = tex_u(s_0_6e0).Load(int3(int(v25), int(v28), 0)); v28 = t.x; } // 002aa0
                                { uint4 t = tex_u(s_0_6e0).Load(int3(int(v27), int(v26), 0)); v27 = t.x; } // 002aac
                                { uint4 t = tex_u(s_0_6e0).Load(int3(int(v25), int(v26), 0)); v25 = t.x; } // 002ab8
                                { uint4 t = tex_u(s_0_6e0).Load(int3(int(v21), int(v20), 0)); v20 = t.x; } // 002ac4
                                v26 = asuint(rcp_(abs(asfloat(v31)))); // 002ad4
                                v21 = asuint(rcp_(abs(asfloat(v32)))); // 002ae0
                                v32 = asuint(float(v29 & 0xffu)); // 002aec
                                v29 = bfe_u32(v29, 0x0000000du, 0x00000001u); // 002af0
                                v36 = bfe_u32(v25, 0x0000000du, 0x00000001u); // 002afc
                                v25 = asuint(float(v25 & 0xffu)); // 002b04
                                v30 = asuint(rcp_(abs(asfloat(v34)))); // 002b08
                                v26 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v26), 1.0f)); // 002b10
                                v34 = bfe_u32(v28, 0x0000000du, 0x00000001u); // 002b18
                                v29 = asuint(float(v29 & 0xffu)); // 002b20
                                v25 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v25))); // 002b24
                                v31 = asuint(rcp_(abs(asfloat(v35)))); // 002b2c
                                v21 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v21), 1.0f)); // 002b34
                                m8 = (asfloat(0x3d99999au) > abs(asfloat(v26))); // 002b3c
                                v26 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v32))); // 002b48
                                v35 = bfe_u32(v27, 0x0000000du, 0x00000001u); // 002b50
                                v34 = asuint(float(v34 & 0xffu)); // 002b58
                                m2 = (asfloat(0x3d99999au) > abs(asfloat(v21))); // 002b5c
                                v21 = asuint(float(v28 & 0xffu)); // 002b68
                                v28 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v30), 1.0f)); // 002b6c
                                v30 = select(m8, 0x3f800000u, 0x00000000u); // 002b74
                                v27 = asuint(float(v27 & 0xffu)); // 002b7c
                                v32 = select(m2, 0x3f800000u, 0x00000000u); // 002b80
                                v21 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v21))); // 002b88
                                m2 = (asfloat(0x3d99999au) > abs(asfloat(v28))); // 002b90
                                v28 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v31), 1.0f)); // 002b9c
                                v26 = asuint(mul_legacy(asfloat(v26), asfloat(v26))); // 002ba4
                                v31 = asuint(fadd(asfloat(v30), asfloat(v32))); // 002ba8
                                v29 = asuint(fadd(asfloat(v34), asfloat(v29))); // 002bac
                                v33 = select(m2, 0x3f800000u, 0x00000000u); // 002bb0
                                m2 = (asfloat(0x3d99999au) > abs(asfloat(v28))); // 002bb8
                                v34 = asuint(float(v35 & 0xffu)); // 002bc4
                                v27 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v27))); // 002bc8
                                v26 = asuint(mul_legacy(asfloat(v26), asfloat(v32))); // 002bd0
                                v21 = asuint(mul_legacy(asfloat(v21), asfloat(v21))); // 002bd4
                                v28 = select(m2, 0x3f800000u, 0x00000000u); // 002bd8
                                v31 = asuint(fadd(asfloat(v31), asfloat(v33))); // 002be0
                                v32 = (v20 >> (0x0000000du & 31u)); // 002be8
                                v35 = asuint(float(v36 & 0xffu)); // 002bec
                                v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 002bf0
                                v20 = asuint(float(v20 & 0xffu)); // 002bf4
                                v26 = asuint(fmad(asfloat(v21), asfloat(v30), asfloat(v26))); // 002bf8
                                v21 = asuint(fadd(asfloat(v31), asfloat(v28))); // 002bfc
                                v27 = asuint(mul_legacy(asfloat(v27), asfloat(v27))); // 002c00
                                v30 = (0x00000001u & v32); // 002c04
                                v29 = asuint(fadd(asfloat(v29), asfloat(v35))); // 002c08
                                v20 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v20))); // 002c0c
                                v25 = asuint(mul_legacy(asfloat(v25), asfloat(v25))); // 002c14
                                v26 = asuint(fmad(asfloat(v27), asfloat(v33), asfloat(v26))); // 002c18
                                v31 = asuint(rcp_(asfloat(v21))); // 002c1c
                                vcc = (0x00000001u == v30); // 002c20
                                m2 = (0.0f < asfloat(v29)); // 002c24
                                v20 = asuint(mul_legacy(asfloat(v20), asfloat(v20))); // 002c2c
                                v26 = asuint(fmad(asfloat(v25), asfloat(v28), asfloat(v26))); // 002c30
                                vcc = or(vcc, m2); // 002c34
                                m2 = (0.0f == asfloat(v21)); // 002c38
                                v20 = select(vcc, 0x00000000u, v20); // 002c40
                                v25 = asuint(mul_legacy(asfloat(v26), asfloat(v31))); // 002c48
                                v20 = select(m2, v20, v25); // 002c4c
                                v21 = asuint(saturate(vmax(asfloat(v20), asfloat(v20)))); // 002c54
                                v20 = select(vcc, v20, v21); // 002c5c
                            } else {
                                { uint4 t = tex_u(s_0_6e0).Load(int3(int(v21), int(v20), 0)); v20 = t.x; } // 002c6c
                                v20 = asuint(float(v20 & 0xffu)); // 002c7c
                                v20 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v20))); // 002c80
                                v20 = asuint(saturate(mul_legacy(asfloat(v20), asfloat(v20)))); // 002c88
                            }
                            v21 = asuint(mul_legacy(asfloat(v20), asfloat(v8))); // 002c90
                            v20 = asuint(mul_legacy(asfloat(v20), asfloat(v8))); // 002c94
                            v8 = v21; // 002c98
                        } else {
                            v20 = v8; // 002c64
                        }
                        vcc = (asfloat(0x38d1b717u) < asfloat(v8)); // 002ca0
                        m2 = (asfloat(0x38d1b717u) < asfloat(v20)); // 002ca8
                        m2 = or(vcc, m2); // 002cb4
                        m26 = true; ex = m2; // 002cb8
                        b_2cbc = ex; // 002cbc
                        if (b_2cbc) {
                            v20 = (v12 >> (0x00000003u & 31u)); // 002cd0
                            v21 = (0x00000003u & v12); // 002cd4
                            v24 = asuint(saturate(fmad(asfloat(v24), -2.0f, 1.0f))); // 002cd8
                            v25 = asuint(mul_legacy(asfloat(v10), asfloat(v2))); // 002ce0
                            v20 = (0x00000001u & v20); // 002ce4
                            vcc = (0x00000001u == v21); // 002ce8
                            m2 = (0.0f == asfloat(v24)); // 002cec
                            v21 = asuint(mul_legacy(asfloat(v9), asfloat(v2))); // 002cf4
                            { uint2 w = cbv_off(cb_1_120, 0x00000060u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 002cfc
                            { uint2 w = cbv_off(cb_1_120, 0x00000128u); s20 = view_dword(w, 0u); } // 002d04
                            { uint2 w = raw_const(s_1_0, sh_1_0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s12=q0.x; s13=q0.y; s14=q0.z; s15=q0.w; } // 002d0c
                            m8 = (0x00000001u == v20); // 002d18
                            v20 = asuint(mul_legacy(asfloat(v11), asfloat(v2))); // 002d20
                            m10 = or(vcc, m8); // 002d24
                            vcc = and(m10, m2); // 002d28
                            v15 = asuint(fmad(asfloat(s19), asfloat(v25), asfloat(v15))); // 002d30
                            v14 = asuint(fmad(asfloat(s19), asfloat(v20), asfloat(v14))); // 002d34
                            v13 = asuint(fmad(asfloat(s19), asfloat(v21), asfloat(v13))); // 002d38
                            scc = (s20 != 0x00000000u); // 002d3c
                            m28 = select(scc, true, false); // 002d40
                            m10 = true; ex = vcc; // 002d44
                            { uint2 w = cbv_off(cb_1_120, 0x000000b8u); s15 = view_dword(w, 0u); } // 002d58
                            uint _t65 = s15; // 002d64
                            v20 = select(ex, _t65, v20);
                            ex = and(m10, !ex); // 002d68
                            { uint2 w = cbv_off(cb_1_120, 0x00000074u); s15 = view_dword(w, 0u); } // 002d7c
                            uint _t66 = asuint(fmad(asfloat(s15), asfloat(v24), asfloat(s17))); // 002d88
                            v20 = select(ex, _t66, v20);
                            ex = m10; // 002d90
                            v25 = s16; // 002d94
                            v26 = s18; // 002d98
                            m10 = true; ex = vcc; // 002d9c
                            { uint2 w = cbv_off(cb_1_120, 0x00000098u); s15 = view_dword(w, 0u); } // 002db0
                            uint _t67 = s15; // 002dbc
                            v26 = select(ex, _t67, v26);
                            ex = and(m10, !ex); // 002dc0
                            { uint2 w = cbv_off(cb_1_120, 0x00000078u); s15 = view_dword(w, 0u); } // 002dd4
                            uint _t68 = asuint(fmad(asfloat(s15), asfloat(v24), asfloat(v26))); // 002de0
                            v26 = select(ex, _t68, v26);
                            ex = m10; // 002de4
                            { uint2 w = cbv_off(cb_1_120, 0x000000f0u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 002df4
                            m10 = true; ex = vcc; // 002dfc
                            uint _t69 = s18; // 002e08
                            v21 = select(ex, _t69, v21);
                            ex = and(m10, !ex); // 002e0c
                            uint _t70 = asuint(fmad(asfloat(s17), asfloat(v24), asfloat(s16))); // 002e18
                            v21 = select(ex, _t70, v21);
                            ex = m10; // 002e20
                            m10 = true; ex = vcc; // 002e24
                            { uint2 w = cbv_off(cb_1_120, 0x000000b4u); s15 = view_dword(w, 0u); } // 002e3c
                            uint _t71 = s15; // 002e48
                            v27 = select(ex, _t71, v27);
                            ex = and(m10, !ex); // 002e4c
                            { uint2 w = cbv_off(cb_1_120, 0x00000070u); s15 = view_dword(w, 0u); } // 002e64
                            uint _t72 = asuint(fmad(asfloat(s15), asfloat(v24), asfloat(v25))); // 002e70
                            v27 = select(ex, _t72, v27);
                            ex = m10; // 002e78
                            m10 = (m2 != true); // 002e7c
                            ex = m10; m10 = true; // 002e80
                            { uint2 w = cbv_off(cb_1_120, 0x00000100u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 002e94
                            { uint2 w = cbv_off(cb_1_120, 0x00000110u); s15 = view_dword(w, 0u); } // 002e9c
                            uint _t73 = asuint(fsub(asfloat(s17), asfloat(s16))); // 002ea8
                            uint _t74 = asuint(fsub(asfloat(v2), asfloat(s16))); // 002eb0
                            uint _t75 = asuint(fsub(asfloat(s18), asfloat(v21))); // 002eb4
                            uint _t76 = asuint(fsub(asfloat(s19), asfloat(v27))); // 002eb8
                            uint _t77 = asuint(fsub(asfloat(s15), asfloat(v26))); // 002ebc
                            uint _t78 = asuint(rcp_(asfloat(_t73))); // 002ec0
                            uint _t79 = asuint(saturate(mul_legacy(asfloat(_t74), asfloat(_t78)))); // 002ec4
                            uint _t80 = asuint(mul_legacy(asfloat(_t79), asfloat(_t79))); // 002ecc
                            uint _t81 = asuint(fmad(-2.0f, asfloat(_t79), asfloat(0x40400000u))); // 002ed0
                            uint _t82 = asuint(mul_legacy(asfloat(_t80), asfloat(_t81))); // 002ed8
                            uint _t83 = asuint(fmad(asfloat(_t77), asfloat(_t82), asfloat(v26))); // 002edc
                            uint _t84 = asuint(fmad(asfloat(_t76), asfloat(_t82), asfloat(v27))); // 002ee0
                            uint _t85 = asuint(fmad(asfloat(_t82), asfloat(_t75), asfloat(v21))); // 002ee4
                            v21 = select(ex, _t85, v21);
                            v25 = select(ex, _t82, v25);
                            v26 = select(ex, _t83, v26);
                            v27 = select(ex, _t84, v27);
                            v28 = select(ex, _t80, v28);
                            v29 = select(ex, _t75, v29);
                            v30 = select(ex, _t76, v30);
                            v31 = select(ex, _t77, v31);
                            ex = m10; // 002ee8
                            v25 = 0x3f666666u; // 002eec
                            m8 = (m8 != true); // 002ef4
                            m16 = true; ex = m8; // 002efc
                            { uint2 w = cbv_off(cb_1_120, 0x00000114u); s8 = view_dword(w, 0u); } // 002f10
                            uint _t86 = s8; // 002f1c
                            v25 = select(ex, _t86, v25);
                            ex = m16; // 002f20
                            v12 = (v12 >> (0x00000006u & 31u)); // 002f24
                            v12 = (0x00000001u & v12); // 002f28
                            m8 = (0x00000001u == v12); // 002f2c
                            m8 = or(m8, vcc); // 002f34
                            m16 = true; ex = m8; // 002f38
                            uint _t87 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 002f40
                            s8 = 0x3ba3d70au; // 002f44
                            uint _t88 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v23), asfloat(s8))); // 002f4c
                            uint _t89 = asuint(fmad(asfloat(v19), asfloat(v10), asfloat(_t87))); // 002f58
                            uint _t90 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(_t89))); // 002f5c
                            uint _t91 = asuint(mul_legacy(asfloat(_t90), asfloat(_t90))); // 002f60
                            uint _t92 = asuint(saturate(fmad(fneg(asfloat(_t91)), asfloat(_t91), 1.0f))); // 002f64
                            uint _t93 = asuint(mul_legacy(asfloat(_t92), asfloat(_t88))); // 002f6c
                            uint _t94 = asuint(fmad(asfloat(_t93), asfloat(v19), asfloat(v15))); // 002f70
                            uint _t95 = asuint(fmad(asfloat(_t93), asfloat(v17), asfloat(v14))); // 002f74
                            uint _t96 = asuint(fmad(asfloat(_t93), asfloat(v18), asfloat(v13))); // 002f78
                            v12 = select(ex, _t93, v12);
                            v13 = select(ex, _t96, v13);
                            v14 = select(ex, _t95, v14);
                            v15 = select(ex, _t94, v15);
                            v28 = select(ex, _t88, v28);
                            ex = and(m16, !ex); // 002f7c
                            uint _t97 = (0x00000c20u & v16); // 002f84
                            m10 = and(ex, (0x00000005u != v22)); // 002f8c
                            m8 = and(ex, (0x00000000u == _t97)); // 002f94
                            m0 = and(m0, m8); // 002f9c
                            m0 = and(m0, m10); // 002fa0
                            v12 = select(ex, _t97, v12);
                            { bool _t = ex; ex = and(ex, m0); m0 = _t; } // 002fa4
                            uint _t98 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 002fa8
                            s8 = 0x3ba3d70au; // 002fac
                            uint _t99 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v23), asfloat(s8))); // 002fb4
                            uint _t100 = asuint(fmad(asfloat(v19), asfloat(v10), asfloat(_t98))); // 002fc0
                            uint _t101 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(_t100))); // 002fc4
                            uint _t102 = asuint(mul_legacy(asfloat(_t101), asfloat(_t101))); // 002fc8
                            uint _t103 = asuint(saturate(fmad(fneg(asfloat(_t102)), asfloat(_t102), 1.0f))); // 002fcc
                            uint _t104 = asuint(mul_legacy(asfloat(_t103), asfloat(_t99))); // 002fd4
                            uint _t105 = asuint(fmad(asfloat(_t104), asfloat(v19), asfloat(v15))); // 002fd8
                            uint _t106 = asuint(fmad(asfloat(_t104), asfloat(v17), asfloat(v14))); // 002fdc
                            uint _t107 = asuint(fmad(asfloat(_t104), asfloat(v18), asfloat(v13))); // 002fe0
                            v12 = select(ex, _t104, v12);
                            v13 = select(ex, _t107, v13);
                            v14 = select(ex, _t106, v14);
                            v15 = select(ex, _t105, v15);
                            v16 = select(ex, _t99, v16);
                            ex = m16; // 002fe4
                            v12 = 0x3ecccccdu; // 002ff0
                            v12 = select(vcc, v12, 0x40200000u); // 002ff8
                            v12 = asuint(vmax(asfloat(v2), asfloat(v12))); // 003000
                            v16 = asuint(mul_legacy(asfloat(v12), asfloat(v27))); // 003004
                            v12 = asuint(sqrt_(asfloat(v26))); // 003008
                            { uint2 w = cbv_off(cb_1_120, 0x000000fcu); s8 = view_dword(w, 0u); } // 003010
                            ex = m2; m2 = true; // 003018
                            uint _t108 = 0x3e4ccccdu; // 003020
                            uint _t109 = select(vcc, _t108, 0x41000000u); // 003028
                            uint _t110 = asuint(vmin(asfloat(_t109), asfloat(v16))); // 003030
                            uint _t111 = s8; // 003038
                            v17 = select(ex, _t111, v17);
                            v18 = select(ex, _t110, v18);
                            ex = and(m2, !ex); // 00303c
                            uint _t112 = asuint(fmad(asfloat(0x3f266666u), asfloat(v24), 1.0f)); // 003044
                            s0 = s8 & 0xffffffefu; scc = (s0 != 0u); // 003054
                            uint _t113 = s0; // 00305c
                            m0 = and(ex, (asfloat(v24) > asfloat(v23))); // 003060
                            uint _t114 = asuint(fmad(asfloat(v16), asfloat(_t112), asfloat(0xc1000000u))); // 003068
                            uint _t115 = select(m0, _t113, s8); // 003070
                            uint _t116 = asuint(fmad(asfloat(_t114), asfloat(v24), asfloat(0x41000000u))); // 003078
                            v17 = select(ex, _t115, v17);
                            v18 = select(ex, _t116, v18);
                            v19 = select(ex, _t114, v19);
                            ex = m2; // 003080
                            v19 = asuint(mul_legacy(asfloat(s13), asfloat(v11))); // 003084
                            v11 = asuint(mul_legacy(asfloat(s12), asfloat(v18))); // 003088
                            v16 = asuint(mul_legacy(asfloat(s13), asfloat(v18))); // 00308c
                            v18 = asuint(mul_legacy(asfloat(s14), asfloat(v18))); // 003090
                            m8 = (vcc != true); // 003098
                            v19 = asuint(fmad(asfloat(s12), asfloat(v10), asfloat(v19))); // 00309c
                            v10 = (0xfffffffdu + v22); // 0030a0
                            v19 = asuint(fmad(asfloat(s14), asfloat(v9), asfloat(v19))); // 0030a4
                            m0 = (0x00000001u < v10); // 0030a8
                            v10 = 0x3c4ccccdu; // 0030b0
                            m2 = (asfloat(0x80000000u) > asfloat(v19)); // 0030b8
                            m0 = and(m0, m8); // 0030c4
                            v9 = select(m2, 0x3f800000u, 0x00000000u); // 0030c8
                            m8 = true; ex = m0; // 0030d0
                            { uint2 w = cbv_off(cb_1_120, 0x0000009cu); s0 = view_dword(w, 0u); } // 0030e4
                            uint _t117 = s0; // 0030f0
                            v10 = select(ex, _t117, v10);
                            ex = m8; // 0030f4
                            v19 = 0x3f933333u; // 003108
                            v24 = asuint(fsub(asfloat(v15), asfloat(v11))); // 003110
                            v16 = asuint(fsub(asfloat(v14), asfloat(v16))); // 003114
                            v28 = select(m28, 0x40000000u, 0x3f800000u); // 003118
                            v18 = asuint(fsub(asfloat(v13), asfloat(v18))); // 003120
                            v11 = select(vcc, v19, 0x3fa00000u); // 003124
                            v22 = 0x40c00000u; // 00312c
                            v27 = (v17 >> (0x00000002u & 31u)); // 003134
                            v29 = (v17 >> (0x00000009u & 31u)); // 003138
                            v22 = select(vcc, v22, 0x42000000u); // 00313c
                            v29 = (0x00000001u & v29); // 003144
                            v22 = asuint(rcp_(asfloat(v22))); // 003148
                            { uint2 w = cbv_off(cb_1_100, 0x00000168u); uint2 q0 = view_dword2(w, 0u); s30=q0.x; s31=q0.y; } // 003150
                            { uint2 w = cbv_off(cb_1_120, 0x000001f0u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; uint4 q4 = view_dword4(w, 4u); s12=q4.x; s13=q4.y; s14=q4.z; s15=q4.w; uint4 q8 = view_dword4(w, 8u); s16=q8.x; s17=q8.y; s18=q8.z; s19=q8.w; uint4 q12 = view_dword4(w, 12u); s20=q12.x; s21=q12.y; s22=q12.z; s23=q12.w; } // 003158
                            { uint2 w = cbv_off(cb_1_100, 0x00000178u); uint2 q0 = view_dword2(w, 0u); s28=q0.x; s29=q0.y; } // 003160
                            v32 = asuint(mul_legacy(asfloat(s31), asfloat(v15))); // 00316c
                            v19 = asuint(mul_legacy(asfloat(s11), asfloat(v24))); // 003170
                            v26 = asuint(mul_legacy(asfloat(s9), asfloat(v24))); // 003174
                            v30 = asuint(mul_legacy(asfloat(s8), asfloat(v24))); // 003178
                            { uint2 w = cbv_off(cb_1_100, 0x00000188u); uint2 q0 = view_dword2(w, 0u); s8=q0.x; s9=q0.y; } // 00317c
                            { uint2 w = cbv_off(cb_1_100, 0x00000198u); uint2 q0 = view_dword2(w, 0u); s0=q0.x; s1=q0.y; } // 003184
                            v19 = asuint(fmad(asfloat(s15), asfloat(v16), asfloat(v19))); // 00318c
                            v26 = asuint(fmad(asfloat(s13), asfloat(v16), asfloat(v26))); // 003190
                            v30 = asuint(fmad(asfloat(s12), asfloat(v16), asfloat(v30))); // 003194
                            v34 = asuint(mul_legacy(asfloat(s10), asfloat(v24))); // 003198
                            v32 = asuint(fmad(asfloat(s29), asfloat(v14), asfloat(v32))); // 00319c
                            v19 = asuint(fmad(asfloat(s19), asfloat(v18), asfloat(v19))); // 0031a0
                            v26 = asuint(fmad(asfloat(s17), asfloat(v18), asfloat(v26))); // 0031a4
                            v30 = asuint(fmad(asfloat(s16), asfloat(v18), asfloat(v30))); // 0031a8
                            v15 = asuint(mul_legacy(asfloat(s30), asfloat(v15))); // 0031ac
                            v34 = asuint(fmad(asfloat(s14), asfloat(v16), asfloat(v34))); // 0031b0
                            v19 = asuint(fadd(asfloat(s23), asfloat(v19))); // 0031b4
                            v26 = asuint(fsub(fneg(asfloat(s21)), asfloat(v26))); // 0031b8
                            v30 = asuint(fadd(asfloat(s20), asfloat(v30))); // 0031c0
                            v15 = asuint(fmad(asfloat(s28), asfloat(v14), asfloat(v15))); // 0031c4
                            v34 = asuint(fmad(asfloat(s18), asfloat(v18), asfloat(v34))); // 0031c8
                            v31 = asuint(rcp_(asfloat(v19))); // 0031cc
                            v33 = asuint(fmul(fadd(asfloat(v26), asfloat(v19)), 0.5f)); // 0031d0
                            v19 = asuint(fmul(fadd(asfloat(v30), asfloat(v19)), 0.5f)); // 0031d8
                            v32 = asuint(fmad(asfloat(s9), asfloat(v13), asfloat(v32))); // 0031e4
                            v15 = asuint(fmad(asfloat(s8), asfloat(v13), asfloat(v15))); // 0031e8
                            v16 = asuint(fadd(asfloat(s1), asfloat(v32))); // 0031ec
                            v32 = asuint(fadd(asfloat(s0), asfloat(v15))); // 0031f0
                            v24 = asuint(fmad(asfloat(v33), asfloat(v31), fneg(asfloat(v7)))); // 0031f4
                            v14 = asuint(fmad(asfloat(v19), asfloat(v31), fneg(asfloat(v6)))); // 0031fc
                            v15 = 0xffffffffu; // 003204
                            v18 = asuint(rcp_(asfloat(v16))); // 003208
                            v16 = (0x00000001u & v27); // 00320c
                            v26 = asuint(mul_legacy(asfloat(v24), asfloat(v22))); // 003210
                            v24 = asuint(mul_legacy(asfloat(v14), asfloat(v22))); // 003214
                            v14 = asuint(fadd(asfloat(s22), asfloat(v34))); // 003218
                            m0 = true; // 00321c
                            vcc = (0x00000001u == v16); // 003220
                            v13 = asuint(mul_legacy(asfloat(s65), asfloat(v26))); // 003224
                            v30 = asuint(mul_legacy(asfloat(s64), asfloat(v24))); // 003228
                            v27 = asuint(mul_legacy(asfloat(v14), asfloat(v31))); // 00322c
                            v14 = select(vcc, v21, v20); // 003230
                            v13 = asuint(mul_legacy(asfloat(v13), asfloat(v13))); // 003234
                            v16 = asuint(fmad(asfloat(v18), fneg(asfloat(v32)), asfloat(v27))); // 003238
                            v13 = asuint(fmad(asfloat(v30), asfloat(v30), asfloat(v13))); // 003240
                            v30 = asuint(mul_legacy(asfloat(v24), asfloat(v28))); // 003244
                            v21 = asuint(mul_legacy(asfloat(v16), asfloat(v22))); // 003248
                            v16 = select(vcc, v25, v12); // 00324c
                            v25 = asuint(mul_legacy(asfloat(v32), asfloat(v18))); // 003250
                            v13 = asuint(rsq_(asfloat(v13))); // 003254
                            v32 = asuint(mul_legacy(asfloat(v26), asfloat(v28))); // 003258
                            v28 = asuint(mul_legacy(asfloat(v21), asfloat(v28))); // 00325c
                            v18 = asuint(mul_legacy(asfloat(v19), asfloat(v31))); // 003260
                            v19 = asuint(mul_legacy(asfloat(v33), asfloat(v31))); // 003264
                            v6 = asuint(fmad(asfloat(v30), asfloat(v13), asfloat(v6))); // 003268
                            v7 = asuint(fmad(asfloat(v32), asfloat(v13), asfloat(v7))); // 00326c
                            v25 = asuint(fmad(asfloat(v28), asfloat(v13), asfloat(v25))); // 003270
                            v13 = 0x3f800000u; // 003274
                            ex = (0x00000001u == v29); // 003278
                            uint _t118 = asuint(fsub(asfloat(v27), asfloat(v25))); // 00327c
                            uint _t119 = asuint(fsub(asfloat(v25), asfloat(_t118))); // 003280
                            uint _t120 = asuint(vmax(abs(asfloat(_t118)), asfloat(_t119))); // 003284
                            uint _t121 = 0x00000000u; // 00328c
                            v13 = select(ex, _t120, v13);
                            v15 = select(ex, _t121, v15);
                            ex = m0; // 003290
                            v28 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v6))); // 00329c
                            v29 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v7))); // 0032a4
                            v30 = (0x00000020u & v17); // 0032ac
                            v27 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v25))); // 0032b0
                            m28 = true; // 0032b8
                            { uint2 w = cbv_off(cb_0_880, 0x00000218u); s0 = view_dword(w, 0u); } // 0032c0
                            s1 = 0x00c00000u; // 0032c8
                            s2 = 0x14000000u; // 0032d0
                            s3 = 0x00000000u; // 0032d4
                            s0 = s0 << (0x00000005u & 31u); scc = (s0 != 0u); // 0032dc
                            heap0 = s0; // 0032e0
                            s0 = 0x000001b6u; // 0032e8
                            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v28), asfloat(v29)), 0.0f); v28 = asuint(t.x); } // 0032f0
                            vcc = (0.0f > asfloat(v28)); // 003300
                            v29 = (0x7fffffffu & v28); // 003304
                            v28 = select(vcc, v12, v16); // 00330c
                            ex = (0x00000000u == v30); // 003310
                            if (ex) { // 003314
                                m2 = true; // 003318
                                ex = (0xffffffffu == v15); // 00331c
                                uint _t122 = asuint(fadd(asfloat(s63), 1.0f)); // 003324
                                uint _t123 = select(vcc, v14, v20); // 00332c
                                m16 = ex; // 003330
                                uint _t124 = asuint(fsub(asfloat(_t122), asfloat(v29))); // 003334
                                uint _t125 = asuint(fsub(asfloat(_t122), asfloat(v27))); // 003338
                                uint _t126 = 0x3f800000u; // 00333c
                                uint _t127 = asuint(mul_legacy(asfloat(_t123), asfloat(_t124))); // 003340
                                v18 = select(ex, _t126, v18);
                                v19 = select(ex, _t127, v19);
                                v30 = select(ex, _t124, v30);
                                v31 = select(ex, _t125, v31);
                                ex = and(ex, (asfloat(_t125) < asfloat(_t127))); // 003344
                                m0 = and(ex, (asfloat(v29) < asfloat(v27))); // 003348
                                uint _t128 = select(m0, 0x00000000u, 0xbf800000u); // 003350
                                uint _t129 = asuint(fmad(asfloat(_t128), asfloat(v28), 1.0f)); // 003358
                                v18 = select(ex, _t129, v18);
                                ex = m16; // 003360
                                ex = and(m2, !ex); // 003364
                                uint _t130 = asuint(fmad(asfloat(v13), asfloat(v22), asfloat(v27))); // 003368
                                uint _t131 = asuint(mul_legacy(asfloat(v13), asfloat(v22))); // 00336c
                                uint _t132 = asuint(fsub(asfloat(_t130), asfloat(v29))); // 003370
                                uint _t133 = asuint(fsub(1.0f, asfloat(v28))); // 003374
                                m0 = and(ex, (abs(asfloat(_t132)) < asfloat(_t131))); // 003378
                                uint _t134 = select(m0, _t133, 0x3f800000u); // 003380
                                v18 = select(ex, _t134, v18);
                                v19 = select(ex, _t132, v19);
                                v27 = select(ex, _t133, v27);
                                ex = m2; // 003388
                                v19 = asuint(fadd(asfloat(v6), asfloat(v24))); // 00338c
                                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003390
                                v27 = asuint(fadd(asfloat(v7), asfloat(v26))); // 003394
                                v28 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 003398
                                s0 = 0x000001b6u; // 00339c
                                s1 = 0x00c00000u; // 0033a0
                                v6 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v19))); // 0033a8
                                s2 = 0x14000000u; // 0033b0
                                v7 = asuint(fmad(asfloat(v28), asfloat(v23), asfloat(v27))); // 0033b4
                                s3 = 0x00000000u; // 0033bc
                                v26 = asuint(fadd(asfloat(v25), asfloat(v21))); // 0033c0
                                v29 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 0033c4
                                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v6), asfloat(v7)), 0.0f); v30 = asuint(t.x); } // 0033c8
                                v6 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 0033d0
                                m2 = true; // 0033d4
                                v7 = asuint(fmad(asfloat(v29), asfloat(v23), asfloat(v26))); // 0033d8
                                m0 = (0.0f > asfloat(v30)); // 0033e4
                                v22 = (0x7fffffffu & v30); // 0033ec
                                v21 = select(m0, v12, v16); // 0033f4
                                ex = (0xffffffffu == v15); // 0033fc
                                uint _t135 = asuint(fadd(asfloat(s63), 1.0f)); // 003404
                                uint _t136 = select(m0, v14, v20); // 00340c
                                m16 = ex; // 003414
                                uint _t137 = asuint(fsub(asfloat(_t135), asfloat(v22))); // 003418
                                uint _t138 = asuint(fsub(asfloat(_t135), asfloat(v7))); // 00341c
                                uint _t139 = asuint(mul_legacy(asfloat(_t136), asfloat(_t137))); // 003420
                                uint _t140 = 0x3f800000u; // 003424
                                v25 = select(ex, _t138, v25);
                                v30 = select(ex, _t140, v30);
                                v31 = select(ex, _t139, v31);
                                ex = and(ex, (asfloat(_t138) < asfloat(_t139))); // 003428
                                m0 = and(ex, (asfloat(v22) < asfloat(v7))); // 00342c
                                uint _t141 = select(m0, 0x00000000u, 0xbf800000u); // 003434
                                uint _t142 = asuint(fmad(asfloat(_t141), asfloat(v21), 1.0f)); // 00343c
                                v7 = select(ex, _t141, v7);
                                v30 = select(ex, _t142, v30);
                                ex = m16; // 003444
                                ex = and(m2, !ex); // 003448
                                uint _t143 = asuint(fmad(asfloat(v13), asfloat(v6), asfloat(v7))); // 00344c
                                uint _t144 = asuint(mul_legacy(asfloat(v13), asfloat(v6))); // 003450
                                uint _t145 = asuint(fsub(1.0f, asfloat(v21))); // 003454
                                uint _t146 = asuint(fsub(asfloat(_t143), asfloat(v22))); // 003458
                                m0 = and(ex, (abs(asfloat(_t146)) < asfloat(_t144))); // 00345c
                                uint _t147 = select(m0, _t145, 0x3f800000u); // 003464
                                v7 = select(ex, _t146, v7);
                                v21 = select(ex, _t145, v21);
                                v25 = select(ex, _t144, v25);
                                v30 = select(ex, _t147, v30);
                                ex = m2; // 00346c
                                v7 = asuint(fadd(asfloat(v19), asfloat(v24))); // 003470
                                v21 = asuint(fadd(asfloat(v27), asfloat(v28))); // 003474
                                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003478
                                v25 = asuint(mul_legacy(asfloat(v28), asfloat(v11))); // 00347c
                                s0 = 0x000001b6u; // 003480
                                s1 = 0x00c00000u; // 003484
                                s2 = 0x14000000u; // 00348c
                                v19 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v7))); // 003490
                                v22 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v21))); // 003498
                                s3 = 0x00000000u; // 0034a0
                                v27 = asuint(mul_legacy(asfloat(v6), asfloat(v11))); // 0034a4
                                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v19), asfloat(v22)), 0.0f); v28 = asuint(t.x); } // 0034a8
                                v22 = asuint(fadd(asfloat(v26), asfloat(v29))); // 0034b4
                                v26 = asuint(mul_legacy(asfloat(v29), asfloat(v11))); // 0034b8
                                v19 = asuint(mul_legacy(asfloat(v30), asfloat(v18))); // 0034bc
                                m2 = true; // 0034c0
                                v18 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v22))); // 0034c4
                                m0 = (0.0f > asfloat(v28)); // 0034d0
                                v28 = (0x7fffffffu & v28); // 0034d8
                                v6 = select(m0, v12, v16); // 0034e0
                                ex = (0xffffffffu == v15); // 0034e8
                                uint _t148 = asuint(fadd(asfloat(s63), 1.0f)); // 0034f0
                                uint _t149 = select(m0, v14, v20); // 0034f8
                                m16 = ex; // 003500
                                uint _t150 = asuint(fsub(asfloat(_t148), asfloat(v28))); // 003504
                                uint _t151 = asuint(fsub(asfloat(_t148), asfloat(v18))); // 003508
                                uint _t152 = asuint(mul_legacy(asfloat(_t149), asfloat(_t150))); // 00350c
                                uint _t153 = 0x3f800000u; // 003510
                                v29 = select(ex, _t151, v29);
                                v30 = select(ex, _t153, v30);
                                v31 = select(ex, _t152, v31);
                                ex = and(ex, (asfloat(_t151) < asfloat(_t152))); // 003514
                                m0 = and(ex, (asfloat(v28) < asfloat(v18))); // 003518
                                uint _t154 = select(m0, 0x00000000u, 0xbf800000u); // 003520
                                uint _t155 = asuint(fmad(asfloat(_t154), asfloat(v6), 1.0f)); // 003528
                                v18 = select(ex, _t154, v18);
                                v30 = select(ex, _t155, v30);
                                ex = m16; // 003530
                                ex = and(m2, !ex); // 003534
                                uint _t156 = asuint(fmad(asfloat(v13), asfloat(v27), asfloat(v18))); // 003538
                                uint _t157 = asuint(mul_legacy(asfloat(v13), asfloat(v27))); // 00353c
                                uint _t158 = asuint(fsub(1.0f, asfloat(v6))); // 003540
                                uint _t159 = asuint(fsub(asfloat(_t156), asfloat(v28))); // 003544
                                m0 = and(ex, (abs(asfloat(_t159)) < asfloat(_t157))); // 003548
                                uint _t160 = select(m0, _t158, 0x3f800000u); // 003550
                                v6 = select(ex, _t158, v6);
                                v18 = select(ex, _t159, v18);
                                v29 = select(ex, _t157, v29);
                                v30 = select(ex, _t160, v30);
                                ex = m2; // 003558
                                v28 = asuint(fadd(asfloat(v7), asfloat(v24))); // 00355c
                                v29 = asuint(fadd(asfloat(v21), asfloat(v25))); // 003560
                                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003564
                                v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 003568
                                s0 = 0x000001b6u; // 00356c
                                s1 = 0x00c00000u; // 003570
                                s2 = 0x14000000u; // 003578
                                v6 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v28))); // 00357c
                                v7 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v29))); // 003584
                                s3 = 0x00000000u; // 00358c
                                v18 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 003590
                                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v6), asfloat(v7)), 0.0f); v21 = asuint(t.x); } // 003594
                                v7 = asuint(fadd(asfloat(v22), asfloat(v26))); // 00359c
                                v6 = asuint(mul_legacy(asfloat(v19), asfloat(v30))); // 0035a0
                                v19 = asuint(mul_legacy(asfloat(v27), asfloat(v11))); // 0035a4
                                m2 = true; // 0035a8
                                v22 = asuint(fmad(asfloat(v18), asfloat(v23), asfloat(v7))); // 0035ac
                                m0 = (0.0f > asfloat(v21)); // 0035b8
                                v27 = (0x7fffffffu & v21); // 0035c0
                                v21 = select(m0, v12, v16); // 0035c8
                                ex = (0xffffffffu == v15); // 0035d0
                                uint _t161 = asuint(fadd(asfloat(s63), 1.0f)); // 0035d8
                                uint _t162 = select(m0, v14, v20); // 0035e0
                                m16 = ex; // 0035e8
                                uint _t163 = asuint(fsub(asfloat(_t161), asfloat(v27))); // 0035ec
                                uint _t164 = asuint(fsub(asfloat(_t161), asfloat(v22))); // 0035f0
                                uint _t165 = 0x3f800000u; // 0035f4
                                uint _t166 = asuint(mul_legacy(asfloat(_t162), asfloat(_t163))); // 0035f8
                                v26 = select(ex, _t165, v26);
                                v30 = select(ex, _t166, v30);
                                v31 = select(ex, _t163, v31);
                                v32 = select(ex, _t164, v32);
                                ex = and(ex, (asfloat(_t164) < asfloat(_t166))); // 0035fc
                                m0 = and(ex, (asfloat(v27) < asfloat(v22))); // 003600
                                uint _t167 = select(m0, 0x00000000u, 0xbf800000u); // 003608
                                uint _t168 = asuint(fmad(asfloat(_t167), asfloat(v21), 1.0f)); // 003610
                                v22 = select(ex, _t167, v22);
                                v26 = select(ex, _t168, v26);
                                ex = m16; // 003618
                                ex = and(m2, !ex); // 00361c
                                uint _t169 = asuint(fmad(asfloat(v13), asfloat(v19), asfloat(v22))); // 003620
                                uint _t170 = asuint(mul_legacy(asfloat(v13), asfloat(v19))); // 003624
                                uint _t171 = asuint(fsub(1.0f, asfloat(v21))); // 003628
                                uint _t172 = asuint(fsub(asfloat(_t169), asfloat(v27))); // 00362c
                                m0 = and(ex, (abs(asfloat(_t172)) < asfloat(_t170))); // 003630
                                uint _t173 = select(m0, _t171, 0x3f800000u); // 003638
                                v21 = select(ex, _t171, v21);
                                v22 = select(ex, _t172, v22);
                                v26 = select(ex, _t173, v26);
                                ex = m2; // 003640
                                v21 = asuint(fadd(asfloat(v28), asfloat(v24))); // 003644
                                v22 = asuint(fadd(asfloat(v29), asfloat(v25))); // 003648
                                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 00364c
                                v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 003650
                                s0 = 0x000001b6u; // 003654
                                s1 = 0x00c00000u; // 003658
                                s2 = 0x14000000u; // 003660
                                v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 003664
                                v28 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v22))); // 00366c
                                s3 = 0x00000000u; // 003674
                                v17 = (0x00000010u & v17); // 003678
                                v7 = asuint(fadd(asfloat(v7), asfloat(v18))); // 00367c
                                v6 = asuint(mul_legacy(asfloat(v6), asfloat(v26))); // 003680
                                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v27), asfloat(v28)), 0.0f); v27 = asuint(t.x); } // 003684
                                m0 = (0x00000000u == v17); // 003690
                                v17 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 003698
                                v18 = asuint(mul_legacy(asfloat(v19), asfloat(v11))); // 00369c
                                v19 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 0036a0
                                m2 = (0.0f > asfloat(v27)); // 0036ac
                                m16 = or(m0, m2); // 0036b4
                                v28 = select(m16, 0x3f800000u, 0x00000000u); // 0036b8
                                m16 = true; // 0036c0
                                v29 = asuint(mul_legacy(asfloat(v28), asfloat(v16))); // 0036c4
                                v28 = (0x7fffffffu & v27); // 0036c8
                                v27 = select(m2, v12, v29); // 0036d0
                                ex = (0xffffffffu == v15); // 0036d8
                                uint _t174 = asuint(fadd(asfloat(s63), 1.0f)); // 0036e0
                                uint _t175 = select(m2, v14, v20); // 0036e8
                                m18 = ex; // 0036f0
                                uint _t176 = asuint(fsub(asfloat(_t174), asfloat(v28))); // 0036f4
                                uint _t177 = asuint(fsub(asfloat(_t174), asfloat(v19))); // 0036f8
                                uint _t178 = 0x3f800000u; // 0036fc
                                uint _t179 = asuint(mul_legacy(asfloat(_t175), asfloat(_t176))); // 003700
                                v26 = select(ex, _t178, v26);
                                v29 = select(ex, _t179, v29);
                                v30 = select(ex, _t176, v30);
                                v31 = select(ex, _t177, v31);
                                ex = and(ex, (asfloat(_t177) < asfloat(_t179))); // 003704
                                m2 = and(ex, (asfloat(v28) < asfloat(v19))); // 003708
                                uint _t180 = select(m2, 0x00000000u, 0xbf800000u); // 003710
                                uint _t181 = asuint(fmad(asfloat(v27), asfloat(_t180), 1.0f)); // 003718
                                v19 = select(ex, _t180, v19);
                                v26 = select(ex, _t181, v26);
                                ex = m18; // 003720
                                ex = and(m16, !ex); // 003724
                                uint _t182 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v19))); // 003728
                                uint _t183 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 00372c
                                uint _t184 = asuint(fsub(1.0f, asfloat(v27))); // 003730
                                uint _t185 = asuint(fsub(asfloat(_t182), asfloat(v28))); // 003734
                                m2 = and(ex, (abs(asfloat(_t185)) < asfloat(_t183))); // 003738
                                uint _t186 = select(m2, _t184, 0x3f800000u); // 003740
                                v19 = select(ex, _t185, v19);
                                v26 = select(ex, _t186, v26);
                                v27 = select(ex, _t184, v27);
                                ex = m16; // 003748
                                v19 = asuint(fadd(asfloat(v21), asfloat(v24))); // 00374c
                                v21 = asuint(fadd(asfloat(v22), asfloat(v25))); // 003750
                                v22 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003754
                                v24 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 003758
                                s16 = 0x000001b6u; // 00375c
                                s17 = 0x00c00000u; // 003760
                                s18 = 0x14000000u; // 003768
                                v25 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 00376c
                                v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 003774
                                s19 = 0x00000000u; // 00377c
                                v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 003780
                                v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 003784
                                v6 = asuint(mul_legacy(asfloat(v6), asfloat(v26))); // 003788
                                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v25), asfloat(v27)), 0.0f); v25 = asuint(t.x); } // 00378c
                                v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 003798
                                v26 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 00379c
                                m2 = (0.0f > asfloat(v25)); // 0037a8
                                v28 = (0x7fffffffu & v25); // 0037b0
                                m16 = or(m0, m2); // 0037b8
                                v27 = select(m16, 0x3f800000u, 0x00000000u); // 0037bc
                                m16 = true; // 0037c4
                                v27 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 0037c8
                                v27 = select(m2, v12, v27); // 0037cc
                                ex = (0xffffffffu == v15); // 0037d4
                                uint _t187 = asuint(fadd(asfloat(s63), 1.0f)); // 0037dc
                                uint _t188 = select(m2, v14, v20); // 0037e4
                                m18 = ex; // 0037ec
                                uint _t189 = asuint(fsub(asfloat(_t187), asfloat(v28))); // 0037f0
                                uint _t190 = asuint(fsub(asfloat(_t187), asfloat(v26))); // 0037f4
                                uint _t191 = 0x3f800000u; // 0037f8
                                uint _t192 = asuint(mul_legacy(asfloat(_t188), asfloat(_t189))); // 0037fc
                                v25 = select(ex, _t191, v25);
                                v29 = select(ex, _t192, v29);
                                v30 = select(ex, _t189, v30);
                                v31 = select(ex, _t190, v31);
                                ex = and(ex, (asfloat(_t190) < asfloat(_t192))); // 003800
                                m2 = and(ex, (asfloat(v28) < asfloat(v26))); // 003804
                                uint _t193 = select(m2, 0x00000000u, 0xbf800000u); // 00380c
                                uint _t194 = asuint(fmad(asfloat(v27), asfloat(_t193), 1.0f)); // 003814
                                v25 = select(ex, _t194, v25);
                                ex = m18; // 00381c
                                ex = and(m16, !ex); // 003820
                                uint _t195 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v26))); // 003824
                                uint _t196 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 003828
                                uint _t197 = asuint(fsub(1.0f, asfloat(v27))); // 00382c
                                uint _t198 = asuint(fsub(asfloat(_t195), asfloat(v28))); // 003830
                                m2 = and(ex, (abs(asfloat(_t198)) < asfloat(_t196))); // 003834
                                uint _t199 = select(m2, _t197, 0x3f800000u); // 00383c
                                v25 = select(ex, _t199, v25);
                                v26 = select(ex, _t198, v26);
                                v27 = select(ex, _t197, v27);
                                ex = m16; // 003844
                                v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 003848
                                v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 00384c
                                v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 003850
                                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003854
                                s16 = 0x000001b6u; // 003858
                                s17 = 0x00c00000u; // 00385c
                                s18 = 0x14000000u; // 003864
                                v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 003868
                                v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 003870
                                s19 = 0x00000000u; // 003878
                                v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 00387c
                                v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 003880
                                v6 = asuint(mul_legacy(asfloat(v6), asfloat(v25))); // 003884
                                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 003888
                                v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 003894
                                m2 = (0.0f > asfloat(v26)); // 00389c
                                v28 = (0x7fffffffu & v26); // 0038a4
                                m16 = or(m0, m2); // 0038ac
                                v27 = select(m16, 0x3f800000u, 0x00000000u); // 0038b0
                                m16 = true; // 0038b8
                                v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 0038bc
                                v27 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 0038c0
                                v26 = select(m2, v12, v29); // 0038c8
                                ex = (0xffffffffu == v15); // 0038d0
                                uint _t200 = asuint(fadd(asfloat(s63), 1.0f)); // 0038d8
                                uint _t201 = select(m2, v14, v20); // 0038e0
                                m18 = ex; // 0038e8
                                uint _t202 = asuint(fsub(asfloat(_t200), asfloat(v28))); // 0038ec
                                uint _t203 = asuint(fsub(asfloat(_t200), asfloat(v27))); // 0038f0
                                uint _t204 = 0x3f800000u; // 0038f4
                                uint _t205 = asuint(mul_legacy(asfloat(_t201), asfloat(_t202))); // 0038f8
                                v25 = select(ex, _t204, v25);
                                v29 = select(ex, _t205, v29);
                                v30 = select(ex, _t202, v30);
                                v31 = select(ex, _t203, v31);
                                ex = and(ex, (asfloat(_t203) < asfloat(_t205))); // 0038fc
                                m2 = and(ex, (asfloat(v28) < asfloat(v27))); // 003900
                                uint _t206 = select(m2, 0x00000000u, 0xbf800000u); // 003908
                                uint _t207 = asuint(fmad(asfloat(v26), asfloat(_t206), 1.0f)); // 003910
                                v25 = select(ex, _t207, v25);
                                ex = m18; // 003918
                                ex = and(m16, !ex); // 00391c
                                uint _t208 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v27))); // 003920
                                uint _t209 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 003924
                                uint _t210 = asuint(fsub(1.0f, asfloat(v26))); // 003928
                                uint _t211 = asuint(fsub(asfloat(_t208), asfloat(v28))); // 00392c
                                m2 = and(ex, (abs(asfloat(_t211)) < asfloat(_t209))); // 003930
                                uint _t212 = select(m2, _t210, 0x3f800000u); // 003938
                                v25 = select(ex, _t212, v25);
                                v26 = select(ex, _t210, v26);
                                v27 = select(ex, _t211, v27);
                                ex = m16; // 003940
                                v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 003944
                                v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 003948
                                v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 00394c
                                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003950
                                s16 = 0x000001b6u; // 003954
                                s17 = 0x00c00000u; // 003958
                                s18 = 0x14000000u; // 003960
                                v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 003964
                                v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 00396c
                                s19 = 0x00000000u; // 003974
                                v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 003978
                                v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 00397c
                                v6 = asuint(mul_legacy(asfloat(v6), asfloat(v25))); // 003980
                                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 003984
                                v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 003990
                                m2 = (0.0f > asfloat(v26)); // 003998
                                v28 = (0x7fffffffu & v26); // 0039a0
                                m16 = or(m0, m2); // 0039a8
                                v27 = select(m16, 0x3f800000u, 0x00000000u); // 0039ac
                                m16 = true; // 0039b4
                                v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 0039b8
                                v27 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 0039bc
                                v26 = select(m2, v12, v29); // 0039c4
                                ex = (0xffffffffu == v15); // 0039cc
                                uint _t213 = asuint(fadd(asfloat(s63), 1.0f)); // 0039d4
                                uint _t214 = select(m2, v14, v20); // 0039dc
                                m18 = ex; // 0039e4
                                uint _t215 = asuint(fsub(asfloat(_t213), asfloat(v28))); // 0039e8
                                uint _t216 = asuint(fsub(asfloat(_t213), asfloat(v27))); // 0039ec
                                uint _t217 = 0x3f800000u; // 0039f0
                                uint _t218 = asuint(mul_legacy(asfloat(_t214), asfloat(_t215))); // 0039f4
                                v25 = select(ex, _t217, v25);
                                v29 = select(ex, _t218, v29);
                                v30 = select(ex, _t215, v30);
                                v31 = select(ex, _t216, v31);
                                ex = and(ex, (asfloat(_t216) < asfloat(_t218))); // 0039f8
                                m2 = and(ex, (asfloat(v28) < asfloat(v27))); // 0039fc
                                uint _t219 = select(m2, 0x00000000u, 0xbf800000u); // 003a04
                                uint _t220 = asuint(fmad(asfloat(v26), asfloat(_t219), 1.0f)); // 003a0c
                                v25 = select(ex, _t220, v25);
                                ex = m18; // 003a14
                                ex = and(m16, !ex); // 003a18
                                uint _t221 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v27))); // 003a1c
                                uint _t222 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 003a20
                                uint _t223 = asuint(fsub(1.0f, asfloat(v26))); // 003a24
                                uint _t224 = asuint(fsub(asfloat(_t221), asfloat(v28))); // 003a28
                                m2 = and(ex, (abs(asfloat(_t224)) < asfloat(_t222))); // 003a2c
                                uint _t225 = select(m2, _t223, 0x3f800000u); // 003a34
                                v25 = select(ex, _t225, v25);
                                v26 = select(ex, _t223, v26);
                                v27 = select(ex, _t224, v27);
                                ex = m16; // 003a3c
                                v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 003a40
                                v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 003a44
                                v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 003a48
                                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003a4c
                                s16 = 0x000001b6u; // 003a50
                                s17 = 0x00c00000u; // 003a54
                                s18 = 0x14000000u; // 003a5c
                                v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 003a60
                                v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 003a68
                                s19 = 0x00000000u; // 003a70
                                v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 003a74
                                v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 003a78
                                v6 = asuint(mul_legacy(asfloat(v6), asfloat(v25))); // 003a7c
                                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 003a80
                                v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 003a8c
                                v25 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 003a90
                                m2 = (0.0f > asfloat(v26)); // 003a9c
                                v28 = (0x7fffffffu & v26); // 003aa4
                                m16 = or(m0, m2); // 003aac
                                v27 = select(m16, 0x3f800000u, 0x00000000u); // 003ab0
                                m16 = true; // 003ab8
                                v27 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 003abc
                                v26 = select(m2, v12, v27); // 003ac0
                                ex = (0xffffffffu == v15); // 003ac8
                                uint _t226 = asuint(fadd(asfloat(s63), 1.0f)); // 003ad0
                                uint _t227 = select(m2, v14, v20); // 003ad8
                                m18 = ex; // 003ae0
                                uint _t228 = asuint(fsub(asfloat(_t226), asfloat(v28))); // 003ae4
                                uint _t229 = asuint(fsub(asfloat(_t226), asfloat(v25))); // 003ae8
                                uint _t230 = 0x3f800000u; // 003aec
                                uint _t231 = asuint(mul_legacy(asfloat(_t227), asfloat(_t228))); // 003af0
                                v27 = select(ex, _t230, v27);
                                v29 = select(ex, _t231, v29);
                                v30 = select(ex, _t228, v30);
                                v31 = select(ex, _t229, v31);
                                ex = and(ex, (asfloat(_t229) < asfloat(_t231))); // 003af4
                                m2 = and(ex, (asfloat(v28) < asfloat(v25))); // 003af8
                                uint _t232 = select(m2, 0x00000000u, 0xbf800000u); // 003b00
                                uint _t233 = asuint(fmad(asfloat(v26), asfloat(_t232), 1.0f)); // 003b08
                                v25 = select(ex, _t232, v25);
                                v27 = select(ex, _t233, v27);
                                ex = m18; // 003b10
                                ex = and(m16, !ex); // 003b14
                                uint _t234 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v25))); // 003b18
                                uint _t235 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 003b1c
                                uint _t236 = asuint(fsub(1.0f, asfloat(v26))); // 003b20
                                uint _t237 = asuint(fsub(asfloat(_t234), asfloat(v28))); // 003b24
                                m2 = and(ex, (abs(asfloat(_t237)) < asfloat(_t235))); // 003b28
                                uint _t238 = select(m2, _t236, 0x3f800000u); // 003b30
                                v25 = select(ex, _t237, v25);
                                v26 = select(ex, _t236, v26);
                                v27 = select(ex, _t238, v27);
                                ex = m16; // 003b38
                                v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 003b3c
                                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003b40
                                v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 003b44
                                v25 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 003b48
                                s16 = 0x000001b6u; // 003b4c
                                s17 = 0x00c00000u; // 003b50
                                v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 003b58
                                s18 = 0x14000000u; // 003b60
                                v22 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v19))); // 003b64
                                s19 = 0x00000000u; // 003b6c
                                v6 = asuint(mul_legacy(asfloat(v6), asfloat(v27))); // 003b70
                                v27 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 003b74
                                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v22), asfloat(v26)), 0.0f); v28 = asuint(t.x); } // 003b78
                                v22 = asuint(fadd(asfloat(v7), asfloat(v17))); // 003b84
                                v26 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 003b88
                                v7 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v22))); // 003b8c
                                m2 = (0.0f > asfloat(v28)); // 003b98
                                v18 = (0x7fffffffu & v28); // 003ba0
                                m16 = or(m0, m2); // 003ba8
                                v29 = select(m16, 0x3f800000u, 0x00000000u); // 003bac
                                m16 = true; // 003bb4
                                v17 = asuint(mul_legacy(asfloat(v29), asfloat(v16))); // 003bb8
                                v17 = select(m2, v12, v17); // 003bbc
                                ex = (0xffffffffu == v15); // 003bc4
                                uint _t239 = asuint(fadd(asfloat(s63), 1.0f)); // 003bcc
                                uint _t240 = select(m2, v14, v20); // 003bd4
                                m18 = ex; // 003bdc
                                uint _t241 = asuint(fsub(asfloat(_t239), asfloat(v18))); // 003be0
                                uint _t242 = asuint(fsub(asfloat(_t239), asfloat(v7))); // 003be4
                                uint _t243 = 0x3f800000u; // 003be8
                                uint _t244 = asuint(mul_legacy(asfloat(_t240), asfloat(_t241))); // 003bec
                                v28 = select(ex, _t243, v28);
                                v29 = select(ex, _t244, v29);
                                v30 = select(ex, _t241, v30);
                                v31 = select(ex, _t242, v31);
                                ex = and(ex, (asfloat(_t242) < asfloat(_t244))); // 003bf0
                                m2 = and(ex, (asfloat(v18) < asfloat(v7))); // 003bf4
                                uint _t245 = select(m2, 0x00000000u, 0xbf800000u); // 003bfc
                                uint _t246 = asuint(fmad(asfloat(v17), asfloat(_t245), 1.0f)); // 003c04
                                v7 = select(ex, _t245, v7);
                                v28 = select(ex, _t246, v28);
                                ex = m18; // 003c0c
                                ex = and(m16, !ex); // 003c10
                                uint _t247 = asuint(fmad(asfloat(v13), asfloat(v27), asfloat(v7))); // 003c14
                                uint _t248 = asuint(mul_legacy(asfloat(v13), asfloat(v27))); // 003c18
                                uint _t249 = asuint(fsub(1.0f, asfloat(v17))); // 003c1c
                                uint _t250 = asuint(fsub(asfloat(_t247), asfloat(v18))); // 003c20
                                m2 = and(ex, (abs(asfloat(_t250)) < asfloat(_t248))); // 003c24
                                uint _t251 = select(m2, _t249, 0x3f800000u); // 003c2c
                                v7 = select(ex, _t250, v7);
                                v17 = select(ex, _t249, v17);
                                v28 = select(ex, _t251, v28);
                                ex = m16; // 003c34
                                v17 = asuint(fadd(asfloat(v19), asfloat(v25))); // 003c38
                                v7 = asuint(fadd(asfloat(v21), asfloat(v24))); // 003c3c
                                v18 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003c40
                                v19 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 003c44
                                s16 = 0x000001b6u; // 003c48
                                s17 = 0x00c00000u; // 003c4c
                                s18 = 0x14000000u; // 003c54
                                v24 = asuint(fmad(asfloat(v18), asfloat(v23), asfloat(v7))); // 003c58
                                v21 = asuint(fmad(asfloat(v19), asfloat(v23), asfloat(v17))); // 003c60
                                s19 = 0x00000000u; // 003c68
                                v22 = asuint(fadd(asfloat(v22), asfloat(v26))); // 003c6c
                                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v21), asfloat(v24)), 0.0f); v29 = asuint(t.x); } // 003c70
                                v24 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 003c7c
                                v25 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v22))); // 003c80
                                m2 = (0.0f > asfloat(v29)); // 003c8c
                                m16 = or(m0, m2); // 003c94
                                v21 = select(m16, 0x3f800000u, 0x00000000u); // 003c98
                                m16 = true; // 003ca0
                                v26 = asuint(mul_legacy(asfloat(v21), asfloat(v16))); // 003ca4
                                v21 = asuint(mul_legacy(asfloat(v6), asfloat(v28))); // 003ca8
                                v6 = asuint(mul_legacy(asfloat(v27), asfloat(v11))); // 003cac
                                v27 = (0x7fffffffu & v29); // 003cb0
                                v26 = select(m2, v12, v26); // 003cb8
                                ex = (0xffffffffu == v15); // 003cc0
                                uint _t252 = asuint(fadd(asfloat(s63), 1.0f)); // 003cc8
                                uint _t253 = select(m2, v14, v20); // 003cd0
                                m18 = ex; // 003cd8
                                uint _t254 = asuint(fsub(asfloat(_t252), asfloat(v27))); // 003cdc
                                uint _t255 = asuint(fsub(asfloat(_t252), asfloat(v25))); // 003ce0
                                uint _t256 = 0x3f800000u; // 003ce4
                                uint _t257 = asuint(mul_legacy(asfloat(_t253), asfloat(_t254))); // 003ce8
                                v28 = select(ex, _t256, v28);
                                v29 = select(ex, _t257, v29);
                                v30 = select(ex, _t254, v30);
                                v31 = select(ex, _t255, v31);
                                ex = and(ex, (asfloat(_t255) < asfloat(_t257))); // 003cec
                                m2 = and(ex, (asfloat(v27) < asfloat(v25))); // 003cf0
                                uint _t258 = select(m2, 0x00000000u, 0xbf800000u); // 003cf8
                                uint _t259 = asuint(fmad(asfloat(v26), asfloat(_t258), 1.0f)); // 003d00
                                v25 = select(ex, _t258, v25);
                                v28 = select(ex, _t259, v28);
                                ex = m18; // 003d08
                                ex = and(m16, !ex); // 003d0c
                                uint _t260 = asuint(fmad(asfloat(v13), asfloat(v6), asfloat(v25))); // 003d10
                                uint _t261 = asuint(mul_legacy(asfloat(v13), asfloat(v6))); // 003d14
                                uint _t262 = asuint(fsub(1.0f, asfloat(v26))); // 003d18
                                uint _t263 = asuint(fsub(asfloat(_t260), asfloat(v27))); // 003d1c
                                m2 = and(ex, (abs(asfloat(_t263)) < asfloat(_t261))); // 003d20
                                uint _t264 = select(m2, _t262, 0x3f800000u); // 003d28
                                v25 = select(ex, _t263, v25);
                                v26 = select(ex, _t262, v26);
                                v28 = select(ex, _t264, v28);
                                ex = m16; // 003d30
                                v23 = asuint(mul_legacy(asfloat(v11), asfloat(v23))); // 003d34
                                s16 = 0x000001b6u; // 003d38
                                s17 = 0x00c00000u; // 003d3c
                                s18 = 0x14000000u; // 003d44
                                s19 = 0x00000000u; // 003d48
                                v18 = asuint(fmad(asfloat(v23), asfloat(v18), asfloat(v18))); // 003d4c
                                v19 = asuint(fmad(asfloat(v23), asfloat(v19), asfloat(v19))); // 003d50
                                v24 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v24))); // 003d54
                                v21 = asuint(mul_legacy(asfloat(v21), asfloat(v28))); // 003d58
                                v18 = asuint(fadd(asfloat(v18), asfloat(v7))); // 003d5c
                                v17 = asuint(fadd(asfloat(v19), asfloat(v17))); // 003d60
                                v7 = asuint(fadd(asfloat(v24), asfloat(v22))); // 003d64
                                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v17), asfloat(v18)), 0.0f); v17 = asuint(t.x); } // 003d68
                                m16 = true; // 003d74
                                m2 = (0.0f > asfloat(v17)); // 003d7c
                                v17 = (0x7fffffffu & v17); // 003d84
                                m0 = or(m0, m2); // 003d8c
                                v18 = select(m0, 0x3f800000u, 0x00000000u); // 003d90
                                v19 = asuint(mul_legacy(asfloat(v18), asfloat(v16))); // 003d98
                                v12 = select(m2, v12, v19); // 003d9c
                                ex = (0xffffffffu == v15); // 003da4
                                uint _t265 = asuint(fadd(asfloat(s63), 1.0f)); // 003dac
                                uint _t266 = select(m2, v14, v20); // 003db4
                                m2 = ex; // 003dbc
                                uint _t267 = asuint(fsub(asfloat(_t265), asfloat(v17))); // 003dc0
                                uint _t268 = asuint(fsub(asfloat(_t265), asfloat(v7))); // 003dc4
                                uint _t269 = 0x3f800000u; // 003dc8
                                uint _t270 = asuint(mul_legacy(asfloat(_t266), asfloat(_t267))); // 003dcc
                                v6 = select(ex, _t269, v6);
                                v14 = select(ex, _t270, v14);
                                v15 = select(ex, _t267, v15);
                                v16 = select(ex, _t268, v16);
                                ex = and(ex, (asfloat(_t268) < asfloat(_t270))); // 003dd0
                                m0 = and(ex, (asfloat(v17) < asfloat(v7))); // 003dd4
                                uint _t271 = select(m0, 0x00000000u, 0xbf800000u); // 003ddc
                                uint _t272 = asuint(fmad(asfloat(v12), asfloat(_t271), 1.0f)); // 003de4
                                v6 = select(ex, _t272, v6);
                                ex = m2; // 003dec
                                ex = and(m16, !ex); // 003df0
                                uint _t273 = asuint(mul_legacy(asfloat(v6), asfloat(v11))); // 003df4
                                uint _t274 = asuint(fsub(1.0f, asfloat(v12))); // 003df8
                                uint _t275 = asuint(fmad(asfloat(v13), asfloat(_t273), asfloat(v7))); // 003dfc
                                uint _t276 = asuint(mul_legacy(asfloat(v13), asfloat(_t273))); // 003e00
                                uint _t277 = asuint(fsub(asfloat(_t275), asfloat(v17))); // 003e04
                                m0 = and(ex, (abs(asfloat(_t277)) < asfloat(_t276))); // 003e08
                                uint _t278 = select(m0, _t274, 0x3f800000u); // 003e10
                                v6 = select(ex, _t278, v6);
                                v7 = select(ex, _t277, v7);
                                v11 = select(ex, _t274, v11);
                                ex = m16; // 003e18
                                v6 = asuint(mul_legacy(asfloat(v21), asfloat(v6))); // 003e1c
                            }
                            ex = and(m28, !ex); // 003e20
                            b_3e24 = ex; // 003e24
                            if (b_3e24) {
                                m0 = true; // 003e28
                                ex = (0xffffffffu == v15); // 003e2c
                                uint _t279 = asuint(fadd(asfloat(s63), 1.0f)); // 003e34
                                uint _t280 = select(vcc, v14, v20); // 003e3c
                                m2 = ex; // 003e40
                                uint _t281 = asuint(fsub(asfloat(_t279), asfloat(v29))); // 003e44
                                uint _t282 = asuint(fsub(asfloat(_t279), asfloat(v27))); // 003e48
                                uint _t283 = 0x3f800000u; // 003e4c
                                uint _t284 = asuint(mul_legacy(asfloat(_t280), asfloat(_t281))); // 003e50
                                v17 = select(ex, _t283, v17);
                                v30 = select(ex, _t284, v30);
                                v31 = select(ex, _t281, v31);
                                v32 = select(ex, _t282, v32);
                                ex = and(ex, (asfloat(_t282) < asfloat(_t284))); // 003e54
                                vcc = and(ex, (asfloat(v29) < asfloat(v27))); // 003e58
                                uint _t285 = select(vcc, 0x00000000u, 0xbf800000u); // 003e5c
                                uint _t286 = asuint(fmad(asfloat(_t285), asfloat(v28), 1.0f)); // 003e64
                                v17 = select(ex, _t286, v17);
                                ex = m2; // 003e6c
                                ex = and(m0, !ex); // 003e70
                                uint _t287 = asuint(fmad(asfloat(v13), asfloat(v22), asfloat(v27))); // 003e74
                                uint _t288 = asuint(mul_legacy(asfloat(v13), asfloat(v22))); // 003e78
                                uint _t289 = asuint(fsub(1.0f, asfloat(v28))); // 003e7c
                                uint _t290 = asuint(fsub(asfloat(_t287), asfloat(v29))); // 003e80
                                vcc = and(ex, (abs(asfloat(_t290)) < asfloat(_t288))); // 003e84
                                uint _t291 = select(vcc, _t289, 0x3f800000u); // 003e8c
                                v17 = select(ex, _t291, v17);
                                v27 = select(ex, _t290, v27);
                                v28 = select(ex, _t289, v28);
                                ex = m0; // 003e90
                                v28 = asuint(fadd(asfloat(v7), asfloat(v26))); // 003e94
                                v26 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 003e98
                                v27 = asuint(fadd(asfloat(v6), asfloat(v24))); // 003e9c
                                v29 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003ea0
                                s0 = 0x000001b6u; // 003ea4
                                s1 = 0x00c00000u; // 003ea8
                                v7 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v28))); // 003eb0
                                s2 = 0x14000000u; // 003eb8
                                v6 = asuint(fmad(asfloat(v29), asfloat(v23), asfloat(v27))); // 003ebc
                                s3 = 0x00000000u; // 003ec4
                                v24 = asuint(fadd(asfloat(v25), asfloat(v21))); // 003ec8
                                v30 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 003ecc
                                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v6), asfloat(v7)), 0.0f); v31 = asuint(t.x); } // 003ed0
                                v6 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 003ed8
                                m0 = true; // 003edc
                                v7 = asuint(fmad(asfloat(v30), asfloat(v23), asfloat(v24))); // 003ee0
                                vcc = (0.0f > asfloat(v31)); // 003eec
                                v22 = (0x7fffffffu & v31); // 003ef0
                                v21 = select(vcc, v12, v16); // 003ef8
                                ex = (0xffffffffu == v15); // 003efc
                                uint _t292 = asuint(fadd(asfloat(s63), 1.0f)); // 003f04
                                uint _t293 = select(vcc, v14, v20); // 003f0c
                                m2 = ex; // 003f10
                                uint _t294 = asuint(fsub(asfloat(_t292), asfloat(v22))); // 003f14
                                uint _t295 = asuint(fsub(asfloat(_t292), asfloat(v7))); // 003f18
                                uint _t296 = asuint(mul_legacy(asfloat(_t293), asfloat(_t294))); // 003f1c
                                uint _t297 = 0x3f800000u; // 003f20
                                v25 = select(ex, _t295, v25);
                                v31 = select(ex, _t297, v31);
                                v32 = select(ex, _t296, v32);
                                ex = and(ex, (asfloat(_t295) < asfloat(_t296))); // 003f24
                                vcc = and(ex, (asfloat(v22) < asfloat(v7))); // 003f28
                                uint _t298 = select(vcc, 0x00000000u, 0xbf800000u); // 003f2c
                                uint _t299 = asuint(fmad(asfloat(_t298), asfloat(v21), 1.0f)); // 003f34
                                v7 = select(ex, _t298, v7);
                                v31 = select(ex, _t299, v31);
                                ex = m2; // 003f3c
                                ex = and(m0, !ex); // 003f40
                                uint _t300 = asuint(fmad(asfloat(v13), asfloat(v6), asfloat(v7))); // 003f44
                                uint _t301 = asuint(mul_legacy(asfloat(v13), asfloat(v6))); // 003f48
                                uint _t302 = asuint(fsub(1.0f, asfloat(v21))); // 003f4c
                                uint _t303 = asuint(fsub(asfloat(_t300), asfloat(v22))); // 003f50
                                vcc = and(ex, (abs(asfloat(_t303)) < asfloat(_t301))); // 003f54
                                uint _t304 = select(vcc, _t302, 0x3f800000u); // 003f5c
                                v7 = select(ex, _t303, v7);
                                v21 = select(ex, _t302, v21);
                                v25 = select(ex, _t301, v25);
                                v31 = select(ex, _t304, v31);
                                ex = m0; // 003f60
                                v7 = asuint(fadd(asfloat(v27), asfloat(v29))); // 003f64
                                v25 = asuint(mul_legacy(asfloat(v29), asfloat(v11))); // 003f68
                                v21 = asuint(fadd(asfloat(v28), asfloat(v26))); // 003f6c
                                v27 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 003f70
                                s0 = 0x000001b6u; // 003f74
                                s1 = 0x00c00000u; // 003f78
                                v22 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v7))); // 003f80
                                s2 = 0x14000000u; // 003f88
                                v26 = asuint(fmad(asfloat(v27), asfloat(v23), asfloat(v21))); // 003f8c
                                s3 = 0x00000000u; // 003f94
                                v28 = asuint(mul_legacy(asfloat(v30), asfloat(v11))); // 003f98
                                v29 = asuint(mul_legacy(asfloat(v6), asfloat(v11))); // 003f9c
                                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v22), asfloat(v26)), 0.0f); v26 = asuint(t.x); } // 003fa0
                                v22 = asuint(fadd(asfloat(v24), asfloat(v30))); // 003fac
                                v24 = asuint(mul_legacy(asfloat(v31), asfloat(v17))); // 003fb0
                                m0 = true; // 003fb4
                                v17 = asuint(fmad(asfloat(v28), asfloat(v23), asfloat(v22))); // 003fb8
                                vcc = (0.0f > asfloat(v26)); // 003fc4
                                v26 = (0x7fffffffu & v26); // 003fc8
                                v6 = select(vcc, v12, v16); // 003fd0
                                ex = (0xffffffffu == v15); // 003fd4
                                uint _t305 = asuint(fadd(asfloat(s63), 1.0f)); // 003fdc
                                uint _t306 = select(vcc, v14, v20); // 003fe4
                                m2 = ex; // 003fe8
                                uint _t307 = asuint(fsub(asfloat(_t305), asfloat(v26))); // 003fec
                                uint _t308 = asuint(fsub(asfloat(_t305), asfloat(v17))); // 003ff0
                                uint _t309 = 0x3f800000u; // 003ff4
                                uint _t310 = asuint(mul_legacy(asfloat(_t306), asfloat(_t307))); // 003ff8
                                v30 = select(ex, _t309, v30);
                                v31 = select(ex, _t310, v31);
                                v32 = select(ex, _t307, v32);
                                v33 = select(ex, _t308, v33);
                                ex = and(ex, (asfloat(_t308) < asfloat(_t310))); // 003ffc
                                vcc = and(ex, (asfloat(v26) < asfloat(v17))); // 004000
                                uint _t311 = select(vcc, 0x00000000u, 0xbf800000u); // 004004
                                uint _t312 = asuint(fmad(asfloat(_t311), asfloat(v6), 1.0f)); // 00400c
                                v17 = select(ex, _t311, v17);
                                v30 = select(ex, _t312, v30);
                                ex = m2; // 004014
                                ex = and(m0, !ex); // 004018
                                uint _t313 = asuint(fmad(asfloat(v13), asfloat(v29), asfloat(v17))); // 00401c
                                uint _t314 = asuint(mul_legacy(asfloat(v13), asfloat(v29))); // 004020
                                uint _t315 = asuint(fsub(1.0f, asfloat(v6))); // 004024
                                uint _t316 = asuint(fsub(asfloat(_t313), asfloat(v26))); // 004028
                                vcc = and(ex, (abs(asfloat(_t316)) < asfloat(_t314))); // 00402c
                                uint _t317 = select(vcc, _t315, 0x3f800000u); // 004034
                                v6 = select(ex, _t315, v6);
                                v17 = select(ex, _t316, v17);
                                v30 = select(ex, _t317, v30);
                                ex = m0; // 004038
                                v6 = asuint(fadd(asfloat(v7), asfloat(v25))); // 00403c
                                v26 = asuint(fadd(asfloat(v21), asfloat(v27))); // 004040
                                v7 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 004044
                                v17 = asuint(mul_legacy(asfloat(v27), asfloat(v11))); // 004048
                                s0 = 0x000001b6u; // 00404c
                                s1 = 0x00c00000u; // 004050
                                s2 = 0x14000000u; // 004058
                                v21 = asuint(fmad(asfloat(v7), asfloat(v23), asfloat(v6))); // 00405c
                                v25 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v26))); // 004064
                                s3 = 0x00000000u; // 00406c
                                v27 = asuint(mul_legacy(asfloat(v24), asfloat(v30))); // 004070
                                v24 = asuint(mul_legacy(asfloat(v29), asfloat(v11))); // 004074
                                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v21), asfloat(v25)), 0.0f); v25 = asuint(t.x); } // 004078
                                v21 = asuint(fadd(asfloat(v22), asfloat(v28))); // 004084
                                v22 = asuint(mul_legacy(asfloat(v28), asfloat(v11))); // 004088
                                m0 = true; // 00408c
                                v30 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v21))); // 004090
                                vcc = (0.0f > asfloat(v25)); // 00409c
                                v29 = (0x7fffffffu & v25); // 0040a0
                                v25 = select(vcc, v12, v16); // 0040a8
                                ex = (0xffffffffu == v15); // 0040ac
                                uint _t318 = asuint(fadd(asfloat(s63), 1.0f)); // 0040b4
                                uint _t319 = select(vcc, v14, v20); // 0040bc
                                m2 = ex; // 0040c0
                                uint _t320 = asuint(fsub(asfloat(_t318), asfloat(v29))); // 0040c4
                                uint _t321 = asuint(fsub(asfloat(_t318), asfloat(v30))); // 0040c8
                                uint _t322 = 0x3f800000u; // 0040cc
                                uint _t323 = asuint(mul_legacy(asfloat(_t319), asfloat(_t320))); // 0040d0
                                v28 = select(ex, _t322, v28);
                                v31 = select(ex, _t323, v31);
                                v32 = select(ex, _t320, v32);
                                v33 = select(ex, _t321, v33);
                                ex = and(ex, (asfloat(_t321) < asfloat(_t323))); // 0040d4
                                vcc = and(ex, (asfloat(v29) < asfloat(v30))); // 0040d8
                                uint _t324 = select(vcc, 0x00000000u, 0xbf800000u); // 0040dc
                                uint _t325 = asuint(fmad(asfloat(_t324), asfloat(v25), 1.0f)); // 0040e4
                                v28 = select(ex, _t325, v28);
                                ex = m2; // 0040ec
                                ex = and(m0, !ex); // 0040f0
                                uint _t326 = asuint(fmad(asfloat(v13), asfloat(v24), asfloat(v30))); // 0040f4
                                uint _t327 = asuint(mul_legacy(asfloat(v13), asfloat(v24))); // 0040f8
                                uint _t328 = asuint(fsub(1.0f, asfloat(v25))); // 0040fc
                                uint _t329 = asuint(fsub(asfloat(_t326), asfloat(v29))); // 004100
                                vcc = and(ex, (abs(asfloat(_t329)) < asfloat(_t327))); // 004104
                                uint _t330 = select(vcc, _t328, 0x3f800000u); // 00410c
                                v25 = select(ex, _t328, v25);
                                v28 = select(ex, _t330, v28);
                                v29 = select(ex, _t329, v29);
                                v30 = select(ex, _t326, v30);
                                ex = m0; // 004110
                                v25 = asuint(fadd(asfloat(v6), asfloat(v7))); // 00411c
                                v26 = asuint(fadd(asfloat(v26), asfloat(v17))); // 004120
                                s0 = 0x000001b6u; // 004124
                                s1 = 0x00c00000u; // 004128
                                s2 = 0x14000000u; // 004130
                                v6 = asuint(fsub(asfloat(v18), asfloat(v25))); // 004134
                                v18 = asuint(fsub(asfloat(v19), asfloat(v26))); // 004138
                                s3 = 0x00000000u; // 00413c
                                v19 = asuint(fmad(asfloat(v6), asfloat(v23), asfloat(v25))); // 004140
                                v18 = asuint(fmad(asfloat(v18), asfloat(v23), asfloat(v26))); // 004148
                                { float4 t = tex(s_0_540).SampleLevel(samp_4, float2(asfloat(v19), asfloat(v18)), 0.0f); v6 = asuint(t.x); } // 004154
                                vcc = (0.0f > asfloat(v6)); // 004164
                                v6 = asuint(mul_legacy(asfloat(v27), asfloat(v28))); // 004168
                                if (vcc) wave_flags[0u + (gi >> 6u)] = 1u; // 00416c
                            }
                        }
                    }
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync(); // 00416c console 64-lane s_bcnt1
    if (b_3e24) {
        scc = (wave_flags[0u + (gi >> 6u)] != 0u); // 00416c
        if (scc) { // 004170
            v27 = asuint(fmul(asfloat(v11), asfloat(v17))); // 004174
            v28 = asuint(fmul(asfloat(v11), asfloat(v7))); // 004178
            v19 = asuint(fadd(asfloat(v21), asfloat(v22))); // 00417c
            v21 = asuint(fmul(asfloat(v11), asfloat(v22))); // 004180
            v18 = asuint(fmad(asfloat(v27), asfloat(v23), asfloat(v26))); // 004184
            v17 = asuint(fmad(asfloat(v28), asfloat(v23), asfloat(v25))); // 00418c
            v22 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 004194
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v17), asfloat(v18)), 0.0f); v17 = asuint(t.x); } // 00419c
            m0 = true; // 0041a8
            vcc = (0.0f > asfloat(v17)); // 0041b0
            v18 = (0x7fffffffu & v17); // 0041b4
            v7 = select(vcc, 0x3f800000u, 0x00000000u); // 0041bc
            v29 = asuint(mul_legacy(asfloat(v7), asfloat(v16))); // 0041c4
            v7 = asuint(fmul(asfloat(v11), asfloat(v24))); // 0041c8
            v17 = select(vcc, v12, v29); // 0041cc
            ex = (0xffffffffu == v15); // 0041d0
            uint _t331 = asuint(fadd(asfloat(s63), 1.0f)); // 0041d8
            uint _t332 = select(vcc, v14, v20); // 0041e0
            m2 = ex; // 0041e4
            uint _t333 = asuint(fsub(asfloat(_t331), asfloat(v18))); // 0041e8
            uint _t334 = asuint(fsub(asfloat(_t331), asfloat(v22))); // 0041ec
            uint _t335 = asuint(mul_legacy(asfloat(_t332), asfloat(_t333))); // 0041f0
            uint _t336 = 0x3f800000u; // 0041f4
            v24 = select(ex, _t334, v24);
            v29 = select(ex, _t336, v29);
            v30 = select(ex, _t335, v30);
            ex = and(ex, (asfloat(_t334) < asfloat(_t335))); // 0041f8
            vcc = and(ex, (asfloat(v18) < asfloat(v22))); // 0041fc
            uint _t337 = select(vcc, 0x00000000u, 0xbf800000u); // 004200
            uint _t338 = asuint(fmad(asfloat(v17), asfloat(_t337), 1.0f)); // 004208
            v18 = select(ex, _t337, v18);
            v29 = select(ex, _t338, v29);
            ex = m2; // 004210
            ex = and(m0, !ex); // 004214
            uint _t339 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v22))); // 004218
            uint _t340 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 00421c
            uint _t341 = asuint(fsub(1.0f, asfloat(v17))); // 004220
            uint _t342 = asuint(fsub(asfloat(_t339), asfloat(v18))); // 004224
            vcc = and(ex, (abs(asfloat(_t342)) < asfloat(_t340))); // 004228
            uint _t343 = select(vcc, _t341, 0x3f800000u); // 004230
            v17 = select(ex, _t341, v17);
            v18 = select(ex, _t342, v18);
            v22 = select(ex, _t339, v22);
            v24 = select(ex, _t340, v24);
            v29 = select(ex, _t343, v29);
            ex = m0; // 004234
            v17 = asuint(fadd(asfloat(v25), asfloat(v28))); // 004238
            v24 = asuint(fmul(asfloat(v11), asfloat(v28))); // 00423c
            v18 = asuint(fadd(asfloat(v26), asfloat(v27))); // 004240
            v22 = asuint(fmul(asfloat(v11), asfloat(v27))); // 004244
            s0 = 0x000001b6u; // 004248
            s1 = 0x00c00000u; // 00424c
            v25 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 004254
            s2 = 0x14000000u; // 00425c
            v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 004260
            s3 = 0x00000000u; // 004268
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 00426c
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 004270
            v6 = asuint(mul_legacy(asfloat(v29), asfloat(v6))); // 004274
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v25), asfloat(v26)), 0.0f); v25 = asuint(t.x); } // 004278
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 004284
            m0 = true; // 004288
            v28 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 00428c
            vcc = (0.0f > asfloat(v25)); // 004298
            v27 = (0x7fffffffu & v25); // 00429c
            v26 = select(vcc, 0x3f800000u, 0x00000000u); // 0042a4
            v26 = asuint(mul_legacy(asfloat(v26), asfloat(v16))); // 0042ac
            v26 = select(vcc, v12, v26); // 0042b0
            ex = (0xffffffffu == v15); // 0042b4
            uint _t344 = asuint(fadd(asfloat(s63), 1.0f)); // 0042bc
            uint _t345 = select(vcc, v14, v20); // 0042c4
            m2 = ex; // 0042c8
            uint _t346 = asuint(fsub(asfloat(_t344), asfloat(v27))); // 0042cc
            uint _t347 = asuint(fsub(asfloat(_t344), asfloat(v28))); // 0042d0
            uint _t348 = 0x3f800000u; // 0042d4
            uint _t349 = asuint(mul_legacy(asfloat(_t345), asfloat(_t346))); // 0042d8
            v25 = select(ex, _t348, v25);
            v29 = select(ex, _t349, v29);
            v30 = select(ex, _t346, v30);
            v31 = select(ex, _t347, v31);
            ex = and(ex, (asfloat(_t347) < asfloat(_t349))); // 0042dc
            vcc = and(ex, (asfloat(v27) < asfloat(v28))); // 0042e0
            uint _t350 = select(vcc, 0x00000000u, 0xbf800000u); // 0042e4
            uint _t351 = asuint(fmad(asfloat(v26), asfloat(_t350), 1.0f)); // 0042ec
            v25 = select(ex, _t351, v25);
            ex = m2; // 0042f4
            ex = and(m0, !ex); // 0042f8
            uint _t352 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v28))); // 0042fc
            uint _t353 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 004300
            uint _t354 = asuint(fsub(1.0f, asfloat(v26))); // 004304
            uint _t355 = asuint(fsub(asfloat(_t352), asfloat(v27))); // 004308
            vcc = and(ex, (abs(asfloat(_t355)) < asfloat(_t353))); // 00430c
            uint _t356 = select(vcc, _t354, 0x3f800000u); // 004314
            v25 = select(ex, _t356, v25);
            v26 = select(ex, _t354, v26);
            v27 = select(ex, _t355, v27);
            v28 = select(ex, _t352, v28);
            ex = m0; // 004318
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 00431c
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 004320
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 004324
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 004328
            s0 = 0x000001b6u; // 00432c
            s1 = 0x00c00000u; // 004330
            s2 = 0x14000000u; // 004338
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 00433c
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 004344
            s3 = 0x00000000u; // 00434c
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 004350
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 004354
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 004358
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 00435c
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 004368
            m0 = true; // 00436c
            vcc = (0.0f > asfloat(v26)); // 004374
            v28 = (0x7fffffffu & v26); // 004378
            v27 = select(vcc, 0x3f800000u, 0x00000000u); // 004380
            v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 004388
            v27 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 00438c
            v26 = select(vcc, v12, v29); // 004394
            ex = (0xffffffffu == v15); // 004398
            uint _t357 = asuint(fadd(asfloat(s63), 1.0f)); // 0043a0
            uint _t358 = select(vcc, v14, v20); // 0043a8
            m2 = ex; // 0043ac
            uint _t359 = asuint(fsub(asfloat(_t357), asfloat(v28))); // 0043b0
            uint _t360 = asuint(fsub(asfloat(_t357), asfloat(v27))); // 0043b4
            uint _t361 = 0x3f800000u; // 0043b8
            uint _t362 = asuint(mul_legacy(asfloat(_t358), asfloat(_t359))); // 0043bc
            v25 = select(ex, _t361, v25);
            v29 = select(ex, _t362, v29);
            v30 = select(ex, _t359, v30);
            v31 = select(ex, _t360, v31);
            ex = and(ex, (asfloat(_t360) < asfloat(_t362))); // 0043c0
            vcc = and(ex, (asfloat(v28) < asfloat(v27))); // 0043c4
            uint _t363 = select(vcc, 0x00000000u, 0xbf800000u); // 0043c8
            uint _t364 = asuint(fmad(asfloat(v26), asfloat(_t363), 1.0f)); // 0043d0
            v25 = select(ex, _t364, v25);
            ex = m2; // 0043d8
            ex = and(m0, !ex); // 0043dc
            uint _t365 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v27))); // 0043e0
            uint _t366 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 0043e4
            uint _t367 = asuint(fsub(1.0f, asfloat(v26))); // 0043e8
            uint _t368 = asuint(fsub(asfloat(_t365), asfloat(v28))); // 0043ec
            vcc = and(ex, (abs(asfloat(_t368)) < asfloat(_t366))); // 0043f0
            uint _t369 = select(vcc, _t367, 0x3f800000u); // 0043f8
            v25 = select(ex, _t369, v25);
            v26 = select(ex, _t367, v26);
            v27 = select(ex, _t368, v27);
            ex = m0; // 0043fc
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 004400
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 004404
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 004408
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 00440c
            s0 = 0x000001b6u; // 004410
            s1 = 0x00c00000u; // 004414
            s2 = 0x14000000u; // 00441c
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 004420
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 004428
            s3 = 0x00000000u; // 004430
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 004434
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 004438
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 00443c
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 004440
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 00444c
            m0 = true; // 004450
            vcc = (0.0f > asfloat(v26)); // 004458
            v28 = (0x7fffffffu & v26); // 00445c
            v27 = select(vcc, 0x3f800000u, 0x00000000u); // 004464
            v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 00446c
            v27 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 004470
            v26 = select(vcc, v12, v29); // 004478
            ex = (0xffffffffu == v15); // 00447c
            uint _t370 = asuint(fadd(asfloat(s63), 1.0f)); // 004484
            uint _t371 = select(vcc, v14, v20); // 00448c
            m2 = ex; // 004490
            uint _t372 = asuint(fsub(asfloat(_t370), asfloat(v28))); // 004494
            uint _t373 = asuint(fsub(asfloat(_t370), asfloat(v27))); // 004498
            uint _t374 = 0x3f800000u; // 00449c
            uint _t375 = asuint(mul_legacy(asfloat(_t371), asfloat(_t372))); // 0044a0
            v25 = select(ex, _t374, v25);
            v29 = select(ex, _t375, v29);
            v30 = select(ex, _t372, v30);
            v31 = select(ex, _t373, v31);
            ex = and(ex, (asfloat(_t373) < asfloat(_t375))); // 0044a4
            vcc = and(ex, (asfloat(v28) < asfloat(v27))); // 0044a8
            uint _t376 = select(vcc, 0x00000000u, 0xbf800000u); // 0044ac
            uint _t377 = asuint(fmad(asfloat(v26), asfloat(_t376), 1.0f)); // 0044b4
            v25 = select(ex, _t377, v25);
            ex = m2; // 0044bc
            ex = and(m0, !ex); // 0044c0
            uint _t378 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v27))); // 0044c4
            uint _t379 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 0044c8
            uint _t380 = asuint(fsub(1.0f, asfloat(v26))); // 0044cc
            uint _t381 = asuint(fsub(asfloat(_t378), asfloat(v28))); // 0044d0
            vcc = and(ex, (abs(asfloat(_t381)) < asfloat(_t379))); // 0044d4
            uint _t382 = select(vcc, _t380, 0x3f800000u); // 0044dc
            v25 = select(ex, _t382, v25);
            v26 = select(ex, _t380, v26);
            v27 = select(ex, _t381, v27);
            ex = m0; // 0044e0
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 0044e4
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 0044e8
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 0044ec
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 0044f0
            s0 = 0x000001b6u; // 0044f4
            s1 = 0x00c00000u; // 0044f8
            s2 = 0x14000000u; // 004500
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 004504
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 00450c
            s3 = 0x00000000u; // 004514
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 004518
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 00451c
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 004520
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v27 = asuint(t.x); } // 004524
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 004530
            m0 = true; // 004534
            vcc = (0.0f > asfloat(v27)); // 00453c
            v28 = (0x7fffffffu & v27); // 004540
            v26 = select(vcc, 0x3f800000u, 0x00000000u); // 004548
            v29 = asuint(mul_legacy(asfloat(v26), asfloat(v16))); // 004550
            v26 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 004554
            v27 = select(vcc, v12, v29); // 00455c
            ex = (0xffffffffu == v15); // 004560
            uint _t383 = asuint(fadd(asfloat(s63), 1.0f)); // 004568
            uint _t384 = select(vcc, v14, v20); // 004570
            m2 = ex; // 004574
            uint _t385 = asuint(fsub(asfloat(_t383), asfloat(v28))); // 004578
            uint _t386 = asuint(fsub(asfloat(_t383), asfloat(v26))); // 00457c
            uint _t387 = 0x3f800000u; // 004580
            uint _t388 = asuint(mul_legacy(asfloat(_t384), asfloat(_t385))); // 004584
            v25 = select(ex, _t387, v25);
            v29 = select(ex, _t388, v29);
            v30 = select(ex, _t385, v30);
            v31 = select(ex, _t386, v31);
            ex = and(ex, (asfloat(_t386) < asfloat(_t388))); // 004588
            vcc = and(ex, (asfloat(v28) < asfloat(v26))); // 00458c
            uint _t389 = select(vcc, 0x00000000u, 0xbf800000u); // 004590
            uint _t390 = asuint(fmad(asfloat(v27), asfloat(_t389), 1.0f)); // 004598
            v25 = select(ex, _t390, v25);
            ex = m2; // 0045a0
            ex = and(m0, !ex); // 0045a4
            uint _t391 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v26))); // 0045a8
            uint _t392 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 0045ac
            uint _t393 = asuint(fsub(1.0f, asfloat(v27))); // 0045b0
            uint _t394 = asuint(fsub(asfloat(_t391), asfloat(v28))); // 0045b4
            vcc = and(ex, (abs(asfloat(_t394)) < asfloat(_t392))); // 0045b8
            uint _t395 = select(vcc, _t393, 0x3f800000u); // 0045c0
            v25 = select(ex, _t395, v25);
            v26 = select(ex, _t394, v26);
            v27 = select(ex, _t393, v27);
            ex = m0; // 0045c4
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 0045c8
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 0045cc
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 0045d0
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 0045d4
            s0 = 0x000001b6u; // 0045d8
            s1 = 0x00c00000u; // 0045dc
            s2 = 0x14000000u; // 0045e4
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 0045e8
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 0045f0
            s3 = 0x00000000u; // 0045f8
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 0045fc
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 004600
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 004604
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 004608
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 004614
            m0 = true; // 004618
            vcc = (0.0f > asfloat(v26)); // 004620
            v28 = (0x7fffffffu & v26); // 004624
            v27 = select(vcc, 0x3f800000u, 0x00000000u); // 00462c
            v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 004634
            v27 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 004638
            v25 = select(vcc, v12, v29); // 004640
            ex = (0xffffffffu == v15); // 004644
            uint _t396 = asuint(fadd(asfloat(s63), 1.0f)); // 00464c
            uint _t397 = select(vcc, v14, v20); // 004654
            m2 = ex; // 004658
            uint _t398 = asuint(fsub(asfloat(_t396), asfloat(v28))); // 00465c
            uint _t399 = asuint(fsub(asfloat(_t396), asfloat(v27))); // 004660
            uint _t400 = 0x3f800000u; // 004664
            uint _t401 = asuint(mul_legacy(asfloat(_t397), asfloat(_t398))); // 004668
            v26 = select(ex, _t400, v26);
            v29 = select(ex, _t401, v29);
            v30 = select(ex, _t398, v30);
            v31 = select(ex, _t399, v31);
            ex = and(ex, (asfloat(_t399) < asfloat(_t401))); // 00466c
            vcc = and(ex, (asfloat(v28) < asfloat(v27))); // 004670
            uint _t402 = select(vcc, 0x00000000u, 0xbf800000u); // 004674
            uint _t403 = asuint(fmad(asfloat(v25), asfloat(_t402), 1.0f)); // 00467c
            v26 = select(ex, _t403, v26);
            ex = m2; // 004684
            ex = and(m0, !ex); // 004688
            uint _t404 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v27))); // 00468c
            uint _t405 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 004690
            uint _t406 = asuint(fsub(1.0f, asfloat(v25))); // 004694
            uint _t407 = asuint(fsub(asfloat(_t404), asfloat(v28))); // 004698
            vcc = and(ex, (abs(asfloat(_t407)) < asfloat(_t405))); // 00469c
            uint _t408 = select(vcc, _t406, 0x3f800000u); // 0046a4
            v25 = select(ex, _t406, v25);
            v26 = select(ex, _t408, v26);
            v27 = select(ex, _t407, v27);
            ex = m0; // 0046a8
            v25 = asuint(fadd(asfloat(v17), asfloat(v24))); // 0046ac
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 0046b0
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 0046b4
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 0046b8
            s0 = 0x000001b6u; // 0046bc
            s1 = 0x00c00000u; // 0046c0
            s2 = 0x14000000u; // 0046c8
            v17 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v25))); // 0046cc
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 0046d4
            s3 = 0x00000000u; // 0046dc
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 0046e0
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 0046e4
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v17), asfloat(v27)), 0.0f); v27 = asuint(t.x); } // 0046e8
            m0 = true; // 0046f8
            v28 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 0046fc
            vcc = (0.0f > asfloat(v27)); // 004708
            v27 = (0x7fffffffu & v27); // 00470c
            v17 = select(vcc, 0x3f800000u, 0x00000000u); // 004714
            v29 = asuint(mul_legacy(asfloat(v17), asfloat(v16))); // 00471c
            v17 = asuint(mul_legacy(asfloat(v26), asfloat(v6))); // 004720
            v6 = asuint(fmul(asfloat(v11), asfloat(v7))); // 004724
            v26 = select(vcc, v12, v29); // 004728
            ex = (0xffffffffu == v15); // 00472c
            uint _t409 = asuint(fadd(asfloat(s63), 1.0f)); // 004734
            uint _t410 = select(vcc, v14, v20); // 00473c
            m2 = ex; // 004740
            uint _t411 = asuint(fsub(asfloat(_t409), asfloat(v27))); // 004744
            uint _t412 = asuint(fsub(asfloat(_t409), asfloat(v28))); // 004748
            uint _t413 = 0x3f800000u; // 00474c
            uint _t414 = asuint(mul_legacy(asfloat(_t410), asfloat(_t411))); // 004750
            v7 = select(ex, _t413, v7);
            v29 = select(ex, _t414, v29);
            v30 = select(ex, _t411, v30);
            v31 = select(ex, _t412, v31);
            ex = and(ex, (asfloat(_t412) < asfloat(_t414))); // 004754
            vcc = and(ex, (asfloat(v27) < asfloat(v28))); // 004758
            uint _t415 = select(vcc, 0x00000000u, 0xbf800000u); // 00475c
            uint _t416 = asuint(fmad(asfloat(v26), asfloat(_t415), 1.0f)); // 004764
            v7 = select(ex, _t416, v7);
            ex = m2; // 00476c
            ex = and(m0, !ex); // 004770
            uint _t417 = asuint(fmad(asfloat(v6), asfloat(v13), asfloat(v28))); // 004774
            uint _t418 = asuint(mul_legacy(asfloat(v6), asfloat(v13))); // 004778
            uint _t419 = asuint(fsub(1.0f, asfloat(v26))); // 00477c
            uint _t420 = asuint(fsub(asfloat(_t417), asfloat(v27))); // 004780
            vcc = and(ex, (abs(asfloat(_t420)) < asfloat(_t418))); // 004784
            uint _t421 = select(vcc, _t419, 0x3f800000u); // 00478c
            v7 = select(ex, _t421, v7);
            v26 = select(ex, _t419, v26);
            v27 = select(ex, _t420, v27);
            v28 = select(ex, _t417, v28);
            ex = m0; // 004790
            v25 = asuint(fadd(asfloat(v25), asfloat(v24))); // 004794
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 004798
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 00479c
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 0047a0
            s0 = 0x000001b6u; // 0047a4
            s1 = 0x00c00000u; // 0047a8
            s2 = 0x14000000u; // 0047b0
            v25 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v25))); // 0047b4
            v18 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 0047b8
            s3 = 0x00000000u; // 0047bc
            v7 = asuint(mul_legacy(asfloat(v7), asfloat(v17))); // 0047c0
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v25), asfloat(v18)), 0.0f); v22 = asuint(t.x); } // 0047c4
            v18 = asuint(fadd(asfloat(v19), asfloat(v21))); // 0047d0
            v19 = asuint(fmul(asfloat(v11), asfloat(v21))); // 0047d4
            m0 = true; // 0047d8
            v18 = asuint(fmad(asfloat(v19), asfloat(v23), asfloat(v18))); // 0047dc
            vcc = (0.0f > asfloat(v22)); // 0047e4
            v24 = select(vcc, 0x3f800000u, 0x00000000u); // 0047e8
            v21 = asuint(mul_legacy(asfloat(v24), asfloat(v16))); // 0047f0
            v16 = (0x7fffffffu & v22); // 0047f4
            v12 = select(vcc, v12, v21); // 0047fc
            ex = (0xffffffffu == v15); // 004800
            uint _t422 = asuint(fadd(asfloat(s63), 1.0f)); // 004808
            uint _t423 = select(vcc, v14, v20); // 004810
            uint _t424 = 0x3f800000u; // 004814
            m2 = ex; // 004818
            uint _t425 = asuint(fsub(asfloat(_t422), asfloat(v16))); // 00481c
            uint _t426 = asuint(fsub(asfloat(_t422), asfloat(v18))); // 004820
            uint _t427 = asuint(mul_legacy(asfloat(_t423), asfloat(_t425))); // 004824
            v6 = select(ex, _t424, v6);
            v11 = select(ex, _t427, v11);
            v13 = select(ex, _t425, v13);
            v14 = select(ex, _t426, v14);
            v15 = select(ex, _t422, v15);
            ex = and(ex, (asfloat(_t426) < asfloat(_t427))); // 004828
            vcc = and(ex, (asfloat(v16) < asfloat(v18))); // 00482c
            uint _t428 = select(vcc, 0x00000000u, 0xbf800000u); // 004830
            uint _t429 = asuint(fmad(asfloat(v12), asfloat(_t428), 1.0f)); // 004838
            v6 = select(ex, _t429, v6);
            ex = m2; // 004840
            ex = and(m0, !ex); // 004844
            uint _t430 = asuint(fmul(asfloat(v11), asfloat(v6))); // 004848
            uint _t431 = asuint(fsub(1.0f, asfloat(v12))); // 00484c
            uint _t432 = asuint(fmad(asfloat(_t430), asfloat(v13), asfloat(v18))); // 004850
            uint _t433 = asuint(mul_legacy(asfloat(_t430), asfloat(v13))); // 004854
            uint _t434 = asuint(fsub(asfloat(_t432), asfloat(v16))); // 004858
            vcc = and(ex, (abs(asfloat(_t434)) < asfloat(_t433))); // 00485c
            uint _t435 = select(vcc, _t431, 0x3f800000u); // 004864
            v6 = select(ex, _t435, v6);
            v11 = select(ex, _t434, v11);
            v12 = select(ex, _t431, v12);
            v18 = select(ex, _t432, v18);
            ex = m0; // 004868
            v6 = asuint(mul_legacy(asfloat(v6), asfloat(v7))); // 00486c
        }
    }
    if (b_2cbc) {
        ex = m28; // 004870
        v7 = asuint(fadd(-1.0f, asfloat(v6))); // 004874
        v2 = asuint(saturate(mul_legacy(asfloat(v10), asfloat(v2)))); // 004878
        v7 = asuint(fmad(asfloat(v7), asfloat(v9), 1.0f)); // 004880
        v9 = asuint(fsub(asfloat(v6), asfloat(v7))); // 004888
        v7 = asuint(saturate(fmad(asfloat(v9), asfloat(v2), asfloat(v7)))); // 00488c
        v8 = asuint(mul_legacy(asfloat(v7), asfloat(v8))); // 004894
    }
    if (b_106c) {
        ex = m24; // 004898
        v2 = asuint(fsub(1.0f, asfloat(v8))); // 0048a4
        v6 = asuint(fsub(1.0f, asfloat(v3))); // 0048a8
        v7 = asuint(fsub(1.0f, asfloat(v4))); // 0048ac
        v11 = asuint(fsub(1.0f, asfloat(v5))); // 0048b0
        { uint2 w = cbv_off(cb_1_120, 0x00000058u); s0 = view_dword(w, 0u); } // 0048b8
        v8 = asuint(fmad(asfloat(s0), asfloat(v2), asfloat(v8))); // 0048c4
        v3 = asuint(fmad(asfloat(s0), asfloat(v6), asfloat(v3))); // 0048c8
        v4 = asuint(fmad(asfloat(s0), asfloat(v7), asfloat(v4))); // 0048cc
        v5 = asuint(fmad(asfloat(s0), asfloat(v11), asfloat(v5))); // 0048d0
    }
    if (b_101c) {
        ex = m82; // 0048d4
    }
    if (b_1000) {
        ex = and(m68, !ex); // 0048d8
        b_48dc = ex; // 0048dc
        if (b_48dc) {
            v4 = (v16 >> (0x00000006u & 31u)); // 0048ec
            vcc = (0.0f == asfloat(v35)); // 0048f0
            v8 = 0x3f800000u; // 0048f4
            v4 = (0x00000001u & v4); // 0048f8
            { float4 t = tex(s_0_4a0).Load(int3(int(v21), int(v20), 0)); v3 = asuint(t.x); } // 004900
            { uint2 w = raw_const(s_1_80, sh_1_80, 0x00000008u); s8 = view_dword(w, 0u); } // 004918
            { uint2 w = cbv_off(cb_1_120, 0x00000030u); uint4 q0 = view_dword4(w, 0u); s56=q0.x; s57=q0.y; s58=q0.z; s59=q0.w; } // 004924
            m0 = (0x00000001u == v4); // 004930
            vcc = and(vcc, m0); // 004938
            v3 = asuint(fsub(asfloat(v33), asfloat(v3))); // 004940
            v3 = asuint(rcp_(asfloat(v3))); // 004944
            v3 = asuint(mul_legacy(asfloat(s8), asfloat(v3))); // 004948
            v33 = select(vcc, v3, v2); // 00494c
            vcc = !m78; // 004950
            v37 = asuint(fmad(asfloat(v33), asfloat(v26), asfloat(s56))); // 004958
            v38 = asuint(fmad(asfloat(v33), asfloat(v24), asfloat(s57))); // 004960
            v39 = asuint(fmad(asfloat(v33), asfloat(v25), asfloat(s58))); // 004968
            if (vcc) { // 004970
                v3 = 0x00000000u; // 004984
                v41 = 0x3f800000u; // 004988
                { uint2 w = raw_const(s_0_120, sh_0_120, 0x00000244u); uint2 q0 = view_dword2(w, 0u); s16=q0.x; s17=q0.y; } // 004990
                { uint2 w = cbv_off(cb_1_e0, 0x00000210u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; uint4 q4 = view_dword4(w, 4u); s12=q4.x; s13=q4.y; s14=q4.z; s15=q4.w; } // 004998
                { uint2 w = cbv_off(cb_1_e0, 0x00000230u); uint4 q0 = view_dword4(w, 0u); s0=q0.x; s1=q0.y; s2=q0.z; s3=q0.w; } // 0049a0
                v4 = asuint(mul_legacy(asfloat(s8), asfloat(v37))); // 0049ac
                v5 = asuint(mul_legacy(asfloat(s12), asfloat(v37))); // 0049b0
                v8 = asuint(mul_legacy(asfloat(s0), asfloat(v37))); // 0049b4
                v4 = asuint(fmad(asfloat(s9), asfloat(v38), asfloat(v4))); // 0049b8
                v5 = asuint(fmad(asfloat(s13), asfloat(v38), asfloat(v5))); // 0049bc
                v8 = asuint(fmad(asfloat(s1), asfloat(v38), asfloat(v8))); // 0049c0
                v4 = asuint(fmad(asfloat(s10), asfloat(v39), asfloat(v4))); // 0049c4
                v5 = asuint(fmad(asfloat(s14), asfloat(v39), asfloat(v5))); // 0049c8
                v8 = asuint(fmad(asfloat(s2), asfloat(v39), asfloat(v8))); // 0049cc
                v35 = asuint(fadd(asfloat(s11), asfloat(v4))); // 0049d0
                v40 = asuint(fadd(asfloat(s15), asfloat(v5))); // 0049d4
                v8 = asuint(fadd(asfloat(s3), asfloat(v8))); // 0049d8
                v4 = asuint(fmad(asfloat(v35), 2.0f, -1.0f)); // 0049dc
                v5 = asuint(fmad(asfloat(v40), 2.0f, -1.0f)); // 0049e4
                m0 = (abs(asfloat(v4)) <= 1.0f); // 0049f0
                m2 = (abs(asfloat(v5)) <= 1.0f); // 0049f8
                v42 = (0x7fffffffu & v4); // 004a00
                v43 = (0x7fffffffu & v5); // 004a08
                v4 = v3; // 004a10
                v5 = v3; // 004a14
                m0 = and(m0, m2); // 004a18
                m18 = true; ex = m0; // 004a1c
                if (ex) { // 004a20
                    v5 = 0x3f800000u; // 004a2c
                    s0 = 0x00000092u; // 004a30
                    s1 = 0x00c00000u; // 004a34
                    s2 = 0x14500000u; // 004a3c
                    s3 = 0x00000000u; // 004a44
                    { float4 t = tex(s_0_4e0).SampleLevel(samp_1, float2(asfloat(v35), asfloat(v40)), asfloat(v5)); v3 = asuint(t.x); v4 = asuint(t.y); v5 = asuint(t.z); } // 004a4c
                    v35 = asuint(vmax(asfloat(v42), asfloat(v43))); // 004a58
                    v35 = asuint(fadd(asfloat(0xbf666666u), asfloat(v35))); // 004a5c
                    v41 = asuint(saturate(mul_legacy(asfloat(0x41200000u), asfloat(v35)))); // 004a64
                }
                ex = m18; // 004a70
                v3 = asuint(fmad(asfloat(v4), asfloat(v8), fneg(asfloat(v3)))); // 004a78
                v3 = asuint(vmax(0.0f, asfloat(v3))); // 004a80
                v3 = asuint(vmin(asfloat(v5), asfloat(v3))); // 004a84
                v3 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v3))); // 004a88
                v3 = asuint(exp2_(asfloat(v3))); // 004a90
                v8 = asuint(saturate(fadd(asfloat(v3), asfloat(s17)))); // 004a94
                v3 = asuint(fsub(asfloat(s16), asfloat(v8))); // 004a9c
                v8 = asuint(fmad(asfloat(v3), asfloat(v41), asfloat(v8))); // 004aa0
            }
            v41 = uint(int(asfloat(v28))); // 004ab4
            v40 = uint(int(asfloat(v23))); // 004ab8
            v42 = 0x00000000u; // 004abc
            v28 = asuint(mul_legacy(asfloat(v33), asfloat(v30))); // 004ac8
            v4 = (0x0000003fu & v41); // 004acc
            v3 = (0x0000003fu & v40); // 004ad0
            m0 = (0.0f < asfloat(v36)); // 004ad4
            vcc = (0x00000000u == v22); // 004adc
            v36 = asuint(mul_legacy(asfloat(v33), asfloat(v31))); // 004ae0
            v31 = asuint(mul_legacy(asfloat(v33), asfloat(v32))); // 004ae4
            { uint2 w = raw_const(s_0_140, sh_0_140, 0x000005f0u); s58 = view_dword(w, 0u); } // 004aec
            { float4 t = tex_array(s_0_5e0).Load(int4(int(v3), int(v4), int(v42), 0)); v3 = asuint(t.x); } // 004af4
            s2 = s58 & 0x0000003fu; scc = (s2 != 0u); // 004b04
            v4 = asuint(float(s2 & 0xffu)); // 004b08
            { uint2 w = cbv_off(cb_1_e0, 0x00000088u); uint2 q0 = view_dword2(w, 0u); s56=q0.x; s57=q0.y; } // 004b0c
            { uint2 w = cbv_off(cb_1_e0, 0x000001c4u); s2 = view_dword(w, 0u); } // 004b14
            scc = (s2 != 0x00000000u); // 004b20
            m60 = select(scc, true, false); // 004b24
            scc = (s56 != 0x00000000u); // 004b28
            m72 = select(scc, true, false); // 004b2c
            m2 = and(vcc, m0); // 004b30
            v3 = asuint(fmad(asfloat(0x3f1e377au), asfloat(v4), asfloat(v3))); // 004b38
            v4 = v42; // 004b40
            v23 = asuint(fract_(asfloat(v3))); // 004b44
            v5 = asuint(trunc_(asfloat(v23))); // 004b48
            v3 = asuint(fsub(asfloat(v23), asfloat(v5))); // 004b4c
            v30 = asuint(sin_turns(asfloat(v3))); // 004b50
            v35 = asuint(cos_turns(asfloat(v3))); // 004b54
            ex = m2; m2 = true; // 004b58
            if (ex) { // 004b5c
                { uint2 w = raw_at(s_0_260, sh_0_260, (v29 * 48u + 12u)); v3 = view_dword(w, 0u); } // 004b74
                v3 = (v3 >> (0x00000010u & 31u)); // 004b80
                { uint2 w = raw_at(s_0_60, sh_0_60, (v3 * 32u + 24u)); v3 = view_dword(w, 0u); } // 004b84
                v5 = (0x00300000u & v3); // 004b90
                v4 = bfe_u32(v3, 0x00000014u, 0x00000001u); // 004b98
                vcc = (0x00200000u == v5); // 004ba0
                v42 = select(vcc, 0x00000001u, 0x00000000u); // 004ba8
            }
            ex = m2; // 004bb0
            v3 = 0x3f800000u; // 004bbc
            v32 = 0x00000000u; // 004bc0
            m2 = (0x00000000u != v4); // 004bc4
            v4 = v3; // 004bcc
            v5 = v3; // 004bd0
            v29 = v32; // 004bd4
            { uint2 w = cbv_off(cb_1_e0, 0x0000003cu); s8 = view_dword(w, 0u); } // 004bdc
            scc = (s8 != 0x00000000u); // 004be8
            if (scc) { // 004bec
                v3 = asuint(mul_legacy(asfloat(v11), asfloat(v24))); // 004bf8
                v4 = asuint(mul_legacy(asfloat(s90), 0.5f)); // 004bfc
                v5 = asuint(mul_legacy(asfloat(s90), -0.5f)); // 004c04
                vcc = (0x00000006u != v27); // 004c0c
                m14 = (0x00000000u != v42); // 004c10
                v3 = asuint(fmad(asfloat(v10), fneg(asfloat(v26)), fneg(asfloat(v3)))); // 004c18
                v3 = asuint(fmad(fneg(asfloat(v9)), asfloat(v25), asfloat(v3))); // 004c20
                v3 = asuint(mul_legacy(asfloat(v3), asfloat(v34))); // 004c28
                { uint2 w = cbv_off(cb_1_e0, 0x00000060u); uint4 q0 = view_dword4(w, 0u); s52=q0.x; s53=q0.y; s54=q0.z; s55=q0.w; } // 004c30
                { uint2 w = cbv_off(cb_1_e0, 0x00000090u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; uint4 q8 = view_dword4(w, 8u); s24=q8.x; s25=q8.y; s26=q8.z; s27=q8.w; uint4 q12 = view_dword4(w, 12u); s28=q12.x; s29=q12.y; s30=q12.z; s31=q12.w; } // 004c38
                { uint2 w = cbv_off(cb_1_e0, 0x000000d0u); uint4 q0 = view_dword4(w, 0u); s32=q0.x; s33=q0.y; s34=q0.z; s35=q0.w; uint4 q4 = view_dword4(w, 4u); s36=q4.x; s37=q4.y; s38=q4.z; s39=q4.w; uint4 q8 = view_dword4(w, 8u); s40=q8.x; s41=q8.y; s42=q8.z; s43=q8.w; uint4 q12 = view_dword4(w, 12u); s44=q12.x; s45=q12.y; s46=q12.z; s47=q12.w; } // 004c40
                { uint2 w = cbv_off(cb_1_e0, 0x00000150u); uint4 q0 = view_dword4(w, 0u); s48=q0.x; s49=q0.y; s50=q0.z; s51=q0.w; } // 004c48
                v3 = asuint(med3_f32(asfloat(v3), asfloat(v5), asfloat(v4))); // 004c50
                v4 = asuint(fmul(vmin(abs(asfloat(v34)), asfloat(v4)), 0.5f)); // 004c58
                v25 = select(vcc, v4, 0x00000000u); // 004c60
                vcc = m60; // 004c64
                v25 = asuint(fmad(asfloat(0x3fc00000u), abs(asfloat(v3)), asfloat(v25))); // 004c68
                v3 = asuint(fmad(fneg(asfloat(s71)), asfloat(v23), 0.5f)); // 004c74
                v29 = s52; // 004c80
                v26 = asuint(fmad(asfloat(s16), asfloat(v28), asfloat(s32))); // 004c84
                v32 = asuint(fmad(asfloat(s17), asfloat(v36), asfloat(s33))); // 004c8c
                v4 = asuint(fmad(asfloat(s52), fneg(asfloat(s50)), asfloat(v3))); // 004c94
                v5 = asuint(fmad(asfloat(s53), fneg(asfloat(s50)), asfloat(v3))); // 004c9c
                v24 = asuint(fmad(asfloat(s54), fneg(asfloat(s50)), asfloat(v3))); // 004ca4
                v27 = asuint(fmad(asfloat(s18), asfloat(v31), asfloat(s34))); // 004cac
                v3 = asuint(vmax(abs(asfloat(v26)), abs(asfloat(v32)))); // 004cb4
                v54 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(s51))); // 004cbc
                if (vcc) { // 004cc8
                    v34 = asuint(fadd(-0.5f, asfloat(v27))); // 004ccc
                    v34 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v34)))); // 004cd0
                    v34 = asuint(vmax(0.0f, asfloat(v34))); // 004cdc
                    v34 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v34))); // 004ce0
                    v3 = asuint(vmax(asfloat(v34), asfloat(v3))); // 004ce8
                }
                v45 = 0x00000008u; // 004cec
                m12 = true; // 004cf0
                ex = (asfloat(v3) < asfloat(v4)); // 004cf4
                if (ex) { // 004cf8
                    v4 = 0xffffffffu; // 004d04
                    { uint2 w = raw_const(s_0_140, sh_0_140, 0x0000052cu); s8 = view_dword(w, 0u); } // 004d0c
                    scc = (s8 != 0x3f800000u); // 004d18
                    if (scc) { // 004d1c
                        v4 = uint(asfloat(s64)); // 004d20
                        v4 = (v4 * v41); // 004d2c
                        v4 = (v4 + v40); // 004d34
                        v34 = (v4 >> (0x00000005u & 31u)); // 004d38
                        v4 = (0x00000001u << (v4 & 31u)); // 004d3c
                        { uint2 w = raw_at(s_0_220, sh_0_220, (v34 * 4u)); v34 = view_dword(w, 0u); } // 004d48
                        v4 = (v4 & v34); // 004d54
                        vcc = (0x00000000u != v4); // 004d58
                        v4 = select(vcc, 0xffffffffu, 0x00000000u); // 004d5c
                    }
                    vcc = (0xffffffffu == v4); // 004d64
                    v45 = select(vcc, 0x00000009u, 0x00000008u); // 004d68
                }
                ex = m12; // 004d70
                v34 = asuint(fmad(asfloat(s20), asfloat(v28), asfloat(s36))); // 004d74
                v41 = asuint(fmad(asfloat(s21), asfloat(v36), asfloat(s37))); // 004d7c
                v40 = asuint(fmad(asfloat(s22), asfloat(v31), asfloat(s38))); // 004d84
                vcc = m60; // 004d8c
                v4 = asuint(vmax(abs(asfloat(v34)), abs(asfloat(v41)))); // 004d90
                if (vcc) { // 004d98
                    v42 = asuint(fadd(-0.5f, asfloat(v40))); // 004d9c
                    v42 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v42)))); // 004da0
                    v42 = asuint(vmax(0.0f, asfloat(v42))); // 004dac
                    v42 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v42))); // 004db0
                    v4 = asuint(vmax(asfloat(v42), asfloat(v4))); // 004db8
                }
                v46 = (0x00000002u | v45); // 004dbc
                vcc = (asfloat(v4) < asfloat(v5)); // 004dc0
                v42 = asuint(fmad(asfloat(s24), asfloat(v28), asfloat(s40))); // 004dc4
                v44 = asuint(fmad(asfloat(s25), asfloat(v36), asfloat(s41))); // 004dcc
                v43 = asuint(fmad(asfloat(s26), asfloat(v31), asfloat(s42))); // 004dd4
                v46 = select(vcc, v46, v45); // 004ddc
                vcc = m60; // 004de0
                v5 = asuint(vmax(abs(asfloat(v42)), abs(asfloat(v44)))); // 004de4
                if (vcc) { // 004dec
                    v45 = asuint(fadd(-0.5f, asfloat(v43))); // 004df0
                    v45 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v45)))); // 004df4
                    v45 = asuint(vmax(0.0f, asfloat(v45))); // 004e00
                    v45 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v45))); // 004e04
                    v5 = asuint(vmax(asfloat(v45), asfloat(v5))); // 004e0c
                }
                v45 = s46; // 004e10
                v36 = asuint(fmad(asfloat(s29), asfloat(v36), asfloat(s45))); // 004e14
                v28 = asuint(fmad(asfloat(s28), asfloat(v28), asfloat(s44))); // 004e1c
                vcc = (asfloat(v5) < asfloat(v24)); // 004e24
                v47 = (0x00000004u | v46); // 004e28
                v45 = asuint(fmad(asfloat(s30), asfloat(v31), asfloat(v45))); // 004e2c
                v24 = asuint(vmax(abs(asfloat(v28)), abs(asfloat(v36)))); // 004e30
                v46 = select(vcc, v47, v46); // 004e38
                vcc = m60; // 004e3c
                if (vcc) { // 004e40
                    v31 = asuint(fadd(-0.5f, asfloat(v45))); // 004e44
                    v31 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v31)))); // 004e48
                    v31 = asuint(vmax(0.0f, asfloat(v31))); // 004e54
                    v31 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v31))); // 004e58
                    v24 = asuint(vmax(asfloat(v31), asfloat(v24))); // 004e60
                }
                v46 = firstbitlow(v46); // 004e74
                v49 = asuint(fadd(asfloat(0xc20c0000u), asfloat(v33))); // 004e78
                v53 = asuint(rcp_(asfloat(s48))); // 004e80
                v31 = (0x00000009u + v46); // 004e84
                v48 = asuint(float(int(v46))); // 004e88
                v49 = asuint(saturate(mul_legacy(asfloat(0xbd4ccccdu), asfloat(v49)))); // 004e8c
                m12 = (0x00000003u == v46); // 004e98
                v50 = asuint(fadd(asfloat(v48), asfloat(v48))); // 004ea0
                v49 = asuint(fmad(asfloat(v50), asfloat(v49), 1.0f)); // 004ea4
                { uint2 w = raw_const(s_1_0, sh_1_0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s28=q0.x; s29=q0.y; s30=q0.z; s31=q0.w; } // 004eb0
                { uint2 w = cbv_off(cb_1_e0, (v31 * 16u + 8u)); v47 = view_dword(w, 0u); } // 004eb8
                { uint2 w = cbv_off(cb_1_e0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; } // 004ec0
                { uint2 w = cbv_off(cb_1_e0, 0x00000130u); uint4 q0 = view_dword4(w, 0u); s24=q0.x; s25=q0.y; s26=q0.z; s27=q0.w; } // 004ec8
                m8 = (0x00000001u == v46); // 004ed4
                m10 = (0x00000002u == v46); // 004edc
                v32 = select(m8, v41, v32); // 004ee4
                v26 = select(m8, v34, v26); // 004eec
                v27 = select(m8, v40, v27); // 004ef4
                v34 = asuint(rcp_(asfloat(v49))); // 004efc
                v32 = select(m10, v44, v32); // 004f00
                v26 = select(m10, v42, v26); // 004f08
                v27 = select(m10, v43, v27); // 004f10
                v42 = asuint(fadd(0.5f, asfloat(v48))); // 004f18
                v32 = select(m12, v36, v32); // 004f1c
                v31 = asuint(mul_legacy(asfloat(s29), asfloat(v11))); // 004f28
                v26 = select(m12, v28, v26); // 004f2c
                v51 = s21; // 004f34
                v52 = s17; // 004f38
                v32 = asuint(fadd(asfloat(v42), asfloat(v32))); // 004f3c
                v31 = asuint(fmad(asfloat(s28), asfloat(v10), asfloat(v31))); // 004f40
                v42 = asuint(mul_legacy(asfloat(v34), asfloat(v25))); // 004f44
                v50 = select(m8, v51, s20); // 004f48
                v41 = select(m8, v52, s16); // 004f50
                v51 = s25; // 004f58
                v31 = asuint(fmad(asfloat(s30), asfloat(v9), asfloat(v31))); // 004f5c
                v27 = select(m12, v45, v27); // 004f60
                v44 = select(m10, s22, v50); // 004f68
                v41 = select(m10, s18, v41); // 004f70
                v40 = select(m8, v51, s24); // 004f78
                v49 = asuint(saturate(fadd(asfloat(v31), 1.0f))); // 004f80
                vcc = (0.0f < asfloat(v31)); // 004f88
                m16 = (0x00000000u == v46); // 004f8c
                v36 = select(m12, s19, v41); // 004f94
                v40 = select(m10, s26, v40); // 004f9c
                v41 = select(m12, s23, v44); // 004fa4
                v43 = asuint(mul_legacy(asfloat(v49), asfloat(v53))); // 004fac
                v25 = asuint(fadd(0.5f, asfloat(v26))); // 004fb0
                v28 = v23; // 004fb4
                v40 = select(m12, s27, v40); // 004fb8
                v26 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(v32))); // 004fc0
                v41 = asuint(fmad(asfloat(v43), asfloat(v41), asfloat(v36))); // 004fc8
                v34 = v36; // 004fd0
                m14 = and(m14, vcc); // 004fd4
                m14 = and(m16, m14); // 004fd8
                v32 = asuint(vmin(asfloat(v41), asfloat(v40))); // 004fdc
                v27 = asuint(fmad(fneg(asfloat(v42)), asfloat(v47), asfloat(v27))); // 004fe4
                ex = m14; m14 = true; // 004fec
                uint _t436 = asuint(fsub(1.0f, abs(asfloat(v31)))); // 004ff0
                uint _t437 = asuint(fmad(asfloat(0x40e00000u), asfloat(_t436), 2.0f)); // 004ff8
                uint _t438 = asuint(fadd(asfloat(_t437), asfloat(v23))); // 005004
                uint _t439 = asuint(mul_legacy(asfloat(_t437), asfloat(v36))); // 005008
                v28 = select(ex, _t438, v28);
                v31 = select(ex, _t437, v31);
                v34 = select(ex, _t439, v34);
                ex = m14; // 00500c
                v27 = asuint(fsub(asfloat(v27), asfloat(v34))); // 005020
                v27 = asuint(fmad(fneg(asfloat(v32)), asfloat(v28), asfloat(v27))); // 005024
                v28 = asuint(fsub(1.0f, asfloat(v8))); // 00502c
                v28 = asuint(saturate(mul_legacy(asfloat(0x3faaaaabu), asfloat(v28)))); // 005030
                { uint2 w = cbv_off(cb_1_100, 0x000000c0u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 005040
                { uint2 w = cbv_off(cb_0_860, 0x0000073cu); s40 = view_dword(w, 0u); } // 005048
                { uint2 w = cbv_off(cb_0_860, 0x00000740u); uint4 q0 = view_dword4(w, 0u); s28=q0.x; s29=q0.y; s30=q0.z; s31=q0.w; } // 005050
                v31 = asuint(fsub(asfloat(v39), asfloat(s18))); // 00505c
                s18 = s40 & 0x00000003u; scc = (s18 != 0u); // 005060
                scc = (s18 != 0x00000000u); // 005064
                m14 = (asfloat(s31) > asfloat(v31)); // 005068
                m18 = select(scc, true, false); // 005070
                m14 = and(m14, m18); // 005074
                ex = m14; m14 = true; // 005078
                if (ex) { // 00507c
                    { uint2 w = cbv_off(cb_0_860, 0x00000730u); uint4 q0 = view_dword4(w, 0u); s32=q0.x; s33=q0.y; s34=q0.z; s35=q0.w; } // 005080
                    v34 = s30; // 005088
                    v40 = s29; // 00508c
                    v42 = s28; // 005090
                    s18 = s40 & 0x00000008u; scc = (s18 != 0u); // 005094
                    scc = (s18 != 0x00000000u); // 005098
                    v32 = s34; // 0050a0
                    v39 = s33; // 0050a4
                    v41 = s32; // 0050a8
                    if (scc) { // 0050ac
                        v32 = asuint(fsub(asfloat(v37), asfloat(s16))); // 0050b0
                        v34 = asuint(fsub(asfloat(v38), asfloat(s17))); // 0050b4
                        s44 = 0x00000092u; // 0050c0
                        s45 = 0x00c00000u; // 0050c4
                        s46 = 0x14500000u; // 0050cc
                        s47 = 0x00000000u; // 0050d4
                        { uint2 w = cbv_off(cb_0_8a0, 0x00000000u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; } // 0050dc
                        v39 = asuint(mul_legacy(asfloat(s22), 0.5f)); // 0050e8
                        v40 = asuint(mul_legacy(asfloat(s23), 0.5f)); // 0050f0
                        v41 = asuint(fmad(-0.5f, asfloat(s22), asfloat(v32))); // 0050f8
                        v42 = asuint(fmad(-0.5f, asfloat(s23), asfloat(v34))); // 005100
                        v37 = asuint(rcp_(asfloat(s22))); // 005108
                        v41 = asuint(fsub(asfloat(v41), asfloat(s20))); // 00510c
                        v42 = asuint(fsub(asfloat(v42), asfloat(s21))); // 005110
                        v39 = asuint(rcp_(asfloat(v39))); // 005114
                        v40 = asuint(rcp_(asfloat(v40))); // 005118
                        v39 = asuint(saturate(mul_legacy(abs(asfloat(v41)), asfloat(v39)))); // 00511c
                        v38 = asuint(rcp_(asfloat(s23))); // 005124
                        v40 = asuint(saturate(mul_legacy(abs(asfloat(v42)), asfloat(v40)))); // 005128
                        v41 = asuint(rcp_(asfloat(s18))); // 005130
                        v45 = asuint(vmax(asfloat(v39), asfloat(v40))); // 005134
                        v39 = asuint(fsub(asfloat(v32), asfloat(s20))); // 005138
                        v40 = asuint(fsub(asfloat(v34), asfloat(s21))); // 00513c
                        v32 = asuint(fsub(asfloat(v32), asfloat(s16))); // 005148
                        v42 = asuint(rcp_(asfloat(s19))); // 00514c
                        v46 = asuint(mul_legacy(asfloat(v39), asfloat(v37))); // 005150
                        v47 = asuint(fmad(fneg(asfloat(v40)), asfloat(v38), 1.0f)); // 005154
                        v34 = asuint(fsub(asfloat(v34), asfloat(s17))); // 00515c
                        v32 = asuint(mul_legacy(asfloat(v32), asfloat(v41))); // 005160
                        v45 = asuint(fadd(asfloat(0xbf4ccccdu), asfloat(v45))); // 005164
                        v34 = asuint(fmad(fneg(asfloat(v34)), asfloat(v42), 1.0f)); // 00516c
                        v45 = asuint(saturate(mul_legacy(asfloat(0x40a00001u), asfloat(v45)))); // 005174
                        v48 = asuint(fmad(-2.0f, asfloat(v45), asfloat(0x40400000u))); // 005180
                        v45 = asuint(mul_legacy(asfloat(v45), asfloat(v45))); // 005188
                        { float4 t = tex(s_0_4c0).SampleLevel(samp_1, float2(asfloat(v46), asfloat(v47)), 0.0f); v37 = asuint(t.x); v38 = asuint(t.y); v39 = asuint(t.z); v40 = asuint(t.w); } // 005190
                        v45 = asuint(mul_legacy(asfloat(v45), asfloat(v48))); // 0051a8
                        { float4 t = tex(s_0_380).SampleLevel(samp_1, float2(asfloat(v32), asfloat(v34)), 0.0f); v41 = asuint(t.x); v42 = asuint(t.y); v43 = asuint(t.z); v44 = asuint(t.w); } // 0051b0
                        v41 = asuint(fsub(asfloat(v41), asfloat(v37))); // 0051cc
                        v42 = asuint(fsub(asfloat(v42), asfloat(v38))); // 0051d0
                        v43 = asuint(fsub(asfloat(v43), asfloat(v39))); // 0051d4
                        v44 = asuint(fsub(asfloat(v44), asfloat(v40))); // 0051d8
                        v48 = asuint(fmad(asfloat(v45), asfloat(v41), asfloat(v37))); // 0051dc
                        v49 = asuint(fmad(asfloat(v45), asfloat(v42), asfloat(v38))); // 0051e4
                        v50 = asuint(fmad(asfloat(v45), asfloat(v43), asfloat(v39))); // 0051ec
                        v51 = asuint(fmad(asfloat(v45), asfloat(v44), asfloat(v40))); // 0051f4
                        { float4 t = tex(s_0_720).SampleLevel(samp_1, float2(asfloat(v46), asfloat(v47)), 0.0f); v37 = asuint(t.x); v38 = asuint(t.y); v39 = asuint(t.z); v40 = asuint(t.w); } // 005200
                        { float4 t = tex(s_0_340).SampleLevel(samp_1, float2(asfloat(v32), asfloat(v34)), 0.0f); v41 = asuint(t.x); v42 = asuint(t.y); v43 = asuint(t.z); v44 = asuint(t.w); } // 00521c
                        v32 = asuint(fsub(asfloat(v41), asfloat(v37))); // 00522c
                        v34 = asuint(fsub(asfloat(v42), asfloat(v38))); // 005230
                        v41 = asuint(fsub(asfloat(v43), asfloat(v39))); // 005234
                        v42 = asuint(fsub(asfloat(v44), asfloat(v40))); // 005238
                        v37 = asuint(fmad(asfloat(v45), asfloat(v32), asfloat(v37))); // 00523c
                        v34 = asuint(fmad(asfloat(v45), asfloat(v34), asfloat(v38))); // 005240
                        v38 = asuint(fmad(asfloat(v45), asfloat(v41), asfloat(v39))); // 005248
                        v43 = asuint(fmad(asfloat(v45), asfloat(v42), asfloat(v40))); // 005250
                        v41 = asuint(mul_legacy(asfloat(v48), asfloat(v51))); // 005258
                        v39 = asuint(mul_legacy(asfloat(v49), asfloat(v51))); // 00525c
                        v32 = asuint(mul_legacy(asfloat(v50), asfloat(v51))); // 005260
                        v40 = asuint(mul_legacy(asfloat(v34), asfloat(v43))); // 005264
                        v42 = asuint(mul_legacy(asfloat(v37), asfloat(v43))); // 005268
                        v34 = asuint(mul_legacy(asfloat(v38), asfloat(v43))); // 00526c
                    }
                    s16 = s40 & 0x00000028u; scc = (s16 != 0u); // 005270
                    scc = (s16 == 0x00000028u); // 005274
                    if (scc) { // 005278
                        v41 = asuint(mul_legacy(asfloat(s32), asfloat(v41))); // 00527c
                        v39 = asuint(mul_legacy(asfloat(s33), asfloat(v39))); // 005280
                        v32 = asuint(mul_legacy(asfloat(s34), asfloat(v32))); // 005284
                        v42 = asuint(mul_legacy(asfloat(s28), asfloat(v42))); // 005288
                        v40 = asuint(mul_legacy(asfloat(s29), asfloat(v40))); // 00528c
                        v34 = asuint(mul_legacy(asfloat(s30), asfloat(v34))); // 005290
                    }
                    s16 = s40 & 0x00000010u; scc = (s16 != 0u); // 005294
                    scc = (s16 != 0x00000000u); // 005298
                    if (scc) { // 00529c
                        { uint2 w = cbv_off(cb_0_860, 0x00000700u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; } // 0052ac
                        v37 = asuint(fsub(asfloat(s16), asfloat(v41))); // 0052b8
                        v38 = asuint(fsub(asfloat(s17), asfloat(v39))); // 0052bc
                        v43 = asuint(fsub(asfloat(s18), asfloat(v32))); // 0052c0
                        v44 = asuint(fsub(asfloat(s20), asfloat(v42))); // 0052c4
                        v45 = asuint(fsub(asfloat(s21), asfloat(v40))); // 0052c8
                        v46 = asuint(fsub(asfloat(s22), asfloat(v34))); // 0052cc
                        v41 = asuint(fmad(asfloat(s19), asfloat(v37), asfloat(v41))); // 0052d0
                        v39 = asuint(fmad(asfloat(s19), asfloat(v38), asfloat(v39))); // 0052d4
                        v32 = asuint(fmad(asfloat(s19), asfloat(v43), asfloat(v32))); // 0052d8
                        v42 = asuint(fmad(asfloat(s19), asfloat(v44), asfloat(v42))); // 0052dc
                        v40 = asuint(fmad(asfloat(s19), asfloat(v45), asfloat(v40))); // 0052e0
                        v34 = asuint(fmad(asfloat(s19), asfloat(v46), asfloat(v34))); // 0052e4
                    }
                    v37 = asuint(vmax(asfloat(0x38d1b717u), fneg(asfloat(s70)))); // 0052f0
                    v38 = asuint(vmax(asfloat(v42), asfloat(v41))); // 0052fc
                    v39 = asuint(vmax(asfloat(v40), asfloat(v39))); // 005300
                    v32 = asuint(vmax(asfloat(v34), asfloat(v32))); // 005304
                    v31 = asuint(fsub(asfloat(s31), asfloat(v31))); // 005308
                    v37 = asuint(rcp_(asfloat(v37))); // 00530c
                    v34 = asuint(fadd(asfloat(v39), asfloat(v38))); // 005310
                    v32 = asuint(fadd(asfloat(v34), asfloat(v32))); // 005314
                    v31 = asuint(mul_legacy(asfloat(v31), asfloat(v37))); // 005318
                    v32 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v32))); // 00531c
                    { uint2 w = cbv_off(cb_1_e0, 0x0000004cu); s16 = view_dword(w, 0u); } // 005328
                    v31 = asuint(vmax(0.0f, asfloat(v31))); // 005330
                    v31 = asuint(mul_legacy(asfloat(v32), asfloat(v31))); // 005334
                    v31 = asuint(mul_legacy(asfloat(s16), asfloat(v31))); // 00533c
                    v31 = asuint(exp2_(asfloat(v31))); // 005340
                    v31 = asuint(fsub(1.0f, asfloat(v31))); // 005344
                    v28 = asuint(vmax(asfloat(v28), asfloat(v31))); // 005348
                }
                ex = m14; // 00534c
                v31 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(v30))); // 005358
                v32 = asuint(mul_legacy(0.5f, asfloat(v35))); // 005360
                v34 = asuint(fadd(asfloat(v30), asfloat(v30))); // 005364
                v38 = asuint(mul_legacy(asfloat(0xbe000000u), asfloat(v35))); // 005368
                v39 = asuint(mul_legacy(0.5f, asfloat(v30))); // 005370
                v31 = asuint(fmad(asfloat(s51), asfloat(v31), asfloat(v26))); // 005374
                v32 = asuint(fmad(asfloat(s51), asfloat(v32), asfloat(v26))); // 00537c
                v34 = asuint(fmad(asfloat(s50), asfloat(v34), asfloat(v25))); // 005384
                v37 = asuint(fmad(asfloat(s50), fneg(asfloat(v35)), asfloat(v25))); // 00538c
                s42 = 0x18500000u; // 005394
                s41 = 0x00c00000u; // 00539c
                s40 = 0x00003092u; // 0053a4
                s43 = 0x00000000u; // 0053a8
                v39 = asuint(fmad(asfloat(s50), asfloat(v39), asfloat(v25))); // 0053ac
                v38 = asuint(fmad(asfloat(s51), asfloat(v38), asfloat(v26))); // 0053b4
                s63 = 0x00000000u; // 0053c4
                s62 = 0x14000000u; // 0053c8
                s61 = 0x00c00000u; // 0053cc
                v37 = asuint(tex(s_0_5c0).SampleCmpLevelZero(samp_2, float2(asfloat(v37), asfloat(v31)), asfloat(v27))); // 0053d8
                v32 = asuint(tex(s_0_5c0).SampleCmpLevelZero(samp_2, float2(asfloat(v34), asfloat(v32)), asfloat(v27))); // 0053e4
                v34 = asuint(tex(s_0_5c0).SampleCmpLevelZero(samp_2, float2(asfloat(v39), asfloat(v38)), asfloat(v27))); // 0053f0
                s60 = 0x00000092u; // 0053fc
                m16 = (vcc != true); // 005404
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v25), asfloat(v26)), 0.0f); v31 = asuint(t.x); } // 005408
                v32 = asuint(fadd(asfloat(v32), asfloat(v37))); // 005418
                v37 = 0x00000000u; // 00541c
                v34 = asuint(fadd(asfloat(v32), asfloat(v34))); // 005424
                v32 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v34))); // 005428
                m14 = (asfloat(0x38d1b717u) <= asfloat(v32)); // 005430
                m14 = or(m16, m14); // 00543c
                m70 = true; ex = m14; // 005440
                if (ex) { // 005444
                    v29 = select(m8, s53, v29); // 005448
                    v41 = v26; // 005450
                    v49 = v25; // 005454
                    v50 = v26; // 005458
                    v45 = v25; // 00545c
                    v29 = select(m10, s54, v29); // 005460
                    v46 = v26; // 005468
                    v47 = v25; // 00546c
                    v51 = v25; // 005470
                    v28 = asuint(saturate(vmax(asfloat(v28), asfloat(v28)))); // 005474
                    v29 = select(m12, s55, v29); // 00547c
                    v34 = asuint(mul_legacy(asfloat(0x39aaaaabu), asfloat(v34))); // 005484
                    v30 = asuint(mul_legacy(asfloat(v29), asfloat(v30))); // 00548c
                    v35 = asuint(mul_legacy(asfloat(v29), asfloat(v35))); // 005490
                    v36 = asuint(mul_legacy(asfloat(v36), asfloat(v29))); // 005494
                    v29 = asuint(rcp_(asfloat(v29))); // 005498
                    v34 = select(vcc, 0x3a800000u, v34); // 00549c
                    v39 = asuint(mul_legacy(asfloat(v30), asfloat(v54))); // 0054a8
                    v37 = asuint(mul_legacy(asfloat(v35), asfloat(v54))); // 0054ac
                    v35 = asuint(mul_legacy(asfloat(s50), asfloat(v35))); // 0054b0
                    v30 = asuint(mul_legacy(asfloat(s50), asfloat(v30))); // 0054b4
                    v40 = asuint(mul_legacy(asfloat(0x3f5db3d7u), asfloat(v39))); // 0054c0
                    v38 = asuint(mul_legacy(asfloat(0x3e31d0a7u), asfloat(v37))); // 0054c8
                    v48 = asuint(mul_legacy(asfloat(0x3f5db3d7u), asfloat(v35))); // 0054d0
                    v42 = asuint(mul_legacy(asfloat(0x3f7c1c5eu), asfloat(v35))); // 0054d8
                    v44 = asuint(mul_legacy(asfloat(0x3f708fafu), asfloat(v30))); // 0054e0
                    v40 = asuint(fmad(asfloat(0x3f000001u), asfloat(v37), fneg(asfloat(v40)))); // 0054e8
                    v38 = asuint(fmad(asfloat(0x3f7c1c5eu), asfloat(v39), fneg(asfloat(v38)))); // 0054f4
                    v48 = asuint(fmad(asfloat(0xbf000001u), asfloat(v30), fneg(asfloat(v48)))); // 005500
                    v43 = v42; // 00550c
                    v44 = asuint(fmad(asfloat(0x3eaf1d56u), asfloat(v35), asfloat(v44))); // 005510
                    v41 = asuint(fmad(asfloat(0x3d540329u), asfloat(v40), asfloat(v41))); // 005518
                    v40 = v25; // 005520
                    v42 = asuint(fmad(asfloat(0xbe31d0b9u), asfloat(v30), fneg(asfloat(v42)))); // 005524
                    v43 = asuint(fmad(asfloat(0x3e31d0a7u), asfloat(v30), asfloat(v43))); // 005530
                    v45 = asuint(fmad(asfloat(0x3e89b4c0u), asfloat(v44), asfloat(v45))); // 005538
                    v44 = asuint(mul_legacy(asfloat(0x3f708fafu), asfloat(v37))); // 005540
                    v40 = asuint(fmad(asfloat(0x3d540329u), asfloat(v48), asfloat(v40))); // 005548
                    v48 = asuint(mul_legacy(asfloat(0x3eaf1d41u), asfloat(v35))); // 005550
                    v44 = asuint(fmad(asfloat(0x3eaf1d56u), asfloat(v39), fneg(asfloat(v44)))); // 005558
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v40), asfloat(v41)), 0.0f); v40 = asuint(t.x); } // 005568
                    v48 = asuint(fmad(asfloat(0x3f708fb3u), asfloat(v30), fneg(asfloat(v48)))); // 005574
                    v46 = asuint(fmad(asfloat(0x3e89b4c0u), asfloat(v44), asfloat(v46))); // 005580
                    v49 = asuint(fmad(asfloat(0x3daf9978u), asfloat(v48), asfloat(v49))); // 005588
                    v48 = asuint(mul_legacy(asfloat(0x3eaf1d41u), asfloat(v39))); // 005590
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v45), asfloat(v46)), 0.0f); v44 = asuint(t.x); } // 005598
                    v45 = asuint(mul_legacy(asfloat(0x3f441b7eu), asfloat(v37))); // 0055a4
                    v46 = v26; // 0055ac
                    v48 = asuint(fmad(asfloat(0xbf708fb3u), asfloat(v37), fneg(asfloat(v48)))); // 0055b0
                    v45 = asuint(fmad(asfloat(0x3f248dbau), asfloat(v39), asfloat(v45))); // 0055bc
                    v50 = asuint(fmad(asfloat(0x3daf9978u), asfloat(v48), asfloat(v50))); // 0055c4
                    v46 = asuint(fmad(asfloat(0x3d000000u), asfloat(v45), asfloat(v46))); // 0055cc
                    v45 = asuint(mul_legacy(asfloat(0x3f441b7eu), asfloat(v30))); // 0055d4
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v49), asfloat(v50)), 0.0f); v48 = asuint(t.x); } // 0055dc
                    v50 = v25; // 0055e8
                    v49 = v27; // 0055ec
                    v45 = asuint(fmad(asfloat(0x3f248dbau), asfloat(v35), fneg(asfloat(v45)))); // 0055f0
                    v50 = asuint(fmad(asfloat(0x3e000000u), asfloat(v43), asfloat(v50))); // 0055fc
                    v43 = v26; // 005604
                    v49 = asuint(fmad(asfloat(0xbe000000u), asfloat(v36), asfloat(v49))); // 005608
                    v47 = asuint(fmad(asfloat(0x3d000000u), asfloat(v45), asfloat(v47))); // 005610
                    v43 = asuint(fmad(asfloat(0x3e000000u), asfloat(v38), asfloat(v43))); // 005618
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v47), asfloat(v46)), 0.0f); v45 = asuint(t.x); } // 005620
                    v46 = v27; // 00562c
                    v47 = v27; // 005630
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v50), asfloat(v43)), 0.0f); v38 = asuint(t.x); } // 005634
                    v50 = v26; // 005640
                    v46 = asuint(fmad(asfloat(0xbd000000u), asfloat(v36), asfloat(v46))); // 005644
                    v47 = asuint(fmad(asfloat(0xbd540329u), asfloat(v36), asfloat(v47))); // 00564c
                    m16 = (asfloat(v47) > asfloat(v40)); // 005658
                    v47 = v27; // 005660
                    v41 = select(m16, 0x3f72bfcdu, 0x00000000u); // 005664
                    v47 = asuint(fmad(asfloat(0xbdaf9978u), asfloat(v36), asfloat(v47))); // 005670
                    m18 = (asfloat(v47) > asfloat(v48)); // 00567c
                    v47 = select(m18, 0x3f6a0cd1u, 0x00000000u); // 005684
                    m14 = (asfloat(v46) > asfloat(v45)); // 005694
                    m20 = (asfloat(v49) > asfloat(v38)); // 0056a0
                    v49 = v37; // 0056a8
                    v46 = select(m14, 0x3f780000u, 0x00000000u); // 0056ac
                    v43 = select(m20, 0x3f600000u, 0x00000000u); // 0056b8
                    v49 = asuint(fmad(asfloat(0xb4b5563du), asfloat(v39), asfloat(v49))); // 0056c4
                    v45 = asuint(mul_legacy(asfloat(v46), asfloat(v45))); // 0056cc
                    v46 = asuint(fadd(asfloat(v41), asfloat(v46))); // 0056d0
                    v50 = asuint(fmad(asfloat(0x3e2cf4b2u), asfloat(v49), asfloat(v50))); // 0056d4
                    v49 = asuint(fmad(asfloat(0xb4b5563du), asfloat(v35), fneg(asfloat(v30)))); // 0056dc
                    v45 = asuint(fmad(asfloat(v41), asfloat(v40), asfloat(v45))); // 0056e8
                    v46 = asuint(fadd(asfloat(v46), asfloat(v47))); // 0056ec
                    v41 = v27; // 0056f0
                    v51 = asuint(fmad(asfloat(0x3e2cf4b2u), asfloat(v49), asfloat(v51))); // 0056f4
                    v45 = asuint(fmad(asfloat(v47), asfloat(v48), asfloat(v45))); // 0056fc
                    v46 = asuint(fadd(asfloat(v46), asfloat(v43))); // 005700
                    v47 = v26; // 005704
                    v41 = asuint(fmad(asfloat(0xbe5e3573u), asfloat(v36), asfloat(v41))); // 005708
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v51), asfloat(v50)), 0.0f); v49 = asuint(t.x); } // 005710
                    v45 = asuint(fmad(asfloat(v43), asfloat(v38), asfloat(v45))); // 00571c
                    v38 = v27; // 005720
                    v43 = asuint(mul_legacy(asfloat(0x3f7c1c5cu), asfloat(v35))); // 005724
                    v48 = v26; // 00572c
                    v50 = v25; // 005730
                    v38 = asuint(fmad(asfloat(0xbe2cf4b2u), asfloat(v36), asfloat(v38))); // 005734
                    v43 = asuint(fmad(asfloat(0x3e31d0d3u), asfloat(v30), fneg(asfloat(v43)))); // 00573c
                    m22 = (asfloat(v38) > asfloat(v49)); // 00574c
                    v38 = select(m22, 0x3f54c2d4u, 0x00000000u); // 005754
                    v40 = asuint(fadd(asfloat(v46), asfloat(v38))); // 005760
                    v46 = v25; // 005764
                    v45 = asuint(fmad(asfloat(v38), asfloat(v49), asfloat(v45))); // 005768
                    v49 = v26; // 00576c
                    v38 = v27; // 005770
                    v46 = asuint(fmad(asfloat(0x3e5e3573u), asfloat(v43), asfloat(v46))); // 005774
                    v43 = asuint(mul_legacy(asfloat(0x3f7c1c5cu), asfloat(v39))); // 00577c
                    v38 = asuint(fmad(asfloat(0xbea62559u), asfloat(v36), asfloat(v38))); // 005784
                    v43 = asuint(fmad(asfloat(0xbe31d0d3u), asfloat(v37), fneg(asfloat(v43)))); // 00578c
                    v47 = asuint(fmad(asfloat(0x3e5e3573u), asfloat(v43), asfloat(v47))); // 005798
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v46), asfloat(v47)), 0.0f); v43 = asuint(t.x); } // 0057a0
                    v46 = v27; // 0057ac
                    v47 = asuint(mul_legacy(asfloat(0x3f000004u), asfloat(v37))); // 0057b0
                    v46 = asuint(fmad(asfloat(0xbe89b4c0u), asfloat(v36), asfloat(v46))); // 0057b8
                    v47 = asuint(fmad(asfloat(0x3f5db3d5u), asfloat(v39), asfloat(v47))); // 0057c0
                    m26 = (asfloat(v46) > asfloat(v44)); // 0057c8
                    v48 = asuint(fmad(asfloat(0x3ea62559u), asfloat(v47), asfloat(v48))); // 0057d0
                    v47 = asuint(mul_legacy(asfloat(0x3f000004u), asfloat(v30))); // 0057d8
                    v46 = select(m26, 0x3f3b25a0u, 0x00000000u); // 0057e0
                    v47 = asuint(fmad(asfloat(0x3f5db3d5u), asfloat(v35), fneg(asfloat(v47)))); // 0057ec
                    v50 = asuint(fmad(asfloat(0x3ea62559u), asfloat(v47), asfloat(v50))); // 0057f8
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v50), asfloat(v48)), 0.0f); v47 = asuint(t.x); } // 005800
                    v48 = v25; // 00580c
                    v50 = v26; // 005810
                    m24 = (asfloat(v41) > asfloat(v43)); // 005818
                    v41 = select(m24, 0x3f4872a3u, 0x00000000u); // 005820
                    v45 = asuint(fmad(asfloat(v41), asfloat(v43), asfloat(v45))); // 00582c
                    v43 = asuint(mul_legacy(asfloat(0x3f248db9u), asfloat(v35))); // 005830
                    v40 = asuint(fadd(asfloat(v40), asfloat(v41))); // 005838
                    v41 = v27; // 00583c
                    v45 = asuint(fmad(asfloat(v46), asfloat(v44), asfloat(v45))); // 005840
                    v43 = asuint(fmad(asfloat(0xbf441b7eu), asfloat(v30), fneg(asfloat(v43)))); // 005844
                    v44 = v25; // 005850
                    v40 = asuint(fadd(asfloat(v40), asfloat(v46))); // 005854
                    v46 = v26; // 005858
                    v41 = asuint(fmad(asfloat(0xbec44fdau), asfloat(v36), asfloat(v41))); // 00585c
                    v44 = asuint(fmad(asfloat(0x3ec44fdau), asfloat(v43), asfloat(v44))); // 005864
                    v43 = asuint(mul_legacy(asfloat(0x3f248db9u), asfloat(v39))); // 00586c
                    v43 = asuint(fmad(asfloat(0x3f441b7eu), asfloat(v37), fneg(asfloat(v43)))); // 005874
                    m28 = (asfloat(v38) > asfloat(v47)); // 005884
                    v46 = asuint(fmad(asfloat(0x3ec44fdau), asfloat(v43), asfloat(v46))); // 00588c
                    v38 = select(m28, 0x3f2ced54u, 0x00000000u); // 005894
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v44), asfloat(v46)), 0.0f); v43 = asuint(t.x); } // 0058a0
                    v46 = asuint(mul_legacy(asfloat(0x3f248da8u), asfloat(v35))); // 0058ac
                    v44 = v27; // 0058b4
                    v45 = asuint(fmad(asfloat(v38), asfloat(v47), asfloat(v45))); // 0058b8
                    v40 = asuint(fadd(asfloat(v40), asfloat(v38))); // 0058bc
                    v47 = v26; // 0058c0
                    v46 = asuint(fmad(asfloat(0x3f441b8du), asfloat(v30), fneg(asfloat(v46)))); // 0058c4
                    v44 = asuint(fmad(asfloat(0xbee41c45u), asfloat(v36), asfloat(v44))); // 0058d0
                    v38 = v27; // 0058d8
                    v48 = asuint(fmad(asfloat(0x3ee41c45u), asfloat(v46), asfloat(v48))); // 0058dc
                    v46 = asuint(mul_legacy(asfloat(0x3f248da8u), asfloat(v39))); // 0058e4
                    v38 = asuint(fmad(asfloat(0xbf02bb17u), asfloat(v36), asfloat(v38))); // 0058ec
                    v46 = asuint(fmad(asfloat(0xbf441b8du), asfloat(v37), fneg(asfloat(v46)))); // 0058f4
                    v49 = asuint(fmad(asfloat(0x3ee41c45u), asfloat(v46), asfloat(v49))); // 005900
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v49)), 0.0f); v46 = asuint(t.x); } // 005908
                    v48 = asuint(mul_legacy(asfloat(0x3f00000cu), asfloat(v30))); // 005914
                    v49 = v25; // 00591c
                    v48 = asuint(fmad(asfloat(0x3f5db3d1u), asfloat(v35), asfloat(v48))); // 005920
                    v49 = asuint(fmad(asfloat(0x3f02bb17u), asfloat(v48), asfloat(v49))); // 005928
                    v48 = asuint(mul_legacy(asfloat(0x3f00000cu), asfloat(v37))); // 005930
                    v48 = asuint(fmad(asfloat(0x3f5db3d1u), asfloat(v39), fneg(asfloat(v48)))); // 005938
                    v50 = asuint(fmad(asfloat(0x3f02bb17u), asfloat(v48), asfloat(v50))); // 005944
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v49), asfloat(v50)), 0.0f); v48 = asuint(t.x); } // 00594c
                    v49 = v26; // 005958
                    v50 = v26; // 00595c
                    m30 = (asfloat(v41) > asfloat(v43)); // 005964
                    v41 = select(m30, 0x3f1dd813u, 0x00000000u); // 00596c
                    v45 = asuint(fmad(asfloat(v41), asfloat(v43), asfloat(v45))); // 005978
                    v40 = asuint(fadd(asfloat(v40), asfloat(v41))); // 00597c
                    v41 = asuint(mul_legacy(asfloat(0x3f708fb6u), asfloat(v37))); // 005980
                    v43 = v26; // 005988
                    v41 = asuint(fmad(asfloat(0x3eaf1d2cu), asfloat(v39), asfloat(v41))); // 00598c
                    v43 = asuint(fmad(asfloat(0x3f1425edu), asfloat(v41), asfloat(v43))); // 005994
                    v41 = asuint(mul_legacy(asfloat(0x3f708fb6u), asfloat(v30))); // 00599c
                    m32 = (asfloat(v44) > asfloat(v46)); // 0059a8
                    v41 = asuint(fmad(asfloat(0x3eaf1d2cu), asfloat(v35), fneg(asfloat(v41)))); // 0059b0
                    v44 = select(m32, 0x3f0df1deu, 0x00000000u); // 0059bc
                    v45 = asuint(fmad(asfloat(v44), asfloat(v46), asfloat(v45))); // 0059c8
                    v46 = asuint(mul_legacy(asfloat(0x3f7c1c5eu), asfloat(v39))); // 0059cc
                    v40 = asuint(fadd(asfloat(v40), asfloat(v44))); // 0059d4
                    v44 = v25; // 0059d8
                    v46 = asuint(fmad(asfloat(0x3e31d0b9u), asfloat(v37), fneg(asfloat(v46)))); // 0059dc
                    v44 = asuint(fmad(asfloat(0x3f1425edu), asfloat(v41), asfloat(v44))); // 0059e8
                    v47 = asuint(fmad(asfloat(0x3f2646e1u), asfloat(v46), asfloat(v47))); // 0059f0
                    v46 = v25; // 0059f8
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v44), asfloat(v43)), 0.0f); v41 = asuint(t.x); } // 0059fc
                    v43 = v27; // 005a08
                    v44 = v27; // 005a0c
                    v46 = asuint(fmad(asfloat(0x3f2646e1u), asfloat(v42), asfloat(v46))); // 005a10
                    m34 = (asfloat(v38) > asfloat(v48)); // 005a1c
                    v43 = asuint(fmad(asfloat(0xbf1425edu), asfloat(v36), asfloat(v43))); // 005a24
                    v44 = asuint(fmad(asfloat(0xbf2646e1u), asfloat(v36), asfloat(v44))); // 005a2c
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v46), asfloat(v47)), 0.0f); v42 = asuint(t.x); } // 005a34
                    v38 = select(m34, 0x3efa89d2u, 0x00000000u); // 005a40
                    v46 = v30; // 005a4c
                    v47 = v25; // 005a50
                    v45 = asuint(fmad(asfloat(v38), asfloat(v48), asfloat(v45))); // 005a54
                    v40 = asuint(fadd(asfloat(v40), asfloat(v38))); // 005a58
                    v46 = asuint(fmad(asfloat(0x33800addu), asfloat(v35), asfloat(v46))); // 005a5c
                    v48 = v26; // 005a64
                    v38 = v27; // 005a68
                    v47 = asuint(fmad(asfloat(0x3f391712u), asfloat(v46), asfloat(v47))); // 005a6c
                    v46 = asuint(fmad(asfloat(0x33800addu), asfloat(v39), fneg(asfloat(v37)))); // 005a74
                    v38 = asuint(fmad(asfloat(0xbf391712u), asfloat(v36), asfloat(v38))); // 005a80
                    v49 = asuint(fmad(asfloat(0x3f391712u), asfloat(v46), asfloat(v49))); // 005a88
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v47), asfloat(v49)), 0.0f); v46 = asuint(t.x); } // 005a90
                    v47 = v25; // 005a9c
                    v49 = v25; // 005aa0
                    m36 = (asfloat(v43) > asfloat(v41)); // 005aa8
                    v43 = select(m36, 0x3ed7b426u, 0x00000000u); // 005ab0
                    m38 = (asfloat(v44) > asfloat(v42)); // 005ac0
                    v45 = asuint(fmad(asfloat(v43), asfloat(v41), asfloat(v45))); // 005ac8
                    v40 = asuint(fadd(asfloat(v40), asfloat(v43))); // 005acc
                    v41 = asuint(mul_legacy(asfloat(0x3e31d13fu), asfloat(v37))); // 005ad0
                    v43 = v25; // 005ad8
                    v44 = select(m38, 0x3eb3723eu, 0x00000000u); // 005adc
                    v41 = asuint(fmad(asfloat(0x3f7c1c58u), asfloat(v39), asfloat(v41))); // 005ae8
                    v45 = asuint(fmad(asfloat(v44), asfloat(v42), asfloat(v45))); // 005af0
                    v40 = asuint(fadd(asfloat(v40), asfloat(v44))); // 005af4
                    v44 = asuint(mul_legacy(asfloat(0x3eaf1d30u), asfloat(v35))); // 005af8
                    v42 = v26; // 005b00
                    v44 = asuint(fmad(asfloat(0xbf708fb6u), asfloat(v30), fneg(asfloat(v44)))); // 005b04
                    v42 = asuint(fmad(asfloat(0x3f4c9054u), asfloat(v41), asfloat(v42))); // 005b10
                    v41 = asuint(mul_legacy(asfloat(0x3e31d13fu), asfloat(v30))); // 005b18
                    v47 = asuint(fmad(asfloat(0x3f60ad1eu), asfloat(v44), asfloat(v47))); // 005b20
                    v44 = asuint(mul_legacy(asfloat(0x3eaf1d30u), asfloat(v39))); // 005b28
                    v41 = asuint(fmad(asfloat(0x3f7c1c58u), asfloat(v35), fneg(asfloat(v41)))); // 005b30
                    m40 = (asfloat(v38) > asfloat(v46)); // 005b40
                    v44 = asuint(fmad(asfloat(0x3f708fb6u), asfloat(v37), fneg(asfloat(v44)))); // 005b48
                    v43 = asuint(fmad(asfloat(0x3f4c9054u), asfloat(v41), asfloat(v43))); // 005b54
                    v38 = select(m40, 0x3e8dd1dcu, 0x00000000u); // 005b5c
                    v48 = asuint(fmad(asfloat(0x3f60ad1eu), asfloat(v44), asfloat(v48))); // 005b68
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v43), asfloat(v42)), 0.0f); v41 = asuint(t.x); } // 005b70
                    v42 = v27; // 005b7c
                    v43 = v27; // 005b80
                    v40 = asuint(fadd(asfloat(v40), asfloat(v38))); // 005b84
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v47), asfloat(v48)), 0.0f); v44 = asuint(t.x); } // 005b88
                    v48 = asuint(mul_legacy(asfloat(0x3f5db3d0u), asfloat(v35))); // 005b94
                    v42 = asuint(fmad(asfloat(0xbf4c9054u), asfloat(v36), asfloat(v42))); // 005b9c
                    v47 = v27; // 005ba4
                    v43 = asuint(fmad(asfloat(0xbf60ad1eu), asfloat(v36), asfloat(v43))); // 005ba8
                    v45 = asuint(fmad(asfloat(v38), asfloat(v46), asfloat(v45))); // 005bb0
                    v48 = asuint(fmad(asfloat(0x3f00000du), asfloat(v30), fneg(asfloat(v48)))); // 005bb4
                    v30 = asuint(mul_legacy(asfloat(0x3f441b77u), asfloat(v30))); // 005bc0
                    v47 = asuint(fmad(asfloat(0xbf756862u), asfloat(v36), asfloat(v47))); // 005bc8
                    v49 = asuint(fmad(asfloat(0x3f756862u), asfloat(v48), asfloat(v49))); // 005bd0
                    v48 = asuint(mul_legacy(asfloat(0x3f5db3d0u), asfloat(v39))); // 005bd8
                    v30 = asuint(fmad(asfloat(0x3f248dc2u), asfloat(v35), asfloat(v30))); // 005be0
                    v35 = v25; // 005be8
                    v48 = asuint(fmad(asfloat(0xbf00000du), asfloat(v37), fneg(asfloat(v48)))); // 005bec
                    v35 = asuint(fmad(asfloat(0x3f855ec6u), asfloat(v30), asfloat(v35))); // 005bf8
                    v30 = asuint(mul_legacy(asfloat(0x3f441b77u), asfloat(v37))); // 005c00
                    v37 = v26; // 005c08
                    v50 = asuint(fmad(asfloat(0x3f756862u), asfloat(v48), asfloat(v50))); // 005c0c
                    v30 = asuint(fmad(asfloat(0x3f248dc2u), asfloat(v39), fneg(asfloat(v30)))); // 005c14
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v49), asfloat(v50)), 0.0f); v48 = asuint(t.x); } // 005c20
                    v37 = asuint(fmad(asfloat(0x3f855ec6u), asfloat(v30), asfloat(v37))); // 005c2c
                    { float4 t = tex(s_0_5c0).SampleLevel(samp_3, float2(asfloat(v35), asfloat(v37)), 0.0f); v30 = asuint(t.x); } // 005c34
                    v35 = v27; // 005c4c
                    v35 = asuint(fmad(asfloat(0xbf855ec6u), asfloat(v36), asfloat(v35))); // 005c50
                    { uint2 w = cbv_off(cb_1_e0, 0x00000050u); uint2 q0 = view_dword2(w, 0u); s50=q0.x; s51=q0.y; } // 005c5c
                    { uint2 w = cbv_off(cb_1_e0, 0x00000070u); uint4 q0 = view_dword4(w, 0u); s52=q0.x; s53=q0.y; s54=q0.z; s55=q0.w; } // 005c64
                    v28 = asuint(fmad(asfloat(s51), asfloat(v28), asfloat(s50))); // 005c70
                    m42 = (asfloat(v42) > asfloat(v41)); // 005c7c
                    m44 = (asfloat(v43) > asfloat(v44)); // 005c88
                    v42 = select(m42, 0x3e4dbeb0u, 0x00000000u); // 005c90
                    v43 = select(m44, 0x3dfa9710u, 0x00000000u); // 005c9c
                    v40 = asuint(fadd(asfloat(v40), asfloat(v42))); // 005ca8
                    v45 = asuint(fmad(asfloat(v42), asfloat(v41), asfloat(v45))); // 005cac
                    v40 = asuint(fadd(asfloat(v40), asfloat(v43))); // 005cb0
                    v45 = asuint(fmad(asfloat(v43), asfloat(v44), asfloat(v45))); // 005cb4
                    m46 = (asfloat(v47) > asfloat(v48)); // 005cbc
                    v47 = select(m46, 0x3d2979e0u, 0x00000000u); // 005cc4
                    m48 = (asfloat(v35) > asfloat(v30)); // 005cd4
                    v40 = asuint(fadd(asfloat(v40), asfloat(v47))); // 005cdc
                    v45 = asuint(fmad(asfloat(v47), asfloat(v48), asfloat(v45))); // 005ce0
                    v35 = select(m48, 0xbd2bd8c0u, 0x00000000u); // 005ce4
                    v36 = asuint(fadd(asfloat(v40), asfloat(v35))); // 005cf0
                    v45 = asuint(fmad(asfloat(v35), asfloat(v30), asfloat(v45))); // 005cf4
                    v35 = s52; // 005cf8
                    v37 = asuint(vmax(asfloat(0x3727c5acu), asfloat(v36))); // 005cfc
                    v35 = select(m8, s53, v35); // 005d04
                    m8 = or(0.0f < asfloat(v36), 0.0f > asfloat(v36)); // 005d0c
                    v37 = asuint(rcp_(asfloat(v37))); // 005d14
                    v35 = select(m10, s54, v35); // 005d18
                    v35 = select(m12, s55, v35); // 005d20
                    v30 = asuint(fmad(asfloat(v37), fneg(asfloat(v45)), asfloat(v27))); // 005d28
                    v28 = asuint(mul_legacy(asfloat(v28), asfloat(v35))); // 005d30
                    v28 = asuint(mul_legacy(asfloat(v28), asfloat(v30))); // 005d34
                    v28 = select(m8, v28, 0x00000000u); // 005d38
                    v30 = asuint(mul_legacy(asfloat(0x3b23d70au), asfloat(v28))); // 005d40
                    m8 = (asfloat(0x42c80000u) <= asfloat(v28)); // 005d48
                    v28 = asuint(saturate(mul_legacy(asfloat(v28), asfloat(v29)))); // 005d54
                    v30 = select(m8, v30, 0x00000000u); // 005d5c
                    v28 = asuint(vmax(asfloat(0x3d000000u), asfloat(v28))); // 005d64
                    v28 = asuint(mul_legacy(asfloat(v28), asfloat(v28))); // 005d6c
                    v29 = asuint(vmin(asfloat(0x3a800000u), asfloat(v28))); // 005d70
                    v29 = asuint(saturate(fadd(asfloat(0xba800000u), asfloat(v29)))); // 005d78
                    v29 = select(m14, 0x00000000u, v29); // 005d84
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005d8c
                    v34 = asuint(vmin(asfloat(0x3b2f953cu), asfloat(v28))); // 005d90
                    v34 = asuint(saturate(fadd(asfloat(0xba800000u), asfloat(v34)))); // 005d98
                    v34 = select(m16, 0x00000000u, v34); // 005da4
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005dac
                    v34 = asuint(vmin(asfloat(0x3bf0e65cu), asfloat(v28))); // 005db0
                    v34 = asuint(saturate(fadd(asfloat(0xbb2f953cu), asfloat(v34)))); // 005db8
                    v34 = select(m18, 0x00000000u, v34); // 005dc4
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005dcc
                    v34 = asuint(vmin(asfloat(0x3c800000u), asfloat(v28))); // 005dd0
                    v34 = asuint(saturate(fadd(asfloat(0xbbf0e65cu), asfloat(v34)))); // 005dd8
                    v34 = select(m20, 0x00000000u, v34); // 005de4
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005dec
                    v34 = asuint(vmin(asfloat(0x3ce9b372u), asfloat(v28))); // 005df0
                    v34 = asuint(saturate(fadd(asfloat(0xbc800000u), asfloat(v34)))); // 005df8
                    v34 = select(m22, 0x00000000u, v34); // 005e04
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005e0c
                    v34 = asuint(vmin(asfloat(0x3d40e0bfu), asfloat(v28))); // 005e10
                    v34 = asuint(saturate(fadd(asfloat(0xbce9b372u), asfloat(v34)))); // 005e18
                    v34 = select(m24, 0x00000000u, v34); // 005e24
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005e2c
                    v34 = asuint(vmin(asfloat(0x3d9425eau), asfloat(v28))); // 005e30
                    v34 = asuint(saturate(fadd(asfloat(0xbd40e0bfu), asfloat(v34)))); // 005e38
                    v34 = select(m26, 0x00000000u, v34); // 005e44
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005e4c
                    v34 = asuint(vmin(asfloat(0x3dd7a8eau), asfloat(v28))); // 005e50
                    v34 = asuint(saturate(fadd(asfloat(0xbd9425eau), asfloat(v34)))); // 005e58
                    v34 = select(m28, 0x00000000u, v34); // 005e64
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005e6c
                    v34 = asuint(vmin(asfloat(0x3e168a5fu), asfloat(v28))); // 005e70
                    v34 = asuint(saturate(fadd(asfloat(0xbdd7a8eau), asfloat(v34)))); // 005e78
                    v34 = select(m30, 0x00000000u, v34); // 005e84
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005e8c
                    v34 = asuint(vmin(asfloat(0x3e4b425eu), asfloat(v28))); // 005e90
                    v34 = asuint(saturate(fadd(asfloat(0xbe168a5fu), asfloat(v34)))); // 005e98
                    v34 = select(m32, 0x00000000u, v34); // 005ea4
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005eac
                    v34 = asuint(vmin(asfloat(0x3e858518u), asfloat(v28))); // 005eb0
                    v34 = asuint(saturate(fadd(asfloat(0xbe4b425eu), asfloat(v34)))); // 005eb8
                    v34 = select(m34, 0x00000000u, v34); // 005ec4
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005ecc
                    v34 = asuint(vmin(asfloat(0x3eab77bfu), asfloat(v28))); // 005ed0
                    v34 = asuint(saturate(fadd(asfloat(0xbe858518u), asfloat(v34)))); // 005ed8
                    v34 = select(m36, 0x00000000u, v34); // 005ee4
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005eec
                    v34 = asuint(vmin(asfloat(0x3ed7ffffu), asfloat(v28))); // 005ef0
                    v34 = asuint(saturate(fadd(asfloat(0xbeab77bfu), asfloat(v34)))); // 005ef8
                    v34 = select(m38, 0x00000000u, v34); // 005f04
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005f0c
                    v34 = asuint(vmin(asfloat(0x3f05d25au), asfloat(v28))); // 005f10
                    v34 = asuint(saturate(fadd(asfloat(0xbed7ffffu), asfloat(v34)))); // 005f18
                    v34 = select(m40, 0x00000000u, v34); // 005f24
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005f2c
                    v34 = asuint(vmin(asfloat(0x3f237657u), asfloat(v28))); // 005f30
                    v34 = asuint(saturate(fadd(asfloat(0xbf05d25au), asfloat(v34)))); // 005f38
                    v34 = select(m42, 0x00000000u, v34); // 005f44
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005f4c
                    v34 = asuint(vmin(asfloat(0x3f452f6au), asfloat(v28))); // 005f50
                    v34 = asuint(saturate(fadd(asfloat(0xbf237657u), asfloat(v34)))); // 005f58
                    v34 = select(m44, 0x00000000u, v34); // 005f64
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005f6c
                    v34 = asuint(vmin(asfloat(0x3f6b40f6u), asfloat(v28))); // 005f70
                    v34 = asuint(saturate(fadd(asfloat(0xbf452f6au), asfloat(v34)))); // 005f78
                    v34 = select(m46, 0x00000000u, v34); // 005f84
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005f8c
                    v34 = asuint(vmin(asfloat(0x3f8af73au), asfloat(v28))); // 005f90
                    v28 = asuint(rcp_(asfloat(v28))); // 005f98
                    v34 = asuint(saturate(fadd(asfloat(0xbf6b40f6u), asfloat(v34)))); // 005f9c
                    v34 = select(m48, 0x00000000u, v34); // 005fa8
                    v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 005fb0
                    v28 = asuint(mul_legacy(asfloat(v29), asfloat(v28))); // 005fb4
                    v29 = asuint(mul_legacy(asfloat(v28), asfloat(v32))); // 005fb8
                    v28 = select(vcc, v29, v28); // 005fbc
                    v29 = asuint(fmad(fneg(asfloat(v28)), asfloat(v28), 1.0f)); // 005fc0
                    v37 = asuint(mul_legacy(asfloat(v28), asfloat(v28))); // 005fc8
                    v37 = asuint(fmad(asfloat(v29), asfloat(v30), asfloat(v37))); // 005fcc
                }
                ex = m70; // 005fd0
                v34 = 0x3f800000u; // 005fd4
                m20 = true; // 005fd8
                v35 = v34; // 005fdc
                v36 = v34; // 005fe0
                ex = (asfloat(v31) < asfloat(v27)); // 005fe8
                if (ex) { // 005fec
                    s16 = 0x00000092u; // 005ff8
                    s17 = 0x00c00000u; // 005ffc
                    s18 = 0x14500000u; // 006004
                    s19 = 0x00000000u; // 00600c
                    { float4 t = tex(s_0_3e0).SampleLevel(samp_1, float2(asfloat(v25), asfloat(v26)), 0.0f); v34 = asuint(t.x); v35 = asuint(t.y); v36 = asuint(t.z); } // 006014
                }
                ex = m20; // 006020
                v29 = 0x3f800000u; // 006024
                v25 = 0x00000000u; // 006028
                vcc = m72; // 00602c
                if (vcc) { // 006030
                    v3 = asuint(vmin(vmin(asfloat(v3), asfloat(v4)), asfloat(v5))); // 006034
                    v4 = uint(int(asfloat(s57))); // 00603c
                    v3 = asuint(vmin(1.0f, asfloat(v3))); // 006040
                    s8 = v4; // 006044 (uniform SGPR->int, zero wave op)
                    v4 = asuint(vmin(asfloat(v3), asfloat(v24))); // 006048
                    scc = (s8 == 0x00000003u); // 00604c
                    m8 = select(scc, true, false); // 006050
                    v3 = select(m8, v3, v4); // 006054
                    s8 = 0x41855556u; // 00605c
                    v4 = asuint(saturate(fmad(asfloat(v3), asfloat(s8), asfloat(0xc0e00000u)))); // 006064
                    v29 = asuint(saturate(fmad(asfloat(v3), asfloat(s8), asfloat(0xc0c00000u)))); // 006070
                    v25 = asuint(mul_legacy(asfloat(v4), asfloat(v4))); // 00607c
                }
                v24 = asuint(saturate(fadd(asfloat(v25), asfloat(v37)))); // 006080
                v26 = asuint(saturate(fadd(asfloat(v25), 1.0f))); // 006088
                v3 = asuint(saturate(fadd(asfloat(v25), asfloat(v34)))); // 006094
                v4 = asuint(saturate(fadd(asfloat(v25), asfloat(v35)))); // 00609c
                v5 = asuint(saturate(fadd(asfloat(v25), asfloat(v36)))); // 0060a4
                v32 = asuint(mul_legacy(asfloat(v26), asfloat(v24))); // 0060ac
            }
            ex = m2; m2 = true; // 0060b0
            if (ex) { // 0060b4
                { uint2 w = raw_const(s_1_0, sh_1_0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; } // 0060c4
                v24 = asuint(mul_legacy(asfloat(s9), asfloat(v11))); // 0060d0
                v24 = asuint(fmad(asfloat(s8), asfloat(v10), asfloat(v24))); // 0060d4
                v24 = asuint(fmad(asfloat(s10), asfloat(v9), asfloat(v24))); // 0060d8
                v24 = asuint(saturate(mul_legacy(asfloat(0x40a00000u), asfloat(v24)))); // 0060dc
                v25 = asuint(fmad(-2.0f, asfloat(v24), asfloat(0x40400000u))); // 0060e8
                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v24))); // 0060f0
                v24 = asuint(saturate(fmad(fneg(asfloat(v24)), asfloat(v25), 1.0f))); // 0060f4
                v32 = asuint(mul_legacy(asfloat(v24), asfloat(v32))); // 0060fc
            }
            ex = m2; // 006100
            v8 = asuint(mul_legacy(asfloat(v32), asfloat(v8))); // 006104
            vcc = (asfloat(0x38d1b717u) < asfloat(v32)); // 006108
            m24 = true; // 006110
            v8 = select(vcc, v8, v32); // 006114
            ex = (asfloat(0x38d1b717u) < asfloat(v8)); // 006118
            b_6120 = ex; // 006120
            if (b_6120) {
                v24 = asuint(fsub(1.0f, asfloat(v29))); // 006124
                vcc = !m76; // 006128
                if (vcc) { // 00612c
                    { uint2 w = cbv_off(cb_1_120, 0x00000118u); s2 = view_dword(w, 0u); } // 00613c
                    s2 = s2 & 0x00000002u; scc = (s2 != 0u); // 006150
                    scc = (s2 == 0x00000000u); // 006154
                    if (scc) { // 006158
                        { uint2 w = raw_const(s_0_140, sh_0_140, 0x000005fcu); uint2 q0 = view_dword2(w, 0u); s2=q0.x; s3=q0.y; } // 006168
                        v25 = (s2 + v21); // 006174
                        v26 = (s3 + v20); // 006178
                        m2 = true; // 00617c
                        v25 = asuint(float(v25)); // 006180
                        v26 = asuint(float(v26)); // 006184
                        v25 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v25))); // 006188
                        v26 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v26))); // 006190
                        v27 = asuint(fract_(asfloat(v25))); // 006198
                        vcc = (asfloat(v25) >= fneg(asfloat(v25))); // 00619c
                        v25 = select(vcc, v27, (v27 ^ 0x80000000u)); // 0061a4
                        v27 = asuint(fract_(asfloat(v26))); // 0061ac
                        vcc = (asfloat(v26) >= fneg(asfloat(v26))); // 0061b0
                        v25 = asuint(mul_legacy(asfloat(0x40400000u), asfloat(v25))); // 0061b8
                        v26 = select(vcc, v27, (v27 ^ 0x80000000u)); // 0061c0
                        v25 = asuint(fmad(asfloat(0x41100000u), asfloat(v26), asfloat(v25))); // 0061c8
                        v25 = uint(int(asfloat(v25))); // 0061d0
                        v25 = (s58 + v25); // 0061d4
                        v26 = mul_hi_u32(0x38e38e39u, v25); // 0061d8
                        v26 = (v26 >> (0x00000001u & 31u)); // 0061e4
                        v26 = ((v26 << (0x00000003u & 31u)) + v26); // 0061e8
                        v26 = (v25 - v26); // 0061f0
                        v25 = 0x3f666666u; // 0061f4
                        ex = (0x00000000u != v26); // 0061fc
                        uint _t440 = ((v26 << (0x00000002u & 31u)) + 0x0000001cu); // 006200
                        uint _t441 = (0x0000001cu & _t440); // 006208
                        uint _t442 = bfe_u32(0x18476352u, _t441, 0x00000004u); // 00620c
                        uint _t443 = asuint(float(_t442 & 0xffu)); // 006218
                        uint _t444 = asuint(mul_legacy(asfloat(0x3dcccccdu), asfloat(_t443))); // 00621c
                        v25 = select(ex, _t444, v25);
                        ex = m2; // 006224
                        v26 = asuint(mul_legacy(0.5f, asfloat(v25))); // 006228
                        v27 = asuint(float(v21)); // 00622c
                        v21 = (v21 >> (0x00000001u & 31u)); // 006238
                        v26 = asuint(trunc_(asfloat(v26))); // 00623c
                        v29 = v27; // 006240
                        v31 = v27; // 006244
                        v25 = asuint(fmad(asfloat(v25), 0.5f, fneg(asfloat(v26)))); // 006248
                        v26 = asuint(float(v20)); // 006250
                        v20 = (v20 >> (0x00000001u & 31u)); // 006254
                        v28 = asuint(sin_turns(asfloat(v25))); // 006258
                        v30 = v26; // 00625c
                        v32 = v26; // 006260
                        v25 = asuint(cos_turns(asfloat(v25))); // 006264
                        v31 = asuint(fmad(asfloat(0x3f866666u), asfloat(v28), asfloat(v31))); // 006268
                        v30 = asuint(fmad(asfloat(0x3f866666u), asfloat(v28), asfloat(v30))); // 006270
                        v26 = asuint(fmad(asfloat(0xbf866666u), asfloat(v28), asfloat(v26))); // 006278
                        v32 = asuint(fmad(asfloat(0x3f866666u), asfloat(v25), asfloat(v32))); // 006280
                        v29 = asuint(fmad(asfloat(0xbf866666u), asfloat(v25), asfloat(v29))); // 006288
                        v27 = asuint(fmad(asfloat(0x3f866666u), asfloat(v25), asfloat(v27))); // 006290
                        v28 = uint(asfloat(v30)); // 006298
                        v26 = uint(asfloat(v26)); // 00629c
                        v30 = uint(asfloat(v32)); // 0062a0
                        v25 = uint(asfloat(v29)); // 0062a4
                        v29 = uint(asfloat(v31)); // 0062a8
                        v27 = uint(asfloat(v27)); // 0062ac
                        v28 = (v28 >> (0x00000001u & 31u)); // 0062b0
                        v30 = (v30 >> (0x00000001u & 31u)); // 0062b4
                        v25 = (v25 >> (0x00000001u & 31u)); // 0062b8
                        v29 = (v29 >> (0x00000001u & 31u)); // 0062bc
                        v26 = (v26 >> (0x00000001u & 31u)); // 0062c0
                        v27 = (v27 >> (0x00000001u & 31u)); // 0062c4
                        { float4 t = tex(s_0_6a0).Load(int3(int(v25), int(v28), 0)); v31 = asuint(t.x); } // 0062cc
                        { float4 t = tex(s_0_6a0).Load(int3(int(v29), int(v30), 0)); v32 = asuint(t.x); } // 0062d8
                        { float4 t = tex(s_0_6a0).Load(int3(int(v27), int(v26), 0)); v34 = asuint(t.x); } // 0062e4
                        { float4 t = tex(s_0_6a0).Load(int3(int(v25), int(v26), 0)); v35 = asuint(t.x); } // 0062f0
                        { uint4 t = tex_u(s_0_6e0).Load(int3(int(v29), int(v30), 0)); v29 = t.x; } // 0062fc
                        { uint4 t = tex_u(s_0_6e0).Load(int3(int(v25), int(v28), 0)); v28 = t.x; } // 006308
                        { uint4 t = tex_u(s_0_6e0).Load(int3(int(v27), int(v26), 0)); v27 = t.x; } // 006314
                        { uint4 t = tex_u(s_0_6e0).Load(int3(int(v25), int(v26), 0)); v25 = t.x; } // 006320
                        { uint4 t = tex_u(s_0_6e0).Load(int3(int(v21), int(v20), 0)); v20 = t.x; } // 00632c
                        v26 = asuint(rcp_(abs(asfloat(v31)))); // 00633c
                        v21 = asuint(rcp_(abs(asfloat(v32)))); // 006348
                        v32 = asuint(float(v29 & 0xffu)); // 006354
                        v29 = bfe_u32(v29, 0x0000000du, 0x00000001u); // 006358
                        v36 = bfe_u32(v25, 0x0000000du, 0x00000001u); // 006364
                        v25 = asuint(float(v25 & 0xffu)); // 00636c
                        v30 = asuint(rcp_(abs(asfloat(v34)))); // 006370
                        v26 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v26), 1.0f)); // 006378
                        v34 = bfe_u32(v28, 0x0000000du, 0x00000001u); // 006380
                        v29 = asuint(float(v29 & 0xffu)); // 006388
                        v25 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v25))); // 00638c
                        v31 = asuint(rcp_(abs(asfloat(v35)))); // 006394
                        v21 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v21), 1.0f)); // 00639c
                        m8 = (asfloat(0x3d99999au) > abs(asfloat(v26))); // 0063a4
                        v26 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v32))); // 0063b0
                        v35 = bfe_u32(v27, 0x0000000du, 0x00000001u); // 0063b8
                        v34 = asuint(float(v34 & 0xffu)); // 0063c0
                        m2 = (asfloat(0x3d99999au) > abs(asfloat(v21))); // 0063c4
                        v21 = asuint(float(v28 & 0xffu)); // 0063d0
                        v28 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v30), 1.0f)); // 0063d4
                        v30 = select(m8, 0x3f800000u, 0x00000000u); // 0063dc
                        v27 = asuint(float(v27 & 0xffu)); // 0063e4
                        v32 = select(m2, 0x3f800000u, 0x00000000u); // 0063e8
                        v21 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v21))); // 0063f0
                        m2 = (asfloat(0x3d99999au) > abs(asfloat(v28))); // 0063f8
                        v28 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v31), 1.0f)); // 006404
                        v26 = asuint(mul_legacy(asfloat(v26), asfloat(v26))); // 00640c
                        v31 = asuint(fadd(asfloat(v30), asfloat(v32))); // 006410
                        v29 = asuint(fadd(asfloat(v34), asfloat(v29))); // 006414
                        v33 = select(m2, 0x3f800000u, 0x00000000u); // 006418
                        m2 = (asfloat(0x3d99999au) > abs(asfloat(v28))); // 006420
                        v34 = asuint(float(v35 & 0xffu)); // 00642c
                        v27 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v27))); // 006430
                        v26 = asuint(mul_legacy(asfloat(v26), asfloat(v32))); // 006438
                        v21 = asuint(mul_legacy(asfloat(v21), asfloat(v21))); // 00643c
                        v28 = select(m2, 0x3f800000u, 0x00000000u); // 006440
                        v31 = asuint(fadd(asfloat(v31), asfloat(v33))); // 006448
                        v32 = (v20 >> (0x0000000du & 31u)); // 006450
                        v35 = asuint(float(v36 & 0xffu)); // 006454
                        v29 = asuint(fadd(asfloat(v29), asfloat(v34))); // 006458
                        v20 = asuint(float(v20 & 0xffu)); // 00645c
                        v26 = asuint(fmad(asfloat(v21), asfloat(v30), asfloat(v26))); // 006460
                        v21 = asuint(fadd(asfloat(v31), asfloat(v28))); // 006464
                        v27 = asuint(mul_legacy(asfloat(v27), asfloat(v27))); // 006468
                        v30 = (0x00000001u & v32); // 00646c
                        v29 = asuint(fadd(asfloat(v29), asfloat(v35))); // 006470
                        v20 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v20))); // 006474
                        v25 = asuint(mul_legacy(asfloat(v25), asfloat(v25))); // 00647c
                        v26 = asuint(fmad(asfloat(v27), asfloat(v33), asfloat(v26))); // 006480
                        v31 = asuint(rcp_(asfloat(v21))); // 006484
                        vcc = (0x00000001u == v30); // 006488
                        m2 = (0.0f < asfloat(v29)); // 00648c
                        v20 = asuint(mul_legacy(asfloat(v20), asfloat(v20))); // 006494
                        v26 = asuint(fmad(asfloat(v25), asfloat(v28), asfloat(v26))); // 006498
                        vcc = or(vcc, m2); // 00649c
                        m2 = (0.0f == asfloat(v21)); // 0064a0
                        v20 = select(vcc, 0x00000000u, v20); // 0064a8
                        v25 = asuint(mul_legacy(asfloat(v26), asfloat(v31))); // 0064b0
                        v20 = select(m2, v20, v25); // 0064b4
                        v21 = asuint(saturate(vmax(asfloat(v20), asfloat(v20)))); // 0064bc
                        v20 = select(vcc, v20, v21); // 0064c4
                    } else {
                        { uint4 t = tex_u(s_0_6e0).Load(int3(int(v21), int(v20), 0)); v20 = t.x; } // 0064d4
                        v20 = asuint(float(v20 & 0xffu)); // 0064e4
                        v20 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v20))); // 0064e8
                        v20 = asuint(saturate(mul_legacy(asfloat(v20), asfloat(v20)))); // 0064f0
                    }
                    v21 = asuint(mul_legacy(asfloat(v20), asfloat(v8))); // 0064f8
                    v20 = asuint(mul_legacy(asfloat(v20), asfloat(v8))); // 0064fc
                    v8 = v21; // 006500
                } else {
                    v20 = v8; // 0064cc
                }
                vcc = (asfloat(0x38d1b717u) < asfloat(v8)); // 006508
                m2 = (asfloat(0x38d1b717u) < asfloat(v20)); // 006510
                m2 = or(vcc, m2); // 00651c
                m26 = true; ex = m2; // 006520
                b_6524 = ex; // 006524
                if (b_6524) {
                    v20 = (v12 >> (0x00000003u & 31u)); // 006538
                    v21 = (0x00000003u & v12); // 00653c
                    v24 = asuint(saturate(fmad(asfloat(v24), -2.0f, 1.0f))); // 006540
                    v25 = asuint(mul_legacy(asfloat(v10), asfloat(v2))); // 006548
                    v20 = (0x00000001u & v20); // 00654c
                    vcc = (0x00000001u == v21); // 006550
                    m2 = (0.0f == asfloat(v24)); // 006554
                    v21 = asuint(mul_legacy(asfloat(v9), asfloat(v2))); // 00655c
                    { uint2 w = cbv_off(cb_1_120, 0x00000060u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 006564
                    { uint2 w = cbv_off(cb_1_120, 0x00000128u); s20 = view_dword(w, 0u); } // 00656c
                    { uint2 w = raw_const(s_1_0, sh_1_0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s12=q0.x; s13=q0.y; s14=q0.z; s15=q0.w; } // 006574
                    m8 = (0x00000001u == v20); // 006580
                    v20 = asuint(mul_legacy(asfloat(v11), asfloat(v2))); // 006588
                    m10 = or(vcc, m8); // 00658c
                    vcc = and(m10, m2); // 006590
                    v15 = asuint(fmad(asfloat(s19), asfloat(v25), asfloat(v15))); // 006598
                    v14 = asuint(fmad(asfloat(s19), asfloat(v20), asfloat(v14))); // 00659c
                    v13 = asuint(fmad(asfloat(s19), asfloat(v21), asfloat(v13))); // 0065a0
                    scc = (s20 != 0x00000000u); // 0065a4
                    m28 = select(scc, true, false); // 0065a8
                    m10 = true; ex = vcc; // 0065ac
                    { uint2 w = cbv_off(cb_1_120, 0x000000b8u); s15 = view_dword(w, 0u); } // 0065c0
                    uint _t445 = s15; // 0065cc
                    v20 = select(ex, _t445, v20);
                    ex = and(m10, !ex); // 0065d0
                    { uint2 w = cbv_off(cb_1_120, 0x00000074u); s15 = view_dword(w, 0u); } // 0065e4
                    uint _t446 = asuint(fmad(asfloat(s15), asfloat(v24), asfloat(s17))); // 0065f0
                    v20 = select(ex, _t446, v20);
                    ex = m10; // 0065f8
                    v25 = s16; // 0065fc
                    v26 = s18; // 006600
                    m10 = true; ex = vcc; // 006604
                    { uint2 w = cbv_off(cb_1_120, 0x00000098u); s15 = view_dword(w, 0u); } // 006618
                    uint _t447 = s15; // 006624
                    v26 = select(ex, _t447, v26);
                    ex = and(m10, !ex); // 006628
                    { uint2 w = cbv_off(cb_1_120, 0x00000078u); s15 = view_dword(w, 0u); } // 00663c
                    uint _t448 = asuint(fmad(asfloat(s15), asfloat(v24), asfloat(v26))); // 006648
                    v26 = select(ex, _t448, v26);
                    ex = m10; // 00664c
                    { uint2 w = cbv_off(cb_1_120, 0x000000f0u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 00665c
                    m10 = true; ex = vcc; // 006664
                    uint _t449 = s18; // 006670
                    v21 = select(ex, _t449, v21);
                    ex = and(m10, !ex); // 006674
                    uint _t450 = asuint(fmad(asfloat(s17), asfloat(v24), asfloat(s16))); // 006680
                    v21 = select(ex, _t450, v21);
                    ex = m10; // 006688
                    m10 = true; ex = vcc; // 00668c
                    { uint2 w = cbv_off(cb_1_120, 0x000000b4u); s15 = view_dword(w, 0u); } // 0066a4
                    uint _t451 = s15; // 0066b0
                    v27 = select(ex, _t451, v27);
                    ex = and(m10, !ex); // 0066b4
                    { uint2 w = cbv_off(cb_1_120, 0x00000070u); s15 = view_dword(w, 0u); } // 0066cc
                    uint _t452 = asuint(fmad(asfloat(s15), asfloat(v24), asfloat(v25))); // 0066d8
                    v27 = select(ex, _t452, v27);
                    ex = m10; // 0066e0
                    m10 = (m2 != true); // 0066e4
                    ex = m10; m10 = true; // 0066e8
                    { uint2 w = cbv_off(cb_1_120, 0x00000100u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 0066fc
                    { uint2 w = cbv_off(cb_1_120, 0x00000110u); s15 = view_dword(w, 0u); } // 006704
                    uint _t453 = asuint(fsub(asfloat(s17), asfloat(s16))); // 006710
                    uint _t454 = asuint(fsub(asfloat(v2), asfloat(s16))); // 006718
                    uint _t455 = asuint(fsub(asfloat(s18), asfloat(v21))); // 00671c
                    uint _t456 = asuint(fsub(asfloat(s19), asfloat(v27))); // 006720
                    uint _t457 = asuint(fsub(asfloat(s15), asfloat(v26))); // 006724
                    uint _t458 = asuint(rcp_(asfloat(_t453))); // 006728
                    uint _t459 = asuint(saturate(mul_legacy(asfloat(_t454), asfloat(_t458)))); // 00672c
                    uint _t460 = asuint(mul_legacy(asfloat(_t459), asfloat(_t459))); // 006734
                    uint _t461 = asuint(fmad(-2.0f, asfloat(_t459), asfloat(0x40400000u))); // 006738
                    uint _t462 = asuint(mul_legacy(asfloat(_t460), asfloat(_t461))); // 006740
                    uint _t463 = asuint(fmad(asfloat(_t457), asfloat(_t462), asfloat(v26))); // 006744
                    uint _t464 = asuint(fmad(asfloat(_t456), asfloat(_t462), asfloat(v27))); // 006748
                    uint _t465 = asuint(fmad(asfloat(_t462), asfloat(_t455), asfloat(v21))); // 00674c
                    v21 = select(ex, _t465, v21);
                    v25 = select(ex, _t462, v25);
                    v26 = select(ex, _t463, v26);
                    v27 = select(ex, _t464, v27);
                    v28 = select(ex, _t460, v28);
                    v29 = select(ex, _t455, v29);
                    v30 = select(ex, _t456, v30);
                    v31 = select(ex, _t457, v31);
                    ex = m10; // 006750
                    v25 = 0x3f666666u; // 006754
                    m8 = (m8 != true); // 00675c
                    m16 = true; ex = m8; // 006764
                    { uint2 w = cbv_off(cb_1_120, 0x00000114u); s8 = view_dword(w, 0u); } // 006778
                    uint _t466 = s8; // 006784
                    v25 = select(ex, _t466, v25);
                    ex = m16; // 006788
                    v12 = (v12 >> (0x00000006u & 31u)); // 00678c
                    v12 = (0x00000001u & v12); // 006790
                    m8 = (0x00000001u == v12); // 006794
                    m8 = or(m8, vcc); // 00679c
                    m16 = true; ex = m8; // 0067a0
                    uint _t467 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 0067a8
                    s8 = 0x3ba3d70au; // 0067ac
                    uint _t468 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v23), asfloat(s8))); // 0067b4
                    uint _t469 = asuint(fmad(asfloat(v19), asfloat(v10), asfloat(_t467))); // 0067c0
                    uint _t470 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(_t469))); // 0067c4
                    uint _t471 = asuint(mul_legacy(asfloat(_t470), asfloat(_t470))); // 0067c8
                    uint _t472 = asuint(saturate(fmad(fneg(asfloat(_t471)), asfloat(_t471), 1.0f))); // 0067cc
                    uint _t473 = asuint(mul_legacy(asfloat(_t472), asfloat(_t468))); // 0067d4
                    uint _t474 = asuint(fmad(asfloat(_t473), asfloat(v19), asfloat(v15))); // 0067d8
                    uint _t475 = asuint(fmad(asfloat(_t473), asfloat(v17), asfloat(v14))); // 0067dc
                    uint _t476 = asuint(fmad(asfloat(_t473), asfloat(v18), asfloat(v13))); // 0067e0
                    v12 = select(ex, _t473, v12);
                    v13 = select(ex, _t476, v13);
                    v14 = select(ex, _t475, v14);
                    v15 = select(ex, _t474, v15);
                    v16 = select(ex, _t468, v16);
                    ex = and(m16, !ex); // 0067e4
                    uint _t477 = (0x00000c20u & v16); // 0067ec
                    m10 = and(ex, (0x00000005u != v22)); // 0067f4
                    m8 = and(ex, (0x00000000u == _t477)); // 0067fc
                    m0 = and(m0, m8); // 006804
                    m0 = and(m0, m10); // 006808
                    v12 = select(ex, _t477, v12);
                    { bool _t = ex; ex = and(ex, m0); m0 = _t; } // 00680c
                    uint _t478 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 006810
                    s8 = 0x3ba3d70au; // 006814
                    uint _t479 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v23), asfloat(s8))); // 00681c
                    uint _t480 = asuint(fmad(asfloat(v19), asfloat(v10), asfloat(_t478))); // 006828
                    uint _t481 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(_t480))); // 00682c
                    uint _t482 = asuint(mul_legacy(asfloat(_t481), asfloat(_t481))); // 006830
                    uint _t483 = asuint(saturate(fmad(fneg(asfloat(_t482)), asfloat(_t482), 1.0f))); // 006834
                    uint _t484 = asuint(mul_legacy(asfloat(_t483), asfloat(_t479))); // 00683c
                    uint _t485 = asuint(fmad(asfloat(_t484), asfloat(v19), asfloat(v15))); // 006840
                    uint _t486 = asuint(fmad(asfloat(_t484), asfloat(v17), asfloat(v14))); // 006844
                    uint _t487 = asuint(fmad(asfloat(_t484), asfloat(v18), asfloat(v13))); // 006848
                    v12 = select(ex, _t484, v12);
                    v13 = select(ex, _t487, v13);
                    v14 = select(ex, _t486, v14);
                    v15 = select(ex, _t485, v15);
                    v16 = select(ex, _t479, v16);
                    ex = m16; // 00684c
                    v12 = 0x3ecccccdu; // 006858
                    v12 = select(vcc, v12, 0x40200000u); // 006860
                    v12 = asuint(vmax(asfloat(v2), asfloat(v12))); // 006868
                    v16 = asuint(mul_legacy(asfloat(v12), asfloat(v27))); // 00686c
                    v12 = asuint(sqrt_(asfloat(v26))); // 006870
                    { uint2 w = cbv_off(cb_1_120, 0x000000fcu); s8 = view_dword(w, 0u); } // 006878
                    ex = m2; m2 = true; // 006880
                    uint _t488 = 0x3e4ccccdu; // 006888
                    uint _t489 = select(vcc, _t488, 0x41000000u); // 006890
                    uint _t490 = asuint(vmin(asfloat(_t489), asfloat(v16))); // 006898
                    uint _t491 = s8; // 0068a0
                    v17 = select(ex, _t491, v17);
                    v18 = select(ex, _t490, v18);
                    ex = and(m2, !ex); // 0068a4
                    uint _t492 = asuint(fmad(asfloat(0x3f266666u), asfloat(v24), 1.0f)); // 0068ac
                    s0 = s8 & 0xffffffefu; scc = (s0 != 0u); // 0068bc
                    uint _t493 = s0; // 0068c4
                    m0 = and(ex, (asfloat(v24) > asfloat(v23))); // 0068c8
                    uint _t494 = asuint(fmad(asfloat(v16), asfloat(_t492), asfloat(0xc1000000u))); // 0068d0
                    uint _t495 = select(m0, _t493, s8); // 0068d8
                    uint _t496 = asuint(fmad(asfloat(_t494), asfloat(v24), asfloat(0x41000000u))); // 0068e0
                    v17 = select(ex, _t495, v17);
                    v18 = select(ex, _t496, v18);
                    v19 = select(ex, _t494, v19);
                    ex = m2; // 0068e8
                    v19 = asuint(mul_legacy(asfloat(s13), asfloat(v11))); // 0068ec
                    v11 = asuint(mul_legacy(asfloat(s12), asfloat(v18))); // 0068f0
                    v16 = asuint(mul_legacy(asfloat(s13), asfloat(v18))); // 0068f4
                    v18 = asuint(mul_legacy(asfloat(s14), asfloat(v18))); // 0068f8
                    m8 = (vcc != true); // 006900
                    v19 = asuint(fmad(asfloat(s12), asfloat(v10), asfloat(v19))); // 006904
                    v10 = (0xfffffffdu + v22); // 006908
                    v19 = asuint(fmad(asfloat(s14), asfloat(v9), asfloat(v19))); // 00690c
                    m0 = (0x00000001u < v10); // 006910
                    v10 = 0x3c4ccccdu; // 006918
                    m2 = (asfloat(0x80000000u) > asfloat(v19)); // 006920
                    m0 = and(m0, m8); // 00692c
                    v9 = select(m2, 0x3f800000u, 0x00000000u); // 006930
                    m8 = true; ex = m0; // 006938
                    { uint2 w = cbv_off(cb_1_120, 0x0000009cu); s0 = view_dword(w, 0u); } // 00694c
                    uint _t497 = s0; // 006958
                    v10 = select(ex, _t497, v10);
                    ex = m8; // 00695c
                    v19 = 0x3f933333u; // 006970
                    v24 = asuint(fsub(asfloat(v15), asfloat(v11))); // 006978
                    v16 = asuint(fsub(asfloat(v14), asfloat(v16))); // 00697c
                    v28 = select(m28, 0x40000000u, 0x3f800000u); // 006980
                    v18 = asuint(fsub(asfloat(v13), asfloat(v18))); // 006988
                    v11 = select(vcc, v19, 0x3fa00000u); // 00698c
                    v22 = 0x40c00000u; // 006994
                    v27 = (v17 >> (0x00000002u & 31u)); // 00699c
                    v29 = (v17 >> (0x00000009u & 31u)); // 0069a0
                    v22 = select(vcc, v22, 0x42000000u); // 0069a4
                    v29 = (0x00000001u & v29); // 0069ac
                    v22 = asuint(rcp_(asfloat(v22))); // 0069b0
                    { uint2 w = cbv_off(cb_1_100, 0x00000168u); uint2 q0 = view_dword2(w, 0u); s30=q0.x; s31=q0.y; } // 0069b8
                    { uint2 w = cbv_off(cb_1_120, 0x000001f0u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; uint4 q4 = view_dword4(w, 4u); s12=q4.x; s13=q4.y; s14=q4.z; s15=q4.w; uint4 q8 = view_dword4(w, 8u); s16=q8.x; s17=q8.y; s18=q8.z; s19=q8.w; uint4 q12 = view_dword4(w, 12u); s20=q12.x; s21=q12.y; s22=q12.z; s23=q12.w; } // 0069c0
                    { uint2 w = cbv_off(cb_1_100, 0x00000178u); uint2 q0 = view_dword2(w, 0u); s28=q0.x; s29=q0.y; } // 0069c8
                    v32 = asuint(mul_legacy(asfloat(s31), asfloat(v15))); // 0069d4
                    v19 = asuint(mul_legacy(asfloat(s11), asfloat(v24))); // 0069d8
                    v26 = asuint(mul_legacy(asfloat(s9), asfloat(v24))); // 0069dc
                    v30 = asuint(mul_legacy(asfloat(s8), asfloat(v24))); // 0069e0
                    { uint2 w = cbv_off(cb_1_100, 0x00000188u); uint2 q0 = view_dword2(w, 0u); s8=q0.x; s9=q0.y; } // 0069e4
                    { uint2 w = cbv_off(cb_1_100, 0x00000198u); uint2 q0 = view_dword2(w, 0u); s0=q0.x; s1=q0.y; } // 0069ec
                    v19 = asuint(fmad(asfloat(s15), asfloat(v16), asfloat(v19))); // 0069f4
                    v26 = asuint(fmad(asfloat(s13), asfloat(v16), asfloat(v26))); // 0069f8
                    v30 = asuint(fmad(asfloat(s12), asfloat(v16), asfloat(v30))); // 0069fc
                    v34 = asuint(mul_legacy(asfloat(s10), asfloat(v24))); // 006a00
                    v32 = asuint(fmad(asfloat(s29), asfloat(v14), asfloat(v32))); // 006a04
                    v19 = asuint(fmad(asfloat(s19), asfloat(v18), asfloat(v19))); // 006a08
                    v26 = asuint(fmad(asfloat(s17), asfloat(v18), asfloat(v26))); // 006a0c
                    v30 = asuint(fmad(asfloat(s16), asfloat(v18), asfloat(v30))); // 006a10
                    v15 = asuint(mul_legacy(asfloat(s30), asfloat(v15))); // 006a14
                    v34 = asuint(fmad(asfloat(s14), asfloat(v16), asfloat(v34))); // 006a18
                    v19 = asuint(fadd(asfloat(s23), asfloat(v19))); // 006a1c
                    v26 = asuint(fsub(fneg(asfloat(s21)), asfloat(v26))); // 006a20
                    v30 = asuint(fadd(asfloat(s20), asfloat(v30))); // 006a28
                    v15 = asuint(fmad(asfloat(s28), asfloat(v14), asfloat(v15))); // 006a2c
                    v34 = asuint(fmad(asfloat(s18), asfloat(v18), asfloat(v34))); // 006a30
                    v31 = asuint(rcp_(asfloat(v19))); // 006a34
                    v33 = asuint(fmul(fadd(asfloat(v26), asfloat(v19)), 0.5f)); // 006a38
                    v19 = asuint(fmul(fadd(asfloat(v30), asfloat(v19)), 0.5f)); // 006a40
                    v32 = asuint(fmad(asfloat(s9), asfloat(v13), asfloat(v32))); // 006a4c
                    v15 = asuint(fmad(asfloat(s8), asfloat(v13), asfloat(v15))); // 006a50
                    v16 = asuint(fadd(asfloat(s1), asfloat(v32))); // 006a54
                    v32 = asuint(fadd(asfloat(s0), asfloat(v15))); // 006a58
                    v24 = asuint(fmad(asfloat(v33), asfloat(v31), fneg(asfloat(v7)))); // 006a5c
                    v14 = asuint(fmad(asfloat(v19), asfloat(v31), fneg(asfloat(v6)))); // 006a64
                    v15 = 0xffffffffu; // 006a6c
                    v18 = asuint(rcp_(asfloat(v16))); // 006a70
                    v16 = (0x00000001u & v27); // 006a74
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v22))); // 006a78
                    v26 = asuint(mul_legacy(asfloat(v14), asfloat(v22))); // 006a7c
                    v14 = asuint(fadd(asfloat(s22), asfloat(v34))); // 006a80
                    m0 = true; // 006a84
                    vcc = (0x00000001u == v16); // 006a88
                    v13 = asuint(mul_legacy(asfloat(s65), asfloat(v24))); // 006a8c
                    v30 = asuint(mul_legacy(asfloat(s64), asfloat(v26))); // 006a90
                    v27 = asuint(mul_legacy(asfloat(v14), asfloat(v31))); // 006a94
                    v14 = select(vcc, v21, v20); // 006a98
                    v13 = asuint(mul_legacy(asfloat(v13), asfloat(v13))); // 006a9c
                    v16 = asuint(fmad(asfloat(v18), fneg(asfloat(v32)), asfloat(v27))); // 006aa0
                    v13 = asuint(fmad(asfloat(v30), asfloat(v30), asfloat(v13))); // 006aa8
                    v30 = asuint(mul_legacy(asfloat(v26), asfloat(v28))); // 006aac
                    v21 = asuint(mul_legacy(asfloat(v16), asfloat(v22))); // 006ab0
                    v16 = select(vcc, v25, v12); // 006ab4
                    v25 = asuint(mul_legacy(asfloat(v32), asfloat(v18))); // 006ab8
                    v13 = asuint(rsq_(asfloat(v13))); // 006abc
                    v32 = asuint(mul_legacy(asfloat(v24), asfloat(v28))); // 006ac0
                    v28 = asuint(mul_legacy(asfloat(v21), asfloat(v28))); // 006ac4
                    v18 = asuint(mul_legacy(asfloat(v19), asfloat(v31))); // 006ac8
                    v19 = asuint(mul_legacy(asfloat(v33), asfloat(v31))); // 006acc
                    v6 = asuint(fmad(asfloat(v30), asfloat(v13), asfloat(v6))); // 006ad0
                    v7 = asuint(fmad(asfloat(v32), asfloat(v13), asfloat(v7))); // 006ad4
                    v25 = asuint(fmad(asfloat(v28), asfloat(v13), asfloat(v25))); // 006ad8
                    v13 = 0x3f800000u; // 006adc
                    ex = (0x00000001u == v29); // 006ae0
                    uint _t498 = asuint(fsub(asfloat(v27), asfloat(v25))); // 006ae4
                    uint _t499 = asuint(fsub(asfloat(v25), asfloat(_t498))); // 006ae8
                    uint _t500 = asuint(vmax(abs(asfloat(_t498)), asfloat(_t499))); // 006aec
                    uint _t501 = 0x00000000u; // 006af4
                    v13 = select(ex, _t500, v13);
                    v15 = select(ex, _t501, v15);
                    ex = m0; // 006af8
                    v28 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v6))); // 006b04
                    v29 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v7))); // 006b0c
                    v30 = (0x00000020u & v17); // 006b14
                    v27 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v25))); // 006b18
                    { uint2 w = cbv_off(cb_0_880, 0x00000218u); s0 = view_dword(w, 0u); } // 006b24
                    s1 = 0x00c00000u; // 006b2c
                    s2 = 0x14000000u; // 006b34
                    s3 = 0x00000000u; // 006b38
                    s0 = s0 << (0x00000005u & 31u); scc = (s0 != 0u); // 006b40
                    heap1 = s0; // 006b44
                    s0 = 0x000001b6u; // 006b4c
                    m6 = true; // 006b50
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v28), asfloat(v29)), 0.0f); v28 = asuint(t.x); } // 006b58
                    vcc = (0.0f > asfloat(v28)); // 006b68
                    v28 = (0x7fffffffu & v28); // 006b6c
                    v29 = select(vcc, v12, v16); // 006b74
                    ex = (0x00000000u == v30); // 006b78
                    if (ex) { // 006b7c
                        m2 = true; // 006b80
                        ex = (0xffffffffu == v15); // 006b84
                        uint _t502 = asuint(fadd(asfloat(s59), 1.0f)); // 006b8c
                        uint _t503 = select(vcc, v14, v20); // 006b94
                        m16 = ex; // 006b98
                        uint _t504 = asuint(fsub(asfloat(_t502), asfloat(v28))); // 006b9c
                        uint _t505 = asuint(fsub(asfloat(_t502), asfloat(v27))); // 006ba0
                        uint _t506 = 0x3f800000u; // 006ba4
                        uint _t507 = asuint(mul_legacy(asfloat(_t503), asfloat(_t504))); // 006ba8
                        v18 = select(ex, _t506, v18);
                        v19 = select(ex, _t507, v19);
                        v30 = select(ex, _t504, v30);
                        v31 = select(ex, _t505, v31);
                        ex = and(ex, (asfloat(_t505) < asfloat(_t507))); // 006bac
                        m0 = and(ex, (asfloat(v28) < asfloat(v27))); // 006bb0
                        uint _t508 = select(m0, 0x00000000u, 0xbf800000u); // 006bb8
                        uint _t509 = asuint(fmad(asfloat(_t508), asfloat(v29), 1.0f)); // 006bc0
                        v18 = select(ex, _t509, v18);
                        ex = m16; // 006bc8
                        ex = and(m2, !ex); // 006bcc
                        uint _t510 = asuint(fmad(asfloat(v13), asfloat(v22), asfloat(v27))); // 006bd0
                        uint _t511 = asuint(mul_legacy(asfloat(v13), asfloat(v22))); // 006bd4
                        uint _t512 = asuint(fsub(asfloat(_t510), asfloat(v28))); // 006bd8
                        uint _t513 = asuint(fsub(1.0f, asfloat(v29))); // 006bdc
                        m0 = and(ex, (abs(asfloat(_t512)) < asfloat(_t511))); // 006be0
                        uint _t514 = select(m0, _t513, 0x3f800000u); // 006be8
                        v18 = select(ex, _t514, v18);
                        v19 = select(ex, _t512, v19);
                        v27 = select(ex, _t513, v27);
                        ex = m2; // 006bf0
                        v19 = asuint(fadd(asfloat(v6), asfloat(v26))); // 006bf4
                        v28 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 006bf8
                        v27 = asuint(fadd(asfloat(v7), asfloat(v24))); // 006bfc
                        v29 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 006c00
                        s0 = 0x000001b6u; // 006c04
                        s1 = 0x00c00000u; // 006c08
                        v6 = asuint(fmad(asfloat(v28), asfloat(v23), asfloat(v19))); // 006c10
                        s2 = 0x14000000u; // 006c18
                        v7 = asuint(fmad(asfloat(v29), asfloat(v23), asfloat(v27))); // 006c1c
                        s3 = 0x00000000u; // 006c24
                        v26 = asuint(fadd(asfloat(v25), asfloat(v21))); // 006c28
                        v30 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 006c2c
                        { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v6), asfloat(v7)), 0.0f); v7 = asuint(t.x); } // 006c30
                        v6 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 006c38
                        m2 = true; // 006c3c
                        v22 = asuint(fmad(asfloat(v30), asfloat(v23), asfloat(v26))); // 006c40
                        m0 = (0.0f > asfloat(v7)); // 006c4c
                        v21 = (0x7fffffffu & v7); // 006c54
                        v7 = select(m0, v12, v16); // 006c5c
                        ex = (0xffffffffu == v15); // 006c64
                        uint _t515 = asuint(fadd(asfloat(s59), 1.0f)); // 006c6c
                        uint _t516 = select(m0, v14, v20); // 006c74
                        m16 = ex; // 006c7c
                        uint _t517 = asuint(fsub(asfloat(_t515), asfloat(v21))); // 006c80
                        uint _t518 = asuint(fsub(asfloat(_t515), asfloat(v22))); // 006c84
                        uint _t519 = asuint(mul_legacy(asfloat(_t516), asfloat(_t517))); // 006c88
                        uint _t520 = 0x3f800000u; // 006c8c
                        v24 = select(ex, _t518, v24);
                        v25 = select(ex, _t519, v25);
                        v31 = select(ex, _t520, v31);
                        ex = and(ex, (asfloat(_t518) < asfloat(_t519))); // 006c90
                        m0 = and(ex, (asfloat(v21) < asfloat(v22))); // 006c94
                        uint _t521 = select(m0, 0x00000000u, 0xbf800000u); // 006c9c
                        uint _t522 = asuint(fmad(asfloat(_t521), asfloat(v7), 1.0f)); // 006ca4
                        v21 = select(ex, _t521, v21);
                        v31 = select(ex, _t522, v31);
                        ex = m16; // 006cac
                        ex = and(m2, !ex); // 006cb0
                        uint _t523 = asuint(fmad(asfloat(v13), asfloat(v6), asfloat(v22))); // 006cb4
                        uint _t524 = asuint(mul_legacy(asfloat(v13), asfloat(v6))); // 006cb8
                        uint _t525 = asuint(fsub(1.0f, asfloat(v7))); // 006cbc
                        uint _t526 = asuint(fsub(asfloat(_t523), asfloat(v21))); // 006cc0
                        m0 = and(ex, (abs(asfloat(_t526)) < asfloat(_t524))); // 006cc4
                        uint _t527 = select(m0, _t525, 0x3f800000u); // 006ccc
                        v7 = select(ex, _t525, v7);
                        v21 = select(ex, _t526, v21);
                        v22 = select(ex, _t523, v22);
                        v24 = select(ex, _t524, v24);
                        v31 = select(ex, _t527, v31);
                        ex = m2; // 006cd4
                        v21 = asuint(fadd(asfloat(v27), asfloat(v29))); // 006cd8
                        v25 = asuint(mul_legacy(asfloat(v29), asfloat(v11))); // 006cdc
                        v7 = asuint(fadd(asfloat(v19), asfloat(v28))); // 006ce0
                        v24 = asuint(mul_legacy(asfloat(v28), asfloat(v11))); // 006ce4
                        s0 = 0x000001b6u; // 006ce8
                        s1 = 0x00c00000u; // 006cec
                        v22 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v21))); // 006cf4
                        s2 = 0x14000000u; // 006cfc
                        v19 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v7))); // 006d00
                        s3 = 0x00000000u; // 006d08
                        v27 = asuint(mul_legacy(asfloat(v6), asfloat(v11))); // 006d0c
                        { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v19), asfloat(v22)), 0.0f); v28 = asuint(t.x); } // 006d10
                        v22 = asuint(fadd(asfloat(v26), asfloat(v30))); // 006d1c
                        v26 = asuint(mul_legacy(asfloat(v30), asfloat(v11))); // 006d20
                        v19 = asuint(mul_legacy(asfloat(v31), asfloat(v18))); // 006d24
                        m2 = true; // 006d28
                        v29 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v22))); // 006d2c
                        m0 = (0.0f > asfloat(v28)); // 006d38
                        v28 = (0x7fffffffu & v28); // 006d40
                        v18 = select(m0, v12, v16); // 006d48
                        ex = (0xffffffffu == v15); // 006d50
                        uint _t528 = asuint(fadd(asfloat(s59), 1.0f)); // 006d58
                        uint _t529 = select(m0, v14, v20); // 006d60
                        m16 = ex; // 006d68
                        uint _t530 = asuint(fsub(asfloat(_t528), asfloat(v28))); // 006d6c
                        uint _t531 = asuint(fsub(asfloat(_t528), asfloat(v29))); // 006d70
                        uint _t532 = 0x3f800000u; // 006d74
                        uint _t533 = asuint(mul_legacy(asfloat(_t529), asfloat(_t530))); // 006d78
                        v6 = select(ex, _t532, v6);
                        v30 = select(ex, _t533, v30);
                        v31 = select(ex, _t530, v31);
                        v32 = select(ex, _t531, v32);
                        ex = and(ex, (asfloat(_t531) < asfloat(_t533))); // 006d7c
                        m0 = and(ex, (asfloat(v28) < asfloat(v29))); // 006d80
                        uint _t534 = select(m0, 0x00000000u, 0xbf800000u); // 006d88
                        uint _t535 = asuint(fmad(asfloat(_t534), asfloat(v18), 1.0f)); // 006d90
                        v6 = select(ex, _t535, v6);
                        ex = m16; // 006d98
                        ex = and(m2, !ex); // 006d9c
                        uint _t536 = asuint(fmad(asfloat(v13), asfloat(v27), asfloat(v29))); // 006da0
                        uint _t537 = asuint(mul_legacy(asfloat(v13), asfloat(v27))); // 006da4
                        uint _t538 = asuint(fsub(1.0f, asfloat(v18))); // 006da8
                        uint _t539 = asuint(fsub(asfloat(_t536), asfloat(v28))); // 006dac
                        m0 = and(ex, (abs(asfloat(_t539)) < asfloat(_t537))); // 006db0
                        uint _t540 = select(m0, _t538, 0x3f800000u); // 006db8
                        v6 = select(ex, _t540, v6);
                        v18 = select(ex, _t538, v18);
                        v28 = select(ex, _t539, v28);
                        v29 = select(ex, _t536, v29);
                        ex = m2; // 006dc0
                        v28 = asuint(fadd(asfloat(v7), asfloat(v24))); // 006dc4
                        v29 = asuint(fadd(asfloat(v21), asfloat(v25))); // 006dc8
                        v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 006dcc
                        v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 006dd0
                        s0 = 0x000001b6u; // 006dd4
                        s1 = 0x00c00000u; // 006dd8
                        s2 = 0x14000000u; // 006de0
                        v7 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v28))); // 006de4
                        v18 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v29))); // 006dec
                        s3 = 0x00000000u; // 006df4
                        v6 = asuint(mul_legacy(asfloat(v19), asfloat(v6))); // 006df8
                        v19 = asuint(mul_legacy(asfloat(v27), asfloat(v11))); // 006dfc
                        { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v7), asfloat(v18)), 0.0f); v21 = asuint(t.x); } // 006e00
                        v7 = asuint(fadd(asfloat(v22), asfloat(v26))); // 006e0c
                        v18 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 006e10
                        m2 = true; // 006e14
                        v22 = asuint(fmad(asfloat(v18), asfloat(v23), asfloat(v7))); // 006e18
                        m0 = (0.0f > asfloat(v21)); // 006e24
                        v27 = (0x7fffffffu & v21); // 006e2c
                        v21 = select(m0, v12, v16); // 006e34
                        ex = (0xffffffffu == v15); // 006e3c
                        uint _t541 = asuint(fadd(asfloat(s59), 1.0f)); // 006e44
                        uint _t542 = select(m0, v14, v20); // 006e4c
                        m16 = ex; // 006e54
                        uint _t543 = asuint(fsub(asfloat(_t541), asfloat(v27))); // 006e58
                        uint _t544 = asuint(fsub(asfloat(_t541), asfloat(v22))); // 006e5c
                        uint _t545 = 0x3f800000u; // 006e60
                        uint _t546 = asuint(mul_legacy(asfloat(_t542), asfloat(_t543))); // 006e64
                        v26 = select(ex, _t545, v26);
                        v30 = select(ex, _t546, v30);
                        v31 = select(ex, _t543, v31);
                        v32 = select(ex, _t544, v32);
                        ex = and(ex, (asfloat(_t544) < asfloat(_t546))); // 006e68
                        m0 = and(ex, (asfloat(v27) < asfloat(v22))); // 006e6c
                        uint _t547 = select(m0, 0x00000000u, 0xbf800000u); // 006e74
                        uint _t548 = asuint(fmad(asfloat(_t547), asfloat(v21), 1.0f)); // 006e7c
                        v22 = select(ex, _t547, v22);
                        v26 = select(ex, _t548, v26);
                        ex = m16; // 006e84
                        ex = and(m2, !ex); // 006e88
                        uint _t549 = asuint(fmad(asfloat(v13), asfloat(v19), asfloat(v22))); // 006e8c
                        uint _t550 = asuint(mul_legacy(asfloat(v13), asfloat(v19))); // 006e90
                        uint _t551 = asuint(fsub(1.0f, asfloat(v21))); // 006e94
                        uint _t552 = asuint(fsub(asfloat(_t549), asfloat(v27))); // 006e98
                        m0 = and(ex, (abs(asfloat(_t552)) < asfloat(_t550))); // 006e9c
                        uint _t553 = select(m0, _t551, 0x3f800000u); // 006ea4
                        v21 = select(ex, _t551, v21);
                        v22 = select(ex, _t552, v22);
                        v26 = select(ex, _t553, v26);
                        ex = m2; // 006eac
                        v21 = asuint(fadd(asfloat(v28), asfloat(v24))); // 006eb0
                        v22 = asuint(fadd(asfloat(v29), asfloat(v25))); // 006eb4
                        v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 006eb8
                        v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 006ebc
                        s0 = 0x000001b6u; // 006ec0
                        s1 = 0x00c00000u; // 006ec4
                        s2 = 0x14000000u; // 006ecc
                        v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 006ed0
                        v28 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v22))); // 006ed8
                        s3 = 0x00000000u; // 006ee0
                        v17 = (0x00000010u & v17); // 006ee4
                        v7 = asuint(fadd(asfloat(v7), asfloat(v18))); // 006ee8
                        v6 = asuint(mul_legacy(asfloat(v6), asfloat(v26))); // 006eec
                        { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v27), asfloat(v28)), 0.0f); v28 = asuint(t.x); } // 006ef0
                        m0 = (0x00000000u == v17); // 006efc
                        v17 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 006f04
                        v18 = asuint(mul_legacy(asfloat(v19), asfloat(v11))); // 006f08
                        m2 = (0.0f > asfloat(v28)); // 006f10
                        v28 = (0x7fffffffu & v28); // 006f18
                        m16 = or(m0, m2); // 006f20
                        v27 = select(m16, 0x3f800000u, 0x00000000u); // 006f24
                        m16 = true; // 006f2c
                        v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 006f30
                        v27 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 006f34
                        v19 = select(m2, v12, v29); // 006f3c
                        ex = (0xffffffffu == v15); // 006f44
                        uint _t554 = asuint(fadd(asfloat(s59), 1.0f)); // 006f4c
                        uint _t555 = select(m2, v14, v20); // 006f54
                        m18 = ex; // 006f5c
                        uint _t556 = asuint(fsub(asfloat(_t554), asfloat(v28))); // 006f60
                        uint _t557 = asuint(fsub(asfloat(_t554), asfloat(v27))); // 006f64
                        uint _t558 = 0x3f800000u; // 006f68
                        uint _t559 = asuint(mul_legacy(asfloat(_t555), asfloat(_t556))); // 006f6c
                        v26 = select(ex, _t558, v26);
                        v29 = select(ex, _t559, v29);
                        v30 = select(ex, _t556, v30);
                        v31 = select(ex, _t557, v31);
                        ex = and(ex, (asfloat(_t557) < asfloat(_t559))); // 006f70
                        m2 = and(ex, (asfloat(v28) < asfloat(v27))); // 006f74
                        uint _t560 = select(m2, 0x00000000u, 0xbf800000u); // 006f7c
                        uint _t561 = asuint(fmad(asfloat(v19), asfloat(_t560), 1.0f)); // 006f84
                        v26 = select(ex, _t561, v26);
                        ex = m18; // 006f8c
                        ex = and(m16, !ex); // 006f90
                        uint _t562 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v27))); // 006f94
                        uint _t563 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 006f98
                        uint _t564 = asuint(fsub(1.0f, asfloat(v19))); // 006f9c
                        uint _t565 = asuint(fsub(asfloat(_t562), asfloat(v28))); // 006fa0
                        m2 = and(ex, (abs(asfloat(_t565)) < asfloat(_t563))); // 006fa4
                        uint _t566 = select(m2, _t564, 0x3f800000u); // 006fac
                        v19 = select(ex, _t564, v19);
                        v26 = select(ex, _t566, v26);
                        v27 = select(ex, _t565, v27);
                        ex = m16; // 006fb4
                        v19 = asuint(fadd(asfloat(v21), asfloat(v24))); // 006fb8
                        v21 = asuint(fadd(asfloat(v22), asfloat(v25))); // 006fbc
                        v22 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 006fc0
                        v24 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 006fc4
                        s16 = 0x000001b6u; // 006fc8
                        s17 = 0x00c00000u; // 006fcc
                        s18 = 0x14000000u; // 006fd4
                        v25 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 006fd8
                        v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 006fe0
                        s19 = 0x00000000u; // 006fe8
                        v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 006fec
                        v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 006ff0
                        v6 = asuint(mul_legacy(asfloat(v6), asfloat(v26))); // 006ff4
                        { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v25), asfloat(v27)), 0.0f); v25 = asuint(t.x); } // 006ff8
                        v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 007004
                        v28 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 007008
                        m2 = (0.0f > asfloat(v25)); // 007014
                        m16 = or(m0, m2); // 00701c
                        v27 = select(m16, 0x3f800000u, 0x00000000u); // 007020
                        m16 = true; // 007028
                        v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 00702c
                        v27 = (0x7fffffffu & v25); // 007030
                        v26 = select(m2, v12, v29); // 007038
                        ex = (0xffffffffu == v15); // 007040
                        uint _t567 = asuint(fadd(asfloat(s59), 1.0f)); // 007048
                        uint _t568 = select(m2, v14, v20); // 007050
                        m18 = ex; // 007058
                        uint _t569 = asuint(fsub(asfloat(_t567), asfloat(v27))); // 00705c
                        uint _t570 = asuint(fsub(asfloat(_t567), asfloat(v28))); // 007060
                        uint _t571 = 0x3f800000u; // 007064
                        uint _t572 = asuint(mul_legacy(asfloat(_t568), asfloat(_t569))); // 007068
                        v25 = select(ex, _t571, v25);
                        v29 = select(ex, _t572, v29);
                        v30 = select(ex, _t569, v30);
                        v31 = select(ex, _t570, v31);
                        ex = and(ex, (asfloat(_t570) < asfloat(_t572))); // 00706c
                        m2 = and(ex, (asfloat(v27) < asfloat(v28))); // 007070
                        uint _t573 = select(m2, 0x00000000u, 0xbf800000u); // 007078
                        uint _t574 = asuint(fmad(asfloat(v26), asfloat(_t573), 1.0f)); // 007080
                        v25 = select(ex, _t574, v25);
                        ex = m18; // 007088
                        ex = and(m16, !ex); // 00708c
                        uint _t575 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v28))); // 007090
                        uint _t576 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 007094
                        uint _t577 = asuint(fsub(1.0f, asfloat(v26))); // 007098
                        uint _t578 = asuint(fsub(asfloat(_t575), asfloat(v27))); // 00709c
                        m2 = and(ex, (abs(asfloat(_t578)) < asfloat(_t576))); // 0070a0
                        uint _t579 = select(m2, _t577, 0x3f800000u); // 0070a8
                        v25 = select(ex, _t579, v25);
                        v26 = select(ex, _t577, v26);
                        v27 = select(ex, _t578, v27);
                        v28 = select(ex, _t575, v28);
                        ex = m16; // 0070b0
                        v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 0070b4
                        v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 0070b8
                        v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 0070bc
                        v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 0070c0
                        s16 = 0x000001b6u; // 0070c4
                        s17 = 0x00c00000u; // 0070c8
                        s18 = 0x14000000u; // 0070d0
                        v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 0070d4
                        v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 0070dc
                        s19 = 0x00000000u; // 0070e4
                        v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 0070e8
                        v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 0070ec
                        v6 = asuint(mul_legacy(asfloat(v6), asfloat(v25))); // 0070f0
                        { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 0070f4
                        v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 007100
                        m2 = (0.0f > asfloat(v26)); // 007108
                        v28 = (0x7fffffffu & v26); // 007110
                        m16 = or(m0, m2); // 007118
                        v27 = select(m16, 0x3f800000u, 0x00000000u); // 00711c
                        m16 = true; // 007124
                        v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 007128
                        v27 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 00712c
                        v26 = select(m2, v12, v29); // 007134
                        ex = (0xffffffffu == v15); // 00713c
                        uint _t580 = asuint(fadd(asfloat(s59), 1.0f)); // 007144
                        uint _t581 = select(m2, v14, v20); // 00714c
                        m18 = ex; // 007154
                        uint _t582 = asuint(fsub(asfloat(_t580), asfloat(v28))); // 007158
                        uint _t583 = asuint(fsub(asfloat(_t580), asfloat(v27))); // 00715c
                        uint _t584 = 0x3f800000u; // 007160
                        uint _t585 = asuint(mul_legacy(asfloat(_t581), asfloat(_t582))); // 007164
                        v25 = select(ex, _t584, v25);
                        v29 = select(ex, _t585, v29);
                        v30 = select(ex, _t582, v30);
                        v31 = select(ex, _t583, v31);
                        ex = and(ex, (asfloat(_t583) < asfloat(_t585))); // 007168
                        m2 = and(ex, (asfloat(v28) < asfloat(v27))); // 00716c
                        uint _t586 = select(m2, 0x00000000u, 0xbf800000u); // 007174
                        uint _t587 = asuint(fmad(asfloat(v26), asfloat(_t586), 1.0f)); // 00717c
                        v25 = select(ex, _t587, v25);
                        ex = m18; // 007184
                        ex = and(m16, !ex); // 007188
                        uint _t588 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v27))); // 00718c
                        uint _t589 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 007190
                        uint _t590 = asuint(fsub(1.0f, asfloat(v26))); // 007194
                        uint _t591 = asuint(fsub(asfloat(_t588), asfloat(v28))); // 007198
                        m2 = and(ex, (abs(asfloat(_t591)) < asfloat(_t589))); // 00719c
                        uint _t592 = select(m2, _t590, 0x3f800000u); // 0071a4
                        v25 = select(ex, _t592, v25);
                        v26 = select(ex, _t590, v26);
                        v27 = select(ex, _t591, v27);
                        ex = m16; // 0071ac
                        v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 0071b0
                        v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 0071b4
                        v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 0071b8
                        v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 0071bc
                        s16 = 0x000001b6u; // 0071c0
                        s17 = 0x00c00000u; // 0071c4
                        s18 = 0x14000000u; // 0071cc
                        v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 0071d0
                        v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 0071d8
                        s19 = 0x00000000u; // 0071e0
                        v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 0071e4
                        v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 0071e8
                        v6 = asuint(mul_legacy(asfloat(v6), asfloat(v25))); // 0071ec
                        { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 0071f0
                        v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 0071fc
                        m2 = (0.0f > asfloat(v26)); // 007204
                        v28 = (0x7fffffffu & v26); // 00720c
                        m16 = or(m0, m2); // 007214
                        v27 = select(m16, 0x3f800000u, 0x00000000u); // 007218
                        m16 = true; // 007220
                        v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 007224
                        v27 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 007228
                        v26 = select(m2, v12, v29); // 007230
                        ex = (0xffffffffu == v15); // 007238
                        uint _t593 = asuint(fadd(asfloat(s59), 1.0f)); // 007240
                        uint _t594 = select(m2, v14, v20); // 007248
                        m18 = ex; // 007250
                        uint _t595 = asuint(fsub(asfloat(_t593), asfloat(v28))); // 007254
                        uint _t596 = asuint(fsub(asfloat(_t593), asfloat(v27))); // 007258
                        uint _t597 = 0x3f800000u; // 00725c
                        uint _t598 = asuint(mul_legacy(asfloat(_t594), asfloat(_t595))); // 007260
                        v25 = select(ex, _t597, v25);
                        v29 = select(ex, _t598, v29);
                        v30 = select(ex, _t595, v30);
                        v31 = select(ex, _t596, v31);
                        ex = and(ex, (asfloat(_t596) < asfloat(_t598))); // 007264
                        m2 = and(ex, (asfloat(v28) < asfloat(v27))); // 007268
                        uint _t599 = select(m2, 0x00000000u, 0xbf800000u); // 007270
                        uint _t600 = asuint(fmad(asfloat(v26), asfloat(_t599), 1.0f)); // 007278
                        v25 = select(ex, _t600, v25);
                        ex = m18; // 007280
                        ex = and(m16, !ex); // 007284
                        uint _t601 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v27))); // 007288
                        uint _t602 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 00728c
                        uint _t603 = asuint(fsub(1.0f, asfloat(v26))); // 007290
                        uint _t604 = asuint(fsub(asfloat(_t601), asfloat(v28))); // 007294
                        m2 = and(ex, (abs(asfloat(_t604)) < asfloat(_t602))); // 007298
                        uint _t605 = select(m2, _t603, 0x3f800000u); // 0072a0
                        v25 = select(ex, _t605, v25);
                        v26 = select(ex, _t603, v26);
                        v27 = select(ex, _t604, v27);
                        ex = m16; // 0072a8
                        v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 0072ac
                        v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 0072b0
                        v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 0072b4
                        v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 0072b8
                        s16 = 0x000001b6u; // 0072bc
                        s17 = 0x00c00000u; // 0072c0
                        s18 = 0x14000000u; // 0072c8
                        v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 0072cc
                        v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 0072d4
                        s19 = 0x00000000u; // 0072dc
                        v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 0072e0
                        v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 0072e4
                        v6 = asuint(mul_legacy(asfloat(v6), asfloat(v25))); // 0072e8
                        { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 0072ec
                        v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 0072f8
                        v28 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 0072fc
                        m2 = (0.0f > asfloat(v26)); // 007308
                        v26 = (0x7fffffffu & v26); // 007310
                        m16 = or(m0, m2); // 007318
                        v27 = select(m16, 0x3f800000u, 0x00000000u); // 00731c
                        m16 = true; // 007324
                        v27 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 007328
                        v25 = select(m2, v12, v27); // 00732c
                        ex = (0xffffffffu == v15); // 007334
                        uint _t606 = asuint(fadd(asfloat(s59), 1.0f)); // 00733c
                        uint _t607 = select(m2, v14, v20); // 007344
                        m18 = ex; // 00734c
                        uint _t608 = asuint(fsub(asfloat(_t606), asfloat(v26))); // 007350
                        uint _t609 = asuint(fsub(asfloat(_t606), asfloat(v28))); // 007354
                        uint _t610 = 0x3f800000u; // 007358
                        uint _t611 = asuint(mul_legacy(asfloat(_t607), asfloat(_t608))); // 00735c
                        v27 = select(ex, _t610, v27);
                        v29 = select(ex, _t611, v29);
                        v30 = select(ex, _t608, v30);
                        v31 = select(ex, _t609, v31);
                        ex = and(ex, (asfloat(_t609) < asfloat(_t611))); // 007360
                        m2 = and(ex, (asfloat(v26) < asfloat(v28))); // 007364
                        uint _t612 = select(m2, 0x00000000u, 0xbf800000u); // 00736c
                        uint _t613 = asuint(fmad(asfloat(v25), asfloat(_t612), 1.0f)); // 007374
                        v26 = select(ex, _t612, v26);
                        v27 = select(ex, _t613, v27);
                        ex = m18; // 00737c
                        ex = and(m16, !ex); // 007380
                        uint _t614 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v28))); // 007384
                        uint _t615 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 007388
                        uint _t616 = asuint(fsub(1.0f, asfloat(v25))); // 00738c
                        uint _t617 = asuint(fsub(asfloat(_t614), asfloat(v26))); // 007390
                        m2 = and(ex, (abs(asfloat(_t617)) < asfloat(_t615))); // 007394
                        uint _t618 = select(m2, _t616, 0x3f800000u); // 00739c
                        v25 = select(ex, _t616, v25);
                        v26 = select(ex, _t617, v26);
                        v27 = select(ex, _t618, v27);
                        v28 = select(ex, _t614, v28);
                        ex = m16; // 0073a4
                        v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 0073a8
                        v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 0073ac
                        v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 0073b0
                        v25 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 0073b4
                        s16 = 0x000001b6u; // 0073b8
                        s17 = 0x00c00000u; // 0073bc
                        v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 0073c4
                        s18 = 0x14000000u; // 0073cc
                        v22 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v19))); // 0073d0
                        s19 = 0x00000000u; // 0073d8
                        v6 = asuint(mul_legacy(asfloat(v6), asfloat(v27))); // 0073dc
                        v27 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 0073e0
                        { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v22), asfloat(v26)), 0.0f); v28 = asuint(t.x); } // 0073e4
                        v22 = asuint(fadd(asfloat(v7), asfloat(v17))); // 0073f0
                        v26 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 0073f4
                        v17 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v22))); // 0073f8
                        m2 = (0.0f > asfloat(v28)); // 007404
                        v18 = (0x7fffffffu & v28); // 00740c
                        m16 = or(m0, m2); // 007414
                        v29 = select(m16, 0x3f800000u, 0x00000000u); // 007418
                        m16 = true; // 007420
                        v7 = asuint(mul_legacy(asfloat(v29), asfloat(v16))); // 007424
                        v7 = select(m2, v12, v7); // 007428
                        ex = (0xffffffffu == v15); // 007430
                        uint _t619 = asuint(fadd(asfloat(s59), 1.0f)); // 007438
                        uint _t620 = select(m2, v14, v20); // 007440
                        m18 = ex; // 007448
                        uint _t621 = asuint(fsub(asfloat(_t619), asfloat(v18))); // 00744c
                        uint _t622 = asuint(fsub(asfloat(_t619), asfloat(v17))); // 007450
                        uint _t623 = 0x3f800000u; // 007454
                        uint _t624 = asuint(mul_legacy(asfloat(_t620), asfloat(_t621))); // 007458
                        v28 = select(ex, _t623, v28);
                        v29 = select(ex, _t624, v29);
                        v30 = select(ex, _t621, v30);
                        v31 = select(ex, _t622, v31);
                        ex = and(ex, (asfloat(_t622) < asfloat(_t624))); // 00745c
                        m2 = and(ex, (asfloat(v18) < asfloat(v17))); // 007460
                        uint _t625 = select(m2, 0x00000000u, 0xbf800000u); // 007468
                        uint _t626 = asuint(fmad(asfloat(v7), asfloat(_t625), 1.0f)); // 007470
                        v17 = select(ex, _t625, v17);
                        v28 = select(ex, _t626, v28);
                        ex = m18; // 007478
                        ex = and(m16, !ex); // 00747c
                        uint _t627 = asuint(fmad(asfloat(v13), asfloat(v27), asfloat(v17))); // 007480
                        uint _t628 = asuint(mul_legacy(asfloat(v13), asfloat(v27))); // 007484
                        uint _t629 = asuint(fsub(1.0f, asfloat(v7))); // 007488
                        uint _t630 = asuint(fsub(asfloat(_t627), asfloat(v18))); // 00748c
                        m2 = and(ex, (abs(asfloat(_t630)) < asfloat(_t628))); // 007490
                        uint _t631 = select(m2, _t629, 0x3f800000u); // 007498
                        v7 = select(ex, _t629, v7);
                        v17 = select(ex, _t630, v17);
                        v28 = select(ex, _t631, v28);
                        ex = m16; // 0074a0
                        v17 = asuint(fadd(asfloat(v19), asfloat(v25))); // 0074a4
                        v7 = asuint(fadd(asfloat(v21), asfloat(v24))); // 0074a8
                        v18 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 0074ac
                        v19 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 0074b0
                        s16 = 0x000001b6u; // 0074b4
                        s17 = 0x00c00000u; // 0074b8
                        s18 = 0x14000000u; // 0074c0
                        v24 = asuint(fmad(asfloat(v18), asfloat(v23), asfloat(v7))); // 0074c4
                        v21 = asuint(fmad(asfloat(v19), asfloat(v23), asfloat(v17))); // 0074cc
                        s19 = 0x00000000u; // 0074d4
                        v22 = asuint(fadd(asfloat(v22), asfloat(v26))); // 0074d8
                        { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v21), asfloat(v24)), 0.0f); v25 = asuint(t.x); } // 0074dc
                        v24 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 0074e8
                        m2 = (0.0f > asfloat(v25)); // 0074f0
                        v26 = (0x7fffffffu & v25); // 0074f8
                        m16 = or(m0, m2); // 007500
                        v21 = select(m16, 0x3f800000u, 0x00000000u); // 007504
                        m16 = true; // 00750c
                        v29 = asuint(mul_legacy(asfloat(v21), asfloat(v16))); // 007510
                        v21 = asuint(mul_legacy(asfloat(v6), asfloat(v28))); // 007514
                        v6 = asuint(mul_legacy(asfloat(v27), asfloat(v11))); // 007518
                        v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v22))); // 00751c
                        v25 = select(m2, v12, v29); // 007524
                        ex = (0xffffffffu == v15); // 00752c
                        uint _t632 = asuint(fadd(asfloat(s59), 1.0f)); // 007534
                        uint _t633 = select(m2, v14, v20); // 00753c
                        m18 = ex; // 007544
                        uint _t634 = asuint(fsub(asfloat(_t632), asfloat(v26))); // 007548
                        uint _t635 = asuint(fsub(asfloat(_t632), asfloat(v27))); // 00754c
                        uint _t636 = 0x3f800000u; // 007550
                        uint _t637 = asuint(mul_legacy(asfloat(_t633), asfloat(_t634))); // 007554
                        v28 = select(ex, _t636, v28);
                        v29 = select(ex, _t637, v29);
                        v30 = select(ex, _t634, v30);
                        v31 = select(ex, _t635, v31);
                        ex = and(ex, (asfloat(_t635) < asfloat(_t637))); // 007558
                        m2 = and(ex, (asfloat(v26) < asfloat(v27))); // 00755c
                        uint _t638 = select(m2, 0x00000000u, 0xbf800000u); // 007564
                        uint _t639 = asuint(fmad(asfloat(v25), asfloat(_t638), 1.0f)); // 00756c
                        v26 = select(ex, _t638, v26);
                        v28 = select(ex, _t639, v28);
                        ex = m18; // 007574
                        ex = and(m16, !ex); // 007578
                        uint _t640 = asuint(fmad(asfloat(v13), asfloat(v6), asfloat(v27))); // 00757c
                        uint _t641 = asuint(mul_legacy(asfloat(v13), asfloat(v6))); // 007580
                        uint _t642 = asuint(fsub(1.0f, asfloat(v25))); // 007584
                        uint _t643 = asuint(fsub(asfloat(_t640), asfloat(v26))); // 007588
                        m2 = and(ex, (abs(asfloat(_t643)) < asfloat(_t641))); // 00758c
                        uint _t644 = select(m2, _t642, 0x3f800000u); // 007594
                        v25 = select(ex, _t642, v25);
                        v26 = select(ex, _t643, v26);
                        v27 = select(ex, _t640, v27);
                        v28 = select(ex, _t644, v28);
                        ex = m16; // 00759c
                        v23 = asuint(mul_legacy(asfloat(v11), asfloat(v23))); // 0075a0
                        s16 = 0x000001b6u; // 0075a4
                        s17 = 0x00c00000u; // 0075a8
                        s18 = 0x14000000u; // 0075b0
                        s19 = 0x00000000u; // 0075b4
                        v18 = asuint(fmad(asfloat(v23), asfloat(v18), asfloat(v18))); // 0075b8
                        v19 = asuint(fmad(asfloat(v23), asfloat(v19), asfloat(v19))); // 0075bc
                        v24 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v24))); // 0075c0
                        v21 = asuint(mul_legacy(asfloat(v21), asfloat(v28))); // 0075c4
                        v18 = asuint(fadd(asfloat(v18), asfloat(v7))); // 0075c8
                        v17 = asuint(fadd(asfloat(v19), asfloat(v17))); // 0075cc
                        v7 = asuint(fadd(asfloat(v24), asfloat(v22))); // 0075d0
                        { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v17), asfloat(v18)), 0.0f); v17 = asuint(t.x); } // 0075d4
                        m16 = true; // 0075e0
                        m2 = (0.0f > asfloat(v17)); // 0075e8
                        v17 = (0x7fffffffu & v17); // 0075f0
                        m0 = or(m0, m2); // 0075f8
                        v18 = select(m0, 0x3f800000u, 0x00000000u); // 0075fc
                        v19 = asuint(mul_legacy(asfloat(v18), asfloat(v16))); // 007604
                        v12 = select(m2, v12, v19); // 007608
                        ex = (0xffffffffu == v15); // 007610
                        uint _t645 = asuint(fadd(asfloat(s59), 1.0f)); // 007618
                        uint _t646 = select(m2, v14, v20); // 007620
                        m2 = ex; // 007628
                        uint _t647 = asuint(fsub(asfloat(_t645), asfloat(v17))); // 00762c
                        uint _t648 = asuint(fsub(asfloat(_t645), asfloat(v7))); // 007630
                        uint _t649 = 0x3f800000u; // 007634
                        uint _t650 = asuint(mul_legacy(asfloat(_t646), asfloat(_t647))); // 007638
                        v6 = select(ex, _t649, v6);
                        v14 = select(ex, _t650, v14);
                        v15 = select(ex, _t647, v15);
                        v16 = select(ex, _t648, v16);
                        ex = and(ex, (asfloat(_t648) < asfloat(_t650))); // 00763c
                        m0 = and(ex, (asfloat(v17) < asfloat(v7))); // 007640
                        uint _t651 = select(m0, 0x00000000u, 0xbf800000u); // 007648
                        uint _t652 = asuint(fmad(asfloat(v12), asfloat(_t651), 1.0f)); // 007650
                        v6 = select(ex, _t652, v6);
                        ex = m2; // 007658
                        ex = and(m16, !ex); // 00765c
                        uint _t653 = asuint(mul_legacy(asfloat(v6), asfloat(v11))); // 007660
                        uint _t654 = asuint(fsub(1.0f, asfloat(v12))); // 007664
                        uint _t655 = asuint(fmad(asfloat(v13), asfloat(_t653), asfloat(v7))); // 007668
                        uint _t656 = asuint(mul_legacy(asfloat(v13), asfloat(_t653))); // 00766c
                        uint _t657 = asuint(fsub(asfloat(_t655), asfloat(v17))); // 007670
                        m0 = and(ex, (abs(asfloat(_t657)) < asfloat(_t656))); // 007674
                        uint _t658 = select(m0, _t654, 0x3f800000u); // 00767c
                        v6 = select(ex, _t658, v6);
                        v7 = select(ex, _t657, v7);
                        v11 = select(ex, _t654, v11);
                        ex = m16; // 007684
                        v6 = asuint(mul_legacy(asfloat(v21), asfloat(v6))); // 007688
                    }
                    ex = and(m6, !ex); // 00768c
                    b_7690 = ex; // 007690
                    if (b_7690) {
                        m0 = true; // 007694
                        ex = (0xffffffffu == v15); // 007698
                        uint _t659 = asuint(fadd(asfloat(s59), 1.0f)); // 0076a0
                        uint _t660 = select(vcc, v14, v20); // 0076a8
                        m2 = ex; // 0076ac
                        uint _t661 = asuint(fsub(asfloat(_t659), asfloat(v28))); // 0076b0
                        uint _t662 = asuint(fsub(asfloat(_t659), asfloat(v27))); // 0076b4
                        uint _t663 = 0x3f800000u; // 0076b8
                        uint _t664 = asuint(mul_legacy(asfloat(_t660), asfloat(_t661))); // 0076bc
                        v17 = select(ex, _t663, v17);
                        v30 = select(ex, _t664, v30);
                        v31 = select(ex, _t661, v31);
                        v32 = select(ex, _t662, v32);
                        ex = and(ex, (asfloat(_t662) < asfloat(_t664))); // 0076c0
                        vcc = and(ex, (asfloat(v28) < asfloat(v27))); // 0076c4
                        uint _t665 = select(vcc, 0x00000000u, 0xbf800000u); // 0076c8
                        uint _t666 = asuint(fmad(asfloat(_t665), asfloat(v29), 1.0f)); // 0076d0
                        v17 = select(ex, _t666, v17);
                        ex = m2; // 0076d8
                        ex = and(m0, !ex); // 0076dc
                        uint _t667 = asuint(fmad(asfloat(v13), asfloat(v22), asfloat(v27))); // 0076e0
                        uint _t668 = asuint(mul_legacy(asfloat(v13), asfloat(v22))); // 0076e4
                        uint _t669 = asuint(fsub(asfloat(_t667), asfloat(v28))); // 0076e8
                        uint _t670 = asuint(fsub(1.0f, asfloat(v29))); // 0076ec
                        vcc = and(ex, (abs(asfloat(_t669)) < asfloat(_t668))); // 0076f0
                        uint _t671 = select(vcc, _t670, 0x3f800000u); // 0076f8
                        v17 = select(ex, _t671, v17);
                        v27 = select(ex, _t669, v27);
                        v28 = select(ex, _t670, v28);
                        ex = m0; // 0076fc
                        v27 = asuint(fadd(asfloat(v6), asfloat(v26))); // 007700
                        v26 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 007704
                        v28 = asuint(fadd(asfloat(v7), asfloat(v24))); // 007708
                        v29 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 00770c
                        s0 = 0x000001b6u; // 007710
                        s1 = 0x00c00000u; // 007714
                        v6 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v27))); // 00771c
                        s2 = 0x14000000u; // 007724
                        v7 = asuint(fmad(asfloat(v29), asfloat(v23), asfloat(v28))); // 007728
                        s3 = 0x00000000u; // 007730
                        v24 = asuint(fadd(asfloat(v25), asfloat(v21))); // 007734
                        v30 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 007738
                        { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v6), asfloat(v7)), 0.0f); v7 = asuint(t.x); } // 00773c
                        v6 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 007744
                        m0 = true; // 007748
                        v22 = asuint(fmad(asfloat(v30), asfloat(v23), asfloat(v24))); // 00774c
                        vcc = (0.0f > asfloat(v7)); // 007758
                        v21 = (0x7fffffffu & v7); // 00775c
                        v7 = select(vcc, v12, v16); // 007764
                        ex = (0xffffffffu == v15); // 007768
                        uint _t672 = asuint(fadd(asfloat(s59), 1.0f)); // 007770
                        uint _t673 = select(vcc, v14, v20); // 007778
                        m2 = ex; // 00777c
                        uint _t674 = asuint(fsub(asfloat(_t672), asfloat(v21))); // 007780
                        uint _t675 = asuint(fsub(asfloat(_t672), asfloat(v22))); // 007784
                        uint _t676 = asuint(mul_legacy(asfloat(_t673), asfloat(_t674))); // 007788
                        uint _t677 = 0x3f800000u; // 00778c
                        v25 = select(ex, _t675, v25);
                        v31 = select(ex, _t677, v31);
                        v32 = select(ex, _t676, v32);
                        ex = and(ex, (asfloat(_t675) < asfloat(_t676))); // 007790
                        vcc = and(ex, (asfloat(v21) < asfloat(v22))); // 007794
                        uint _t678 = select(vcc, 0x00000000u, 0xbf800000u); // 007798
                        uint _t679 = asuint(fmad(asfloat(_t678), asfloat(v7), 1.0f)); // 0077a0
                        v21 = select(ex, _t678, v21);
                        v31 = select(ex, _t679, v31);
                        ex = m2; // 0077a8
                        ex = and(m0, !ex); // 0077ac
                        uint _t680 = asuint(fmad(asfloat(v13), asfloat(v6), asfloat(v22))); // 0077b0
                        uint _t681 = asuint(mul_legacy(asfloat(v13), asfloat(v6))); // 0077b4
                        uint _t682 = asuint(fsub(1.0f, asfloat(v7))); // 0077b8
                        uint _t683 = asuint(fsub(asfloat(_t680), asfloat(v21))); // 0077bc
                        vcc = and(ex, (abs(asfloat(_t683)) < asfloat(_t681))); // 0077c0
                        uint _t684 = select(vcc, _t682, 0x3f800000u); // 0077c8
                        v7 = select(ex, _t682, v7);
                        v22 = select(ex, _t683, v22);
                        v25 = select(ex, _t681, v25);
                        v31 = select(ex, _t684, v31);
                        ex = m0; // 0077cc
                        v7 = asuint(fadd(asfloat(v27), asfloat(v26))); // 0077d0
                        v21 = asuint(fadd(asfloat(v28), asfloat(v29))); // 0077d4
                        v25 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 0077d8
                        v27 = asuint(mul_legacy(asfloat(v29), asfloat(v11))); // 0077dc
                        s0 = 0x000001b6u; // 0077e0
                        s1 = 0x00c00000u; // 0077e4
                        s2 = 0x14000000u; // 0077ec
                        v22 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v7))); // 0077f0
                        v26 = asuint(fmad(asfloat(v27), asfloat(v23), asfloat(v21))); // 0077f8
                        s3 = 0x00000000u; // 007800
                        v28 = asuint(mul_legacy(asfloat(v30), asfloat(v11))); // 007804
                        v29 = asuint(mul_legacy(asfloat(v6), asfloat(v11))); // 007808
                        { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v22), asfloat(v26)), 0.0f); v26 = asuint(t.x); } // 00780c
                        v22 = asuint(fadd(asfloat(v24), asfloat(v30))); // 007818
                        v24 = asuint(mul_legacy(asfloat(v31), asfloat(v17))); // 00781c
                        m0 = true; // 007820
                        v17 = asuint(fmad(asfloat(v28), asfloat(v23), asfloat(v22))); // 007824
                        vcc = (0.0f > asfloat(v26)); // 007830
                        v26 = (0x7fffffffu & v26); // 007834
                        v6 = select(vcc, v12, v16); // 00783c
                        ex = (0xffffffffu == v15); // 007840
                        uint _t685 = asuint(fadd(asfloat(s59), 1.0f)); // 007848
                        uint _t686 = select(vcc, v14, v20); // 007850
                        m2 = ex; // 007854
                        uint _t687 = asuint(fsub(asfloat(_t685), asfloat(v26))); // 007858
                        uint _t688 = asuint(fsub(asfloat(_t685), asfloat(v17))); // 00785c
                        uint _t689 = 0x3f800000u; // 007860
                        uint _t690 = asuint(mul_legacy(asfloat(_t686), asfloat(_t687))); // 007864
                        v30 = select(ex, _t689, v30);
                        v31 = select(ex, _t690, v31);
                        v32 = select(ex, _t687, v32);
                        v33 = select(ex, _t688, v33);
                        ex = and(ex, (asfloat(_t688) < asfloat(_t690))); // 007868
                        vcc = and(ex, (asfloat(v26) < asfloat(v17))); // 00786c
                        uint _t691 = select(vcc, 0x00000000u, 0xbf800000u); // 007870
                        uint _t692 = asuint(fmad(asfloat(_t691), asfloat(v6), 1.0f)); // 007878
                        v17 = select(ex, _t691, v17);
                        v30 = select(ex, _t692, v30);
                        ex = m2; // 007880
                        ex = and(m0, !ex); // 007884
                        uint _t693 = asuint(fmad(asfloat(v13), asfloat(v29), asfloat(v17))); // 007888
                        uint _t694 = asuint(mul_legacy(asfloat(v13), asfloat(v29))); // 00788c
                        uint _t695 = asuint(fsub(1.0f, asfloat(v6))); // 007890
                        uint _t696 = asuint(fsub(asfloat(_t693), asfloat(v26))); // 007894
                        vcc = and(ex, (abs(asfloat(_t696)) < asfloat(_t694))); // 007898
                        uint _t697 = select(vcc, _t695, 0x3f800000u); // 0078a0
                        v6 = select(ex, _t695, v6);
                        v17 = select(ex, _t696, v17);
                        v30 = select(ex, _t697, v30);
                        ex = m0; // 0078a4
                        v6 = asuint(fadd(asfloat(v7), asfloat(v25))); // 0078a8
                        v26 = asuint(fadd(asfloat(v21), asfloat(v27))); // 0078ac
                        v7 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 0078b0
                        v17 = asuint(mul_legacy(asfloat(v27), asfloat(v11))); // 0078b4
                        s0 = 0x000001b6u; // 0078b8
                        s1 = 0x00c00000u; // 0078bc
                        s2 = 0x14000000u; // 0078c4
                        v21 = asuint(fmad(asfloat(v7), asfloat(v23), asfloat(v6))); // 0078c8
                        v25 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v26))); // 0078d0
                        s3 = 0x00000000u; // 0078d8
                        v27 = asuint(mul_legacy(asfloat(v24), asfloat(v30))); // 0078dc
                        v24 = asuint(mul_legacy(asfloat(v29), asfloat(v11))); // 0078e0
                        { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v21), asfloat(v25)), 0.0f); v25 = asuint(t.x); } // 0078e4
                        v21 = asuint(fadd(asfloat(v22), asfloat(v28))); // 0078f0
                        v22 = asuint(mul_legacy(asfloat(v28), asfloat(v11))); // 0078f4
                        m0 = true; // 0078f8
                        v29 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v21))); // 0078fc
                        vcc = (0.0f > asfloat(v25)); // 007908
                        v30 = (0x7fffffffu & v25); // 00790c
                        v25 = select(vcc, v12, v16); // 007914
                        ex = (0xffffffffu == v15); // 007918
                        uint _t698 = asuint(fadd(asfloat(s59), 1.0f)); // 007920
                        uint _t699 = select(vcc, v14, v20); // 007928
                        m2 = ex; // 00792c
                        uint _t700 = asuint(fsub(asfloat(_t698), asfloat(v30))); // 007930
                        uint _t701 = asuint(fsub(asfloat(_t698), asfloat(v29))); // 007934
                        uint _t702 = 0x3f800000u; // 007938
                        uint _t703 = asuint(mul_legacy(asfloat(_t699), asfloat(_t700))); // 00793c
                        v28 = select(ex, _t702, v28);
                        v31 = select(ex, _t703, v31);
                        v32 = select(ex, _t700, v32);
                        v33 = select(ex, _t701, v33);
                        ex = and(ex, (asfloat(_t701) < asfloat(_t703))); // 007940
                        vcc = and(ex, (asfloat(v30) < asfloat(v29))); // 007944
                        uint _t704 = select(vcc, 0x00000000u, 0xbf800000u); // 007948
                        uint _t705 = asuint(fmad(asfloat(_t704), asfloat(v25), 1.0f)); // 007950
                        v28 = select(ex, _t705, v28);
                        ex = m2; // 007958
                        ex = and(m0, !ex); // 00795c
                        uint _t706 = asuint(fmad(asfloat(v13), asfloat(v24), asfloat(v29))); // 007960
                        uint _t707 = asuint(mul_legacy(asfloat(v13), asfloat(v24))); // 007964
                        uint _t708 = asuint(fsub(1.0f, asfloat(v25))); // 007968
                        uint _t709 = asuint(fsub(asfloat(_t706), asfloat(v30))); // 00796c
                        vcc = and(ex, (abs(asfloat(_t709)) < asfloat(_t707))); // 007970
                        uint _t710 = select(vcc, _t708, 0x3f800000u); // 007978
                        v25 = select(ex, _t708, v25);
                        v28 = select(ex, _t710, v28);
                        v29 = select(ex, _t709, v29);
                        ex = m0; // 00797c
                        v25 = asuint(fadd(asfloat(v6), asfloat(v7))); // 007988
                        v26 = asuint(fadd(asfloat(v26), asfloat(v17))); // 00798c
                        s0 = 0x000001b6u; // 007990
                        s1 = 0x00c00000u; // 007994
                        s2 = 0x14000000u; // 00799c
                        v6 = asuint(fsub(asfloat(v18), asfloat(v25))); // 0079a0
                        v18 = asuint(fsub(asfloat(v19), asfloat(v26))); // 0079a4
                        s3 = 0x00000000u; // 0079a8
                        v19 = asuint(fmad(asfloat(v6), asfloat(v23), asfloat(v25))); // 0079ac
                        v18 = asuint(fmad(asfloat(v18), asfloat(v23), asfloat(v26))); // 0079b4
                        { float4 t = tex(s_0_540).SampleLevel(samp_4, float2(asfloat(v19), asfloat(v18)), 0.0f); v6 = asuint(t.x); } // 0079c0
                        vcc = (0.0f > asfloat(v6)); // 0079d0
                        v6 = asuint(mul_legacy(asfloat(v27), asfloat(v28))); // 0079d4
                        if (vcc) wave_flags[4u + (gi >> 6u)] = 1u; // 0079d8
                    }
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync(); // 0079d8 console 64-lane s_bcnt1
    if (b_7690) {
        scc = (wave_flags[4u + (gi >> 6u)] != 0u); // 0079d8
        if (scc) { // 0079dc
            v27 = asuint(fmul(asfloat(v11), asfloat(v17))); // 0079e0
            v28 = asuint(fmul(asfloat(v11), asfloat(v7))); // 0079e4
            v19 = asuint(fadd(asfloat(v21), asfloat(v22))); // 0079e8
            v21 = asuint(fmul(asfloat(v11), asfloat(v22))); // 0079ec
            v18 = asuint(fmad(asfloat(v27), asfloat(v23), asfloat(v26))); // 0079f0
            v17 = asuint(fmad(asfloat(v28), asfloat(v23), asfloat(v25))); // 0079f8
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v17), asfloat(v18)), 0.0f); v17 = asuint(t.x); } // 007a00
            v18 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 007a08
            m0 = true; // 007a10
            vcc = (0.0f > asfloat(v17)); // 007a18
            v22 = (0x7fffffffu & v17); // 007a1c
            v7 = select(vcc, 0x3f800000u, 0x00000000u); // 007a24
            v29 = asuint(mul_legacy(asfloat(v7), asfloat(v16))); // 007a2c
            v7 = asuint(fmul(asfloat(v11), asfloat(v24))); // 007a30
            v17 = select(vcc, v12, v29); // 007a34
            ex = (0xffffffffu == v15); // 007a38
            uint _t711 = asuint(fadd(asfloat(s59), 1.0f)); // 007a40
            uint _t712 = select(vcc, v14, v20); // 007a48
            m2 = ex; // 007a4c
            uint _t713 = asuint(fsub(asfloat(_t711), asfloat(v22))); // 007a50
            uint _t714 = asuint(fsub(asfloat(_t711), asfloat(v18))); // 007a54
            uint _t715 = asuint(mul_legacy(asfloat(_t712), asfloat(_t713))); // 007a58
            uint _t716 = 0x3f800000u; // 007a5c
            v24 = select(ex, _t714, v24);
            v29 = select(ex, _t716, v29);
            v30 = select(ex, _t715, v30);
            ex = and(ex, (asfloat(_t714) < asfloat(_t715))); // 007a60
            vcc = and(ex, (asfloat(v22) < asfloat(v18))); // 007a64
            uint _t717 = select(vcc, 0x00000000u, 0xbf800000u); // 007a68
            uint _t718 = asuint(fmad(asfloat(v17), asfloat(_t717), 1.0f)); // 007a70
            v18 = select(ex, _t717, v18);
            v29 = select(ex, _t718, v29);
            ex = m2; // 007a78
            ex = and(m0, !ex); // 007a7c
            uint _t719 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v18))); // 007a80
            uint _t720 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 007a84
            uint _t721 = asuint(fsub(1.0f, asfloat(v17))); // 007a88
            uint _t722 = asuint(fsub(asfloat(_t719), asfloat(v22))); // 007a8c
            vcc = and(ex, (abs(asfloat(_t722)) < asfloat(_t720))); // 007a90
            uint _t723 = select(vcc, _t721, 0x3f800000u); // 007a98
            v17 = select(ex, _t721, v17);
            v18 = select(ex, _t722, v18);
            v24 = select(ex, _t720, v24);
            v29 = select(ex, _t723, v29);
            ex = m0; // 007a9c
            v17 = asuint(fadd(asfloat(v25), asfloat(v28))); // 007aa0
            v24 = asuint(fmul(asfloat(v11), asfloat(v28))); // 007aa4
            v18 = asuint(fadd(asfloat(v26), asfloat(v27))); // 007aa8
            v22 = asuint(fmul(asfloat(v11), asfloat(v27))); // 007aac
            s0 = 0x000001b6u; // 007ab0
            s1 = 0x00c00000u; // 007ab4
            v25 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 007abc
            s2 = 0x14000000u; // 007ac4
            v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 007ac8
            s3 = 0x00000000u; // 007ad0
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 007ad4
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 007ad8
            v6 = asuint(mul_legacy(asfloat(v29), asfloat(v6))); // 007adc
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v25), asfloat(v26)), 0.0f); v25 = asuint(t.x); } // 007ae0
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 007aec
            m0 = true; // 007af0
            vcc = (0.0f > asfloat(v25)); // 007af8
            v28 = (0x7fffffffu & v25); // 007afc
            v26 = select(vcc, 0x3f800000u, 0x00000000u); // 007b04
            v27 = asuint(mul_legacy(asfloat(v26), asfloat(v16))); // 007b0c
            v26 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 007b10
            v27 = select(vcc, v12, v27); // 007b18
            ex = (0xffffffffu == v15); // 007b1c
            uint _t724 = asuint(fadd(asfloat(s59), 1.0f)); // 007b24
            uint _t725 = select(vcc, v14, v20); // 007b2c
            m2 = ex; // 007b30
            uint _t726 = asuint(fsub(asfloat(_t724), asfloat(v28))); // 007b34
            uint _t727 = asuint(fsub(asfloat(_t724), asfloat(v26))); // 007b38
            uint _t728 = 0x3f800000u; // 007b3c
            uint _t729 = asuint(mul_legacy(asfloat(_t725), asfloat(_t726))); // 007b40
            v25 = select(ex, _t728, v25);
            v29 = select(ex, _t729, v29);
            v30 = select(ex, _t726, v30);
            v31 = select(ex, _t727, v31);
            ex = and(ex, (asfloat(_t727) < asfloat(_t729))); // 007b44
            vcc = and(ex, (asfloat(v28) < asfloat(v26))); // 007b48
            uint _t730 = select(vcc, 0x00000000u, 0xbf800000u); // 007b4c
            uint _t731 = asuint(fmad(asfloat(v27), asfloat(_t730), 1.0f)); // 007b54
            v25 = select(ex, _t731, v25);
            ex = m2; // 007b5c
            ex = and(m0, !ex); // 007b60
            uint _t732 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v26))); // 007b64
            uint _t733 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 007b68
            uint _t734 = asuint(fsub(1.0f, asfloat(v27))); // 007b6c
            uint _t735 = asuint(fsub(asfloat(_t732), asfloat(v28))); // 007b70
            vcc = and(ex, (abs(asfloat(_t735)) < asfloat(_t733))); // 007b74
            uint _t736 = select(vcc, _t734, 0x3f800000u); // 007b7c
            v25 = select(ex, _t736, v25);
            v26 = select(ex, _t735, v26);
            v27 = select(ex, _t734, v27);
            ex = m0; // 007b80
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 007b84
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 007b88
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 007b8c
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 007b90
            s0 = 0x000001b6u; // 007b94
            s1 = 0x00c00000u; // 007b98
            s2 = 0x14000000u; // 007ba0
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 007ba4
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 007bac
            s3 = 0x00000000u; // 007bb4
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 007bb8
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 007bbc
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 007bc0
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 007bc4
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 007bd0
            m0 = true; // 007bd4
            v28 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 007bd8
            vcc = (0.0f > asfloat(v26)); // 007be4
            v27 = select(vcc, 0x3f800000u, 0x00000000u); // 007be8
            v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 007bf0
            v27 = (0x7fffffffu & v26); // 007bf4
            v26 = select(vcc, v12, v29); // 007bfc
            ex = (0xffffffffu == v15); // 007c00
            uint _t737 = asuint(fadd(asfloat(s59), 1.0f)); // 007c08
            uint _t738 = select(vcc, v14, v20); // 007c10
            m2 = ex; // 007c14
            uint _t739 = asuint(fsub(asfloat(_t737), asfloat(v27))); // 007c18
            uint _t740 = asuint(fsub(asfloat(_t737), asfloat(v28))); // 007c1c
            uint _t741 = 0x3f800000u; // 007c20
            uint _t742 = asuint(mul_legacy(asfloat(_t738), asfloat(_t739))); // 007c24
            v25 = select(ex, _t741, v25);
            v29 = select(ex, _t742, v29);
            v30 = select(ex, _t739, v30);
            v31 = select(ex, _t740, v31);
            ex = and(ex, (asfloat(_t740) < asfloat(_t742))); // 007c28
            vcc = and(ex, (asfloat(v27) < asfloat(v28))); // 007c2c
            uint _t743 = select(vcc, 0x00000000u, 0xbf800000u); // 007c30
            uint _t744 = asuint(fmad(asfloat(v26), asfloat(_t743), 1.0f)); // 007c38
            v25 = select(ex, _t744, v25);
            ex = m2; // 007c40
            ex = and(m0, !ex); // 007c44
            uint _t745 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v28))); // 007c48
            uint _t746 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 007c4c
            uint _t747 = asuint(fsub(1.0f, asfloat(v26))); // 007c50
            uint _t748 = asuint(fsub(asfloat(_t745), asfloat(v27))); // 007c54
            vcc = and(ex, (abs(asfloat(_t748)) < asfloat(_t746))); // 007c58
            uint _t749 = select(vcc, _t747, 0x3f800000u); // 007c60
            v25 = select(ex, _t749, v25);
            v26 = select(ex, _t747, v26);
            v27 = select(ex, _t748, v27);
            v28 = select(ex, _t745, v28);
            ex = m0; // 007c64
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 007c68
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 007c6c
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 007c70
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 007c74
            s0 = 0x000001b6u; // 007c78
            s1 = 0x00c00000u; // 007c7c
            s2 = 0x14000000u; // 007c84
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 007c88
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 007c90
            s3 = 0x00000000u; // 007c98
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 007c9c
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 007ca0
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 007ca4
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 007ca8
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 007cb4
            m0 = true; // 007cb8
            vcc = (0.0f > asfloat(v26)); // 007cc0
            v28 = (0x7fffffffu & v26); // 007cc4
            v27 = select(vcc, 0x3f800000u, 0x00000000u); // 007ccc
            v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 007cd4
            v27 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 007cd8
            v26 = select(vcc, v12, v29); // 007ce0
            ex = (0xffffffffu == v15); // 007ce4
            uint _t750 = asuint(fadd(asfloat(s59), 1.0f)); // 007cec
            uint _t751 = select(vcc, v14, v20); // 007cf4
            m2 = ex; // 007cf8
            uint _t752 = asuint(fsub(asfloat(_t750), asfloat(v28))); // 007cfc
            uint _t753 = asuint(fsub(asfloat(_t750), asfloat(v27))); // 007d00
            uint _t754 = 0x3f800000u; // 007d04
            uint _t755 = asuint(mul_legacy(asfloat(_t751), asfloat(_t752))); // 007d08
            v25 = select(ex, _t754, v25);
            v29 = select(ex, _t755, v29);
            v30 = select(ex, _t752, v30);
            v31 = select(ex, _t753, v31);
            ex = and(ex, (asfloat(_t753) < asfloat(_t755))); // 007d0c
            vcc = and(ex, (asfloat(v28) < asfloat(v27))); // 007d10
            uint _t756 = select(vcc, 0x00000000u, 0xbf800000u); // 007d14
            uint _t757 = asuint(fmad(asfloat(v26), asfloat(_t756), 1.0f)); // 007d1c
            v25 = select(ex, _t757, v25);
            ex = m2; // 007d24
            ex = and(m0, !ex); // 007d28
            uint _t758 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v27))); // 007d2c
            uint _t759 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 007d30
            uint _t760 = asuint(fsub(1.0f, asfloat(v26))); // 007d34
            uint _t761 = asuint(fsub(asfloat(_t758), asfloat(v28))); // 007d38
            vcc = and(ex, (abs(asfloat(_t761)) < asfloat(_t759))); // 007d3c
            uint _t762 = select(vcc, _t760, 0x3f800000u); // 007d44
            v25 = select(ex, _t762, v25);
            v26 = select(ex, _t760, v26);
            v27 = select(ex, _t761, v27);
            ex = m0; // 007d48
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 007d4c
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 007d50
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 007d54
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 007d58
            s0 = 0x000001b6u; // 007d5c
            s1 = 0x00c00000u; // 007d60
            s2 = 0x14000000u; // 007d68
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 007d6c
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 007d74
            s3 = 0x00000000u; // 007d7c
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 007d80
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 007d84
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 007d88
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 007d8c
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 007d98
            m0 = true; // 007d9c
            v28 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 007da0
            vcc = (0.0f > asfloat(v26)); // 007dac
            v27 = select(vcc, 0x3f800000u, 0x00000000u); // 007db0
            v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 007db8
            v27 = (0x7fffffffu & v26); // 007dbc
            v26 = select(vcc, v12, v29); // 007dc4
            ex = (0xffffffffu == v15); // 007dc8
            uint _t763 = asuint(fadd(asfloat(s59), 1.0f)); // 007dd0
            uint _t764 = select(vcc, v14, v20); // 007dd8
            m2 = ex; // 007ddc
            uint _t765 = asuint(fsub(asfloat(_t763), asfloat(v27))); // 007de0
            uint _t766 = asuint(fsub(asfloat(_t763), asfloat(v28))); // 007de4
            uint _t767 = 0x3f800000u; // 007de8
            uint _t768 = asuint(mul_legacy(asfloat(_t764), asfloat(_t765))); // 007dec
            v25 = select(ex, _t767, v25);
            v29 = select(ex, _t768, v29);
            v30 = select(ex, _t765, v30);
            v31 = select(ex, _t766, v31);
            ex = and(ex, (asfloat(_t766) < asfloat(_t768))); // 007df0
            vcc = and(ex, (asfloat(v27) < asfloat(v28))); // 007df4
            uint _t769 = select(vcc, 0x00000000u, 0xbf800000u); // 007df8
            uint _t770 = asuint(fmad(asfloat(v26), asfloat(_t769), 1.0f)); // 007e00
            v25 = select(ex, _t770, v25);
            ex = m2; // 007e08
            ex = and(m0, !ex); // 007e0c
            uint _t771 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v28))); // 007e10
            uint _t772 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 007e14
            uint _t773 = asuint(fsub(1.0f, asfloat(v26))); // 007e18
            uint _t774 = asuint(fsub(asfloat(_t771), asfloat(v27))); // 007e1c
            vcc = and(ex, (abs(asfloat(_t774)) < asfloat(_t772))); // 007e20
            uint _t775 = select(vcc, _t773, 0x3f800000u); // 007e28
            v25 = select(ex, _t775, v25);
            v26 = select(ex, _t773, v26);
            v27 = select(ex, _t774, v27);
            v28 = select(ex, _t771, v28);
            ex = m0; // 007e2c
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 007e30
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 007e34
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 007e38
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 007e3c
            s0 = 0x000001b6u; // 007e40
            s1 = 0x00c00000u; // 007e44
            s2 = 0x14000000u; // 007e4c
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 007e50
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 007e58
            s3 = 0x00000000u; // 007e60
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 007e64
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 007e68
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 007e6c
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 007e70
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 007e7c
            m0 = true; // 007e80
            vcc = (0.0f > asfloat(v26)); // 007e88
            v28 = (0x7fffffffu & v26); // 007e8c
            v27 = select(vcc, 0x3f800000u, 0x00000000u); // 007e94
            v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 007e9c
            v27 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 007ea0
            v25 = select(vcc, v12, v29); // 007ea8
            ex = (0xffffffffu == v15); // 007eac
            uint _t776 = asuint(fadd(asfloat(s59), 1.0f)); // 007eb4
            uint _t777 = select(vcc, v14, v20); // 007ebc
            m2 = ex; // 007ec0
            uint _t778 = asuint(fsub(asfloat(_t776), asfloat(v28))); // 007ec4
            uint _t779 = asuint(fsub(asfloat(_t776), asfloat(v27))); // 007ec8
            uint _t780 = 0x3f800000u; // 007ecc
            uint _t781 = asuint(mul_legacy(asfloat(_t777), asfloat(_t778))); // 007ed0
            v26 = select(ex, _t780, v26);
            v29 = select(ex, _t781, v29);
            v30 = select(ex, _t778, v30);
            v31 = select(ex, _t779, v31);
            ex = and(ex, (asfloat(_t779) < asfloat(_t781))); // 007ed4
            vcc = and(ex, (asfloat(v28) < asfloat(v27))); // 007ed8
            uint _t782 = select(vcc, 0x00000000u, 0xbf800000u); // 007edc
            uint _t783 = asuint(fmad(asfloat(v25), asfloat(_t782), 1.0f)); // 007ee4
            v26 = select(ex, _t783, v26);
            ex = m2; // 007eec
            ex = and(m0, !ex); // 007ef0
            uint _t784 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v27))); // 007ef4
            uint _t785 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 007ef8
            uint _t786 = asuint(fsub(1.0f, asfloat(v25))); // 007efc
            uint _t787 = asuint(fsub(asfloat(_t784), asfloat(v28))); // 007f00
            vcc = and(ex, (abs(asfloat(_t787)) < asfloat(_t785))); // 007f04
            uint _t788 = select(vcc, _t786, 0x3f800000u); // 007f0c
            v25 = select(ex, _t786, v25);
            v26 = select(ex, _t788, v26);
            v27 = select(ex, _t787, v27);
            ex = m0; // 007f10
            v25 = asuint(fadd(asfloat(v17), asfloat(v24))); // 007f14
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 007f18
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 007f1c
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 007f20
            s0 = 0x000001b6u; // 007f24
            s1 = 0x00c00000u; // 007f28
            s2 = 0x14000000u; // 007f30
            v17 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v25))); // 007f34
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 007f3c
            s3 = 0x00000000u; // 007f44
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 007f48
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 007f4c
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v17), asfloat(v27)), 0.0f); v27 = asuint(t.x); } // 007f50
            m0 = true; // 007f60
            vcc = (0.0f > asfloat(v27)); // 007f68
            v28 = (0x7fffffffu & v27); // 007f6c
            v17 = select(vcc, 0x3f800000u, 0x00000000u); // 007f74
            v29 = asuint(mul_legacy(asfloat(v17), asfloat(v16))); // 007f7c
            v17 = asuint(mul_legacy(asfloat(v26), asfloat(v6))); // 007f80
            v6 = asuint(fmul(asfloat(v11), asfloat(v7))); // 007f84
            v26 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 007f88
            v27 = select(vcc, v12, v29); // 007f90
            ex = (0xffffffffu == v15); // 007f94
            uint _t789 = asuint(fadd(asfloat(s59), 1.0f)); // 007f9c
            uint _t790 = select(vcc, v14, v20); // 007fa4
            m2 = ex; // 007fa8
            uint _t791 = asuint(fsub(asfloat(_t789), asfloat(v28))); // 007fac
            uint _t792 = asuint(fsub(asfloat(_t789), asfloat(v26))); // 007fb0
            uint _t793 = 0x3f800000u; // 007fb4
            uint _t794 = asuint(mul_legacy(asfloat(_t790), asfloat(_t791))); // 007fb8
            v7 = select(ex, _t793, v7);
            v29 = select(ex, _t794, v29);
            v30 = select(ex, _t791, v30);
            v31 = select(ex, _t792, v31);
            ex = and(ex, (asfloat(_t792) < asfloat(_t794))); // 007fbc
            vcc = and(ex, (asfloat(v28) < asfloat(v26))); // 007fc0
            uint _t795 = select(vcc, 0x00000000u, 0xbf800000u); // 007fc4
            uint _t796 = asuint(fmad(asfloat(v27), asfloat(_t795), 1.0f)); // 007fcc
            v7 = select(ex, _t796, v7);
            ex = m2; // 007fd4
            ex = and(m0, !ex); // 007fd8
            uint _t797 = asuint(fmad(asfloat(v6), asfloat(v13), asfloat(v26))); // 007fdc
            uint _t798 = asuint(mul_legacy(asfloat(v6), asfloat(v13))); // 007fe0
            uint _t799 = asuint(fsub(1.0f, asfloat(v27))); // 007fe4
            uint _t800 = asuint(fsub(asfloat(_t797), asfloat(v28))); // 007fe8
            vcc = and(ex, (abs(asfloat(_t800)) < asfloat(_t798))); // 007fec
            uint _t801 = select(vcc, _t799, 0x3f800000u); // 007ff4
            v7 = select(ex, _t801, v7);
            v26 = select(ex, _t800, v26);
            v27 = select(ex, _t799, v27);
            ex = m0; // 007ff8
            v25 = asuint(fadd(asfloat(v25), asfloat(v24))); // 007ffc
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 008000
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 008004
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 008008
            s0 = 0x000001b6u; // 00800c
            s1 = 0x00c00000u; // 008010
            s2 = 0x14000000u; // 008018
            v25 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v25))); // 00801c
            v18 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 008020
            s3 = 0x00000000u; // 008024
            v7 = asuint(mul_legacy(asfloat(v7), asfloat(v17))); // 008028
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v25), asfloat(v18)), 0.0f); v22 = asuint(t.x); } // 00802c
            v18 = asuint(fadd(asfloat(v19), asfloat(v21))); // 008038
            v19 = asuint(fmul(asfloat(v11), asfloat(v21))); // 00803c
            m0 = true; // 008040
            v18 = asuint(fmad(asfloat(v19), asfloat(v23), asfloat(v18))); // 008044
            vcc = (0.0f > asfloat(v22)); // 00804c
            v24 = select(vcc, 0x3f800000u, 0x00000000u); // 008050
            v21 = asuint(mul_legacy(asfloat(v24), asfloat(v16))); // 008058
            v16 = (0x7fffffffu & v22); // 00805c
            v12 = select(vcc, v12, v21); // 008064
            ex = (0xffffffffu == v15); // 008068
            uint _t802 = asuint(fadd(asfloat(s59), 1.0f)); // 008070
            uint _t803 = select(vcc, v14, v20); // 008078
            uint _t804 = 0x3f800000u; // 00807c
            m2 = ex; // 008080
            uint _t805 = asuint(fsub(asfloat(_t802), asfloat(v16))); // 008084
            uint _t806 = asuint(fsub(asfloat(_t802), asfloat(v18))); // 008088
            uint _t807 = asuint(mul_legacy(asfloat(_t803), asfloat(_t805))); // 00808c
            v6 = select(ex, _t804, v6);
            v11 = select(ex, _t807, v11);
            v13 = select(ex, _t805, v13);
            v14 = select(ex, _t806, v14);
            v15 = select(ex, _t802, v15);
            ex = and(ex, (asfloat(_t806) < asfloat(_t807))); // 008090
            vcc = and(ex, (asfloat(v16) < asfloat(v18))); // 008094
            uint _t808 = select(vcc, 0x00000000u, 0xbf800000u); // 008098
            uint _t809 = asuint(fmad(asfloat(v12), asfloat(_t808), 1.0f)); // 0080a0
            v6 = select(ex, _t809, v6);
            ex = m2; // 0080a8
            ex = and(m0, !ex); // 0080ac
            uint _t810 = asuint(fmul(asfloat(v11), asfloat(v6))); // 0080b0
            uint _t811 = asuint(fsub(1.0f, asfloat(v12))); // 0080b4
            uint _t812 = asuint(fmad(asfloat(_t810), asfloat(v13), asfloat(v18))); // 0080b8
            uint _t813 = asuint(mul_legacy(asfloat(_t810), asfloat(v13))); // 0080bc
            uint _t814 = asuint(fsub(asfloat(_t812), asfloat(v16))); // 0080c0
            vcc = and(ex, (abs(asfloat(_t814)) < asfloat(_t813))); // 0080c4
            uint _t815 = select(vcc, _t811, 0x3f800000u); // 0080cc
            v6 = select(ex, _t815, v6);
            v11 = select(ex, _t814, v11);
            v12 = select(ex, _t811, v12);
            v18 = select(ex, _t812, v18);
            ex = m0; // 0080d0
            v6 = asuint(mul_legacy(asfloat(v6), asfloat(v7))); // 0080d4
        }
    }
    if (b_6524) {
        ex = m6; // 0080d8
        v7 = asuint(fadd(-1.0f, asfloat(v6))); // 0080dc
        v2 = asuint(saturate(mul_legacy(asfloat(v10), asfloat(v2)))); // 0080e0
        v7 = asuint(fmad(asfloat(v7), asfloat(v9), 1.0f)); // 0080e8
        v9 = asuint(fsub(asfloat(v6), asfloat(v7))); // 0080f0
        v7 = asuint(saturate(fmad(asfloat(v9), asfloat(v2), asfloat(v7)))); // 0080f4
        v8 = asuint(mul_legacy(asfloat(v7), asfloat(v8))); // 0080fc
    }
    if (b_48dc) {
        ex = m24; // 008100
        v2 = asuint(fsub(1.0f, asfloat(v8))); // 00810c
        v6 = asuint(fsub(1.0f, asfloat(v3))); // 008110
        v7 = asuint(fsub(1.0f, asfloat(v4))); // 008114
        v11 = asuint(fsub(1.0f, asfloat(v5))); // 008118
        { uint2 w = cbv_off(cb_1_120, 0x00000058u); s0 = view_dword(w, 0u); } // 008120
        v8 = asuint(fmad(asfloat(s0), asfloat(v2), asfloat(v8))); // 00812c
        v3 = asuint(fmad(asfloat(s0), asfloat(v6), asfloat(v3))); // 008130
        v4 = asuint(fmad(asfloat(s0), asfloat(v7), asfloat(v4))); // 008134
        v5 = asuint(fmad(asfloat(s0), asfloat(v11), asfloat(v5))); // 008138
    }
    if (b_013c) {
        // ---- 00813c..008238: 2D UAV output writes (dead tile-flag epilogue elided) ----
        v7 = asuint(sqrt_(asfloat(v8)));
        v6 = v3;
        rwtex(s_0_7e0)[uint2(v0, v1)] = float4(asfloat(v7), asfloat(v7), asfloat(v7), asfloat(v7));
        rwtex(s_0_7c0)[uint2(v0, v1)] = float4(asfloat(v3), asfloat(v4), asfloat(v5), asfloat(v6));
    }
}
