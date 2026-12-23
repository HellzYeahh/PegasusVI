// 31d703207b51549a, compute: CS_ShadowRenderTiledMiscAlpha (Xbox Series 1.0.2.1, clean-room HLSL 6.6).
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

groupshared uint wave_flags[16];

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
    uint s63 = 0u, s64 = 0u, s65 = 0u, s66 = 0u, s67 = 0u, s68 = 0u, s69 = 0u, s70 = 0u, s71 = 0u, s82 = 0u, s83 = 0u, s84 = 0u;
    uint s85 = 0u, s86 = 0u, s87 = 0u, s88 = 0u;
    bool m0 = false, m2 = false, m6 = false, m8 = false, m10 = false, m12 = false, m14 = false, m16 = false, m18 = false, m20 = false, m22 = false, m24 = false, m26 = false, m28 = false, m30 = false, m32 = false, m60 = false, m62 = false, m64 = false, m70 = false, m72 = false, m74 = false, m76 = false, m78 = false, m82 = false, m84 = false;
    bool ex = true, vcc = false, scc = false;
    bool b_013c = false, b_0fe0 = false, b_0ffc = false, b_104c = false, b_1384 = false, b_2820 = false, b_2bec = false, b_3d68 = false, b_4820 = false, b_4b5c = false, b_5ff8 = false, b_63c4 = false, b_7540 = false;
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
    uint s_0_360 = min(list_word(0u, 0x360u), NULL_SLOT);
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
    uint s_0_5e0 = min(list_word(0u, 0x5e0u), NULL_SLOT);
    uint s_0_680 = min(list_word(0u, 0x680u), NULL_SLOT);
    uint s_0_6a0 = min(list_word(0u, 0x6a0u), NULL_SLOT);
    uint s_0_6e0 = min(list_word(0u, 0x6e0u), NULL_SLOT);
    uint s_0_720 = min(list_word(0u, 0x720u), NULL_SLOT);
    uint s_0_740 = min(list_word(0u, 0x740u), NULL_SLOT);
    uint s_0_760 = min(list_word(0u, 0x760u), NULL_SLOT);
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

    // Clear top-level wave reduction flags for 4 console 64-lane s_bcnt1 exchange sites.
    if (gi < 16u) wave_flags[gi] = 0u;
    GroupMemoryBarrierWithGroupSync();

    // ---- 0x00000..0x000f8: uniform tile fetch (identical across all 256 threads in group) ----
    v0 = gi & 15u;
    v1 = gi >> 4u;
    uint group_x = group_id.x + ud[1].w;
    uint list_sel = bfe_u32(view_dword(cbv_off(cb_1_c0, 0u), 0u), 0u, 5u) << 3u;
    uint tile_idx = view_dword(raw_const(s_1_20, sh_1_20, list_sel), 0u) + group_x;
    uint tile_word = typed_rw_x(s_0_780, tile_idx);
    s87 = bfe_u32(tile_word, 0u, 8u) << 4u;
    s86 = bfe_u32(tile_word, 8u, 8u) << 4u;
    s85 = bfe_u32(tile_word, 16u, 16u);
    
    { uint2 w = raw_const(s_1_80, sh_1_80, 0x00000044u); uint4 q0 = view_dword4(w, 0u); s68=q0.x; s69=q0.y; s70=q0.z; s71=q0.w; } // 0000fc
    s7 = 0x00000000u; // 000110
    v0 = (s87 + v0); // 000114
    v1 = (s86 + v1); // 000118
    v3 = asuint(float(v0)); // 00011c
    v4 = asuint(float(v1)); // 000120
    vcc = (asfloat(s68) > asfloat(v3)); // 000128
    m0 = (asfloat(s69) > asfloat(v4)); // 00012c
    m0 = and(vcc, m0); // 000134
    ex = m0; m0 = true; // 000138
    b_013c = ex; // 00013c
    if (b_013c) {
        v23 = asuint(float(int(v0))); // 000158
        v28 = asuint(float(int(v1))); // 00015c
        v2 = asuint(fadd(0.5f, asfloat(v23))); // 000178
        v20 = uint(asfloat(v23)); // 00017c
        v21 = uint(asfloat(v28)); // 000180
        v7 = asuint(mul_legacy(asfloat(s70), asfloat(v2))); // 000194
        v3 = asuint(fadd(0.5f, asfloat(v28))); // 0001a0
        s88 = s85 & 0x00002004u; scc = (s88 != 0u); // 0001a4
        s84 = 0x40b84a12u; // 0001ac
        v13 = asuint(fmad(asfloat(v7), 2.0f, -1.0f)); // 0001b4
        scc = (s88 == 0x00000000u); // 0001bc
        v6 = asuint(mul_legacy(asfloat(s71), asfloat(v3))); // 0001c0
        { uint2 w = cbv_off(cb_1_e0, 0x00000020u); uint4 q0 = view_dword4(w, 0u); s64=q0.x; s65=q0.y; s66=q0.z; s67=q0.w; } // 0001c8
        { float4 t = tex(s_0_680).Load(int3(int(v20), int(v21), 0)); v35 = asuint(t.x); v36 = asuint(t.y); v37 = asuint(t.z); v38 = asuint(t.w); } // 0001d0
        { uint2 w = cbv_off(cb_1_120, 0x00000020u); uint4 q0 = view_dword4(w, 0u); s0=q0.x; s1=q0.y; s2=q0.z; s3=q0.w; } // 0001d8
        { uint2 w = cbv_off(cb_1_120, 0x00000040u); uint2 q0 = view_dword2(w, 0u); s82=q0.x; s83=q0.y; } // 0001e0
        { float4 t = tex(s_0_3c0).Load(int3(int(v20), int(v21), 0)); v2 = asuint(t.w); } // 0001e8
        { float4 t = tex(s_0_560).Load(int3(int(v20), int(v21), 0)); v8 = asuint(t.x); v9 = asuint(t.z); v10 = asuint(t.w); } // 0001f0
        { float4 t = tex(s_0_540).Load(int3(int(v20), int(v21), 0)); v11 = asuint(t.x); } // 0001f8
        { uint2 w = cbv_off(cb_1_120, 0x00000000u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; } // 000204
        { uint2 w = cbv_off(cb_1_e0, 0x00000000u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; uint4 q4 = view_dword4(w, 4u); s12=q4.x; s13=q4.y; s14=q4.z; s15=q4.w; } // 00020c
        v14 = asuint(fmad(asfloat(v6), -2.0f, 1.0f)); // 000214
        { uint2 w = raw_const(s_0_140, sh_0_140, 0x00000134u); s88 = view_dword(w, 0u); } // 00021c
        { uint4 t = tex_u(s_0_320).Load(int3(int(v20), int(v21), 0)); v12 = t.y; } // 000224
        m76 = select(scc, true, false); // 00022c
        { float4 t = tex(s_0_440).Load(int3(int(v20), int(v21), 0)); v3 = asuint(t.y); v4 = asuint(t.z); v5 = asuint(t.w); } // 000230
        s3 = s85 & 0x00000008u; scc = (s3 != 0u); // 00023c
        scc = (s3 == 0x00000000u); // 000240
        m72 = select(scc, true, false); // 000244
        v13 = asuint(fadd(asfloat(s82), asfloat(v13))); // 000248
        v14 = asuint(fadd(asfloat(s83), asfloat(v14))); // 00024c
        v13 = asuint(mul_legacy(asfloat(s19), asfloat(v13))); // 000250
        v14 = asuint(mul_legacy(asfloat(s23), asfloat(v14))); // 000254
        v18 = asuint(mul_legacy(asfloat(s16), asfloat(v13))); // 000258
        v19 = asuint(mul_legacy(asfloat(s17), asfloat(v13))); // 00025c
        v13 = asuint(mul_legacy(asfloat(s18), asfloat(v13))); // 000260
        v18 = asuint(fmad(asfloat(s20), asfloat(v14), asfloat(v18))); // 000264
        v19 = asuint(fmad(asfloat(s21), asfloat(v14), asfloat(v19))); // 000268
        v13 = asuint(fmad(asfloat(s22), asfloat(v14), asfloat(v13))); // 00026c
        v26 = asuint(fsub(asfloat(v18), asfloat(s0))); // 000270
        v24 = asuint(fsub(asfloat(v19), asfloat(s1))); // 000274
        v25 = asuint(fsub(asfloat(v13), asfloat(s2))); // 000278
        m0 = true; // 00027c
        v29 = asuint(mul_legacy(asfloat(s8), asfloat(v26))); // 000280
        v30 = asuint(mul_legacy(asfloat(s9), asfloat(v26))); // 000284
        v32 = asuint(mul_legacy(asfloat(s10), asfloat(v26))); // 000288
        v29 = asuint(fmad(asfloat(s12), asfloat(v24), asfloat(v29))); // 00028c
        v30 = asuint(fmad(asfloat(s13), asfloat(v24), asfloat(v30))); // 000290
        v32 = asuint(fmad(asfloat(s14), asfloat(v24), asfloat(v32))); // 000294
        v29 = asuint(fmad(asfloat(s64), asfloat(v25), asfloat(v29))); // 000298
        v30 = asuint(fmad(asfloat(s65), asfloat(v25), asfloat(v30))); // 00029c
        v32 = asuint(fmad(asfloat(s66), asfloat(v25), asfloat(v32))); // 0002a0
        v15 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v36))); // 0002a8
        v16 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v37))); // 0002b0
        v17 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v38))); // 0002b8
        v2 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v2))); // 0002c4
        v9 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v9))); // 0002d0
        v15 = uint(asfloat(v15)); // 0002d8
        v16 = uint(asfloat(v16)); // 0002dc
        v17 = uint(asfloat(v17)); // 0002e0
        v10 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v10))); // 0002e4
        v19 = uint(asfloat(v2)); // 0002ec
        v9 = uint(asfloat(v9)); // 0002f0
        v15 = ((v16 << (0x00000008u & 31u)) | v15); // 0002f4
        v2 = (0x7fffffffu & v11); // 000300
        v10 = uint(asfloat(v10)); // 000308
        v27 = (0x0000001fu & v19); // 00030c
        v16 = ((v17 << (0x00000010u & 31u)) | v15); // 000310
        v15 = (0x00000fffu & v15); // 000318
        v31 = ((v10 << (0x00000008u & 31u)) | v9); // 000320
        v16 = bfe_u32(v16, 0x0000000cu, 0x0000000cu); // 000328
        v15 = asuint(float(v15)); // 000330
        v16 = asuint(float(v16)); // 000334
        v15 = asuint(fmad(asfloat(0x3a000801u), asfloat(v15), -1.0f)); // 000338
        v16 = asuint(fmad(asfloat(0x3a000801u), asfloat(v16), -1.0f)); // 000344
        v17 = asuint(fsub(1.0f, abs(asfloat(v15)))); // 000350
        vcc = (0.0f <= asfloat(v16)); // 000358
        v17 = asuint(fsub(asfloat(v17), abs(asfloat(v16)))); // 00035c
        v22 = asuint(saturate(vmax(fneg(asfloat(v17)), fneg(asfloat(v17))))); // 000364
        v14 = select(vcc, (v22 ^ 0x80000000u), v22); // 00036c
        vcc = (0.0f <= asfloat(v15)); // 000374
        v14 = asuint(fadd(asfloat(v14), asfloat(v16))); // 000378
        v18 = select(vcc, (v22 ^ 0x80000000u), v22); // 00037c
        v16 = asuint(fmad(asfloat(v8), 2.0f, -1.0f)); // 000384
        v13 = asuint(fadd(asfloat(v18), asfloat(v15))); // 00038c
        v15 = asuint(mul_legacy(asfloat(v14), asfloat(v14))); // 000390
        v18 = asuint(fmad(asfloat(v8), asfloat(s84), asfloat(0xc0384a12u))); // 000394
        v15 = asuint(fmad(asfloat(v13), asfloat(v13), asfloat(v15))); // 0003a0
        v16 = asuint(mul_legacy(asfloat(v18), abs(asfloat(v16)))); // 0003a4
        v15 = asuint(fmad(asfloat(v17), asfloat(v17), asfloat(v15))); // 0003ac
        v34 = asuint(mul_legacy(asfloat(s88), asfloat(v16))); // 0003b0
        v16 = 0x00000000u; // 0003b4
        v15 = asuint(rsq_(asfloat(v15))); // 0003b8
        v11 = asuint(mul_legacy(asfloat(v13), asfloat(v15))); // 0003bc
        v10 = asuint(mul_legacy(asfloat(v14), asfloat(v15))); // 0003c0
        v9 = asuint(mul_legacy(asfloat(v15), asfloat(v17))); // 0003c4
        // ---- 0003c8..0005d4: 26-branch shading model LUT ----
        v16 = kShadingModelFlags[min(v27, 31u)]; // 0003c8
        v13 = asuint(float(int(v20))); // 0005d8
        v14 = asuint(fadd(asfloat(s68), -1.0f)); // 0005dc
        v15 = asuint(fadd(asfloat(s69), -1.0f)); // 0005ec
        v36 = v5; // 0005f8
        v35 = asuint(fsub(1.0f, asfloat(v35))); // 0005fc
        vcc = (asfloat(v13) == asfloat(v14)); // 000600
        v14 = uint(int(asfloat(v14))); // 000604
        v18 = uint(int(asfloat(v15))); // 000608
        v13 = asuint(fmul(fadd(asfloat(v13), 0.5f), 2.0f)); // 00060c
        m24 = true; // 000614
        v17 = select(vcc, 0xffffffffu, 0x00000001u); // 000618
        v22 = med3_i32(v21, 0x00000000u, v18); // 000620
        v13 = asuint(fmad(asfloat(v13), asfloat(s70), -1.0f)); // 000628
        v19 = (v17 + v20); // 000630
        v19 = med3_i32(v19, 0x00000000u, v14); // 000634
        v14 = med3_i32(v20, 0x00000000u, v14); // 00063c
        { float4 t = tex(s_0_540).Load(int3(int(v19), int(v22), 0)); v19 = asuint(t.x); } // 000648
        v22 = asuint(float(int(v21))); // 000654
        vcc = (asfloat(v22) == asfloat(v15)); // 000658
        v37 = select(vcc, 0xffffffffu, 0x00000001u); // 00065c
        v15 = (v37 + v21); // 000664
        vcc = (v17 != v37); // 000668
        v15 = med3_i32(v15, 0x00000000u, v18); // 00066c
        { float4 t = tex(s_0_540).Load(int3(int(v14), int(v15), 0)); v18 = asuint(t.x); } // 000674
        v14 = asuint(fmul(fadd(asfloat(v22), 0.5f), 2.0f)); // 000684
        v15 = asuint(fmul(float(int(v37)), 2.0f)); // 00068c
        v14 = asuint(fmad(fneg(asfloat(v14)), asfloat(s71), 1.0f)); // 000694
        { uint2 w = raw_const(s_1_80, sh_1_80, 0x00000008u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; uint4 q4 = view_dword4(w, 4u); s12=q4.x; s13=q4.y; s14=q4.z; s15=q4.w; } // 0006a0
        { uint2 w = raw_const(s_1_80, sh_1_80, 0x00000028u); uint4 q0 = view_dword4(w, 0u); s0=q0.x; s1=q0.y; s2=q0.z; s3=q0.w; } // 0006a8
        v33 = asuint(fadd(asfloat(s9), 1.0f)); // 0006b4
        v22 = asuint(fmad(asfloat(s11), asfloat(v14), asfloat(s12))); // 0006bc
        v38 = asuint(fmad(asfloat(s14), asfloat(v14), asfloat(s15))); // 0006c4
        v39 = asuint(fmad(asfloat(v14), asfloat(s1), asfloat(s2))); // 0006cc
        v14 = asuint(fmad(fneg(asfloat(v15)), asfloat(s71), asfloat(v14))); // 0006d4
        v15 = asuint(fmul(float(int(v17)), 2.0f)); // 0006dc
        v2 = asuint(fsub(asfloat(v33), asfloat(v2))); // 0006e4
        v40 = asuint(fmad(asfloat(s11), asfloat(v14), asfloat(s12))); // 0006e8
        v41 = asuint(fmad(asfloat(s14), asfloat(v14), asfloat(s15))); // 0006f0
        v42 = asuint(fmad(asfloat(v14), asfloat(s1), asfloat(s2))); // 0006f8
        v15 = asuint(fmad(asfloat(v15), asfloat(s70), asfloat(v13))); // 000700
        v2 = asuint(rcp_(asfloat(v2))); // 000708
        v40 = asuint(fmad(asfloat(s10), asfloat(v13), asfloat(v40))); // 00070c
        v41 = asuint(fmad(asfloat(s13), asfloat(v13), asfloat(v41))); // 000710
        v42 = asuint(fmad(asfloat(s0), asfloat(v13), asfloat(v42))); // 000714
        v22 = asuint(fmad(asfloat(s10), asfloat(v15), asfloat(v22))); // 000718
        v38 = asuint(fmad(asfloat(s13), asfloat(v15), asfloat(v38))); // 00071c
        v39 = asuint(fmad(asfloat(s0), asfloat(v15), asfloat(v39))); // 000720
        v2 = asuint(mul_legacy(asfloat(s8), asfloat(v2))); // 000724
        v15 = asuint(mul_legacy(asfloat(v2), asfloat(v26))); // 000728
        v14 = asuint(mul_legacy(asfloat(v2), asfloat(v25))); // 00072c
        v13 = asuint(fsub(asfloat(v33), abs(asfloat(v19)))); // 000734
        v13 = asuint(rcp_(asfloat(v13))); // 00073c
        v19 = asuint(mul_legacy(asfloat(s8), asfloat(v13))); // 000740
        v13 = asuint(mul_legacy(asfloat(v2), asfloat(v24))); // 000744
        v22 = asuint(fmad(asfloat(v22), asfloat(v19), fneg(asfloat(v15)))); // 000748
        v38 = asuint(fmad(asfloat(v38), asfloat(v19), fneg(asfloat(v13)))); // 000750
        v19 = asuint(fmad(asfloat(v39), asfloat(v19), fneg(asfloat(v14)))); // 000758
        v18 = asuint(fsub(asfloat(v33), abs(asfloat(v18)))); // 000764
        v18 = asuint(rcp_(asfloat(v18))); // 00076c
        v18 = asuint(mul_legacy(asfloat(s8), asfloat(v18))); // 000770
        v39 = asuint(fmad(asfloat(v42), asfloat(v18), fneg(asfloat(v14)))); // 000774
        v40 = asuint(fmad(asfloat(v40), asfloat(v18), fneg(asfloat(v15)))); // 00077c
        v18 = asuint(fmad(asfloat(v41), asfloat(v18), fneg(asfloat(v13)))); // 000784
        v41 = asuint(mul_legacy(asfloat(v39), asfloat(v38))); // 00078c
        v41 = asuint(fmad(asfloat(v18), asfloat(v19), fneg(asfloat(v41)))); // 000790
        v19 = asuint(mul_legacy(asfloat(v40), asfloat(v19))); // 000798
        v18 = asuint(mul_legacy(asfloat(v18), asfloat(v22))); // 00079c
        v19 = asuint(fmad(asfloat(v39), asfloat(v22), fneg(asfloat(v19)))); // 0007a0
        v18 = asuint(fmad(asfloat(v40), asfloat(v38), fneg(asfloat(v18)))); // 0007a8
        v22 = select(vcc, 0xbf800000u, 0x3f800000u); // 0007b0
        v38 = (0x00000080u & v16); // 0007b8
        v17 = asuint(mul_legacy(asfloat(v19), asfloat(v19))); // 0007c0
        v17 = asuint(fmad(asfloat(v41), asfloat(v41), asfloat(v17))); // 0007c4
        v17 = asuint(fmad(asfloat(v18), asfloat(v18), asfloat(v17))); // 0007c8
        v17 = asuint(rsq_(asfloat(v17))); // 0007cc
        v17 = asuint(mul_legacy(asfloat(v17), asfloat(v22))); // 0007d0
        v22 = asuint(mul_legacy(asfloat(v17), asfloat(v19))); // 0007d4
        v19 = asuint(mul_legacy(asfloat(v17), asfloat(v41))); // 0007d8
        v18 = asuint(mul_legacy(asfloat(v17), asfloat(v18))); // 0007dc
        v37 = asuint(mul_legacy(asfloat(v22), asfloat(v22))); // 0007e0
        v37 = asuint(fmad(asfloat(v19), asfloat(v19), asfloat(v37))); // 0007e4
        v37 = asuint(fmad(asfloat(v18), asfloat(v18), asfloat(v37))); // 0007e8
        v37 = asuint(rsq_(asfloat(v37))); // 0007ec
        v19 = asuint(mul_legacy(asfloat(v19), asfloat(v37))); // 0007f0
        v17 = asuint(mul_legacy(asfloat(v22), asfloat(v37))); // 0007f4
        v18 = asuint(mul_legacy(asfloat(v18), asfloat(v37))); // 0007f8
        ex = (0x00000000u == v38); // 0007fc
        if (ex) { // 000800
            v22 = (0x00002400u & v16); // 000804
            m26 = true; // 00080c
            ex = (0x00000000u == v22); // 000810
            if (ex) { // 000814
                v4 = (0x00000005u & v16); // 000818
                v3 = 0x00000000u; // 00081c
                m8 = true; // 000820
                ex = (0x00000005u != v4); // 000824
                if (ex) { // 000828
                    v3 = (0x00008001u & v16); // 00082c
                    v4 = (0x00000003u & v16); // 000834
                    v8 = (0x00001001u & v16); // 000838
                    m2 = (0x00008001u == v3); // 000840
                    vcc = (0x00000003u == v4); // 00084c
                    m0 = (0x00001001u == v8); // 000850
                    v3 = 0x00000000u; // 00085c
                    m2 = or(m2, vcc); // 000860
                    m0 = or(m0, m2); // 000864
                    m0 = (m0 != true); // 000868
                    m2 = true; ex = m0; // 00086c
                    if (ex) { // 000870
                        v3 = (0x0000000cu & v16); // 000874
                        m10 = true; // 000878
                        ex = (0x0000000cu == v3); // 00087c
                        uint _t1 = (0x00000010u | v16); // 000880
                        vcc = and(ex, (0.0f < asfloat(v5))); // 000884
                        uint _t2 = select(vcc, _t1, v16); // 000888
                        v3 = select(ex, _t1, v3);
                        v4 = select(ex, _t2, v4);
                        ex = and(m10, !ex); // 00088c
                        if (ex) { // 000890
                            v3 = (0x0000000au & v16); // 000894
                            m12 = true; // 000898
                            ex = (0x0000000au == v3); // 00089c
                            uint _t3 = (0x00000010u | v16); // 0008a0
                            vcc = and(ex, (0.0f < asfloat(v5))); // 0008a4
                            uint _t4 = select(vcc, _t3, v16); // 0008a8
                            v3 = select(ex, _t3, v3);
                            v4 = select(ex, _t4, v4);
                            ex = and(m12, !ex); // 0008ac
                            if (ex) { // 0008b0
                                v4 = (0x00008040u & v16); // 0008b4
                                v3 = 0x00000000u; // 0008bc
                                m14 = true; // 0008c0
                                ex = (0x00008040u != v4); // 0008c4
                                if (ex) { // 0008cc
                                    v3 = (0x00001000u & v16); // 0008d0
                                    m16 = true; // 0008d8
                                    ex = (0x00000000u == v3); // 0008dc
                                    if (ex) { // 0008e0
                                        v3 = (0x00000010u & v16); // 0008e4
                                        m18 = true; // 0008e8
                                        ex = (0x00000000u == v3); // 0008ec
                                        uint _t5 = (0x00004201u & v16); // 0008f4
                                        uint _t6 = 0x00000000u; // 0008fc
                                        uint _t7 = v16; // 000900
                                        m20 = ex; // 000904
                                        v3 = select(ex, _t6, v3);
                                        v4 = select(ex, _t7, v4);
                                        v8 = select(ex, _t5, v8);
                                        ex = and(ex, (0x00000000u == _t5)); // 000908
                                        vcc = and(ex, (0x00000000u != v16)); // 00090c
                                        m0 = and(ex, (0.0f < asfloat(v5))); // 000910
                                        uint _t8 = (0x00000010u | v16); // 000918
                                        vcc = and(m0, vcc); // 00091c
                                        uint _t9 = select(vcc, v5, 0x00000000u); // 000920
                                        uint _t10 = select(vcc, _t8, v16); // 000924
                                        v3 = select(ex, _t9, v3);
                                        v4 = select(ex, _t10, v4);
                                        v22 = select(ex, _t8, v22);
                                        ex = m20; // 000928
                                        ex = and(m18, !ex); // 00092c
                                        m0 = ex; // 000934
                                        ex = and(ex, (0x0000001bu == v27)); // 000938
                                        uint _t11 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v5))); // 00093c
                                        uint _t12 = uint(asfloat(_t11)); // 000944
                                        uint _t13 = bfe_u32(_t12, 0x00000004u, 0x00000004u); // 000948
                                        uint _t14 = asuint(float(_t13 & 0xffu)); // 000950
                                        uint _t15 = asuint(mul_legacy(asfloat(0x3d888889u), asfloat(_t14))); // 000954
                                        v3 = select(ex, _t14, v3);
                                        v36 = select(ex, _t15, v36);
                                        ex = m0; // 00095c
                                        uint _t16 = v16; // 000960
                                        uint _t17 = v36; // 000964
                                        v3 = select(ex, _t17, v3);
                                        v4 = select(ex, _t16, v4);
                                        ex = m18; // 000968
                                    }
                                    ex = and(m16, !ex); // 00096c
                                    uint _t18 = (0x00020010u & v16); // 000974
                                    uint _t19 = 0x00000000u; // 00097c
                                    m0 = ex; // 000980
                                    v3 = select(ex, _t19, v3);
                                    v4 = select(ex, _t18, v4);
                                    ex = and(ex, (0x00020010u == _t18)); // 000984
                                    uint _t20 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v5))); // 00098c
                                    uint _t21 = uint(asfloat(_t20)); // 000994
                                    uint _t22 = bfe_u32(_t21, 0x00000004u, 0x00000004u); // 000998
                                    uint _t23 = asuint(float(_t22 & 0xffu)); // 0009a0
                                    uint _t24 = asuint(mul_legacy(asfloat(0x3d888889u), asfloat(_t23))); // 0009a4
                                    v3 = select(ex, _t24, v3);
                                    ex = m0; // 0009ac
                                    uint _t25 = v16; // 0009b0
                                    v4 = select(ex, _t25, v4);
                                    ex = m16; // 0009b4
                                    v16 = v4; // 0009b8
                                }
                                ex = m14; // 0009bc
                                v4 = v16; // 0009c0
                                v36 = v3; // 0009c4
                            }
                        }
                        ex = m10; // 0009c8
                        v16 = v4; // 0009cc
                        v3 = v36; // 0009d0
                    }
                }
                ex = m8; // 0009d4
            }
            ex = and(m26, !ex); // 0009d8
            if (ex) { // 0009dc
                v5 = asuint(float(v21)); // 0009f8
                v22 = asuint(float(v20)); // 0009fc
                v44 = (0x00002000u & v16); // 000a00
                v22 = asuint(fmad(asfloat(s68), asfloat(v5), asfloat(v22))); // 000a08
                v5 = uint(asfloat(v22)); // 000a0c
                v22 = (v5 >> (0x00000005u & 31u)); // 000a10
                v5 = (0x00000001u << (v5 & 31u)); // 000a14
                { float4 t = tex(s_0_480).Load(int3(int(v20), int(v21), 0)); v36 = asuint(t.x); v37 = asuint(t.y); v38 = asuint(t.z); v39 = asuint(t.w); } // 000a20
                m20 = true; // 000a2c
                v45 = typed_x(s_0_a0, v22); // 000a30
                { float4 t = tex(s_0_740).Load(int3(int(v20), int(v21), 0)); v40 = asuint(t.x); v41 = asuint(t.y); v42 = asuint(t.z); v43 = asuint(t.w); } // 000a38
                v22 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v36))); // 000a44
                v36 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v37))); // 000a4c
                v37 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v38))); // 000a54
                v5 = (v5 & v45); // 000a60
                v22 = uint(asfloat(v22)); // 000a64
                v36 = uint(asfloat(v36)); // 000a68
                v37 = uint(asfloat(v37)); // 000a6c
                v22 = ((v36 << (0x00000008u & 31u)) | v22); // 000a70
                v36 = ((v37 << (0x00000010u & 31u)) | v22); // 000a78
                v22 = (0x00000fffu & v22); // 000a80
                v36 = bfe_u32(v36, 0x0000000cu, 0x0000000cu); // 000a88
                v22 = asuint(float(v22)); // 000a90
                v36 = asuint(float(v36)); // 000a94
                v22 = asuint(fmad(asfloat(0x3a000801u), asfloat(v22), -1.0f)); // 000a98
                v36 = asuint(fmad(asfloat(0x3a000801u), asfloat(v36), -1.0f)); // 000aa4
                v37 = asuint(fsub(1.0f, abs(asfloat(v22)))); // 000ab0
                vcc = (0.0f <= asfloat(v36)); // 000ab8
                v46 = asuint(fsub(asfloat(v37), abs(asfloat(v36)))); // 000abc
                v37 = asuint(saturate(vmax(fneg(asfloat(v46)), fneg(asfloat(v46))))); // 000ac4
                v38 = select(vcc, (v37 ^ 0x80000000u), v37); // 000acc
                vcc = (0.0f <= asfloat(v22)); // 000ad4
                v38 = asuint(fadd(asfloat(v38), asfloat(v36))); // 000ad8
                v37 = select(vcc, (v37 ^ 0x80000000u), v37); // 000adc
                v36 = asuint(mul_legacy(asfloat(v38), asfloat(v38))); // 000ae4
                v22 = asuint(fadd(asfloat(v37), asfloat(v22))); // 000ae8
                v37 = asuint(fsub(1.0f, asfloat(v39))); // 000aec
                v36 = asuint(fmad(asfloat(v22), asfloat(v22), asfloat(v36))); // 000af0
                v36 = asuint(fmad(asfloat(v46), asfloat(v46), asfloat(v36))); // 000af4
                v47 = asuint(rsq_(asfloat(v36))); // 000af8
                v36 = asuint(mul_legacy(asfloat(v22), asfloat(v47))); // 000afc
                v38 = asuint(mul_legacy(asfloat(v38), asfloat(v47))); // 000b00
                v22 = asuint(mul_legacy(asfloat(v47), asfloat(v46))); // 000b04
                ex = (0x00000000u == v44); // 000b08
                if (ex) { // 000b0c
                    v39 = (v16 >> (0x0000000au & 31u)); // 000b10
                    v44 = 0x00000000u; // 000b14
                    m22 = true; // 000b18
                    v43 = (0x00000001u & v39); // 000b20
                    v39 = 0x00000000u; // 000b24
                    ex = (0x00000001u == v43); // 000b28
                    if (ex) { // 000b2c
                        v8 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v8))); // 000b30
                        v34 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v41))); // 000b38
                        v41 = 0x00000000u; // 000b48
                        v47 = 0x3f800000u; // 000b4c
                        v39 = uint(asfloat(v8)); // 000b50
                        v8 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v40))); // 000b54
                        v40 = uint(asfloat(v34)); // 000b5c
                        v44 = v41; // 000b60
                        v45 = v47; // 000b64
                        v39 = bfe_u32(v39, 0x00000006u, 0x00000001u); // 000b68
                        v8 = uint(asfloat(v8)); // 000b70
                        v34 = (v40 << (0x00000008u & 31u)); // 000b74
                        v43 = v41; // 000b78
                        v48 = v41; // 000b7c
                        v46 = v41; // 000b80
                        v49 = v47; // 000b84
                        v34 = ((v34 & 0x00000700u) | v8); // 000b88
                        v8 = (0x00000008u & v40); // 000b94
                        v40 = v41; // 000b98
                        v50 = v9; // 000b9c
                        v51 = v10; // 000ba0
                        v52 = v11; // 000ba4
                        vcc = (0x00000000u == v8); // 000ba8
                        m28 = true; // 000bac
                        v8 = select(vcc, v42, 0x00000000u); // 000bb0
                        ex = (0x000007ffu != v34); // 000bb4
                        if (ex) { // 000bbc
                            v50 = v9; // 000bc8
                            v51 = v10; // 000bcc
                            v52 = v11; // 000bd0
                            m30 = true; // 000bd4
                            { uint2 w = raw_at(s_0_1e0, sh_0_1e0, (v34 * 32u)); uint3 q0 = view_dword3(w, 0u); v53=q0.x; v54=q0.y; v55=q0.z; } // 000bdc
                            { uint2 w = raw_at(s_0_1e0, sh_0_1e0, (v34 * 32u + 12u)); uint3 q0 = view_dword3(w, 0u); v43=q0.x; v44=q0.y; v45=q0.z; } // 000be4
                            v40 = asuint(mul_legacy(asfloat(v54), asfloat(v44))); // 000bf0
                            v40 = asuint(fmad(asfloat(v53), asfloat(v43), asfloat(v40))); // 000bf4
                            v40 = asuint(fmad(asfloat(v55), asfloat(v45), asfloat(v40))); // 000bf8
                            v41 = asuint(fmad(asfloat(v44), fneg(asfloat(v40)), asfloat(v54))); // 000bfc
                            v47 = asuint(fmad(asfloat(v43), fneg(asfloat(v40)), asfloat(v53))); // 000c04
                            v40 = asuint(fmad(asfloat(v45), fneg(asfloat(v40)), asfloat(v55))); // 000c0c
                            v46 = asuint(mul_legacy(asfloat(v41), asfloat(v41))); // 000c14
                            v46 = asuint(fmad(asfloat(v47), asfloat(v47), asfloat(v46))); // 000c18
                            v46 = asuint(fmad(asfloat(v40), asfloat(v40), asfloat(v46))); // 000c1c
                            v48 = asuint(rsq_(asfloat(v46))); // 000c20
                            v49 = asuint(mul_legacy(asfloat(v47), asfloat(v48))); // 000c24
                            v47 = asuint(mul_legacy(asfloat(v45), asfloat(v53))); // 000c28
                            v46 = asuint(mul_legacy(asfloat(v41), asfloat(v48))); // 000c2c
                            v41 = asuint(mul_legacy(asfloat(v44), asfloat(v55))); // 000c30
                            v40 = asuint(mul_legacy(asfloat(v40), asfloat(v48))); // 000c34
                            v47 = asuint(fmad(asfloat(v43), asfloat(v55), fneg(asfloat(v47)))); // 000c38
                            v41 = asuint(fmad(asfloat(v45), asfloat(v54), fneg(asfloat(v41)))); // 000c40
                            v54 = asuint(mul_legacy(asfloat(v43), asfloat(v54))); // 000c48
                            v48 = asuint(mul_legacy(asfloat(v47), asfloat(v47))); // 000c4c
                            v53 = asuint(fmad(asfloat(v44), asfloat(v53), fneg(asfloat(v54)))); // 000c50
                            v48 = asuint(fmad(asfloat(v41), asfloat(v41), asfloat(v48))); // 000c58
                            v48 = asuint(fmad(asfloat(v53), asfloat(v53), asfloat(v48))); // 000c5c
                            v54 = asuint(rsq_(asfloat(v48))); // 000c60
                            v48 = asuint(mul_legacy(asfloat(v41), asfloat(v54))); // 000c64
                            v47 = asuint(mul_legacy(asfloat(v47), asfloat(v54))); // 000c68
                            v41 = asuint(mul_legacy(asfloat(v53), asfloat(v54))); // 000c6c
                            ex = (1.0f > asfloat(v42)); // 000c70
                            if (ex) { // 000c74
                                { uint2 w = cbv_off(cb_0_840, 0x00000038u); uint2 q0 = view_dword2(w, 0u); s32=q0.x; s33=q0.y; } // 000c78
                                s0 = 0x00000000u; // 000c88
                                s1 = 0x00c00000u; // 000c8c
                                s2 = 0x18500000u; // 000c94
                                s3 = 0x00000000u; // 000c9c
                                v42 = asuint(fsub(1.0f, asfloat(v42))); // 000ca0
                                v50 = asuint(mul_legacy(asfloat(s33), asfloat(v3))); // 000ca8
                                v51 = asuint(mul_legacy(asfloat(s33), asfloat(v4))); // 000cac
                                { float4 t = tex(s_0_2c0).SampleLevel(samp_0, float2(asfloat(v50), asfloat(v51)), 0.0f); v50 = asuint(t.x); v51 = asuint(t.y); } // 000cb0
                                v51 = asuint(fmad(asfloat(v51), 2.0f, -1.0f)); // 000cc0
                                v50 = asuint(fmad(asfloat(v50), 2.0f, -1.0f)); // 000cc8
                                v51 = asuint(mul_legacy(asfloat(s32), asfloat(v51))); // 000cd0
                                v50 = asuint(mul_legacy(asfloat(s32), asfloat(v50))); // 000cd4
                                v52 = asuint(mul_legacy(asfloat(v51), asfloat(v47))); // 000cd8
                                v53 = asuint(mul_legacy(asfloat(v51), asfloat(v48))); // 000cdc
                                v51 = asuint(mul_legacy(asfloat(v51), asfloat(v41))); // 000ce0
                                v52 = asuint(fmad(asfloat(v50), asfloat(v46), asfloat(v52))); // 000ce4
                                v53 = asuint(fmad(asfloat(v50), asfloat(v49), asfloat(v53))); // 000ce8
                                v51 = asuint(fmad(asfloat(v50), asfloat(v40), asfloat(v51))); // 000cec
                                v54 = asuint(fmad(asfloat(v52), asfloat(v42), asfloat(v10))); // 000cf0
                                v50 = asuint(fmad(asfloat(v53), asfloat(v42), asfloat(v11))); // 000cf8
                                v42 = asuint(fmad(asfloat(v51), asfloat(v42), asfloat(v9))); // 000d00
                                v52 = asuint(mul_legacy(asfloat(v54), asfloat(v54))); // 000d08
                                v52 = asuint(fmad(asfloat(v50), asfloat(v50), asfloat(v52))); // 000d0c
                                v52 = asuint(fmad(asfloat(v42), asfloat(v42), asfloat(v52))); // 000d10
                                v53 = asuint(rsq_(asfloat(v52))); // 000d14
                                v52 = asuint(mul_legacy(asfloat(v50), asfloat(v53))); // 000d18
                                v51 = asuint(mul_legacy(asfloat(v54), asfloat(v53))); // 000d1c
                                v50 = asuint(mul_legacy(asfloat(v42), asfloat(v53))); // 000d20
                            }
                        }
                        ex = m28; // 000d24
                        v38 = asuint(fsub(asfloat(v38), asfloat(v51))); // 000d28
                        v36 = asuint(fsub(asfloat(v36), asfloat(v52))); // 000d2c
                        v22 = asuint(fsub(asfloat(v22), asfloat(v50))); // 000d30
                        vcc = (0x000007ffu != v34); // 000d34
                        m0 = (asfloat(0x3ca0a0a1u) < asfloat(v8)); // 000d3c
                        v51 = asuint(fmad(asfloat(v38), asfloat(v37), asfloat(v51))); // 000d48
                        v52 = asuint(fmad(asfloat(v36), asfloat(v37), asfloat(v52))); // 000d4c
                        v50 = asuint(fmad(asfloat(v22), asfloat(v37), asfloat(v50))); // 000d50
                        v34 = (0x00000001u | v16); // 000d54
                        m0 = and(m0, vcc); // 000d58
                        v36 = asuint(mul_legacy(asfloat(v51), asfloat(v51))); // 000d5c
                        v36 = asuint(fmad(asfloat(v52), asfloat(v52), asfloat(v36))); // 000d60
                        v36 = asuint(fmad(asfloat(v50), asfloat(v50), asfloat(v36))); // 000d64
                        v22 = asuint(rsq_(asfloat(v36))); // 000d68
                        v36 = asuint(mul_legacy(asfloat(v22), asfloat(v52))); // 000d6c
                        v38 = asuint(mul_legacy(asfloat(v22), asfloat(v51))); // 000d70
                        v22 = asuint(mul_legacy(asfloat(v22), asfloat(v50))); // 000d74
                        m8 = true; ex = m0; // 000d78
                        if (ex) { // 000d7c
                            v4 = asuint(fmad(asfloat(v4), 2.0f, -1.0f)); // 000d80
                            v3 = asuint(fmad(asfloat(v3), 2.0f, -1.0f)); // 000d88
                            { uint2 w = cbv_off(cb_0_840, 0x00000050u); uint4 q0 = view_dword4(w, 0u); s0=q0.x; s1=q0.y; s2=q0.z; s3=q0.w; } // 000d94
                            v34 = (0x00000805u | v16); // 000d9c
                            { uint2 w = cbv_off(cb_0_840, 0x00000040u); s10 = view_dword(w, 0u); } // 000da4
                            v35 = asuint(mul_legacy(asfloat(v4), asfloat(v4))); // 000dac
                            v42 = asuint(mul_legacy(asfloat(v46), asfloat(v3))); // 000db0
                            v16 = asuint(mul_legacy(asfloat(v49), asfloat(v3))); // 000db4
                            v35 = asuint(fmad(asfloat(v3), asfloat(v3), asfloat(v35))); // 000db8
                            v42 = asuint(fmad(asfloat(v47), asfloat(v4), asfloat(v42))); // 000dbc
                            v3 = asuint(mul_legacy(asfloat(v40), asfloat(v3))); // 000dc0
                            v16 = asuint(fmad(asfloat(v48), asfloat(v4), asfloat(v16))); // 000dc4
                            v35 = asuint(sqrt_(asfloat(v35))); // 000dc8
                            v46 = asuint(mul_legacy(asfloat(v42), asfloat(v42))); // 000dcc
                            v3 = asuint(fmad(asfloat(v41), asfloat(v4), asfloat(v3))); // 000dd0
                            v46 = asuint(fmad(asfloat(v16), asfloat(v16), asfloat(v46))); // 000dd4
                            v35 = asuint(saturate(mul_legacy(asfloat(s0), asfloat(v35)))); // 000ddc
                            v46 = asuint(fmad(asfloat(v3), asfloat(v3), asfloat(v46))); // 000de4
                            v35 = asuint(log2_(asfloat(v35))); // 000de8
                            v4 = asuint(rsq_(asfloat(v46))); // 000dec
                            v35 = asuint(mul_legacy(asfloat(s2), asfloat(v35))); // 000df0
                            v16 = asuint(fmad(fneg(asfloat(v16)), asfloat(v4), fneg(asfloat(v43)))); // 000df4
                            v35 = asuint(exp2_(asfloat(v35))); // 000dfc
                            v3 = asuint(fmad(fneg(asfloat(v3)), asfloat(v4), fneg(asfloat(v45)))); // 000e00
                            v40 = asuint(mul_legacy(asfloat(s1), asfloat(v16))); // 000e08
                            v43 = asuint(fmad(asfloat(s1), asfloat(v16), asfloat(v43))); // 000e0c
                            v16 = asuint(fmad(fneg(asfloat(v42)), asfloat(v4), fneg(asfloat(v44)))); // 000e10
                            v4 = asuint(mul_legacy(asfloat(s1), asfloat(v3))); // 000e18
                            v45 = asuint(fmad(asfloat(s1), asfloat(v3), asfloat(v45))); // 000e1c
                            v43 = asuint(fmad(fneg(asfloat(v35)), asfloat(v40), asfloat(v43))); // 000e20
                            v40 = asuint(mul_legacy(asfloat(s1), asfloat(v16))); // 000e28
                            v44 = asuint(fmad(asfloat(s1), asfloat(v16), asfloat(v44))); // 000e2c
                            v45 = asuint(fmad(fneg(asfloat(v35)), asfloat(v4), asfloat(v45))); // 000e30
                            v44 = asuint(fmad(fneg(asfloat(v35)), asfloat(v40), asfloat(v44))); // 000e38
                            v35 = s10; // 000e40
                            v16 = asuint(mul_legacy(asfloat(v44), asfloat(v44))); // 000e44
                            v16 = asuint(fmad(asfloat(v43), asfloat(v43), asfloat(v16))); // 000e48
                            v16 = asuint(fmad(asfloat(v45), asfloat(v45), asfloat(v16))); // 000e4c
                            v3 = asuint(rsq_(asfloat(v16))); // 000e50
                            v4 = asuint(fmad(asfloat(v43), asfloat(v3), fneg(asfloat(v11)))); // 000e54
                            v11 = asuint(fmad(asfloat(v4), asfloat(v8), asfloat(v11))); // 000e5c
                            v4 = asuint(fmad(asfloat(v44), asfloat(v3), fneg(asfloat(v10)))); // 000e60
                            v3 = asuint(fmad(asfloat(v45), asfloat(v3), fneg(asfloat(v9)))); // 000e68
                            v10 = asuint(fmad(asfloat(v4), asfloat(v8), asfloat(v10))); // 000e70
                            v9 = asuint(fmad(asfloat(v3), asfloat(v8), asfloat(v9))); // 000e74
                            v4 = asuint(mul_legacy(asfloat(v10), asfloat(v10))); // 000e78
                            v4 = asuint(fmad(asfloat(v11), asfloat(v11), asfloat(v4))); // 000e7c
                            v4 = asuint(fmad(asfloat(v9), asfloat(v9), asfloat(v4))); // 000e80
                            v4 = asuint(rsq_(asfloat(v4))); // 000e84
                            v11 = asuint(mul_legacy(asfloat(v11), asfloat(v4))); // 000e88
                            v10 = asuint(mul_legacy(asfloat(v10), asfloat(v4))); // 000e8c
                            v9 = asuint(mul_legacy(asfloat(v9), asfloat(v4))); // 000e90
                        }
                        ex = m8; // 000e94
                        v16 = v34; // 000e98
                        v44 = v37; // 000e9c
                        v34 = 0x00000000u; // 000ea0
                    }
                    ex = m22; // 000ea4
                    v3 = 0x00000000u; // 000ea8
                }
                ex = and(m20, !ex); // 000eac
                if (ex) { // 000eb0
                    v3 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v40))); // 000eb8
                    vcc = (0x00000000u != v5); // 000ec0
                    v16 = (0x00000010u | v16); // 000ec4
                    v39 = 0x00000000u; // 000ec8
                    m0 = true; // 000ecc
                    v4 = uint(asfloat(v3)); // 000ed0
                    v3 = select(vcc, v37, 0x00000000u); // 000ed4
                    v4 = ((v4 & 0x00000080u) | v5); // 000ed8
                    ex = (0x00000000u != v4); // 000ee4
                    uint _t26 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v8))); // 000ee8
                    uint _t27 = uint(asfloat(_t26)); // 000ef0
                    uint _t28 = bfe_u32(_t27, 0x00000006u, 0x00000001u); // 000ef4
                    v4 = select(ex, _t27, v4);
                    v39 = select(ex, _t28, v39);
                    ex = m0; // 000efc
                    v44 = 0x00000000u; // 000f00
                    m0 = true; ex = vcc; // 000f04
                    uint _t29 = asuint(fsub(asfloat(v38), asfloat(v10))); // 000f0c
                    uint _t30 = asuint(fsub(asfloat(v36), asfloat(v11))); // 000f10
                    uint _t31 = asuint(fsub(asfloat(v22), asfloat(v9))); // 000f14
                    uint _t32 = v37; // 000f18
                    uint _t33 = asuint(fmad(asfloat(v3), asfloat(_t29), asfloat(v10))); // 000f1c
                    uint _t34 = asuint(fmad(asfloat(v3), asfloat(_t30), asfloat(v11))); // 000f24
                    uint _t35 = asuint(fmad(asfloat(v3), asfloat(_t31), asfloat(v9))); // 000f2c
                    uint _t36 = asuint(mul_legacy(asfloat(_t33), asfloat(_t33))); // 000f34
                    uint _t37 = asuint(fmad(asfloat(_t34), asfloat(_t34), asfloat(_t36))); // 000f38
                    uint _t38 = asuint(fmad(asfloat(_t35), asfloat(_t35), asfloat(_t37))); // 000f3c
                    uint _t39 = asuint(rsq_(asfloat(_t38))); // 000f40
                    uint _t40 = asuint(mul_legacy(asfloat(_t39), asfloat(_t34))); // 000f44
                    uint _t41 = asuint(mul_legacy(asfloat(_t39), asfloat(_t33))); // 000f48
                    uint _t42 = asuint(mul_legacy(asfloat(_t39), asfloat(_t35))); // 000f4c
                    v3 = select(ex, _t35, v3);
                    v4 = select(ex, _t33, v4);
                    v8 = select(ex, _t34, v8);
                    v22 = select(ex, _t42, v22);
                    v34 = select(ex, _t38, v34);
                    v36 = select(ex, _t40, v36);
                    v38 = select(ex, _t41, v38);
                    v44 = select(ex, _t32, v44);
                    ex = m0; // 000f50
                    v34 = 0x00000000u; // 000f54
                    v3 = v43; // 000f58
                }
                ex = m20; // 000f5c
                v4 = ((v16 & 0x00000400u) | v5); // 000f60
                m0 = (0x00000000u != v39); // 000f6c
                vcc = (0x00000000u != v4); // 000f74
                m0 = and(vcc, m0); // 000f78
                ex = m0; m0 = true; // 000f7c
                uint _t43 = asuint(fsub(asfloat(v38), asfloat(v10))); // 000f84
                uint _t44 = asuint(fsub(asfloat(v36), asfloat(v11))); // 000f88
                uint _t45 = asuint(fmad(asfloat(v44), asfloat(_t43), asfloat(v10))); // 000f8c
                uint _t46 = asuint(fsub(asfloat(v22), asfloat(v9))); // 000f90
                uint _t47 = asuint(fmad(asfloat(v44), asfloat(_t44), asfloat(v11))); // 000f94
                uint _t48 = asuint(mul_legacy(asfloat(_t45), asfloat(_t45))); // 000f98
                uint _t49 = asuint(fmad(asfloat(v44), asfloat(_t46), asfloat(v9))); // 000f9c
                uint _t50 = asuint(fmad(asfloat(_t47), asfloat(_t47), asfloat(_t48))); // 000fa0
                uint _t51 = asuint(fmad(asfloat(_t49), asfloat(_t49), asfloat(_t50))); // 000fa4
                uint _t52 = asuint(rsq_(asfloat(_t51))); // 000fa8
                uint _t53 = asuint(mul_legacy(asfloat(_t52), asfloat(_t47))); // 000fac
                uint _t54 = asuint(mul_legacy(asfloat(_t52), asfloat(_t45))); // 000fb0
                uint _t55 = asuint(mul_legacy(asfloat(_t52), asfloat(_t49))); // 000fb4
                v4 = select(ex, _t52, v4);
                v5 = select(ex, _t44, v5);
                v9 = select(ex, _t55, v9);
                v10 = select(ex, _t54, v10);
                v11 = select(ex, _t53, v11);
                v22 = select(ex, _t51, v22);
            }
            ex = m26; // 000fb8
            v36 = v3; // 000fbc
        }
        ex = m24; // 000fc0
        v3 = 0x00000000u; // 000fc4
        v22 = (0x00000007u & v12); // 000fc8
        m64 = true; // 000fcc
        v4 = v3; // 000fd0
        v5 = v3; // 000fd4
        v8 = v3; // 000fd8
        ex = (0x00000007u != v22); // 000fdc
        b_0fe0 = ex; // 000fe0
        if (b_0fe0) {
            v3 = (0x00000490u & v16); // 000fec
            m70 = true; // 000ff4
            ex = (0x00000000u == v3); // 000ff8
            b_0ffc = ex; // 000ffc
            if (b_0ffc) {
                m74 = true; // 001008
                { uint2 w = raw_const(s_1_0, sh_1_0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s0=q0.x; s1=q0.y; s2=q0.z; s3=q0.w; } // 001010
                v5 = asuint(mul_legacy(asfloat(s1), asfloat(v10))); // 00101c
                v3 = asuint(fmad(asfloat(v11), fneg(asfloat(s0)), fneg(asfloat(v5)))); // 001020
                v3 = asuint(fmad(fneg(asfloat(v9)), asfloat(s2), asfloat(v3))); // 001028
                v37 = asuint(fadd(asfloat(0x3c23d70au), asfloat(v3))); // 001030
                v3 = 0x00000000u; // 001038
                v4 = v3; // 00103c
                v5 = v3; // 001040
                v8 = v3; // 001044
                ex = (0.0f <= asfloat(v37)); // 001048
                b_104c = ex; // 00104c
                if (b_104c) {
                    { float4 t = tex(s_0_4a0).Load(int3(int(v20), int(v21), 0)); v3 = asuint(t.x); } // 00105c
                    { uint2 w = raw_const(s_1_80, sh_1_80, 0x00000008u); s8 = view_dword(w, 0u); } // 001070
                    v4 = (v16 >> (0x00000006u & 31u)); // 001078
                    vcc = (0.0f == asfloat(v35)); // 00107c
                    v8 = 0x3f800000u; // 001080
                    v4 = (0x00000001u & v4); // 001084
                    { uint2 w = cbv_off(cb_1_120, 0x00000118u); s20 = view_dword(w, 0u); } // 00108c
                    { uint2 w = cbv_off(cb_1_120, 0x00000030u); uint4 q0 = view_dword4(w, 0u); s52=q0.x; s53=q0.y; s54=q0.z; s55=q0.w; } // 001094
                    m0 = (0x00000001u == v4); // 0010a0
                    vcc = and(vcc, m0); // 0010a8
                    s0 = s20 >> (0x00000001u & 31u); scc = (s0 != 0u); // 0010b0
                    s0 = 0x00000001u & s0; scc = (s0 != 0u); // 0010b4
                    scc = (s0 == 0x00000001u); // 0010b8
                    m78 = select(scc, true, false); // 0010bc
                    v3 = asuint(fsub(asfloat(v33), asfloat(v3))); // 0010c4
                    v3 = asuint(rcp_(asfloat(v3))); // 0010c8
                    v3 = asuint(mul_legacy(asfloat(s8), asfloat(v3))); // 0010cc
                    v33 = select(vcc, v3, v2); // 0010d0
                    vcc = !m72; // 0010d4
                    v3 = asuint(fadd(asfloat(0xc2960000u), asfloat(v33))); // 0010d8
                    v40 = asuint(fmad(asfloat(v33), asfloat(v26), asfloat(s52))); // 0010e0
                    v41 = asuint(fmad(asfloat(v33), asfloat(v24), asfloat(s53))); // 0010e8
                    v42 = asuint(fmad(asfloat(v33), asfloat(v25), asfloat(s54))); // 0010f0
                    v3 = asuint(saturate(mul_legacy(asfloat(0x3dcccccdu), asfloat(v3)))); // 0010f8
                    v35 = select(m78, v3, 0x3f800000u); // 001104
                    if (vcc) { // 00110c
                        v3 = 0x00000000u; // 001120
                        v39 = 0x3f800000u; // 001124
                        { uint2 w = raw_const(s_0_120, sh_0_120, 0x00000244u); uint2 q0 = view_dword2(w, 0u); s16=q0.x; s17=q0.y; } // 00112c
                        { uint2 w = cbv_off(cb_1_e0, 0x00000210u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; uint4 q4 = view_dword4(w, 4u); s12=q4.x; s13=q4.y; s14=q4.z; s15=q4.w; } // 001134
                        { uint2 w = cbv_off(cb_1_e0, 0x00000230u); uint4 q0 = view_dword4(w, 0u); s0=q0.x; s1=q0.y; s2=q0.z; s3=q0.w; } // 00113c
                        v4 = asuint(mul_legacy(asfloat(s8), asfloat(v40))); // 001148
                        v5 = asuint(mul_legacy(asfloat(s12), asfloat(v40))); // 00114c
                        v8 = asuint(mul_legacy(asfloat(s0), asfloat(v40))); // 001150
                        v4 = asuint(fmad(asfloat(s9), asfloat(v41), asfloat(v4))); // 001154
                        v5 = asuint(fmad(asfloat(s13), asfloat(v41), asfloat(v5))); // 001158
                        v8 = asuint(fmad(asfloat(s1), asfloat(v41), asfloat(v8))); // 00115c
                        v4 = asuint(fmad(asfloat(s10), asfloat(v42), asfloat(v4))); // 001160
                        v5 = asuint(fmad(asfloat(s14), asfloat(v42), asfloat(v5))); // 001164
                        v8 = asuint(fmad(asfloat(s2), asfloat(v42), asfloat(v8))); // 001168
                        v37 = asuint(fadd(asfloat(s11), asfloat(v4))); // 00116c
                        v38 = asuint(fadd(asfloat(s15), asfloat(v5))); // 001170
                        v8 = asuint(fadd(asfloat(s3), asfloat(v8))); // 001174
                        v4 = asuint(fmad(asfloat(v37), 2.0f, -1.0f)); // 001178
                        v5 = asuint(fmad(asfloat(v38), 2.0f, -1.0f)); // 001180
                        m0 = (abs(asfloat(v4)) <= 1.0f); // 00118c
                        m2 = (abs(asfloat(v5)) <= 1.0f); // 001194
                        v43 = (0x7fffffffu & v4); // 00119c
                        v44 = (0x7fffffffu & v5); // 0011a4
                        v4 = v3; // 0011ac
                        v5 = v3; // 0011b0
                        m0 = and(m0, m2); // 0011b4
                        m18 = true; ex = m0; // 0011b8
                        if (ex) { // 0011bc
                            v3 = 0x3f800000u; // 0011c8
                            s0 = 0x00000092u; // 0011cc
                            s1 = 0x00c00000u; // 0011d0
                            s2 = 0x14500000u; // 0011d8
                            s3 = 0x00000000u; // 0011e0
                            { float4 t = tex(s_0_4e0).SampleLevel(samp_1, float2(asfloat(v37), asfloat(v38)), asfloat(v3)); v3 = asuint(t.x); v4 = asuint(t.y); v5 = asuint(t.z); } // 0011e8
                            v37 = asuint(vmax(asfloat(v43), asfloat(v44))); // 0011f4
                            v37 = asuint(fadd(asfloat(0xbf666666u), asfloat(v37))); // 0011f8
                            v39 = asuint(saturate(mul_legacy(asfloat(0x41200000u), asfloat(v37)))); // 001200
                        }
                        ex = m18; // 00120c
                        v3 = asuint(fmad(asfloat(v4), asfloat(v8), fneg(asfloat(v3)))); // 001214
                        v3 = asuint(vmax(0.0f, asfloat(v3))); // 00121c
                        v3 = asuint(vmin(asfloat(v5), asfloat(v3))); // 001220
                        v3 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v3))); // 001224
                        v3 = asuint(exp2_(asfloat(v3))); // 00122c
                        v8 = asuint(saturate(fadd(asfloat(v3), asfloat(s17)))); // 001230
                        v5 = asuint(fsub(asfloat(s16), asfloat(v8))); // 001238
                        v8 = asuint(fmad(asfloat(v5), asfloat(v39), asfloat(v8))); // 00123c
                    }
                    s69 = s20 & 0x00000002u; scc = (s69 != 0u); // 001240
                    v39 = uint(int(asfloat(v28))); // 001254
                    v38 = uint(int(asfloat(v23))); // 001258
                    v44 = 0x00000000u; // 00125c
                    m0 = (0.0f < asfloat(v36)); // 001268
                    v5 = (0x0000003fu & v39); // 001270
                    v3 = (0x0000003fu & v38); // 001274
                    vcc = (0x00000000u == v22); // 001278
                    v28 = asuint(mul_legacy(asfloat(v33), asfloat(v29))); // 00127c
                    v43 = asuint(mul_legacy(asfloat(v33), asfloat(v30))); // 001280
                    v29 = asuint(mul_legacy(asfloat(v33), asfloat(v32))); // 001284
                    { uint2 w = raw_const(s_0_140, sh_0_140, 0x000005f0u); s54 = view_dword(w, 0u); } // 00128c
                    { float4 t = tex_array(s_0_5e0).Load(int4(int(v3), int(v5), int(v44), 0)); v3 = asuint(t.x); } // 001294
                    s2 = s54 & 0x0000003fu; scc = (s2 != 0u); // 0012a4
                    v4 = asuint(float(s2 & 0xffu)); // 0012a8
                    { uint2 w = cbv_off(cb_1_e0, 0x00000088u); uint2 q0 = view_dword2(w, 0u); s52=q0.x; s53=q0.y; } // 0012ac
                    { uint2 w = cbv_off(cb_1_e0, 0x000001c4u); s2 = view_dword(w, 0u); } // 0012b4
                    scc = (s2 != 0x00000000u); // 0012c0
                    m84 = select(scc, true, false); // 0012c4
                    scc = (s52 != 0x00000000u); // 0012c8
                    m82 = select(scc, true, false); // 0012cc
                    m2 = and(vcc, m0); // 0012d0
                    v3 = asuint(fmad(asfloat(0x3f1e377au), asfloat(v4), asfloat(v3))); // 0012d8
                    v4 = v44; // 0012e0
                    v23 = asuint(fract_(asfloat(v3))); // 0012e4
                    v5 = asuint(trunc_(asfloat(v23))); // 0012e8
                    v3 = asuint(fsub(asfloat(v23), asfloat(v5))); // 0012ec
                    v36 = asuint(sin_turns(asfloat(v3))); // 0012f0
                    v37 = asuint(cos_turns(asfloat(v3))); // 0012f4
                    ex = m2; m2 = true; // 0012f8
                    if (ex) { // 0012fc
                        { uint2 w = raw_at(s_0_260, sh_0_260, (v31 * 48u + 12u)); v3 = view_dword(w, 0u); } // 001314
                        v3 = (v3 >> (0x00000010u & 31u)); // 001320
                        { uint2 w = raw_at(s_0_60, sh_0_60, (v3 * 32u + 24u)); v3 = view_dword(w, 0u); } // 001324
                        v5 = (0x00300000u & v3); // 001330
                        v4 = bfe_u32(v3, 0x00000014u, 0x00000001u); // 001338
                        vcc = (0x00200000u == v5); // 001340
                        v44 = select(vcc, 0x00000001u, 0x00000000u); // 001348
                    }
                    ex = m2; // 001350
                    v3 = 0x3f800000u; // 00135c
                    m2 = (0x00000000u != v4); // 001360
                    v4 = v3; // 001368
                    v5 = v3; // 00136c
                    { uint2 w = cbv_off(cb_1_e0, 0x0000003cu); s8 = view_dword(w, 0u); } // 001374
                    scc = (s8 != 0x00000000u); // 001380
                    b_1384 = scc; // 001384
                    if (b_1384) {
                        v5 = asuint(mul_legacy(asfloat(v10), asfloat(v24))); // 001390
                        v4 = asuint(mul_legacy(asfloat(s88), 0.5f)); // 001394
                        vcc = (0x00000006u != v27); // 00139c
                        m14 = (0x00000000u != v44); // 0013a0
                        v3 = asuint(fmad(asfloat(v11), fneg(asfloat(v26)), fneg(asfloat(v5)))); // 0013a8
                        v5 = asuint(mul_legacy(asfloat(s88), -0.5f)); // 0013b0
                        v3 = asuint(fmad(fneg(asfloat(v9)), asfloat(v25), asfloat(v3))); // 0013b8
                        v3 = asuint(mul_legacy(asfloat(v3), asfloat(v34))); // 0013c0
                        { uint2 w = cbv_off(cb_1_e0, 0x00000060u); uint4 q0 = view_dword4(w, 0u); s60=q0.x; s61=q0.y; s62=q0.z; s63=q0.w; } // 0013c8
                        { uint2 w = cbv_off(cb_1_e0, 0x00000090u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; uint4 q8 = view_dword4(w, 8u); s24=q8.x; s25=q8.y; s26=q8.z; s27=q8.w; uint4 q12 = view_dword4(w, 12u); s28=q12.x; s29=q12.y; s30=q12.z; s31=q12.w; } // 0013d0
                        { uint2 w = cbv_off(cb_1_e0, 0x00000150u); uint4 q0 = view_dword4(w, 0u); s56=q0.x; s57=q0.y; s58=q0.z; s59=q0.w; } // 0013d8
                        { uint2 w = cbv_off(cb_1_e0, 0x000000d0u); uint4 q0 = view_dword4(w, 0u); s32=q0.x; s33=q0.y; s34=q0.z; s35=q0.w; uint4 q4 = view_dword4(w, 4u); s36=q4.x; s37=q4.y; s38=q4.z; s39=q4.w; uint4 q8 = view_dword4(w, 8u); s40=q8.x; s41=q8.y; s42=q8.z; s43=q8.w; uint4 q12 = view_dword4(w, 12u); s44=q12.x; s45=q12.y; s46=q12.z; s47=q12.w; } // 0013e0
                        v5 = asuint(med3_f32(asfloat(v3), asfloat(v5), asfloat(v4))); // 0013e8
                        v4 = asuint(fmul(vmin(abs(asfloat(v34)), asfloat(v4)), 0.5f)); // 0013f0
                        v3 = asuint(fmad(fneg(asfloat(s67)), asfloat(v23), 0.5f)); // 0013f8
                        v31 = select(vcc, v4, 0x00000000u); // 001400
                        vcc = m84; // 001404
                        v31 = asuint(fmad(asfloat(0x3fc00000u), abs(asfloat(v5)), asfloat(v31))); // 001408
                        v30 = s60; // 001418
                        v25 = asuint(fmad(asfloat(s60), fneg(asfloat(s58)), asfloat(v3))); // 00141c
                        v26 = asuint(fmad(asfloat(s61), fneg(asfloat(s58)), asfloat(v3))); // 001424
                        v5 = asuint(fmad(asfloat(s62), fneg(asfloat(s58)), asfloat(v3))); // 00142c
                        v3 = asuint(fmad(asfloat(s16), asfloat(v28), asfloat(s32))); // 001434
                        v4 = asuint(fmad(asfloat(s17), asfloat(v43), asfloat(s33))); // 00143c
                        v32 = asuint(fmad(asfloat(s18), asfloat(v29), asfloat(s34))); // 001444
                        v55 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(s59))); // 00144c
                        v24 = asuint(vmax(abs(asfloat(v3)), abs(asfloat(v4)))); // 001458
                        if (vcc) { // 001460
                            v27 = asuint(fadd(-0.5f, asfloat(v32))); // 001464
                            v27 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v27)))); // 001468
                            v27 = asuint(vmax(0.0f, asfloat(v27))); // 001474
                            v27 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v27))); // 001478
                            v24 = asuint(vmax(asfloat(v27), asfloat(v24))); // 001480
                        }
                        v27 = 0x00000008u; // 001484
                        m12 = true; // 001488
                        ex = (asfloat(v24) < asfloat(v25)); // 00148c
                        if (ex) { // 001490
                            v25 = 0xffffffffu; // 00149c
                            { uint2 w = raw_const(s_0_140, sh_0_140, 0x0000052cu); s8 = view_dword(w, 0u); } // 0014a4
                            scc = (s8 != 0x3f800000u); // 0014b0
                            if (scc) { // 0014b4
                                v25 = uint(asfloat(s68)); // 0014b8
                                v25 = (v25 * v39); // 0014c4
                                v25 = (v25 + v38); // 0014cc
                                v27 = (v25 >> (0x00000005u & 31u)); // 0014d0
                                v25 = (0x00000001u << (v25 & 31u)); // 0014d4
                                { uint2 w = raw_at(s_0_220, sh_0_220, (v27 * 4u)); v27 = view_dword(w, 0u); } // 0014e0
                                v25 = (v25 & v27); // 0014ec
                                vcc = (0x00000000u != v25); // 0014f0
                                v25 = select(vcc, 0xffffffffu, 0x00000000u); // 0014f4
                            }
                            vcc = (0xffffffffu == v25); // 0014fc
                            v27 = select(vcc, 0x00000009u, 0x00000008u); // 001500
                        }
                        ex = m12; // 001508
                        v46 = asuint(fmad(asfloat(s20), asfloat(v28), asfloat(s36))); // 00150c
                        v47 = asuint(fmad(asfloat(s21), asfloat(v43), asfloat(s37))); // 001514
                        v34 = asuint(fmad(asfloat(s22), asfloat(v29), asfloat(s38))); // 00151c
                        vcc = m84; // 001524
                        v25 = asuint(vmax(abs(asfloat(v46)), abs(asfloat(v47)))); // 001528
                        if (vcc) { // 001530
                            v44 = asuint(fadd(-0.5f, asfloat(v34))); // 001534
                            v44 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v44)))); // 001538
                            v44 = asuint(vmax(0.0f, asfloat(v44))); // 001544
                            v44 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v44))); // 001548
                            v25 = asuint(vmax(asfloat(v44), asfloat(v25))); // 001550
                        }
                        v49 = asuint(fmad(asfloat(s25), asfloat(v43), asfloat(s41))); // 001554
                        v48 = asuint(fmad(asfloat(s24), asfloat(v28), asfloat(s40))); // 00155c
                        vcc = (asfloat(v25) < asfloat(v26)); // 001564
                        v44 = (0x00000002u | v27); // 001568
                        v26 = asuint(vmax(abs(asfloat(v48)), abs(asfloat(v49)))); // 00156c
                        v51 = select(vcc, v44, v27); // 001574
                        v44 = asuint(fmad(asfloat(s26), asfloat(v29), asfloat(s42))); // 001578
                        vcc = m84; // 001580
                        if (vcc) { // 001584
                            v27 = asuint(fadd(-0.5f, asfloat(v44))); // 001588
                            v27 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v27)))); // 00158c
                            v27 = asuint(vmax(0.0f, asfloat(v27))); // 001598
                            v27 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v27))); // 00159c
                            v26 = asuint(vmax(asfloat(v27), asfloat(v26))); // 0015a4
                        }
                        v45 = s46; // 0015a8
                        v50 = asuint(fmad(asfloat(s29), asfloat(v43), asfloat(s45))); // 0015ac
                        v28 = asuint(fmad(asfloat(s28), asfloat(v28), asfloat(s44))); // 0015b4
                        v43 = (0x00000004u | v51); // 0015bc
                        vcc = (asfloat(v26) < asfloat(v5)); // 0015c0
                        v45 = asuint(fmad(asfloat(s30), asfloat(v29), asfloat(v45))); // 0015c4
                        v27 = asuint(vmax(abs(asfloat(v28)), abs(asfloat(v50)))); // 0015c8
                        v5 = select(vcc, v43, v51); // 0015d0
                        vcc = m84; // 0015d4
                        if (vcc) { // 0015d8
                            v29 = asuint(fadd(-0.5f, asfloat(v45))); // 0015dc
                            v29 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v29)))); // 0015e0
                            v29 = asuint(vmax(0.0f, asfloat(v29))); // 0015ec
                            v29 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v29))); // 0015f0
                            v27 = asuint(vmax(asfloat(v29), asfloat(v27))); // 0015f8
                        }
                        v43 = firstbitlow(v5); // 0015fc
                        s27 = 0x00000000u; // 001608
                        s26 = 0x14500000u; // 00160c
                        s25 = 0x00c00000u; // 001614
                        vcc = (0x00000001u == v43); // 00161c
                        m8 = (0x00000002u == v43); // 001620
                        m10 = (0x00000003u == v43); // 001628
                        s24 = 0x00000092u; // 001630
                        v4 = select(vcc, v47, v4); // 001634
                        v3 = select(vcc, v46, v3); // 001638
                        v47 = asuint(float(int(v43))); // 00163c
                        v4 = select(m8, v49, v4); // 001640
                        v3 = select(m8, v48, v3); // 001648
                        v5 = asuint(fadd(0.5f, asfloat(v47))); // 001650
                        v4 = select(m10, v50, v4); // 001654
                        v3 = select(m10, v28, v3); // 00165c
                        v4 = asuint(fadd(asfloat(v5), asfloat(v4))); // 001664
                        v28 = asuint(fadd(0.5f, asfloat(v3))); // 001668
                        v29 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(v4))); // 00166c
                        { float4 t = tex(s_0_3e0).SampleLevel(samp_1, float2(asfloat(v28), asfloat(v29)), 0.0f); v3 = asuint(t.x); v4 = asuint(t.y); v5 = asuint(t.z); } // 001678
                        m16 = (1.0f == asfloat(v3)); // 001688
                        m12 = (1.0f == asfloat(v4)); // 001690
                        m18 = (1.0f == asfloat(v5)); // 001698
                        v3 = 0x3f800000u; // 0016a0
                        m12 = and(m16, m12); // 0016a4
                        m12 = and(m18, m12); // 0016a8
                        v5 = v3; // 0016ac
                        m12 = m12; // 0016b0
                        v4 = v3; // 0016b4
                        m12 = (m12 != true); // 0016b8
                        if (m12) wave_flags[0u + (gi >> 6u)] = 1u; // 0016bc
                    }
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync(); // 0016bc console 64-lane s_bcnt1
    if (b_1384) {
        scc = (wave_flags[0u + (gi >> 6u)] != 0u); // 0016bc
        if (scc) { // 0016c0
            v3 = (0x00000009u + v43); // 0016d4
            v4 = asuint(fadd(asfloat(0xc20c0000u), asfloat(v33))); // 0016d8
            v5 = asuint(fadd(asfloat(v47), asfloat(v47))); // 0016e0
            v49 = asuint(rcp_(asfloat(s56))); // 0016e4
            v32 = select(vcc, v34, v32); // 0016e8
            v4 = asuint(saturate(mul_legacy(asfloat(0xbd4ccccdu), asfloat(v4)))); // 0016ec
            v32 = select(m8, v44, v32); // 0016f8
            v4 = asuint(fmad(asfloat(v5), asfloat(v4), 1.0f)); // 001700
            v34 = asuint(rcp_(asfloat(v4))); // 001708
            { uint2 w = raw_const(s_1_0, sh_1_0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s28=q0.x; s29=q0.y; s30=q0.z; s31=q0.w; } // 001710
            { uint2 w = cbv_off(cb_1_e0, (v3 * 16u + 8u)); v46 = view_dword(w, 0u); } // 001718
            { uint2 w = cbv_off(cb_1_e0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; } // 001720
            { uint2 w = cbv_off(cb_1_e0, 0x00000130u); uint4 q0 = view_dword4(w, 0u); s24=q0.x; s25=q0.y; s26=q0.z; s27=q0.w; } // 00172c
            v3 = asuint(mul_legacy(asfloat(s29), asfloat(v10))); // 001738
            v47 = s21; // 00173c
            v48 = s17; // 001740
            v3 = asuint(fmad(asfloat(s28), asfloat(v11), asfloat(v3))); // 001744
            v47 = select(vcc, v47, s20); // 001748
            v5 = select(vcc, v48, s16); // 00174c
            v48 = s25; // 001750
            v3 = asuint(fmad(asfloat(s30), asfloat(v9), asfloat(v3))); // 001754
            m16 = (0x00000000u == v43); // 00175c
            v47 = select(m8, s22, v47); // 001764
            v5 = select(m8, s18, v5); // 00176c
            v4 = select(vcc, v48, s24); // 001774
            v48 = asuint(saturate(fadd(asfloat(v3), 1.0f))); // 001778
            m12 = (0.0f < asfloat(v3)); // 001780
            v47 = select(m10, s23, v47); // 001788
            v5 = select(m10, s19, v5); // 001790
            v44 = select(m8, s26, v4); // 001798
            v48 = asuint(mul_legacy(asfloat(v48), asfloat(v49))); // 0017a0
            v4 = select(m10, v45, v32); // 0017a4
            v45 = asuint(mul_legacy(asfloat(v34), asfloat(v31))); // 0017ac
            v32 = v23; // 0017b0
            v31 = select(m10, s27, v44); // 0017b4
            v44 = asuint(fmad(asfloat(v48), asfloat(v47), asfloat(v5))); // 0017bc
            v34 = v5; // 0017c4
            m14 = and(m14, m12); // 0017c8
            m14 = and(m16, m14); // 0017cc
            v31 = asuint(vmin(asfloat(v44), asfloat(v31))); // 0017d0
            v4 = asuint(fmad(fneg(asfloat(v45)), asfloat(v46), asfloat(v4))); // 0017d8
            ex = m14; m14 = true; // 0017e0
            uint _t56 = asuint(fsub(1.0f, abs(asfloat(v3)))); // 0017e4
            uint _t57 = asuint(fmad(asfloat(0x40e00000u), asfloat(_t56), 2.0f)); // 0017ec
            uint _t58 = asuint(fadd(asfloat(_t57), asfloat(v23))); // 0017f8
            uint _t59 = asuint(mul_legacy(asfloat(_t57), asfloat(v5))); // 0017fc
            v3 = select(ex, _t57, v3);
            v32 = select(ex, _t58, v32);
            v34 = select(ex, _t59, v34);
            ex = m14; // 001800
            v3 = asuint(fsub(asfloat(v4), asfloat(v34))); // 001814
            v4 = asuint(fsub(1.0f, asfloat(v8))); // 001818
            v3 = asuint(fmad(fneg(asfloat(v31)), asfloat(v32), asfloat(v3))); // 00181c
            v4 = asuint(saturate(mul_legacy(asfloat(0x3faaaaabu), asfloat(v4)))); // 001824
            { uint2 w = cbv_off(cb_1_e0, 0x00000050u); uint4 q0 = view_dword4(w, 0u); s28=q0.x; s29=q0.y; s30=q0.z; s31=q0.w; } // 001834
            { uint2 w = cbv_off(cb_0_860, 0x0000073cu); s31 = view_dword(w, 0u); } // 001848
            { uint2 w = cbv_off(cb_0_860, 0x00000740u); uint4 q0 = view_dword4(w, 0u); s32=q0.x; s33=q0.y; s34=q0.z; s35=q0.w; } // 001850
            { uint2 w = cbv_off(cb_1_100, 0x000000c0u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 001858
            v31 = asuint(fsub(asfloat(v42), asfloat(s18))); // 001864
            s18 = s31 & 0x00000003u; scc = (s18 != 0u); // 001868
            scc = (s18 != 0x00000000u); // 00186c
            m14 = (asfloat(s35) > asfloat(v31)); // 001870
            m18 = select(scc, true, false); // 001878
            m14 = and(m14, m18); // 00187c
            ex = m14; m14 = true; // 001880
            if (ex) { // 001884
                v34 = s34; // 001890
                v43 = s33; // 001894
                v45 = s32; // 001898
                s18 = s31 & 0x00000008u; scc = (s18 != 0u); // 00189c
                scc = (s18 != 0x00000000u); // 0018a0
                { uint2 w = cbv_off(cb_0_860, 0x00000730u); uint4 q0 = view_dword4(w, 0u); s36=q0.x; s37=q0.y; s38=q0.z; s39=q0.w; } // 0018a8
                v32 = s38; // 0018b4
                v42 = s37; // 0018b8
                v44 = s36; // 0018bc
                if (scc) { // 0018c0
                    v32 = asuint(fsub(asfloat(v40), asfloat(s16))); // 0018c4
                    v34 = asuint(fsub(asfloat(v41), asfloat(s17))); // 0018c8
                    s40 = 0x00000092u; // 0018d4
                    s41 = 0x00c00000u; // 0018d8
                    s42 = 0x14500000u; // 0018e0
                    s43 = 0x00000000u; // 0018e8
                    { uint2 w = cbv_off(cb_0_8a0, 0x00000000u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; } // 0018f0
                    v42 = asuint(mul_legacy(asfloat(s22), 0.5f)); // 0018fc
                    v43 = asuint(mul_legacy(asfloat(s23), 0.5f)); // 001904
                    v44 = asuint(fmad(-0.5f, asfloat(s22), asfloat(v32))); // 00190c
                    v45 = asuint(fmad(-0.5f, asfloat(s23), asfloat(v34))); // 001914
                    v40 = asuint(rcp_(asfloat(s22))); // 00191c
                    v44 = asuint(fsub(asfloat(v44), asfloat(s20))); // 001920
                    v45 = asuint(fsub(asfloat(v45), asfloat(s21))); // 001924
                    v42 = asuint(rcp_(asfloat(v42))); // 001928
                    v43 = asuint(rcp_(asfloat(v43))); // 00192c
                    v42 = asuint(saturate(mul_legacy(abs(asfloat(v44)), asfloat(v42)))); // 001930
                    v41 = asuint(rcp_(asfloat(s23))); // 001938
                    v43 = asuint(saturate(mul_legacy(abs(asfloat(v45)), asfloat(v43)))); // 00193c
                    v45 = asuint(rcp_(asfloat(s18))); // 001944
                    v48 = asuint(vmax(asfloat(v42), asfloat(v43))); // 001948
                    v42 = asuint(fsub(asfloat(v32), asfloat(s20))); // 00194c
                    v43 = asuint(fsub(asfloat(v34), asfloat(s21))); // 001950
                    v44 = asuint(rcp_(asfloat(s19))); // 00195c
                    v32 = asuint(fsub(asfloat(v32), asfloat(s16))); // 001960
                    v49 = asuint(mul_legacy(asfloat(v42), asfloat(v40))); // 001964
                    v50 = asuint(fmad(fneg(asfloat(v43)), asfloat(v41), 1.0f)); // 001968
                    v34 = asuint(fsub(asfloat(v34), asfloat(s17))); // 001970
                    v32 = asuint(mul_legacy(asfloat(v32), asfloat(v45))); // 001974
                    v48 = asuint(fadd(asfloat(0xbf4ccccdu), asfloat(v48))); // 001978
                    v34 = asuint(fmad(fneg(asfloat(v34)), asfloat(v44), 1.0f)); // 001980
                    v48 = asuint(saturate(mul_legacy(asfloat(0x40a00001u), asfloat(v48)))); // 001988
                    v51 = asuint(fmad(-2.0f, asfloat(v48), asfloat(0x40400000u))); // 001994
                    v48 = asuint(mul_legacy(asfloat(v48), asfloat(v48))); // 00199c
                    { float4 t = tex(s_0_4c0).SampleLevel(samp_1, float2(asfloat(v49), asfloat(v50)), 0.0f); v40 = asuint(t.x); v41 = asuint(t.y); v42 = asuint(t.z); v43 = asuint(t.w); } // 0019a4
                    v48 = asuint(mul_legacy(asfloat(v48), asfloat(v51))); // 0019bc
                    { float4 t = tex(s_0_380).SampleLevel(samp_1, float2(asfloat(v32), asfloat(v34)), 0.0f); v44 = asuint(t.x); v45 = asuint(t.y); v46 = asuint(t.z); v47 = asuint(t.w); } // 0019c4
                    v44 = asuint(fsub(asfloat(v44), asfloat(v40))); // 0019e0
                    v45 = asuint(fsub(asfloat(v45), asfloat(v41))); // 0019e4
                    v46 = asuint(fsub(asfloat(v46), asfloat(v42))); // 0019e8
                    v47 = asuint(fsub(asfloat(v47), asfloat(v43))); // 0019ec
                    v51 = asuint(fmad(asfloat(v48), asfloat(v44), asfloat(v40))); // 0019f0
                    v52 = asuint(fmad(asfloat(v48), asfloat(v45), asfloat(v41))); // 0019f8
                    v53 = asuint(fmad(asfloat(v48), asfloat(v46), asfloat(v42))); // 001a00
                    v54 = asuint(fmad(asfloat(v48), asfloat(v47), asfloat(v43))); // 001a08
                    { float4 t = tex(s_0_720).SampleLevel(samp_1, float2(asfloat(v49), asfloat(v50)), 0.0f); v40 = asuint(t.x); v41 = asuint(t.y); v42 = asuint(t.z); v43 = asuint(t.w); } // 001a14
                    { float4 t = tex(s_0_340).SampleLevel(samp_1, float2(asfloat(v32), asfloat(v34)), 0.0f); v44 = asuint(t.x); v45 = asuint(t.y); v46 = asuint(t.z); v47 = asuint(t.w); } // 001a30
                    v32 = asuint(fsub(asfloat(v44), asfloat(v40))); // 001a40
                    v34 = asuint(fsub(asfloat(v45), asfloat(v41))); // 001a44
                    v44 = asuint(fsub(asfloat(v46), asfloat(v42))); // 001a48
                    v45 = asuint(fsub(asfloat(v47), asfloat(v43))); // 001a4c
                    v40 = asuint(fmad(asfloat(v48), asfloat(v32), asfloat(v40))); // 001a50
                    v34 = asuint(fmad(asfloat(v48), asfloat(v34), asfloat(v41))); // 001a54
                    v41 = asuint(fmad(asfloat(v48), asfloat(v44), asfloat(v42))); // 001a5c
                    v46 = asuint(fmad(asfloat(v48), asfloat(v45), asfloat(v43))); // 001a64
                    v44 = asuint(mul_legacy(asfloat(v51), asfloat(v54))); // 001a6c
                    v42 = asuint(mul_legacy(asfloat(v52), asfloat(v54))); // 001a70
                    v32 = asuint(mul_legacy(asfloat(v53), asfloat(v54))); // 001a74
                    v43 = asuint(mul_legacy(asfloat(v34), asfloat(v46))); // 001a78
                    v45 = asuint(mul_legacy(asfloat(v40), asfloat(v46))); // 001a7c
                    v34 = asuint(mul_legacy(asfloat(v41), asfloat(v46))); // 001a80
                }
                s16 = s31 & 0x00000028u; scc = (s16 != 0u); // 001a84
                scc = (s16 == 0x00000028u); // 001a88
                if (scc) { // 001a8c
                    v44 = asuint(mul_legacy(asfloat(s36), asfloat(v44))); // 001a90
                    v42 = asuint(mul_legacy(asfloat(s37), asfloat(v42))); // 001a94
                    v32 = asuint(mul_legacy(asfloat(s38), asfloat(v32))); // 001a98
                    v45 = asuint(mul_legacy(asfloat(s32), asfloat(v45))); // 001a9c
                    v43 = asuint(mul_legacy(asfloat(s33), asfloat(v43))); // 001aa0
                    v34 = asuint(mul_legacy(asfloat(s34), asfloat(v34))); // 001aa4
                }
                s16 = s31 & 0x00000010u; scc = (s16 != 0u); // 001aa8
                scc = (s16 != 0x00000000u); // 001aac
                if (scc) { // 001ab0
                    { uint2 w = cbv_off(cb_0_860, 0x00000700u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; } // 001ac0
                    v40 = asuint(fsub(asfloat(s16), asfloat(v44))); // 001acc
                    v41 = asuint(fsub(asfloat(s17), asfloat(v42))); // 001ad0
                    v46 = asuint(fsub(asfloat(s18), asfloat(v32))); // 001ad4
                    v47 = asuint(fsub(asfloat(s20), asfloat(v45))); // 001ad8
                    v48 = asuint(fsub(asfloat(s21), asfloat(v43))); // 001adc
                    v49 = asuint(fsub(asfloat(s22), asfloat(v34))); // 001ae0
                    v44 = asuint(fmad(asfloat(s19), asfloat(v40), asfloat(v44))); // 001ae4
                    v42 = asuint(fmad(asfloat(s19), asfloat(v41), asfloat(v42))); // 001ae8
                    v32 = asuint(fmad(asfloat(s19), asfloat(v46), asfloat(v32))); // 001aec
                    v45 = asuint(fmad(asfloat(s19), asfloat(v47), asfloat(v45))); // 001af0
                    v43 = asuint(fmad(asfloat(s19), asfloat(v48), asfloat(v43))); // 001af4
                    v34 = asuint(fmad(asfloat(s19), asfloat(v49), asfloat(v34))); // 001af8
                }
                v40 = asuint(vmax(asfloat(0x38d1b717u), fneg(asfloat(s66)))); // 001b04
                v41 = asuint(vmax(asfloat(v45), asfloat(v44))); // 001b10
                v42 = asuint(vmax(asfloat(v43), asfloat(v42))); // 001b14
                v32 = asuint(vmax(asfloat(v34), asfloat(v32))); // 001b18
                v31 = asuint(fsub(asfloat(s35), asfloat(v31))); // 001b1c
                v40 = asuint(rcp_(asfloat(v40))); // 001b20
                v34 = asuint(fadd(asfloat(v42), asfloat(v41))); // 001b24
                v32 = asuint(fadd(asfloat(v34), asfloat(v32))); // 001b28
                v31 = asuint(mul_legacy(asfloat(v31), asfloat(v40))); // 001b2c
                v32 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v32))); // 001b30
                { uint2 w = cbv_off(cb_1_e0, 0x0000004cu); s16 = view_dword(w, 0u); } // 001b3c
                v31 = asuint(vmax(0.0f, asfloat(v31))); // 001b44
                v31 = asuint(mul_legacy(asfloat(v32), asfloat(v31))); // 001b48
                v31 = asuint(mul_legacy(asfloat(s16), asfloat(v31))); // 001b50
                v31 = asuint(exp2_(asfloat(v31))); // 001b54
                v31 = asuint(fsub(1.0f, asfloat(v31))); // 001b58
                v4 = asuint(vmax(asfloat(v4), asfloat(v31))); // 001b5c
            }
            ex = m14; // 001b60
            v4 = asuint(saturate(vmax(asfloat(v4), asfloat(v4)))); // 001b6c
            v4 = asuint(fmad(asfloat(s29), asfloat(v4), asfloat(s28))); // 001b74
            { uint2 w = cbv_off(cb_1_e0, 0x00000070u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 001b80
            v31 = s16; // 001b8c
            v31 = select(vcc, s17, v31); // 001b90
            v31 = select(m8, s18, v31); // 001b98
            v31 = select(m10, s19, v31); // 001ba0
            v34 = asuint(mul_legacy(asfloat(v4), asfloat(v31))); // 001ba8
            v4 = select(vcc, s61, v30); // 001bac
            v30 = (0x00000008u & v12); // 001bb4
            v31 = 0x3f800000u; // 001bb8
            v4 = select(m8, s62, v4); // 001bbc
            m8 = true; // 001bc4
            v4 = select(m10, s63, v4); // 001bc8
            ex = (0x00000000u == v30); // 001bd0
            if (ex) { // 001bd4
                { float4 t = tex(s_0_760).Load(int3(int(v38), int(v39), 0)); v31 = asuint(t.x); } // 001be8
            }
            ex = m8; // 001bf4
            v30 = 0x00000000u; // 001bf8
            m8 = true; // 001bfc
            ex = (0.0f < asfloat(v31)); // 001c04
            uint _t60 = asuint(fadd(asfloat(s30), -1.0f)); // 001c08
            uint _t61 = asuint(fmad(asfloat(_t60), asfloat(v31), 1.0f)); // 001c10
            uint _t62 = asuint(mul_legacy(asfloat(_t61), asfloat(v4))); // 001c18
            uint _t63 = v31; // 001c1c
            v4 = select(ex, _t62, v4);
            v30 = select(ex, _t63, v30);
            ex = m8; // 001c20
            v31 = asuint(fadd(asfloat(v36), asfloat(v36))); // 001c2c
            v32 = asuint(mul_legacy(0.5f, asfloat(v37))); // 001c30
            v39 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(v36))); // 001c34
            v43 = asuint(mul_legacy(0.5f, asfloat(v36))); // 001c3c
            v44 = asuint(mul_legacy(asfloat(0xbe000000u), asfloat(v37))); // 001c40
            v38 = asuint(fmad(asfloat(s58), fneg(asfloat(v37)), asfloat(v28))); // 001c48
            v40 = asuint(fmad(asfloat(s58), asfloat(v31), asfloat(v28))); // 001c50
            v41 = asuint(fmad(asfloat(s59), asfloat(v32), asfloat(v29))); // 001c58
            v42 = asuint(fmad(asfloat(s59), asfloat(v39), asfloat(v29))); // 001c60
            s8 = 0x00003092u; // 001c68
            s9 = 0x00c00000u; // 001c6c
            s10 = 0x18500000u; // 001c74
            s11 = 0x00000000u; // 001c7c
            v43 = asuint(fmad(asfloat(s58), asfloat(v43), asfloat(v28))); // 001c80
            v44 = asuint(fmad(asfloat(s59), asfloat(v44), asfloat(v29))); // 001c88
            v31 = asuint(tex(s_0_360).SampleCmpLevelZero(samp_2, float2(asfloat(v40), asfloat(v41)), asfloat(v3))); // 001c94
            v32 = asuint(tex(s_0_360).SampleCmpLevelZero(samp_2, float2(asfloat(v38), asfloat(v42)), asfloat(v3))); // 001ca0
            v39 = asuint(tex(s_0_360).SampleCmpLevelZero(samp_2, float2(asfloat(v43), asfloat(v44)), asfloat(v3))); // 001cac
            m8 = (m12 != true); // 001cbc
            v31 = asuint(fadd(asfloat(v31), asfloat(v32))); // 001cc4
            v31 = asuint(fadd(asfloat(v31), asfloat(v39))); // 001ccc
            v39 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v31))); // 001cd0
            v31 = 0x3f800000u; // 001cd8
            vcc = (asfloat(0x38d1b717u) <= asfloat(v39)); // 001cdc
            v45 = v31; // 001ce4
            v32 = v31; // 001ce8
            m8 = or(m8, vcc); // 001cec
            m32 = true; ex = m8; // 001cf0
            if (ex) { // 001cf4
                v30 = asuint(fmul(fmad(asfloat(v30), 0.5f, 0.5f), 2.0f)); // 001cf8
                v31 = asuint(mul_legacy(asfloat(v4), asfloat(v36))); // 001d00
                v46 = v28; // 001d0c
                s28 = 0x00000092u; // 001d10
                v30 = asuint(mul_legacy(asfloat(v4), asfloat(v30))); // 001d14
                s29 = 0x00c00000u; // 001d18
                s30 = 0x14000000u; // 001d20
                s31 = 0x00000000u; // 001d24
                v48 = v28; // 001d28
                v45 = asuint(mul_legacy(asfloat(v30), asfloat(v5))); // 001d2c
                v5 = asuint(mul_legacy(asfloat(s58), asfloat(v31))); // 001d30
                v30 = asuint(mul_legacy(asfloat(v4), asfloat(v37))); // 001d34
                v31 = asuint(mul_legacy(asfloat(v31), asfloat(v55))); // 001d38
                v36 = asuint(mul_legacy(asfloat(0x3f7746eau), asfloat(v5))); // 001d3c
                v32 = asuint(mul_legacy(asfloat(s58), asfloat(v30))); // 001d44
                v30 = asuint(mul_legacy(asfloat(v30), asfloat(v55))); // 001d48
                v47 = asuint(mul_legacy(asfloat(0x3f3504f1u), asfloat(v31))); // 001d4c
                v36 = asuint(fmad(asfloat(0x3e8483efu), asfloat(v32), fneg(asfloat(v36)))); // 001d54
                v37 = asuint(mul_legacy(asfloat(0x3f7746eau), asfloat(v30))); // 001d60
                v47 = asuint(fmad(asfloat(0xbf3504f5u), asfloat(v30), fneg(asfloat(v47)))); // 001d68
                v46 = asuint(fmad(asfloat(0x3d3504f3u), asfloat(v36), asfloat(v46))); // 001d74
                v37 = asuint(fmad(asfloat(0x3e8483efu), asfloat(v31), asfloat(v37))); // 001d7c
                v36 = v29; // 001d84
                v36 = asuint(fmad(asfloat(0x3d3504f3u), asfloat(v37), asfloat(v36))); // 001d88
                v37 = v3; // 001d90
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v46), asfloat(v36)), 0.0f); v36 = asuint(t.x); } // 001d98
                v46 = asuint(mul_legacy(asfloat(0x3f3504f1u), asfloat(v32))); // 001da4
                v37 = asuint(fmad(asfloat(0xbd3504f3u), asfloat(v45), asfloat(v37))); // 001dac
                v46 = asuint(fmad(asfloat(0x3f3504f5u), asfloat(v5), fneg(asfloat(v46)))); // 001db4
                v48 = asuint(fmad(asfloat(0x3dc2beedu), asfloat(v46), asfloat(v48))); // 001dc0
                v46 = v29; // 001dc8
                v46 = asuint(fmad(asfloat(0x3dc2beedu), asfloat(v47), asfloat(v46))); // 001dcc
                v47 = v3; // 001dd4
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 001dd8
                v47 = asuint(fmad(asfloat(0xbdc2beedu), asfloat(v45), asfloat(v47))); // 001de4
                v48 = v28; // 001dec
                vcc = (asfloat(v37) > asfloat(v36)); // 001df4
                v37 = select(vcc, 0x3f74afb1u, 0x00000000u); // 001df8
                v36 = asuint(mul_legacy(asfloat(v37), asfloat(v36))); // 001e04
                m8 = (asfloat(v47) > asfloat(v46)); // 001e0c
                v47 = select(m8, 0x3f67a822u, 0x00000000u); // 001e14
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 001e20
                v46 = asuint(mul_legacy(asfloat(0x3e8483f2u), asfloat(v5))); // 001e24
                v37 = asuint(fadd(asfloat(v47), asfloat(v37))); // 001e2c
                v47 = asuint(mul_legacy(asfloat(0x3e8483f2u), asfloat(v30))); // 001e30
                v46 = asuint(fmad(asfloat(0x3f7746eau), asfloat(v32), fneg(asfloat(v46)))); // 001e38
                v47 = asuint(fmad(asfloat(0x3f7746eau), asfloat(v31), asfloat(v47))); // 001e44
                v48 = asuint(fmad(asfloat(0x3e214c66u), asfloat(v46), asfloat(v48))); // 001e4c
                v46 = v29; // 001e54
                v46 = asuint(fmad(asfloat(0x3e214c66u), asfloat(v47), asfloat(v46))); // 001e58
                v47 = v3; // 001e60
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 001e64
                v47 = asuint(fmad(asfloat(0xbe214c66u), asfloat(v45), asfloat(v47))); // 001e70
                v48 = v28; // 001e78
                m10 = (asfloat(v47) > asfloat(v46)); // 001e80
                v47 = select(m10, 0x3f57ace6u, 0x00000000u); // 001e88
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 001e94
                v46 = asuint(mul_legacy(asfloat(0x3f7746e8u), asfloat(v32))); // 001e98
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 001ea0
                v47 = asuint(mul_legacy(asfloat(0x3f7746e8u), asfloat(v31))); // 001ea4
                v46 = asuint(fmad(asfloat(0xbe8483fbu), asfloat(v5), fneg(asfloat(v46)))); // 001eac
                v47 = asuint(fmad(asfloat(0x3e8483fbu), asfloat(v30), fneg(asfloat(v47)))); // 001eb8
                v48 = asuint(fmad(asfloat(0x3e6b26a9u), asfloat(v46), asfloat(v48))); // 001ec4
                v46 = v29; // 001ecc
                v46 = asuint(fmad(asfloat(0x3e6b26a9u), asfloat(v47), asfloat(v46))); // 001ed0
                v47 = v3; // 001ed8
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 001edc
                v47 = asuint(fmad(asfloat(0xbe6b26a9u), asfloat(v45), asfloat(v47))); // 001ee8
                v48 = v28; // 001ef0
                m12 = (asfloat(v47) > asfloat(v46)); // 001ef8
                v47 = select(m12, 0x3f453656u, 0x00000000u); // 001f00
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 001f0c
                v46 = asuint(mul_legacy(asfloat(0x3f3504f3u), asfloat(v5))); // 001f10
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 001f18
                v47 = asuint(mul_legacy(asfloat(0x3f3504f3u), asfloat(v30))); // 001f1c
                v46 = asuint(fmad(asfloat(0x3f3504f4u), asfloat(v32), asfloat(v46))); // 001f24
                v47 = asuint(fmad(asfloat(0x3f3504f4u), asfloat(v31), fneg(asfloat(v47)))); // 001f2c
                v48 = asuint(fmad(asfloat(0x3e9edebeu), asfloat(v46), asfloat(v48))); // 001f38
                v46 = v29; // 001f40
                v46 = asuint(fmad(asfloat(0x3e9edebeu), asfloat(v47), asfloat(v46))); // 001f44
                v47 = v3; // 001f4c
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 001f50
                v47 = asuint(fmad(asfloat(0xbe9edebeu), asfloat(v45), asfloat(v47))); // 001f5c
                v48 = v28; // 001f64
                m14 = (asfloat(v47) > asfloat(v46)); // 001f6c
                v47 = select(m14, 0x3f3090a1u, 0x00000000u); // 001f74
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 001f80
                v46 = asuint(mul_legacy(asfloat(0x3e8483fdu), asfloat(v32))); // 001f84
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 001f8c
                v47 = asuint(mul_legacy(asfloat(0x3e8483fdu), asfloat(v31))); // 001f90
                v46 = asuint(fmad(asfloat(0xbf7746e8u), asfloat(v5), fneg(asfloat(v46)))); // 001f98
                v47 = asuint(fmad(asfloat(0x3f7746e8u), asfloat(v30), fneg(asfloat(v47)))); // 001fa4
                v48 = asuint(fmad(asfloat(0x3ecc1ca0u), asfloat(v46), asfloat(v48))); // 001fb0
                v46 = v29; // 001fb8
                v46 = asuint(fmad(asfloat(0x3ecc1ca0u), asfloat(v47), asfloat(v46))); // 001fbc
                v47 = v3; // 001fc4
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 001fc8
                v47 = asuint(fmad(asfloat(0xbecc1ca0u), asfloat(v45), asfloat(v47))); // 001fd4
                v48 = v28; // 001fdc
                m16 = (asfloat(v47) > asfloat(v46)); // 001fe4
                v47 = select(m16, 0x3f19f1b0u, 0x00000000u); // 001fec
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 001ff8
                v46 = asuint(mul_legacy(asfloat(0x3e8483b2u), asfloat(v32))); // 001ffc
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 002004
                v47 = asuint(mul_legacy(asfloat(0x3e8483b2u), asfloat(v31))); // 002008
                v46 = asuint(fmad(asfloat(0x3f7746f2u), asfloat(v5), fneg(asfloat(v46)))); // 002010
                v47 = asuint(fmad(asfloat(0xbf7746f2u), asfloat(v30), fneg(asfloat(v47)))); // 00201c
                v48 = asuint(fmad(asfloat(0x3efcfb72u), asfloat(v46), asfloat(v48))); // 002028
                v46 = v29; // 002030
                v46 = asuint(fmad(asfloat(0x3efcfb72u), asfloat(v47), asfloat(v46))); // 002034
                v47 = v3; // 00203c
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 002040
                v47 = asuint(fmad(asfloat(0xbefcfb72u), asfloat(v45), asfloat(v47))); // 00204c
                v48 = v28; // 002054
                m18 = (asfloat(v47) > asfloat(v46)); // 00205c
                v47 = select(m18, 0x3f018247u, 0x00000000u); // 002064
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 002070
                v46 = asuint(mul_legacy(asfloat(0x3f3504f8u), asfloat(v5))); // 002074
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 00207c
                v47 = asuint(mul_legacy(asfloat(0x3f3504f8u), asfloat(v30))); // 002080
                v46 = asuint(fmad(asfloat(0x3f3504efu), asfloat(v32), fneg(asfloat(v46)))); // 002088
                v47 = asuint(fmad(asfloat(0x3f3504efu), asfloat(v31), asfloat(v47))); // 002094
                v48 = asuint(fmad(asfloat(0x3f189d5fu), asfloat(v46), asfloat(v48))); // 00209c
                v46 = v29; // 0020a4
                v46 = asuint(fmad(asfloat(0x3f189d5fu), asfloat(v47), asfloat(v46))); // 0020a8
                v47 = v3; // 0020b0
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 0020b4
                v47 = asuint(fmad(asfloat(0xbf189d5fu), asfloat(v45), asfloat(v47))); // 0020c0
                v48 = v28; // 0020c8
                m18 = (asfloat(v47) > asfloat(v46)); // 0020d0
                v47 = select(m18, 0x3ecec542u, 0x00000000u); // 0020d8
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 0020e4
                v46 = asuint(mul_legacy(asfloat(0x3f7746e7u), asfloat(v32))); // 0020e8
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 0020f0
                v47 = asuint(mul_legacy(asfloat(0x3f7746e7u), asfloat(v31))); // 0020f4
                v46 = asuint(fmad(asfloat(0x3e848408u), asfloat(v5), fneg(asfloat(v46)))); // 0020fc
                v47 = asuint(fmad(asfloat(0xbe848408u), asfloat(v30), fneg(asfloat(v47)))); // 002108
                v48 = asuint(fmad(asfloat(0x3f3452f1u), asfloat(v46), asfloat(v48))); // 002114
                v46 = v29; // 00211c
                v46 = asuint(fmad(asfloat(0x3f3452f1u), asfloat(v47), asfloat(v46))); // 002120
                v47 = v3; // 002128
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 00212c
                v47 = asuint(fmad(asfloat(0xbf3452f1u), asfloat(v45), asfloat(v47))); // 002138
                v48 = v28; // 002140
                m18 = (asfloat(v47) > asfloat(v46)); // 002148
                v47 = select(m18, 0x3e975a1eu, 0x00000000u); // 002150
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 00215c
                v46 = asuint(mul_legacy(asfloat(0x3e848388u), asfloat(v5))); // 002160
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 002168
                v47 = asuint(mul_legacy(asfloat(0x3e848388u), asfloat(v30))); // 00216c
                v46 = asuint(fmad(asfloat(0x3f7746f8u), asfloat(v32), asfloat(v46))); // 002174
                v47 = asuint(fmad(asfloat(0x3f7746f8u), asfloat(v31), fneg(asfloat(v47)))); // 00217c
                v48 = asuint(fmad(asfloat(0x3f518867u), asfloat(v46), asfloat(v48))); // 002188
                v46 = v29; // 002190
                v46 = asuint(fmad(asfloat(0x3f518867u), asfloat(v47), asfloat(v46))); // 002194
                v47 = v3; // 00219c
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 0021a0
                v47 = asuint(fmad(asfloat(0xbf518867u), asfloat(v45), asfloat(v47))); // 0021ac
                v48 = v28; // 0021b4
                m18 = (asfloat(v47) > asfloat(v46)); // 0021bc
                v47 = select(m18, 0x3e39de64u, 0x00000000u); // 0021c4
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 0021d0
                v46 = asuint(mul_legacy(asfloat(0x3f350507u), asfloat(v32))); // 0021d4
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 0021dc
                v47 = asuint(mul_legacy(asfloat(0x3f350507u), asfloat(v31))); // 0021e0
                v46 = asuint(fmad(asfloat(0xbf3504e0u), asfloat(v5), fneg(asfloat(v46)))); // 0021e8
                v47 = asuint(fmad(asfloat(0x3f3504e0u), asfloat(v30), fneg(asfloat(v47)))); // 0021f4
                v48 = asuint(fmad(asfloat(0x3f702af7u), asfloat(v46), asfloat(v48))); // 002200
                v46 = v29; // 002208
                v46 = asuint(fmad(asfloat(0x3f702af7u), asfloat(v47), asfloat(v46))); // 00220c
                v47 = v3; // 002214
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 002218
                v47 = asuint(fmad(asfloat(0xbf702af7u), asfloat(v45), asfloat(v47))); // 002224
                v48 = v28; // 00222c
                m18 = (asfloat(v47) > asfloat(v46)); // 002234
                v47 = select(m18, 0x3d7d5090u, 0x00000000u); // 00223c
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 002248
                v46 = asuint(mul_legacy(asfloat(0x3f7746e9u), asfloat(v5))); // 00224c
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 002254
                v47 = asuint(mul_legacy(asfloat(0x3f7746e9u), asfloat(v30))); // 002258
                v46 = asuint(fmad(asfloat(0x3e8483f4u), asfloat(v32), asfloat(v46))); // 002260
                v47 = asuint(fmad(asfloat(0x3e8483f4u), asfloat(v31), fneg(asfloat(v47)))); // 002268
                v48 = asuint(fmad(asfloat(0x3f88152fu), asfloat(v46), asfloat(v48))); // 002274
                v46 = v29; // 00227c
                v46 = asuint(fmad(asfloat(0x3f88152fu), asfloat(v47), asfloat(v46))); // 002280
                v47 = v3; // 002288
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 00228c
                v47 = asuint(fmad(asfloat(0xbf88152fu), asfloat(v45), asfloat(v47))); // 002298
                m18 = (asfloat(v47) > asfloat(v46)); // 0022a4
                v45 = select(m18, 0xbd8152f0u, 0x00000000u); // 0022ac
                v36 = asuint(fmad(asfloat(v45), asfloat(v46), asfloat(v36))); // 0022b8
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v28), asfloat(v29)), 0.0f); v46 = asuint(t.x); } // 0022bc
                v37 = asuint(fadd(asfloat(v37), asfloat(v45))); // 0022c8
                v45 = asuint(vmax(asfloat(0x3727c5acu), asfloat(v37))); // 0022cc
                m18 = or(0.0f < asfloat(v37), 0.0f > asfloat(v37)); // 0022d4
                v45 = asuint(rcp_(asfloat(v45))); // 0022dc
                v36 = asuint(fmad(asfloat(v45), fneg(asfloat(v36)), asfloat(v3))); // 0022e0
                v34 = asuint(mul_legacy(asfloat(v34), asfloat(v36))); // 0022e8
                v45 = select(m18, v34, 0x00000000u); // 0022ec
                v34 = 0x3f800000u; // 0022f4
                m18 = true; // 0022f8
                v36 = v34; // 0022fc
                v37 = v34; // 002300
                ex = (asfloat(v3) > asfloat(v46)); // 002308
                if (ex) { // 00230c
                    s28 = 0x00000092u; // 002318
                    s29 = 0x00c00000u; // 00231c
                    s30 = 0x14500000u; // 002324
                    s31 = 0x00000000u; // 00232c
                    { float4 t = tex(s_0_3e0).SampleLevel(samp_1, float2(asfloat(v40), asfloat(v41)), asfloat(v3)); v46 = asuint(t.x); v47 = asuint(t.y); v48 = asuint(t.z); } // 002334
                    { float4 t = tex(s_0_3e0).SampleLevel(samp_1, float2(asfloat(v38), asfloat(v42)), asfloat(v3)); v36 = asuint(t.x); v37 = asuint(t.y); v38 = asuint(t.z); } // 002340
                    { float4 t = tex(s_0_3e0).SampleLevel(samp_1, float2(asfloat(v43), asfloat(v44)), asfloat(v3)); v40 = asuint(t.x); v41 = asuint(t.y); v42 = asuint(t.z); } // 00234c
                    v3 = asuint(fadd(asfloat(v36), asfloat(v46))); // 00235c
                    v34 = asuint(fadd(asfloat(v37), asfloat(v47))); // 002360
                    v36 = asuint(fadd(asfloat(v38), asfloat(v48))); // 002364
                    v3 = asuint(fadd(asfloat(v3), asfloat(v40))); // 00236c
                    v34 = asuint(fadd(asfloat(v34), asfloat(v41))); // 002370
                    v36 = asuint(fadd(asfloat(v36), asfloat(v42))); // 002374
                    v3 = asuint(fmad(asfloat(0x3eaaaaabu), asfloat(v3), -1.0f)); // 002378
                    v37 = asuint(fmad(asfloat(0x3eaaaaabu), asfloat(v34), -1.0f)); // 002384
                    v38 = asuint(fmad(asfloat(0x3eaaaaabu), asfloat(v36), -1.0f)); // 002390
                    v34 = asuint(fmad(asfloat(v3), asfloat(v39), 1.0f)); // 00239c
                    v36 = asuint(fmad(asfloat(v37), asfloat(v39), 1.0f)); // 0023a4
                    v37 = asuint(fmad(asfloat(v38), asfloat(v39), 1.0f)); // 0023ac
                }
                ex = m18; // 0023b4
                v3 = asuint(mul_legacy(asfloat(0x3f5db3d7u), asfloat(v32))); // 0023c0
                v38 = asuint(mul_legacy(asfloat(0x3f5db3d7u), asfloat(v31))); // 0023c8
                v41 = v30; // 0023d0
                v39 = v29; // 0023d4
                v40 = v28; // 0023d8
                v3 = asuint(fmad(asfloat(0xbf000001u), asfloat(v5), fneg(asfloat(v3)))); // 0023dc
                v38 = asuint(fmad(asfloat(0x3f000001u), asfloat(v30), fneg(asfloat(v38)))); // 0023e8
                v43 = asuint(mul_legacy(asfloat(0x3f000004u), asfloat(v30))); // 0023f4
                v41 = asuint(fmad(asfloat(0xb4b5563du), asfloat(v31), asfloat(v41))); // 0023fc
                v42 = v29; // 002404
                v44 = asuint(mul_legacy(asfloat(0x3f000004u), asfloat(v5))); // 002408
                v40 = asuint(fmad(asfloat(0x3e000000u), asfloat(v3), asfloat(v40))); // 002410
                v46 = v28; // 002418
                v47 = asuint(fmad(asfloat(0xb4b5563du), asfloat(v32), fneg(asfloat(v5)))); // 00241c
                v39 = asuint(fmad(asfloat(0x3e000000u), asfloat(v38), asfloat(v39))); // 002428
                s31 = 0x00000000u; // 002430
                s30 = 0x14000000u; // 002434
                s29 = 0x00c00000u; // 002438
                s28 = 0x00000092u; // 002440
                v48 = asuint(mul_legacy(asfloat(0x3f00000cu), asfloat(v30))); // 002444
                v49 = asuint(mul_legacy(asfloat(0x3f00000cu), asfloat(v5))); // 00244c
                v46 = asuint(fmad(asfloat(0x3e89b4c0u), asfloat(v47), asfloat(v46))); // 002454
                v3 = asuint(fmad(asfloat(0x3f5db3d5u), asfloat(v32), fneg(asfloat(v44)))); // 00245c
                v44 = v28; // 002468
                v43 = asuint(fmad(asfloat(0x3f5db3d5u), asfloat(v31), asfloat(v43))); // 00246c
                v47 = v29; // 002474
                v42 = asuint(fmad(asfloat(0x3e89b4c0u), asfloat(v41), asfloat(v42))); // 002478
                { float4 t = tex(s_0_3e0).SampleLevel(samp_3, float2(asfloat(v40), asfloat(v39)), 0.0f); v38 = asuint(t.x); v39 = asuint(t.y); v40 = asuint(t.z); } // 002484
                v52 = v5; // 002490
                v44 = asuint(fmad(asfloat(0x3ee41c45u), asfloat(v3), asfloat(v44))); // 002494
                v47 = asuint(fmad(asfloat(0x3ee41c45u), asfloat(v43), asfloat(v47))); // 00249c
                v49 = asuint(fmad(asfloat(0x3f5db3d1u), asfloat(v32), asfloat(v49))); // 0024a4
                v50 = v28; // 0024ac
                v48 = asuint(fmad(asfloat(0x3f5db3d1u), asfloat(v31), fneg(asfloat(v48)))); // 0024b0
                v51 = v29; // 0024bc
                { float4 t = tex(s_0_3e0).SampleLevel(samp_3, float2(asfloat(v46), asfloat(v42)), 0.0f); v41 = asuint(t.x); v42 = asuint(t.y); v43 = asuint(t.z); } // 0024c0
                v3 = asuint(mul_legacy(asfloat(0x3f5db3d0u), asfloat(v31))); // 0024cc
                v52 = asuint(fmad(asfloat(0x33800addu), asfloat(v32), asfloat(v52))); // 0024d4
                v53 = v28; // 0024dc
                v32 = asuint(mul_legacy(asfloat(0x3f5db3d0u), asfloat(v32))); // 0024e0
                v51 = asuint(fmad(asfloat(0x3f2646e1u), asfloat(v48), asfloat(v51))); // 0024e8
                v54 = v29; // 0024f0
                v31 = asuint(fmad(asfloat(0x33800addu), asfloat(v31), fneg(asfloat(v30)))); // 0024f4
                v50 = asuint(fmad(asfloat(0x3f2646e1u), asfloat(v49), asfloat(v50))); // 002500
                { float4 t = tex(s_0_3e0).SampleLevel(samp_3, float2(asfloat(v44), asfloat(v47)), 0.0f); v46 = asuint(t.x); v47 = asuint(t.y); v48 = asuint(t.z); } // 002508
                v5 = asuint(fmad(asfloat(0x3f00000du), asfloat(v5), fneg(asfloat(v32)))); // 002514
                v3 = asuint(fmad(asfloat(0xbf00000du), asfloat(v30), fneg(asfloat(v3)))); // 002520
                v54 = asuint(fmad(asfloat(0x3f60ad1eu), asfloat(v31), asfloat(v54))); // 00252c
                v53 = asuint(fmad(asfloat(0x3f60ad1eu), asfloat(v52), asfloat(v53))); // 002534
                { float4 t = tex(s_0_3e0).SampleLevel(samp_3, float2(asfloat(v50), asfloat(v51)), 0.0f); v30 = asuint(t.x); v31 = asuint(t.y); v32 = asuint(t.z); } // 00253c
                v28 = asuint(fmad(asfloat(0x3f905430u), asfloat(v5), asfloat(v28))); // 002548
                v29 = asuint(fmad(asfloat(0x3f905430u), asfloat(v3), asfloat(v29))); // 002550
                v3 = asuint(rcp_(asfloat(v4))); // 002558
                { float4 t = tex(s_0_3e0).SampleLevel(samp_3, float2(asfloat(v53), asfloat(v54)), 0.0f); v49 = asuint(t.x); v50 = asuint(t.y); v51 = asuint(t.z); } // 00255c
                { float4 t = tex(s_0_3e0).SampleLevel(samp_3, float2(asfloat(v28), asfloat(v29)), 0.0f); v52 = asuint(t.x); v53 = asuint(t.y); v54 = asuint(t.z); } // 002568
                v3 = asuint(saturate(mul_legacy(asfloat(v45), asfloat(v3)))); // 002574
                v3 = asuint(vmax(asfloat(0x3d000000u), asfloat(v3))); // 00257c
                v3 = asuint(mul_legacy(asfloat(v3), asfloat(v3))); // 002584
                v4 = asuint(vmin(asfloat(0x3c800000u), asfloat(v3))); // 002588
                v5 = asuint(vmin(asfloat(0x3d9425eau), asfloat(v3))); // 002590
                v28 = asuint(vmin(asfloat(0x3e4b425eu), asfloat(v3))); // 002598
                v4 = asuint(saturate(fadd(asfloat(0xba800000u), asfloat(v4)))); // 0025a0
                v5 = asuint(saturate(fadd(asfloat(0xbc800000u), asfloat(v5)))); // 0025ac
                v28 = asuint(saturate(fadd(asfloat(0xbd9425eau), asfloat(v28)))); // 0025b8
                v39 = asuint(mul_legacy(asfloat(v4), asfloat(v39))); // 0025c8
                v38 = asuint(mul_legacy(asfloat(v4), asfloat(v38))); // 0025cc
                v29 = asuint(mul_legacy(asfloat(v4), asfloat(v40))); // 0025d0
                v40 = asuint(vmin(asfloat(0x3ed7ffffu), asfloat(v3))); // 0025d4
                v39 = select(vcc, v39, v4); // 0025dc
                v38 = select(vcc, v38, v4); // 0025e0
                v4 = select(vcc, v29, v4); // 0025e4
                v42 = asuint(mul_legacy(asfloat(v5), asfloat(v42))); // 0025ec
                v43 = asuint(mul_legacy(asfloat(v5), asfloat(v43))); // 0025f0
                v41 = asuint(mul_legacy(asfloat(v5), asfloat(v41))); // 0025f4
                v40 = asuint(saturate(fadd(asfloat(0xbe4b425eu), asfloat(v40)))); // 0025f8
                v29 = asuint(vmin(asfloat(0x3f452f6au), asfloat(v3))); // 002604
                v38 = asuint(fmad(asfloat(0x3a800000u), asfloat(v34), asfloat(v38))); // 00260c
                v43 = select(m8, v43, v5); // 002614
                v4 = asuint(fmad(asfloat(0x3a800000u), asfloat(v37), asfloat(v4))); // 00261c
                v42 = select(m8, v42, v5); // 002624
                v5 = select(m8, v41, v5); // 00262c
                v45 = asuint(mul_legacy(asfloat(v28), asfloat(v47))); // 002638
                v44 = asuint(mul_legacy(asfloat(v28), asfloat(v48))); // 00263c
                v46 = asuint(mul_legacy(asfloat(v28), asfloat(v46))); // 002640
                v39 = asuint(fmad(asfloat(0x3a800000u), asfloat(v36), asfloat(v39))); // 002644
                v34 = asuint(vmin(asfloat(0x3fa2bda3u), asfloat(v3))); // 00264c
                v30 = asuint(mul_legacy(asfloat(v40), asfloat(v30))); // 002658
                v31 = asuint(mul_legacy(asfloat(v40), asfloat(v31))); // 00265c
                v32 = asuint(mul_legacy(asfloat(v40), asfloat(v32))); // 002660
                v29 = asuint(saturate(fadd(asfloat(0xbed7ffffu), asfloat(v29)))); // 002664
                v5 = asuint(fadd(asfloat(v38), asfloat(v5))); // 002670
                v38 = asuint(fadd(asfloat(v39), asfloat(v42))); // 002674
                v36 = select(m10, v46, v28); // 002678
                v37 = select(m10, v45, v28); // 002680
                v28 = select(m10, v44, v28); // 002688
                v4 = asuint(fadd(asfloat(v4), asfloat(v43))); // 002690
                v41 = asuint(mul_legacy(asfloat(v29), asfloat(v50))); // 002698
                v34 = asuint(saturate(fadd(asfloat(0xbf452f6au), asfloat(v34)))); // 00269c
                v5 = asuint(fadd(asfloat(v5), asfloat(v36))); // 0026a8
                v30 = select(m12, v30, v40); // 0026ac
                v4 = asuint(fadd(asfloat(v4), asfloat(v28))); // 0026b4
                v28 = asuint(fadd(asfloat(v38), asfloat(v37))); // 0026b8
                v32 = select(m12, v32, v40); // 0026bc
                v31 = select(m12, v31, v40); // 0026c4
                v42 = asuint(mul_legacy(asfloat(v29), asfloat(v49))); // 0026cc
                v39 = asuint(mul_legacy(asfloat(v29), asfloat(v51))); // 0026d0
                v36 = asuint(mul_legacy(asfloat(v34), asfloat(v52))); // 0026d8
                v4 = asuint(fadd(asfloat(v4), asfloat(v32))); // 0026dc
                v37 = asuint(mul_legacy(asfloat(v34), asfloat(v53))); // 0026e0
                v28 = asuint(fadd(asfloat(v28), asfloat(v31))); // 0026e4
                v41 = select(m14, v41, v29); // 0026e8
                v40 = select(m14, v42, v29); // 0026f0
                v5 = asuint(fadd(asfloat(v5), asfloat(v30))); // 0026f8
                v38 = asuint(mul_legacy(asfloat(v34), asfloat(v54))); // 0026fc
                v29 = select(m14, v39, v29); // 002700
                v3 = asuint(rcp_(asfloat(v3))); // 002708
                v31 = select(m16, v37, v34); // 00270c
                v28 = asuint(fadd(asfloat(v28), asfloat(v41))); // 002714
                v30 = select(m16, v38, v34); // 002718
                v4 = asuint(fadd(asfloat(v4), asfloat(v29))); // 002720
                v32 = select(m16, v36, v34); // 002724
                v5 = asuint(fadd(asfloat(v5), asfloat(v40))); // 00272c
                v28 = asuint(fadd(asfloat(v28), asfloat(v31))); // 002730
                v4 = asuint(fadd(asfloat(v4), asfloat(v30))); // 002734
                v5 = asuint(fadd(asfloat(v5), asfloat(v32))); // 002738
                v45 = asuint(mul_legacy(asfloat(v28), asfloat(v3))); // 00273c
                v32 = asuint(mul_legacy(asfloat(v4), asfloat(v3))); // 002740
                v31 = asuint(mul_legacy(asfloat(v5), asfloat(v3))); // 002744
            }
            ex = m32; // 002748
            v5 = 0x00000000u; // 00274c
            vcc = m82; // 002750
            if (vcc) { // 002754
                v3 = asuint(vmin(vmin(asfloat(v24), asfloat(v25)), asfloat(v26))); // 002758
                v4 = uint(int(asfloat(s53))); // 002760
                v5 = asuint(vmin(1.0f, asfloat(v3))); // 002764
                s8 = v4; // 002768 (uniform SGPR->int, zero wave op)
                v4 = asuint(vmin(asfloat(v5), asfloat(v27))); // 00276c
                scc = (s8 == 0x00000003u); // 002770
                m8 = select(scc, true, false); // 002774
                v3 = select(m8, v5, v4); // 002778
                s8 = 0x41855556u; // 002780
                v3 = asuint(saturate(fmad(asfloat(v3), asfloat(s8), asfloat(0xc0e00000u)))); // 002788
                v5 = asuint(mul_legacy(asfloat(v3), asfloat(v3))); // 002794
            }
            v3 = asuint(saturate(fadd(asfloat(v5), asfloat(v31)))); // 002798
            v4 = asuint(saturate(fadd(asfloat(v5), asfloat(v45)))); // 0027a0
            v5 = asuint(saturate(fadd(asfloat(v5), asfloat(v32)))); // 0027a8
        }
    }
    if (b_104c) {
        v24 = 0x3f800000u; // 0027b0
        ex = m2; m2 = true; // 0027b4
        if (ex) { // 0027b8
            { uint2 w = raw_const(s_1_0, sh_1_0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; } // 0027c8
            v24 = asuint(mul_legacy(asfloat(s9), asfloat(v10))); // 0027d4
            v24 = asuint(fmad(asfloat(s8), asfloat(v11), asfloat(v24))); // 0027d8
            v24 = asuint(fmad(asfloat(s10), asfloat(v9), asfloat(v24))); // 0027dc
            v24 = asuint(saturate(mul_legacy(asfloat(0x40a00000u), asfloat(v24)))); // 0027e0
            v25 = asuint(fmad(-2.0f, asfloat(v24), asfloat(0x40400000u))); // 0027ec
            v24 = asuint(mul_legacy(asfloat(v24), asfloat(v24))); // 0027f4
            v24 = asuint(saturate(fmad(fneg(asfloat(v24)), asfloat(v25), 1.0f))); // 0027f8
        }
        ex = m2; // 002800
        v8 = asuint(mul_legacy(asfloat(v24), asfloat(v8))); // 002804
        vcc = (asfloat(0x38d1b717u) < asfloat(v24)); // 002808
        m28 = true; // 002810
        v8 = select(vcc, v8, v24); // 002814
        ex = (asfloat(0x38d1b717u) < asfloat(v8)); // 002818
        b_2820 = ex; // 002820
        if (b_2820) {
            v24 = asuint(fsub(1.0f, asfloat(v35))); // 002824
            vcc = !m76; // 002828
            if (vcc) { // 00282c
                v25 = select(m78, 0x00000000u, v24); // 002838
                scc = (s69 == 0x00000000u); // 002840
                if (scc) { // 002844
                    { uint2 w = raw_const(s_0_140, sh_0_140, 0x000005fcu); uint2 q0 = view_dword2(w, 0u); s2=q0.x; s3=q0.y; } // 002854
                    v26 = (s2 + v20); // 002860
                    v27 = (s3 + v21); // 002864
                    m2 = true; // 002868
                    v26 = asuint(float(v26)); // 00286c
                    v27 = asuint(float(v27)); // 002870
                    v26 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v26))); // 002874
                    v27 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v27))); // 00287c
                    v28 = asuint(fract_(asfloat(v26))); // 002884
                    vcc = (asfloat(v26) >= fneg(asfloat(v26))); // 002888
                    v26 = select(vcc, v28, (v28 ^ 0x80000000u)); // 002890
                    v28 = asuint(fract_(asfloat(v27))); // 002898
                    vcc = (asfloat(v27) >= fneg(asfloat(v27))); // 00289c
                    v26 = asuint(mul_legacy(asfloat(0x40400000u), asfloat(v26))); // 0028a4
                    v27 = select(vcc, v28, (v28 ^ 0x80000000u)); // 0028ac
                    v26 = asuint(fmad(asfloat(0x41100000u), asfloat(v27), asfloat(v26))); // 0028b4
                    v26 = uint(int(asfloat(v26))); // 0028bc
                    v26 = (s54 + v26); // 0028c0
                    v27 = mul_hi_u32(0x38e38e39u, v26); // 0028c4
                    v27 = (v27 >> (0x00000001u & 31u)); // 0028d0
                    v27 = ((v27 << (0x00000003u & 31u)) + v27); // 0028d4
                    v27 = (v26 - v27); // 0028dc
                    v26 = 0x3f666666u; // 0028e0
                    ex = (0x00000000u != v27); // 0028e8
                    uint _t64 = ((v27 << (0x00000002u & 31u)) + 0x0000001cu); // 0028ec
                    uint _t65 = (0x0000001cu & _t64); // 0028f4
                    uint _t66 = bfe_u32(0x18476352u, _t65, 0x00000004u); // 0028f8
                    uint _t67 = asuint(float(_t66 & 0xffu)); // 002904
                    uint _t68 = asuint(mul_legacy(asfloat(0x3dcccccdu), asfloat(_t67))); // 002908
                    v26 = select(ex, _t68, v26);
                    ex = m2; // 002910
                    v27 = asuint(mul_legacy(0.5f, asfloat(v26))); // 002914
                    v28 = asuint(float(v20)); // 002918
                    v20 = (v20 >> (0x00000001u & 31u)); // 002924
                    v27 = asuint(trunc_(asfloat(v27))); // 002928
                    v30 = v28; // 00292c
                    v32 = v28; // 002930
                    v26 = asuint(fmad(asfloat(v26), 0.5f, fneg(asfloat(v27)))); // 002934
                    v27 = asuint(float(v21)); // 00293c
                    v21 = (v21 >> (0x00000001u & 31u)); // 002940
                    v29 = asuint(sin_turns(asfloat(v26))); // 002944
                    v31 = v27; // 002948
                    v34 = v27; // 00294c
                    v26 = asuint(cos_turns(asfloat(v26))); // 002950
                    v32 = asuint(fmad(asfloat(0x3f866666u), asfloat(v29), asfloat(v32))); // 002954
                    v31 = asuint(fmad(asfloat(0x3f866666u), asfloat(v29), asfloat(v31))); // 00295c
                    v27 = asuint(fmad(asfloat(0xbf866666u), asfloat(v29), asfloat(v27))); // 002964
                    v34 = asuint(fmad(asfloat(0x3f866666u), asfloat(v26), asfloat(v34))); // 00296c
                    v30 = asuint(fmad(asfloat(0xbf866666u), asfloat(v26), asfloat(v30))); // 002974
                    v28 = asuint(fmad(asfloat(0x3f866666u), asfloat(v26), asfloat(v28))); // 00297c
                    v29 = uint(asfloat(v31)); // 002984
                    v27 = uint(asfloat(v27)); // 002988
                    v31 = uint(asfloat(v34)); // 00298c
                    v26 = uint(asfloat(v30)); // 002990
                    v30 = uint(asfloat(v32)); // 002994
                    v28 = uint(asfloat(v28)); // 002998
                    v29 = (v29 >> (0x00000001u & 31u)); // 00299c
                    v31 = (v31 >> (0x00000001u & 31u)); // 0029a0
                    v26 = (v26 >> (0x00000001u & 31u)); // 0029a4
                    v30 = (v30 >> (0x00000001u & 31u)); // 0029a8
                    v27 = (v27 >> (0x00000001u & 31u)); // 0029ac
                    v28 = (v28 >> (0x00000001u & 31u)); // 0029b0
                    { float4 t = tex(s_0_6a0).Load(int3(int(v26), int(v29), 0)); v32 = asuint(t.x); } // 0029b8
                    { float4 t = tex(s_0_6a0).Load(int3(int(v30), int(v31), 0)); v34 = asuint(t.x); } // 0029c4
                    { float4 t = tex(s_0_6a0).Load(int3(int(v28), int(v27), 0)); v35 = asuint(t.x); } // 0029d0
                    { float4 t = tex(s_0_6a0).Load(int3(int(v26), int(v27), 0)); v36 = asuint(t.x); } // 0029dc
                    { uint4 t = tex_u(s_0_6e0).Load(int3(int(v30), int(v31), 0)); v30 = t.x; } // 0029e8
                    { uint4 t = tex_u(s_0_6e0).Load(int3(int(v26), int(v29), 0)); v29 = t.x; } // 0029f4
                    { uint4 t = tex_u(s_0_6e0).Load(int3(int(v28), int(v27), 0)); v28 = t.x; } // 002a00
                    { uint4 t = tex_u(s_0_6e0).Load(int3(int(v26), int(v27), 0)); v26 = t.x; } // 002a0c
                    { uint4 t = tex_u(s_0_6e0).Load(int3(int(v20), int(v21), 0)); v20 = t.x; } // 002a18
                    v27 = asuint(rcp_(abs(asfloat(v32)))); // 002a24
                    v21 = asuint(rcp_(abs(asfloat(v34)))); // 002a30
                    v34 = asuint(float(v30 & 0xffu)); // 002a3c
                    v30 = bfe_u32(v30, 0x0000000du, 0x00000001u); // 002a40
                    v37 = bfe_u32(v26, 0x0000000du, 0x00000001u); // 002a4c
                    v26 = asuint(float(v26 & 0xffu)); // 002a54
                    v31 = asuint(rcp_(abs(asfloat(v35)))); // 002a58
                    v27 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v27), 1.0f)); // 002a60
                    v35 = bfe_u32(v29, 0x0000000du, 0x00000001u); // 002a68
                    v30 = asuint(float(v30 & 0xffu)); // 002a70
                    v26 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v26))); // 002a74
                    v32 = asuint(rcp_(abs(asfloat(v36)))); // 002a7c
                    v21 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v21), 1.0f)); // 002a84
                    m8 = (asfloat(0x3d99999au) > abs(asfloat(v27))); // 002a8c
                    v27 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v34))); // 002a98
                    v36 = bfe_u32(v28, 0x0000000du, 0x00000001u); // 002aa0
                    v35 = asuint(float(v35 & 0xffu)); // 002aa8
                    m2 = (asfloat(0x3d99999au) > abs(asfloat(v21))); // 002aac
                    v21 = asuint(float(v29 & 0xffu)); // 002ab8
                    v29 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v31), 1.0f)); // 002abc
                    v31 = select(m8, 0x3f800000u, 0x00000000u); // 002ac4
                    v28 = asuint(float(v28 & 0xffu)); // 002acc
                    v34 = select(m2, 0x3f800000u, 0x00000000u); // 002ad0
                    v21 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v21))); // 002ad8
                    m2 = (asfloat(0x3d99999au) > abs(asfloat(v29))); // 002ae0
                    v29 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v32), 1.0f)); // 002aec
                    v27 = asuint(mul_legacy(asfloat(v27), asfloat(v27))); // 002af4
                    v32 = asuint(fadd(asfloat(v31), asfloat(v34))); // 002af8
                    v30 = asuint(fadd(asfloat(v35), asfloat(v30))); // 002afc
                    v33 = select(m2, 0x3f800000u, 0x00000000u); // 002b00
                    m2 = (asfloat(0x3d99999au) > abs(asfloat(v29))); // 002b08
                    v35 = asuint(float(v36 & 0xffu)); // 002b14
                    v28 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v28))); // 002b18
                    v27 = asuint(mul_legacy(asfloat(v27), asfloat(v34))); // 002b20
                    v21 = asuint(mul_legacy(asfloat(v21), asfloat(v21))); // 002b24
                    v29 = select(m2, 0x3f800000u, 0x00000000u); // 002b28
                    v32 = asuint(fadd(asfloat(v32), asfloat(v33))); // 002b30
                    v34 = (v20 >> (0x0000000du & 31u)); // 002b38
                    v36 = asuint(float(v37 & 0xffu)); // 002b3c
                    v30 = asuint(fadd(asfloat(v30), asfloat(v35))); // 002b40
                    v20 = asuint(float(v20 & 0xffu)); // 002b44
                    v27 = asuint(fmad(asfloat(v21), asfloat(v31), asfloat(v27))); // 002b48
                    v21 = asuint(fadd(asfloat(v32), asfloat(v29))); // 002b4c
                    v28 = asuint(mul_legacy(asfloat(v28), asfloat(v28))); // 002b50
                    v31 = (0x00000001u & v34); // 002b54
                    v30 = asuint(fadd(asfloat(v30), asfloat(v36))); // 002b58
                    v20 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v20))); // 002b5c
                    v26 = asuint(mul_legacy(asfloat(v26), asfloat(v26))); // 002b64
                    v27 = asuint(fmad(asfloat(v28), asfloat(v33), asfloat(v27))); // 002b68
                    v32 = asuint(rcp_(asfloat(v21))); // 002b6c
                    vcc = (0x00000001u == v31); // 002b70
                    m2 = (0.0f < asfloat(v30)); // 002b74
                    v20 = asuint(mul_legacy(asfloat(v20), asfloat(v20))); // 002b7c
                    v27 = asuint(fmad(asfloat(v26), asfloat(v29), asfloat(v27))); // 002b80
                    vcc = or(vcc, m2); // 002b84
                    m2 = (0.0f == asfloat(v21)); // 002b88
                    v20 = select(vcc, 0x00000000u, v20); // 002b90
                    v26 = asuint(mul_legacy(asfloat(v27), asfloat(v32))); // 002b98
                    v20 = select(m2, v20, v26); // 002b9c
                    v21 = asuint(saturate(fadd(asfloat(v20), asfloat(v25)))); // 002ba4
                    v21 = select(vcc, v20, v21); // 002bac
                    v8 = asuint(mul_legacy(asfloat(v21), asfloat(v8))); // 002bb0
                } else {
                    { uint4 t = tex_u(s_0_6e0).Load(int3(int(v20), int(v21), 0)); v20 = t.x; } // 002bbc
                    v20 = asuint(float(v20 & 0xffu)); // 002bc8
                    v20 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v20))); // 002bcc
                    v25 = asuint(saturate(fmad(asfloat(v20), asfloat(v20), asfloat(v25)))); // 002bd4
                    v8 = asuint(mul_legacy(asfloat(v25), asfloat(v8))); // 002bdc
                }
            }
            m30 = true; // 002be0
            ex = (asfloat(0x38d1b717u) < asfloat(v8)); // 002be4
            b_2bec = ex; // 002bec
            if (b_2bec) {
                v20 = (v12 >> (0x00000003u & 31u)); // 002c00
                v21 = (0x00000003u & v12); // 002c04
                v24 = asuint(saturate(fmad(asfloat(v24), -2.0f, 1.0f))); // 002c08
                v25 = asuint(mul_legacy(asfloat(v11), asfloat(v2))); // 002c10
                v20 = (0x00000001u & v20); // 002c14
                vcc = (0x00000001u == v21); // 002c18
                m2 = (0.0f == asfloat(v24)); // 002c1c
                v21 = asuint(mul_legacy(asfloat(v9), asfloat(v2))); // 002c24
                { uint2 w = cbv_off(cb_1_120, 0x00000060u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 002c2c
                { uint2 w = cbv_off(cb_1_120, 0x00000128u); s20 = view_dword(w, 0u); } // 002c34
                { uint2 w = raw_const(s_1_0, sh_1_0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s12=q0.x; s13=q0.y; s14=q0.z; s15=q0.w; } // 002c3c
                m8 = (0x00000001u == v20); // 002c48
                v20 = asuint(mul_legacy(asfloat(v10), asfloat(v2))); // 002c50
                m10 = or(vcc, m8); // 002c54
                vcc = and(m10, m2); // 002c58
                v15 = asuint(fmad(asfloat(s19), asfloat(v25), asfloat(v15))); // 002c60
                v13 = asuint(fmad(asfloat(s19), asfloat(v20), asfloat(v13))); // 002c64
                v14 = asuint(fmad(asfloat(s19), asfloat(v21), asfloat(v14))); // 002c68
                scc = (s20 != 0x00000000u); // 002c6c
                m32 = select(scc, true, false); // 002c70
                m10 = true; ex = vcc; // 002c74
                { uint2 w = cbv_off(cb_1_120, 0x000000b8u); s15 = view_dword(w, 0u); } // 002c88
                uint _t69 = s15; // 002c94
                v20 = select(ex, _t69, v20);
                ex = and(m10, !ex); // 002c98
                { uint2 w = cbv_off(cb_1_120, 0x00000074u); s15 = view_dword(w, 0u); } // 002cac
                uint _t70 = asuint(fmad(asfloat(s15), asfloat(v24), asfloat(s17))); // 002cb8
                v20 = select(ex, _t70, v20);
                ex = m10; // 002cc0
                v25 = s16; // 002cc4
                v26 = s18; // 002cc8
                m10 = true; ex = vcc; // 002ccc
                { uint2 w = cbv_off(cb_1_120, 0x00000098u); s15 = view_dword(w, 0u); } // 002ce0
                uint _t71 = s15; // 002cec
                v26 = select(ex, _t71, v26);
                ex = and(m10, !ex); // 002cf0
                { uint2 w = cbv_off(cb_1_120, 0x00000078u); s15 = view_dword(w, 0u); } // 002d04
                uint _t72 = asuint(fmad(asfloat(s15), asfloat(v24), asfloat(v26))); // 002d10
                v26 = select(ex, _t72, v26);
                ex = m10; // 002d14
                { uint2 w = cbv_off(cb_1_120, 0x000000f0u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 002d24
                m10 = true; ex = vcc; // 002d2c
                uint _t73 = s18; // 002d38
                v21 = select(ex, _t73, v21);
                ex = and(m10, !ex); // 002d3c
                uint _t74 = asuint(fmad(asfloat(s17), asfloat(v24), asfloat(s16))); // 002d48
                v21 = select(ex, _t74, v21);
                ex = m10; // 002d50
                m10 = true; ex = vcc; // 002d54
                { uint2 w = cbv_off(cb_1_120, 0x000000b4u); s15 = view_dword(w, 0u); } // 002d6c
                uint _t75 = s15; // 002d78
                v27 = select(ex, _t75, v27);
                ex = and(m10, !ex); // 002d7c
                { uint2 w = cbv_off(cb_1_120, 0x00000070u); s15 = view_dword(w, 0u); } // 002d94
                uint _t76 = asuint(fmad(asfloat(s15), asfloat(v24), asfloat(v25))); // 002da0
                v27 = select(ex, _t76, v27);
                ex = m10; // 002da8
                m10 = (m2 != true); // 002dac
                ex = m10; m10 = true; // 002db0
                { uint2 w = cbv_off(cb_1_120, 0x00000100u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 002dc4
                { uint2 w = cbv_off(cb_1_120, 0x00000110u); s15 = view_dword(w, 0u); } // 002dcc
                uint _t77 = asuint(fsub(asfloat(s17), asfloat(s16))); // 002dd8
                uint _t78 = asuint(fsub(asfloat(v2), asfloat(s16))); // 002de0
                uint _t79 = asuint(fsub(asfloat(s18), asfloat(v21))); // 002de4
                uint _t80 = asuint(fsub(asfloat(s19), asfloat(v27))); // 002de8
                uint _t81 = asuint(fsub(asfloat(s15), asfloat(v26))); // 002dec
                uint _t82 = asuint(rcp_(asfloat(_t77))); // 002df0
                uint _t83 = asuint(saturate(mul_legacy(asfloat(_t78), asfloat(_t82)))); // 002df4
                uint _t84 = asuint(mul_legacy(asfloat(_t83), asfloat(_t83))); // 002dfc
                uint _t85 = asuint(fmad(-2.0f, asfloat(_t83), asfloat(0x40400000u))); // 002e00
                uint _t86 = asuint(mul_legacy(asfloat(_t84), asfloat(_t85))); // 002e08
                uint _t87 = asuint(fmad(asfloat(_t81), asfloat(_t86), asfloat(v26))); // 002e0c
                uint _t88 = asuint(fmad(asfloat(_t80), asfloat(_t86), asfloat(v27))); // 002e10
                uint _t89 = asuint(fmad(asfloat(_t86), asfloat(_t79), asfloat(v21))); // 002e14
                v21 = select(ex, _t89, v21);
                v25 = select(ex, _t86, v25);
                v26 = select(ex, _t87, v26);
                v27 = select(ex, _t88, v27);
                v28 = select(ex, _t84, v28);
                v29 = select(ex, _t79, v29);
                v30 = select(ex, _t80, v30);
                v31 = select(ex, _t81, v31);
                ex = m10; // 002e18
                v25 = 0x3f666666u; // 002e1c
                m8 = (m8 != true); // 002e24
                m16 = true; ex = m8; // 002e2c
                { uint2 w = cbv_off(cb_1_120, 0x00000114u); s8 = view_dword(w, 0u); } // 002e40
                uint _t90 = s8; // 002e4c
                v25 = select(ex, _t90, v25);
                ex = m16; // 002e50
                v12 = (v12 >> (0x00000006u & 31u)); // 002e54
                v12 = (0x00000001u & v12); // 002e58
                m8 = (0x00000001u == v12); // 002e5c
                m8 = or(m8, vcc); // 002e64
                m16 = true; ex = m8; // 002e68
                uint _t91 = asuint(mul_legacy(asfloat(v17), asfloat(v10))); // 002e70
                s8 = 0x3ba3d70au; // 002e74
                uint _t92 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v23), asfloat(s8))); // 002e7c
                uint _t93 = asuint(fmad(asfloat(v19), asfloat(v11), asfloat(_t91))); // 002e88
                uint _t94 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(_t93))); // 002e8c
                uint _t95 = asuint(mul_legacy(asfloat(_t94), asfloat(_t94))); // 002e90
                uint _t96 = asuint(saturate(fmad(fneg(asfloat(_t95)), asfloat(_t95), 1.0f))); // 002e94
                uint _t97 = asuint(mul_legacy(asfloat(_t96), asfloat(_t92))); // 002e9c
                uint _t98 = asuint(fmad(asfloat(_t97), asfloat(v19), asfloat(v15))); // 002ea0
                uint _t99 = asuint(fmad(asfloat(_t97), asfloat(v17), asfloat(v13))); // 002ea4
                uint _t100 = asuint(fmad(asfloat(_t97), asfloat(v18), asfloat(v14))); // 002ea8
                v12 = select(ex, _t97, v12);
                v13 = select(ex, _t99, v13);
                v14 = select(ex, _t100, v14);
                v15 = select(ex, _t98, v15);
                v28 = select(ex, _t92, v28);
                ex = and(m16, !ex); // 002eac
                uint _t101 = (0x00000c20u & v16); // 002eb4
                m10 = and(ex, (0x00000005u != v22)); // 002ebc
                m8 = and(ex, (0x00000000u == _t101)); // 002ec4
                m0 = and(m0, m8); // 002ecc
                m0 = and(m0, m10); // 002ed0
                v12 = select(ex, _t101, v12);
                { bool _t = ex; ex = and(ex, m0); m0 = _t; } // 002ed4
                uint _t102 = asuint(mul_legacy(asfloat(v17), asfloat(v10))); // 002ed8
                s8 = 0x3ba3d70au; // 002edc
                uint _t103 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v23), asfloat(s8))); // 002ee4
                uint _t104 = asuint(fmad(asfloat(v19), asfloat(v11), asfloat(_t102))); // 002ef0
                uint _t105 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(_t104))); // 002ef4
                uint _t106 = asuint(mul_legacy(asfloat(_t105), asfloat(_t105))); // 002ef8
                uint _t107 = asuint(saturate(fmad(fneg(asfloat(_t106)), asfloat(_t106), 1.0f))); // 002efc
                uint _t108 = asuint(mul_legacy(asfloat(_t107), asfloat(_t103))); // 002f04
                uint _t109 = asuint(fmad(asfloat(_t108), asfloat(v19), asfloat(v15))); // 002f08
                uint _t110 = asuint(fmad(asfloat(_t108), asfloat(v17), asfloat(v13))); // 002f0c
                uint _t111 = asuint(fmad(asfloat(_t108), asfloat(v18), asfloat(v14))); // 002f10
                v12 = select(ex, _t108, v12);
                v13 = select(ex, _t110, v13);
                v14 = select(ex, _t111, v14);
                v15 = select(ex, _t109, v15);
                v16 = select(ex, _t103, v16);
                ex = m16; // 002f14
                v12 = 0x3ecccccdu; // 002f20
                v12 = select(vcc, v12, 0x40200000u); // 002f28
                v12 = asuint(vmax(asfloat(v2), asfloat(v12))); // 002f30
                v16 = asuint(mul_legacy(asfloat(v12), asfloat(v27))); // 002f34
                v12 = asuint(sqrt_(asfloat(v26))); // 002f38
                { uint2 w = cbv_off(cb_1_120, 0x000000fcu); s8 = view_dword(w, 0u); } // 002f40
                ex = m2; m2 = true; // 002f48
                uint _t112 = 0x3e4ccccdu; // 002f50
                uint _t113 = select(vcc, _t112, 0x41000000u); // 002f58
                uint _t114 = asuint(vmin(asfloat(_t113), asfloat(v16))); // 002f60
                uint _t115 = s8; // 002f68
                v17 = select(ex, _t115, v17);
                v18 = select(ex, _t114, v18);
                ex = and(m2, !ex); // 002f6c
                uint _t116 = asuint(fmad(asfloat(0x3f266666u), asfloat(v24), 1.0f)); // 002f74
                s0 = s8 & 0xffffffefu; scc = (s0 != 0u); // 002f84
                uint _t117 = s0; // 002f8c
                m0 = and(ex, (asfloat(v24) > asfloat(v23))); // 002f90
                uint _t118 = asuint(fmad(asfloat(v16), asfloat(_t116), asfloat(0xc1000000u))); // 002f98
                uint _t119 = select(m0, _t117, s8); // 002fa0
                uint _t120 = asuint(fmad(asfloat(_t118), asfloat(v24), asfloat(0x41000000u))); // 002fa8
                v17 = select(ex, _t119, v17);
                v18 = select(ex, _t120, v18);
                v19 = select(ex, _t118, v19);
                ex = m2; // 002fb0
                v10 = asuint(mul_legacy(asfloat(s13), asfloat(v10))); // 002fb4
                v19 = (0xfffffffdu + v22); // 002fb8
                v16 = asuint(mul_legacy(asfloat(s13), asfloat(v18))); // 002fbc
                m8 = (vcc != true); // 002fc4
                v10 = asuint(fmad(asfloat(s12), asfloat(v11), asfloat(v10))); // 002fc8
                m0 = (0x00000001u < v19); // 002fcc
                v11 = asuint(mul_legacy(asfloat(s12), asfloat(v18))); // 002fd4
                v18 = asuint(mul_legacy(asfloat(s14), asfloat(v18))); // 002fd8
                v10 = asuint(fmad(asfloat(s14), asfloat(v9), asfloat(v10))); // 002fdc
                m0 = and(m0, m8); // 002fe0
                m2 = (asfloat(0x80000000u) > asfloat(v10)); // 002fe4
                v10 = 0x3c4ccccdu; // 002ff0
                v9 = select(m2, 0x3f800000u, 0x00000000u); // 002ff8
                m8 = true; ex = m0; // 003000
                { uint2 w = cbv_off(cb_1_120, 0x0000009cu); s0 = view_dword(w, 0u); } // 003014
                uint _t121 = s0; // 003020
                v10 = select(ex, _t121, v10);
                ex = m8; // 003024
                v19 = 0x3f933333u; // 003040
                v24 = asuint(fsub(asfloat(v15), asfloat(v11))); // 003048
                v16 = asuint(fsub(asfloat(v13), asfloat(v16))); // 00304c
                v28 = select(m32, 0x40000000u, 0x3f800000u); // 003050
                v18 = asuint(fsub(asfloat(v14), asfloat(v18))); // 003058
                v11 = select(vcc, v19, 0x3fa00000u); // 00305c
                v22 = 0x40c00000u; // 003064
                v27 = (v17 >> (0x00000002u & 31u)); // 00306c
                v29 = (v17 >> (0x00000009u & 31u)); // 003070
                v22 = select(vcc, v22, 0x42000000u); // 003074
                v29 = (0x00000001u & v29); // 00307c
                v22 = asuint(rcp_(asfloat(v22))); // 003080
                { uint2 w = cbv_off(cb_1_120, 0x000001f0u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; uint4 q4 = view_dword4(w, 4u); s12=q4.x; s13=q4.y; s14=q4.z; s15=q4.w; uint4 q8 = view_dword4(w, 8u); s16=q8.x; s17=q8.y; s18=q8.z; s19=q8.w; uint4 q12 = view_dword4(w, 12u); s20=q12.x; s21=q12.y; s22=q12.z; s23=q12.w; } // 003088
                { uint2 w = cbv_off(cb_1_100, 0x00000168u); uint2 q0 = view_dword2(w, 0u); s36=q0.x; s37=q0.y; } // 003090
                { uint2 w = cbv_off(cb_1_100, 0x00000178u); uint2 q0 = view_dword2(w, 0u); s32=q0.x; s33=q0.y; } // 003098
                { uint2 w = cbv_off(cb_1_100, 0x00000188u); uint2 q0 = view_dword2(w, 0u); s34=q0.x; s35=q0.y; } // 0030a0
                v19 = asuint(mul_legacy(asfloat(s11), asfloat(v24))); // 0030ac
                v26 = asuint(mul_legacy(asfloat(s9), asfloat(v24))); // 0030b0
                v30 = asuint(mul_legacy(asfloat(s8), asfloat(v24))); // 0030b4
                { uint2 w = cbv_off(cb_1_100, 0x00000198u); uint2 q0 = view_dword2(w, 0u); s8=q0.x; s9=q0.y; } // 0030b8
                v32 = asuint(mul_legacy(asfloat(s37), asfloat(v15))); // 0030c0
                v19 = asuint(fmad(asfloat(s15), asfloat(v16), asfloat(v19))); // 0030c4
                v26 = asuint(fmad(asfloat(s13), asfloat(v16), asfloat(v26))); // 0030c8
                v30 = asuint(fmad(asfloat(s12), asfloat(v16), asfloat(v30))); // 0030cc
                { uint2 w = raw_const(s_1_80, sh_1_80, 0x00000044u); uint2 q0 = view_dword2(w, 0u); s0=q0.x; s1=q0.y; } // 0030d0
                v34 = asuint(mul_legacy(asfloat(s10), asfloat(v24))); // 0030d8
                v19 = asuint(fmad(asfloat(s19), asfloat(v18), asfloat(v19))); // 0030dc
                v26 = asuint(fmad(asfloat(s17), asfloat(v18), asfloat(v26))); // 0030e0
                v30 = asuint(fmad(asfloat(s16), asfloat(v18), asfloat(v30))); // 0030e4
                v32 = asuint(fmad(asfloat(s33), asfloat(v13), asfloat(v32))); // 0030e8
                v15 = asuint(mul_legacy(asfloat(s36), asfloat(v15))); // 0030ec
                v19 = asuint(fadd(asfloat(s23), asfloat(v19))); // 0030f0
                v26 = asuint(fsub(fneg(asfloat(s21)), asfloat(v26))); // 0030f4
                v30 = asuint(fadd(asfloat(s20), asfloat(v30))); // 0030fc
                v34 = asuint(fmad(asfloat(s14), asfloat(v16), asfloat(v34))); // 003100
                v32 = asuint(fmad(asfloat(s35), asfloat(v14), asfloat(v32))); // 003104
                v31 = asuint(rcp_(asfloat(v19))); // 003108
                v33 = asuint(fmul(fadd(asfloat(v26), asfloat(v19)), 0.5f)); // 00310c
                v19 = asuint(fmul(fadd(asfloat(v30), asfloat(v19)), 0.5f)); // 003114
                v15 = asuint(fmad(asfloat(s32), asfloat(v13), asfloat(v15))); // 00311c
                v34 = asuint(fmad(asfloat(s18), asfloat(v18), asfloat(v34))); // 003120
                v16 = asuint(fadd(asfloat(s9), asfloat(v32))); // 003128
                v15 = asuint(fmad(asfloat(s34), asfloat(v14), asfloat(v15))); // 00312c
                v14 = asuint(fadd(asfloat(s22), asfloat(v34))); // 003130
                v24 = asuint(fmad(asfloat(v33), asfloat(v31), fneg(asfloat(v6)))); // 003134
                v13 = asuint(fmad(asfloat(v19), asfloat(v31), fneg(asfloat(v7)))); // 00313c
                v18 = asuint(rcp_(asfloat(v16))); // 003144
                v16 = (0x00000001u & v27); // 003148
                v32 = asuint(fadd(asfloat(s8), asfloat(v15))); // 00314c
                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v22))); // 003150
                v26 = asuint(mul_legacy(asfloat(v13), asfloat(v22))); // 003154
                v27 = asuint(mul_legacy(asfloat(v14), asfloat(v31))); // 003158
                vcc = (0x00000001u == v16); // 00315c
                v15 = 0xffffffffu; // 003160
                v13 = asuint(mul_legacy(asfloat(s1), asfloat(v24))); // 003164
                v30 = asuint(mul_legacy(asfloat(s0), asfloat(v26))); // 003168
                v16 = asuint(fmad(asfloat(v18), fneg(asfloat(v32)), asfloat(v27))); // 00316c
                v14 = select(vcc, v21, v20); // 003174
                m0 = true; // 003178
                v13 = asuint(mul_legacy(asfloat(v13), asfloat(v13))); // 00317c
                v21 = asuint(mul_legacy(asfloat(v16), asfloat(v22))); // 003180
                v16 = select(vcc, v25, v12); // 003184
                v25 = asuint(mul_legacy(asfloat(v32), asfloat(v18))); // 003188
                v13 = asuint(fmad(asfloat(v30), asfloat(v30), asfloat(v13))); // 00318c
                v30 = asuint(mul_legacy(asfloat(v26), asfloat(v28))); // 003190
                v32 = asuint(mul_legacy(asfloat(v24), asfloat(v28))); // 003194
                v28 = asuint(mul_legacy(asfloat(v21), asfloat(v28))); // 003198
                v18 = asuint(mul_legacy(asfloat(v19), asfloat(v31))); // 00319c
                v13 = asuint(rsq_(asfloat(v13))); // 0031a0
                v19 = asuint(mul_legacy(asfloat(v33), asfloat(v31))); // 0031a4
                v7 = asuint(fmad(asfloat(v30), asfloat(v13), asfloat(v7))); // 0031a8
                v6 = asuint(fmad(asfloat(v32), asfloat(v13), asfloat(v6))); // 0031ac
                v25 = asuint(fmad(asfloat(v28), asfloat(v13), asfloat(v25))); // 0031b0
                v13 = 0x3f800000u; // 0031b4
                ex = (0x00000001u == v29); // 0031b8
                uint _t122 = asuint(fsub(asfloat(v27), asfloat(v25))); // 0031bc
                uint _t123 = asuint(fsub(asfloat(v25), asfloat(_t122))); // 0031c0
                uint _t124 = asuint(vmax(abs(asfloat(_t122)), asfloat(_t123))); // 0031c4
                uint _t125 = 0x00000000u; // 0031cc
                v13 = select(ex, _t124, v13);
                v15 = select(ex, _t125, v15);
                ex = m0; // 0031d0
                v28 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v7))); // 0031dc
                v29 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v6))); // 0031e4
                v30 = (0x00000020u & v17); // 0031ec
                v27 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v25))); // 0031f0
                m24 = true; // 0031f8
                { uint2 w = cbv_off(cb_0_880, 0x00000218u); s0 = view_dword(w, 0u); } // 003200
                s1 = 0x00c00000u; // 003208
                s2 = 0x14000000u; // 003210
                s3 = 0x00000000u; // 003214
                s0 = s0 << (0x00000005u & 31u); scc = (s0 != 0u); // 00321c
                heap0 = s0; // 003220
                s0 = 0x000001b6u; // 003228
                { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v28), asfloat(v29)), 0.0f); v28 = asuint(t.x); } // 003230
                vcc = (0.0f > asfloat(v28)); // 003240
                v29 = (0x7fffffffu & v28); // 003244
                v28 = select(vcc, v12, v16); // 00324c
                ex = (0x00000000u == v30); // 003250
                if (ex) { // 003254
                    m2 = true; // 003258
                    ex = (0xffffffffu == v15); // 00325c
                    uint _t126 = asuint(fadd(asfloat(s55), 1.0f)); // 003264
                    uint _t127 = select(vcc, v14, v20); // 00326c
                    m16 = ex; // 003270
                    uint _t128 = asuint(fsub(asfloat(_t126), asfloat(v29))); // 003274
                    uint _t129 = asuint(fsub(asfloat(_t126), asfloat(v27))); // 003278
                    uint _t130 = 0x3f800000u; // 00327c
                    uint _t131 = asuint(mul_legacy(asfloat(_t127), asfloat(_t128))); // 003280
                    v18 = select(ex, _t130, v18);
                    v19 = select(ex, _t131, v19);
                    v30 = select(ex, _t128, v30);
                    v31 = select(ex, _t129, v31);
                    ex = and(ex, (asfloat(_t129) < asfloat(_t131))); // 003284
                    m0 = and(ex, (asfloat(v29) < asfloat(v27))); // 003288
                    uint _t132 = select(m0, 0x00000000u, 0xbf800000u); // 003290
                    uint _t133 = asuint(fmad(asfloat(_t132), asfloat(v28), 1.0f)); // 003298
                    v18 = select(ex, _t133, v18);
                    ex = m16; // 0032a0
                    ex = and(m2, !ex); // 0032a4
                    uint _t134 = asuint(fmad(asfloat(v13), asfloat(v22), asfloat(v27))); // 0032a8
                    uint _t135 = asuint(mul_legacy(asfloat(v13), asfloat(v22))); // 0032ac
                    uint _t136 = asuint(fsub(asfloat(_t134), asfloat(v29))); // 0032b0
                    uint _t137 = asuint(fsub(1.0f, asfloat(v28))); // 0032b4
                    m0 = and(ex, (abs(asfloat(_t136)) < asfloat(_t135))); // 0032b8
                    uint _t138 = select(m0, _t137, 0x3f800000u); // 0032c0
                    v18 = select(ex, _t138, v18);
                    v19 = select(ex, _t136, v19);
                    v27 = select(ex, _t137, v27);
                    ex = m2; // 0032c8
                    v7 = asuint(fadd(asfloat(v7), asfloat(v26))); // 0032cc
                    v27 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 0032d0
                    v19 = asuint(fadd(asfloat(v6), asfloat(v24))); // 0032d4
                    v28 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 0032d8
                    s0 = 0x000001b6u; // 0032dc
                    s1 = 0x00c00000u; // 0032e0
                    v6 = asuint(fmad(asfloat(v27), asfloat(v23), asfloat(v7))); // 0032e8
                    s2 = 0x14000000u; // 0032f0
                    v24 = asuint(fmad(asfloat(v28), asfloat(v23), asfloat(v19))); // 0032f4
                    s3 = 0x00000000u; // 0032fc
                    v26 = asuint(fadd(asfloat(v25), asfloat(v21))); // 003300
                    v29 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 003304
                    { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v6), asfloat(v24)), 0.0f); v24 = asuint(t.x); } // 003308
                    v6 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 003314
                    m2 = true; // 003318
                    v22 = asuint(fmad(asfloat(v29), asfloat(v23), asfloat(v26))); // 00331c
                    m0 = (0.0f > asfloat(v24)); // 003328
                    v24 = (0x7fffffffu & v24); // 003330
                    v21 = select(m0, v12, v16); // 003338
                    ex = (0xffffffffu == v15); // 003340
                    uint _t139 = asuint(fadd(asfloat(s55), 1.0f)); // 003348
                    uint _t140 = select(m0, v14, v20); // 003350
                    m16 = ex; // 003358
                    uint _t141 = asuint(fsub(asfloat(_t139), asfloat(v24))); // 00335c
                    uint _t142 = asuint(fsub(asfloat(_t139), asfloat(v22))); // 003360
                    uint _t143 = asuint(mul_legacy(asfloat(_t140), asfloat(_t141))); // 003364
                    uint _t144 = 0x3f800000u; // 003368
                    v25 = select(ex, _t142, v25);
                    v30 = select(ex, _t144, v30);
                    v31 = select(ex, _t143, v31);
                    ex = and(ex, (asfloat(_t142) < asfloat(_t143))); // 00336c
                    m0 = and(ex, (asfloat(v24) < asfloat(v22))); // 003370
                    uint _t145 = select(m0, 0x00000000u, 0xbf800000u); // 003378
                    uint _t146 = asuint(fmad(asfloat(_t145), asfloat(v21), 1.0f)); // 003380
                    v22 = select(ex, _t145, v22);
                    v30 = select(ex, _t146, v30);
                    ex = m16; // 003388
                    ex = and(m2, !ex); // 00338c
                    uint _t147 = asuint(fmad(asfloat(v13), asfloat(v6), asfloat(v22))); // 003390
                    uint _t148 = asuint(mul_legacy(asfloat(v13), asfloat(v6))); // 003394
                    uint _t149 = asuint(fsub(1.0f, asfloat(v21))); // 003398
                    uint _t150 = asuint(fsub(asfloat(_t147), asfloat(v24))); // 00339c
                    m0 = and(ex, (abs(asfloat(_t150)) < asfloat(_t148))); // 0033a0
                    uint _t151 = select(m0, _t149, 0x3f800000u); // 0033a8
                    v21 = select(ex, _t149, v21);
                    v22 = select(ex, _t150, v22);
                    v25 = select(ex, _t148, v25);
                    v30 = select(ex, _t151, v30);
                    ex = m2; // 0033b0
                    v7 = asuint(fadd(asfloat(v7), asfloat(v27))); // 0033b4
                    v24 = asuint(mul_legacy(asfloat(v27), asfloat(v11))); // 0033b8
                    v21 = asuint(fadd(asfloat(v19), asfloat(v28))); // 0033bc
                    v25 = asuint(mul_legacy(asfloat(v28), asfloat(v11))); // 0033c0
                    s0 = 0x000001b6u; // 0033c4
                    s1 = 0x00c00000u; // 0033c8
                    v19 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v7))); // 0033d0
                    s2 = 0x14000000u; // 0033d8
                    v22 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v21))); // 0033dc
                    s3 = 0x00000000u; // 0033e4
                    v27 = asuint(mul_legacy(asfloat(v6), asfloat(v11))); // 0033e8
                    { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v19), asfloat(v22)), 0.0f); v28 = asuint(t.x); } // 0033ec
                    v22 = asuint(fadd(asfloat(v26), asfloat(v29))); // 0033f8
                    v26 = asuint(mul_legacy(asfloat(v29), asfloat(v11))); // 0033fc
                    v19 = asuint(mul_legacy(asfloat(v30), asfloat(v18))); // 003400
                    m2 = true; // 003404
                    v18 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v22))); // 003408
                    m0 = (0.0f > asfloat(v28)); // 003414
                    v28 = (0x7fffffffu & v28); // 00341c
                    v6 = select(m0, v12, v16); // 003424
                    ex = (0xffffffffu == v15); // 00342c
                    uint _t152 = asuint(fadd(asfloat(s55), 1.0f)); // 003434
                    uint _t153 = select(m0, v14, v20); // 00343c
                    m16 = ex; // 003444
                    uint _t154 = asuint(fsub(asfloat(_t152), asfloat(v28))); // 003448
                    uint _t155 = asuint(fsub(asfloat(_t152), asfloat(v18))); // 00344c
                    uint _t156 = asuint(mul_legacy(asfloat(_t153), asfloat(_t154))); // 003450
                    uint _t157 = 0x3f800000u; // 003454
                    v29 = select(ex, _t155, v29);
                    v30 = select(ex, _t157, v30);
                    v31 = select(ex, _t156, v31);
                    ex = and(ex, (asfloat(_t155) < asfloat(_t156))); // 003458
                    m0 = and(ex, (asfloat(v28) < asfloat(v18))); // 00345c
                    uint _t158 = select(m0, 0x00000000u, 0xbf800000u); // 003464
                    uint _t159 = asuint(fmad(asfloat(_t158), asfloat(v6), 1.0f)); // 00346c
                    v18 = select(ex, _t158, v18);
                    v30 = select(ex, _t159, v30);
                    ex = m16; // 003474
                    ex = and(m2, !ex); // 003478
                    uint _t160 = asuint(fmad(asfloat(v13), asfloat(v27), asfloat(v18))); // 00347c
                    uint _t161 = asuint(mul_legacy(asfloat(v13), asfloat(v27))); // 003480
                    uint _t162 = asuint(fsub(1.0f, asfloat(v6))); // 003484
                    uint _t163 = asuint(fsub(asfloat(_t160), asfloat(v28))); // 003488
                    m0 = and(ex, (abs(asfloat(_t163)) < asfloat(_t161))); // 00348c
                    uint _t164 = select(m0, _t162, 0x3f800000u); // 003494
                    v6 = select(ex, _t162, v6);
                    v18 = select(ex, _t163, v18);
                    v29 = select(ex, _t161, v29);
                    v30 = select(ex, _t164, v30);
                    ex = m2; // 00349c
                    v28 = asuint(fadd(asfloat(v7), asfloat(v24))); // 0034a0
                    v29 = asuint(fadd(asfloat(v21), asfloat(v25))); // 0034a4
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 0034a8
                    v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 0034ac
                    s0 = 0x000001b6u; // 0034b0
                    s1 = 0x00c00000u; // 0034b4
                    s2 = 0x14000000u; // 0034bc
                    v6 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v28))); // 0034c0
                    v7 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v29))); // 0034c8
                    s3 = 0x00000000u; // 0034d0
                    v18 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 0034d4
                    { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v6), asfloat(v7)), 0.0f); v31 = asuint(t.x); } // 0034d8
                    v7 = asuint(fadd(asfloat(v22), asfloat(v26))); // 0034e0
                    v6 = asuint(mul_legacy(asfloat(v19), asfloat(v30))); // 0034e4
                    v19 = asuint(mul_legacy(asfloat(v27), asfloat(v11))); // 0034e8
                    m2 = true; // 0034ec
                    v21 = asuint(fmad(asfloat(v18), asfloat(v23), asfloat(v7))); // 0034f0
                    m0 = (0.0f > asfloat(v31)); // 0034fc
                    v27 = (0x7fffffffu & v31); // 003504
                    v22 = select(m0, v12, v16); // 00350c
                    ex = (0xffffffffu == v15); // 003514
                    uint _t165 = asuint(fadd(asfloat(s55), 1.0f)); // 00351c
                    uint _t166 = select(m0, v14, v20); // 003524
                    m16 = ex; // 00352c
                    uint _t167 = asuint(fsub(asfloat(_t165), asfloat(v27))); // 003530
                    uint _t168 = asuint(fsub(asfloat(_t165), asfloat(v21))); // 003534
                    uint _t169 = 0x3f800000u; // 003538
                    uint _t170 = asuint(mul_legacy(asfloat(_t166), asfloat(_t167))); // 00353c
                    v26 = select(ex, _t169, v26);
                    v30 = select(ex, _t170, v30);
                    v31 = select(ex, _t167, v31);
                    v32 = select(ex, _t168, v32);
                    ex = and(ex, (asfloat(_t168) < asfloat(_t170))); // 003540
                    m0 = and(ex, (asfloat(v27) < asfloat(v21))); // 003544
                    uint _t171 = select(m0, 0x00000000u, 0xbf800000u); // 00354c
                    uint _t172 = asuint(fmad(asfloat(_t171), asfloat(v22), 1.0f)); // 003554
                    v21 = select(ex, _t171, v21);
                    v26 = select(ex, _t172, v26);
                    ex = m16; // 00355c
                    ex = and(m2, !ex); // 003560
                    uint _t173 = asuint(fmad(asfloat(v13), asfloat(v19), asfloat(v21))); // 003564
                    uint _t174 = asuint(mul_legacy(asfloat(v13), asfloat(v19))); // 003568
                    uint _t175 = asuint(fsub(1.0f, asfloat(v22))); // 00356c
                    uint _t176 = asuint(fsub(asfloat(_t173), asfloat(v27))); // 003570
                    m0 = and(ex, (abs(asfloat(_t176)) < asfloat(_t174))); // 003574
                    uint _t177 = select(m0, _t175, 0x3f800000u); // 00357c
                    v21 = select(ex, _t176, v21);
                    v22 = select(ex, _t175, v22);
                    v26 = select(ex, _t177, v26);
                    ex = m2; // 003584
                    v21 = asuint(fadd(asfloat(v28), asfloat(v24))); // 003588
                    v22 = asuint(fadd(asfloat(v29), asfloat(v25))); // 00358c
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003590
                    v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 003594
                    s0 = 0x000001b6u; // 003598
                    s1 = 0x00c00000u; // 00359c
                    s2 = 0x14000000u; // 0035a4
                    v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 0035a8
                    v28 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v22))); // 0035b0
                    s3 = 0x00000000u; // 0035b8
                    v17 = (0x00000010u & v17); // 0035bc
                    v7 = asuint(fadd(asfloat(v7), asfloat(v18))); // 0035c0
                    v6 = asuint(mul_legacy(asfloat(v6), asfloat(v26))); // 0035c4
                    { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v27), asfloat(v28)), 0.0f); v27 = asuint(t.x); } // 0035c8
                    m0 = (0x00000000u == v17); // 0035d4
                    v17 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 0035dc
                    v18 = asuint(mul_legacy(asfloat(v19), asfloat(v11))); // 0035e0
                    v19 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 0035e4
                    m2 = (0.0f > asfloat(v27)); // 0035f0
                    m16 = or(m0, m2); // 0035f8
                    v28 = select(m16, 0x3f800000u, 0x00000000u); // 0035fc
                    m16 = true; // 003604
                    v29 = asuint(mul_legacy(asfloat(v28), asfloat(v16))); // 003608
                    v28 = (0x7fffffffu & v27); // 00360c
                    v27 = select(m2, v12, v29); // 003614
                    ex = (0xffffffffu == v15); // 00361c
                    uint _t178 = asuint(fadd(asfloat(s55), 1.0f)); // 003624
                    uint _t179 = select(m2, v14, v20); // 00362c
                    m18 = ex; // 003634
                    uint _t180 = asuint(fsub(asfloat(_t178), asfloat(v28))); // 003638
                    uint _t181 = asuint(fsub(asfloat(_t178), asfloat(v19))); // 00363c
                    uint _t182 = 0x3f800000u; // 003640
                    uint _t183 = asuint(mul_legacy(asfloat(_t179), asfloat(_t180))); // 003644
                    v26 = select(ex, _t182, v26);
                    v29 = select(ex, _t183, v29);
                    v30 = select(ex, _t180, v30);
                    v31 = select(ex, _t181, v31);
                    ex = and(ex, (asfloat(_t181) < asfloat(_t183))); // 003648
                    m2 = and(ex, (asfloat(v28) < asfloat(v19))); // 00364c
                    uint _t184 = select(m2, 0x00000000u, 0xbf800000u); // 003654
                    uint _t185 = asuint(fmad(asfloat(v27), asfloat(_t184), 1.0f)); // 00365c
                    v19 = select(ex, _t184, v19);
                    v26 = select(ex, _t185, v26);
                    ex = m18; // 003664
                    ex = and(m16, !ex); // 003668
                    uint _t186 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v19))); // 00366c
                    uint _t187 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 003670
                    uint _t188 = asuint(fsub(1.0f, asfloat(v27))); // 003674
                    uint _t189 = asuint(fsub(asfloat(_t186), asfloat(v28))); // 003678
                    m2 = and(ex, (abs(asfloat(_t189)) < asfloat(_t187))); // 00367c
                    uint _t190 = select(m2, _t188, 0x3f800000u); // 003684
                    v19 = select(ex, _t189, v19);
                    v26 = select(ex, _t190, v26);
                    v27 = select(ex, _t188, v27);
                    ex = m16; // 00368c
                    v19 = asuint(fadd(asfloat(v21), asfloat(v24))); // 003690
                    v21 = asuint(fadd(asfloat(v22), asfloat(v25))); // 003694
                    v22 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003698
                    v24 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 00369c
                    s16 = 0x000001b6u; // 0036a0
                    s17 = 0x00c00000u; // 0036a4
                    s18 = 0x14000000u; // 0036ac
                    v25 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 0036b0
                    v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 0036b8
                    s19 = 0x00000000u; // 0036c0
                    v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 0036c4
                    v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 0036c8
                    v6 = asuint(mul_legacy(asfloat(v6), asfloat(v26))); // 0036cc
                    { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v25), asfloat(v27)), 0.0f); v25 = asuint(t.x); } // 0036d0
                    v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 0036dc
                    m2 = (0.0f > asfloat(v25)); // 0036e4
                    v28 = (0x7fffffffu & v25); // 0036ec
                    m16 = or(m0, m2); // 0036f4
                    v27 = select(m16, 0x3f800000u, 0x00000000u); // 0036f8
                    m16 = true; // 003700
                    v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 003704
                    v27 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 003708
                    v26 = select(m2, v12, v29); // 003710
                    ex = (0xffffffffu == v15); // 003718
                    uint _t191 = asuint(fadd(asfloat(s55), 1.0f)); // 003720
                    uint _t192 = select(m2, v14, v20); // 003728
                    m18 = ex; // 003730
                    uint _t193 = asuint(fsub(asfloat(_t191), asfloat(v28))); // 003734
                    uint _t194 = asuint(fsub(asfloat(_t191), asfloat(v27))); // 003738
                    uint _t195 = 0x3f800000u; // 00373c
                    uint _t196 = asuint(mul_legacy(asfloat(_t192), asfloat(_t193))); // 003740
                    v25 = select(ex, _t195, v25);
                    v29 = select(ex, _t196, v29);
                    v30 = select(ex, _t193, v30);
                    v31 = select(ex, _t194, v31);
                    ex = and(ex, (asfloat(_t194) < asfloat(_t196))); // 003744
                    m2 = and(ex, (asfloat(v28) < asfloat(v27))); // 003748
                    uint _t197 = select(m2, 0x00000000u, 0xbf800000u); // 003750
                    uint _t198 = asuint(fmad(asfloat(v26), asfloat(_t197), 1.0f)); // 003758
                    v25 = select(ex, _t198, v25);
                    ex = m18; // 003760
                    ex = and(m16, !ex); // 003764
                    uint _t199 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v27))); // 003768
                    uint _t200 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 00376c
                    uint _t201 = asuint(fsub(1.0f, asfloat(v26))); // 003770
                    uint _t202 = asuint(fsub(asfloat(_t199), asfloat(v28))); // 003774
                    m2 = and(ex, (abs(asfloat(_t202)) < asfloat(_t200))); // 003778
                    uint _t203 = select(m2, _t201, 0x3f800000u); // 003780
                    v25 = select(ex, _t203, v25);
                    v26 = select(ex, _t201, v26);
                    v27 = select(ex, _t202, v27);
                    ex = m16; // 003788
                    v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 00378c
                    v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 003790
                    v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 003794
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003798
                    s16 = 0x000001b6u; // 00379c
                    s17 = 0x00c00000u; // 0037a0
                    s18 = 0x14000000u; // 0037a8
                    v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 0037ac
                    v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 0037b4
                    s19 = 0x00000000u; // 0037bc
                    v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 0037c0
                    v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 0037c4
                    v6 = asuint(mul_legacy(asfloat(v6), asfloat(v25))); // 0037c8
                    { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 0037cc
                    v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 0037d8
                    m2 = (0.0f > asfloat(v26)); // 0037e0
                    v28 = (0x7fffffffu & v26); // 0037e8
                    m16 = or(m0, m2); // 0037f0
                    v27 = select(m16, 0x3f800000u, 0x00000000u); // 0037f4
                    m16 = true; // 0037fc
                    v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 003800
                    v27 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 003804
                    v26 = select(m2, v12, v29); // 00380c
                    ex = (0xffffffffu == v15); // 003814
                    uint _t204 = asuint(fadd(asfloat(s55), 1.0f)); // 00381c
                    uint _t205 = select(m2, v14, v20); // 003824
                    m18 = ex; // 00382c
                    uint _t206 = asuint(fsub(asfloat(_t204), asfloat(v28))); // 003830
                    uint _t207 = asuint(fsub(asfloat(_t204), asfloat(v27))); // 003834
                    uint _t208 = 0x3f800000u; // 003838
                    uint _t209 = asuint(mul_legacy(asfloat(_t205), asfloat(_t206))); // 00383c
                    v25 = select(ex, _t208, v25);
                    v29 = select(ex, _t209, v29);
                    v30 = select(ex, _t206, v30);
                    v31 = select(ex, _t207, v31);
                    ex = and(ex, (asfloat(_t207) < asfloat(_t209))); // 003840
                    m2 = and(ex, (asfloat(v28) < asfloat(v27))); // 003844
                    uint _t210 = select(m2, 0x00000000u, 0xbf800000u); // 00384c
                    uint _t211 = asuint(fmad(asfloat(v26), asfloat(_t210), 1.0f)); // 003854
                    v25 = select(ex, _t211, v25);
                    ex = m18; // 00385c
                    ex = and(m16, !ex); // 003860
                    uint _t212 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v27))); // 003864
                    uint _t213 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 003868
                    uint _t214 = asuint(fsub(1.0f, asfloat(v26))); // 00386c
                    uint _t215 = asuint(fsub(asfloat(_t212), asfloat(v28))); // 003870
                    m2 = and(ex, (abs(asfloat(_t215)) < asfloat(_t213))); // 003874
                    uint _t216 = select(m2, _t214, 0x3f800000u); // 00387c
                    v25 = select(ex, _t216, v25);
                    v26 = select(ex, _t214, v26);
                    v27 = select(ex, _t215, v27);
                    ex = m16; // 003884
                    v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 003888
                    v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 00388c
                    v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 003890
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003894
                    s16 = 0x000001b6u; // 003898
                    s17 = 0x00c00000u; // 00389c
                    s18 = 0x14000000u; // 0038a4
                    v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 0038a8
                    v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 0038b0
                    s19 = 0x00000000u; // 0038b8
                    v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 0038bc
                    v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 0038c0
                    v6 = asuint(mul_legacy(asfloat(v6), asfloat(v25))); // 0038c4
                    { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v27 = asuint(t.x); } // 0038c8
                    v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 0038d4
                    m2 = (0.0f > asfloat(v27)); // 0038dc
                    v28 = (0x7fffffffu & v27); // 0038e4
                    m16 = or(m0, m2); // 0038ec
                    v26 = select(m16, 0x3f800000u, 0x00000000u); // 0038f0
                    m16 = true; // 0038f8
                    v29 = asuint(mul_legacy(asfloat(v26), asfloat(v16))); // 0038fc
                    v26 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 003900
                    v27 = select(m2, v12, v29); // 003908
                    ex = (0xffffffffu == v15); // 003910
                    uint _t217 = asuint(fadd(asfloat(s55), 1.0f)); // 003918
                    uint _t218 = select(m2, v14, v20); // 003920
                    m18 = ex; // 003928
                    uint _t219 = asuint(fsub(asfloat(_t217), asfloat(v28))); // 00392c
                    uint _t220 = asuint(fsub(asfloat(_t217), asfloat(v26))); // 003930
                    uint _t221 = 0x3f800000u; // 003934
                    uint _t222 = asuint(mul_legacy(asfloat(_t218), asfloat(_t219))); // 003938
                    v25 = select(ex, _t221, v25);
                    v29 = select(ex, _t222, v29);
                    v30 = select(ex, _t219, v30);
                    v31 = select(ex, _t220, v31);
                    ex = and(ex, (asfloat(_t220) < asfloat(_t222))); // 00393c
                    m2 = and(ex, (asfloat(v28) < asfloat(v26))); // 003940
                    uint _t223 = select(m2, 0x00000000u, 0xbf800000u); // 003948
                    uint _t224 = asuint(fmad(asfloat(v27), asfloat(_t223), 1.0f)); // 003950
                    v25 = select(ex, _t224, v25);
                    ex = m18; // 003958
                    ex = and(m16, !ex); // 00395c
                    uint _t225 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v26))); // 003960
                    uint _t226 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 003964
                    uint _t227 = asuint(fsub(1.0f, asfloat(v27))); // 003968
                    uint _t228 = asuint(fsub(asfloat(_t225), asfloat(v28))); // 00396c
                    m2 = and(ex, (abs(asfloat(_t228)) < asfloat(_t226))); // 003970
                    uint _t229 = select(m2, _t227, 0x3f800000u); // 003978
                    v25 = select(ex, _t229, v25);
                    v26 = select(ex, _t228, v26);
                    v27 = select(ex, _t227, v27);
                    ex = m16; // 003980
                    v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 003984
                    v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 003988
                    v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 00398c
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003990
                    s16 = 0x000001b6u; // 003994
                    s17 = 0x00c00000u; // 003998
                    s18 = 0x14000000u; // 0039a0
                    v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 0039a4
                    v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 0039ac
                    s19 = 0x00000000u; // 0039b4
                    v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 0039b8
                    v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 0039bc
                    v6 = asuint(mul_legacy(asfloat(v6), asfloat(v25))); // 0039c0
                    { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 0039c4
                    v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 0039d0
                    v25 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 0039d4
                    m2 = (0.0f > asfloat(v26)); // 0039e0
                    v28 = (0x7fffffffu & v26); // 0039e8
                    m16 = or(m0, m2); // 0039f0
                    v27 = select(m16, 0x3f800000u, 0x00000000u); // 0039f4
                    m16 = true; // 0039fc
                    v27 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 003a00
                    v26 = select(m2, v12, v27); // 003a04
                    ex = (0xffffffffu == v15); // 003a0c
                    uint _t230 = asuint(fadd(asfloat(s55), 1.0f)); // 003a14
                    uint _t231 = select(m2, v14, v20); // 003a1c
                    m18 = ex; // 003a24
                    uint _t232 = asuint(fsub(asfloat(_t230), asfloat(v28))); // 003a28
                    uint _t233 = asuint(fsub(asfloat(_t230), asfloat(v25))); // 003a2c
                    uint _t234 = 0x3f800000u; // 003a30
                    uint _t235 = asuint(mul_legacy(asfloat(_t231), asfloat(_t232))); // 003a34
                    v27 = select(ex, _t234, v27);
                    v29 = select(ex, _t235, v29);
                    v30 = select(ex, _t232, v30);
                    v31 = select(ex, _t233, v31);
                    ex = and(ex, (asfloat(_t233) < asfloat(_t235))); // 003a38
                    m2 = and(ex, (asfloat(v28) < asfloat(v25))); // 003a3c
                    uint _t236 = select(m2, 0x00000000u, 0xbf800000u); // 003a44
                    uint _t237 = asuint(fmad(asfloat(v26), asfloat(_t236), 1.0f)); // 003a4c
                    v25 = select(ex, _t236, v25);
                    v27 = select(ex, _t237, v27);
                    ex = m18; // 003a54
                    ex = and(m16, !ex); // 003a58
                    uint _t238 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v25))); // 003a5c
                    uint _t239 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 003a60
                    uint _t240 = asuint(fsub(1.0f, asfloat(v26))); // 003a64
                    uint _t241 = asuint(fsub(asfloat(_t238), asfloat(v28))); // 003a68
                    m2 = and(ex, (abs(asfloat(_t241)) < asfloat(_t239))); // 003a6c
                    uint _t242 = select(m2, _t240, 0x3f800000u); // 003a74
                    v25 = select(ex, _t241, v25);
                    v26 = select(ex, _t240, v26);
                    v27 = select(ex, _t242, v27);
                    ex = m16; // 003a7c
                    v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 003a80
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003a84
                    v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 003a88
                    v25 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 003a8c
                    s16 = 0x000001b6u; // 003a90
                    s17 = 0x00c00000u; // 003a94
                    v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 003a9c
                    s18 = 0x14000000u; // 003aa4
                    v22 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v19))); // 003aa8
                    s19 = 0x00000000u; // 003ab0
                    v6 = asuint(mul_legacy(asfloat(v6), asfloat(v27))); // 003ab4
                    v27 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 003ab8
                    { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v22), asfloat(v26)), 0.0f); v28 = asuint(t.x); } // 003abc
                    v22 = asuint(fadd(asfloat(v7), asfloat(v17))); // 003ac8
                    v26 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 003acc
                    v7 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v22))); // 003ad0
                    m2 = (0.0f > asfloat(v28)); // 003adc
                    v18 = (0x7fffffffu & v28); // 003ae4
                    m16 = or(m0, m2); // 003aec
                    v29 = select(m16, 0x3f800000u, 0x00000000u); // 003af0
                    m16 = true; // 003af8
                    v17 = asuint(mul_legacy(asfloat(v29), asfloat(v16))); // 003afc
                    v17 = select(m2, v12, v17); // 003b00
                    ex = (0xffffffffu == v15); // 003b08
                    uint _t243 = asuint(fadd(asfloat(s55), 1.0f)); // 003b10
                    uint _t244 = select(m2, v14, v20); // 003b18
                    m18 = ex; // 003b20
                    uint _t245 = asuint(fsub(asfloat(_t243), asfloat(v18))); // 003b24
                    uint _t246 = asuint(fsub(asfloat(_t243), asfloat(v7))); // 003b28
                    uint _t247 = 0x3f800000u; // 003b2c
                    uint _t248 = asuint(mul_legacy(asfloat(_t244), asfloat(_t245))); // 003b30
                    v28 = select(ex, _t247, v28);
                    v29 = select(ex, _t248, v29);
                    v30 = select(ex, _t245, v30);
                    v31 = select(ex, _t246, v31);
                    ex = and(ex, (asfloat(_t246) < asfloat(_t248))); // 003b34
                    m2 = and(ex, (asfloat(v18) < asfloat(v7))); // 003b38
                    uint _t249 = select(m2, 0x00000000u, 0xbf800000u); // 003b40
                    uint _t250 = asuint(fmad(asfloat(v17), asfloat(_t249), 1.0f)); // 003b48
                    v7 = select(ex, _t249, v7);
                    v28 = select(ex, _t250, v28);
                    ex = m18; // 003b50
                    ex = and(m16, !ex); // 003b54
                    uint _t251 = asuint(fmad(asfloat(v13), asfloat(v27), asfloat(v7))); // 003b58
                    uint _t252 = asuint(mul_legacy(asfloat(v13), asfloat(v27))); // 003b5c
                    uint _t253 = asuint(fsub(1.0f, asfloat(v17))); // 003b60
                    uint _t254 = asuint(fsub(asfloat(_t251), asfloat(v18))); // 003b64
                    m2 = and(ex, (abs(asfloat(_t254)) < asfloat(_t252))); // 003b68
                    uint _t255 = select(m2, _t253, 0x3f800000u); // 003b70
                    v7 = select(ex, _t254, v7);
                    v17 = select(ex, _t253, v17);
                    v28 = select(ex, _t255, v28);
                    ex = m16; // 003b78
                    v17 = asuint(fadd(asfloat(v19), asfloat(v25))); // 003b7c
                    v7 = asuint(fadd(asfloat(v21), asfloat(v24))); // 003b80
                    v18 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003b84
                    v19 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 003b88
                    s16 = 0x000001b6u; // 003b8c
                    s17 = 0x00c00000u; // 003b90
                    s18 = 0x14000000u; // 003b98
                    v24 = asuint(fmad(asfloat(v18), asfloat(v23), asfloat(v7))); // 003b9c
                    v21 = asuint(fmad(asfloat(v19), asfloat(v23), asfloat(v17))); // 003ba4
                    s19 = 0x00000000u; // 003bac
                    v22 = asuint(fadd(asfloat(v22), asfloat(v26))); // 003bb0
                    { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v21), asfloat(v24)), 0.0f); v25 = asuint(t.x); } // 003bb4
                    v24 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 003bc0
                    m2 = (0.0f > asfloat(v25)); // 003bc8
                    v26 = (0x7fffffffu & v25); // 003bd0
                    m16 = or(m0, m2); // 003bd8
                    v21 = select(m16, 0x3f800000u, 0x00000000u); // 003bdc
                    m16 = true; // 003be4
                    v29 = asuint(mul_legacy(asfloat(v21), asfloat(v16))); // 003be8
                    v21 = asuint(mul_legacy(asfloat(v6), asfloat(v28))); // 003bec
                    v6 = asuint(mul_legacy(asfloat(v27), asfloat(v11))); // 003bf0
                    v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v22))); // 003bf4
                    v25 = select(m2, v12, v29); // 003bfc
                    ex = (0xffffffffu == v15); // 003c04
                    uint _t256 = asuint(fadd(asfloat(s55), 1.0f)); // 003c0c
                    uint _t257 = select(m2, v14, v20); // 003c14
                    m18 = ex; // 003c1c
                    uint _t258 = asuint(fsub(asfloat(_t256), asfloat(v26))); // 003c20
                    uint _t259 = asuint(fsub(asfloat(_t256), asfloat(v27))); // 003c24
                    uint _t260 = 0x3f800000u; // 003c28
                    uint _t261 = asuint(mul_legacy(asfloat(_t257), asfloat(_t258))); // 003c2c
                    v28 = select(ex, _t260, v28);
                    v29 = select(ex, _t261, v29);
                    v30 = select(ex, _t258, v30);
                    v31 = select(ex, _t259, v31);
                    ex = and(ex, (asfloat(_t259) < asfloat(_t261))); // 003c30
                    m2 = and(ex, (asfloat(v26) < asfloat(v27))); // 003c34
                    uint _t262 = select(m2, 0x00000000u, 0xbf800000u); // 003c3c
                    uint _t263 = asuint(fmad(asfloat(v25), asfloat(_t262), 1.0f)); // 003c44
                    v26 = select(ex, _t262, v26);
                    v28 = select(ex, _t263, v28);
                    ex = m18; // 003c4c
                    ex = and(m16, !ex); // 003c50
                    uint _t264 = asuint(fmad(asfloat(v13), asfloat(v6), asfloat(v27))); // 003c54
                    uint _t265 = asuint(mul_legacy(asfloat(v13), asfloat(v6))); // 003c58
                    uint _t266 = asuint(fsub(1.0f, asfloat(v25))); // 003c5c
                    uint _t267 = asuint(fsub(asfloat(_t264), asfloat(v26))); // 003c60
                    m2 = and(ex, (abs(asfloat(_t267)) < asfloat(_t265))); // 003c64
                    uint _t268 = select(m2, _t266, 0x3f800000u); // 003c6c
                    v25 = select(ex, _t266, v25);
                    v26 = select(ex, _t267, v26);
                    v27 = select(ex, _t264, v27);
                    v28 = select(ex, _t268, v28);
                    ex = m16; // 003c74
                    v23 = asuint(mul_legacy(asfloat(v11), asfloat(v23))); // 003c78
                    s16 = 0x000001b6u; // 003c7c
                    s17 = 0x00c00000u; // 003c80
                    s18 = 0x14000000u; // 003c88
                    s19 = 0x00000000u; // 003c8c
                    v18 = asuint(fmad(asfloat(v23), asfloat(v18), asfloat(v18))); // 003c90
                    v19 = asuint(fmad(asfloat(v23), asfloat(v19), asfloat(v19))); // 003c94
                    v24 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v24))); // 003c98
                    v21 = asuint(mul_legacy(asfloat(v21), asfloat(v28))); // 003c9c
                    v18 = asuint(fadd(asfloat(v18), asfloat(v7))); // 003ca0
                    v17 = asuint(fadd(asfloat(v19), asfloat(v17))); // 003ca4
                    v7 = asuint(fadd(asfloat(v24), asfloat(v22))); // 003ca8
                    { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v17), asfloat(v18)), 0.0f); v17 = asuint(t.x); } // 003cac
                    m16 = true; // 003cb8
                    m2 = (0.0f > asfloat(v17)); // 003cc0
                    v17 = (0x7fffffffu & v17); // 003cc8
                    m0 = or(m0, m2); // 003cd0
                    v18 = select(m0, 0x3f800000u, 0x00000000u); // 003cd4
                    v19 = asuint(mul_legacy(asfloat(v18), asfloat(v16))); // 003cdc
                    v12 = select(m2, v12, v19); // 003ce0
                    ex = (0xffffffffu == v15); // 003ce8
                    uint _t269 = asuint(fadd(asfloat(s55), 1.0f)); // 003cf0
                    uint _t270 = select(m2, v14, v20); // 003cf8
                    m2 = ex; // 003d00
                    uint _t271 = asuint(fsub(asfloat(_t269), asfloat(v17))); // 003d04
                    uint _t272 = asuint(fsub(asfloat(_t269), asfloat(v7))); // 003d08
                    uint _t273 = 0x3f800000u; // 003d0c
                    uint _t274 = asuint(mul_legacy(asfloat(_t270), asfloat(_t271))); // 003d10
                    v6 = select(ex, _t273, v6);
                    v14 = select(ex, _t274, v14);
                    v15 = select(ex, _t271, v15);
                    v16 = select(ex, _t272, v16);
                    ex = and(ex, (asfloat(_t272) < asfloat(_t274))); // 003d14
                    m0 = and(ex, (asfloat(v17) < asfloat(v7))); // 003d18
                    uint _t275 = select(m0, 0x00000000u, 0xbf800000u); // 003d20
                    uint _t276 = asuint(fmad(asfloat(v12), asfloat(_t275), 1.0f)); // 003d28
                    v6 = select(ex, _t276, v6);
                    ex = m2; // 003d30
                    ex = and(m16, !ex); // 003d34
                    uint _t277 = asuint(mul_legacy(asfloat(v6), asfloat(v11))); // 003d38
                    uint _t278 = asuint(fsub(1.0f, asfloat(v12))); // 003d3c
                    uint _t279 = asuint(fmad(asfloat(v13), asfloat(_t277), asfloat(v7))); // 003d40
                    uint _t280 = asuint(mul_legacy(asfloat(v13), asfloat(_t277))); // 003d44
                    uint _t281 = asuint(fsub(asfloat(_t279), asfloat(v17))); // 003d48
                    m0 = and(ex, (abs(asfloat(_t281)) < asfloat(_t280))); // 003d4c
                    uint _t282 = select(m0, _t278, 0x3f800000u); // 003d54
                    v6 = select(ex, _t282, v6);
                    v7 = select(ex, _t281, v7);
                    v11 = select(ex, _t278, v11);
                    ex = m16; // 003d5c
                    v6 = asuint(mul_legacy(asfloat(v21), asfloat(v6))); // 003d60
                }
                ex = and(m24, !ex); // 003d64
                b_3d68 = ex; // 003d68
                if (b_3d68) {
                    m0 = true; // 003d6c
                    ex = (0xffffffffu == v15); // 003d70
                    uint _t283 = asuint(fadd(asfloat(s55), 1.0f)); // 003d78
                    uint _t284 = select(vcc, v14, v20); // 003d80
                    m2 = ex; // 003d84
                    uint _t285 = asuint(fsub(asfloat(_t283), asfloat(v29))); // 003d88
                    uint _t286 = asuint(fsub(asfloat(_t283), asfloat(v27))); // 003d8c
                    uint _t287 = 0x3f800000u; // 003d90
                    uint _t288 = asuint(mul_legacy(asfloat(_t284), asfloat(_t285))); // 003d94
                    v17 = select(ex, _t287, v17);
                    v30 = select(ex, _t288, v30);
                    v31 = select(ex, _t285, v31);
                    v32 = select(ex, _t286, v32);
                    ex = and(ex, (asfloat(_t286) < asfloat(_t288))); // 003d98
                    vcc = and(ex, (asfloat(v29) < asfloat(v27))); // 003d9c
                    uint _t289 = select(vcc, 0x00000000u, 0xbf800000u); // 003da0
                    uint _t290 = asuint(fmad(asfloat(_t289), asfloat(v28), 1.0f)); // 003da8
                    v17 = select(ex, _t290, v17);
                    ex = m2; // 003db0
                    ex = and(m0, !ex); // 003db4
                    uint _t291 = asuint(fmad(asfloat(v13), asfloat(v22), asfloat(v27))); // 003db8
                    uint _t292 = asuint(mul_legacy(asfloat(v13), asfloat(v22))); // 003dbc
                    uint _t293 = asuint(fsub(1.0f, asfloat(v28))); // 003dc0
                    uint _t294 = asuint(fsub(asfloat(_t291), asfloat(v29))); // 003dc4
                    vcc = and(ex, (abs(asfloat(_t294)) < asfloat(_t292))); // 003dc8
                    uint _t295 = select(vcc, _t293, 0x3f800000u); // 003dd0
                    v17 = select(ex, _t295, v17);
                    v27 = select(ex, _t294, v27);
                    v28 = select(ex, _t293, v28);
                    ex = m0; // 003dd4
                    v7 = asuint(fadd(asfloat(v7), asfloat(v26))); // 003dd8
                    v27 = asuint(fadd(asfloat(v6), asfloat(v24))); // 003ddc
                    v28 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 003de0
                    v26 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 003de4
                    s0 = 0x000001b6u; // 003de8
                    s1 = 0x00c00000u; // 003dec
                    s2 = 0x14000000u; // 003df4
                    v24 = asuint(fmad(asfloat(v28), asfloat(v23), asfloat(v27))); // 003df8
                    v6 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v7))); // 003e00
                    s3 = 0x00000000u; // 003e08
                    v29 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 003e0c
                    { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v6), asfloat(v24)), 0.0f); v30 = asuint(t.x); } // 003e10
                    v24 = asuint(fadd(asfloat(v25), asfloat(v21))); // 003e1c
                    v6 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 003e20
                    m0 = true; // 003e24
                    v25 = asuint(fmad(asfloat(v29), asfloat(v23), asfloat(v24))); // 003e28
                    vcc = (0.0f > asfloat(v30)); // 003e34
                    v22 = (0x7fffffffu & v30); // 003e38
                    v21 = select(vcc, v12, v16); // 003e40
                    ex = (0xffffffffu == v15); // 003e44
                    uint _t296 = asuint(fadd(asfloat(s55), 1.0f)); // 003e4c
                    uint _t297 = select(vcc, v14, v20); // 003e54
                    m2 = ex; // 003e58
                    uint _t298 = asuint(fsub(asfloat(_t296), asfloat(v22))); // 003e5c
                    uint _t299 = asuint(fsub(asfloat(_t296), asfloat(v25))); // 003e60
                    uint _t300 = 0x3f800000u; // 003e64
                    uint _t301 = asuint(mul_legacy(asfloat(_t297), asfloat(_t298))); // 003e68
                    v30 = select(ex, _t300, v30);
                    v31 = select(ex, _t301, v31);
                    v32 = select(ex, _t298, v32);
                    v33 = select(ex, _t299, v33);
                    ex = and(ex, (asfloat(_t299) < asfloat(_t301))); // 003e6c
                    vcc = and(ex, (asfloat(v22) < asfloat(v25))); // 003e70
                    uint _t302 = select(vcc, 0x00000000u, 0xbf800000u); // 003e74
                    uint _t303 = asuint(fmad(asfloat(_t302), asfloat(v21), 1.0f)); // 003e7c
                    v22 = select(ex, _t302, v22);
                    v30 = select(ex, _t303, v30);
                    ex = m2; // 003e84
                    ex = and(m0, !ex); // 003e88
                    uint _t304 = asuint(fmad(asfloat(v13), asfloat(v6), asfloat(v25))); // 003e8c
                    uint _t305 = asuint(mul_legacy(asfloat(v13), asfloat(v6))); // 003e90
                    uint _t306 = asuint(fsub(1.0f, asfloat(v21))); // 003e94
                    uint _t307 = asuint(fsub(asfloat(_t304), asfloat(v22))); // 003e98
                    vcc = and(ex, (abs(asfloat(_t307)) < asfloat(_t305))); // 003e9c
                    uint _t308 = select(vcc, _t306, 0x3f800000u); // 003ea4
                    v21 = select(ex, _t306, v21);
                    v22 = select(ex, _t307, v22);
                    v25 = select(ex, _t304, v25);
                    v30 = select(ex, _t308, v30);
                    ex = m0; // 003ea8
                    v21 = asuint(fadd(asfloat(v27), asfloat(v28))); // 003eac
                    v27 = asuint(mul_legacy(asfloat(v28), asfloat(v11))); // 003eb0
                    v7 = asuint(fadd(asfloat(v7), asfloat(v26))); // 003eb4
                    v25 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 003eb8
                    s0 = 0x000001b6u; // 003ebc
                    s1 = 0x00c00000u; // 003ec0
                    v26 = asuint(fmad(asfloat(v27), asfloat(v23), asfloat(v21))); // 003ec8
                    s2 = 0x14000000u; // 003ed0
                    v22 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v7))); // 003ed4
                    s3 = 0x00000000u; // 003edc
                    v28 = asuint(mul_legacy(asfloat(v29), asfloat(v11))); // 003ee0
                    { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v22), asfloat(v26)), 0.0f); v26 = asuint(t.x); } // 003ee4
                    v22 = asuint(fadd(asfloat(v24), asfloat(v29))); // 003ef0
                    v24 = asuint(mul_legacy(asfloat(v30), asfloat(v17))); // 003ef4
                    v29 = asuint(mul_legacy(asfloat(v6), asfloat(v11))); // 003ef8
                    m0 = true; // 003efc
                    v17 = asuint(fmad(asfloat(v28), asfloat(v23), asfloat(v22))); // 003f00
                    vcc = (0.0f > asfloat(v26)); // 003f0c
                    v26 = (0x7fffffffu & v26); // 003f10
                    v6 = select(vcc, v12, v16); // 003f18
                    ex = (0xffffffffu == v15); // 003f1c
                    uint _t309 = asuint(fadd(asfloat(s55), 1.0f)); // 003f24
                    uint _t310 = select(vcc, v14, v20); // 003f2c
                    m2 = ex; // 003f30
                    uint _t311 = asuint(fsub(asfloat(_t309), asfloat(v26))); // 003f34
                    uint _t312 = asuint(fsub(asfloat(_t309), asfloat(v17))); // 003f38
                    uint _t313 = 0x3f800000u; // 003f3c
                    uint _t314 = asuint(mul_legacy(asfloat(_t310), asfloat(_t311))); // 003f40
                    v30 = select(ex, _t313, v30);
                    v31 = select(ex, _t314, v31);
                    v32 = select(ex, _t311, v32);
                    v33 = select(ex, _t312, v33);
                    ex = and(ex, (asfloat(_t312) < asfloat(_t314))); // 003f44
                    vcc = and(ex, (asfloat(v26) < asfloat(v17))); // 003f48
                    uint _t315 = select(vcc, 0x00000000u, 0xbf800000u); // 003f4c
                    uint _t316 = asuint(fmad(asfloat(_t315), asfloat(v6), 1.0f)); // 003f54
                    v17 = select(ex, _t315, v17);
                    v30 = select(ex, _t316, v30);
                    ex = m2; // 003f5c
                    ex = and(m0, !ex); // 003f60
                    uint _t317 = asuint(fmad(asfloat(v13), asfloat(v29), asfloat(v17))); // 003f64
                    uint _t318 = asuint(mul_legacy(asfloat(v13), asfloat(v29))); // 003f68
                    uint _t319 = asuint(fsub(1.0f, asfloat(v6))); // 003f6c
                    uint _t320 = asuint(fsub(asfloat(_t317), asfloat(v26))); // 003f70
                    vcc = and(ex, (abs(asfloat(_t320)) < asfloat(_t318))); // 003f74
                    uint _t321 = select(vcc, _t319, 0x3f800000u); // 003f7c
                    v6 = select(ex, _t319, v6);
                    v17 = select(ex, _t320, v17);
                    v30 = select(ex, _t321, v30);
                    ex = m0; // 003f80
                    v6 = asuint(fadd(asfloat(v7), asfloat(v25))); // 003f84
                    v26 = asuint(fadd(asfloat(v21), asfloat(v27))); // 003f88
                    v7 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 003f8c
                    v17 = asuint(mul_legacy(asfloat(v27), asfloat(v11))); // 003f90
                    s0 = 0x000001b6u; // 003f94
                    s1 = 0x00c00000u; // 003f98
                    s2 = 0x14000000u; // 003fa0
                    v21 = asuint(fmad(asfloat(v7), asfloat(v23), asfloat(v6))); // 003fa4
                    v25 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v26))); // 003fac
                    s3 = 0x00000000u; // 003fb4
                    v27 = asuint(mul_legacy(asfloat(v24), asfloat(v30))); // 003fb8
                    v24 = asuint(mul_legacy(asfloat(v29), asfloat(v11))); // 003fbc
                    { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v21), asfloat(v25)), 0.0f); v31 = asuint(t.x); } // 003fc0
                    v21 = asuint(fadd(asfloat(v22), asfloat(v28))); // 003fcc
                    v22 = asuint(mul_legacy(asfloat(v28), asfloat(v11))); // 003fd0
                    m0 = true; // 003fd4
                    v25 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v21))); // 003fd8
                    vcc = (0.0f > asfloat(v31)); // 003fe4
                    v30 = (0x7fffffffu & v31); // 003fe8
                    v29 = select(vcc, v12, v16); // 003ff0
                    ex = (0xffffffffu == v15); // 003ff4
                    uint _t322 = asuint(fadd(asfloat(s55), 1.0f)); // 003ffc
                    uint _t323 = select(vcc, v14, v20); // 004004
                    m2 = ex; // 004008
                    uint _t324 = asuint(fsub(asfloat(_t322), asfloat(v30))); // 00400c
                    uint _t325 = asuint(fsub(asfloat(_t322), asfloat(v25))); // 004010
                    uint _t326 = 0x3f800000u; // 004014
                    uint _t327 = asuint(mul_legacy(asfloat(_t323), asfloat(_t324))); // 004018
                    v28 = select(ex, _t326, v28);
                    v31 = select(ex, _t327, v31);
                    v32 = select(ex, _t324, v32);
                    v33 = select(ex, _t325, v33);
                    ex = and(ex, (asfloat(_t325) < asfloat(_t327))); // 00401c
                    vcc = and(ex, (asfloat(v30) < asfloat(v25))); // 004020
                    uint _t328 = select(vcc, 0x00000000u, 0xbf800000u); // 004024
                    uint _t329 = asuint(fmad(asfloat(_t328), asfloat(v29), 1.0f)); // 00402c
                    v25 = select(ex, _t328, v25);
                    v28 = select(ex, _t329, v28);
                    ex = m2; // 004034
                    ex = and(m0, !ex); // 004038
                    uint _t330 = asuint(fmad(asfloat(v13), asfloat(v24), asfloat(v25))); // 00403c
                    uint _t331 = asuint(mul_legacy(asfloat(v13), asfloat(v24))); // 004040
                    uint _t332 = asuint(fsub(1.0f, asfloat(v29))); // 004044
                    uint _t333 = asuint(fsub(asfloat(_t330), asfloat(v30))); // 004048
                    vcc = and(ex, (abs(asfloat(_t333)) < asfloat(_t331))); // 00404c
                    uint _t334 = select(vcc, _t332, 0x3f800000u); // 004054
                    v25 = select(ex, _t333, v25);
                    v28 = select(ex, _t334, v28);
                    v29 = select(ex, _t332, v29);
                    ex = m0; // 004058
                    v25 = asuint(fadd(asfloat(v6), asfloat(v7))); // 004064
                    v26 = asuint(fadd(asfloat(v26), asfloat(v17))); // 004068
                    s0 = 0x000001b6u; // 00406c
                    s1 = 0x00c00000u; // 004070
                    s2 = 0x14000000u; // 004078
                    v6 = asuint(fsub(asfloat(v18), asfloat(v25))); // 00407c
                    v18 = asuint(fsub(asfloat(v19), asfloat(v26))); // 004080
                    s3 = 0x00000000u; // 004084
                    v19 = asuint(fmad(asfloat(v6), asfloat(v23), asfloat(v25))); // 004088
                    v18 = asuint(fmad(asfloat(v18), asfloat(v23), asfloat(v26))); // 004090
                    { float4 t = tex(s_0_540).SampleLevel(samp_4, float2(asfloat(v19), asfloat(v18)), 0.0f); v6 = asuint(t.x); } // 00409c
                    vcc = (0.0f > asfloat(v6)); // 0040ac
                    v6 = asuint(mul_legacy(asfloat(v27), asfloat(v28))); // 0040b0
                    if (vcc) wave_flags[4u + (gi >> 6u)] = 1u; // 0040b4
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync(); // 0040b4 console 64-lane s_bcnt1
    if (b_3d68) {
        scc = (wave_flags[4u + (gi >> 6u)] != 0u); // 0040b4
        if (scc) { // 0040b8
            v27 = asuint(fmul(asfloat(v11), asfloat(v17))); // 0040bc
            v28 = asuint(fmul(asfloat(v11), asfloat(v7))); // 0040c0
            v19 = asuint(fadd(asfloat(v21), asfloat(v22))); // 0040c4
            v21 = asuint(fmul(asfloat(v11), asfloat(v22))); // 0040c8
            v18 = asuint(fmad(asfloat(v27), asfloat(v23), asfloat(v26))); // 0040cc
            v17 = asuint(fmad(asfloat(v28), asfloat(v23), asfloat(v25))); // 0040d4
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v17), asfloat(v18)), 0.0f); v17 = asuint(t.x); } // 0040dc
            v18 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 0040e4
            m0 = true; // 0040ec
            vcc = (0.0f > asfloat(v17)); // 0040f4
            v22 = (0x7fffffffu & v17); // 0040f8
            v7 = select(vcc, 0x3f800000u, 0x00000000u); // 004100
            v29 = asuint(mul_legacy(asfloat(v7), asfloat(v16))); // 004108
            v7 = asuint(fmul(asfloat(v11), asfloat(v24))); // 00410c
            v17 = select(vcc, v12, v29); // 004110
            ex = (0xffffffffu == v15); // 004114
            uint _t335 = asuint(fadd(asfloat(s55), 1.0f)); // 00411c
            uint _t336 = select(vcc, v14, v20); // 004124
            m2 = ex; // 004128
            uint _t337 = asuint(fsub(asfloat(_t335), asfloat(v22))); // 00412c
            uint _t338 = asuint(fsub(asfloat(_t335), asfloat(v18))); // 004130
            uint _t339 = asuint(mul_legacy(asfloat(_t336), asfloat(_t337))); // 004134
            uint _t340 = 0x3f800000u; // 004138
            v24 = select(ex, _t338, v24);
            v29 = select(ex, _t340, v29);
            v30 = select(ex, _t339, v30);
            ex = and(ex, (asfloat(_t338) < asfloat(_t339))); // 00413c
            vcc = and(ex, (asfloat(v22) < asfloat(v18))); // 004140
            uint _t341 = select(vcc, 0x00000000u, 0xbf800000u); // 004144
            uint _t342 = asuint(fmad(asfloat(v17), asfloat(_t341), 1.0f)); // 00414c
            v18 = select(ex, _t341, v18);
            v29 = select(ex, _t342, v29);
            ex = m2; // 004154
            ex = and(m0, !ex); // 004158
            uint _t343 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v18))); // 00415c
            uint _t344 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 004160
            uint _t345 = asuint(fsub(1.0f, asfloat(v17))); // 004164
            uint _t346 = asuint(fsub(asfloat(_t343), asfloat(v22))); // 004168
            vcc = and(ex, (abs(asfloat(_t346)) < asfloat(_t344))); // 00416c
            uint _t347 = select(vcc, _t345, 0x3f800000u); // 004174
            v17 = select(ex, _t345, v17);
            v18 = select(ex, _t346, v18);
            v24 = select(ex, _t344, v24);
            v29 = select(ex, _t347, v29);
            ex = m0; // 004178
            v17 = asuint(fadd(asfloat(v25), asfloat(v28))); // 00417c
            v24 = asuint(fmul(asfloat(v11), asfloat(v28))); // 004180
            v18 = asuint(fadd(asfloat(v26), asfloat(v27))); // 004184
            v22 = asuint(fmul(asfloat(v11), asfloat(v27))); // 004188
            s0 = 0x000001b6u; // 00418c
            s1 = 0x00c00000u; // 004190
            v25 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 004198
            s2 = 0x14000000u; // 0041a0
            v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 0041a4
            s3 = 0x00000000u; // 0041ac
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 0041b0
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 0041b4
            v6 = asuint(mul_legacy(asfloat(v29), asfloat(v6))); // 0041b8
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v25), asfloat(v26)), 0.0f); v25 = asuint(t.x); } // 0041bc
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 0041c8
            m0 = true; // 0041cc
            v28 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 0041d0
            vcc = (0.0f > asfloat(v25)); // 0041dc
            v27 = (0x7fffffffu & v25); // 0041e0
            v26 = select(vcc, 0x3f800000u, 0x00000000u); // 0041e8
            v26 = asuint(mul_legacy(asfloat(v26), asfloat(v16))); // 0041f0
            v26 = select(vcc, v12, v26); // 0041f4
            ex = (0xffffffffu == v15); // 0041f8
            uint _t348 = asuint(fadd(asfloat(s55), 1.0f)); // 004200
            uint _t349 = select(vcc, v14, v20); // 004208
            m2 = ex; // 00420c
            uint _t350 = asuint(fsub(asfloat(_t348), asfloat(v27))); // 004210
            uint _t351 = asuint(fsub(asfloat(_t348), asfloat(v28))); // 004214
            uint _t352 = 0x3f800000u; // 004218
            uint _t353 = asuint(mul_legacy(asfloat(_t349), asfloat(_t350))); // 00421c
            v25 = select(ex, _t352, v25);
            v29 = select(ex, _t353, v29);
            v30 = select(ex, _t350, v30);
            v31 = select(ex, _t351, v31);
            ex = and(ex, (asfloat(_t351) < asfloat(_t353))); // 004220
            vcc = and(ex, (asfloat(v27) < asfloat(v28))); // 004224
            uint _t354 = select(vcc, 0x00000000u, 0xbf800000u); // 004228
            uint _t355 = asuint(fmad(asfloat(v26), asfloat(_t354), 1.0f)); // 004230
            v25 = select(ex, _t355, v25);
            ex = m2; // 004238
            ex = and(m0, !ex); // 00423c
            uint _t356 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v28))); // 004240
            uint _t357 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 004244
            uint _t358 = asuint(fsub(1.0f, asfloat(v26))); // 004248
            uint _t359 = asuint(fsub(asfloat(_t356), asfloat(v27))); // 00424c
            vcc = and(ex, (abs(asfloat(_t359)) < asfloat(_t357))); // 004250
            uint _t360 = select(vcc, _t358, 0x3f800000u); // 004258
            v25 = select(ex, _t360, v25);
            v26 = select(ex, _t358, v26);
            v27 = select(ex, _t359, v27);
            v28 = select(ex, _t356, v28);
            ex = m0; // 00425c
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 004260
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 004264
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 004268
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 00426c
            s0 = 0x000001b6u; // 004270
            s1 = 0x00c00000u; // 004274
            s2 = 0x14000000u; // 00427c
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 004280
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 004288
            s3 = 0x00000000u; // 004290
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 004294
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 004298
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 00429c
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 0042a0
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 0042ac
            m0 = true; // 0042b0
            v28 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 0042b4
            vcc = (0.0f > asfloat(v26)); // 0042c0
            v27 = select(vcc, 0x3f800000u, 0x00000000u); // 0042c4
            v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 0042cc
            v27 = (0x7fffffffu & v26); // 0042d0
            v26 = select(vcc, v12, v29); // 0042d8
            ex = (0xffffffffu == v15); // 0042dc
            uint _t361 = asuint(fadd(asfloat(s55), 1.0f)); // 0042e4
            uint _t362 = select(vcc, v14, v20); // 0042ec
            m2 = ex; // 0042f0
            uint _t363 = asuint(fsub(asfloat(_t361), asfloat(v27))); // 0042f4
            uint _t364 = asuint(fsub(asfloat(_t361), asfloat(v28))); // 0042f8
            uint _t365 = 0x3f800000u; // 0042fc
            uint _t366 = asuint(mul_legacy(asfloat(_t362), asfloat(_t363))); // 004300
            v25 = select(ex, _t365, v25);
            v29 = select(ex, _t366, v29);
            v30 = select(ex, _t363, v30);
            v31 = select(ex, _t364, v31);
            ex = and(ex, (asfloat(_t364) < asfloat(_t366))); // 004304
            vcc = and(ex, (asfloat(v27) < asfloat(v28))); // 004308
            uint _t367 = select(vcc, 0x00000000u, 0xbf800000u); // 00430c
            uint _t368 = asuint(fmad(asfloat(v26), asfloat(_t367), 1.0f)); // 004314
            v25 = select(ex, _t368, v25);
            ex = m2; // 00431c
            ex = and(m0, !ex); // 004320
            uint _t369 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v28))); // 004324
            uint _t370 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 004328
            uint _t371 = asuint(fsub(1.0f, asfloat(v26))); // 00432c
            uint _t372 = asuint(fsub(asfloat(_t369), asfloat(v27))); // 004330
            vcc = and(ex, (abs(asfloat(_t372)) < asfloat(_t370))); // 004334
            uint _t373 = select(vcc, _t371, 0x3f800000u); // 00433c
            v25 = select(ex, _t373, v25);
            v26 = select(ex, _t371, v26);
            v27 = select(ex, _t372, v27);
            v28 = select(ex, _t369, v28);
            ex = m0; // 004340
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 004344
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 004348
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 00434c
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 004350
            s0 = 0x000001b6u; // 004354
            s1 = 0x00c00000u; // 004358
            s2 = 0x14000000u; // 004360
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 004364
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 00436c
            s3 = 0x00000000u; // 004374
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 004378
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 00437c
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 004380
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v27 = asuint(t.x); } // 004384
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 004390
            m0 = true; // 004394
            vcc = (0.0f > asfloat(v27)); // 00439c
            v28 = (0x7fffffffu & v27); // 0043a0
            v26 = select(vcc, 0x3f800000u, 0x00000000u); // 0043a8
            v29 = asuint(mul_legacy(asfloat(v26), asfloat(v16))); // 0043b0
            v26 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 0043b4
            v27 = select(vcc, v12, v29); // 0043bc
            ex = (0xffffffffu == v15); // 0043c0
            uint _t374 = asuint(fadd(asfloat(s55), 1.0f)); // 0043c8
            uint _t375 = select(vcc, v14, v20); // 0043d0
            m2 = ex; // 0043d4
            uint _t376 = asuint(fsub(asfloat(_t374), asfloat(v28))); // 0043d8
            uint _t377 = asuint(fsub(asfloat(_t374), asfloat(v26))); // 0043dc
            uint _t378 = 0x3f800000u; // 0043e0
            uint _t379 = asuint(mul_legacy(asfloat(_t375), asfloat(_t376))); // 0043e4
            v25 = select(ex, _t378, v25);
            v29 = select(ex, _t379, v29);
            v30 = select(ex, _t376, v30);
            v31 = select(ex, _t377, v31);
            ex = and(ex, (asfloat(_t377) < asfloat(_t379))); // 0043e8
            vcc = and(ex, (asfloat(v28) < asfloat(v26))); // 0043ec
            uint _t380 = select(vcc, 0x00000000u, 0xbf800000u); // 0043f0
            uint _t381 = asuint(fmad(asfloat(v27), asfloat(_t380), 1.0f)); // 0043f8
            v25 = select(ex, _t381, v25);
            ex = m2; // 004400
            ex = and(m0, !ex); // 004404
            uint _t382 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v26))); // 004408
            uint _t383 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 00440c
            uint _t384 = asuint(fsub(1.0f, asfloat(v27))); // 004410
            uint _t385 = asuint(fsub(asfloat(_t382), asfloat(v28))); // 004414
            vcc = and(ex, (abs(asfloat(_t385)) < asfloat(_t383))); // 004418
            uint _t386 = select(vcc, _t384, 0x3f800000u); // 004420
            v25 = select(ex, _t386, v25);
            v26 = select(ex, _t385, v26);
            v27 = select(ex, _t384, v27);
            ex = m0; // 004424
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 004428
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 00442c
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 004430
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 004434
            s0 = 0x000001b6u; // 004438
            s1 = 0x00c00000u; // 00443c
            s2 = 0x14000000u; // 004444
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 004448
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 004450
            s3 = 0x00000000u; // 004458
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 00445c
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 004460
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 004464
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 004468
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 004474
            m0 = true; // 004478
            v28 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 00447c
            vcc = (0.0f > asfloat(v26)); // 004488
            v27 = select(vcc, 0x3f800000u, 0x00000000u); // 00448c
            v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 004494
            v27 = (0x7fffffffu & v26); // 004498
            v26 = select(vcc, v12, v29); // 0044a0
            ex = (0xffffffffu == v15); // 0044a4
            uint _t387 = asuint(fadd(asfloat(s55), 1.0f)); // 0044ac
            uint _t388 = select(vcc, v14, v20); // 0044b4
            m2 = ex; // 0044b8
            uint _t389 = asuint(fsub(asfloat(_t387), asfloat(v27))); // 0044bc
            uint _t390 = asuint(fsub(asfloat(_t387), asfloat(v28))); // 0044c0
            uint _t391 = 0x3f800000u; // 0044c4
            uint _t392 = asuint(mul_legacy(asfloat(_t388), asfloat(_t389))); // 0044c8
            v25 = select(ex, _t391, v25);
            v29 = select(ex, _t392, v29);
            v30 = select(ex, _t389, v30);
            v31 = select(ex, _t390, v31);
            ex = and(ex, (asfloat(_t390) < asfloat(_t392))); // 0044cc
            vcc = and(ex, (asfloat(v27) < asfloat(v28))); // 0044d0
            uint _t393 = select(vcc, 0x00000000u, 0xbf800000u); // 0044d4
            uint _t394 = asuint(fmad(asfloat(v26), asfloat(_t393), 1.0f)); // 0044dc
            v25 = select(ex, _t394, v25);
            ex = m2; // 0044e4
            ex = and(m0, !ex); // 0044e8
            uint _t395 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v28))); // 0044ec
            uint _t396 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 0044f0
            uint _t397 = asuint(fsub(1.0f, asfloat(v26))); // 0044f4
            uint _t398 = asuint(fsub(asfloat(_t395), asfloat(v27))); // 0044f8
            vcc = and(ex, (abs(asfloat(_t398)) < asfloat(_t396))); // 0044fc
            uint _t399 = select(vcc, _t397, 0x3f800000u); // 004504
            v25 = select(ex, _t399, v25);
            v26 = select(ex, _t397, v26);
            v27 = select(ex, _t398, v27);
            v28 = select(ex, _t395, v28);
            ex = m0; // 004508
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 00450c
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 004510
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 004514
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 004518
            s0 = 0x000001b6u; // 00451c
            s1 = 0x00c00000u; // 004520
            s2 = 0x14000000u; // 004528
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 00452c
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 004534
            s3 = 0x00000000u; // 00453c
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 004540
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 004544
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 004548
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 00454c
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 004558
            m0 = true; // 00455c
            vcc = (0.0f > asfloat(v26)); // 004564
            v28 = (0x7fffffffu & v26); // 004568
            v27 = select(vcc, 0x3f800000u, 0x00000000u); // 004570
            v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 004578
            v27 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 00457c
            v25 = select(vcc, v12, v29); // 004584
            ex = (0xffffffffu == v15); // 004588
            uint _t400 = asuint(fadd(asfloat(s55), 1.0f)); // 004590
            uint _t401 = select(vcc, v14, v20); // 004598
            m2 = ex; // 00459c
            uint _t402 = asuint(fsub(asfloat(_t400), asfloat(v28))); // 0045a0
            uint _t403 = asuint(fsub(asfloat(_t400), asfloat(v27))); // 0045a4
            uint _t404 = 0x3f800000u; // 0045a8
            uint _t405 = asuint(mul_legacy(asfloat(_t401), asfloat(_t402))); // 0045ac
            v26 = select(ex, _t404, v26);
            v29 = select(ex, _t405, v29);
            v30 = select(ex, _t402, v30);
            v31 = select(ex, _t403, v31);
            ex = and(ex, (asfloat(_t403) < asfloat(_t405))); // 0045b0
            vcc = and(ex, (asfloat(v28) < asfloat(v27))); // 0045b4
            uint _t406 = select(vcc, 0x00000000u, 0xbf800000u); // 0045b8
            uint _t407 = asuint(fmad(asfloat(v25), asfloat(_t406), 1.0f)); // 0045c0
            v26 = select(ex, _t407, v26);
            ex = m2; // 0045c8
            ex = and(m0, !ex); // 0045cc
            uint _t408 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v27))); // 0045d0
            uint _t409 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 0045d4
            uint _t410 = asuint(fsub(1.0f, asfloat(v25))); // 0045d8
            uint _t411 = asuint(fsub(asfloat(_t408), asfloat(v28))); // 0045dc
            vcc = and(ex, (abs(asfloat(_t411)) < asfloat(_t409))); // 0045e0
            uint _t412 = select(vcc, _t410, 0x3f800000u); // 0045e8
            v25 = select(ex, _t410, v25);
            v26 = select(ex, _t412, v26);
            v27 = select(ex, _t411, v27);
            ex = m0; // 0045ec
            v25 = asuint(fadd(asfloat(v17), asfloat(v24))); // 0045f0
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 0045f4
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 0045f8
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 0045fc
            s0 = 0x000001b6u; // 004600
            s1 = 0x00c00000u; // 004604
            s2 = 0x14000000u; // 00460c
            v17 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v25))); // 004610
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 004618
            s3 = 0x00000000u; // 004620
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 004624
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 004628
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v17), asfloat(v27)), 0.0f); v28 = asuint(t.x); } // 00462c
            m0 = true; // 00463c
            v27 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 004640
            vcc = (0.0f > asfloat(v28)); // 00464c
            v28 = (0x7fffffffu & v28); // 004650
            v17 = select(vcc, 0x3f800000u, 0x00000000u); // 004658
            v29 = asuint(mul_legacy(asfloat(v17), asfloat(v16))); // 004660
            v17 = asuint(mul_legacy(asfloat(v26), asfloat(v6))); // 004664
            v6 = asuint(fmul(asfloat(v11), asfloat(v7))); // 004668
            v26 = select(vcc, v12, v29); // 00466c
            ex = (0xffffffffu == v15); // 004670
            uint _t413 = asuint(fadd(asfloat(s55), 1.0f)); // 004678
            uint _t414 = select(vcc, v14, v20); // 004680
            m2 = ex; // 004684
            uint _t415 = asuint(fsub(asfloat(_t413), asfloat(v28))); // 004688
            uint _t416 = asuint(fsub(asfloat(_t413), asfloat(v27))); // 00468c
            uint _t417 = 0x3f800000u; // 004690
            uint _t418 = asuint(mul_legacy(asfloat(_t414), asfloat(_t415))); // 004694
            v7 = select(ex, _t417, v7);
            v29 = select(ex, _t418, v29);
            v30 = select(ex, _t415, v30);
            v31 = select(ex, _t416, v31);
            ex = and(ex, (asfloat(_t416) < asfloat(_t418))); // 004698
            vcc = and(ex, (asfloat(v28) < asfloat(v27))); // 00469c
            uint _t419 = select(vcc, 0x00000000u, 0xbf800000u); // 0046a0
            uint _t420 = asuint(fmad(asfloat(v26), asfloat(_t419), 1.0f)); // 0046a8
            v7 = select(ex, _t420, v7);
            ex = m2; // 0046b0
            ex = and(m0, !ex); // 0046b4
            uint _t421 = asuint(fmad(asfloat(v6), asfloat(v13), asfloat(v27))); // 0046b8
            uint _t422 = asuint(mul_legacy(asfloat(v6), asfloat(v13))); // 0046bc
            uint _t423 = asuint(fsub(1.0f, asfloat(v26))); // 0046c0
            uint _t424 = asuint(fsub(asfloat(_t421), asfloat(v28))); // 0046c4
            vcc = and(ex, (abs(asfloat(_t424)) < asfloat(_t422))); // 0046c8
            uint _t425 = select(vcc, _t423, 0x3f800000u); // 0046d0
            v7 = select(ex, _t425, v7);
            v26 = select(ex, _t423, v26);
            v27 = select(ex, _t424, v27);
            ex = m0; // 0046d4
            v25 = asuint(fadd(asfloat(v25), asfloat(v24))); // 0046d8
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 0046dc
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 0046e0
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 0046e4
            s0 = 0x000001b6u; // 0046e8
            s1 = 0x00c00000u; // 0046ec
            s2 = 0x14000000u; // 0046f4
            v25 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v25))); // 0046f8
            v18 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 0046fc
            s3 = 0x00000000u; // 004700
            v7 = asuint(mul_legacy(asfloat(v7), asfloat(v17))); // 004704
            { float4 t = heap_tex(heap0).SampleLevel(samp_4, float2(asfloat(v25), asfloat(v18)), 0.0f); v22 = asuint(t.x); } // 004708
            v18 = asuint(fadd(asfloat(v19), asfloat(v21))); // 004714
            v19 = asuint(fmul(asfloat(v11), asfloat(v21))); // 004718
            m0 = true; // 00471c
            v18 = asuint(fmad(asfloat(v19), asfloat(v23), asfloat(v18))); // 004720
            vcc = (0.0f > asfloat(v22)); // 004728
            v24 = select(vcc, 0x3f800000u, 0x00000000u); // 00472c
            v21 = asuint(mul_legacy(asfloat(v24), asfloat(v16))); // 004734
            v16 = (0x7fffffffu & v22); // 004738
            v12 = select(vcc, v12, v21); // 004740
            ex = (0xffffffffu == v15); // 004744
            uint _t426 = asuint(fadd(asfloat(s55), 1.0f)); // 00474c
            uint _t427 = select(vcc, v14, v20); // 004754
            uint _t428 = 0x3f800000u; // 004758
            m2 = ex; // 00475c
            uint _t429 = asuint(fsub(asfloat(_t426), asfloat(v16))); // 004760
            uint _t430 = asuint(fsub(asfloat(_t426), asfloat(v18))); // 004764
            uint _t431 = asuint(mul_legacy(asfloat(_t427), asfloat(_t429))); // 004768
            v6 = select(ex, _t428, v6);
            v11 = select(ex, _t431, v11);
            v13 = select(ex, _t429, v13);
            v14 = select(ex, _t430, v14);
            v15 = select(ex, _t426, v15);
            ex = and(ex, (asfloat(_t430) < asfloat(_t431))); // 00476c
            vcc = and(ex, (asfloat(v16) < asfloat(v18))); // 004770
            uint _t432 = select(vcc, 0x00000000u, 0xbf800000u); // 004774
            uint _t433 = asuint(fmad(asfloat(v12), asfloat(_t432), 1.0f)); // 00477c
            v6 = select(ex, _t433, v6);
            ex = m2; // 004784
            ex = and(m0, !ex); // 004788
            uint _t434 = asuint(fmul(asfloat(v11), asfloat(v6))); // 00478c
            uint _t435 = asuint(fsub(1.0f, asfloat(v12))); // 004790
            uint _t436 = asuint(fmad(asfloat(_t434), asfloat(v13), asfloat(v18))); // 004794
            uint _t437 = asuint(mul_legacy(asfloat(_t434), asfloat(v13))); // 004798
            uint _t438 = asuint(fsub(asfloat(_t436), asfloat(v16))); // 00479c
            vcc = and(ex, (abs(asfloat(_t438)) < asfloat(_t437))); // 0047a0
            uint _t439 = select(vcc, _t435, 0x3f800000u); // 0047a8
            v6 = select(ex, _t439, v6);
            v11 = select(ex, _t438, v11);
            v12 = select(ex, _t435, v12);
            v18 = select(ex, _t436, v18);
            ex = m0; // 0047ac
            v6 = asuint(mul_legacy(asfloat(v6), asfloat(v7))); // 0047b0
        }
    }
    if (b_2bec) {
        ex = m24; // 0047b4
        v7 = asuint(fadd(-1.0f, asfloat(v6))); // 0047b8
        v2 = asuint(saturate(mul_legacy(asfloat(v10), asfloat(v2)))); // 0047bc
        v7 = asuint(fmad(asfloat(v7), asfloat(v9), 1.0f)); // 0047c4
        v9 = asuint(fsub(asfloat(v6), asfloat(v7))); // 0047cc
        v7 = asuint(saturate(fmad(asfloat(v9), asfloat(v2), asfloat(v7)))); // 0047d0
        v8 = asuint(mul_legacy(asfloat(v7), asfloat(v8))); // 0047d8
    }
    if (b_104c) {
        ex = m28; // 0047dc
        v2 = asuint(fsub(1.0f, asfloat(v8))); // 0047e8
        v6 = asuint(fsub(1.0f, asfloat(v3))); // 0047ec
        v7 = asuint(fsub(1.0f, asfloat(v4))); // 0047f0
        v11 = asuint(fsub(1.0f, asfloat(v5))); // 0047f4
        { uint2 w = cbv_off(cb_1_120, 0x00000058u); s0 = view_dword(w, 0u); } // 0047fc
        v8 = asuint(fmad(asfloat(s0), asfloat(v2), asfloat(v8))); // 004808
        v3 = asuint(fmad(asfloat(s0), asfloat(v6), asfloat(v3))); // 00480c
        v4 = asuint(fmad(asfloat(s0), asfloat(v7), asfloat(v4))); // 004810
        v5 = asuint(fmad(asfloat(s0), asfloat(v11), asfloat(v5))); // 004814
    }
    if (b_0ffc) {
        ex = m74; // 004818
    }
    if (b_0fe0) {
        ex = and(m70, !ex); // 00481c
        b_4820 = ex; // 004820
        if (b_4820) {
            v4 = (v16 >> (0x00000006u & 31u)); // 004830
            vcc = (0.0f == asfloat(v35)); // 004834
            v8 = 0x3f800000u; // 004838
            v4 = (0x00000001u & v4); // 00483c
            { float4 t = tex(s_0_4a0).Load(int3(int(v20), int(v21), 0)); v3 = asuint(t.x); } // 004844
            { uint2 w = raw_const(s_1_80, sh_1_80, 0x00000008u); s8 = view_dword(w, 0u); } // 004858
            { uint2 w = cbv_off(cb_1_120, 0x00000118u); s20 = view_dword(w, 0u); } // 004864
            { uint2 w = cbv_off(cb_1_120, 0x00000030u); uint4 q0 = view_dword4(w, 0u); s48=q0.x; s49=q0.y; s50=q0.z; s51=q0.w; } // 00486c
            m0 = (0x00000001u == v4); // 004878
            vcc = and(vcc, m0); // 004880
            s0 = s20 >> (0x00000001u & 31u); scc = (s0 != 0u); // 004888
            s0 = 0x00000001u & s0; scc = (s0 != 0u); // 00488c
            scc = (s0 == 0x00000001u); // 004890
            m60 = select(scc, true, false); // 004894
            v3 = asuint(fsub(asfloat(v33), asfloat(v3))); // 00489c
            v3 = asuint(rcp_(asfloat(v3))); // 0048a0
            v3 = asuint(mul_legacy(asfloat(s8), asfloat(v3))); // 0048a4
            v33 = select(vcc, v3, v2); // 0048a8
            vcc = !m72; // 0048ac
            v3 = asuint(fadd(asfloat(0xc2960000u), asfloat(v33))); // 0048b0
            v40 = asuint(fmad(asfloat(v33), asfloat(v26), asfloat(s48))); // 0048b8
            v41 = asuint(fmad(asfloat(v33), asfloat(v24), asfloat(s49))); // 0048c0
            v42 = asuint(fmad(asfloat(v33), asfloat(v25), asfloat(s50))); // 0048c8
            v3 = asuint(saturate(mul_legacy(asfloat(0x3dcccccdu), asfloat(v3)))); // 0048d0
            v35 = select(m60, v3, 0x3f800000u); // 0048dc
            if (vcc) { // 0048e4
                v3 = 0x00000000u; // 0048f8
                v39 = 0x3f800000u; // 0048fc
                { uint2 w = raw_const(s_0_120, sh_0_120, 0x00000244u); uint2 q0 = view_dword2(w, 0u); s16=q0.x; s17=q0.y; } // 004904
                { uint2 w = cbv_off(cb_1_e0, 0x00000210u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; uint4 q4 = view_dword4(w, 4u); s12=q4.x; s13=q4.y; s14=q4.z; s15=q4.w; } // 00490c
                { uint2 w = cbv_off(cb_1_e0, 0x00000230u); uint4 q0 = view_dword4(w, 0u); s0=q0.x; s1=q0.y; s2=q0.z; s3=q0.w; } // 004914
                v4 = asuint(mul_legacy(asfloat(s8), asfloat(v40))); // 004920
                v5 = asuint(mul_legacy(asfloat(s12), asfloat(v40))); // 004924
                v8 = asuint(mul_legacy(asfloat(s0), asfloat(v40))); // 004928
                v4 = asuint(fmad(asfloat(s9), asfloat(v41), asfloat(v4))); // 00492c
                v5 = asuint(fmad(asfloat(s13), asfloat(v41), asfloat(v5))); // 004930
                v8 = asuint(fmad(asfloat(s1), asfloat(v41), asfloat(v8))); // 004934
                v4 = asuint(fmad(asfloat(s10), asfloat(v42), asfloat(v4))); // 004938
                v5 = asuint(fmad(asfloat(s14), asfloat(v42), asfloat(v5))); // 00493c
                v8 = asuint(fmad(asfloat(s2), asfloat(v42), asfloat(v8))); // 004940
                v37 = asuint(fadd(asfloat(s11), asfloat(v4))); // 004944
                v38 = asuint(fadd(asfloat(s15), asfloat(v5))); // 004948
                v8 = asuint(fadd(asfloat(s3), asfloat(v8))); // 00494c
                v4 = asuint(fmad(asfloat(v37), 2.0f, -1.0f)); // 004950
                v5 = asuint(fmad(asfloat(v38), 2.0f, -1.0f)); // 004958
                m0 = (abs(asfloat(v4)) <= 1.0f); // 004964
                m2 = (abs(asfloat(v5)) <= 1.0f); // 00496c
                v43 = (0x7fffffffu & v4); // 004974
                v44 = (0x7fffffffu & v5); // 00497c
                v4 = v3; // 004984
                v5 = v3; // 004988
                m0 = and(m0, m2); // 00498c
                m18 = true; ex = m0; // 004990
                if (ex) { // 004994
                    v3 = 0x3f800000u; // 0049a0
                    s0 = 0x00000092u; // 0049a4
                    s1 = 0x00c00000u; // 0049a8
                    s2 = 0x14500000u; // 0049b0
                    s3 = 0x00000000u; // 0049b8
                    { float4 t = tex(s_0_4e0).SampleLevel(samp_1, float2(asfloat(v37), asfloat(v38)), asfloat(v3)); v3 = asuint(t.x); v4 = asuint(t.y); v5 = asuint(t.z); } // 0049c0
                    v37 = asuint(vmax(asfloat(v43), asfloat(v44))); // 0049cc
                    v37 = asuint(fadd(asfloat(0xbf666666u), asfloat(v37))); // 0049d0
                    v39 = asuint(saturate(mul_legacy(asfloat(0x41200000u), asfloat(v37)))); // 0049d8
                }
                ex = m18; // 0049e4
                v3 = asuint(fmad(asfloat(v4), asfloat(v8), fneg(asfloat(v3)))); // 0049ec
                v3 = asuint(vmax(0.0f, asfloat(v3))); // 0049f4
                v3 = asuint(vmin(asfloat(v5), asfloat(v3))); // 0049f8
                v3 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v3))); // 0049fc
                v3 = asuint(exp2_(asfloat(v3))); // 004a04
                v8 = asuint(saturate(fadd(asfloat(v3), asfloat(s17)))); // 004a08
                v5 = asuint(fsub(asfloat(s16), asfloat(v8))); // 004a10
                v8 = asuint(fmad(asfloat(v5), asfloat(v39), asfloat(v8))); // 004a14
            }
            s69 = s20 & 0x00000002u; scc = (s69 != 0u); // 004a18
            v39 = uint(int(asfloat(v28))); // 004a2c
            v38 = uint(int(asfloat(v23))); // 004a30
            v44 = 0x00000000u; // 004a34
            m0 = (0.0f < asfloat(v36)); // 004a40
            v5 = (0x0000003fu & v39); // 004a48
            v3 = (0x0000003fu & v38); // 004a4c
            vcc = (0x00000000u == v22); // 004a50
            v28 = asuint(mul_legacy(asfloat(v33), asfloat(v29))); // 004a54
            v43 = asuint(mul_legacy(asfloat(v33), asfloat(v30))); // 004a58
            v29 = asuint(mul_legacy(asfloat(v33), asfloat(v32))); // 004a5c
            { uint2 w = raw_const(s_0_140, sh_0_140, 0x000005f0u); s50 = view_dword(w, 0u); } // 004a64
            { float4 t = tex_array(s_0_5e0).Load(int4(int(v3), int(v5), int(v44), 0)); v3 = asuint(t.x); } // 004a6c
            s2 = s50 & 0x0000003fu; scc = (s2 != 0u); // 004a7c
            v4 = asuint(float(s2 & 0xffu)); // 004a80
            { uint2 w = cbv_off(cb_1_e0, 0x00000088u); uint2 q0 = view_dword2(w, 0u); s48=q0.x; s49=q0.y; } // 004a84
            { uint2 w = cbv_off(cb_1_e0, 0x000001c4u); s2 = view_dword(w, 0u); } // 004a8c
            scc = (s2 != 0x00000000u); // 004a98
            m72 = select(scc, true, false); // 004a9c
            scc = (s48 != 0x00000000u); // 004aa0
            m62 = select(scc, true, false); // 004aa4
            m2 = and(vcc, m0); // 004aa8
            v3 = asuint(fmad(asfloat(0x3f1e377au), asfloat(v4), asfloat(v3))); // 004ab0
            v4 = v44; // 004ab8
            v23 = asuint(fract_(asfloat(v3))); // 004abc
            v5 = asuint(trunc_(asfloat(v23))); // 004ac0
            v3 = asuint(fsub(asfloat(v23), asfloat(v5))); // 004ac4
            v36 = asuint(sin_turns(asfloat(v3))); // 004ac8
            v37 = asuint(cos_turns(asfloat(v3))); // 004acc
            ex = m2; m2 = true; // 004ad0
            if (ex) { // 004ad4
                { uint2 w = raw_at(s_0_260, sh_0_260, (v31 * 48u + 12u)); v3 = view_dword(w, 0u); } // 004aec
                v3 = (v3 >> (0x00000010u & 31u)); // 004af8
                { uint2 w = raw_at(s_0_60, sh_0_60, (v3 * 32u + 24u)); v3 = view_dword(w, 0u); } // 004afc
                v5 = (0x00300000u & v3); // 004b08
                v4 = bfe_u32(v3, 0x00000014u, 0x00000001u); // 004b10
                vcc = (0x00200000u == v5); // 004b18
                v44 = select(vcc, 0x00000001u, 0x00000000u); // 004b20
            }
            ex = m2; // 004b28
            v3 = 0x3f800000u; // 004b34
            m2 = (0x00000000u != v4); // 004b38
            v4 = v3; // 004b40
            v5 = v3; // 004b44
            { uint2 w = cbv_off(cb_1_e0, 0x0000003cu); s8 = view_dword(w, 0u); } // 004b4c
            scc = (s8 != 0x00000000u); // 004b58
            b_4b5c = scc; // 004b5c
            if (b_4b5c) {
                v5 = asuint(mul_legacy(asfloat(v10), asfloat(v24))); // 004b68
                v4 = asuint(mul_legacy(asfloat(s88), 0.5f)); // 004b6c
                vcc = (0x00000006u != v27); // 004b74
                m14 = (0x00000000u != v44); // 004b78
                v3 = asuint(fmad(asfloat(v11), fneg(asfloat(v26)), fneg(asfloat(v5)))); // 004b80
                v5 = asuint(mul_legacy(asfloat(s88), -0.5f)); // 004b88
                v3 = asuint(fmad(fneg(asfloat(v9)), asfloat(v25), asfloat(v3))); // 004b90
                v3 = asuint(mul_legacy(asfloat(v3), asfloat(v34))); // 004b98
                { uint2 w = cbv_off(cb_1_e0, 0x00000060u); uint4 q0 = view_dword4(w, 0u); s56=q0.x; s57=q0.y; s58=q0.z; s59=q0.w; } // 004ba0
                { uint2 w = cbv_off(cb_1_e0, 0x00000090u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; uint4 q8 = view_dword4(w, 8u); s24=q8.x; s25=q8.y; s26=q8.z; s27=q8.w; uint4 q12 = view_dword4(w, 12u); s28=q12.x; s29=q12.y; s30=q12.z; s31=q12.w; } // 004ba8
                { uint2 w = cbv_off(cb_1_e0, 0x00000150u); uint4 q0 = view_dword4(w, 0u); s52=q0.x; s53=q0.y; s54=q0.z; s55=q0.w; } // 004bb0
                { uint2 w = cbv_off(cb_1_e0, 0x000000d0u); uint4 q0 = view_dword4(w, 0u); s32=q0.x; s33=q0.y; s34=q0.z; s35=q0.w; uint4 q4 = view_dword4(w, 4u); s36=q4.x; s37=q4.y; s38=q4.z; s39=q4.w; uint4 q8 = view_dword4(w, 8u); s40=q8.x; s41=q8.y; s42=q8.z; s43=q8.w; uint4 q12 = view_dword4(w, 12u); s44=q12.x; s45=q12.y; s46=q12.z; s47=q12.w; } // 004bb8
                v5 = asuint(med3_f32(asfloat(v3), asfloat(v5), asfloat(v4))); // 004bc0
                v4 = asuint(fmul(vmin(abs(asfloat(v34)), asfloat(v4)), 0.5f)); // 004bc8
                v3 = asuint(fmad(fneg(asfloat(s67)), asfloat(v23), 0.5f)); // 004bd0
                v31 = select(vcc, v4, 0x00000000u); // 004bd8
                vcc = m72; // 004bdc
                v31 = asuint(fmad(asfloat(0x3fc00000u), abs(asfloat(v5)), asfloat(v31))); // 004be0
                v30 = s56; // 004bf0
                v25 = asuint(fmad(asfloat(s56), fneg(asfloat(s54)), asfloat(v3))); // 004bf4
                v26 = asuint(fmad(asfloat(s57), fneg(asfloat(s54)), asfloat(v3))); // 004bfc
                v5 = asuint(fmad(asfloat(s58), fneg(asfloat(s54)), asfloat(v3))); // 004c04
                v3 = asuint(fmad(asfloat(s16), asfloat(v28), asfloat(s32))); // 004c0c
                v4 = asuint(fmad(asfloat(s17), asfloat(v43), asfloat(s33))); // 004c14
                v32 = asuint(fmad(asfloat(s18), asfloat(v29), asfloat(s34))); // 004c1c
                v55 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(s55))); // 004c24
                v24 = asuint(vmax(abs(asfloat(v3)), abs(asfloat(v4)))); // 004c30
                if (vcc) { // 004c38
                    v27 = asuint(fadd(-0.5f, asfloat(v32))); // 004c3c
                    v27 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v27)))); // 004c40
                    v27 = asuint(vmax(0.0f, asfloat(v27))); // 004c4c
                    v27 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v27))); // 004c50
                    v24 = asuint(vmax(asfloat(v27), asfloat(v24))); // 004c58
                }
                v27 = 0x00000008u; // 004c5c
                m12 = true; // 004c60
                ex = (asfloat(v24) < asfloat(v25)); // 004c64
                if (ex) { // 004c68
                    v25 = 0xffffffffu; // 004c74
                    { uint2 w = raw_const(s_0_140, sh_0_140, 0x0000052cu); s8 = view_dword(w, 0u); } // 004c7c
                    scc = (s8 != 0x3f800000u); // 004c88
                    if (scc) { // 004c8c
                        v25 = uint(asfloat(s68)); // 004c90
                        v25 = (v25 * v39); // 004c9c
                        v25 = (v25 + v38); // 004ca4
                        v27 = (v25 >> (0x00000005u & 31u)); // 004ca8
                        v25 = (0x00000001u << (v25 & 31u)); // 004cac
                        { uint2 w = raw_at(s_0_220, sh_0_220, (v27 * 4u)); v27 = view_dword(w, 0u); } // 004cb8
                        v25 = (v25 & v27); // 004cc4
                        vcc = (0x00000000u != v25); // 004cc8
                        v25 = select(vcc, 0xffffffffu, 0x00000000u); // 004ccc
                    }
                    vcc = (0xffffffffu == v25); // 004cd4
                    v27 = select(vcc, 0x00000009u, 0x00000008u); // 004cd8
                }
                ex = m12; // 004ce0
                v46 = asuint(fmad(asfloat(s20), asfloat(v28), asfloat(s36))); // 004ce4
                v47 = asuint(fmad(asfloat(s21), asfloat(v43), asfloat(s37))); // 004cec
                v34 = asuint(fmad(asfloat(s22), asfloat(v29), asfloat(s38))); // 004cf4
                vcc = m72; // 004cfc
                v25 = asuint(vmax(abs(asfloat(v46)), abs(asfloat(v47)))); // 004d00
                if (vcc) { // 004d08
                    v44 = asuint(fadd(-0.5f, asfloat(v34))); // 004d0c
                    v44 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v44)))); // 004d10
                    v44 = asuint(vmax(0.0f, asfloat(v44))); // 004d1c
                    v44 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v44))); // 004d20
                    v25 = asuint(vmax(asfloat(v44), asfloat(v25))); // 004d28
                }
                v49 = asuint(fmad(asfloat(s25), asfloat(v43), asfloat(s41))); // 004d2c
                v48 = asuint(fmad(asfloat(s24), asfloat(v28), asfloat(s40))); // 004d34
                vcc = (asfloat(v25) < asfloat(v26)); // 004d3c
                v44 = (0x00000002u | v27); // 004d40
                v26 = asuint(vmax(abs(asfloat(v48)), abs(asfloat(v49)))); // 004d44
                v51 = select(vcc, v44, v27); // 004d4c
                v44 = asuint(fmad(asfloat(s26), asfloat(v29), asfloat(s42))); // 004d50
                vcc = m72; // 004d58
                if (vcc) { // 004d5c
                    v27 = asuint(fadd(-0.5f, asfloat(v44))); // 004d60
                    v27 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v27)))); // 004d64
                    v27 = asuint(vmax(0.0f, asfloat(v27))); // 004d70
                    v27 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v27))); // 004d74
                    v26 = asuint(vmax(asfloat(v27), asfloat(v26))); // 004d7c
                }
                v45 = s46; // 004d80
                v50 = asuint(fmad(asfloat(s29), asfloat(v43), asfloat(s45))); // 004d84
                v28 = asuint(fmad(asfloat(s28), asfloat(v28), asfloat(s44))); // 004d8c
                v43 = (0x00000004u | v51); // 004d94
                vcc = (asfloat(v26) < asfloat(v5)); // 004d98
                v45 = asuint(fmad(asfloat(s30), asfloat(v29), asfloat(v45))); // 004d9c
                v27 = asuint(vmax(abs(asfloat(v28)), abs(asfloat(v50)))); // 004da0
                v5 = select(vcc, v43, v51); // 004da8
                vcc = m72; // 004dac
                if (vcc) { // 004db0
                    v29 = asuint(fadd(-0.5f, asfloat(v45))); // 004db4
                    v29 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v29)))); // 004db8
                    v29 = asuint(vmax(0.0f, asfloat(v29))); // 004dc4
                    v29 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v29))); // 004dc8
                    v27 = asuint(vmax(asfloat(v29), asfloat(v27))); // 004dd0
                }
                v43 = firstbitlow(v5); // 004dd4
                s27 = 0x00000000u; // 004de0
                s26 = 0x14500000u; // 004de4
                s25 = 0x00c00000u; // 004dec
                vcc = (0x00000001u == v43); // 004df4
                m8 = (0x00000002u == v43); // 004df8
                m10 = (0x00000003u == v43); // 004e00
                s24 = 0x00000092u; // 004e08
                v4 = select(vcc, v47, v4); // 004e0c
                v3 = select(vcc, v46, v3); // 004e10
                v47 = asuint(float(int(v43))); // 004e14
                v4 = select(m8, v49, v4); // 004e18
                v3 = select(m8, v48, v3); // 004e20
                v5 = asuint(fadd(0.5f, asfloat(v47))); // 004e28
                v4 = select(m10, v50, v4); // 004e2c
                v3 = select(m10, v28, v3); // 004e34
                v4 = asuint(fadd(asfloat(v5), asfloat(v4))); // 004e3c
                v28 = asuint(fadd(0.5f, asfloat(v3))); // 004e40
                v29 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(v4))); // 004e44
                { float4 t = tex(s_0_3e0).SampleLevel(samp_1, float2(asfloat(v28), asfloat(v29)), 0.0f); v3 = asuint(t.x); v4 = asuint(t.y); v5 = asuint(t.z); } // 004e50
                m16 = (1.0f == asfloat(v3)); // 004e60
                m12 = (1.0f == asfloat(v4)); // 004e68
                m18 = (1.0f == asfloat(v5)); // 004e70
                v3 = 0x3f800000u; // 004e78
                m12 = and(m16, m12); // 004e7c
                m12 = and(m18, m12); // 004e80
                v5 = v3; // 004e84
                m12 = m12; // 004e88
                v4 = v3; // 004e8c
                m12 = (m12 != true); // 004e90
                if (m12) wave_flags[8u + (gi >> 6u)] = 1u; // 004e94
            }
        }
    }
    GroupMemoryBarrierWithGroupSync(); // 004e94 console 64-lane s_bcnt1
    if (b_4b5c) {
        scc = (wave_flags[8u + (gi >> 6u)] != 0u); // 004e94
        if (scc) { // 004e98
            v3 = (0x00000009u + v43); // 004eac
            v4 = asuint(fadd(asfloat(0xc20c0000u), asfloat(v33))); // 004eb0
            v5 = asuint(fadd(asfloat(v47), asfloat(v47))); // 004eb8
            v49 = asuint(rcp_(asfloat(s52))); // 004ebc
            v32 = select(vcc, v34, v32); // 004ec0
            v4 = asuint(saturate(mul_legacy(asfloat(0xbd4ccccdu), asfloat(v4)))); // 004ec4
            v32 = select(m8, v44, v32); // 004ed0
            v4 = asuint(fmad(asfloat(v5), asfloat(v4), 1.0f)); // 004ed8
            v34 = asuint(rcp_(asfloat(v4))); // 004ee0
            { uint2 w = raw_const(s_1_0, sh_1_0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s28=q0.x; s29=q0.y; s30=q0.z; s31=q0.w; } // 004ee8
            { uint2 w = cbv_off(cb_1_e0, (v3 * 16u + 8u)); v46 = view_dword(w, 0u); } // 004ef0
            { uint2 w = cbv_off(cb_1_e0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; } // 004ef8
            { uint2 w = cbv_off(cb_1_e0, 0x00000130u); uint4 q0 = view_dword4(w, 0u); s24=q0.x; s25=q0.y; s26=q0.z; s27=q0.w; } // 004f04
            v3 = asuint(mul_legacy(asfloat(s29), asfloat(v10))); // 004f10
            v47 = s21; // 004f14
            v48 = s17; // 004f18
            v3 = asuint(fmad(asfloat(s28), asfloat(v11), asfloat(v3))); // 004f1c
            v47 = select(vcc, v47, s20); // 004f20
            v5 = select(vcc, v48, s16); // 004f24
            v48 = s25; // 004f28
            v3 = asuint(fmad(asfloat(s30), asfloat(v9), asfloat(v3))); // 004f2c
            m16 = (0x00000000u == v43); // 004f34
            v47 = select(m8, s22, v47); // 004f3c
            v5 = select(m8, s18, v5); // 004f44
            v4 = select(vcc, v48, s24); // 004f4c
            v48 = asuint(saturate(fadd(asfloat(v3), 1.0f))); // 004f50
            m12 = (0.0f < asfloat(v3)); // 004f58
            v47 = select(m10, s23, v47); // 004f60
            v5 = select(m10, s19, v5); // 004f68
            v44 = select(m8, s26, v4); // 004f70
            v48 = asuint(mul_legacy(asfloat(v48), asfloat(v49))); // 004f78
            v4 = select(m10, v45, v32); // 004f7c
            v45 = asuint(mul_legacy(asfloat(v34), asfloat(v31))); // 004f84
            v32 = v23; // 004f88
            v31 = select(m10, s27, v44); // 004f8c
            v44 = asuint(fmad(asfloat(v48), asfloat(v47), asfloat(v5))); // 004f94
            v34 = v5; // 004f9c
            m14 = and(m14, m12); // 004fa0
            m14 = and(m16, m14); // 004fa4
            v31 = asuint(vmin(asfloat(v44), asfloat(v31))); // 004fa8
            v4 = asuint(fmad(fneg(asfloat(v45)), asfloat(v46), asfloat(v4))); // 004fb0
            ex = m14; m14 = true; // 004fb8
            uint _t440 = asuint(fsub(1.0f, abs(asfloat(v3)))); // 004fbc
            uint _t441 = asuint(fmad(asfloat(0x40e00000u), asfloat(_t440), 2.0f)); // 004fc4
            uint _t442 = asuint(fadd(asfloat(_t441), asfloat(v23))); // 004fd0
            uint _t443 = asuint(mul_legacy(asfloat(_t441), asfloat(v5))); // 004fd4
            v3 = select(ex, _t441, v3);
            v32 = select(ex, _t442, v32);
            v34 = select(ex, _t443, v34);
            ex = m14; // 004fd8
            v3 = asuint(fsub(asfloat(v4), asfloat(v34))); // 004fec
            v4 = asuint(fsub(1.0f, asfloat(v8))); // 004ff0
            v3 = asuint(fmad(fneg(asfloat(v31)), asfloat(v32), asfloat(v3))); // 004ff4
            v4 = asuint(saturate(mul_legacy(asfloat(0x3faaaaabu), asfloat(v4)))); // 004ffc
            { uint2 w = cbv_off(cb_1_e0, 0x00000050u); uint4 q0 = view_dword4(w, 0u); s28=q0.x; s29=q0.y; s30=q0.z; s31=q0.w; } // 00500c
            { uint2 w = cbv_off(cb_0_860, 0x0000073cu); s31 = view_dword(w, 0u); } // 005020
            { uint2 w = cbv_off(cb_0_860, 0x00000740u); uint4 q0 = view_dword4(w, 0u); s32=q0.x; s33=q0.y; s34=q0.z; s35=q0.w; } // 005028
            { uint2 w = cbv_off(cb_1_100, 0x000000c0u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 005030
            v31 = asuint(fsub(asfloat(v42), asfloat(s18))); // 00503c
            s18 = s31 & 0x00000003u; scc = (s18 != 0u); // 005040
            scc = (s18 != 0x00000000u); // 005044
            m14 = (asfloat(s35) > asfloat(v31)); // 005048
            m18 = select(scc, true, false); // 005050
            m14 = and(m14, m18); // 005054
            ex = m14; m14 = true; // 005058
            if (ex) { // 00505c
                v34 = s34; // 005068
                v43 = s33; // 00506c
                v45 = s32; // 005070
                s18 = s31 & 0x00000008u; scc = (s18 != 0u); // 005074
                scc = (s18 != 0x00000000u); // 005078
                { uint2 w = cbv_off(cb_0_860, 0x00000730u); uint4 q0 = view_dword4(w, 0u); s36=q0.x; s37=q0.y; s38=q0.z; s39=q0.w; } // 005080
                v32 = s38; // 00508c
                v42 = s37; // 005090
                v44 = s36; // 005094
                if (scc) { // 005098
                    v32 = asuint(fsub(asfloat(v40), asfloat(s16))); // 00509c
                    v34 = asuint(fsub(asfloat(v41), asfloat(s17))); // 0050a0
                    s40 = 0x00000092u; // 0050ac
                    s41 = 0x00c00000u; // 0050b0
                    s42 = 0x14500000u; // 0050b8
                    s43 = 0x00000000u; // 0050c0
                    { uint2 w = cbv_off(cb_0_8a0, 0x00000000u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; } // 0050c8
                    v42 = asuint(mul_legacy(asfloat(s22), 0.5f)); // 0050d4
                    v43 = asuint(mul_legacy(asfloat(s23), 0.5f)); // 0050dc
                    v44 = asuint(fmad(-0.5f, asfloat(s22), asfloat(v32))); // 0050e4
                    v45 = asuint(fmad(-0.5f, asfloat(s23), asfloat(v34))); // 0050ec
                    v40 = asuint(rcp_(asfloat(s22))); // 0050f4
                    v44 = asuint(fsub(asfloat(v44), asfloat(s20))); // 0050f8
                    v45 = asuint(fsub(asfloat(v45), asfloat(s21))); // 0050fc
                    v42 = asuint(rcp_(asfloat(v42))); // 005100
                    v43 = asuint(rcp_(asfloat(v43))); // 005104
                    v42 = asuint(saturate(mul_legacy(abs(asfloat(v44)), asfloat(v42)))); // 005108
                    v41 = asuint(rcp_(asfloat(s23))); // 005110
                    v43 = asuint(saturate(mul_legacy(abs(asfloat(v45)), asfloat(v43)))); // 005114
                    v45 = asuint(rcp_(asfloat(s18))); // 00511c
                    v48 = asuint(vmax(asfloat(v42), asfloat(v43))); // 005120
                    v42 = asuint(fsub(asfloat(v32), asfloat(s20))); // 005124
                    v43 = asuint(fsub(asfloat(v34), asfloat(s21))); // 005128
                    v44 = asuint(rcp_(asfloat(s19))); // 005134
                    v32 = asuint(fsub(asfloat(v32), asfloat(s16))); // 005138
                    v49 = asuint(mul_legacy(asfloat(v42), asfloat(v40))); // 00513c
                    v50 = asuint(fmad(fneg(asfloat(v43)), asfloat(v41), 1.0f)); // 005140
                    v34 = asuint(fsub(asfloat(v34), asfloat(s17))); // 005148
                    v32 = asuint(mul_legacy(asfloat(v32), asfloat(v45))); // 00514c
                    v48 = asuint(fadd(asfloat(0xbf4ccccdu), asfloat(v48))); // 005150
                    v34 = asuint(fmad(fneg(asfloat(v34)), asfloat(v44), 1.0f)); // 005158
                    v48 = asuint(saturate(mul_legacy(asfloat(0x40a00001u), asfloat(v48)))); // 005160
                    v51 = asuint(fmad(-2.0f, asfloat(v48), asfloat(0x40400000u))); // 00516c
                    v48 = asuint(mul_legacy(asfloat(v48), asfloat(v48))); // 005174
                    { float4 t = tex(s_0_4c0).SampleLevel(samp_1, float2(asfloat(v49), asfloat(v50)), 0.0f); v40 = asuint(t.x); v41 = asuint(t.y); v42 = asuint(t.z); v43 = asuint(t.w); } // 00517c
                    v48 = asuint(mul_legacy(asfloat(v48), asfloat(v51))); // 005194
                    { float4 t = tex(s_0_380).SampleLevel(samp_1, float2(asfloat(v32), asfloat(v34)), 0.0f); v44 = asuint(t.x); v45 = asuint(t.y); v46 = asuint(t.z); v47 = asuint(t.w); } // 00519c
                    v44 = asuint(fsub(asfloat(v44), asfloat(v40))); // 0051b8
                    v45 = asuint(fsub(asfloat(v45), asfloat(v41))); // 0051bc
                    v46 = asuint(fsub(asfloat(v46), asfloat(v42))); // 0051c0
                    v47 = asuint(fsub(asfloat(v47), asfloat(v43))); // 0051c4
                    v51 = asuint(fmad(asfloat(v48), asfloat(v44), asfloat(v40))); // 0051c8
                    v52 = asuint(fmad(asfloat(v48), asfloat(v45), asfloat(v41))); // 0051d0
                    v53 = asuint(fmad(asfloat(v48), asfloat(v46), asfloat(v42))); // 0051d8
                    v54 = asuint(fmad(asfloat(v48), asfloat(v47), asfloat(v43))); // 0051e0
                    { float4 t = tex(s_0_720).SampleLevel(samp_1, float2(asfloat(v49), asfloat(v50)), 0.0f); v40 = asuint(t.x); v41 = asuint(t.y); v42 = asuint(t.z); v43 = asuint(t.w); } // 0051ec
                    { float4 t = tex(s_0_340).SampleLevel(samp_1, float2(asfloat(v32), asfloat(v34)), 0.0f); v44 = asuint(t.x); v45 = asuint(t.y); v46 = asuint(t.z); v47 = asuint(t.w); } // 005208
                    v32 = asuint(fsub(asfloat(v44), asfloat(v40))); // 005218
                    v34 = asuint(fsub(asfloat(v45), asfloat(v41))); // 00521c
                    v44 = asuint(fsub(asfloat(v46), asfloat(v42))); // 005220
                    v45 = asuint(fsub(asfloat(v47), asfloat(v43))); // 005224
                    v40 = asuint(fmad(asfloat(v48), asfloat(v32), asfloat(v40))); // 005228
                    v34 = asuint(fmad(asfloat(v48), asfloat(v34), asfloat(v41))); // 00522c
                    v41 = asuint(fmad(asfloat(v48), asfloat(v44), asfloat(v42))); // 005234
                    v46 = asuint(fmad(asfloat(v48), asfloat(v45), asfloat(v43))); // 00523c
                    v44 = asuint(mul_legacy(asfloat(v51), asfloat(v54))); // 005244
                    v42 = asuint(mul_legacy(asfloat(v52), asfloat(v54))); // 005248
                    v32 = asuint(mul_legacy(asfloat(v53), asfloat(v54))); // 00524c
                    v43 = asuint(mul_legacy(asfloat(v34), asfloat(v46))); // 005250
                    v45 = asuint(mul_legacy(asfloat(v40), asfloat(v46))); // 005254
                    v34 = asuint(mul_legacy(asfloat(v41), asfloat(v46))); // 005258
                }
                s16 = s31 & 0x00000028u; scc = (s16 != 0u); // 00525c
                scc = (s16 == 0x00000028u); // 005260
                if (scc) { // 005264
                    v44 = asuint(mul_legacy(asfloat(s36), asfloat(v44))); // 005268
                    v42 = asuint(mul_legacy(asfloat(s37), asfloat(v42))); // 00526c
                    v32 = asuint(mul_legacy(asfloat(s38), asfloat(v32))); // 005270
                    v45 = asuint(mul_legacy(asfloat(s32), asfloat(v45))); // 005274
                    v43 = asuint(mul_legacy(asfloat(s33), asfloat(v43))); // 005278
                    v34 = asuint(mul_legacy(asfloat(s34), asfloat(v34))); // 00527c
                }
                s16 = s31 & 0x00000010u; scc = (s16 != 0u); // 005280
                scc = (s16 != 0x00000000u); // 005284
                if (scc) { // 005288
                    { uint2 w = cbv_off(cb_0_860, 0x00000700u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; uint4 q4 = view_dword4(w, 4u); s20=q4.x; s21=q4.y; s22=q4.z; s23=q4.w; } // 005298
                    v40 = asuint(fsub(asfloat(s16), asfloat(v44))); // 0052a4
                    v41 = asuint(fsub(asfloat(s17), asfloat(v42))); // 0052a8
                    v46 = asuint(fsub(asfloat(s18), asfloat(v32))); // 0052ac
                    v47 = asuint(fsub(asfloat(s20), asfloat(v45))); // 0052b0
                    v48 = asuint(fsub(asfloat(s21), asfloat(v43))); // 0052b4
                    v49 = asuint(fsub(asfloat(s22), asfloat(v34))); // 0052b8
                    v44 = asuint(fmad(asfloat(s19), asfloat(v40), asfloat(v44))); // 0052bc
                    v42 = asuint(fmad(asfloat(s19), asfloat(v41), asfloat(v42))); // 0052c0
                    v32 = asuint(fmad(asfloat(s19), asfloat(v46), asfloat(v32))); // 0052c4
                    v45 = asuint(fmad(asfloat(s19), asfloat(v47), asfloat(v45))); // 0052c8
                    v43 = asuint(fmad(asfloat(s19), asfloat(v48), asfloat(v43))); // 0052cc
                    v34 = asuint(fmad(asfloat(s19), asfloat(v49), asfloat(v34))); // 0052d0
                }
                v40 = asuint(vmax(asfloat(0x38d1b717u), fneg(asfloat(s66)))); // 0052dc
                v41 = asuint(vmax(asfloat(v45), asfloat(v44))); // 0052e8
                v42 = asuint(vmax(asfloat(v43), asfloat(v42))); // 0052ec
                v32 = asuint(vmax(asfloat(v34), asfloat(v32))); // 0052f0
                v31 = asuint(fsub(asfloat(s35), asfloat(v31))); // 0052f4
                v40 = asuint(rcp_(asfloat(v40))); // 0052f8
                v34 = asuint(fadd(asfloat(v42), asfloat(v41))); // 0052fc
                v32 = asuint(fadd(asfloat(v34), asfloat(v32))); // 005300
                v31 = asuint(mul_legacy(asfloat(v31), asfloat(v40))); // 005304
                v32 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v32))); // 005308
                { uint2 w = cbv_off(cb_1_e0, 0x0000004cu); s16 = view_dword(w, 0u); } // 005314
                v31 = asuint(vmax(0.0f, asfloat(v31))); // 00531c
                v31 = asuint(mul_legacy(asfloat(v32), asfloat(v31))); // 005320
                v31 = asuint(mul_legacy(asfloat(s16), asfloat(v31))); // 005328
                v31 = asuint(exp2_(asfloat(v31))); // 00532c
                v31 = asuint(fsub(1.0f, asfloat(v31))); // 005330
                v4 = asuint(vmax(asfloat(v4), asfloat(v31))); // 005334
            }
            ex = m14; // 005338
            v4 = asuint(saturate(vmax(asfloat(v4), asfloat(v4)))); // 005344
            v4 = asuint(fmad(asfloat(s29), asfloat(v4), asfloat(s28))); // 00534c
            { uint2 w = cbv_off(cb_1_e0, 0x00000070u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 005358
            v31 = s16; // 005364
            v31 = select(vcc, s17, v31); // 005368
            v31 = select(m8, s18, v31); // 005370
            v31 = select(m10, s19, v31); // 005378
            v34 = asuint(mul_legacy(asfloat(v4), asfloat(v31))); // 005380
            v4 = select(vcc, s57, v30); // 005384
            v30 = (0x00000008u & v12); // 00538c
            v31 = 0x3f800000u; // 005390
            v4 = select(m8, s58, v4); // 005394
            m8 = true; // 00539c
            v4 = select(m10, s59, v4); // 0053a0
            ex = (0x00000000u == v30); // 0053a8
            if (ex) { // 0053ac
                { float4 t = tex(s_0_760).Load(int3(int(v38), int(v39), 0)); v31 = asuint(t.x); } // 0053c0
            }
            ex = m8; // 0053cc
            v30 = 0x00000000u; // 0053d0
            m8 = true; // 0053d4
            ex = (0.0f < asfloat(v31)); // 0053dc
            uint _t444 = asuint(fadd(asfloat(s30), -1.0f)); // 0053e0
            uint _t445 = asuint(fmad(asfloat(_t444), asfloat(v31), 1.0f)); // 0053e8
            uint _t446 = asuint(mul_legacy(asfloat(_t445), asfloat(v4))); // 0053f0
            uint _t447 = v31; // 0053f4
            v4 = select(ex, _t446, v4);
            v30 = select(ex, _t447, v30);
            ex = m8; // 0053f8
            v31 = asuint(fadd(asfloat(v36), asfloat(v36))); // 005404
            v32 = asuint(mul_legacy(0.5f, asfloat(v37))); // 005408
            v39 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(v36))); // 00540c
            v43 = asuint(mul_legacy(0.5f, asfloat(v36))); // 005414
            v44 = asuint(mul_legacy(asfloat(0xbe000000u), asfloat(v37))); // 005418
            v38 = asuint(fmad(asfloat(s54), fneg(asfloat(v37)), asfloat(v28))); // 005420
            v40 = asuint(fmad(asfloat(s54), asfloat(v31), asfloat(v28))); // 005428
            v41 = asuint(fmad(asfloat(s55), asfloat(v32), asfloat(v29))); // 005430
            v42 = asuint(fmad(asfloat(s55), asfloat(v39), asfloat(v29))); // 005438
            s8 = 0x00003092u; // 005440
            s9 = 0x00c00000u; // 005444
            s10 = 0x18500000u; // 00544c
            s11 = 0x00000000u; // 005454
            v43 = asuint(fmad(asfloat(s54), asfloat(v43), asfloat(v28))); // 005458
            v44 = asuint(fmad(asfloat(s55), asfloat(v44), asfloat(v29))); // 005460
            v31 = asuint(tex(s_0_360).SampleCmpLevelZero(samp_2, float2(asfloat(v40), asfloat(v41)), asfloat(v3))); // 00546c
            v32 = asuint(tex(s_0_360).SampleCmpLevelZero(samp_2, float2(asfloat(v38), asfloat(v42)), asfloat(v3))); // 005478
            v39 = asuint(tex(s_0_360).SampleCmpLevelZero(samp_2, float2(asfloat(v43), asfloat(v44)), asfloat(v3))); // 005484
            m8 = (m12 != true); // 005494
            v31 = asuint(fadd(asfloat(v31), asfloat(v32))); // 00549c
            v31 = asuint(fadd(asfloat(v31), asfloat(v39))); // 0054a4
            v39 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v31))); // 0054a8
            v31 = 0x3f800000u; // 0054b0
            vcc = (asfloat(0x38d1b717u) <= asfloat(v39)); // 0054b4
            v45 = v31; // 0054bc
            v32 = v31; // 0054c0
            m8 = or(m8, vcc); // 0054c4
            m32 = true; ex = m8; // 0054c8
            if (ex) { // 0054cc
                v30 = asuint(fmul(fmad(asfloat(v30), 0.5f, 0.5f), 2.0f)); // 0054d0
                v31 = asuint(mul_legacy(asfloat(v4), asfloat(v36))); // 0054d8
                v46 = v28; // 0054e4
                s28 = 0x00000092u; // 0054e8
                v30 = asuint(mul_legacy(asfloat(v4), asfloat(v30))); // 0054ec
                s29 = 0x00c00000u; // 0054f0
                s30 = 0x14000000u; // 0054f8
                s31 = 0x00000000u; // 0054fc
                v48 = v28; // 005500
                v45 = asuint(mul_legacy(asfloat(v30), asfloat(v5))); // 005504
                v5 = asuint(mul_legacy(asfloat(s54), asfloat(v31))); // 005508
                v30 = asuint(mul_legacy(asfloat(v4), asfloat(v37))); // 00550c
                v31 = asuint(mul_legacy(asfloat(v31), asfloat(v55))); // 005510
                v36 = asuint(mul_legacy(asfloat(0x3f7746eau), asfloat(v5))); // 005514
                v32 = asuint(mul_legacy(asfloat(s54), asfloat(v30))); // 00551c
                v30 = asuint(mul_legacy(asfloat(v30), asfloat(v55))); // 005520
                v47 = asuint(mul_legacy(asfloat(0x3f3504f1u), asfloat(v31))); // 005524
                v36 = asuint(fmad(asfloat(0x3e8483efu), asfloat(v32), fneg(asfloat(v36)))); // 00552c
                v37 = asuint(mul_legacy(asfloat(0x3f7746eau), asfloat(v30))); // 005538
                v47 = asuint(fmad(asfloat(0xbf3504f5u), asfloat(v30), fneg(asfloat(v47)))); // 005540
                v46 = asuint(fmad(asfloat(0x3d3504f3u), asfloat(v36), asfloat(v46))); // 00554c
                v37 = asuint(fmad(asfloat(0x3e8483efu), asfloat(v31), asfloat(v37))); // 005554
                v36 = v29; // 00555c
                v36 = asuint(fmad(asfloat(0x3d3504f3u), asfloat(v37), asfloat(v36))); // 005560
                v37 = v3; // 005568
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v46), asfloat(v36)), 0.0f); v36 = asuint(t.x); } // 005570
                v46 = asuint(mul_legacy(asfloat(0x3f3504f1u), asfloat(v32))); // 00557c
                v37 = asuint(fmad(asfloat(0xbd3504f3u), asfloat(v45), asfloat(v37))); // 005584
                v46 = asuint(fmad(asfloat(0x3f3504f5u), asfloat(v5), fneg(asfloat(v46)))); // 00558c
                v48 = asuint(fmad(asfloat(0x3dc2beedu), asfloat(v46), asfloat(v48))); // 005598
                v46 = v29; // 0055a0
                v46 = asuint(fmad(asfloat(0x3dc2beedu), asfloat(v47), asfloat(v46))); // 0055a4
                v47 = v3; // 0055ac
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 0055b0
                v47 = asuint(fmad(asfloat(0xbdc2beedu), asfloat(v45), asfloat(v47))); // 0055bc
                v48 = v28; // 0055c4
                vcc = (asfloat(v37) > asfloat(v36)); // 0055cc
                v37 = select(vcc, 0x3f74afb1u, 0x00000000u); // 0055d0
                v36 = asuint(mul_legacy(asfloat(v37), asfloat(v36))); // 0055dc
                m8 = (asfloat(v47) > asfloat(v46)); // 0055e4
                v47 = select(m8, 0x3f67a822u, 0x00000000u); // 0055ec
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 0055f8
                v46 = asuint(mul_legacy(asfloat(0x3e8483f2u), asfloat(v5))); // 0055fc
                v37 = asuint(fadd(asfloat(v47), asfloat(v37))); // 005604
                v47 = asuint(mul_legacy(asfloat(0x3e8483f2u), asfloat(v30))); // 005608
                v46 = asuint(fmad(asfloat(0x3f7746eau), asfloat(v32), fneg(asfloat(v46)))); // 005610
                v47 = asuint(fmad(asfloat(0x3f7746eau), asfloat(v31), asfloat(v47))); // 00561c
                v48 = asuint(fmad(asfloat(0x3e214c66u), asfloat(v46), asfloat(v48))); // 005624
                v46 = v29; // 00562c
                v46 = asuint(fmad(asfloat(0x3e214c66u), asfloat(v47), asfloat(v46))); // 005630
                v47 = v3; // 005638
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 00563c
                v47 = asuint(fmad(asfloat(0xbe214c66u), asfloat(v45), asfloat(v47))); // 005648
                v48 = v28; // 005650
                m10 = (asfloat(v47) > asfloat(v46)); // 005658
                v47 = select(m10, 0x3f57ace6u, 0x00000000u); // 005660
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 00566c
                v46 = asuint(mul_legacy(asfloat(0x3f7746e8u), asfloat(v32))); // 005670
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 005678
                v47 = asuint(mul_legacy(asfloat(0x3f7746e8u), asfloat(v31))); // 00567c
                v46 = asuint(fmad(asfloat(0xbe8483fbu), asfloat(v5), fneg(asfloat(v46)))); // 005684
                v47 = asuint(fmad(asfloat(0x3e8483fbu), asfloat(v30), fneg(asfloat(v47)))); // 005690
                v48 = asuint(fmad(asfloat(0x3e6b26a9u), asfloat(v46), asfloat(v48))); // 00569c
                v46 = v29; // 0056a4
                v46 = asuint(fmad(asfloat(0x3e6b26a9u), asfloat(v47), asfloat(v46))); // 0056a8
                v47 = v3; // 0056b0
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 0056b4
                v47 = asuint(fmad(asfloat(0xbe6b26a9u), asfloat(v45), asfloat(v47))); // 0056c0
                v48 = v28; // 0056c8
                m12 = (asfloat(v47) > asfloat(v46)); // 0056d0
                v47 = select(m12, 0x3f453656u, 0x00000000u); // 0056d8
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 0056e4
                v46 = asuint(mul_legacy(asfloat(0x3f3504f3u), asfloat(v5))); // 0056e8
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 0056f0
                v47 = asuint(mul_legacy(asfloat(0x3f3504f3u), asfloat(v30))); // 0056f4
                v46 = asuint(fmad(asfloat(0x3f3504f4u), asfloat(v32), asfloat(v46))); // 0056fc
                v47 = asuint(fmad(asfloat(0x3f3504f4u), asfloat(v31), fneg(asfloat(v47)))); // 005704
                v48 = asuint(fmad(asfloat(0x3e9edebeu), asfloat(v46), asfloat(v48))); // 005710
                v46 = v29; // 005718
                v46 = asuint(fmad(asfloat(0x3e9edebeu), asfloat(v47), asfloat(v46))); // 00571c
                v47 = v3; // 005724
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 005728
                v47 = asuint(fmad(asfloat(0xbe9edebeu), asfloat(v45), asfloat(v47))); // 005734
                v48 = v28; // 00573c
                m14 = (asfloat(v47) > asfloat(v46)); // 005744
                v47 = select(m14, 0x3f3090a1u, 0x00000000u); // 00574c
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 005758
                v46 = asuint(mul_legacy(asfloat(0x3e8483fdu), asfloat(v32))); // 00575c
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 005764
                v47 = asuint(mul_legacy(asfloat(0x3e8483fdu), asfloat(v31))); // 005768
                v46 = asuint(fmad(asfloat(0xbf7746e8u), asfloat(v5), fneg(asfloat(v46)))); // 005770
                v47 = asuint(fmad(asfloat(0x3f7746e8u), asfloat(v30), fneg(asfloat(v47)))); // 00577c
                v48 = asuint(fmad(asfloat(0x3ecc1ca0u), asfloat(v46), asfloat(v48))); // 005788
                v46 = v29; // 005790
                v46 = asuint(fmad(asfloat(0x3ecc1ca0u), asfloat(v47), asfloat(v46))); // 005794
                v47 = v3; // 00579c
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 0057a0
                v47 = asuint(fmad(asfloat(0xbecc1ca0u), asfloat(v45), asfloat(v47))); // 0057ac
                v48 = v28; // 0057b4
                m16 = (asfloat(v47) > asfloat(v46)); // 0057bc
                v47 = select(m16, 0x3f19f1b0u, 0x00000000u); // 0057c4
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 0057d0
                v46 = asuint(mul_legacy(asfloat(0x3e8483b2u), asfloat(v32))); // 0057d4
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 0057dc
                v47 = asuint(mul_legacy(asfloat(0x3e8483b2u), asfloat(v31))); // 0057e0
                v46 = asuint(fmad(asfloat(0x3f7746f2u), asfloat(v5), fneg(asfloat(v46)))); // 0057e8
                v47 = asuint(fmad(asfloat(0xbf7746f2u), asfloat(v30), fneg(asfloat(v47)))); // 0057f4
                v48 = asuint(fmad(asfloat(0x3efcfb72u), asfloat(v46), asfloat(v48))); // 005800
                v46 = v29; // 005808
                v46 = asuint(fmad(asfloat(0x3efcfb72u), asfloat(v47), asfloat(v46))); // 00580c
                v47 = v3; // 005814
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 005818
                v47 = asuint(fmad(asfloat(0xbefcfb72u), asfloat(v45), asfloat(v47))); // 005824
                v48 = v28; // 00582c
                m18 = (asfloat(v47) > asfloat(v46)); // 005834
                v47 = select(m18, 0x3f018247u, 0x00000000u); // 00583c
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 005848
                v46 = asuint(mul_legacy(asfloat(0x3f3504f8u), asfloat(v5))); // 00584c
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 005854
                v47 = asuint(mul_legacy(asfloat(0x3f3504f8u), asfloat(v30))); // 005858
                v46 = asuint(fmad(asfloat(0x3f3504efu), asfloat(v32), fneg(asfloat(v46)))); // 005860
                v47 = asuint(fmad(asfloat(0x3f3504efu), asfloat(v31), asfloat(v47))); // 00586c
                v48 = asuint(fmad(asfloat(0x3f189d5fu), asfloat(v46), asfloat(v48))); // 005874
                v46 = v29; // 00587c
                v46 = asuint(fmad(asfloat(0x3f189d5fu), asfloat(v47), asfloat(v46))); // 005880
                v47 = v3; // 005888
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 00588c
                v47 = asuint(fmad(asfloat(0xbf189d5fu), asfloat(v45), asfloat(v47))); // 005898
                v48 = v28; // 0058a0
                m18 = (asfloat(v47) > asfloat(v46)); // 0058a8
                v47 = select(m18, 0x3ecec542u, 0x00000000u); // 0058b0
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 0058bc
                v46 = asuint(mul_legacy(asfloat(0x3f7746e7u), asfloat(v32))); // 0058c0
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 0058c8
                v47 = asuint(mul_legacy(asfloat(0x3f7746e7u), asfloat(v31))); // 0058cc
                v46 = asuint(fmad(asfloat(0x3e848408u), asfloat(v5), fneg(asfloat(v46)))); // 0058d4
                v47 = asuint(fmad(asfloat(0xbe848408u), asfloat(v30), fneg(asfloat(v47)))); // 0058e0
                v48 = asuint(fmad(asfloat(0x3f3452f1u), asfloat(v46), asfloat(v48))); // 0058ec
                v46 = v29; // 0058f4
                v46 = asuint(fmad(asfloat(0x3f3452f1u), asfloat(v47), asfloat(v46))); // 0058f8
                v47 = v3; // 005900
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 005904
                v47 = asuint(fmad(asfloat(0xbf3452f1u), asfloat(v45), asfloat(v47))); // 005910
                v48 = v28; // 005918
                m18 = (asfloat(v47) > asfloat(v46)); // 005920
                v47 = select(m18, 0x3e975a1eu, 0x00000000u); // 005928
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 005934
                v46 = asuint(mul_legacy(asfloat(0x3e848388u), asfloat(v5))); // 005938
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 005940
                v47 = asuint(mul_legacy(asfloat(0x3e848388u), asfloat(v30))); // 005944
                v46 = asuint(fmad(asfloat(0x3f7746f8u), asfloat(v32), asfloat(v46))); // 00594c
                v47 = asuint(fmad(asfloat(0x3f7746f8u), asfloat(v31), fneg(asfloat(v47)))); // 005954
                v48 = asuint(fmad(asfloat(0x3f518867u), asfloat(v46), asfloat(v48))); // 005960
                v46 = v29; // 005968
                v46 = asuint(fmad(asfloat(0x3f518867u), asfloat(v47), asfloat(v46))); // 00596c
                v47 = v3; // 005974
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 005978
                v47 = asuint(fmad(asfloat(0xbf518867u), asfloat(v45), asfloat(v47))); // 005984
                v48 = v28; // 00598c
                m18 = (asfloat(v47) > asfloat(v46)); // 005994
                v47 = select(m18, 0x3e39de64u, 0x00000000u); // 00599c
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 0059a8
                v46 = asuint(mul_legacy(asfloat(0x3f350507u), asfloat(v32))); // 0059ac
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 0059b4
                v47 = asuint(mul_legacy(asfloat(0x3f350507u), asfloat(v31))); // 0059b8
                v46 = asuint(fmad(asfloat(0xbf3504e0u), asfloat(v5), fneg(asfloat(v46)))); // 0059c0
                v47 = asuint(fmad(asfloat(0x3f3504e0u), asfloat(v30), fneg(asfloat(v47)))); // 0059cc
                v48 = asuint(fmad(asfloat(0x3f702af7u), asfloat(v46), asfloat(v48))); // 0059d8
                v46 = v29; // 0059e0
                v46 = asuint(fmad(asfloat(0x3f702af7u), asfloat(v47), asfloat(v46))); // 0059e4
                v47 = v3; // 0059ec
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 0059f0
                v47 = asuint(fmad(asfloat(0xbf702af7u), asfloat(v45), asfloat(v47))); // 0059fc
                v48 = v28; // 005a04
                m18 = (asfloat(v47) > asfloat(v46)); // 005a0c
                v47 = select(m18, 0x3d7d5090u, 0x00000000u); // 005a14
                v36 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v36))); // 005a20
                v46 = asuint(mul_legacy(asfloat(0x3f7746e9u), asfloat(v5))); // 005a24
                v37 = asuint(fadd(asfloat(v37), asfloat(v47))); // 005a2c
                v47 = asuint(mul_legacy(asfloat(0x3f7746e9u), asfloat(v30))); // 005a30
                v46 = asuint(fmad(asfloat(0x3e8483f4u), asfloat(v32), asfloat(v46))); // 005a38
                v47 = asuint(fmad(asfloat(0x3e8483f4u), asfloat(v31), fneg(asfloat(v47)))); // 005a40
                v48 = asuint(fmad(asfloat(0x3f88152fu), asfloat(v46), asfloat(v48))); // 005a4c
                v46 = v29; // 005a54
                v46 = asuint(fmad(asfloat(0x3f88152fu), asfloat(v47), asfloat(v46))); // 005a58
                v47 = v3; // 005a60
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v48), asfloat(v46)), 0.0f); v46 = asuint(t.x); } // 005a64
                v47 = asuint(fmad(asfloat(0xbf88152fu), asfloat(v45), asfloat(v47))); // 005a70
                m18 = (asfloat(v47) > asfloat(v46)); // 005a7c
                v45 = select(m18, 0xbd8152f0u, 0x00000000u); // 005a84
                v36 = asuint(fmad(asfloat(v45), asfloat(v46), asfloat(v36))); // 005a90
                { float4 t = tex(s_0_420).SampleLevel(samp_3, float2(asfloat(v28), asfloat(v29)), 0.0f); v46 = asuint(t.x); } // 005a94
                v37 = asuint(fadd(asfloat(v37), asfloat(v45))); // 005aa0
                v45 = asuint(vmax(asfloat(0x3727c5acu), asfloat(v37))); // 005aa4
                m18 = or(0.0f < asfloat(v37), 0.0f > asfloat(v37)); // 005aac
                v45 = asuint(rcp_(asfloat(v45))); // 005ab4
                v36 = asuint(fmad(asfloat(v45), fneg(asfloat(v36)), asfloat(v3))); // 005ab8
                v34 = asuint(mul_legacy(asfloat(v34), asfloat(v36))); // 005ac0
                v45 = select(m18, v34, 0x00000000u); // 005ac4
                v34 = 0x3f800000u; // 005acc
                m18 = true; // 005ad0
                v36 = v34; // 005ad4
                v37 = v34; // 005ad8
                ex = (asfloat(v3) > asfloat(v46)); // 005ae0
                if (ex) { // 005ae4
                    s28 = 0x00000092u; // 005af0
                    s29 = 0x00c00000u; // 005af4
                    s30 = 0x14500000u; // 005afc
                    s31 = 0x00000000u; // 005b04
                    { float4 t = tex(s_0_3e0).SampleLevel(samp_1, float2(asfloat(v40), asfloat(v41)), asfloat(v3)); v46 = asuint(t.x); v47 = asuint(t.y); v48 = asuint(t.z); } // 005b0c
                    { float4 t = tex(s_0_3e0).SampleLevel(samp_1, float2(asfloat(v38), asfloat(v42)), asfloat(v3)); v36 = asuint(t.x); v37 = asuint(t.y); v38 = asuint(t.z); } // 005b18
                    { float4 t = tex(s_0_3e0).SampleLevel(samp_1, float2(asfloat(v43), asfloat(v44)), asfloat(v3)); v40 = asuint(t.x); v41 = asuint(t.y); v42 = asuint(t.z); } // 005b24
                    v3 = asuint(fadd(asfloat(v36), asfloat(v46))); // 005b34
                    v34 = asuint(fadd(asfloat(v37), asfloat(v47))); // 005b38
                    v36 = asuint(fadd(asfloat(v38), asfloat(v48))); // 005b3c
                    v3 = asuint(fadd(asfloat(v3), asfloat(v40))); // 005b44
                    v34 = asuint(fadd(asfloat(v34), asfloat(v41))); // 005b48
                    v36 = asuint(fadd(asfloat(v36), asfloat(v42))); // 005b4c
                    v3 = asuint(fmad(asfloat(0x3eaaaaabu), asfloat(v3), -1.0f)); // 005b50
                    v37 = asuint(fmad(asfloat(0x3eaaaaabu), asfloat(v34), -1.0f)); // 005b5c
                    v38 = asuint(fmad(asfloat(0x3eaaaaabu), asfloat(v36), -1.0f)); // 005b68
                    v34 = asuint(fmad(asfloat(v3), asfloat(v39), 1.0f)); // 005b74
                    v36 = asuint(fmad(asfloat(v37), asfloat(v39), 1.0f)); // 005b7c
                    v37 = asuint(fmad(asfloat(v38), asfloat(v39), 1.0f)); // 005b84
                }
                ex = m18; // 005b8c
                v3 = asuint(mul_legacy(asfloat(0x3f5db3d7u), asfloat(v32))); // 005b98
                v38 = asuint(mul_legacy(asfloat(0x3f5db3d7u), asfloat(v31))); // 005ba0
                v41 = v30; // 005ba8
                v39 = v29; // 005bac
                v40 = v28; // 005bb0
                v3 = asuint(fmad(asfloat(0xbf000001u), asfloat(v5), fneg(asfloat(v3)))); // 005bb4
                v38 = asuint(fmad(asfloat(0x3f000001u), asfloat(v30), fneg(asfloat(v38)))); // 005bc0
                v43 = asuint(mul_legacy(asfloat(0x3f000004u), asfloat(v30))); // 005bcc
                v41 = asuint(fmad(asfloat(0xb4b5563du), asfloat(v31), asfloat(v41))); // 005bd4
                v42 = v29; // 005bdc
                v44 = asuint(mul_legacy(asfloat(0x3f000004u), asfloat(v5))); // 005be0
                v40 = asuint(fmad(asfloat(0x3e000000u), asfloat(v3), asfloat(v40))); // 005be8
                v46 = v28; // 005bf0
                v47 = asuint(fmad(asfloat(0xb4b5563du), asfloat(v32), fneg(asfloat(v5)))); // 005bf4
                v39 = asuint(fmad(asfloat(0x3e000000u), asfloat(v38), asfloat(v39))); // 005c00
                s31 = 0x00000000u; // 005c08
                s30 = 0x14000000u; // 005c0c
                s29 = 0x00c00000u; // 005c10
                s28 = 0x00000092u; // 005c18
                v48 = asuint(mul_legacy(asfloat(0x3f00000cu), asfloat(v30))); // 005c1c
                v49 = asuint(mul_legacy(asfloat(0x3f00000cu), asfloat(v5))); // 005c24
                v46 = asuint(fmad(asfloat(0x3e89b4c0u), asfloat(v47), asfloat(v46))); // 005c2c
                v3 = asuint(fmad(asfloat(0x3f5db3d5u), asfloat(v32), fneg(asfloat(v44)))); // 005c34
                v44 = v28; // 005c40
                v43 = asuint(fmad(asfloat(0x3f5db3d5u), asfloat(v31), asfloat(v43))); // 005c44
                v47 = v29; // 005c4c
                v42 = asuint(fmad(asfloat(0x3e89b4c0u), asfloat(v41), asfloat(v42))); // 005c50
                { float4 t = tex(s_0_3e0).SampleLevel(samp_3, float2(asfloat(v40), asfloat(v39)), 0.0f); v38 = asuint(t.x); v39 = asuint(t.y); v40 = asuint(t.z); } // 005c5c
                v52 = v5; // 005c68
                v44 = asuint(fmad(asfloat(0x3ee41c45u), asfloat(v3), asfloat(v44))); // 005c6c
                v47 = asuint(fmad(asfloat(0x3ee41c45u), asfloat(v43), asfloat(v47))); // 005c74
                v49 = asuint(fmad(asfloat(0x3f5db3d1u), asfloat(v32), asfloat(v49))); // 005c7c
                v50 = v28; // 005c84
                v48 = asuint(fmad(asfloat(0x3f5db3d1u), asfloat(v31), fneg(asfloat(v48)))); // 005c88
                v51 = v29; // 005c94
                { float4 t = tex(s_0_3e0).SampleLevel(samp_3, float2(asfloat(v46), asfloat(v42)), 0.0f); v41 = asuint(t.x); v42 = asuint(t.y); v43 = asuint(t.z); } // 005c98
                v3 = asuint(mul_legacy(asfloat(0x3f5db3d0u), asfloat(v31))); // 005ca4
                v52 = asuint(fmad(asfloat(0x33800addu), asfloat(v32), asfloat(v52))); // 005cac
                v53 = v28; // 005cb4
                v32 = asuint(mul_legacy(asfloat(0x3f5db3d0u), asfloat(v32))); // 005cb8
                v51 = asuint(fmad(asfloat(0x3f2646e1u), asfloat(v48), asfloat(v51))); // 005cc0
                v54 = v29; // 005cc8
                v31 = asuint(fmad(asfloat(0x33800addu), asfloat(v31), fneg(asfloat(v30)))); // 005ccc
                v50 = asuint(fmad(asfloat(0x3f2646e1u), asfloat(v49), asfloat(v50))); // 005cd8
                { float4 t = tex(s_0_3e0).SampleLevel(samp_3, float2(asfloat(v44), asfloat(v47)), 0.0f); v46 = asuint(t.x); v47 = asuint(t.y); v48 = asuint(t.z); } // 005ce0
                v5 = asuint(fmad(asfloat(0x3f00000du), asfloat(v5), fneg(asfloat(v32)))); // 005cec
                v3 = asuint(fmad(asfloat(0xbf00000du), asfloat(v30), fneg(asfloat(v3)))); // 005cf8
                v54 = asuint(fmad(asfloat(0x3f60ad1eu), asfloat(v31), asfloat(v54))); // 005d04
                v53 = asuint(fmad(asfloat(0x3f60ad1eu), asfloat(v52), asfloat(v53))); // 005d0c
                { float4 t = tex(s_0_3e0).SampleLevel(samp_3, float2(asfloat(v50), asfloat(v51)), 0.0f); v30 = asuint(t.x); v31 = asuint(t.y); v32 = asuint(t.z); } // 005d14
                v28 = asuint(fmad(asfloat(0x3f905430u), asfloat(v5), asfloat(v28))); // 005d20
                v29 = asuint(fmad(asfloat(0x3f905430u), asfloat(v3), asfloat(v29))); // 005d28
                v3 = asuint(rcp_(asfloat(v4))); // 005d30
                { float4 t = tex(s_0_3e0).SampleLevel(samp_3, float2(asfloat(v53), asfloat(v54)), 0.0f); v49 = asuint(t.x); v50 = asuint(t.y); v51 = asuint(t.z); } // 005d34
                { float4 t = tex(s_0_3e0).SampleLevel(samp_3, float2(asfloat(v28), asfloat(v29)), 0.0f); v52 = asuint(t.x); v53 = asuint(t.y); v54 = asuint(t.z); } // 005d40
                v3 = asuint(saturate(mul_legacy(asfloat(v45), asfloat(v3)))); // 005d4c
                v3 = asuint(vmax(asfloat(0x3d000000u), asfloat(v3))); // 005d54
                v3 = asuint(mul_legacy(asfloat(v3), asfloat(v3))); // 005d5c
                v4 = asuint(vmin(asfloat(0x3c800000u), asfloat(v3))); // 005d60
                v5 = asuint(vmin(asfloat(0x3d9425eau), asfloat(v3))); // 005d68
                v28 = asuint(vmin(asfloat(0x3e4b425eu), asfloat(v3))); // 005d70
                v4 = asuint(saturate(fadd(asfloat(0xba800000u), asfloat(v4)))); // 005d78
                v5 = asuint(saturate(fadd(asfloat(0xbc800000u), asfloat(v5)))); // 005d84
                v28 = asuint(saturate(fadd(asfloat(0xbd9425eau), asfloat(v28)))); // 005d90
                v39 = asuint(mul_legacy(asfloat(v4), asfloat(v39))); // 005da0
                v38 = asuint(mul_legacy(asfloat(v4), asfloat(v38))); // 005da4
                v29 = asuint(mul_legacy(asfloat(v4), asfloat(v40))); // 005da8
                v40 = asuint(vmin(asfloat(0x3ed7ffffu), asfloat(v3))); // 005dac
                v39 = select(vcc, v39, v4); // 005db4
                v38 = select(vcc, v38, v4); // 005db8
                v4 = select(vcc, v29, v4); // 005dbc
                v42 = asuint(mul_legacy(asfloat(v5), asfloat(v42))); // 005dc4
                v43 = asuint(mul_legacy(asfloat(v5), asfloat(v43))); // 005dc8
                v41 = asuint(mul_legacy(asfloat(v5), asfloat(v41))); // 005dcc
                v40 = asuint(saturate(fadd(asfloat(0xbe4b425eu), asfloat(v40)))); // 005dd0
                v29 = asuint(vmin(asfloat(0x3f452f6au), asfloat(v3))); // 005ddc
                v38 = asuint(fmad(asfloat(0x3a800000u), asfloat(v34), asfloat(v38))); // 005de4
                v43 = select(m8, v43, v5); // 005dec
                v4 = asuint(fmad(asfloat(0x3a800000u), asfloat(v37), asfloat(v4))); // 005df4
                v42 = select(m8, v42, v5); // 005dfc
                v5 = select(m8, v41, v5); // 005e04
                v45 = asuint(mul_legacy(asfloat(v28), asfloat(v47))); // 005e10
                v44 = asuint(mul_legacy(asfloat(v28), asfloat(v48))); // 005e14
                v46 = asuint(mul_legacy(asfloat(v28), asfloat(v46))); // 005e18
                v39 = asuint(fmad(asfloat(0x3a800000u), asfloat(v36), asfloat(v39))); // 005e1c
                v34 = asuint(vmin(asfloat(0x3fa2bda3u), asfloat(v3))); // 005e24
                v30 = asuint(mul_legacy(asfloat(v40), asfloat(v30))); // 005e30
                v31 = asuint(mul_legacy(asfloat(v40), asfloat(v31))); // 005e34
                v32 = asuint(mul_legacy(asfloat(v40), asfloat(v32))); // 005e38
                v29 = asuint(saturate(fadd(asfloat(0xbed7ffffu), asfloat(v29)))); // 005e3c
                v5 = asuint(fadd(asfloat(v38), asfloat(v5))); // 005e48
                v38 = asuint(fadd(asfloat(v39), asfloat(v42))); // 005e4c
                v36 = select(m10, v46, v28); // 005e50
                v37 = select(m10, v45, v28); // 005e58
                v28 = select(m10, v44, v28); // 005e60
                v4 = asuint(fadd(asfloat(v4), asfloat(v43))); // 005e68
                v41 = asuint(mul_legacy(asfloat(v29), asfloat(v50))); // 005e70
                v34 = asuint(saturate(fadd(asfloat(0xbf452f6au), asfloat(v34)))); // 005e74
                v5 = asuint(fadd(asfloat(v5), asfloat(v36))); // 005e80
                v30 = select(m12, v30, v40); // 005e84
                v4 = asuint(fadd(asfloat(v4), asfloat(v28))); // 005e8c
                v28 = asuint(fadd(asfloat(v38), asfloat(v37))); // 005e90
                v32 = select(m12, v32, v40); // 005e94
                v31 = select(m12, v31, v40); // 005e9c
                v42 = asuint(mul_legacy(asfloat(v29), asfloat(v49))); // 005ea4
                v39 = asuint(mul_legacy(asfloat(v29), asfloat(v51))); // 005ea8
                v36 = asuint(mul_legacy(asfloat(v34), asfloat(v52))); // 005eb0
                v4 = asuint(fadd(asfloat(v4), asfloat(v32))); // 005eb4
                v37 = asuint(mul_legacy(asfloat(v34), asfloat(v53))); // 005eb8
                v28 = asuint(fadd(asfloat(v28), asfloat(v31))); // 005ebc
                v41 = select(m14, v41, v29); // 005ec0
                v40 = select(m14, v42, v29); // 005ec8
                v5 = asuint(fadd(asfloat(v5), asfloat(v30))); // 005ed0
                v38 = asuint(mul_legacy(asfloat(v34), asfloat(v54))); // 005ed4
                v29 = select(m14, v39, v29); // 005ed8
                v3 = asuint(rcp_(asfloat(v3))); // 005ee0
                v31 = select(m16, v37, v34); // 005ee4
                v28 = asuint(fadd(asfloat(v28), asfloat(v41))); // 005eec
                v30 = select(m16, v38, v34); // 005ef0
                v4 = asuint(fadd(asfloat(v4), asfloat(v29))); // 005ef8
                v32 = select(m16, v36, v34); // 005efc
                v5 = asuint(fadd(asfloat(v5), asfloat(v40))); // 005f04
                v28 = asuint(fadd(asfloat(v28), asfloat(v31))); // 005f08
                v4 = asuint(fadd(asfloat(v4), asfloat(v30))); // 005f0c
                v5 = asuint(fadd(asfloat(v5), asfloat(v32))); // 005f10
                v45 = asuint(mul_legacy(asfloat(v28), asfloat(v3))); // 005f14
                v32 = asuint(mul_legacy(asfloat(v4), asfloat(v3))); // 005f18
                v31 = asuint(mul_legacy(asfloat(v5), asfloat(v3))); // 005f1c
            }
            ex = m32; // 005f20
            v5 = 0x00000000u; // 005f24
            vcc = m62; // 005f28
            if (vcc) { // 005f2c
                v3 = asuint(vmin(vmin(asfloat(v24), asfloat(v25)), asfloat(v26))); // 005f30
                v4 = uint(int(asfloat(s49))); // 005f38
                v5 = asuint(vmin(1.0f, asfloat(v3))); // 005f3c
                s8 = v4; // 005f40 (uniform SGPR->int, zero wave op)
                v4 = asuint(vmin(asfloat(v5), asfloat(v27))); // 005f44
                scc = (s8 == 0x00000003u); // 005f48
                m8 = select(scc, true, false); // 005f4c
                v3 = select(m8, v5, v4); // 005f50
                s8 = 0x41855556u; // 005f58
                v3 = asuint(saturate(fmad(asfloat(v3), asfloat(s8), asfloat(0xc0e00000u)))); // 005f60
                v5 = asuint(mul_legacy(asfloat(v3), asfloat(v3))); // 005f6c
            }
            v3 = asuint(saturate(fadd(asfloat(v5), asfloat(v31)))); // 005f70
            v4 = asuint(saturate(fadd(asfloat(v5), asfloat(v45)))); // 005f78
            v5 = asuint(saturate(fadd(asfloat(v5), asfloat(v32)))); // 005f80
        }
    }
    if (b_4820) {
        v24 = 0x3f800000u; // 005f88
        ex = m2; m2 = true; // 005f8c
        if (ex) { // 005f90
            { uint2 w = raw_const(s_1_0, sh_1_0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; } // 005fa0
            v24 = asuint(mul_legacy(asfloat(s9), asfloat(v10))); // 005fac
            v24 = asuint(fmad(asfloat(s8), asfloat(v11), asfloat(v24))); // 005fb0
            v24 = asuint(fmad(asfloat(s10), asfloat(v9), asfloat(v24))); // 005fb4
            v24 = asuint(saturate(mul_legacy(asfloat(0x40a00000u), asfloat(v24)))); // 005fb8
            v25 = asuint(fmad(-2.0f, asfloat(v24), asfloat(0x40400000u))); // 005fc4
            v24 = asuint(mul_legacy(asfloat(v24), asfloat(v24))); // 005fcc
            v24 = asuint(saturate(fmad(fneg(asfloat(v24)), asfloat(v25), 1.0f))); // 005fd0
        }
        ex = m2; // 005fd8
        v8 = asuint(mul_legacy(asfloat(v24), asfloat(v8))); // 005fdc
        vcc = (asfloat(0x38d1b717u) < asfloat(v24)); // 005fe0
        m28 = true; // 005fe8
        v8 = select(vcc, v8, v24); // 005fec
        ex = (asfloat(0x38d1b717u) < asfloat(v8)); // 005ff0
        b_5ff8 = ex; // 005ff8
        if (b_5ff8) {
            v24 = asuint(fsub(1.0f, asfloat(v35))); // 005ffc
            vcc = !m76; // 006000
            if (vcc) { // 006004
                v25 = select(m60, 0x00000000u, v24); // 006010
                scc = (s69 == 0x00000000u); // 006018
                if (scc) { // 00601c
                    { uint2 w = raw_const(s_0_140, sh_0_140, 0x000005fcu); uint2 q0 = view_dword2(w, 0u); s2=q0.x; s3=q0.y; } // 00602c
                    v26 = (s2 + v20); // 006038
                    v27 = (s3 + v21); // 00603c
                    m2 = true; // 006040
                    v26 = asuint(float(v26)); // 006044
                    v27 = asuint(float(v27)); // 006048
                    v26 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v26))); // 00604c
                    v27 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v27))); // 006054
                    v28 = asuint(fract_(asfloat(v26))); // 00605c
                    vcc = (asfloat(v26) >= fneg(asfloat(v26))); // 006060
                    v26 = select(vcc, v28, (v28 ^ 0x80000000u)); // 006068
                    v28 = asuint(fract_(asfloat(v27))); // 006070
                    vcc = (asfloat(v27) >= fneg(asfloat(v27))); // 006074
                    v26 = asuint(mul_legacy(asfloat(0x40400000u), asfloat(v26))); // 00607c
                    v27 = select(vcc, v28, (v28 ^ 0x80000000u)); // 006084
                    v26 = asuint(fmad(asfloat(0x41100000u), asfloat(v27), asfloat(v26))); // 00608c
                    v26 = uint(int(asfloat(v26))); // 006094
                    v26 = (s50 + v26); // 006098
                    v27 = mul_hi_u32(0x38e38e39u, v26); // 00609c
                    v27 = (v27 >> (0x00000001u & 31u)); // 0060a8
                    v27 = ((v27 << (0x00000003u & 31u)) + v27); // 0060ac
                    v27 = (v26 - v27); // 0060b4
                    v26 = 0x3f666666u; // 0060b8
                    ex = (0x00000000u != v27); // 0060c0
                    uint _t448 = ((v27 << (0x00000002u & 31u)) + 0x0000001cu); // 0060c4
                    uint _t449 = (0x0000001cu & _t448); // 0060cc
                    uint _t450 = bfe_u32(0x18476352u, _t449, 0x00000004u); // 0060d0
                    uint _t451 = asuint(float(_t450 & 0xffu)); // 0060dc
                    uint _t452 = asuint(mul_legacy(asfloat(0x3dcccccdu), asfloat(_t451))); // 0060e0
                    v26 = select(ex, _t452, v26);
                    ex = m2; // 0060e8
                    v27 = asuint(mul_legacy(0.5f, asfloat(v26))); // 0060ec
                    v28 = asuint(float(v20)); // 0060f0
                    v20 = (v20 >> (0x00000001u & 31u)); // 0060fc
                    v27 = asuint(trunc_(asfloat(v27))); // 006100
                    v30 = v28; // 006104
                    v32 = v28; // 006108
                    v26 = asuint(fmad(asfloat(v26), 0.5f, fneg(asfloat(v27)))); // 00610c
                    v27 = asuint(float(v21)); // 006114
                    v21 = (v21 >> (0x00000001u & 31u)); // 006118
                    v29 = asuint(sin_turns(asfloat(v26))); // 00611c
                    v31 = v27; // 006120
                    v34 = v27; // 006124
                    v26 = asuint(cos_turns(asfloat(v26))); // 006128
                    v32 = asuint(fmad(asfloat(0x3f866666u), asfloat(v29), asfloat(v32))); // 00612c
                    v31 = asuint(fmad(asfloat(0x3f866666u), asfloat(v29), asfloat(v31))); // 006134
                    v27 = asuint(fmad(asfloat(0xbf866666u), asfloat(v29), asfloat(v27))); // 00613c
                    v34 = asuint(fmad(asfloat(0x3f866666u), asfloat(v26), asfloat(v34))); // 006144
                    v30 = asuint(fmad(asfloat(0xbf866666u), asfloat(v26), asfloat(v30))); // 00614c
                    v28 = asuint(fmad(asfloat(0x3f866666u), asfloat(v26), asfloat(v28))); // 006154
                    v29 = uint(asfloat(v31)); // 00615c
                    v27 = uint(asfloat(v27)); // 006160
                    v31 = uint(asfloat(v34)); // 006164
                    v26 = uint(asfloat(v30)); // 006168
                    v30 = uint(asfloat(v32)); // 00616c
                    v28 = uint(asfloat(v28)); // 006170
                    v29 = (v29 >> (0x00000001u & 31u)); // 006174
                    v31 = (v31 >> (0x00000001u & 31u)); // 006178
                    v26 = (v26 >> (0x00000001u & 31u)); // 00617c
                    v30 = (v30 >> (0x00000001u & 31u)); // 006180
                    v27 = (v27 >> (0x00000001u & 31u)); // 006184
                    v28 = (v28 >> (0x00000001u & 31u)); // 006188
                    { float4 t = tex(s_0_6a0).Load(int3(int(v26), int(v29), 0)); v32 = asuint(t.x); } // 006190
                    { float4 t = tex(s_0_6a0).Load(int3(int(v30), int(v31), 0)); v34 = asuint(t.x); } // 00619c
                    { float4 t = tex(s_0_6a0).Load(int3(int(v28), int(v27), 0)); v35 = asuint(t.x); } // 0061a8
                    { float4 t = tex(s_0_6a0).Load(int3(int(v26), int(v27), 0)); v36 = asuint(t.x); } // 0061b4
                    { uint4 t = tex_u(s_0_6e0).Load(int3(int(v30), int(v31), 0)); v30 = t.x; } // 0061c0
                    { uint4 t = tex_u(s_0_6e0).Load(int3(int(v26), int(v29), 0)); v29 = t.x; } // 0061cc
                    { uint4 t = tex_u(s_0_6e0).Load(int3(int(v28), int(v27), 0)); v28 = t.x; } // 0061d8
                    { uint4 t = tex_u(s_0_6e0).Load(int3(int(v26), int(v27), 0)); v26 = t.x; } // 0061e4
                    { uint4 t = tex_u(s_0_6e0).Load(int3(int(v20), int(v21), 0)); v20 = t.x; } // 0061f0
                    v27 = asuint(rcp_(abs(asfloat(v32)))); // 0061fc
                    v21 = asuint(rcp_(abs(asfloat(v34)))); // 006208
                    v34 = asuint(float(v30 & 0xffu)); // 006214
                    v30 = bfe_u32(v30, 0x0000000du, 0x00000001u); // 006218
                    v37 = bfe_u32(v26, 0x0000000du, 0x00000001u); // 006224
                    v26 = asuint(float(v26 & 0xffu)); // 00622c
                    v31 = asuint(rcp_(abs(asfloat(v35)))); // 006230
                    v27 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v27), 1.0f)); // 006238
                    v35 = bfe_u32(v29, 0x0000000du, 0x00000001u); // 006240
                    v30 = asuint(float(v30 & 0xffu)); // 006248
                    v26 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v26))); // 00624c
                    v32 = asuint(rcp_(abs(asfloat(v36)))); // 006254
                    v21 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v21), 1.0f)); // 00625c
                    m8 = (asfloat(0x3d99999au) > abs(asfloat(v27))); // 006264
                    v27 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v34))); // 006270
                    v36 = bfe_u32(v28, 0x0000000du, 0x00000001u); // 006278
                    v35 = asuint(float(v35 & 0xffu)); // 006280
                    m2 = (asfloat(0x3d99999au) > abs(asfloat(v21))); // 006284
                    v21 = asuint(float(v29 & 0xffu)); // 006290
                    v29 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v31), 1.0f)); // 006294
                    v31 = select(m8, 0x3f800000u, 0x00000000u); // 00629c
                    v28 = asuint(float(v28 & 0xffu)); // 0062a4
                    v34 = select(m2, 0x3f800000u, 0x00000000u); // 0062a8
                    v21 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v21))); // 0062b0
                    m2 = (asfloat(0x3d99999au) > abs(asfloat(v29))); // 0062b8
                    v29 = asuint(fmad(fneg(abs(asfloat(v33))), asfloat(v32), 1.0f)); // 0062c4
                    v27 = asuint(mul_legacy(asfloat(v27), asfloat(v27))); // 0062cc
                    v32 = asuint(fadd(asfloat(v31), asfloat(v34))); // 0062d0
                    v30 = asuint(fadd(asfloat(v35), asfloat(v30))); // 0062d4
                    v33 = select(m2, 0x3f800000u, 0x00000000u); // 0062d8
                    m2 = (asfloat(0x3d99999au) > abs(asfloat(v29))); // 0062e0
                    v35 = asuint(float(v36 & 0xffu)); // 0062ec
                    v28 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v28))); // 0062f0
                    v27 = asuint(mul_legacy(asfloat(v27), asfloat(v34))); // 0062f8
                    v21 = asuint(mul_legacy(asfloat(v21), asfloat(v21))); // 0062fc
                    v29 = select(m2, 0x3f800000u, 0x00000000u); // 006300
                    v32 = asuint(fadd(asfloat(v32), asfloat(v33))); // 006308
                    v34 = (v20 >> (0x0000000du & 31u)); // 006310
                    v36 = asuint(float(v37 & 0xffu)); // 006314
                    v30 = asuint(fadd(asfloat(v30), asfloat(v35))); // 006318
                    v20 = asuint(float(v20 & 0xffu)); // 00631c
                    v27 = asuint(fmad(asfloat(v21), asfloat(v31), asfloat(v27))); // 006320
                    v21 = asuint(fadd(asfloat(v32), asfloat(v29))); // 006324
                    v28 = asuint(mul_legacy(asfloat(v28), asfloat(v28))); // 006328
                    v31 = (0x00000001u & v34); // 00632c
                    v30 = asuint(fadd(asfloat(v30), asfloat(v36))); // 006330
                    v20 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v20))); // 006334
                    v26 = asuint(mul_legacy(asfloat(v26), asfloat(v26))); // 00633c
                    v27 = asuint(fmad(asfloat(v28), asfloat(v33), asfloat(v27))); // 006340
                    v32 = asuint(rcp_(asfloat(v21))); // 006344
                    vcc = (0x00000001u == v31); // 006348
                    m2 = (0.0f < asfloat(v30)); // 00634c
                    v20 = asuint(mul_legacy(asfloat(v20), asfloat(v20))); // 006354
                    v27 = asuint(fmad(asfloat(v26), asfloat(v29), asfloat(v27))); // 006358
                    vcc = or(vcc, m2); // 00635c
                    m2 = (0.0f == asfloat(v21)); // 006360
                    v20 = select(vcc, 0x00000000u, v20); // 006368
                    v26 = asuint(mul_legacy(asfloat(v27), asfloat(v32))); // 006370
                    v20 = select(m2, v20, v26); // 006374
                    v21 = asuint(saturate(fadd(asfloat(v20), asfloat(v25)))); // 00637c
                    v21 = select(vcc, v20, v21); // 006384
                    v8 = asuint(mul_legacy(asfloat(v21), asfloat(v8))); // 006388
                } else {
                    { uint4 t = tex_u(s_0_6e0).Load(int3(int(v20), int(v21), 0)); v20 = t.x; } // 006394
                    v20 = asuint(float(v20 & 0xffu)); // 0063a0
                    v20 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v20))); // 0063a4
                    v25 = asuint(saturate(fmad(asfloat(v20), asfloat(v20), asfloat(v25)))); // 0063ac
                    v8 = asuint(mul_legacy(asfloat(v25), asfloat(v8))); // 0063b4
                }
            }
            m30 = true; // 0063b8
            ex = (asfloat(0x38d1b717u) < asfloat(v8)); // 0063bc
            b_63c4 = ex; // 0063c4
            if (b_63c4) {
                v20 = (v12 >> (0x00000003u & 31u)); // 0063d8
                v21 = (0x00000003u & v12); // 0063dc
                v24 = asuint(saturate(fmad(asfloat(v24), -2.0f, 1.0f))); // 0063e0
                v25 = asuint(mul_legacy(asfloat(v11), asfloat(v2))); // 0063e8
                v20 = (0x00000001u & v20); // 0063ec
                vcc = (0x00000001u == v21); // 0063f0
                m2 = (0.0f == asfloat(v24)); // 0063f4
                v21 = asuint(mul_legacy(asfloat(v9), asfloat(v2))); // 0063fc
                { uint2 w = cbv_off(cb_1_120, 0x00000060u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 006404
                { uint2 w = cbv_off(cb_1_120, 0x00000128u); s20 = view_dword(w, 0u); } // 00640c
                { uint2 w = raw_const(s_1_0, sh_1_0, 0x00000110u); uint4 q0 = view_dword4(w, 0u); s12=q0.x; s13=q0.y; s14=q0.z; s15=q0.w; } // 006414
                m8 = (0x00000001u == v20); // 006420
                v20 = asuint(mul_legacy(asfloat(v10), asfloat(v2))); // 006428
                m10 = or(vcc, m8); // 00642c
                vcc = and(m10, m2); // 006430
                v15 = asuint(fmad(asfloat(s19), asfloat(v25), asfloat(v15))); // 006438
                v13 = asuint(fmad(asfloat(s19), asfloat(v20), asfloat(v13))); // 00643c
                v14 = asuint(fmad(asfloat(s19), asfloat(v21), asfloat(v14))); // 006440
                scc = (s20 != 0x00000000u); // 006444
                m32 = select(scc, true, false); // 006448
                m10 = true; ex = vcc; // 00644c
                { uint2 w = cbv_off(cb_1_120, 0x000000b8u); s15 = view_dword(w, 0u); } // 006460
                uint _t453 = s15; // 00646c
                v20 = select(ex, _t453, v20);
                ex = and(m10, !ex); // 006470
                { uint2 w = cbv_off(cb_1_120, 0x00000074u); s15 = view_dword(w, 0u); } // 006484
                uint _t454 = asuint(fmad(asfloat(s15), asfloat(v24), asfloat(s17))); // 006490
                v20 = select(ex, _t454, v20);
                ex = m10; // 006498
                v25 = s16; // 00649c
                v26 = s18; // 0064a0
                m10 = true; ex = vcc; // 0064a4
                { uint2 w = cbv_off(cb_1_120, 0x00000098u); s15 = view_dword(w, 0u); } // 0064b8
                uint _t455 = s15; // 0064c4
                v26 = select(ex, _t455, v26);
                ex = and(m10, !ex); // 0064c8
                { uint2 w = cbv_off(cb_1_120, 0x00000078u); s15 = view_dword(w, 0u); } // 0064dc
                uint _t456 = asuint(fmad(asfloat(s15), asfloat(v24), asfloat(v26))); // 0064e8
                v26 = select(ex, _t456, v26);
                ex = m10; // 0064ec
                { uint2 w = cbv_off(cb_1_120, 0x000000f0u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 0064fc
                m10 = true; ex = vcc; // 006504
                uint _t457 = s18; // 006510
                v21 = select(ex, _t457, v21);
                ex = and(m10, !ex); // 006514
                uint _t458 = asuint(fmad(asfloat(s17), asfloat(v24), asfloat(s16))); // 006520
                v21 = select(ex, _t458, v21);
                ex = m10; // 006528
                m10 = true; ex = vcc; // 00652c
                { uint2 w = cbv_off(cb_1_120, 0x000000b4u); s15 = view_dword(w, 0u); } // 006544
                uint _t459 = s15; // 006550
                v27 = select(ex, _t459, v27);
                ex = and(m10, !ex); // 006554
                { uint2 w = cbv_off(cb_1_120, 0x00000070u); s15 = view_dword(w, 0u); } // 00656c
                uint _t460 = asuint(fmad(asfloat(s15), asfloat(v24), asfloat(v25))); // 006578
                v27 = select(ex, _t460, v27);
                ex = m10; // 006580
                m10 = (m2 != true); // 006584
                ex = m10; m10 = true; // 006588
                { uint2 w = cbv_off(cb_1_120, 0x00000100u); uint4 q0 = view_dword4(w, 0u); s16=q0.x; s17=q0.y; s18=q0.z; s19=q0.w; } // 00659c
                { uint2 w = cbv_off(cb_1_120, 0x00000110u); s15 = view_dword(w, 0u); } // 0065a4
                uint _t461 = asuint(fsub(asfloat(s17), asfloat(s16))); // 0065b0
                uint _t462 = asuint(fsub(asfloat(v2), asfloat(s16))); // 0065b8
                uint _t463 = asuint(fsub(asfloat(s18), asfloat(v21))); // 0065bc
                uint _t464 = asuint(fsub(asfloat(s19), asfloat(v27))); // 0065c0
                uint _t465 = asuint(fsub(asfloat(s15), asfloat(v26))); // 0065c4
                uint _t466 = asuint(rcp_(asfloat(_t461))); // 0065c8
                uint _t467 = asuint(saturate(mul_legacy(asfloat(_t462), asfloat(_t466)))); // 0065cc
                uint _t468 = asuint(mul_legacy(asfloat(_t467), asfloat(_t467))); // 0065d4
                uint _t469 = asuint(fmad(-2.0f, asfloat(_t467), asfloat(0x40400000u))); // 0065d8
                uint _t470 = asuint(mul_legacy(asfloat(_t468), asfloat(_t469))); // 0065e0
                uint _t471 = asuint(fmad(asfloat(_t465), asfloat(_t470), asfloat(v26))); // 0065e4
                uint _t472 = asuint(fmad(asfloat(_t464), asfloat(_t470), asfloat(v27))); // 0065e8
                uint _t473 = asuint(fmad(asfloat(_t470), asfloat(_t463), asfloat(v21))); // 0065ec
                v21 = select(ex, _t473, v21);
                v25 = select(ex, _t470, v25);
                v26 = select(ex, _t471, v26);
                v27 = select(ex, _t472, v27);
                v28 = select(ex, _t468, v28);
                v29 = select(ex, _t463, v29);
                v30 = select(ex, _t464, v30);
                v31 = select(ex, _t465, v31);
                ex = m10; // 0065f0
                v25 = 0x3f666666u; // 0065f4
                m8 = (m8 != true); // 0065fc
                m16 = true; ex = m8; // 006604
                { uint2 w = cbv_off(cb_1_120, 0x00000114u); s8 = view_dword(w, 0u); } // 006618
                uint _t474 = s8; // 006624
                v25 = select(ex, _t474, v25);
                ex = m16; // 006628
                v12 = (v12 >> (0x00000006u & 31u)); // 00662c
                v12 = (0x00000001u & v12); // 006630
                m8 = (0x00000001u == v12); // 006634
                m8 = or(m8, vcc); // 00663c
                m16 = true; ex = m8; // 006640
                uint _t475 = asuint(mul_legacy(asfloat(v17), asfloat(v10))); // 006648
                s8 = 0x3ba3d70au; // 00664c
                uint _t476 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v23), asfloat(s8))); // 006654
                uint _t477 = asuint(fmad(asfloat(v19), asfloat(v11), asfloat(_t475))); // 006660
                uint _t478 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(_t477))); // 006664
                uint _t479 = asuint(mul_legacy(asfloat(_t478), asfloat(_t478))); // 006668
                uint _t480 = asuint(saturate(fmad(fneg(asfloat(_t479)), asfloat(_t479), 1.0f))); // 00666c
                uint _t481 = asuint(mul_legacy(asfloat(_t480), asfloat(_t476))); // 006674
                uint _t482 = asuint(fmad(asfloat(_t481), asfloat(v19), asfloat(v15))); // 006678
                uint _t483 = asuint(fmad(asfloat(_t481), asfloat(v17), asfloat(v13))); // 00667c
                uint _t484 = asuint(fmad(asfloat(_t481), asfloat(v18), asfloat(v14))); // 006680
                v12 = select(ex, _t481, v12);
                v13 = select(ex, _t483, v13);
                v14 = select(ex, _t484, v14);
                v15 = select(ex, _t482, v15);
                v16 = select(ex, _t476, v16);
                ex = and(m16, !ex); // 006684
                uint _t485 = (0x00000c20u & v16); // 00668c
                m10 = and(ex, (0x00000005u != v22)); // 006694
                m8 = and(ex, (0x00000000u == _t485)); // 00669c
                m0 = and(m0, m8); // 0066a4
                m0 = and(m0, m10); // 0066a8
                v12 = select(ex, _t485, v12);
                { bool _t = ex; ex = and(ex, m0); m0 = _t; } // 0066ac
                uint _t486 = asuint(mul_legacy(asfloat(v17), asfloat(v10))); // 0066b0
                s8 = 0x3ba3d70au; // 0066b4
                uint _t487 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v23), asfloat(s8))); // 0066bc
                uint _t488 = asuint(fmad(asfloat(v19), asfloat(v11), asfloat(_t486))); // 0066c8
                uint _t489 = asuint(fmad(asfloat(v18), asfloat(v9), asfloat(_t488))); // 0066cc
                uint _t490 = asuint(mul_legacy(asfloat(_t489), asfloat(_t489))); // 0066d0
                uint _t491 = asuint(saturate(fmad(fneg(asfloat(_t490)), asfloat(_t490), 1.0f))); // 0066d4
                uint _t492 = asuint(mul_legacy(asfloat(_t491), asfloat(_t487))); // 0066dc
                uint _t493 = asuint(fmad(asfloat(_t492), asfloat(v19), asfloat(v15))); // 0066e0
                uint _t494 = asuint(fmad(asfloat(_t492), asfloat(v17), asfloat(v13))); // 0066e4
                uint _t495 = asuint(fmad(asfloat(_t492), asfloat(v18), asfloat(v14))); // 0066e8
                v12 = select(ex, _t492, v12);
                v13 = select(ex, _t494, v13);
                v14 = select(ex, _t495, v14);
                v15 = select(ex, _t493, v15);
                v16 = select(ex, _t487, v16);
                ex = m16; // 0066ec
                v12 = 0x3ecccccdu; // 0066f8
                v12 = select(vcc, v12, 0x40200000u); // 006700
                v12 = asuint(vmax(asfloat(v2), asfloat(v12))); // 006708
                v16 = asuint(mul_legacy(asfloat(v12), asfloat(v27))); // 00670c
                v12 = asuint(sqrt_(asfloat(v26))); // 006710
                { uint2 w = cbv_off(cb_1_120, 0x000000fcu); s8 = view_dword(w, 0u); } // 006718
                ex = m2; m2 = true; // 006720
                uint _t496 = 0x3e4ccccdu; // 006728
                uint _t497 = select(vcc, _t496, 0x41000000u); // 006730
                uint _t498 = asuint(vmin(asfloat(_t497), asfloat(v16))); // 006738
                uint _t499 = s8; // 006740
                v17 = select(ex, _t499, v17);
                v18 = select(ex, _t498, v18);
                ex = and(m2, !ex); // 006744
                uint _t500 = asuint(fmad(asfloat(0x3f266666u), asfloat(v24), 1.0f)); // 00674c
                s0 = s8 & 0xffffffefu; scc = (s0 != 0u); // 00675c
                uint _t501 = s0; // 006764
                m0 = and(ex, (asfloat(v24) > asfloat(v23))); // 006768
                uint _t502 = asuint(fmad(asfloat(v16), asfloat(_t500), asfloat(0xc1000000u))); // 006770
                uint _t503 = select(m0, _t501, s8); // 006778
                uint _t504 = asuint(fmad(asfloat(_t502), asfloat(v24), asfloat(0x41000000u))); // 006780
                v17 = select(ex, _t503, v17);
                v18 = select(ex, _t504, v18);
                v19 = select(ex, _t502, v19);
                ex = m2; // 006788
                v10 = asuint(mul_legacy(asfloat(s13), asfloat(v10))); // 00678c
                v19 = (0xfffffffdu + v22); // 006790
                v16 = asuint(mul_legacy(asfloat(s13), asfloat(v18))); // 006794
                m8 = (vcc != true); // 00679c
                v10 = asuint(fmad(asfloat(s12), asfloat(v11), asfloat(v10))); // 0067a0
                m0 = (0x00000001u < v19); // 0067a4
                v11 = asuint(mul_legacy(asfloat(s12), asfloat(v18))); // 0067ac
                v18 = asuint(mul_legacy(asfloat(s14), asfloat(v18))); // 0067b0
                v10 = asuint(fmad(asfloat(s14), asfloat(v9), asfloat(v10))); // 0067b4
                m0 = and(m0, m8); // 0067b8
                m2 = (asfloat(0x80000000u) > asfloat(v10)); // 0067bc
                v10 = 0x3c4ccccdu; // 0067c8
                v9 = select(m2, 0x3f800000u, 0x00000000u); // 0067d0
                m8 = true; ex = m0; // 0067d8
                { uint2 w = cbv_off(cb_1_120, 0x0000009cu); s0 = view_dword(w, 0u); } // 0067ec
                uint _t505 = s0; // 0067f8
                v10 = select(ex, _t505, v10);
                ex = m8; // 0067fc
                v19 = 0x3f933333u; // 006818
                v24 = asuint(fsub(asfloat(v15), asfloat(v11))); // 006820
                v16 = asuint(fsub(asfloat(v13), asfloat(v16))); // 006824
                v28 = select(m32, 0x40000000u, 0x3f800000u); // 006828
                v18 = asuint(fsub(asfloat(v14), asfloat(v18))); // 006830
                v11 = select(vcc, v19, 0x3fa00000u); // 006834
                v22 = 0x40c00000u; // 00683c
                v27 = (v17 >> (0x00000002u & 31u)); // 006844
                v29 = (v17 >> (0x00000009u & 31u)); // 006848
                v22 = select(vcc, v22, 0x42000000u); // 00684c
                v29 = (0x00000001u & v29); // 006854
                v22 = asuint(rcp_(asfloat(v22))); // 006858
                { uint2 w = cbv_off(cb_1_120, 0x000001f0u); uint4 q0 = view_dword4(w, 0u); s8=q0.x; s9=q0.y; s10=q0.z; s11=q0.w; uint4 q4 = view_dword4(w, 4u); s12=q4.x; s13=q4.y; s14=q4.z; s15=q4.w; uint4 q8 = view_dword4(w, 8u); s16=q8.x; s17=q8.y; s18=q8.z; s19=q8.w; uint4 q12 = view_dword4(w, 12u); s20=q12.x; s21=q12.y; s22=q12.z; s23=q12.w; } // 006860
                { uint2 w = cbv_off(cb_1_100, 0x00000168u); uint2 q0 = view_dword2(w, 0u); s36=q0.x; s37=q0.y; } // 006868
                { uint2 w = cbv_off(cb_1_100, 0x00000178u); uint2 q0 = view_dword2(w, 0u); s32=q0.x; s33=q0.y; } // 006870
                { uint2 w = cbv_off(cb_1_100, 0x00000188u); uint2 q0 = view_dword2(w, 0u); s34=q0.x; s35=q0.y; } // 006878
                v19 = asuint(mul_legacy(asfloat(s11), asfloat(v24))); // 006884
                v26 = asuint(mul_legacy(asfloat(s9), asfloat(v24))); // 006888
                v30 = asuint(mul_legacy(asfloat(s8), asfloat(v24))); // 00688c
                { uint2 w = cbv_off(cb_1_100, 0x00000198u); uint2 q0 = view_dword2(w, 0u); s8=q0.x; s9=q0.y; } // 006890
                v32 = asuint(mul_legacy(asfloat(s37), asfloat(v15))); // 006898
                v19 = asuint(fmad(asfloat(s15), asfloat(v16), asfloat(v19))); // 00689c
                v26 = asuint(fmad(asfloat(s13), asfloat(v16), asfloat(v26))); // 0068a0
                v30 = asuint(fmad(asfloat(s12), asfloat(v16), asfloat(v30))); // 0068a4
                { uint2 w = raw_const(s_1_80, sh_1_80, 0x00000044u); uint2 q0 = view_dword2(w, 0u); s0=q0.x; s1=q0.y; } // 0068a8
                v34 = asuint(mul_legacy(asfloat(s10), asfloat(v24))); // 0068b0
                v19 = asuint(fmad(asfloat(s19), asfloat(v18), asfloat(v19))); // 0068b4
                v26 = asuint(fmad(asfloat(s17), asfloat(v18), asfloat(v26))); // 0068b8
                v30 = asuint(fmad(asfloat(s16), asfloat(v18), asfloat(v30))); // 0068bc
                v32 = asuint(fmad(asfloat(s33), asfloat(v13), asfloat(v32))); // 0068c0
                v15 = asuint(mul_legacy(asfloat(s36), asfloat(v15))); // 0068c4
                v19 = asuint(fadd(asfloat(s23), asfloat(v19))); // 0068c8
                v26 = asuint(fsub(fneg(asfloat(s21)), asfloat(v26))); // 0068cc
                v30 = asuint(fadd(asfloat(s20), asfloat(v30))); // 0068d4
                v34 = asuint(fmad(asfloat(s14), asfloat(v16), asfloat(v34))); // 0068d8
                v32 = asuint(fmad(asfloat(s35), asfloat(v14), asfloat(v32))); // 0068dc
                v31 = asuint(rcp_(asfloat(v19))); // 0068e0
                v33 = asuint(fmul(fadd(asfloat(v26), asfloat(v19)), 0.5f)); // 0068e4
                v19 = asuint(fmul(fadd(asfloat(v30), asfloat(v19)), 0.5f)); // 0068ec
                v15 = asuint(fmad(asfloat(s32), asfloat(v13), asfloat(v15))); // 0068f4
                v34 = asuint(fmad(asfloat(s18), asfloat(v18), asfloat(v34))); // 0068f8
                v16 = asuint(fadd(asfloat(s9), asfloat(v32))); // 006900
                v15 = asuint(fmad(asfloat(s34), asfloat(v14), asfloat(v15))); // 006904
                v14 = asuint(fadd(asfloat(s22), asfloat(v34))); // 006908
                v24 = asuint(fmad(asfloat(v33), asfloat(v31), fneg(asfloat(v6)))); // 00690c
                v13 = asuint(fmad(asfloat(v19), asfloat(v31), fneg(asfloat(v7)))); // 006914
                v18 = asuint(rcp_(asfloat(v16))); // 00691c
                v16 = (0x00000001u & v27); // 006920
                v32 = asuint(fadd(asfloat(s8), asfloat(v15))); // 006924
                v24 = asuint(mul_legacy(asfloat(v24), asfloat(v22))); // 006928
                v26 = asuint(mul_legacy(asfloat(v13), asfloat(v22))); // 00692c
                v27 = asuint(mul_legacy(asfloat(v14), asfloat(v31))); // 006930
                vcc = (0x00000001u == v16); // 006934
                v15 = 0xffffffffu; // 006938
                v13 = asuint(mul_legacy(asfloat(s1), asfloat(v24))); // 00693c
                v30 = asuint(mul_legacy(asfloat(s0), asfloat(v26))); // 006940
                v16 = asuint(fmad(asfloat(v18), fneg(asfloat(v32)), asfloat(v27))); // 006944
                v14 = select(vcc, v21, v20); // 00694c
                m0 = true; // 006950
                v13 = asuint(mul_legacy(asfloat(v13), asfloat(v13))); // 006954
                v21 = asuint(mul_legacy(asfloat(v16), asfloat(v22))); // 006958
                v16 = select(vcc, v25, v12); // 00695c
                v25 = asuint(mul_legacy(asfloat(v32), asfloat(v18))); // 006960
                v13 = asuint(fmad(asfloat(v30), asfloat(v30), asfloat(v13))); // 006964
                v30 = asuint(mul_legacy(asfloat(v26), asfloat(v28))); // 006968
                v32 = asuint(mul_legacy(asfloat(v24), asfloat(v28))); // 00696c
                v28 = asuint(mul_legacy(asfloat(v21), asfloat(v28))); // 006970
                v18 = asuint(mul_legacy(asfloat(v19), asfloat(v31))); // 006974
                v13 = asuint(rsq_(asfloat(v13))); // 006978
                v19 = asuint(mul_legacy(asfloat(v33), asfloat(v31))); // 00697c
                v7 = asuint(fmad(asfloat(v30), asfloat(v13), asfloat(v7))); // 006980
                v6 = asuint(fmad(asfloat(v32), asfloat(v13), asfloat(v6))); // 006984
                v25 = asuint(fmad(asfloat(v28), asfloat(v13), asfloat(v25))); // 006988
                v13 = 0x3f800000u; // 00698c
                ex = (0x00000001u == v29); // 006990
                uint _t506 = asuint(fsub(asfloat(v27), asfloat(v25))); // 006994
                uint _t507 = asuint(fsub(asfloat(v25), asfloat(_t506))); // 006998
                uint _t508 = asuint(vmax(abs(asfloat(_t506)), asfloat(_t507))); // 00699c
                uint _t509 = 0x00000000u; // 0069a4
                v13 = select(ex, _t508, v13);
                v15 = select(ex, _t509, v15);
                ex = m0; // 0069a8
                v28 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v7))); // 0069b4
                v29 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v6))); // 0069bc
                v30 = (0x00000020u & v17); // 0069c4
                v27 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v25))); // 0069c8
                { uint2 w = cbv_off(cb_0_880, 0x00000218u); s0 = view_dword(w, 0u); } // 0069d4
                s1 = 0x00c00000u; // 0069dc
                s2 = 0x14000000u; // 0069e4
                s3 = 0x00000000u; // 0069e8
                s0 = s0 << (0x00000005u & 31u); scc = (s0 != 0u); // 0069f0
                heap1 = s0; // 0069f4
                s0 = 0x000001b6u; // 0069fc
                m6 = true; // 006a00
                { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v28), asfloat(v29)), 0.0f); v28 = asuint(t.x); } // 006a08
                vcc = (0.0f > asfloat(v28)); // 006a18
                v28 = (0x7fffffffu & v28); // 006a1c
                v29 = select(vcc, v12, v16); // 006a24
                ex = (0x00000000u == v30); // 006a28
                if (ex) { // 006a2c
                    m2 = true; // 006a30
                    ex = (0xffffffffu == v15); // 006a34
                    uint _t510 = asuint(fadd(asfloat(s51), 1.0f)); // 006a3c
                    uint _t511 = select(vcc, v14, v20); // 006a44
                    m16 = ex; // 006a48
                    uint _t512 = asuint(fsub(asfloat(_t510), asfloat(v28))); // 006a4c
                    uint _t513 = asuint(fsub(asfloat(_t510), asfloat(v27))); // 006a50
                    uint _t514 = 0x3f800000u; // 006a54
                    uint _t515 = asuint(mul_legacy(asfloat(_t511), asfloat(_t512))); // 006a58
                    v18 = select(ex, _t514, v18);
                    v19 = select(ex, _t515, v19);
                    v30 = select(ex, _t512, v30);
                    v31 = select(ex, _t513, v31);
                    ex = and(ex, (asfloat(_t513) < asfloat(_t515))); // 006a5c
                    m0 = and(ex, (asfloat(v28) < asfloat(v27))); // 006a60
                    uint _t516 = select(m0, 0x00000000u, 0xbf800000u); // 006a68
                    uint _t517 = asuint(fmad(asfloat(_t516), asfloat(v29), 1.0f)); // 006a70
                    v18 = select(ex, _t517, v18);
                    ex = m16; // 006a78
                    ex = and(m2, !ex); // 006a7c
                    uint _t518 = asuint(fmad(asfloat(v13), asfloat(v22), asfloat(v27))); // 006a80
                    uint _t519 = asuint(mul_legacy(asfloat(v13), asfloat(v22))); // 006a84
                    uint _t520 = asuint(fsub(asfloat(_t518), asfloat(v28))); // 006a88
                    uint _t521 = asuint(fsub(1.0f, asfloat(v29))); // 006a8c
                    m0 = and(ex, (abs(asfloat(_t520)) < asfloat(_t519))); // 006a90
                    uint _t522 = select(m0, _t521, 0x3f800000u); // 006a98
                    v18 = select(ex, _t522, v18);
                    v19 = select(ex, _t520, v19);
                    v27 = select(ex, _t521, v27);
                    ex = m2; // 006aa0
                    v7 = asuint(fadd(asfloat(v7), asfloat(v26))); // 006aa4
                    v27 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 006aa8
                    v19 = asuint(fadd(asfloat(v6), asfloat(v24))); // 006aac
                    v28 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 006ab0
                    s0 = 0x000001b6u; // 006ab4
                    s1 = 0x00c00000u; // 006ab8
                    v6 = asuint(fmad(asfloat(v27), asfloat(v23), asfloat(v7))); // 006ac0
                    s2 = 0x14000000u; // 006ac8
                    v24 = asuint(fmad(asfloat(v28), asfloat(v23), asfloat(v19))); // 006acc
                    s3 = 0x00000000u; // 006ad4
                    v26 = asuint(fadd(asfloat(v25), asfloat(v21))); // 006ad8
                    v29 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 006adc
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v6), asfloat(v24)), 0.0f); v24 = asuint(t.x); } // 006ae0
                    v6 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 006aec
                    m2 = true; // 006af0
                    v21 = asuint(fmad(asfloat(v29), asfloat(v23), asfloat(v26))); // 006af4
                    m0 = (0.0f > asfloat(v24)); // 006b00
                    v24 = (0x7fffffffu & v24); // 006b08
                    v22 = select(m0, v12, v16); // 006b10
                    ex = (0xffffffffu == v15); // 006b18
                    uint _t523 = asuint(fadd(asfloat(s51), 1.0f)); // 006b20
                    uint _t524 = select(m0, v14, v20); // 006b28
                    m16 = ex; // 006b30
                    uint _t525 = asuint(fsub(asfloat(_t523), asfloat(v24))); // 006b34
                    uint _t526 = asuint(fsub(asfloat(_t523), asfloat(v21))); // 006b38
                    uint _t527 = asuint(mul_legacy(asfloat(_t524), asfloat(_t525))); // 006b3c
                    uint _t528 = 0x3f800000u; // 006b40
                    v25 = select(ex, _t526, v25);
                    v30 = select(ex, _t528, v30);
                    v31 = select(ex, _t527, v31);
                    ex = and(ex, (asfloat(_t526) < asfloat(_t527))); // 006b44
                    m0 = and(ex, (asfloat(v24) < asfloat(v21))); // 006b48
                    uint _t529 = select(m0, 0x00000000u, 0xbf800000u); // 006b50
                    uint _t530 = asuint(fmad(asfloat(_t529), asfloat(v22), 1.0f)); // 006b58
                    v21 = select(ex, _t529, v21);
                    v30 = select(ex, _t530, v30);
                    ex = m16; // 006b60
                    ex = and(m2, !ex); // 006b64
                    uint _t531 = asuint(fmad(asfloat(v13), asfloat(v6), asfloat(v21))); // 006b68
                    uint _t532 = asuint(mul_legacy(asfloat(v13), asfloat(v6))); // 006b6c
                    uint _t533 = asuint(fsub(1.0f, asfloat(v22))); // 006b70
                    uint _t534 = asuint(fsub(asfloat(_t531), asfloat(v24))); // 006b74
                    m0 = and(ex, (abs(asfloat(_t534)) < asfloat(_t532))); // 006b78
                    uint _t535 = select(m0, _t533, 0x3f800000u); // 006b80
                    v21 = select(ex, _t534, v21);
                    v22 = select(ex, _t533, v22);
                    v25 = select(ex, _t532, v25);
                    v30 = select(ex, _t535, v30);
                    ex = m2; // 006b88
                    v7 = asuint(fadd(asfloat(v7), asfloat(v27))); // 006b8c
                    v24 = asuint(mul_legacy(asfloat(v27), asfloat(v11))); // 006b90
                    v21 = asuint(fadd(asfloat(v19), asfloat(v28))); // 006b94
                    v25 = asuint(mul_legacy(asfloat(v28), asfloat(v11))); // 006b98
                    s0 = 0x000001b6u; // 006b9c
                    s1 = 0x00c00000u; // 006ba0
                    v19 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v7))); // 006ba8
                    s2 = 0x14000000u; // 006bb0
                    v22 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v21))); // 006bb4
                    s3 = 0x00000000u; // 006bbc
                    v27 = asuint(mul_legacy(asfloat(v6), asfloat(v11))); // 006bc0
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v19), asfloat(v22)), 0.0f); v28 = asuint(t.x); } // 006bc4
                    v22 = asuint(fadd(asfloat(v26), asfloat(v29))); // 006bd0
                    v26 = asuint(mul_legacy(asfloat(v29), asfloat(v11))); // 006bd4
                    v19 = asuint(mul_legacy(asfloat(v30), asfloat(v18))); // 006bd8
                    m2 = true; // 006bdc
                    v18 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v22))); // 006be0
                    m0 = (0.0f > asfloat(v28)); // 006bec
                    v28 = (0x7fffffffu & v28); // 006bf4
                    v6 = select(m0, v12, v16); // 006bfc
                    ex = (0xffffffffu == v15); // 006c04
                    uint _t536 = asuint(fadd(asfloat(s51), 1.0f)); // 006c0c
                    uint _t537 = select(m0, v14, v20); // 006c14
                    m16 = ex; // 006c1c
                    uint _t538 = asuint(fsub(asfloat(_t536), asfloat(v28))); // 006c20
                    uint _t539 = asuint(fsub(asfloat(_t536), asfloat(v18))); // 006c24
                    uint _t540 = asuint(mul_legacy(asfloat(_t537), asfloat(_t538))); // 006c28
                    uint _t541 = 0x3f800000u; // 006c2c
                    v29 = select(ex, _t539, v29);
                    v30 = select(ex, _t541, v30);
                    v31 = select(ex, _t540, v31);
                    ex = and(ex, (asfloat(_t539) < asfloat(_t540))); // 006c30
                    m0 = and(ex, (asfloat(v28) < asfloat(v18))); // 006c34
                    uint _t542 = select(m0, 0x00000000u, 0xbf800000u); // 006c3c
                    uint _t543 = asuint(fmad(asfloat(_t542), asfloat(v6), 1.0f)); // 006c44
                    v18 = select(ex, _t542, v18);
                    v30 = select(ex, _t543, v30);
                    ex = m16; // 006c4c
                    ex = and(m2, !ex); // 006c50
                    uint _t544 = asuint(fmad(asfloat(v13), asfloat(v27), asfloat(v18))); // 006c54
                    uint _t545 = asuint(mul_legacy(asfloat(v13), asfloat(v27))); // 006c58
                    uint _t546 = asuint(fsub(1.0f, asfloat(v6))); // 006c5c
                    uint _t547 = asuint(fsub(asfloat(_t544), asfloat(v28))); // 006c60
                    m0 = and(ex, (abs(asfloat(_t547)) < asfloat(_t545))); // 006c64
                    uint _t548 = select(m0, _t546, 0x3f800000u); // 006c6c
                    v6 = select(ex, _t546, v6);
                    v18 = select(ex, _t547, v18);
                    v29 = select(ex, _t545, v29);
                    v30 = select(ex, _t548, v30);
                    ex = m2; // 006c74
                    v28 = asuint(fadd(asfloat(v7), asfloat(v24))); // 006c78
                    v29 = asuint(fadd(asfloat(v21), asfloat(v25))); // 006c7c
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 006c80
                    v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 006c84
                    s0 = 0x000001b6u; // 006c88
                    s1 = 0x00c00000u; // 006c8c
                    s2 = 0x14000000u; // 006c94
                    v6 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v28))); // 006c98
                    v7 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v29))); // 006ca0
                    s3 = 0x00000000u; // 006ca8
                    v18 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 006cac
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v6), asfloat(v7)), 0.0f); v21 = asuint(t.x); } // 006cb0
                    v7 = asuint(fadd(asfloat(v22), asfloat(v26))); // 006cb8
                    v6 = asuint(mul_legacy(asfloat(v19), asfloat(v30))); // 006cbc
                    v19 = asuint(mul_legacy(asfloat(v27), asfloat(v11))); // 006cc0
                    m2 = true; // 006cc4
                    v27 = asuint(fmad(asfloat(v18), asfloat(v23), asfloat(v7))); // 006cc8
                    m0 = (0.0f > asfloat(v21)); // 006cd4
                    v22 = (0x7fffffffu & v21); // 006cdc
                    v21 = select(m0, v12, v16); // 006ce4
                    ex = (0xffffffffu == v15); // 006cec
                    uint _t549 = asuint(fadd(asfloat(s51), 1.0f)); // 006cf4
                    uint _t550 = select(m0, v14, v20); // 006cfc
                    m16 = ex; // 006d04
                    uint _t551 = asuint(fsub(asfloat(_t549), asfloat(v22))); // 006d08
                    uint _t552 = asuint(fsub(asfloat(_t549), asfloat(v27))); // 006d0c
                    uint _t553 = 0x3f800000u; // 006d10
                    uint _t554 = asuint(mul_legacy(asfloat(_t550), asfloat(_t551))); // 006d14
                    v26 = select(ex, _t553, v26);
                    v30 = select(ex, _t554, v30);
                    v31 = select(ex, _t551, v31);
                    v32 = select(ex, _t552, v32);
                    ex = and(ex, (asfloat(_t552) < asfloat(_t554))); // 006d18
                    m0 = and(ex, (asfloat(v22) < asfloat(v27))); // 006d1c
                    uint _t555 = select(m0, 0x00000000u, 0xbf800000u); // 006d24
                    uint _t556 = asuint(fmad(asfloat(_t555), asfloat(v21), 1.0f)); // 006d2c
                    v22 = select(ex, _t555, v22);
                    v26 = select(ex, _t556, v26);
                    ex = m16; // 006d34
                    ex = and(m2, !ex); // 006d38
                    uint _t557 = asuint(fmad(asfloat(v13), asfloat(v19), asfloat(v27))); // 006d3c
                    uint _t558 = asuint(mul_legacy(asfloat(v13), asfloat(v19))); // 006d40
                    uint _t559 = asuint(fsub(1.0f, asfloat(v21))); // 006d44
                    uint _t560 = asuint(fsub(asfloat(_t557), asfloat(v22))); // 006d48
                    m0 = and(ex, (abs(asfloat(_t560)) < asfloat(_t558))); // 006d4c
                    uint _t561 = select(m0, _t559, 0x3f800000u); // 006d54
                    v21 = select(ex, _t559, v21);
                    v22 = select(ex, _t560, v22);
                    v26 = select(ex, _t561, v26);
                    v27 = select(ex, _t557, v27);
                    ex = m2; // 006d5c
                    v21 = asuint(fadd(asfloat(v28), asfloat(v24))); // 006d60
                    v22 = asuint(fadd(asfloat(v29), asfloat(v25))); // 006d64
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 006d68
                    v25 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 006d6c
                    s0 = 0x000001b6u; // 006d70
                    s1 = 0x00c00000u; // 006d74
                    s2 = 0x14000000u; // 006d7c
                    v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 006d80
                    v28 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v22))); // 006d88
                    s3 = 0x00000000u; // 006d90
                    v17 = (0x00000010u & v17); // 006d94
                    v7 = asuint(fadd(asfloat(v7), asfloat(v18))); // 006d98
                    v6 = asuint(mul_legacy(asfloat(v6), asfloat(v26))); // 006d9c
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v27), asfloat(v28)), 0.0f); v27 = asuint(t.x); } // 006da0
                    m0 = (0x00000000u == v17); // 006dac
                    v17 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 006db4
                    v18 = asuint(mul_legacy(asfloat(v19), asfloat(v11))); // 006db8
                    m2 = (0.0f > asfloat(v27)); // 006dc0
                    v27 = (0x7fffffffu & v27); // 006dc8
                    m16 = or(m0, m2); // 006dd0
                    v28 = select(m16, 0x3f800000u, 0x00000000u); // 006dd4
                    m16 = true; // 006ddc
                    v29 = asuint(mul_legacy(asfloat(v28), asfloat(v16))); // 006de0
                    v28 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 006de4
                    v19 = select(m2, v12, v29); // 006dec
                    ex = (0xffffffffu == v15); // 006df4
                    uint _t562 = asuint(fadd(asfloat(s51), 1.0f)); // 006dfc
                    uint _t563 = select(m2, v14, v20); // 006e04
                    m18 = ex; // 006e0c
                    uint _t564 = asuint(fsub(asfloat(_t562), asfloat(v27))); // 006e10
                    uint _t565 = asuint(fsub(asfloat(_t562), asfloat(v28))); // 006e14
                    uint _t566 = 0x3f800000u; // 006e18
                    uint _t567 = asuint(mul_legacy(asfloat(_t563), asfloat(_t564))); // 006e1c
                    v26 = select(ex, _t566, v26);
                    v29 = select(ex, _t567, v29);
                    v30 = select(ex, _t564, v30);
                    v31 = select(ex, _t565, v31);
                    ex = and(ex, (asfloat(_t565) < asfloat(_t567))); // 006e20
                    m2 = and(ex, (asfloat(v27) < asfloat(v28))); // 006e24
                    uint _t568 = select(m2, 0x00000000u, 0xbf800000u); // 006e2c
                    uint _t569 = asuint(fmad(asfloat(v19), asfloat(_t568), 1.0f)); // 006e34
                    v26 = select(ex, _t569, v26);
                    ex = m18; // 006e3c
                    ex = and(m16, !ex); // 006e40
                    uint _t570 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v28))); // 006e44
                    uint _t571 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 006e48
                    uint _t572 = asuint(fsub(1.0f, asfloat(v19))); // 006e4c
                    uint _t573 = asuint(fsub(asfloat(_t570), asfloat(v27))); // 006e50
                    m2 = and(ex, (abs(asfloat(_t573)) < asfloat(_t571))); // 006e54
                    uint _t574 = select(m2, _t572, 0x3f800000u); // 006e5c
                    v19 = select(ex, _t572, v19);
                    v26 = select(ex, _t574, v26);
                    v27 = select(ex, _t573, v27);
                    v28 = select(ex, _t570, v28);
                    ex = m16; // 006e64
                    v19 = asuint(fadd(asfloat(v21), asfloat(v24))); // 006e68
                    v21 = asuint(fadd(asfloat(v22), asfloat(v25))); // 006e6c
                    v22 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 006e70
                    v24 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 006e74
                    s16 = 0x000001b6u; // 006e78
                    s17 = 0x00c00000u; // 006e7c
                    s18 = 0x14000000u; // 006e84
                    v25 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 006e88
                    v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 006e90
                    s19 = 0x00000000u; // 006e98
                    v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 006e9c
                    v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 006ea0
                    v6 = asuint(mul_legacy(asfloat(v6), asfloat(v26))); // 006ea4
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v25), asfloat(v27)), 0.0f); v25 = asuint(t.x); } // 006ea8
                    v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 006eb4
                    m2 = (0.0f > asfloat(v25)); // 006ebc
                    v28 = (0x7fffffffu & v25); // 006ec4
                    m16 = or(m0, m2); // 006ecc
                    v27 = select(m16, 0x3f800000u, 0x00000000u); // 006ed0
                    m16 = true; // 006ed8
                    v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 006edc
                    v27 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 006ee0
                    v26 = select(m2, v12, v29); // 006ee8
                    ex = (0xffffffffu == v15); // 006ef0
                    uint _t575 = asuint(fadd(asfloat(s51), 1.0f)); // 006ef8
                    uint _t576 = select(m2, v14, v20); // 006f00
                    m18 = ex; // 006f08
                    uint _t577 = asuint(fsub(asfloat(_t575), asfloat(v28))); // 006f0c
                    uint _t578 = asuint(fsub(asfloat(_t575), asfloat(v27))); // 006f10
                    uint _t579 = 0x3f800000u; // 006f14
                    uint _t580 = asuint(mul_legacy(asfloat(_t576), asfloat(_t577))); // 006f18
                    v25 = select(ex, _t579, v25);
                    v29 = select(ex, _t580, v29);
                    v30 = select(ex, _t577, v30);
                    v31 = select(ex, _t578, v31);
                    ex = and(ex, (asfloat(_t578) < asfloat(_t580))); // 006f1c
                    m2 = and(ex, (asfloat(v28) < asfloat(v27))); // 006f20
                    uint _t581 = select(m2, 0x00000000u, 0xbf800000u); // 006f28
                    uint _t582 = asuint(fmad(asfloat(v26), asfloat(_t581), 1.0f)); // 006f30
                    v25 = select(ex, _t582, v25);
                    ex = m18; // 006f38
                    ex = and(m16, !ex); // 006f3c
                    uint _t583 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v27))); // 006f40
                    uint _t584 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 006f44
                    uint _t585 = asuint(fsub(1.0f, asfloat(v26))); // 006f48
                    uint _t586 = asuint(fsub(asfloat(_t583), asfloat(v28))); // 006f4c
                    m2 = and(ex, (abs(asfloat(_t586)) < asfloat(_t584))); // 006f50
                    uint _t587 = select(m2, _t585, 0x3f800000u); // 006f58
                    v25 = select(ex, _t587, v25);
                    v26 = select(ex, _t585, v26);
                    v27 = select(ex, _t586, v27);
                    ex = m16; // 006f60
                    v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 006f64
                    v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 006f68
                    v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 006f6c
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 006f70
                    s16 = 0x000001b6u; // 006f74
                    s17 = 0x00c00000u; // 006f78
                    s18 = 0x14000000u; // 006f80
                    v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 006f84
                    v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 006f8c
                    s19 = 0x00000000u; // 006f94
                    v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 006f98
                    v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 006f9c
                    v6 = asuint(mul_legacy(asfloat(v6), asfloat(v25))); // 006fa0
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 006fa4
                    v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 006fb0
                    v28 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 006fb4
                    m2 = (0.0f > asfloat(v26)); // 006fc0
                    m16 = or(m0, m2); // 006fc8
                    v27 = select(m16, 0x3f800000u, 0x00000000u); // 006fcc
                    m16 = true; // 006fd4
                    v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 006fd8
                    v27 = (0x7fffffffu & v26); // 006fdc
                    v26 = select(m2, v12, v29); // 006fe4
                    ex = (0xffffffffu == v15); // 006fec
                    uint _t588 = asuint(fadd(asfloat(s51), 1.0f)); // 006ff4
                    uint _t589 = select(m2, v14, v20); // 006ffc
                    m18 = ex; // 007004
                    uint _t590 = asuint(fsub(asfloat(_t588), asfloat(v27))); // 007008
                    uint _t591 = asuint(fsub(asfloat(_t588), asfloat(v28))); // 00700c
                    uint _t592 = 0x3f800000u; // 007010
                    uint _t593 = asuint(mul_legacy(asfloat(_t589), asfloat(_t590))); // 007014
                    v25 = select(ex, _t592, v25);
                    v29 = select(ex, _t593, v29);
                    v30 = select(ex, _t590, v30);
                    v31 = select(ex, _t591, v31);
                    ex = and(ex, (asfloat(_t591) < asfloat(_t593))); // 007018
                    m2 = and(ex, (asfloat(v27) < asfloat(v28))); // 00701c
                    uint _t594 = select(m2, 0x00000000u, 0xbf800000u); // 007024
                    uint _t595 = asuint(fmad(asfloat(v26), asfloat(_t594), 1.0f)); // 00702c
                    v25 = select(ex, _t595, v25);
                    ex = m18; // 007034
                    ex = and(m16, !ex); // 007038
                    uint _t596 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v28))); // 00703c
                    uint _t597 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 007040
                    uint _t598 = asuint(fsub(1.0f, asfloat(v26))); // 007044
                    uint _t599 = asuint(fsub(asfloat(_t596), asfloat(v27))); // 007048
                    m2 = and(ex, (abs(asfloat(_t599)) < asfloat(_t597))); // 00704c
                    uint _t600 = select(m2, _t598, 0x3f800000u); // 007054
                    v25 = select(ex, _t600, v25);
                    v26 = select(ex, _t598, v26);
                    v27 = select(ex, _t599, v27);
                    v28 = select(ex, _t596, v28);
                    ex = m16; // 00705c
                    v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 007060
                    v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 007064
                    v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 007068
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 00706c
                    s16 = 0x000001b6u; // 007070
                    s17 = 0x00c00000u; // 007074
                    s18 = 0x14000000u; // 00707c
                    v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 007080
                    v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 007088
                    s19 = 0x00000000u; // 007090
                    v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 007094
                    v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 007098
                    v6 = asuint(mul_legacy(asfloat(v6), asfloat(v25))); // 00709c
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v27 = asuint(t.x); } // 0070a0
                    v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 0070ac
                    m2 = (0.0f > asfloat(v27)); // 0070b4
                    v28 = (0x7fffffffu & v27); // 0070bc
                    m16 = or(m0, m2); // 0070c4
                    v26 = select(m16, 0x3f800000u, 0x00000000u); // 0070c8
                    m16 = true; // 0070d0
                    v29 = asuint(mul_legacy(asfloat(v26), asfloat(v16))); // 0070d4
                    v26 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 0070d8
                    v27 = select(m2, v12, v29); // 0070e0
                    ex = (0xffffffffu == v15); // 0070e8
                    uint _t601 = asuint(fadd(asfloat(s51), 1.0f)); // 0070f0
                    uint _t602 = select(m2, v14, v20); // 0070f8
                    m18 = ex; // 007100
                    uint _t603 = asuint(fsub(asfloat(_t601), asfloat(v28))); // 007104
                    uint _t604 = asuint(fsub(asfloat(_t601), asfloat(v26))); // 007108
                    uint _t605 = 0x3f800000u; // 00710c
                    uint _t606 = asuint(mul_legacy(asfloat(_t602), asfloat(_t603))); // 007110
                    v25 = select(ex, _t605, v25);
                    v29 = select(ex, _t606, v29);
                    v30 = select(ex, _t603, v30);
                    v31 = select(ex, _t604, v31);
                    ex = and(ex, (asfloat(_t604) < asfloat(_t606))); // 007114
                    m2 = and(ex, (asfloat(v28) < asfloat(v26))); // 007118
                    uint _t607 = select(m2, 0x00000000u, 0xbf800000u); // 007120
                    uint _t608 = asuint(fmad(asfloat(v27), asfloat(_t607), 1.0f)); // 007128
                    v25 = select(ex, _t608, v25);
                    ex = m18; // 007130
                    ex = and(m16, !ex); // 007134
                    uint _t609 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v26))); // 007138
                    uint _t610 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 00713c
                    uint _t611 = asuint(fsub(1.0f, asfloat(v27))); // 007140
                    uint _t612 = asuint(fsub(asfloat(_t609), asfloat(v28))); // 007144
                    m2 = and(ex, (abs(asfloat(_t612)) < asfloat(_t610))); // 007148
                    uint _t613 = select(m2, _t611, 0x3f800000u); // 007150
                    v25 = select(ex, _t613, v25);
                    v26 = select(ex, _t612, v26);
                    v27 = select(ex, _t611, v27);
                    ex = m16; // 007158
                    v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 00715c
                    v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 007160
                    v22 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 007164
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 007168
                    s16 = 0x000001b6u; // 00716c
                    s17 = 0x00c00000u; // 007170
                    s18 = 0x14000000u; // 007178
                    v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v19))); // 00717c
                    v27 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 007184
                    s19 = 0x00000000u; // 00718c
                    v7 = asuint(fadd(asfloat(v7), asfloat(v17))); // 007190
                    v17 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 007194
                    v6 = asuint(mul_legacy(asfloat(v6), asfloat(v25))); // 007198
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v27 = asuint(t.x); } // 00719c
                    v18 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 0071a8
                    m2 = (0.0f > asfloat(v27)); // 0071b0
                    v28 = (0x7fffffffu & v27); // 0071b8
                    m16 = or(m0, m2); // 0071c0
                    v26 = select(m16, 0x3f800000u, 0x00000000u); // 0071c4
                    m16 = true; // 0071cc
                    v29 = asuint(mul_legacy(asfloat(v26), asfloat(v16))); // 0071d0
                    v26 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v7))); // 0071d4
                    v25 = select(m2, v12, v29); // 0071dc
                    ex = (0xffffffffu == v15); // 0071e4
                    uint _t614 = asuint(fadd(asfloat(s51), 1.0f)); // 0071ec
                    uint _t615 = select(m2, v14, v20); // 0071f4
                    m18 = ex; // 0071fc
                    uint _t616 = asuint(fsub(asfloat(_t614), asfloat(v28))); // 007200
                    uint _t617 = asuint(fsub(asfloat(_t614), asfloat(v26))); // 007204
                    uint _t618 = 0x3f800000u; // 007208
                    uint _t619 = asuint(mul_legacy(asfloat(_t615), asfloat(_t616))); // 00720c
                    v27 = select(ex, _t618, v27);
                    v29 = select(ex, _t619, v29);
                    v30 = select(ex, _t616, v30);
                    v31 = select(ex, _t617, v31);
                    ex = and(ex, (asfloat(_t617) < asfloat(_t619))); // 007210
                    m2 = and(ex, (asfloat(v28) < asfloat(v26))); // 007214
                    uint _t620 = select(m2, 0x00000000u, 0xbf800000u); // 00721c
                    uint _t621 = asuint(fmad(asfloat(v25), asfloat(_t620), 1.0f)); // 007224
                    v26 = select(ex, _t620, v26);
                    v27 = select(ex, _t621, v27);
                    ex = m18; // 00722c
                    ex = and(m16, !ex); // 007230
                    uint _t622 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v26))); // 007234
                    uint _t623 = asuint(mul_legacy(asfloat(v13), asfloat(v18))); // 007238
                    uint _t624 = asuint(fsub(1.0f, asfloat(v25))); // 00723c
                    uint _t625 = asuint(fsub(asfloat(_t622), asfloat(v28))); // 007240
                    m2 = and(ex, (abs(asfloat(_t625)) < asfloat(_t623))); // 007244
                    uint _t626 = select(m2, _t624, 0x3f800000u); // 00724c
                    v25 = select(ex, _t624, v25);
                    v26 = select(ex, _t625, v26);
                    v27 = select(ex, _t626, v27);
                    ex = m16; // 007254
                    v21 = asuint(fadd(asfloat(v21), asfloat(v24))); // 007258
                    v24 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 00725c
                    v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 007260
                    v25 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 007264
                    s16 = 0x000001b6u; // 007268
                    s17 = 0x00c00000u; // 00726c
                    v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v21))); // 007274
                    s18 = 0x14000000u; // 00727c
                    v22 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v19))); // 007280
                    s19 = 0x00000000u; // 007288
                    v6 = asuint(mul_legacy(asfloat(v6), asfloat(v27))); // 00728c
                    v27 = asuint(mul_legacy(asfloat(v18), asfloat(v11))); // 007290
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v22), asfloat(v26)), 0.0f); v28 = asuint(t.x); } // 007294
                    v22 = asuint(fadd(asfloat(v7), asfloat(v17))); // 0072a0
                    v26 = asuint(mul_legacy(asfloat(v17), asfloat(v11))); // 0072a4
                    v17 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v22))); // 0072a8
                    m2 = (0.0f > asfloat(v28)); // 0072b4
                    v18 = (0x7fffffffu & v28); // 0072bc
                    m16 = or(m0, m2); // 0072c4
                    v29 = select(m16, 0x3f800000u, 0x00000000u); // 0072c8
                    m16 = true; // 0072d0
                    v7 = asuint(mul_legacy(asfloat(v29), asfloat(v16))); // 0072d4
                    v7 = select(m2, v12, v7); // 0072d8
                    ex = (0xffffffffu == v15); // 0072e0
                    uint _t627 = asuint(fadd(asfloat(s51), 1.0f)); // 0072e8
                    uint _t628 = select(m2, v14, v20); // 0072f0
                    m18 = ex; // 0072f8
                    uint _t629 = asuint(fsub(asfloat(_t627), asfloat(v18))); // 0072fc
                    uint _t630 = asuint(fsub(asfloat(_t627), asfloat(v17))); // 007300
                    uint _t631 = 0x3f800000u; // 007304
                    uint _t632 = asuint(mul_legacy(asfloat(_t628), asfloat(_t629))); // 007308
                    v28 = select(ex, _t631, v28);
                    v29 = select(ex, _t632, v29);
                    v30 = select(ex, _t629, v30);
                    v31 = select(ex, _t630, v31);
                    ex = and(ex, (asfloat(_t630) < asfloat(_t632))); // 00730c
                    m2 = and(ex, (asfloat(v18) < asfloat(v17))); // 007310
                    uint _t633 = select(m2, 0x00000000u, 0xbf800000u); // 007318
                    uint _t634 = asuint(fmad(asfloat(v7), asfloat(_t633), 1.0f)); // 007320
                    v17 = select(ex, _t633, v17);
                    v28 = select(ex, _t634, v28);
                    ex = m18; // 007328
                    ex = and(m16, !ex); // 00732c
                    uint _t635 = asuint(fmad(asfloat(v13), asfloat(v27), asfloat(v17))); // 007330
                    uint _t636 = asuint(mul_legacy(asfloat(v13), asfloat(v27))); // 007334
                    uint _t637 = asuint(fsub(1.0f, asfloat(v7))); // 007338
                    uint _t638 = asuint(fsub(asfloat(_t635), asfloat(v18))); // 00733c
                    m2 = and(ex, (abs(asfloat(_t638)) < asfloat(_t636))); // 007340
                    uint _t639 = select(m2, _t637, 0x3f800000u); // 007348
                    v7 = select(ex, _t637, v7);
                    v17 = select(ex, _t638, v17);
                    v28 = select(ex, _t639, v28);
                    ex = m16; // 007350
                    v17 = asuint(fadd(asfloat(v19), asfloat(v25))); // 007354
                    v7 = asuint(fadd(asfloat(v21), asfloat(v24))); // 007358
                    v18 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 00735c
                    v19 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 007360
                    s16 = 0x000001b6u; // 007364
                    s17 = 0x00c00000u; // 007368
                    s18 = 0x14000000u; // 007370
                    v24 = asuint(fmad(asfloat(v18), asfloat(v23), asfloat(v7))); // 007374
                    v21 = asuint(fmad(asfloat(v19), asfloat(v23), asfloat(v17))); // 00737c
                    s19 = 0x00000000u; // 007384
                    v22 = asuint(fadd(asfloat(v22), asfloat(v26))); // 007388
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v21), asfloat(v24)), 0.0f); v25 = asuint(t.x); } // 00738c
                    v24 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 007398
                    v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v22))); // 00739c
                    m2 = (0.0f > asfloat(v25)); // 0073a8
                    m16 = or(m0, m2); // 0073b0
                    v21 = select(m16, 0x3f800000u, 0x00000000u); // 0073b4
                    m16 = true; // 0073bc
                    v29 = asuint(mul_legacy(asfloat(v21), asfloat(v16))); // 0073c0
                    v21 = asuint(mul_legacy(asfloat(v6), asfloat(v28))); // 0073c4
                    v6 = asuint(mul_legacy(asfloat(v27), asfloat(v11))); // 0073c8
                    v27 = (0x7fffffffu & v25); // 0073cc
                    v25 = select(m2, v12, v29); // 0073d4
                    ex = (0xffffffffu == v15); // 0073dc
                    uint _t640 = asuint(fadd(asfloat(s51), 1.0f)); // 0073e4
                    uint _t641 = select(m2, v14, v20); // 0073ec
                    m18 = ex; // 0073f4
                    uint _t642 = asuint(fsub(asfloat(_t640), asfloat(v27))); // 0073f8
                    uint _t643 = asuint(fsub(asfloat(_t640), asfloat(v26))); // 0073fc
                    uint _t644 = 0x3f800000u; // 007400
                    uint _t645 = asuint(mul_legacy(asfloat(_t641), asfloat(_t642))); // 007404
                    v28 = select(ex, _t644, v28);
                    v29 = select(ex, _t645, v29);
                    v30 = select(ex, _t642, v30);
                    v31 = select(ex, _t643, v31);
                    ex = and(ex, (asfloat(_t643) < asfloat(_t645))); // 007408
                    m2 = and(ex, (asfloat(v27) < asfloat(v26))); // 00740c
                    uint _t646 = select(m2, 0x00000000u, 0xbf800000u); // 007414
                    uint _t647 = asuint(fmad(asfloat(v25), asfloat(_t646), 1.0f)); // 00741c
                    v26 = select(ex, _t646, v26);
                    v28 = select(ex, _t647, v28);
                    ex = m18; // 007424
                    ex = and(m16, !ex); // 007428
                    uint _t648 = asuint(fmad(asfloat(v13), asfloat(v6), asfloat(v26))); // 00742c
                    uint _t649 = asuint(mul_legacy(asfloat(v13), asfloat(v6))); // 007430
                    uint _t650 = asuint(fsub(1.0f, asfloat(v25))); // 007434
                    uint _t651 = asuint(fsub(asfloat(_t648), asfloat(v27))); // 007438
                    m2 = and(ex, (abs(asfloat(_t651)) < asfloat(_t649))); // 00743c
                    uint _t652 = select(m2, _t650, 0x3f800000u); // 007444
                    v25 = select(ex, _t650, v25);
                    v26 = select(ex, _t651, v26);
                    v28 = select(ex, _t652, v28);
                    ex = m16; // 00744c
                    v23 = asuint(mul_legacy(asfloat(v11), asfloat(v23))); // 007450
                    s16 = 0x000001b6u; // 007454
                    s17 = 0x00c00000u; // 007458
                    s18 = 0x14000000u; // 007460
                    s19 = 0x00000000u; // 007464
                    v18 = asuint(fmad(asfloat(v23), asfloat(v18), asfloat(v18))); // 007468
                    v19 = asuint(fmad(asfloat(v23), asfloat(v19), asfloat(v19))); // 00746c
                    v24 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v24))); // 007470
                    v21 = asuint(mul_legacy(asfloat(v21), asfloat(v28))); // 007474
                    v18 = asuint(fadd(asfloat(v18), asfloat(v7))); // 007478
                    v17 = asuint(fadd(asfloat(v19), asfloat(v17))); // 00747c
                    v7 = asuint(fadd(asfloat(v24), asfloat(v22))); // 007480
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v17), asfloat(v18)), 0.0f); v17 = asuint(t.x); } // 007484
                    m16 = true; // 007490
                    m2 = (0.0f > asfloat(v17)); // 007498
                    v17 = (0x7fffffffu & v17); // 0074a0
                    m0 = or(m0, m2); // 0074a8
                    v18 = select(m0, 0x3f800000u, 0x00000000u); // 0074ac
                    v19 = asuint(mul_legacy(asfloat(v18), asfloat(v16))); // 0074b4
                    v12 = select(m2, v12, v19); // 0074b8
                    ex = (0xffffffffu == v15); // 0074c0
                    uint _t653 = asuint(fadd(asfloat(s51), 1.0f)); // 0074c8
                    uint _t654 = select(m2, v14, v20); // 0074d0
                    m2 = ex; // 0074d8
                    uint _t655 = asuint(fsub(asfloat(_t653), asfloat(v17))); // 0074dc
                    uint _t656 = asuint(fsub(asfloat(_t653), asfloat(v7))); // 0074e0
                    uint _t657 = 0x3f800000u; // 0074e4
                    uint _t658 = asuint(mul_legacy(asfloat(_t654), asfloat(_t655))); // 0074e8
                    v6 = select(ex, _t657, v6);
                    v14 = select(ex, _t658, v14);
                    v15 = select(ex, _t655, v15);
                    v16 = select(ex, _t656, v16);
                    ex = and(ex, (asfloat(_t656) < asfloat(_t658))); // 0074ec
                    m0 = and(ex, (asfloat(v17) < asfloat(v7))); // 0074f0
                    uint _t659 = select(m0, 0x00000000u, 0xbf800000u); // 0074f8
                    uint _t660 = asuint(fmad(asfloat(v12), asfloat(_t659), 1.0f)); // 007500
                    v6 = select(ex, _t660, v6);
                    ex = m2; // 007508
                    ex = and(m16, !ex); // 00750c
                    uint _t661 = asuint(mul_legacy(asfloat(v6), asfloat(v11))); // 007510
                    uint _t662 = asuint(fsub(1.0f, asfloat(v12))); // 007514
                    uint _t663 = asuint(fmad(asfloat(v13), asfloat(_t661), asfloat(v7))); // 007518
                    uint _t664 = asuint(mul_legacy(asfloat(v13), asfloat(_t661))); // 00751c
                    uint _t665 = asuint(fsub(asfloat(_t663), asfloat(v17))); // 007520
                    m0 = and(ex, (abs(asfloat(_t665)) < asfloat(_t664))); // 007524
                    uint _t666 = select(m0, _t662, 0x3f800000u); // 00752c
                    v6 = select(ex, _t666, v6);
                    v7 = select(ex, _t665, v7);
                    v11 = select(ex, _t662, v11);
                    ex = m16; // 007534
                    v6 = asuint(mul_legacy(asfloat(v21), asfloat(v6))); // 007538
                }
                ex = and(m6, !ex); // 00753c
                b_7540 = ex; // 007540
                if (b_7540) {
                    m0 = true; // 007544
                    ex = (0xffffffffu == v15); // 007548
                    uint _t667 = asuint(fadd(asfloat(s51), 1.0f)); // 007550
                    uint _t668 = select(vcc, v14, v20); // 007558
                    m2 = ex; // 00755c
                    uint _t669 = asuint(fsub(asfloat(_t667), asfloat(v28))); // 007560
                    uint _t670 = asuint(fsub(asfloat(_t667), asfloat(v27))); // 007564
                    uint _t671 = 0x3f800000u; // 007568
                    uint _t672 = asuint(mul_legacy(asfloat(_t668), asfloat(_t669))); // 00756c
                    v17 = select(ex, _t671, v17);
                    v30 = select(ex, _t672, v30);
                    v31 = select(ex, _t669, v31);
                    v32 = select(ex, _t670, v32);
                    ex = and(ex, (asfloat(_t670) < asfloat(_t672))); // 007570
                    vcc = and(ex, (asfloat(v28) < asfloat(v27))); // 007574
                    uint _t673 = select(vcc, 0x00000000u, 0xbf800000u); // 007578
                    uint _t674 = asuint(fmad(asfloat(_t673), asfloat(v29), 1.0f)); // 007580
                    v17 = select(ex, _t674, v17);
                    ex = m2; // 007588
                    ex = and(m0, !ex); // 00758c
                    uint _t675 = asuint(fmad(asfloat(v13), asfloat(v22), asfloat(v27))); // 007590
                    uint _t676 = asuint(mul_legacy(asfloat(v13), asfloat(v22))); // 007594
                    uint _t677 = asuint(fsub(asfloat(_t675), asfloat(v28))); // 007598
                    uint _t678 = asuint(fsub(1.0f, asfloat(v29))); // 00759c
                    vcc = and(ex, (abs(asfloat(_t677)) < asfloat(_t676))); // 0075a0
                    uint _t679 = select(vcc, _t678, 0x3f800000u); // 0075a8
                    v17 = select(ex, _t679, v17);
                    v27 = select(ex, _t677, v27);
                    v28 = select(ex, _t678, v28);
                    ex = m0; // 0075ac
                    v7 = asuint(fadd(asfloat(v7), asfloat(v26))); // 0075b0
                    v27 = asuint(fadd(asfloat(v6), asfloat(v24))); // 0075b4
                    v28 = asuint(mul_legacy(asfloat(v24), asfloat(v11))); // 0075b8
                    v26 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 0075bc
                    s0 = 0x000001b6u; // 0075c0
                    s1 = 0x00c00000u; // 0075c4
                    s2 = 0x14000000u; // 0075cc
                    v24 = asuint(fmad(asfloat(v28), asfloat(v23), asfloat(v27))); // 0075d0
                    v6 = asuint(fmad(asfloat(v26), asfloat(v23), asfloat(v7))); // 0075d8
                    s3 = 0x00000000u; // 0075e0
                    v29 = asuint(mul_legacy(asfloat(v21), asfloat(v11))); // 0075e4
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v6), asfloat(v24)), 0.0f); v30 = asuint(t.x); } // 0075e8
                    v24 = asuint(fadd(asfloat(v25), asfloat(v21))); // 0075f4
                    v6 = asuint(mul_legacy(asfloat(v22), asfloat(v11))); // 0075f8
                    m0 = true; // 0075fc
                    v25 = asuint(fmad(asfloat(v29), asfloat(v23), asfloat(v24))); // 007600
                    vcc = (0.0f > asfloat(v30)); // 00760c
                    v22 = (0x7fffffffu & v30); // 007610
                    v21 = select(vcc, v12, v16); // 007618
                    ex = (0xffffffffu == v15); // 00761c
                    uint _t680 = asuint(fadd(asfloat(s51), 1.0f)); // 007624
                    uint _t681 = select(vcc, v14, v20); // 00762c
                    m2 = ex; // 007630
                    uint _t682 = asuint(fsub(asfloat(_t680), asfloat(v22))); // 007634
                    uint _t683 = asuint(fsub(asfloat(_t680), asfloat(v25))); // 007638
                    uint _t684 = 0x3f800000u; // 00763c
                    uint _t685 = asuint(mul_legacy(asfloat(_t681), asfloat(_t682))); // 007640
                    v30 = select(ex, _t684, v30);
                    v31 = select(ex, _t685, v31);
                    v32 = select(ex, _t682, v32);
                    v33 = select(ex, _t683, v33);
                    ex = and(ex, (asfloat(_t683) < asfloat(_t685))); // 007644
                    vcc = and(ex, (asfloat(v22) < asfloat(v25))); // 007648
                    uint _t686 = select(vcc, 0x00000000u, 0xbf800000u); // 00764c
                    uint _t687 = asuint(fmad(asfloat(_t686), asfloat(v21), 1.0f)); // 007654
                    v22 = select(ex, _t686, v22);
                    v30 = select(ex, _t687, v30);
                    ex = m2; // 00765c
                    ex = and(m0, !ex); // 007660
                    uint _t688 = asuint(fmad(asfloat(v13), asfloat(v6), asfloat(v25))); // 007664
                    uint _t689 = asuint(mul_legacy(asfloat(v13), asfloat(v6))); // 007668
                    uint _t690 = asuint(fsub(1.0f, asfloat(v21))); // 00766c
                    uint _t691 = asuint(fsub(asfloat(_t688), asfloat(v22))); // 007670
                    vcc = and(ex, (abs(asfloat(_t691)) < asfloat(_t689))); // 007674
                    uint _t692 = select(vcc, _t690, 0x3f800000u); // 00767c
                    v21 = select(ex, _t690, v21);
                    v22 = select(ex, _t691, v22);
                    v25 = select(ex, _t688, v25);
                    v30 = select(ex, _t692, v30);
                    ex = m0; // 007680
                    v21 = asuint(fadd(asfloat(v27), asfloat(v28))); // 007684
                    v27 = asuint(mul_legacy(asfloat(v28), asfloat(v11))); // 007688
                    v7 = asuint(fadd(asfloat(v7), asfloat(v26))); // 00768c
                    v25 = asuint(mul_legacy(asfloat(v26), asfloat(v11))); // 007690
                    s0 = 0x000001b6u; // 007694
                    s1 = 0x00c00000u; // 007698
                    v26 = asuint(fmad(asfloat(v27), asfloat(v23), asfloat(v21))); // 0076a0
                    s2 = 0x14000000u; // 0076a8
                    v22 = asuint(fmad(asfloat(v25), asfloat(v23), asfloat(v7))); // 0076ac
                    s3 = 0x00000000u; // 0076b4
                    v28 = asuint(mul_legacy(asfloat(v29), asfloat(v11))); // 0076b8
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v22), asfloat(v26)), 0.0f); v26 = asuint(t.x); } // 0076bc
                    v22 = asuint(fadd(asfloat(v24), asfloat(v29))); // 0076c8
                    v24 = asuint(mul_legacy(asfloat(v30), asfloat(v17))); // 0076cc
                    v29 = asuint(mul_legacy(asfloat(v6), asfloat(v11))); // 0076d0
                    m0 = true; // 0076d4
                    v17 = asuint(fmad(asfloat(v28), asfloat(v23), asfloat(v22))); // 0076d8
                    vcc = (0.0f > asfloat(v26)); // 0076e4
                    v26 = (0x7fffffffu & v26); // 0076e8
                    v6 = select(vcc, v12, v16); // 0076f0
                    ex = (0xffffffffu == v15); // 0076f4
                    uint _t693 = asuint(fadd(asfloat(s51), 1.0f)); // 0076fc
                    uint _t694 = select(vcc, v14, v20); // 007704
                    m2 = ex; // 007708
                    uint _t695 = asuint(fsub(asfloat(_t693), asfloat(v26))); // 00770c
                    uint _t696 = asuint(fsub(asfloat(_t693), asfloat(v17))); // 007710
                    uint _t697 = 0x3f800000u; // 007714
                    uint _t698 = asuint(mul_legacy(asfloat(_t694), asfloat(_t695))); // 007718
                    v30 = select(ex, _t697, v30);
                    v31 = select(ex, _t698, v31);
                    v32 = select(ex, _t695, v32);
                    v33 = select(ex, _t696, v33);
                    ex = and(ex, (asfloat(_t696) < asfloat(_t698))); // 00771c
                    vcc = and(ex, (asfloat(v26) < asfloat(v17))); // 007720
                    uint _t699 = select(vcc, 0x00000000u, 0xbf800000u); // 007724
                    uint _t700 = asuint(fmad(asfloat(_t699), asfloat(v6), 1.0f)); // 00772c
                    v17 = select(ex, _t699, v17);
                    v30 = select(ex, _t700, v30);
                    ex = m2; // 007734
                    ex = and(m0, !ex); // 007738
                    uint _t701 = asuint(fmad(asfloat(v13), asfloat(v29), asfloat(v17))); // 00773c
                    uint _t702 = asuint(mul_legacy(asfloat(v13), asfloat(v29))); // 007740
                    uint _t703 = asuint(fsub(1.0f, asfloat(v6))); // 007744
                    uint _t704 = asuint(fsub(asfloat(_t701), asfloat(v26))); // 007748
                    vcc = and(ex, (abs(asfloat(_t704)) < asfloat(_t702))); // 00774c
                    uint _t705 = select(vcc, _t703, 0x3f800000u); // 007754
                    v6 = select(ex, _t703, v6);
                    v17 = select(ex, _t704, v17);
                    v30 = select(ex, _t705, v30);
                    ex = m0; // 007758
                    v6 = asuint(fadd(asfloat(v7), asfloat(v25))); // 00775c
                    v26 = asuint(fadd(asfloat(v21), asfloat(v27))); // 007760
                    v7 = asuint(mul_legacy(asfloat(v25), asfloat(v11))); // 007764
                    v17 = asuint(mul_legacy(asfloat(v27), asfloat(v11))); // 007768
                    s0 = 0x000001b6u; // 00776c
                    s1 = 0x00c00000u; // 007770
                    s2 = 0x14000000u; // 007778
                    v21 = asuint(fmad(asfloat(v7), asfloat(v23), asfloat(v6))); // 00777c
                    v25 = asuint(fmad(asfloat(v17), asfloat(v23), asfloat(v26))); // 007784
                    s3 = 0x00000000u; // 00778c
                    v27 = asuint(mul_legacy(asfloat(v24), asfloat(v30))); // 007790
                    v24 = asuint(mul_legacy(asfloat(v29), asfloat(v11))); // 007794
                    { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v21), asfloat(v25)), 0.0f); v25 = asuint(t.x); } // 007798
                    v21 = asuint(fadd(asfloat(v22), asfloat(v28))); // 0077a4
                    v22 = asuint(mul_legacy(asfloat(v28), asfloat(v11))); // 0077a8
                    m0 = true; // 0077ac
                    v30 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v21))); // 0077b0
                    vcc = (0.0f > asfloat(v25)); // 0077bc
                    v29 = (0x7fffffffu & v25); // 0077c0
                    v25 = select(vcc, v12, v16); // 0077c8
                    ex = (0xffffffffu == v15); // 0077cc
                    uint _t706 = asuint(fadd(asfloat(s51), 1.0f)); // 0077d4
                    uint _t707 = select(vcc, v14, v20); // 0077dc
                    m2 = ex; // 0077e0
                    uint _t708 = asuint(fsub(asfloat(_t706), asfloat(v29))); // 0077e4
                    uint _t709 = asuint(fsub(asfloat(_t706), asfloat(v30))); // 0077e8
                    uint _t710 = 0x3f800000u; // 0077ec
                    uint _t711 = asuint(mul_legacy(asfloat(_t707), asfloat(_t708))); // 0077f0
                    v28 = select(ex, _t710, v28);
                    v31 = select(ex, _t711, v31);
                    v32 = select(ex, _t708, v32);
                    v33 = select(ex, _t709, v33);
                    ex = and(ex, (asfloat(_t709) < asfloat(_t711))); // 0077f4
                    vcc = and(ex, (asfloat(v29) < asfloat(v30))); // 0077f8
                    uint _t712 = select(vcc, 0x00000000u, 0xbf800000u); // 0077fc
                    uint _t713 = asuint(fmad(asfloat(_t712), asfloat(v25), 1.0f)); // 007804
                    v28 = select(ex, _t713, v28);
                    ex = m2; // 00780c
                    ex = and(m0, !ex); // 007810
                    uint _t714 = asuint(fmad(asfloat(v13), asfloat(v24), asfloat(v30))); // 007814
                    uint _t715 = asuint(mul_legacy(asfloat(v13), asfloat(v24))); // 007818
                    uint _t716 = asuint(fsub(1.0f, asfloat(v25))); // 00781c
                    uint _t717 = asuint(fsub(asfloat(_t714), asfloat(v29))); // 007820
                    vcc = and(ex, (abs(asfloat(_t717)) < asfloat(_t715))); // 007824
                    uint _t718 = select(vcc, _t716, 0x3f800000u); // 00782c
                    v25 = select(ex, _t716, v25);
                    v28 = select(ex, _t718, v28);
                    v29 = select(ex, _t717, v29);
                    v30 = select(ex, _t714, v30);
                    ex = m0; // 007830
                    v25 = asuint(fadd(asfloat(v6), asfloat(v7))); // 00783c
                    v26 = asuint(fadd(asfloat(v26), asfloat(v17))); // 007840
                    s0 = 0x000001b6u; // 007844
                    s1 = 0x00c00000u; // 007848
                    s2 = 0x14000000u; // 007850
                    v6 = asuint(fsub(asfloat(v18), asfloat(v25))); // 007854
                    v18 = asuint(fsub(asfloat(v19), asfloat(v26))); // 007858
                    s3 = 0x00000000u; // 00785c
                    v19 = asuint(fmad(asfloat(v6), asfloat(v23), asfloat(v25))); // 007860
                    v18 = asuint(fmad(asfloat(v18), asfloat(v23), asfloat(v26))); // 007868
                    { float4 t = tex(s_0_540).SampleLevel(samp_4, float2(asfloat(v19), asfloat(v18)), 0.0f); v6 = asuint(t.x); } // 007874
                    vcc = (0.0f > asfloat(v6)); // 007884
                    v6 = asuint(mul_legacy(asfloat(v27), asfloat(v28))); // 007888
                    if (vcc) wave_flags[12u + (gi >> 6u)] = 1u; // 00788c
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync(); // 00788c console 64-lane s_bcnt1
    if (b_7540) {
        scc = (wave_flags[12u + (gi >> 6u)] != 0u); // 00788c
        if (scc) { // 007890
            v27 = asuint(fmul(asfloat(v11), asfloat(v17))); // 007894
            v28 = asuint(fmul(asfloat(v11), asfloat(v7))); // 007898
            v19 = asuint(fadd(asfloat(v21), asfloat(v22))); // 00789c
            v21 = asuint(fmul(asfloat(v11), asfloat(v22))); // 0078a0
            v18 = asuint(fmad(asfloat(v27), asfloat(v23), asfloat(v26))); // 0078a4
            v17 = asuint(fmad(asfloat(v28), asfloat(v23), asfloat(v25))); // 0078ac
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v17), asfloat(v18)), 0.0f); v17 = asuint(t.x); } // 0078b4
            v18 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 0078bc
            m0 = true; // 0078c4
            vcc = (0.0f > asfloat(v17)); // 0078cc
            v22 = (0x7fffffffu & v17); // 0078d0
            v7 = select(vcc, 0x3f800000u, 0x00000000u); // 0078d8
            v29 = asuint(mul_legacy(asfloat(v7), asfloat(v16))); // 0078e0
            v7 = asuint(fmul(asfloat(v11), asfloat(v24))); // 0078e4
            v17 = select(vcc, v12, v29); // 0078e8
            ex = (0xffffffffu == v15); // 0078ec
            uint _t719 = asuint(fadd(asfloat(s51), 1.0f)); // 0078f4
            uint _t720 = select(vcc, v14, v20); // 0078fc
            m2 = ex; // 007900
            uint _t721 = asuint(fsub(asfloat(_t719), asfloat(v22))); // 007904
            uint _t722 = asuint(fsub(asfloat(_t719), asfloat(v18))); // 007908
            uint _t723 = asuint(mul_legacy(asfloat(_t720), asfloat(_t721))); // 00790c
            uint _t724 = 0x3f800000u; // 007910
            v24 = select(ex, _t722, v24);
            v29 = select(ex, _t724, v29);
            v30 = select(ex, _t723, v30);
            ex = and(ex, (asfloat(_t722) < asfloat(_t723))); // 007914
            vcc = and(ex, (asfloat(v22) < asfloat(v18))); // 007918
            uint _t725 = select(vcc, 0x00000000u, 0xbf800000u); // 00791c
            uint _t726 = asuint(fmad(asfloat(v17), asfloat(_t725), 1.0f)); // 007924
            v18 = select(ex, _t725, v18);
            v29 = select(ex, _t726, v29);
            ex = m2; // 00792c
            ex = and(m0, !ex); // 007930
            uint _t727 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v18))); // 007934
            uint _t728 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 007938
            uint _t729 = asuint(fsub(1.0f, asfloat(v17))); // 00793c
            uint _t730 = asuint(fsub(asfloat(_t727), asfloat(v22))); // 007940
            vcc = and(ex, (abs(asfloat(_t730)) < asfloat(_t728))); // 007944
            uint _t731 = select(vcc, _t729, 0x3f800000u); // 00794c
            v17 = select(ex, _t729, v17);
            v18 = select(ex, _t730, v18);
            v24 = select(ex, _t728, v24);
            v29 = select(ex, _t731, v29);
            ex = m0; // 007950
            v17 = asuint(fadd(asfloat(v25), asfloat(v28))); // 007954
            v24 = asuint(fmul(asfloat(v11), asfloat(v28))); // 007958
            v18 = asuint(fadd(asfloat(v26), asfloat(v27))); // 00795c
            v22 = asuint(fmul(asfloat(v11), asfloat(v27))); // 007960
            s0 = 0x000001b6u; // 007964
            s1 = 0x00c00000u; // 007968
            v25 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 007970
            s2 = 0x14000000u; // 007978
            v26 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 00797c
            s3 = 0x00000000u; // 007984
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 007988
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 00798c
            v6 = asuint(mul_legacy(asfloat(v29), asfloat(v6))); // 007990
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v25), asfloat(v26)), 0.0f); v25 = asuint(t.x); } // 007994
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 0079a0
            m0 = true; // 0079a4
            vcc = (0.0f > asfloat(v25)); // 0079ac
            v28 = (0x7fffffffu & v25); // 0079b0
            v26 = select(vcc, 0x3f800000u, 0x00000000u); // 0079b8
            v27 = asuint(mul_legacy(asfloat(v26), asfloat(v16))); // 0079c0
            v26 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 0079c4
            v27 = select(vcc, v12, v27); // 0079cc
            ex = (0xffffffffu == v15); // 0079d0
            uint _t732 = asuint(fadd(asfloat(s51), 1.0f)); // 0079d8
            uint _t733 = select(vcc, v14, v20); // 0079e0
            m2 = ex; // 0079e4
            uint _t734 = asuint(fsub(asfloat(_t732), asfloat(v28))); // 0079e8
            uint _t735 = asuint(fsub(asfloat(_t732), asfloat(v26))); // 0079ec
            uint _t736 = 0x3f800000u; // 0079f0
            uint _t737 = asuint(mul_legacy(asfloat(_t733), asfloat(_t734))); // 0079f4
            v25 = select(ex, _t736, v25);
            v29 = select(ex, _t737, v29);
            v30 = select(ex, _t734, v30);
            v31 = select(ex, _t735, v31);
            ex = and(ex, (asfloat(_t735) < asfloat(_t737))); // 0079f8
            vcc = and(ex, (asfloat(v28) < asfloat(v26))); // 0079fc
            uint _t738 = select(vcc, 0x00000000u, 0xbf800000u); // 007a00
            uint _t739 = asuint(fmad(asfloat(v27), asfloat(_t738), 1.0f)); // 007a08
            v25 = select(ex, _t739, v25);
            ex = m2; // 007a10
            ex = and(m0, !ex); // 007a14
            uint _t740 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v26))); // 007a18
            uint _t741 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 007a1c
            uint _t742 = asuint(fsub(1.0f, asfloat(v27))); // 007a20
            uint _t743 = asuint(fsub(asfloat(_t740), asfloat(v28))); // 007a24
            vcc = and(ex, (abs(asfloat(_t743)) < asfloat(_t741))); // 007a28
            uint _t744 = select(vcc, _t742, 0x3f800000u); // 007a30
            v25 = select(ex, _t744, v25);
            v26 = select(ex, _t743, v26);
            v27 = select(ex, _t742, v27);
            ex = m0; // 007a34
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 007a38
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 007a3c
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 007a40
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 007a44
            s0 = 0x000001b6u; // 007a48
            s1 = 0x00c00000u; // 007a4c
            s2 = 0x14000000u; // 007a54
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 007a58
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 007a60
            s3 = 0x00000000u; // 007a68
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 007a6c
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 007a70
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 007a74
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 007a78
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 007a84
            m0 = true; // 007a88
            vcc = (0.0f > asfloat(v26)); // 007a90
            v28 = (0x7fffffffu & v26); // 007a94
            v27 = select(vcc, 0x3f800000u, 0x00000000u); // 007a9c
            v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 007aa4
            v27 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 007aa8
            v26 = select(vcc, v12, v29); // 007ab0
            ex = (0xffffffffu == v15); // 007ab4
            uint _t745 = asuint(fadd(asfloat(s51), 1.0f)); // 007abc
            uint _t746 = select(vcc, v14, v20); // 007ac4
            m2 = ex; // 007ac8
            uint _t747 = asuint(fsub(asfloat(_t745), asfloat(v28))); // 007acc
            uint _t748 = asuint(fsub(asfloat(_t745), asfloat(v27))); // 007ad0
            uint _t749 = 0x3f800000u; // 007ad4
            uint _t750 = asuint(mul_legacy(asfloat(_t746), asfloat(_t747))); // 007ad8
            v25 = select(ex, _t749, v25);
            v29 = select(ex, _t750, v29);
            v30 = select(ex, _t747, v30);
            v31 = select(ex, _t748, v31);
            ex = and(ex, (asfloat(_t748) < asfloat(_t750))); // 007adc
            vcc = and(ex, (asfloat(v28) < asfloat(v27))); // 007ae0
            uint _t751 = select(vcc, 0x00000000u, 0xbf800000u); // 007ae4
            uint _t752 = asuint(fmad(asfloat(v26), asfloat(_t751), 1.0f)); // 007aec
            v25 = select(ex, _t752, v25);
            ex = m2; // 007af4
            ex = and(m0, !ex); // 007af8
            uint _t753 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v27))); // 007afc
            uint _t754 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 007b00
            uint _t755 = asuint(fsub(1.0f, asfloat(v26))); // 007b04
            uint _t756 = asuint(fsub(asfloat(_t753), asfloat(v28))); // 007b08
            vcc = and(ex, (abs(asfloat(_t756)) < asfloat(_t754))); // 007b0c
            uint _t757 = select(vcc, _t755, 0x3f800000u); // 007b14
            v25 = select(ex, _t757, v25);
            v26 = select(ex, _t755, v26);
            v27 = select(ex, _t756, v27);
            ex = m0; // 007b18
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 007b1c
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 007b20
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 007b24
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 007b28
            s0 = 0x000001b6u; // 007b2c
            s1 = 0x00c00000u; // 007b30
            s2 = 0x14000000u; // 007b38
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 007b3c
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 007b44
            s3 = 0x00000000u; // 007b4c
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 007b50
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 007b54
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 007b58
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 007b5c
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 007b68
            m0 = true; // 007b6c
            vcc = (0.0f > asfloat(v26)); // 007b74
            v28 = (0x7fffffffu & v26); // 007b78
            v27 = select(vcc, 0x3f800000u, 0x00000000u); // 007b80
            v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 007b88
            v27 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 007b8c
            v26 = select(vcc, v12, v29); // 007b94
            ex = (0xffffffffu == v15); // 007b98
            uint _t758 = asuint(fadd(asfloat(s51), 1.0f)); // 007ba0
            uint _t759 = select(vcc, v14, v20); // 007ba8
            m2 = ex; // 007bac
            uint _t760 = asuint(fsub(asfloat(_t758), asfloat(v28))); // 007bb0
            uint _t761 = asuint(fsub(asfloat(_t758), asfloat(v27))); // 007bb4
            uint _t762 = 0x3f800000u; // 007bb8
            uint _t763 = asuint(mul_legacy(asfloat(_t759), asfloat(_t760))); // 007bbc
            v25 = select(ex, _t762, v25);
            v29 = select(ex, _t763, v29);
            v30 = select(ex, _t760, v30);
            v31 = select(ex, _t761, v31);
            ex = and(ex, (asfloat(_t761) < asfloat(_t763))); // 007bc0
            vcc = and(ex, (asfloat(v28) < asfloat(v27))); // 007bc4
            uint _t764 = select(vcc, 0x00000000u, 0xbf800000u); // 007bc8
            uint _t765 = asuint(fmad(asfloat(v26), asfloat(_t764), 1.0f)); // 007bd0
            v25 = select(ex, _t765, v25);
            ex = m2; // 007bd8
            ex = and(m0, !ex); // 007bdc
            uint _t766 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v27))); // 007be0
            uint _t767 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 007be4
            uint _t768 = asuint(fsub(1.0f, asfloat(v26))); // 007be8
            uint _t769 = asuint(fsub(asfloat(_t766), asfloat(v28))); // 007bec
            vcc = and(ex, (abs(asfloat(_t769)) < asfloat(_t767))); // 007bf0
            uint _t770 = select(vcc, _t768, 0x3f800000u); // 007bf8
            v25 = select(ex, _t770, v25);
            v26 = select(ex, _t768, v26);
            v27 = select(ex, _t769, v27);
            ex = m0; // 007bfc
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 007c00
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 007c04
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 007c08
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 007c0c
            s0 = 0x000001b6u; // 007c10
            s1 = 0x00c00000u; // 007c14
            s2 = 0x14000000u; // 007c1c
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 007c20
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 007c28
            s3 = 0x00000000u; // 007c30
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 007c34
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 007c38
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 007c3c
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 007c40
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 007c4c
            m0 = true; // 007c50
            v28 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 007c54
            vcc = (0.0f > asfloat(v26)); // 007c60
            v27 = select(vcc, 0x3f800000u, 0x00000000u); // 007c64
            v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 007c6c
            v27 = (0x7fffffffu & v26); // 007c70
            v26 = select(vcc, v12, v29); // 007c78
            ex = (0xffffffffu == v15); // 007c7c
            uint _t771 = asuint(fadd(asfloat(s51), 1.0f)); // 007c84
            uint _t772 = select(vcc, v14, v20); // 007c8c
            m2 = ex; // 007c90
            uint _t773 = asuint(fsub(asfloat(_t771), asfloat(v27))); // 007c94
            uint _t774 = asuint(fsub(asfloat(_t771), asfloat(v28))); // 007c98
            uint _t775 = 0x3f800000u; // 007c9c
            uint _t776 = asuint(mul_legacy(asfloat(_t772), asfloat(_t773))); // 007ca0
            v25 = select(ex, _t775, v25);
            v29 = select(ex, _t776, v29);
            v30 = select(ex, _t773, v30);
            v31 = select(ex, _t774, v31);
            ex = and(ex, (asfloat(_t774) < asfloat(_t776))); // 007ca4
            vcc = and(ex, (asfloat(v27) < asfloat(v28))); // 007ca8
            uint _t777 = select(vcc, 0x00000000u, 0xbf800000u); // 007cac
            uint _t778 = asuint(fmad(asfloat(v26), asfloat(_t777), 1.0f)); // 007cb4
            v25 = select(ex, _t778, v25);
            ex = m2; // 007cbc
            ex = and(m0, !ex); // 007cc0
            uint _t779 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v28))); // 007cc4
            uint _t780 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 007cc8
            uint _t781 = asuint(fsub(1.0f, asfloat(v26))); // 007ccc
            uint _t782 = asuint(fsub(asfloat(_t779), asfloat(v27))); // 007cd0
            vcc = and(ex, (abs(asfloat(_t782)) < asfloat(_t780))); // 007cd4
            uint _t783 = select(vcc, _t781, 0x3f800000u); // 007cdc
            v25 = select(ex, _t783, v25);
            v26 = select(ex, _t781, v26);
            v27 = select(ex, _t782, v27);
            v28 = select(ex, _t779, v28);
            ex = m0; // 007ce0
            v17 = asuint(fadd(asfloat(v17), asfloat(v24))); // 007ce4
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 007ce8
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 007cec
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 007cf0
            s0 = 0x000001b6u; // 007cf4
            s1 = 0x00c00000u; // 007cf8
            s2 = 0x14000000u; // 007d00
            v26 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v17))); // 007d04
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 007d0c
            s3 = 0x00000000u; // 007d14
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 007d18
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 007d1c
            v6 = asuint(mul_legacy(asfloat(v25), asfloat(v6))); // 007d20
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(t.x); } // 007d24
            v7 = asuint(fmul(asfloat(v11), asfloat(v7))); // 007d30
            m0 = true; // 007d34
            vcc = (0.0f > asfloat(v26)); // 007d3c
            v28 = (0x7fffffffu & v26); // 007d40
            v27 = select(vcc, 0x3f800000u, 0x00000000u); // 007d48
            v29 = asuint(mul_legacy(asfloat(v27), asfloat(v16))); // 007d50
            v27 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 007d54
            v25 = select(vcc, v12, v29); // 007d5c
            ex = (0xffffffffu == v15); // 007d60
            uint _t784 = asuint(fadd(asfloat(s51), 1.0f)); // 007d68
            uint _t785 = select(vcc, v14, v20); // 007d70
            m2 = ex; // 007d74
            uint _t786 = asuint(fsub(asfloat(_t784), asfloat(v28))); // 007d78
            uint _t787 = asuint(fsub(asfloat(_t784), asfloat(v27))); // 007d7c
            uint _t788 = 0x3f800000u; // 007d80
            uint _t789 = asuint(mul_legacy(asfloat(_t785), asfloat(_t786))); // 007d84
            v26 = select(ex, _t788, v26);
            v29 = select(ex, _t789, v29);
            v30 = select(ex, _t786, v30);
            v31 = select(ex, _t787, v31);
            ex = and(ex, (asfloat(_t787) < asfloat(_t789))); // 007d88
            vcc = and(ex, (asfloat(v28) < asfloat(v27))); // 007d8c
            uint _t790 = select(vcc, 0x00000000u, 0xbf800000u); // 007d90
            uint _t791 = asuint(fmad(asfloat(v25), asfloat(_t790), 1.0f)); // 007d98
            v26 = select(ex, _t791, v26);
            ex = m2; // 007da0
            ex = and(m0, !ex); // 007da4
            uint _t792 = asuint(fmad(asfloat(v7), asfloat(v13), asfloat(v27))); // 007da8
            uint _t793 = asuint(mul_legacy(asfloat(v7), asfloat(v13))); // 007dac
            uint _t794 = asuint(fsub(1.0f, asfloat(v25))); // 007db0
            uint _t795 = asuint(fsub(asfloat(_t792), asfloat(v28))); // 007db4
            vcc = and(ex, (abs(asfloat(_t795)) < asfloat(_t793))); // 007db8
            uint _t796 = select(vcc, _t794, 0x3f800000u); // 007dc0
            v25 = select(ex, _t794, v25);
            v26 = select(ex, _t796, v26);
            v27 = select(ex, _t795, v27);
            ex = m0; // 007dc4
            v25 = asuint(fadd(asfloat(v17), asfloat(v24))); // 007dc8
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 007dcc
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 007dd0
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 007dd4
            s0 = 0x000001b6u; // 007dd8
            s1 = 0x00c00000u; // 007ddc
            s2 = 0x14000000u; // 007de4
            v17 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v25))); // 007de8
            v27 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 007df0
            s3 = 0x00000000u; // 007df8
            v19 = asuint(fadd(asfloat(v19), asfloat(v21))); // 007dfc
            v21 = asuint(fmul(asfloat(v11), asfloat(v21))); // 007e00
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v17), asfloat(v27)), 0.0f); v27 = asuint(t.x); } // 007e04
            m0 = true; // 007e14
            vcc = (0.0f > asfloat(v27)); // 007e1c
            v28 = (0x7fffffffu & v27); // 007e20
            v17 = select(vcc, 0x3f800000u, 0x00000000u); // 007e28
            v29 = asuint(mul_legacy(asfloat(v17), asfloat(v16))); // 007e30
            v17 = asuint(mul_legacy(asfloat(v26), asfloat(v6))); // 007e34
            v6 = asuint(fmul(asfloat(v11), asfloat(v7))); // 007e38
            v26 = asuint(fmad(asfloat(v21), asfloat(v23), asfloat(v19))); // 007e3c
            v27 = select(vcc, v12, v29); // 007e44
            ex = (0xffffffffu == v15); // 007e48
            uint _t797 = asuint(fadd(asfloat(s51), 1.0f)); // 007e50
            uint _t798 = select(vcc, v14, v20); // 007e58
            m2 = ex; // 007e5c
            uint _t799 = asuint(fsub(asfloat(_t797), asfloat(v28))); // 007e60
            uint _t800 = asuint(fsub(asfloat(_t797), asfloat(v26))); // 007e64
            uint _t801 = 0x3f800000u; // 007e68
            uint _t802 = asuint(mul_legacy(asfloat(_t798), asfloat(_t799))); // 007e6c
            v7 = select(ex, _t801, v7);
            v29 = select(ex, _t802, v29);
            v30 = select(ex, _t799, v30);
            v31 = select(ex, _t800, v31);
            ex = and(ex, (asfloat(_t800) < asfloat(_t802))); // 007e70
            vcc = and(ex, (asfloat(v28) < asfloat(v26))); // 007e74
            uint _t803 = select(vcc, 0x00000000u, 0xbf800000u); // 007e78
            uint _t804 = asuint(fmad(asfloat(v27), asfloat(_t803), 1.0f)); // 007e80
            v7 = select(ex, _t804, v7);
            ex = m2; // 007e88
            ex = and(m0, !ex); // 007e8c
            uint _t805 = asuint(fmad(asfloat(v6), asfloat(v13), asfloat(v26))); // 007e90
            uint _t806 = asuint(mul_legacy(asfloat(v6), asfloat(v13))); // 007e94
            uint _t807 = asuint(fsub(1.0f, asfloat(v27))); // 007e98
            uint _t808 = asuint(fsub(asfloat(_t805), asfloat(v28))); // 007e9c
            vcc = and(ex, (abs(asfloat(_t808)) < asfloat(_t806))); // 007ea0
            uint _t809 = select(vcc, _t807, 0x3f800000u); // 007ea8
            v7 = select(ex, _t809, v7);
            v26 = select(ex, _t808, v26);
            v27 = select(ex, _t807, v27);
            ex = m0; // 007eac
            v25 = asuint(fadd(asfloat(v25), asfloat(v24))); // 007eb0
            v18 = asuint(fadd(asfloat(v18), asfloat(v22))); // 007eb4
            v24 = asuint(fmul(asfloat(v11), asfloat(v24))); // 007eb8
            v22 = asuint(fmul(asfloat(v11), asfloat(v22))); // 007ebc
            s0 = 0x000001b6u; // 007ec0
            s1 = 0x00c00000u; // 007ec4
            s2 = 0x14000000u; // 007ecc
            v25 = asuint(fmad(asfloat(v24), asfloat(v23), asfloat(v25))); // 007ed0
            v18 = asuint(fmad(asfloat(v22), asfloat(v23), asfloat(v18))); // 007ed4
            s3 = 0x00000000u; // 007ed8
            v7 = asuint(mul_legacy(asfloat(v7), asfloat(v17))); // 007edc
            { float4 t = heap_tex(heap1).SampleLevel(samp_4, float2(asfloat(v25), asfloat(v18)), 0.0f); v22 = asuint(t.x); } // 007ee0
            v18 = asuint(fadd(asfloat(v19), asfloat(v21))); // 007eec
            v19 = asuint(fmul(asfloat(v11), asfloat(v21))); // 007ef0
            m0 = true; // 007ef4
            v18 = asuint(fmad(asfloat(v19), asfloat(v23), asfloat(v18))); // 007ef8
            vcc = (0.0f > asfloat(v22)); // 007f00
            v24 = select(vcc, 0x3f800000u, 0x00000000u); // 007f04
            v21 = asuint(mul_legacy(asfloat(v24), asfloat(v16))); // 007f0c
            v16 = (0x7fffffffu & v22); // 007f10
            v12 = select(vcc, v12, v21); // 007f18
            ex = (0xffffffffu == v15); // 007f1c
            uint _t810 = asuint(fadd(asfloat(s51), 1.0f)); // 007f24
            uint _t811 = select(vcc, v14, v20); // 007f2c
            uint _t812 = 0x3f800000u; // 007f30
            m2 = ex; // 007f34
            uint _t813 = asuint(fsub(asfloat(_t810), asfloat(v16))); // 007f38
            uint _t814 = asuint(fsub(asfloat(_t810), asfloat(v18))); // 007f3c
            uint _t815 = asuint(mul_legacy(asfloat(_t811), asfloat(_t813))); // 007f40
            v6 = select(ex, _t812, v6);
            v11 = select(ex, _t815, v11);
            v13 = select(ex, _t813, v13);
            v14 = select(ex, _t814, v14);
            v15 = select(ex, _t810, v15);
            ex = and(ex, (asfloat(_t814) < asfloat(_t815))); // 007f44
            vcc = and(ex, (asfloat(v16) < asfloat(v18))); // 007f48
            uint _t816 = select(vcc, 0x00000000u, 0xbf800000u); // 007f4c
            uint _t817 = asuint(fmad(asfloat(v12), asfloat(_t816), 1.0f)); // 007f54
            v6 = select(ex, _t817, v6);
            ex = m2; // 007f5c
            ex = and(m0, !ex); // 007f60
            uint _t818 = asuint(fmul(asfloat(v11), asfloat(v6))); // 007f64
            uint _t819 = asuint(fsub(1.0f, asfloat(v12))); // 007f68
            uint _t820 = asuint(fmad(asfloat(_t818), asfloat(v13), asfloat(v18))); // 007f6c
            uint _t821 = asuint(mul_legacy(asfloat(_t818), asfloat(v13))); // 007f70
            uint _t822 = asuint(fsub(asfloat(_t820), asfloat(v16))); // 007f74
            vcc = and(ex, (abs(asfloat(_t822)) < asfloat(_t821))); // 007f78
            uint _t823 = select(vcc, _t819, 0x3f800000u); // 007f80
            v6 = select(ex, _t823, v6);
            v11 = select(ex, _t822, v11);
            v12 = select(ex, _t819, v12);
            v18 = select(ex, _t820, v18);
            ex = m0; // 007f84
            v6 = asuint(mul_legacy(asfloat(v6), asfloat(v7))); // 007f88
        }
    }
    if (b_63c4) {
        ex = m6; // 007f8c
        v7 = asuint(fadd(-1.0f, asfloat(v6))); // 007f90
        v2 = asuint(saturate(mul_legacy(asfloat(v10), asfloat(v2)))); // 007f94
        v7 = asuint(fmad(asfloat(v7), asfloat(v9), 1.0f)); // 007f9c
        v9 = asuint(fsub(asfloat(v6), asfloat(v7))); // 007fa4
        v7 = asuint(saturate(fmad(asfloat(v9), asfloat(v2), asfloat(v7)))); // 007fa8
        v8 = asuint(mul_legacy(asfloat(v7), asfloat(v8))); // 007fb0
    }
    if (b_4820) {
        ex = m28; // 007fb4
        v2 = asuint(fsub(1.0f, asfloat(v8))); // 007fc0
        v6 = asuint(fsub(1.0f, asfloat(v3))); // 007fc4
        v7 = asuint(fsub(1.0f, asfloat(v4))); // 007fc8
        v11 = asuint(fsub(1.0f, asfloat(v5))); // 007fcc
        { uint2 w = cbv_off(cb_1_120, 0x00000058u); s0 = view_dword(w, 0u); } // 007fd4
        v8 = asuint(fmad(asfloat(s0), asfloat(v2), asfloat(v8))); // 007fe0
        v3 = asuint(fmad(asfloat(s0), asfloat(v6), asfloat(v3))); // 007fe4
        v4 = asuint(fmad(asfloat(s0), asfloat(v7), asfloat(v4))); // 007fe8
        v5 = asuint(fmad(asfloat(s0), asfloat(v11), asfloat(v5))); // 007fec
    }
    if (b_013c) {
        // ---- 007ff0..0080ec: 2D UAV output writes (dead tile-flag epilogue elided) ----
        v7 = asuint(sqrt_(asfloat(v8)));
        v6 = v3;
        rwtex(s_0_7e0)[uint2(v0, v1)] = float4(asfloat(v7), asfloat(v7), asfloat(v7), asfloat(v7));
        rwtex(s_0_7c0)[uint2(v0, v1)] = float4(asfloat(v3), asfloat(v4), asfloat(v5), asfloat(v6));
    }
}
