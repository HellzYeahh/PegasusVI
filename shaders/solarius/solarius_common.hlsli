#ifndef SOLARIUS_COMMON_INCLUDED
#define SOLARIUS_COMMON_INCLUDED

// Shared Project Solarius HLSL ABI, root signature, geometry, lighting, and
// sampling helpers. Targets SM 6.6 / HLSL 2021 cleanly across NVIDIA, AMD, and
// Intel Arc with zero wave-size locks and zero 16-bit-types compiler flag.

#include "../replace/view_heap_layout.hlsli"

// ---------------------------------------------------------------------------
// 1. Verified RAGE 9 & Solarius ABI Constants (matches rt/solarius_abi.rs)
// ---------------------------------------------------------------------------

static const uint SOLARIUS_INVALID_HEAP_SLOT = 0xffffffffu;
static const uint SOLARIUS_POOL_NONE = 0xffffffffu;

static const uint SOLARIUS_IC_T12_CAM_ORIGIN_OFF = 0x6dcu;
static const uint SOLARIUS_IC_T12_LIGHT_COUNT_OFF = 0x6f0u;
static const uint SOLARIUS_IC_T12_EMISSIVE_MULT_OFF = 0x724u;

static const uint SOLARIUS_SUN_DIR_OFF = 0x110u;
static const uint SOLARIUS_SUN_GI_DIR_OFF = 0x120u;
static const uint SOLARIUS_SUN_DIRECT_COLOR_OFF = 0x12cu;
static const uint SOLARIUS_SUN_GI_COLOR_OFF = 0x13cu;
static const uint SOLARIUS_SUN_TINT_OFF = 0x148u;
static const uint SOLARIUS_SUN_SCALE_OFF = 0xb4u;

static const uint SOLARIUS_LIGHT_RECORD_STRIDE = 512u;
static const uint SOLARIUS_LIGHT_RECORDS_MAX = 248u;
static const uint SOLARIUS_LIGHT_COLOR_STRIDE = 16u;
static const uint SOLARIUS_LIGHT_COLOR_INDEX_MASK = 0x1ffu;

static const uint SOLARIUS_HIT_RECORD_STRIDE = 116u;
static const uint SOLARIUS_HIT_RECORD_FLAGS0_OFF = 0x00u;
static const uint SOLARIUS_HIT_RECORD_FLAGS1_OFF = 0x04u;
static const uint SOLARIUS_HIT_RECORD_IB_SRV_OFF = 0x0cu;
static const uint SOLARIUS_HIT_RECORD_UV_VB_SRV_OFF = 0x10u;
static const uint SOLARIUS_HIT_RECORD_ALBEDO_SRV_OFF = 0x34u;
static const uint SOLARIUS_HIT_RECORD_UV_XFORM_OFF = 0x44u;
static const uint SOLARIUS_HIT_RECORD_ALPHA_CUTOFF_OFF = 0x54u;

static const uint SOLARIUS_HIT_FLAG_ALPHA_TEST = 0x0100u;
static const uint SOLARIUS_HIT_FLAG_TRANSMISSIVE_GLASS = 0x4000u;
static const uint SOLARIUS_HIT_FLAG_DYNAMIC_TINT = 0x10000u;
static const uint SOLARIUS_HIT_FLAG_OPAQUE_REJECT_MASK = 0x3c000u;
static const bool SOLARIUS_HIT_EMISSIVE_UNIVERSAL_AVAILABLE = false;

static const uint SOLARIUS_BOUNCE_INSTANCE_MASK = 0xdau;
static const uint SOLARIUS_BOUNCE_RAY_FLAGS = 0x210u;

// Verified #5046 CS_ScreenProbes_TemporalResolve* temporal reprojection offsets across all
// 6 retail variants (shaders.pgsp DXIL + 34fb51b8a0312e82.compute.hlsl). Wide variants
// (cf76630573822d04, 3b4f6eb5edb79848) set SOLARIUS_FLAG_TEMPORAL_WIDE_CB and shift
// prevNormal from table1+0x1c0 to table1+0x1e0 (and inGi from 0x1e0 to 0x200).
static const uint SOLARIUS_TEMPORAL_PREV_EXP_T0_OFF = 0x4c0u;
static const uint SOLARIUS_TEMPORAL_MV_T0_OFF = 0x820u;
static const uint SOLARIUS_TEMPORAL_PREV_DEPTH_T1_OFF = 0x020u;
static const uint SOLARIUS_TEMPORAL_PREV_NORMAL_T1_OFF = 0x1c0u;
static const uint SOLARIUS_TEMPORAL_WIDE_PREV_NORMAL_T1_OFF = 0x1e0u;

static const uint SOLARIUS_LIGHTGRID_DIM_X = 64u;
static const uint SOLARIUS_LIGHTGRID_DIM_Y = 64u;
static const uint SOLARIUS_LIGHTGRID_DIM_Z = 32u;
static const uint SOLARIUS_LIGHTGRID_MAX_PER_CELL = 24u;
static const uint SOLARIUS_LIGHTGRID_CELL_COUNT =
    SOLARIUS_LIGHTGRID_DIM_X * SOLARIUS_LIGHTGRID_DIM_Y * SOLARIUS_LIGHTGRID_DIM_Z;
static const uint SOLARIUS_LIGHTGRID_CELL_WORDS = 13u;
static const uint SOLARIUS_LIGHTGRID_CELL_BYTES = 52u;
static const uint SOLARIUS_LIGHTGRID_FALLBACK_OFF =
    SOLARIUS_LIGHTGRID_CELL_COUNT * SOLARIUS_LIGHTGRID_CELL_BYTES;
static const uint SOLARIUS_LIGHTGRID_FALLBACK_MAX = 16u;
static const uint SOLARIUS_LIGHTGRID_FALLBACK_WORDS = 16u;
static const float SOLARIUS_LIGHTGRID_CELL_SIZE_M = 2.0f;

static const uint SOLARIUS_SHARC_CAPACITY = 524288u;
static const uint SOLARIUS_SHARC_SLOT_BYTES = 32u;
static const uint SOLARIUS_SHARC_MAX_PROBES = 4u;
static const float SOLARIUS_SHARC_FIXED_SCALE = 1024.0f;
static const float SOLARIUS_SHARC_INV_FIXED_SCALE = 1.0f / 1024.0f;
static const float SOLARIUS_SHARC_MAX_RADIANCE = 64.0f;

static const uint SOLARIUS_RESERVOIR_BYTES = 48u;
static const float SOLARIUS_RESERVOIR_MAX_RADIANCE = 64.0f;
static const uint SOLARIUS_RESERVOIR_FLAG_VALID = 1u << 16u;
static const uint SOLARIUS_RESERVOIR_FLAG_SKY_MISS = 1u << 17u;
static const uint SOLARIUS_RESERVOIR_FLAG_DEBUG = 1u << 18u;

static const uint SOLARIUS_DEBUG_NONE = 0u;
static const uint SOLARIUS_DEBUG_ALBEDO = 1u;
static const uint SOLARIUS_DEBUG_EMISSIVE = 2u;
static const uint SOLARIUS_DEBUG_SKY = 3u;
static const uint SOLARIUS_DEBUG_DIRECT_NEE = 4u;
static const uint SOLARIUS_DEBUG_BOUNCE_ONLY = 5u;
static const uint SOLARIUS_DEBUG_SHARC = 6u;

static const uint SOLARIUS_FLAG_HAS_FAR_TLAS = 1u << 0u;
static const uint SOLARIUS_FLAG_HAS_SKY_CUBE0 = 1u << 1u;
static const uint SOLARIUS_FLAG_HAS_SKY_CUBE1 = 1u << 2u;
static const uint SOLARIUS_FLAG_HAS_HIT_SECONDARY = 1u << 3u;
static const uint SOLARIUS_FLAG_HAS_SUN_BUF = 1u << 4u;
static const uint SOLARIUS_FLAG_HAS_T12 = 1u << 5u;
static const uint SOLARIUS_FLAG_HAS_SUN_SCALE = 1u << 6u;
static const uint SOLARIUS_FLAG_TEMPORAL_WIDE_CB = 1u << 7u;
static const uint SOLARIUS_FLAG_OUT_GI_PACK_9E5 = 1u << 8u;
static const uint SOLARIUS_FLAG_HAS_PREV_RESERVOIRS = 1u << 9u;

static const float SOLARIUS_PI = 3.14159265359f;
static const float SOLARIUS_INV_PI = 0.31830988618f;
static const float SOLARIUS_TWO_PI = 6.28318530718f;

// LightRecords (+0x018) flag bits verified in a53a7977fe762268_CS_IrradianceCache_Shade.ll:
// - bit 17 (0x00020000): disabled / skip light (L9973)
// - bit 18 (0x00040000): translucent / two-sided attribute (L12516)
// - bit 24 (0x01000000): has clip planes starting at +0x0A0 (L10089, L10105)
// - bit 27 (0x08000000): invert clip plane factor (1 - clip) (L10196)
// - bits 30..31: type (0=Point L11288, 1=Spot L11052, 2=Capsule L11480, 3=Area L11791)
static const uint SOLARIUS_LIGHT_FLAG_DISABLED = 1u << 17u;
static const uint SOLARIUS_LIGHT_FLAG_HAS_CLIP_PLANES = 1u << 24u;
static const uint SOLARIUS_LIGHT_FLAG_INVERT_CLIP = 1u << 27u;
// LightRecords (+0x06C) bit 24: hidden / skip light (L9990)
static const uint SOLARIUS_LIGHT_META_HIDDEN = 1u << 24u;

static const uint SOLARIUS_LIGHT_TYPE_POINT = 0u;
static const uint SOLARIUS_LIGHT_TYPE_SPOT = 1u;
static const uint SOLARIUS_LIGHT_TYPE_CAPSULE = 2u;
static const uint SOLARIUS_LIGHT_TYPE_AREA = 3u;

// Maximum byte offset clamp matching RAGE raw buffer addressing conventions.
static const uint SOLARIUS_MAX_BYTE_ADDR = 0x7fffffc0u;

// ---------------------------------------------------------------------------
// 2. Shared Root Signature & Register Contract (all 4 Solarius passes)
// ---------------------------------------------------------------------------

// Exact 256-byte (16 x float4/uint4) match to Rust SolariusFrameUniforms.
struct SolariusFrameUniformsData
{
    uint2 dims;                    // 0x00..0x07
    uint2 full_dims;               // 0x08..0x0F

    float2 inv_dims;               // 0x10..0x17
    uint frame_index;              // 0x18..0x1B
    uint mode;                     // 0x1C..0x1F

    uint rays_per_pixel;           // 0x20..0x23
    uint max_bounces;              // 0x24..0x27
    uint debug_view;               // 0x28..0x2B
    uint heap_limit;               // 0x2C..0x2F

    float3 cam_origin;             // 0x30..0x3B
    uint light_count;              // 0x3C..0x3F

    float3 cam_delta;              // 0x40..0x4B
    uint flags;                    // 0x4C..0x4F

    float3 sun_dir_toward;         // 0x50..0x5B
    float sun_scale;               // 0x5C..0x5F

    float3 sun_color;              // 0x60..0x6B
    float sky_blend;               // 0x6C..0x6F

    uint ic_table0_base;           // 0x70..0x73
    uint ic_table1_base;           // 0x74..0x77
    uint hit_table0_base;          // 0x78..0x7B
    uint hit_records_off;          // 0x7C..0x7F

    uint temporal_table0_base;     // 0x80..0x83
    uint temporal_table1_base;     // 0x84..0x87
    uint temporal_prev_vp_off;     // 0x88..0x8B
    uint temporal_cb_main_off;     // 0x8C..0x8F

    uint t12_slot;                 // 0x90..0x93
    uint t12_byte_base;            // 0x94..0x97
    uint light_records_slot;       // 0x98..0x9B
    uint light_records_byte_base;  // 0x9C..0x9F

    uint light_colors_slot;        // 0xA0..0xA3
    uint light_colors_byte_base;   // 0xA4..0xA7
    uint hit_records_slot;         // 0xA8..0xAB
    uint hit_records_byte_base;    // 0xAC..0xAF

    uint hit_secondary_slot;       // 0xB0..0xB3
    uint hit_secondary_byte_base;  // 0xB4..0xB7
    uint sun_buf_slot;             // 0xB8..0xBB
    uint sun_buf_byte_base;        // 0xBC..0xBF

    uint sky_cube0_slot;           // 0xC0..0xC3
    uint sky_cube1_slot;           // 0xC4..0xC7
    uint prev_reservoir_slot;      // 0xC8..0xCB
    uint tlas_far_slot;            // 0xCC..0xCF

    uint out_gi_uav_slot;          // 0xD0..0xD3
    uint lightgrid_slot;           // 0xD4..0xD7
    uint reservoir_slot;           // 0xD8..0xDB
    uint sharc_resolved_slot;      // 0xDC..0xDF

    uint sharc_staging_slot;       // 0xE0..0xE3
    uint sharc_capacity;           // 0xE4..0xE7
    float sharc_cell_size;         // 0xE8..0xEB
    uint sharc_ema_and_evict;      // 0xEC..0xEF

    uint lightgrid_dims;           // 0xF0..0xF3
    float lightgrid_cell_size;     // 0xF4..0xF7
    uint sun_scale_slot;           // 0xF8..0xFB
    uint sun_scale_byte_base;      // 0xFC..0xFF
};

cbuffer SolariusUniforms : register(b0, space0)
{
    SolariusFrameUniformsData SolariusCB : packoffset(c0);
};

SamplerState SolariusLinearClamp : register(s0, space0);
SamplerState SolariusLinearWrap : register(s1, space0);

RaytracingAccelerationStructure SolariusNearTlas : register(t248, space1);
RaytracingAccelerationStructure SolariusFarTlas : register(t249, space1);
ByteAddressBuffer SolariusTableWords : register(t252, space1);
ByteAddressBuffer SolariusShifts : register(t253, space1);
ByteAddressBuffer SolariusViewInfo : register(t255, space1);

RWByteAddressBuffer SolariusNearInstances : register(u248, space1);
RWByteAddressBuffer SolariusFarInstances : register(u249, space1);
RWByteAddressBuffer SolariusPositionPool : register(u254, space1);

// 48-byte ReSTIR GI reservoir matching Rust SolariusReservoir.
struct SolariusReservoir
{
    float3 sample_pos;          // 0x00..0x0B
    uint sample_normal_oct;     // 0x0C..0x0F
    uint2 radiance_f16_packed;  // 0x10..0x17
    float weight_sum;           // 0x18..0x1B
    float target_pdf;           // 0x1C..0x1F
    float3 visible_pos;         // 0x20..0x2B
    uint m_and_flags;           // 0x2C..0x2F
};

// 32-byte SHaRC voxel hash slot matching Rust SolariusSharcSlot.
// Split hash key into lo/hi uints so HLSL alignment stays strictly 32 B.
struct SolariusSharcSlot
{
    uint hash_key_lo;           // 0x00..0x03
    uint hash_key_hi;           // 0x04..0x07
    float3 radiance_rgb;        // 0x08..0x13
    uint sample_count;          // 0x14..0x17
    uint last_frame;            // 0x18..0x1B
    uint flags;                 // 0x1C..0x1F
};

// ---------------------------------------------------------------------------
// 3. Descriptor Table & Buffer Lookup Helpers
// ---------------------------------------------------------------------------

uint SolariusSlotShift(uint slot)
{
    return slot < NULL_SLOT ? SolariusShifts.Load(slot * 4u) : 0u;
}

uint SolariusSlotStride(uint slot)
{
    if (slot >= TITLE_LIMIT)
        return 0u;
    return SolariusViewInfo.Load(slot * 4u) & 0x3fffffffu;
}

uint SolariusTableWord(uint tableBase, uint byteOff)
{
    return SolariusTableWords.Load(((tableBase + byteOff) >> 5u) * 4u);
}

bool SolariusIsRawView(uint slot, uint expectedStride)
{
    if (slot == 0u || slot >= TITLE_LIMIT)
        return false;
    return SolariusSlotStride(slot) == expectedStride && (SolariusSlotShift(slot) & 0x80u) == 0u;
}

bool SolariusIsTexView(uint slot)
{
    if (slot == 0u || slot >= TITLE_LIMIT)
        return false;
    return SolariusSlotStride(slot) == 0u && (SolariusSlotShift(slot) & 0x80u) == 0u;
}

struct SolariusBuf
{
    uint slot;
    uint base;

    uint Load(uint off)
    {
        if (slot >= NULL_SLOT)
            return 0u;
        uint addr = base + off;
        if (addr < base)
            addr = off;
        ByteAddressBuffer data = ResourceDescriptorHeap[NonUniformResourceIndex(slot)];
        return data.Load(min(addr, SOLARIUS_MAX_BYTE_ADDR));
    }

    uint2 Load2(uint off)
    {
        if (slot >= NULL_SLOT)
            return uint2(0u, 0u);
        uint addr = base + off;
        if (addr < base)
            addr = off;
        ByteAddressBuffer data = ResourceDescriptorHeap[NonUniformResourceIndex(slot)];
        return data.Load2(min(addr, SOLARIUS_MAX_BYTE_ADDR));
    }

    uint3 Load3(uint off)
    {
        if (slot >= NULL_SLOT)
            return uint3(0u, 0u, 0u);
        uint addr = base + off;
        if (addr < base)
            addr = off;
        ByteAddressBuffer data = ResourceDescriptorHeap[NonUniformResourceIndex(slot)];
        return data.Load3(min(addr, SOLARIUS_MAX_BYTE_ADDR));
    }

    uint4 Load4(uint off)
    {
        if (slot >= NULL_SLOT)
            return uint4(0u, 0u, 0u, 0u);
        uint addr = base + off;
        if (addr < base)
            addr = off;
        ByteAddressBuffer data = ResourceDescriptorHeap[NonUniformResourceIndex(slot)];
        return data.Load4(min(addr, SOLARIUS_MAX_BYTE_ADDR));
    }
};

SolariusBuf SolariusOpenBuf(uint slot, uint byteBase)
{
    SolariusBuf buf;
    buf.slot = slot < NULL_SLOT ? slot : NULL_SLOT;
    buf.base = slot < NULL_SLOT ? byteBase : 0u;
    return buf;
}

SolariusBuf SolariusOpenTableBuf(uint tableBase, uint byteOff)
{
    uint word = SolariusTableWord(tableBase, byteOff);
    bool isInline = (word & 0x80000000u) != 0u;
    uint slot = isInline ? HEAP_VIEW_SLOT : word;
    uint base = isInline ? (word << 4u) : SolariusSlotShift(word);
    return SolariusOpenBuf(slot, base);
}

bool SolariusIsFinite(float v)
{
    return (asuint(v) & 0x7f800000u) != 0x7f800000u;
}

bool SolariusIsFinite3(float3 v)
{
    return SolariusIsFinite(v.x) && SolariusIsFinite(v.y) && SolariusIsFinite(v.z);
}

float3 SolariusSanitizeNonNeg(float3 v)
{
    float3 r;
    r.x = SolariusIsFinite(v.x) ? max(v.x, 0.0f) : 0.0f;
    r.y = SolariusIsFinite(v.y) ? max(v.y, 0.0f) : 0.0f;
    r.z = SolariusIsFinite(v.z) ? max(v.z, 0.0f) : 0.0f;
    return r;
}

float SolariusLuminance(float3 rgb)
{
    return dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
}

float3 SolariusSrgbToLinear(float3 c)
{
    float3 s = saturate(c);
    float3 lo = s * (1.0f / 12.92f);
    float3 hi = pow(max((s + 0.055f) * (1.0f / 1.055f), 0.0f), 2.4f);
    return float3(
        s.x <= 0.04045f ? lo.x : hi.x,
        s.y <= 0.04045f ? lo.y : hi.y,
        s.z <= 0.04045f ? lo.z : hi.z);
}

// ---------------------------------------------------------------------------
// 4. Geometry, UV, Alpha-Cutout, Albedo, Emissive, & World-Normal Decode
// ---------------------------------------------------------------------------

uint SolariusReadIndexHalf(ByteAddressBuffer data, uint lead, uint address)
{
    uint pair = data.Load(lead + (address & 0x7ffffffcu));
    return (pair >> ((address & 2u) * 8u)) & 0xffffu;
}

// Decodes a RAGE compressed triangle face from its index buffer SRV slot.
uint3 SolariusReadFace(uint slot, uint primitiveIndex, bool reverseOrder)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[NonUniformResourceIndex(slot)];
    uint lead = SolariusSlotShift(slot);
    uint2 header = data.Load2(lead);
    uint faceBase = 12u + ((header.x & 0x1ffffu) << 4u);
    uint face = data.Load(lead + faceBase + 4u * primitiveIndex);
    uint2 block = data.Load2(lead + 12u + ((face >> 21u) << 4u));
    uint first = (block.y & 0xffffu) | ((block.x << 2u) & 0x10000u);
    uint indexBase = faceBase + 4u * header.y + 2u * first;
    uint3 address = indexBase + 2u * (uint3(face, face >> 7u, face >> 14u) & 127u);
    uint3 indices = uint3(
        SolariusReadIndexHalf(data, lead, address.x),
        SolariusReadIndexHalf(data, lead, address.y),
        SolariusReadIndexHalf(data, lead, address.z));
    return reverseOrder ? indices.zyx : indices;
}

uint SolariusAttrAddress(uint layoutWord, uint vertexIndex)
{
    uint attrBase = (layoutWord >> 7u) & 0x01fffffcu;
    uint stride = (layoutWord >> 3u) & 60u;
    return attrBase + stride * vertexIndex;
}

float2 SolariusVertexUV(ByteAddressBuffer data, uint lead, uint layoutWord, uint vertexIndex)
{
    uint address = lead + SolariusAttrAddress(layoutWord, vertexIndex);
    if ((layoutWord & 15u) == 2u)
        return asfloat(data.Load2(address));

    uint pair = data.Load(address);
    int2 signedUV = int2(asint(pair << 16u), asint(pair)) >> 16;
    float2 uv = max(-1.0f, float2(signedUV) * (1.0f / 32767.0f));
    return uv * asfloat(data.Load(lead + 124u));
}

float2 SolariusTriangleUV(
    ByteAddressBuffer data,
    uint lead,
    uint layoutFieldOff,
    uint3 indices,
    float2 bary)
{
    uint layoutWord = data.Load(lead + layoutFieldOff);
    float2 a = SolariusVertexUV(data, lead, layoutWord, indices.x);
    float2 b = SolariusVertexUV(data, lead, layoutWord, indices.y);
    float2 c = SolariusVertexUV(data, lead, layoutWord, indices.z);
    float w0 = 1.0f - bary.x - bary.y;
    return w0 * a + bary.x * b + bary.y * c;
}

float SolariusAlphaMip(Texture2D<float4> tex, float rayT, float coneSlope)
{
    uint width, height, levels;
    tex.GetDimensions(0u, width, height, levels);
    float diameter = 2.0f * (coneSlope * rayT);
    float requested = log2(max(diameter, 1.0f / 128.0f)) + 7.0f;
    float limit = log2(max(64.0f, float(min(width, height)))) - 6.0f;
    return clamp(requested, 0.0f, max(limit, 0.0f));
}

// Evaluates non-opaque candidate triangles against grcRtHitRecord flags & alpha cutout.
bool SolariusAcceptCandidate(
    SolariusBuf hitRecords,
    uint contribution,
    uint geometryIndex,
    uint primitiveIndex,
    float2 bary,
    float rayT,
    float coneSlope)
{
    if (hitRecords.slot >= NULL_SLOT)
        return false;

    uint row = ((contribution & 0x3fffu) + geometryIndex) * SOLARIUS_HIT_RECORD_STRIDE;
    uint flags0 = hitRecords.Load(row + SOLARIUS_HIT_RECORD_FLAGS0_OFF);
    if ((flags0 & SOLARIUS_HIT_FLAG_OPAQUE_REJECT_MASK) != 0u)
        return false;

    float cutoff = asfloat(hitRecords.Load(row + SOLARIUS_HIT_RECORD_ALPHA_CUTOFF_OFF));
    if (!(cutoff > 0.0f))
        return true;

    uint2 meshSlots = hitRecords.Load2(row + SOLARIUS_HIT_RECORD_IB_SRV_OFF);
    uint indexSlot = meshSlots.x;
    uint vertexSlot = meshSlots.y;
    uint albedoSlot = hitRecords.Load(row + SOLARIUS_HIT_RECORD_ALBEDO_SRV_OFF);
    if (!SolariusIsRawView(indexSlot, 1u) ||
        !SolariusIsRawView(vertexSlot, 1u) ||
        !SolariusIsTexView(albedoSlot))
        return false;

    bool reverseOrder = (hitRecords.Load(row + SOLARIUS_HIT_RECORD_FLAGS1_OFF) & 64u) != 0u;
    uint3 indices = SolariusReadFace(indexSlot, primitiveIndex, reverseOrder);
    ByteAddressBuffer vertices = ResourceDescriptorHeap[NonUniformResourceIndex(vertexSlot)];
    uint lead = SolariusSlotShift(vertexSlot);
    float2 uv = SolariusTriangleUV(vertices, lead, 12u, indices, bary);
    float4 xform = asfloat(hitRecords.Load4(row + SOLARIUS_HIT_RECORD_UV_XFORM_OFF));
    float2 mappedUV = xform.xy * uv + xform.zw;
    Texture2D<float4> albedoTex = ResourceDescriptorHeap[NonUniformResourceIndex(albedoSlot)];
    float mip = SolariusAlphaMip(albedoTex, rayT, coneSlope);
    float alpha = albedoTex.SampleLevel(SolariusLinearWrap, mappedUV, mip).a;
    return alpha >= cutoff;
}

// Samples linear diffuse albedo from grcRtHitRecord (+0x34), clamped to [0.02, 0.85].
float3 SolariusDecodeHitAlbedo(
    SolariusBuf hitRecords,
    uint contribution,
    uint geometryIndex,
    uint primitiveIndex,
    float2 bary,
    float mip)
{
    static const float3 FALLBACK_ALBEDO = float3(0.25f, 0.25f, 0.25f);
    if (hitRecords.slot >= NULL_SLOT)
        return FALLBACK_ALBEDO;

    uint row = ((contribution & 0x3fffu) + geometryIndex) * SOLARIUS_HIT_RECORD_STRIDE;
    uint albedoSlot = hitRecords.Load(row + SOLARIUS_HIT_RECORD_ALBEDO_SRV_OFF);
    if (!SolariusIsTexView(albedoSlot))
        return FALLBACK_ALBEDO;

    uint2 meshSlots = hitRecords.Load2(row + SOLARIUS_HIT_RECORD_IB_SRV_OFF);
    uint indexSlot = meshSlots.x;
    uint vertexSlot = meshSlots.y;
    if (!SolariusIsRawView(indexSlot, 1u) || !SolariusIsRawView(vertexSlot, 1u))
        return FALLBACK_ALBEDO;

    bool reverseOrder = (hitRecords.Load(row + SOLARIUS_HIT_RECORD_FLAGS1_OFF) & 64u) != 0u;
    uint3 indices = SolariusReadFace(indexSlot, primitiveIndex, reverseOrder);
    ByteAddressBuffer vertices = ResourceDescriptorHeap[NonUniformResourceIndex(vertexSlot)];
    uint lead = SolariusSlotShift(vertexSlot);
    float2 uv = SolariusTriangleUV(vertices, lead, 12u, indices, bary);
    float4 xform = asfloat(hitRecords.Load4(row + SOLARIUS_HIT_RECORD_UV_XFORM_OFF));
    float2 mappedUV = xform.xy * uv + xform.zw;
    Texture2D<float4> albedoTex = ResourceDescriptorHeap[NonUniformResourceIndex(albedoSlot)];
    float3 sampled = albedoTex.SampleLevel(SolariusLinearWrap, mappedUV, mip).rgb;
    if (!SolariusIsFinite3(sampled))
        return FALLBACK_ALBEDO;

    // grcRtHitRecord[+0x34] SRVs are hardware *_SRGB views (already linear on sample);
    // verified in 511b165e8c6f13f1.ll L30246..L30289 (SampleLevel feeds FMad directly).
    return clamp(sampled, 0.02f, 0.85f);
}

// Conservative emissive decoder honoring SOLARIUS_HIT_EMISSIVE_UNIVERSAL_AVAILABLE = false.
// grcRtHitRecord has no universal emissive field; untagged secondary-table indexing is unsafe.
float3 SolariusDecodeHitEmissive(SolariusBuf hitRecords, uint contribution, uint geometryIndex)
{
    return float3(0.0f, 0.0f, 0.0f);
}

// Computes camera-relative world-space geometric normal for a committed triangle hit
// using the PositionPool (u254) and instance copy-offset array (u248 Near / u249 Far).
// Transforms the object-space face normal via the inverse-transpose (rowVec * (float3x3)worldToObj).
float3 SolariusDecodeHitNormalWorld(
    bool useFarTlas,
    uint instanceIndex,
    uint geometryIndex,
    uint primitiveIndex,
    float3x4 worldToObj,
    float3 rayDir)
{
    float3 fallback = -rayDir;
    float fLenSq = dot(fallback, fallback);
    if (fLenSq > 1e-12f)
        fallback *= rsqrt(fLenSq);
    else
        fallback = float3(0.0f, 0.0f, 1.0f);

    uint copyOffset = useFarTlas
        ? SolariusFarInstances.Load(instanceIndex * 4u)
        : SolariusNearInstances.Load(instanceIndex * 4u);
    if (copyOffset == SOLARIUS_POOL_NONE || (copyOffset & 3u) != 0u)
        return fallback;

    uint geomCount = SolariusPositionPool.Load(copyOffset);
    if (geomCount == 0u || geometryIndex >= geomCount)
        return fallback;

    uint firstTri = SolariusPositionPool.Load(copyOffset + 4u * (1u + geometryIndex));
    uint totalTri = SolariusPositionPool.Load(copyOffset + 4u * (1u + geomCount));
    if (primitiveIndex >= totalTri || firstTri >= totalTri - primitiveIndex)
        return fallback;

    uint triByteAddr = copyOffset + 4u * (geomCount + 2u) + 36u * (firstTri + primitiveIndex);
    float3 v0 = asfloat(SolariusPositionPool.Load3(triByteAddr));
    float3 v1 = asfloat(SolariusPositionPool.Load3(triByteAddr + 12u));
    float3 v2 = asfloat(SolariusPositionPool.Load3(triByteAddr + 24u));

    float3 nObj = cross(v1 - v0, v2 - v0);
    if (!SolariusIsFinite3(nObj) || dot(nObj, nObj) < 1e-12f)
        return fallback;

    // Row-vector * 3x3 computes (worldToObj)^T * nObj = ((objectToWorld)^-1)^T * nObj.
    float3 nWorld = mul(nObj, (float3x3)worldToObj);
    float nLenSq = dot(nWorld, nWorld);
    if (!SolariusIsFinite3(nWorld) || nLenSq < 1e-12f)
        return fallback;

    nWorld *= rsqrt(nLenSq);
    if (dot(nWorld, rayDir) > 0.0f)
        nWorld = -nWorld;
    return nWorld;
}

// ---------------------------------------------------------------------------
// 5. DXIL-Verified LightRecords (512 B) & LightColors (16 B) Helpers
//
// Verified byte offsets from a53a7977fe762268_CS_IrradianceCache_Shade.ll:
// - +0x000 (0):   float3 pos (camera-relative light center, L9915/L9948)
// - +0x00C (12):  half invRangeSq (lo 16b); window = sqr(saturate(1 - sqr(dSq * c)))
//                 (Point L11312..11319, Spot L11127, Capsule L11590, Area L11799)
// - +0x010 (16):  uint meta: [0..8] colorIdx (& 0x1FF, L12419), [9..17] shadowIdx,
//                 [18..21] texMips, [22..31] 10-bit fadeWeight
//                 f16tof32((w >> 17) & 0x7FE0) (L10210)
// - +0x014 (20):  half2 lightDir.xy (lo=x, hi=y, L9933)
// - +0x018 (24):  lo half lightDir.z; flags: bit17 disabled (L9973), bit24 clip planes
//                 (L10089), bit27 invert clip (L10196), bits30..31 type (L10625)
// - +0x01C (28):  half2 spotConeScaleBias (L11065..11070)
// - +0x020 (32):  half2 lightTan.xy (lo=x, hi=y, L9905/L9918)
// - +0x024 (36):  lo half lightTan.z
// - +0x028 (40):  half2 areaEdgeScaleBias / spotProjScale (L12268)
// - +0x02C (44):  lo half rSrc (or area halfWidth); hi half capLen (or area halfHeight)
//                 (L9972, L11487, L11791)
// - +0x030 (48):  bits 0..23 gobo texture slot (L10960)
// - +0x038 (56):  float rangeAttenBias (L10960..11291)
// - +0x03C (60):  lo half rangeAttenSlope; bits 24..31 clipPlaneCount (1..8, L10094)
// - +0x040 (64):  bits 0..23 gobo tint RGB; bits 24..31 sphere radius u8/255 (L11000)
// - +0x044 (68):  half2 spotAxialWidth (L11084)
// - +0x04C (76):  bits 0..23 cookie/IES texture slot (L10991)
// - +0x050 (80):  half2 cookie UV scale (L10973)
// - +0x058 (88):  float intensity (L10973, L12259)
// - +0x05C (92):  half2 spotAxialFade (L11090)
// - +0x060 (96):  bits 24..31 shadow strength u8/255
// - +0x068 (104): bits 16..31 room/channel ID (L9984)
// - +0x06C (108): bit 24 hidden/skip flag (L9992)
// - +0x070 (112): uint3 cookie/gobo UV scale/bias packed half2s (L11010)
// - +0x0A0..+0x180 (160..384, stride 32 B): up to 8 float4 clip planes (L10105)
// ---------------------------------------------------------------------------

float3 SolariusLoadLightColor(SolariusBuf lightColors, uint colorIdx)
{
    uint off = (colorIdx & SOLARIUS_LIGHT_COLOR_INDEX_MASK) * SOLARIUS_LIGHT_COLOR_STRIDE;
    float4 c = asfloat(lightColors.Load4(off));
    return SolariusSanitizeNonNeg(c.rgb * c.w);
}

float3 SolariusUnpackHalf2Dir(uint xyWord, uint zWord, out bool valid)
{
    float3 v = float3(
        f16tof32(xyWord & 0xffffu),
        f16tof32(xyWord >> 16u),
        f16tof32(zWord & 0xffffu));
    float lenSq = dot(v, v);
    valid = SolariusIsFinite3(v) && lenSq > 1e-8f;
    return valid ? (v * rsqrt(lenSq)) : float3(0.0f, 0.0f, 1.0f);
}

float SolariusLightWindow(float distSq, float invRangeSq)
{
    if (!(invRangeSq > 0.0f))
        return 1.0f;
    float t = distSq * invRangeSq;
    float w = saturate(1.0f - t * t);
    return w * w;
}

float SolariusEvalClipPlanes(
    SolariusBuf lightRecords,
    uint recBase,
    uint flags,
    uint clipCount,
    float3 hitMinusLight)
{
    if ((flags & SOLARIUS_LIGHT_FLAG_HAS_CLIP_PLANES) == 0u || clipCount == 0u)
        return 1.0f;

    uint count = min(clipCount, 8u);
    float clip = 1.0f;
    [loop]
    for (uint i = 0u; i < count; ++i)
    {
        float4 plane = asfloat(lightRecords.Load4(recBase + 0xa0u + i * 0x20u));
        float s = saturate(dot(plane.xyz, hitMinusLight) + plane.w);
        clip *= s * s;
    }
    return ((flags & SOLARIUS_LIGHT_FLAG_INVERT_CLIP) != 0u) ? (1.0f - clip) : clip;
}

bool SolariusClipPlanesCullAabb(
    SolariusBuf lightRecords,
    uint recBase,
    uint flags,
    uint clipCount,
    float3 lightPos,
    float3 cellMin,
    float3 cellMax)
{
    if ((flags & SOLARIUS_LIGHT_FLAG_HAS_CLIP_PLANES) == 0u || clipCount == 0u)
        return false;

    uint count = min(clipCount, 8u);
    bool invert = (flags & SOLARIUS_LIGHT_FLAG_INVERT_CLIP) != 0u;
    if (!invert)
    {
        [loop]
        for (uint i = 0u; i < count; ++i)
        {
            float4 plane = asfloat(lightRecords.Load4(recBase + 0xa0u + i * 0x20u));
            float3 pMax = float3(
                plane.x >= 0.0f ? cellMax.x : cellMin.x,
                plane.y >= 0.0f ? cellMax.y : cellMin.y,
                plane.z >= 0.0f ? cellMax.z : cellMin.z);
            if (dot(plane.xyz, pMax - lightPos) + plane.w <= 0.0f)
                return true;
        }
        return false;
    }

    // Inverted clip evaluates to zero only when every plane is >= 1 over the whole cell.
    [loop]
    for (uint i = 0u; i < count; ++i)
    {
        float4 plane = asfloat(lightRecords.Load4(recBase + 0xa0u + i * 0x20u));
        float3 pMin = float3(
            plane.x >= 0.0f ? cellMin.x : cellMax.x,
            plane.y >= 0.0f ? cellMin.y : cellMax.y,
            plane.z >= 0.0f ? cellMin.z : cellMax.z);
        if (dot(plane.xyz, pMin - lightPos) + plane.w < 1.0f)
            return false;
    }
    return true;
}

float SolariusRectSolidAngle(float3 v0, float3 v1, float3 v2, float3 v3)
{
    float3 n0 = cross(v0, v1);
    float3 n1 = cross(v1, v2);
    float3 n2 = cross(v2, v3);
    float3 n3 = cross(v3, v0);
    float l0 = dot(n0, n0);
    float l1 = dot(n1, n1);
    float l2 = dot(n2, n2);
    float l3 = dot(n3, n3);
    if (l0 < 1e-12f || l1 < 1e-12f || l2 < 1e-12f || l3 < 1e-12f)
        return 0.0f;

    n0 *= rsqrt(l0);
    n1 *= rsqrt(l1);
    n2 *= rsqrt(l2);
    n3 *= rsqrt(l3);

    float g0 = acos(clamp(dot(-n0, n1), -1.0f, 1.0f));
    float g1 = acos(clamp(dot(-n1, n2), -1.0f, 1.0f));
    float g2 = acos(clamp(dot(-n2, n3), -1.0f, 1.0f));
    float g3 = acos(clamp(dot(-n3, n0), -1.0f, 1.0f));
    return max(0.0f, g0 + g1 + g2 + g3 - SOLARIUS_TWO_PI);
}

// Conservative upper-bound irradiance score for LightGrid cell AABB selection.
float SolariusLightCellWeight(
    SolariusBuf lightRecords,
    SolariusBuf lightColors,
    uint lightIdx,
    float3 cellMin,
    float3 cellMax)
{
    if (lightIdx >= SOLARIUS_LIGHT_RECORDS_MAX)
        return 0.0f;

    uint recBase = lightIdx * SOLARIUS_LIGHT_RECORD_STRIDE;
    uint3 meta = lightRecords.Load3(recBase + 0x10u);
    uint flags = meta.z;
    if ((flags & SOLARIUS_LIGHT_FLAG_DISABLED) != 0u)
        return 0.0f;
    if ((lightRecords.Load(recBase + 0x6cu) & SOLARIUS_LIGHT_META_HIDDEN) != 0u)
        return 0.0f;

    float fadeWeight = f16tof32((meta.x >> 17u) & 0x7fe0u);
    float intensity = asfloat(lightRecords.Load(recBase + 0x58u));
    if (!SolariusIsFinite(fadeWeight) || !SolariusIsFinite(intensity) ||
        fadeWeight <= 0.0f || intensity <= 0.0f)
        return 0.0f;

    float4 posRange = asfloat(lightRecords.Load4(recBase + 0x00u));
    if (!SolariusIsFinite3(posRange.xyz))
        return 0.0f;

    float invRangeSq = f16tof32(asuint(posRange.w) & 0xffffu);
    if (!SolariusIsFinite(invRangeSq) || invRangeSq < 0.0f)
        return 0.0f;

    uint w2c = lightRecords.Load(recBase + 0x2cu);
    float rSrc = f16tof32(w2c & 0xffffu);
    float paramHi = f16tof32(w2c >> 16u);
    uint lightType = flags >> 30u;

    float3 closest = clamp(posRange.xyz, cellMin, cellMax);
    float3 delta = closest - posRange.xyz;
    float minDistSq = dot(delta, delta);

    float extRadius = 0.0f;
    float effRadiusSq = max(rSrc * rSrc, 0.0f);
    if (lightType == SOLARIUS_LIGHT_TYPE_CAPSULE && SolariusIsFinite(paramHi))
        extRadius = 0.5f * abs(paramHi);
    else if (lightType == SOLARIUS_LIGHT_TYPE_AREA && SolariusIsFinite(rSrc) && SolariusIsFinite(paramHi))
    {
        extRadius = length(float2(rSrc, paramHi));
        effRadiusSq = max(effRadiusSq, abs(rSrc * paramHi));
    }

    if (extRadius > 0.0f)
    {
        float dMin = max(0.0f, sqrt(minDistSq) - extRadius);
        minDistSq = dMin * dMin;
    }

    if (invRangeSq > 0.0f && minDistSq * invRangeSq >= 1.0f)
        return 0.0f;

    uint clipCount = (lightRecords.Load(recBase + 0x3cu) >> 24u) & 0xffu;
    if (SolariusClipPlanesCullAabb(lightRecords, recBase, flags, clipCount, posRange.xyz, cellMin, cellMax))
        return 0.0f;

    float3 color = SolariusLoadLightColor(lightColors, meta.x);
    float lum = SolariusLuminance(color);
    if (lum <= 0.0f || effRadiusSq <= 0.0f)
        return 0.0f;

    float win = SolariusLightWindow(minDistSq, invRangeSq);
    float denom = minDistSq + max(effRadiusSq, 0.04f);
    float score = lum * fadeWeight * intensity * (effRadiusSq / denom) * win;
    return SolariusIsFinite(score) ? max(score, 0.0f) : 0.0f;
}

// Long-range global fallback score used by LightGrid cell (0,0,0) for hits outside the grid.
float SolariusLightGlobalScore(
    SolariusBuf lightRecords,
    SolariusBuf lightColors,
    uint lightIdx)
{
    if (lightIdx >= SOLARIUS_LIGHT_RECORDS_MAX)
        return 0.0f;

    uint recBase = lightIdx * SOLARIUS_LIGHT_RECORD_STRIDE;
    uint3 meta = lightRecords.Load3(recBase + 0x10u);
    uint flags = meta.z;
    if ((flags & SOLARIUS_LIGHT_FLAG_DISABLED) != 0u)
        return 0.0f;
    if ((lightRecords.Load(recBase + 0x6cu) & SOLARIUS_LIGHT_META_HIDDEN) != 0u)
        return 0.0f;

    float fadeWeight = f16tof32((meta.x >> 17u) & 0x7fe0u);
    float intensity = asfloat(lightRecords.Load(recBase + 0x58u));
    if (!SolariusIsFinite(fadeWeight) || !SolariusIsFinite(intensity) ||
        fadeWeight <= 0.0f || intensity <= 0.0f)
        return 0.0f;

    uint invRangeBits = lightRecords.Load(recBase + 0x0cu) & 0xffffu;
    float invRangeSq = f16tof32(invRangeBits);
    float rangeSq = (invRangeSq > 0.0f && SolariusIsFinite(invRangeSq))
        ? min(rcp(invRangeSq), 1.0e6f)
        : 1.0e6f;

    uint w2c = lightRecords.Load(recBase + 0x2cu);
    float rSrc = f16tof32(w2c & 0xffffu);
    float paramHi = f16tof32(w2c >> 16u);
    float areaScale = max(rSrc * rSrc, 0.0f);
    if ((flags >> 30u) == SOLARIUS_LIGHT_TYPE_AREA && SolariusIsFinite(rSrc) && SolariusIsFinite(paramHi))
        areaScale = max(areaScale, abs(rSrc * paramHi));

    float lum = SolariusLuminance(SolariusLoadLightColor(lightColors, meta.x));
    float score = lum * fadeWeight * intensity * areaScale * rangeSq;
    return SolariusIsFinite(score) ? max(score, 0.0f) : 0.0f;
}

// Evaluates analytic Point / Spot / Capsule / Area light + Clip Planes at a bounce hit.
// Returns cosine-weighted E / PI diffuse irradiance (ready to multiply directly by linear albedo,
// matching Rockstar's pre-TemporalResolve E / PI contract), plus the shadow-ray target position
// (outSamplePos) and ray length (outMaxT).
float3 SolariusEvalLightRecord(
    SolariusBuf lightRecords,
    SolariusBuf lightColors,
    uint lightIdx,
    float3 hitPos,
    float3 hitNormal,
    out float3 outSamplePos,
    out float outMaxT)
{
    outSamplePos = hitPos;
    outMaxT = 0.0f;
    if (lightIdx >= SOLARIUS_LIGHT_RECORDS_MAX)
        return float3(0.0f, 0.0f, 0.0f);

    uint recBase = lightIdx * SOLARIUS_LIGHT_RECORD_STRIDE;
    uint3 meta = lightRecords.Load3(recBase + 0x10u);
    uint flags = meta.z;
    if ((flags & SOLARIUS_LIGHT_FLAG_DISABLED) != 0u)
        return float3(0.0f, 0.0f, 0.0f);
    if ((lightRecords.Load(recBase + 0x6cu) & SOLARIUS_LIGHT_META_HIDDEN) != 0u)
        return float3(0.0f, 0.0f, 0.0f);

    float fadeWeight = f16tof32((meta.x >> 17u) & 0x7fe0u);
    float intensity = asfloat(lightRecords.Load(recBase + 0x58u));
    if (!SolariusIsFinite(fadeWeight) || !SolariusIsFinite(intensity) ||
        fadeWeight <= 0.0f || intensity <= 0.0f)
        return float3(0.0f, 0.0f, 0.0f);

    float4 posRange = asfloat(lightRecords.Load4(recBase + 0x00u));
    if (!SolariusIsFinite3(posRange.xyz))
        return float3(0.0f, 0.0f, 0.0f);

    float invRangeSq = f16tof32(asuint(posRange.w) & 0xffffu);
    float3 toCenter = posRange.xyz - hitPos;
    float centerDistSq = dot(toCenter, toCenter);
    if (centerDistSq < 1e-8f)
        return float3(0.0f, 0.0f, 0.0f);

    uint4 tanWords = lightRecords.Load4(recBase + 0x20u);
    float rSrc = f16tof32(tanWords.w & 0xffffu);
    float paramHi = f16tof32(tanWords.w >> 16u);
    float rSrcSq = max(rSrc * rSrc, 0.0f);

    uint w3c = lightRecords.Load(recBase + 0x3cu);
    float attenSlope = f16tof32(w3c & 0xffffu);
    uint clipCount = (w3c >> 24u) & 0xffu;
    float attenBias = asfloat(lightRecords.Load(recBase + 0x38u));

    float clip = SolariusEvalClipPlanes(lightRecords, recBase, flags, clipCount, -toCenter);
    if (clip <= 0.0f)
        return float3(0.0f, 0.0f, 0.0f);

    uint lightType = flags >> 30u;
    bool dirValid = false;
    bool tanValid = false;
    float3 lightDir = SolariusUnpackHalf2Dir(meta.y, flags, dirValid);
    float3 lightTan = SolariusUnpackHalf2Dir(tanWords.x, tanWords.y, tanValid);
    float3 lightBitan = cross(lightDir, lightTan);

    float3 color = SolariusLoadLightColor(lightColors, meta.x);
    if (all(color <= 0.0f))
        return float3(0.0f, 0.0f, 0.0f);

    float baseWeight = fadeWeight * clip * intensity;

    if (lightType == SOLARIUS_LIGHT_TYPE_AREA)
    {
        if (!dirValid || !tanValid || !(rSrc > 0.0f) || !(paramHi > 0.0f))
            return float3(0.0f, 0.0f, 0.0f);

        float along = dot(toCenter, lightDir);
        if (along >= 0.0f)
            return float3(0.0f, 0.0f, 0.0f);

        float win = SolariusLightWindow(centerDistSq, invRangeSq);
        float rangeAtten = saturate(centerDistSq * attenSlope + attenBias);
        float3 uVec = lightTan * rSrc;
        float3 vVec = lightBitan * paramHi;
        float3 c0 = toCenter + uVec + vVec;
        float3 c1 = toCenter + uVec - vVec;
        float3 c2 = toCenter - uVec - vVec;
        float3 c3 = toCenter - uVec + vVec;

        float omega = SolariusRectSolidAngle(c0, c1, c2, c3);
        if (omega <= 0.0f || win <= 0.0f || rangeAtten <= 0.0f)
            return float3(0.0f, 0.0f, 0.0f);

        float invCenterLen = rsqrt(centerDistSq);
        float ndlCenter = saturate(dot(hitNormal, toCenter * invCenterLen));
        float ndlSum = 4.0f * ndlCenter
            + saturate(dot(hitNormal, c0 * rsqrt(max(dot(c0, c0), 1e-8f))))
            + saturate(dot(hitNormal, c1 * rsqrt(max(dot(c1, c1), 1e-8f))))
            + saturate(dot(hitNormal, c2 * rsqrt(max(dot(c2, c2), 1e-8f))))
            + saturate(dot(hitNormal, c3 * rsqrt(max(dot(c3, c3), 1e-8f))));
        float avgNdl = ndlSum * 0.125f;

        // Area barn-door attenuation verified in a53a7977fe762268_CS_IrradianceCache_Shade.ll
        // (L11820..L12277, %11179..%11625): +0x1C modulates u-axis edge cosine, +0x28 modulates
        // v-axis edge cosine, combined via squared Hermite smoothstep product.
        float3 fromLight = -toCenter;
        float uProj = dot(fromLight, lightTan);
        float vProj = dot(fromLight, lightBitan);
        float uEdge = uProj >= 0.0f ? rSrc : -rSrc;
        float vEdge = vProj >= 0.0f ? paramHi : -paramHi;

        float3 dU = fromLight - vProj * lightBitan - uEdge * lightTan;
        float dULenSq = dot(dU, dU);
        float uCos = dULenSq > 1e-12f
            ? (dot(dU * rsqrt(dULenSq), lightTan) * (uProj >= 0.0f ? -1.0f : 1.0f))
            : 1.0f;

        float3 dV = fromLight - uProj * lightTan - vEdge * lightBitan;
        float dVLenSq = dot(dV, dV);
        float vCos = dVLenSq > 1e-12f
            ? (dot(dV * rsqrt(dVLenSq), lightBitan) * (vProj >= 0.0f ? -1.0f : 1.0f))
            : 1.0f;

        uint w1c = lightRecords.Load(recBase + 0x1cu);
        uint w28 = tanWords.z;
        float bdU = saturate(uCos * f16tof32(w1c & 0xffffu) + f16tof32(w1c >> 16u));
        float bdV = saturate(vCos * f16tof32(w28 & 0xffffu) + f16tof32(w28 >> 16u));
        float bdUSmooth = bdU * bdU * (3.0f - 2.0f * bdU);
        float bdVSmooth = bdV * bdV * (3.0f - 2.0f * bdV);
        float areaAtten = baseWeight * win * rangeAtten * bdUSmooth * bdVSmooth;

        outSamplePos = posRange.xyz;
        outMaxT = sqrt(centerDistSq);
        // DXIL L12318..L12321 scales omega * (4*ndlCenter + sum(ndlCorners)) by 1/(8*PI).
        float3 rad = color * (areaAtten * omega * avgNdl * SOLARIUS_INV_PI);
        return SolariusSanitizeNonNeg(rad);
    }

    float3 sampleVec = toCenter;
    float sampleDistSq = centerDistSq;
    outSamplePos = posRange.xyz;

    if (lightType == SOLARIUS_LIGHT_TYPE_CAPSULE && dirValid && abs(paramHi) > 1e-4f)
    {
        float3 p0 = posRange.xyz - 0.5f * paramHi * lightDir;
        float3 seg = paramHi * lightDir;
        float segLenSq = max(dot(seg, seg), 1e-8f);
        float segT = saturate(dot(hitPos - p0, seg) / segLenSq);
        float3 closest = p0 + segT * seg;
        sampleVec = closest - hitPos;
        sampleDistSq = dot(sampleVec, sampleVec);
        outSamplePos = closest;
    }

    if (sampleDistSq < 1e-8f)
        return float3(0.0f, 0.0f, 0.0f);

    float invDist = rsqrt(sampleDistSq);
    float dist = sampleDistSq * invDist;
    float3 toLight = sampleVec * invDist;
    outMaxT = dist;

    float ndl = saturate(dot(hitNormal, toLight));
    if (ndl <= 0.0f)
        return float3(0.0f, 0.0f, 0.0f);

    float win = SolariusLightWindow(sampleDistSq, invRangeSq);
    float rangeAtten = saturate(sampleDistSq * attenSlope + attenBias);
    // 0.02 m^2 softening floor prevents near-singularity fireflies when secondary bounce
    // rays graze directly through a point/spot emitter core while staying exact at >= 0.3 m.
    float invSq = (rSrcSq > 0.0f) ? (rSrcSq / max(sampleDistSq + rSrcSq, 0.02f)) : 0.0f;
    float atten = baseWeight * win * rangeAtten * invSq;

    if (lightType == SOLARIUS_LIGHT_TYPE_SPOT && dirValid)
    {
        uint w1c = lightRecords.Load(recBase + 0x1cu);
        float coneScale = f16tof32(w1c & 0xffffu);
        float coneBias = f16tof32(w1c >> 16u);
        float cosTheta = saturate(dot(lightDir, -toLight));
        float coneT = saturate(cosTheta * coneScale + coneBias);
        float coneT2 = coneT * coneT;
        float coneCurve = coneT * saturate(coneT2 * coneT2 * (3.0f - 2.0f * coneT2) + (coneT - coneT2));

        uint w44 = lightRecords.Load(recBase + 0x44u);
        uint w5c = lightRecords.Load(recBase + 0x5cu);
        float axialNear = f16tof32(w5c >> 16u);
        float axialScale = f16tof32(w5c & 0xffffu);
        float axialDist = -dot(toCenter, lightDir);
        float axialT = saturate(max(0.0f, axialDist - axialNear) * axialScale);
        float axLo = f16tof32(w44 & 0xffffu);
        float axHi = f16tof32(w44 >> 16u);
        float axialW = lerp(axHi, axLo, axialT * axialT * (3.0f - 2.0f * axialT));
        // DXIL L11101..L11121 (%10479..%10501): radial distance perpendicular to spot axis.
        float3 perp = -toCenter - axialDist * lightDir;
        float axialEdge = saturate(axialW * sqrt(dot(perp, perp)));
        float axialFade = 1.0f - axialEdge * axialEdge * (3.0f - 2.0f * axialEdge);

        atten *= coneCurve * axialFade;
    }

    // DXIL L12667 (0x3FD45F3060000000 = 1/PI): Point/Spot/Capsule diffuse radiance
    // divides by PI to match RAGE's E / PI IrradianceCache radiometric contract.
    float3 rad = color * (atten * ndl * SOLARIUS_INV_PI);
    return SolariusSanitizeNonNeg(rad);
}

// ---------------------------------------------------------------------------
// 6. LightGrid Indexing, Octahedral Normals, SHaRC Hash, & Sampling Helpers
// ---------------------------------------------------------------------------

bool SolariusLightGridCellIndex(float3 posCamRel, out uint outCellIdx)
{
    outCellIdx = 0u;
    float cellSize = (SolariusIsFinite(SolariusCB.lightgrid_cell_size) && SolariusCB.lightgrid_cell_size > 0.0f)
        ? SolariusCB.lightgrid_cell_size
        : SOLARIUS_LIGHTGRID_CELL_SIZE_M;
    if (!SolariusIsFinite3(posCamRel) || !SolariusIsFinite(cellSize) || cellSize <= 0.0f)
        return false;

    float3 halfExtent = float3(
        float(SOLARIUS_LIGHTGRID_DIM_X) * 0.5f,
        float(SOLARIUS_LIGHTGRID_DIM_Y) * 0.5f,
        float(SOLARIUS_LIGHTGRID_DIM_Z) * 0.5f) * cellSize;
    float3 local = (posCamRel + halfExtent) / cellSize;
    if (!(local.x >= 0.0f && local.x < float(SOLARIUS_LIGHTGRID_DIM_X) &&
          local.y >= 0.0f && local.y < float(SOLARIUS_LIGHTGRID_DIM_Y) &&
          local.z >= 0.0f && local.z < float(SOLARIUS_LIGHTGRID_DIM_Z)))
    {
        return false;
    }
    uint3 c = uint3(local);
    outCellIdx = c.x + (c.y * SOLARIUS_LIGHTGRID_DIM_X)
        + (c.z * SOLARIUS_LIGHTGRID_DIM_X * SOLARIUS_LIGHTGRID_DIM_Y);
    return true;
}

float3 SolariusDecodeOct(float2 octN)
{
    float z = 1.0f - abs(octN.x) - abs(octN.y);
    float t = saturate(-z);
    float2 xy = octN + float2(octN.x >= 0.0f ? -t : t, octN.y >= 0.0f ? -t : t);
    float3 n = float3(xy, z);
    float lenSq = dot(n, n);
    return lenSq > 1e-12f ? (n * rsqrt(lenSq)) : float3(0.0f, 0.0f, 1.0f);
}

// Decodes RAGE's 12-bit RGB8 octahedral normal (matches 34fb51b8a0312e82.compute.hlsl).
float3 SolariusDecodeRageOct12(float3 encRgb)
{
    uint3 nU8 = uint3(saturate(encRgb) * 255.0f + 0.5f);
    uint packed = (nU8.z << 16u) | (nU8.y << 8u) | nU8.x;
    float2 octN = float2(
        float(packed & 0xfffu) * (2.0f / 4095.0f) - 1.0f,
        float((packed >> 12u) & 0xfffu) * (2.0f / 4095.0f) - 1.0f);
    return SolariusDecodeOct(octN);
}

float2 SolariusEncodeOct(float3 n)
{
    float invL1 = 1.0f / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8f);
    float2 p = n.xy * invL1;
    if (n.z < 0.0f)
    {
        float2 s = float2(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f);
        p = (1.0f - abs(p.yx)) * s;
    }
    return clamp(p, -1.0f, 1.0f);
}

uint SolariusPackOct16x2(float3 n)
{
    float2 octN = SolariusEncodeOct(n);
    int2 qOct = int2(round(octN * 32767.0f));
    qOct = clamp(qOct, -32767, 32767);
    uint ux = asuint(qOct.x) & 0xffffu;
    uint uy = asuint(qOct.y) & 0xffffu;
    return ux | (uy << 16u);
}

float3 SolariusUnpackOct16x2(uint packed)
{
    int sx = asint(packed << 16u) >> 16;
    int sy = asint(packed) >> 16;
    float2 octN = clamp(float2(sx, sy) * (1.0f / 32767.0f), -1.0f, 1.0f);
    return SolariusDecodeOct(octN);
}

uint2 SolariusPackHalf4(float4 v)
{
    uint lo = (f32tof16(v.x) & 0xffffu) | ((f32tof16(v.y) & 0xffffu) << 16u);
    uint hi = (f32tof16(v.z) & 0xffffu) | ((f32tof16(v.w) & 0xffffu) << 16u);
    return uint2(lo, hi);
}

float4 SolariusUnpackHalf4(uint2 packed)
{
    return float4(
        f16tof32(packed.x & 0xffffu),
        f16tof32(packed.x >> 16u),
        f16tof32(packed.y & 0xffffu),
        f16tof32(packed.y >> 16u));
}

uint SolariusHash32(uint x)
{
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// 64-bit spatial + normal + LOD SHaRC key (returned as uint2(lo, hi), never 0).
uint2 SolariusSharcKey(float3 posClipmap, float3 worldNormal, float distToCam, float baseCellSize)
{
    float cell0 = max(baseCellSize, 0.05f);
    float lodF = floor(log2(max(distToCam / 16.0f, 1.0f)));
    uint lod = min(uint(max(lodF, 0.0f)), 7u);
    float cellSize = cell0 * float(1u << lod);
    int3 grid = int3(floor(posClipmap / cellSize));

    float3 an = abs(worldNormal);
    uint normBin = 0u;
    if (an.x >= an.y && an.x >= an.z)
        normBin = worldNormal.x >= 0.0f ? 0u : 1u;
    else if (an.y >= an.z)
        normBin = worldNormal.y >= 0.0f ? 2u : 3u;
    else
        normBin = worldNormal.z >= 0.0f ? 4u : 5u;

    uint gx = asuint(grid.x);
    uint gy = asuint(grid.y);
    uint gz = asuint(grid.z);
    uint hLo = SolariusHash32(gx ^ (gy * 0x9e3779b1u) ^ (gz * 0x85ebca6bu));
    uint hHi = SolariusHash32(hLo ^ (normBin * 0xc2b2ae35u) ^ (lod * 0x27d4eb2fu) ^ gz);
    if (hLo == 0u && hHi == 0u)
        hLo = 1u;
    return uint2(hLo, hHi);
}

void SolariusBuildONB(float3 n, out float3 tangent, out float3 bitangent)
{
    float s = n.z >= 0.0f ? 1.0f : -1.0f;
    float a = -rcp(s + n.z);
    float b = n.x * n.y * a;
    tangent = float3(1.0f + s * n.x * n.x * a, s * b, -s * n.x);
    bitangent = float3(b, s + n.y * n.y * a, -n.y);
}

uint SolariusOwenScramble(uint x, uint seed)
{
    x = reversebits(x);
    x ^= x * 0x3d20adeau;
    x += seed;
    x *= (seed >> 16u) | 1u;
    x ^= x * 0x05526c56u;
    x ^= x * 0x53a22864u;
    return reversebits(x);
}

uint SolariusSobol2D_Y(uint idx)
{
    uint r = 0u;
    uint v = 0x80000000u;
    [unroll]
    for (uint i = 0u; i < 16u; ++i)
    {
        if ((idx & (1u << i)) != 0u)
            r ^= v;
        v ^= v >> 1u;
    }
    return r;
}

float2 SolariusScrambledSobol2D(uint sampleIdx, uint seedX, uint seedY)
{
    uint idx = SolariusOwenScramble(sampleIdx, seedX ^ 0x68bc21ebu);
    uint x = SolariusOwenScramble(reversebits(idx), seedX);
    uint y = SolariusOwenScramble(SolariusSobol2D_Y(idx), seedY);
    return float2(x, y) * (1.0f / 4294967296.0f);
}

// Jimenez Interleaved Gradient Noise with temporal R2 offset: pushes sampling error
// into high spatial frequency (blue-noise spectrum) so #5046 and DLSS-RR remove it cleanly.
float SolariusIGN(uint2 pix, uint frameIdx)
{
    float2 p = float2(pix) + 5.588238f * float(frameIdx & 63u);
    return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f))));
}

// Plastic-constant R2 2D low-discrepancy sequence shifted by per-pixel blue-noise jitter.
float2 SolariusR2(uint idx, float2 jitter)
{
    return frac(jitter + float2(0.7548776662f, 0.5698402910f) * float(idx));
}

// Cosine-weighted hemisphere direction + PDF (cosTheta / PI).
float3 SolariusCosineHemisphere(float3 normal, float2 u, out float outPdf)
{
    float r = sqrt(saturate(u.x));
    float phi = SOLARIUS_TWO_PI * u.y;
    float sinPhi, cosPhi;
    sincos(phi, sinPhi, cosPhi);
    float3 local = float3(r * cosPhi, r * sinPhi, sqrt(max(0.0f, 1.0f - saturate(u.x))));
    float3 tangent, bitangent;
    SolariusBuildONB(normal, tangent, bitangent);
    outPdf = local.z * SOLARIUS_INV_PI;
    return normalize(tangent * local.x + bitangent * local.y + normal * local.z);
}

// Stores a 48-byte ReSTIR GI reservoir into a raw byte-address buffer.
void SolariusStoreReservoir(RWByteAddressBuffer resBuf, uint pixIdx, SolariusReservoir r)
{
    uint base = pixIdx * SOLARIUS_RESERVOIR_BYTES;
    resBuf.Store4(base + 0u, uint4(
        asuint(r.sample_pos.x),
        asuint(r.sample_pos.y),
        asuint(r.sample_pos.z),
        r.sample_normal_oct));
    resBuf.Store4(base + 16u, uint4(
        r.radiance_f16_packed.x,
        r.radiance_f16_packed.y,
        asuint(r.weight_sum),
        asuint(r.target_pdf)));
    resBuf.Store4(base + 32u, uint4(
        asuint(r.visible_pos.x),
        asuint(r.visible_pos.y),
        asuint(r.visible_pos.z),
        r.m_and_flags));
}

// Clears a 48-byte ReSTIR GI reservoir slot (sky/invalid/debug pixels).
void SolariusStoreEmptyReservoir(RWByteAddressBuffer resBuf, uint pixIdx)
{
    uint base = pixIdx * SOLARIUS_RESERVOIR_BYTES;
    uint4 zero4 = uint4(0u, 0u, 0u, 0u);
    resBuf.Store4(base + 0u, zero4);
    resBuf.Store4(base + 16u, zero4);
    resBuf.Store4(base + 32u, zero4);
}

// Loads a 48-byte ReSTIR GI reservoir from a raw byte-address buffer.
SolariusReservoir SolariusLoadReservoir(RWByteAddressBuffer resBuf, uint pixIdx)
{
    uint base = pixIdx * SOLARIUS_RESERVOIR_BYTES;
    uint4 w0 = resBuf.Load4(base + 0u);
    uint4 w1 = resBuf.Load4(base + 16u);
    uint4 w2 = resBuf.Load4(base + 32u);

    SolariusReservoir r;
    r.sample_pos = asfloat(w0.xyz);
    r.sample_normal_oct = w0.w;
    r.radiance_f16_packed = w1.xy;
    r.weight_sum = asfloat(w1.z);
    r.target_pdf = asfloat(w1.w);
    r.visible_pos = asfloat(w2.xyz);
    r.m_and_flags = w2.w;
    return r;
}

// Unified ReSTIR GI shift-mapping Jacobian for both geometry hits (area-to-solid-angle)
// and directional sky-miss samples (hemisphere cosine ratio).
// Returns:
//   0 = invalid / singular geometry fold (skip neighbor from both numerator & denominator)
//   1 = valid surface geometry but outside dst hemisphere (contributes 0 radiance, keeps M)
//   2 = valid shift with finite clamped outScale in [0.25, 2.5]
uint SolariusEvalSampleShift(
    float3 dstPos,
    float3 dstNormal,
    float3 srcPos,
    float3 srcNormal,
    float3 samplePos,
    uint sampleNormalOct,
    bool isSky,
    out float outScale)
{
    outScale = 0.0f;
    if (!SolariusIsFinite3(dstPos) || !SolariusIsFinite3(srcPos) || !SolariusIsFinite3(samplePos))
        return 0u;

    if (isSky)
    {
        float dLenSq = dot(samplePos, samplePos);
        if (!SolariusIsFinite(dLenSq) || dLenSq < 1e-8f)
            return 0u;
        float3 dir = samplePos * rsqrt(dLenSq);
        float cosDst = dot(dstNormal, dir);
        float cosSrc = dot(srcNormal, dir);
        if (cosDst <= 0.01f)
            return 1u;
        if (cosSrc <= 0.01f)
            return 0u;
        float scale = cosDst / cosSrc;
        if (!SolariusIsFinite(scale) || scale < 0.1f || scale > 10.0f)
            return 0u;
        outScale = clamp(scale, 0.25f, 2.5f);
        return 2u;
    }

    float3 vDst = samplePos - dstPos;
    float3 vSrc = samplePos - srcPos;
    float dDst = length(vDst);
    float dSrc = length(vSrc);
    if (!SolariusIsFinite(dDst) || !SolariusIsFinite(dSrc) || dDst < 0.02f || dSrc < 0.02f)
        return 0u;

    float3 dirDst = vDst / dDst;
    float3 dirSrc = vSrc / dSrc;
    float cosDst = dot(dstNormal, dirDst);
    float cosSrc = dot(srcNormal, dirSrc);
    if (cosDst <= 0.01f)
        return 1u;
    if (cosSrc <= 0.01f)
        return 0u;

    float3 hitNormal = SolariusUnpackOct16x2(sampleNormalOct);
    float phiDst = abs(dot(hitNormal, -dirDst));
    float phiSrc = abs(dot(hitNormal, -dirSrc));
    if (phiDst < 0.05f || phiSrc < 0.05f)
        return 0u;

    float scale = (cosDst / cosSrc) * (phiDst / phiSrc) * ((dSrc * dSrc) / (dDst * dDst));
    if (!SolariusIsFinite(scale) || scale < 0.1f || scale > 10.0f)
        return 0u;

    outScale = clamp(scale, 0.25f, 2.5f);
    return 2u;
}

// Encodes positive HDR linear RGB into shared-exponent R9G9B9E5_SHAREDEXP bits
// for R32_UINT GI targets (matches RAGE / 34fb51b8a0312e82 bit layout exactly).
uint SolariusPackRgb9e5(float3 rgb)
{
    float3 c = clamp(rgb, 0.0f, 65408.0f);
    float maxC = max(max(c.x, c.y), max(c.z, asfloat(0x37800000u)));
    uint expBits = (asuint(maxC) + 0x07804000u) & 0x7f800000u;
    float bias = asfloat(expBits);
    uint r = asuint(c.x + bias) & 0x1ffu;
    uint g = asuint(c.y + bias) & 0x1ffu;
    uint b = asuint(c.z + bias) & 0x1ffu;
    uint sharedE = (expBits << 4u) + 0x10000000u;
    return sharedE | (b << 18u) | (g << 9u) | r;
}

#endif
