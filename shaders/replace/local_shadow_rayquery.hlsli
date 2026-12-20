#ifndef LOCAL_SHADOW_RAYQUERY_INCLUDED
#define LOCAL_SHADOW_RAYQUERY_INCLUDED
#include "view_heap_layout.hlsli"

// Resources and addressing
cbuffer LocalDispatch : register(b0)
{
    uint LocalTableA : packoffset(c1.x);
    uint LocalTableB : packoffset(c1.y);
    uint LocalGroupBase : packoffset(c1.w);
};

SamplerState LocalWrap : register(s0);
SamplerState LocalClamp : register(s1);
RaytracingAccelerationStructure LocalDefaultScene : register(t248, space1);
ByteAddressBuffer LocalTableWords : register(t252, space1);
ByteAddressBuffer LocalShifts : register(t253, space1);
ByteAddressBuffer LocalViewInfo : register(t255, space1);

struct LocalHit
{
    bool hit;
    bool capped;
    bool adaptiveSkip;
    float t;
    uint instance;
    uint contribution;
    uint geometry;
    uint primitive;
    float2 bary;
    bool front;
    float weight;
    float visibility;
};

// A and B refer to the two descriptor tables. All offsets here are bytes.
uint LocalA(uint off) { return LocalTableWords.Load(((LocalTableA + off) >> 5u) * 4u); }
uint LocalB(uint off) { return LocalTableWords.Load(((LocalTableB + off) >> 5u) * 4u); }

uint SlotShift(uint slot)
{
    return slot < NULL_SLOT ? LocalShifts.Load(slot * 4u) : 0u;
}

uint SlotStride(uint slot)
{
    if (slot >= TITLE_LIMIT) return 0u;
    return LocalViewInfo.Load(slot * 4u) & 0x3fffffffu;
}

// Bit 31 denotes an inline slice in units of 16 bytes. Otherwise the
// word is already a host descriptor index, possibly in the staged region.
uint LocalBufferBase(uint word)
{
    return (word & 0x80000000u) ? word << 4u : SlotShift(word);
}

// The host's general null descriptor is a texture. Do not access that
// descriptor through a raw buffer handle if a table entry is absent.
struct LocalByteView
{
    uint slot;

    uint Load(uint address)
    {
        if (slot >= NULL_SLOT) return 0u;
        ByteAddressBuffer data = ResourceDescriptorHeap[slot];
        return data.Load(address);
    }

    uint3 Load3(uint address)
    {
        if (slot >= NULL_SLOT) return 0u;
        ByteAddressBuffer data = ResourceDescriptorHeap[slot];
        return data.Load3(address);
    }
};

struct LocalBuf
{
    uint slot;
    uint base;

    uint Load(uint off)
    {
        if (slot >= NULL_SLOT) return 0u;
        ByteAddressBuffer data = ResourceDescriptorHeap[slot];
        return data.Load(base + off);
    }

    uint2 Load2(uint off)
    {
        if (slot >= NULL_SLOT) return 0u;
        ByteAddressBuffer data = ResourceDescriptorHeap[slot];
        return data.Load2(base + off);
    }

    uint3 Load3(uint off)
    {
        if (slot >= NULL_SLOT) return 0u;
        ByteAddressBuffer data = ResourceDescriptorHeap[slot];
        return data.Load3(base + off);
    }

    uint4 Load4(uint off)
    {
        if (slot >= NULL_SLOT) return 0u;
        ByteAddressBuffer data = ResourceDescriptorHeap[slot];
        return data.Load4(base + off);
    }
};

LocalBuf LocalOpen(uint word)
{
    LocalBuf buf;
    bool isInline = (word & 0x80000000u) != 0u;
    buf.slot = isInline ? HEAP_VIEW_SLOT : word;
    buf.base = isInline ? (word << 4u) : SlotShift(word);
    return buf;
}

LocalBuf LocalOpenA(uint off) { return LocalOpen(LocalA(off)); }
LocalBuf LocalOpenB(uint off) { return LocalOpen(LocalB(off)); }

LocalByteView LocalRaw(uint word)
{
    LocalByteView view;
    view.slot = (word & 0x80000000u) ? HEAP_VIEW_SLOT : word;
    return view;
}

uint LocalRead(uint word, uint off)
{
    return LocalRaw(word).Load(LocalBufferBase(word) + off);
}

uint A1640(uint off) { return LocalRead(LocalA(0x1640u), off); }
uint A15C0(uint off) { return LocalRead(LocalA(0x15c0u), off); }
uint A16C0(uint off) { return LocalRead(LocalA(0x16c0u), off); }
uint A300(uint off)  { return LocalRead(LocalA(0x300u), off); }
uint A360(uint off)  { return LocalRead(LocalA(0x360u), off); }
uint A140(uint off)  { return LocalRead(LocalA(0x140u), off); }
uint B40(uint off)   { return LocalRead(LocalB(0x40u), off); }
uint B80(uint off)   { return LocalRead(LocalB(0x80u), off); }
uint BA0(uint off)   { return LocalRead(LocalB(0xa0u), off); }
uint BC0(uint off)   { return LocalRead(LocalB(0xc0u), off); }

uint A280(uint i, uint off) { return LocalRead(LocalA(0x280u), i * 116u + off); }
uint A3E0(uint i, uint off) { return LocalRead(LocalA(0x3e0u), i * 32u + off); }
uint A540(uint i, uint off) { return LocalRead(LocalA(0x540u), i * 48u + off); }
uint AE0(uint i, uint off)  { return LocalRead(LocalA(0xe0u), i * 32u + off); }
uint A5A0(uint i, uint off) { return LocalRead(LocalA(0x5a0u), i * 48u + off); }
#define A1C0 LocalRaw(LocalA(0x1c0u))

// Formatted dwords are element-indexed, with no raw byte adjustment.
// Typeless R32 views are presented as float by the host.
uint LocalFormattedWord(uint slot, uint index, uint info)
{
    if (info & 0x80000000u)
    {
        if (info & 0x40000000u)
        {
            Buffer<int> signedData = ResourceDescriptorHeap[NonUniformResourceIndex(slot)];
            return asuint(signedData.Load(index));
        }
        Buffer<uint> unsignedData = ResourceDescriptorHeap[NonUniformResourceIndex(slot)];
        return unsignedData.Load(index);
    }
    Buffer<float4> data = ResourceDescriptorHeap[NonUniformResourceIndex(slot)];
    return asuint(data.Load(index).x);
}

uint LocalTypedUint(uint slot, uint index)
{
    if (slot == 0u || slot >= TITLE_LIMIT) return 0u;
    uint info = LocalViewInfo.Load(slot * 4u);
    uint stride = info & 0x3fffffffu;
    if ((stride != 2u && stride != 4u) || (SlotShift(slot) & 0x80u)) return 0u;
    return LocalFormattedWord(slot, index, info);
}

uint LocalTableUint(uint slot, uint index)
{
    if (slot >= NULL_SLOT) return 0u;
    uint info = slot < TITLE_LIMIT ? LocalViewInfo.Load(slot * 4u) : 0u;
    return LocalFormattedWord(slot, index, info);
}

uint A1A0(uint i) { return LocalTableUint(LocalA(0x1a0u), i); }
uint A520(uint i) { return LocalTableUint(LocalA(0x520u), i); }

RWByteAddressBuffer LocalWritable(uint off)
{
    RWByteAddressBuffer data = ResourceDescriptorHeap[LocalB(off)];
    return data;
}

uint LocalTileWord(uint off, uint i, uint member)
{
    uint addr = LocalBufferBase(LocalB(off)) + i * 4u + member;
    return LocalWritable(off).Load(addr);
}

#define B180 LocalWritable(0x180u)
#if LOCAL_SCALE == 2 || LOCAL_SCALE == 8
#define B1A0 LocalWritable(0x1a0u)
uint B1C0(uint i, uint off) { return LocalTileWord(0x1c0u, i, off); }
#else
#define B1C0 LocalWritable(0x1c0u)
uint B1A0(uint i, uint off) { return LocalTileWord(0x1a0u, i, off); }
#endif

Texture2D<float4> LocalColor(uint slot)
{
    Texture2D<float4> tex = ResourceDescriptorHeap[slot];
    return tex;
}

Texture2D<float> LocalScalar(uint slot)
{
    Texture2D<float> tex = ResourceDescriptorHeap[slot];
    return tex;
}

Texture2DArray<float> LocalSlices(uint slot)
{
    Texture2DArray<float> tex = ResourceDescriptorHeap[slot];
    return tex;
}

Texture2D<uint4> LocalChannels(uint slot)
{
    Texture2D<uint4> tex = ResourceDescriptorHeap[slot];
    return tex;
}

Texture2D<uint> LocalPacked(uint slot)
{
    Texture2D<uint> tex = ResourceDescriptorHeap[slot];
    return tex;
}

RWTexture2D<uint> LocalAtlas(uint off)
{
    RWTexture2D<uint> tex = ResourceDescriptorHeap[LocalB(off)];
    return tex;
}

#define AFA0  LocalColor(LocalA(0xfa0u))
#define A1240 LocalColor(LocalA(0x1240u))
#define A920  LocalColor(LocalA(0x920u))
#define ABC0  LocalColor(LocalA(0xbc0u))
#define A13C0 LocalColor(LocalA(0x13c0u))
#define ADA0  LocalColor(LocalA(0xda0u))
#define A5C0  LocalColor(LocalA(0x5c0u))
#define AF80  LocalScalar(LocalA(0xf80u))
#define ADC0  LocalScalar(LocalA(0xdc0u))
#define A1120 LocalSlices(LocalA(0x1120u))
#define A6C0  LocalChannels(LocalA(0x6c0u))

#define B120 LocalColor(LocalB(0x120u))
#define B100 LocalScalar(LocalB(0x100u))
#define BE0  LocalPacked(LocalB(0xe0u))
#define B140 LocalPacked(LocalB(0x140u))
#define B160 LocalPacked(LocalB(0x160u))
#define B1E0 LocalAtlas(0x1e0u)
#define B200 LocalAtlas(0x200u)
#define B220 LocalAtlas(0x220u)
#define B240 LocalAtlas(0x240u)
#define B260 LocalAtlas(0x260u)
#define B280 LocalAtlas(0x280u)
#define B2A0 LocalAtlas(0x2a0u)

// Candidate opacity
// Validate title slots before heap access. Shift bit 7 identifies an acceleration structure.
bool LocalAlphaView(uint slot, uint expectedStride)
{
    if (slot == 0u || slot >= TITLE_LIMIT)
        return false;
    return SlotStride(slot) == expectedStride && (SlotShift(slot) & 0x80u) == 0u;
}

// Full 2758..29c0. The addresses here are relative to the title's raw view.
uint LocalIndexHalf(ByteAddressBuffer data, uint lead, uint address)
{
    uint pair = data.Load(lead + (address & 0x7ffffffcu));
    return (pair >> ((address & 2u) * 8u)) & 0xffffu;
}

uint3 LocalReadFace(uint slot, uint primitiveIndex, bool reverseOrder)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[NonUniformResourceIndex(slot)];
    uint lead = SlotShift(slot);
    uint2 header = data.Load2(lead);
    uint faceBase = 12u + ((header.x & 0x1ffffu) << 4u);
    uint face = data.Load(lead + faceBase + 4u * primitiveIndex);
    uint2 block = data.Load2(lead + 12u + ((face >> 21u) << 4u));
    uint first = (block.y & 0xffffu) | ((block.x << 2u) & 0x10000u);
    uint indexBase = faceBase + 4u * header.y + 2u * first;
    uint3 address = indexBase + 2u * (uint3(face, face >> 7u, face >> 14u) & 127u);
    uint3 indices = uint3(LocalIndexHalf(data, lead, address.x),
                          LocalIndexHalf(data, lead, address.y),
                          LocalIndexHalf(data, lead, address.z));
    return reverseOrder ? indices.zyx : indices;
}

uint3 LocalPackedTriangle(uint slot, uint primitiveIndex, bool reverseOrder)
{
    if (!LocalAlphaView(slot, 1u))
        return uint3(0u, 0u, 0u);
    return LocalReadFace(slot, primitiveIndex, reverseOrder);
}

uint LocalAttributeAddress(uint layoutWord, uint index)
{
    uint base = (layoutWord >> 7u) & 0x01fffffcu;
    uint stride = (layoutWord >> 3u) & 60u;
    return base + stride * index;
}

// Full 2a00..2cd0. The typed SNORM instruction supplies its own format.
float2 LocalVertexUV(ByteAddressBuffer data, uint lead, uint layoutWord, uint index)
{
    uint address = lead + LocalAttributeAddress(layoutWord, index);
    if ((layoutWord & 15u) == 2u)
        return asfloat(data.Load2(address));

    uint pair = data.Load(address);
    int2 signedUV = int2(asint(pair << 16u), asint(pair)) >> 16;
    float2 uv = max(-1.0f, float2(signedUV) * (1.0f / 32767.0f));
    return uv * asfloat(data.Load(lead + 124u));
}

float2 LocalTriangleUV(ByteAddressBuffer data, uint lead, uint field, uint3 indices, float2 bary)
{
    uint layoutWord = data.Load(lead + field);
    float2 a = LocalVertexUV(data, lead, layoutWord, indices.x);
    float2 b = LocalVertexUV(data, lead, layoutWord, indices.y);
    float2 c = LocalVertexUV(data, lead, layoutWord, indices.z);
    float2 ab = mad(1.0f - bary.x - bary.y, a, bary.x * b);
    return mad(bary.y, c, ab);
}

// Full 2d60..2e64. GetDimensions reports the extent at the view's first mip.
float LocalAlphaLod(Texture2D<float4> tex, float rayT, float coneSlope)
{
    uint width, height, levels;
    tex.GetDimensions(0u, width, height, levels);
    float diameter = 2.0f * (coneSlope * rayT);
    float requested = log2(max(diameter, 1.0f / 128.0f)) + 7.0f;
    float limit = log2(max(64.0f, float(min(width, height)))) - 6.0f;
    return min(requested, limit);
}

bool LocalAcceptCandidate(LocalBuf a280, uint instanceID, uint contribution, uint geometryIndex,
                          uint primitiveIndex, float2 bary, float rayT, bool committedFront,
                          uint2 matchKeys, float matchLimit, float coneSlope)
{
    // Full 2490..25c4. The front-face bit is from the previous committed hit.
    uint shortKey = (((instanceID >> 7u) & 0x1ffffu) << 4u) | ((contribution >> 20u) & 15u);
    uint fullKey = shortKey | ((instanceID & 127u) << 21u);
    bool matched = fullKey == matchKeys.x || shortKey == (matchKeys.y & 0x7fffffffu);
    if (matched && ((matchKeys.y >> 31u) != 0u || (committedFront && matchLimit < rayT)))
        return false;

    uint row = ((contribution & 0x3fffu) + geometryIndex) * 116u;
    uint flags = a280.Load(row);
    if ((flags & 0x3c000u) != 0u)
        return false;
    float cutoff = asfloat(a280.Load(row + 84u));
    if (!(cutoff > 0.0f))
        return true;

    uint2 meshSlots = a280.Load2(row + 12u);
    uint indexSlot = meshSlots.x;
    uint vertexSlot = meshSlots.y;
    uint primarySlot = a280.Load(row + 52u);
    if (!LocalAlphaView(indexSlot, 1u) || !LocalAlphaView(vertexSlot, 1u) || !LocalAlphaView(primarySlot, 0u))
        return false;

    bool reverseOrder = (a280.Load(row + 4u) & 64u) != 0u;
    uint3 indices = LocalReadFace(indexSlot, primitiveIndex, reverseOrder);
    ByteAddressBuffer vertices = ResourceDescriptorHeap[NonUniformResourceIndex(vertexSlot)];
    uint lead = SlotShift(vertexSlot);
    float2 uv = LocalTriangleUV(vertices, lead, 12u, indices, bary);
    float4 scaleBias = asfloat(a280.Load4(row + 68u));
    Texture2D<float4> primary = ResourceDescriptorHeap[NonUniformResourceIndex(primarySlot)];
    float lod = LocalAlphaLod(primary, rayT, coneSlope);
    float alpha = primary.SampleLevel(LocalWrap, mad(scaleBias.xy, uv, scaleBias.zw), lod).a;
    if (!(alpha >= cutoff))
        return false;
    if ((flags & (1u << 18u)) == 0u)
        return true;

    // Full 2ef8..3398. The first vertex selects the two rows and the mask.
    uint selectorLayout = vertices.Load(lead + 4u);
    uint selector = vertices.Load(lead + LocalAttributeAddress(selectorLayout, indices.x));
    uint entry = (((selector >> 8u) & 255u) * 63u) / 255u;
    LocalBuf a1c0 = LocalOpenA(0x1c0u);
    uint table = a280.Load(row + 56u) + 16u * entry;
    float3 rowU = asfloat(a1c0.Load3(table + 528u));
    float3 rowV = asfloat(a1c0.Load3(table + 656u));
    uint maskSlot = a1c0.Load(table + 0x790u);
    if (!LocalAlphaView(maskSlot, 0u))
        return false;

    float2 uv2 = LocalTriangleUV(vertices, lead, 16u, indices, bary);
    float2 maskUV = mad(uv2.y, float2(rowU.y, rowV.y), uv2.x * float2(rowU.x, rowV.x));
    maskUV += float2(rowU.z, rowV.z);
    Texture2D<float4> mask = ResourceDescriptorHeap[NonUniformResourceIndex(maskSlot)];
    return mask.SampleLevel(LocalWrap, maskUV, lod).a >= 0.125f;
}

// Material response
// One sign bit below each even mantissa, one exponent for the whole vector.
float3 LocalMaterialVector(uint bits)
{
    uint3 fields = uint3(bits, bits >> 9u, bits >> 18u);
    float scale = exp2(float(int(bits >> 27u) - 24));
    float3 magnitude = float3(fields & 0x1feu) * scale;
    return asfloat(asuint(magnitude) | (fields << 31u));
}

float LocalMaterialLength(float3 value)
{
    precise float xy = mad(value.x, value.x, value.y * value.y);
    precise float squared = mad(value.z, value.z, xy);
    return saturate(sqrt(squared));
}

uint LocalMaterialRecord(LocalHit h)
{
    return (h.contribution & 0x3fffu) + h.geometry;
}

bool LocalMaterialAdaptiveSkip(LocalBuf a280, LocalHit h)
{
    uint flags = a280.Load(LocalMaterialRecord(h) * 116u);
    return (flags & 23u) == 3u;
}

// Motion of the committed triangle. The optional vertex stream replaces the record vector.
float LocalMaterialWeight(LocalBuf a280, LocalHit h)
{
    uint row = LocalMaterialRecord(h) * 116u;
    if (a280.Load(row + 8u) != A300(0x710u))
        return 0.0f;
    if ((a280.Load(row + 4u) & 8u) != 0u)
        return 1.0f;

    uint vectorSlot = a280.Load(row + 20u);
    if (vectorSlot == 0u)
        return LocalMaterialLength(LocalMaterialVector(a280.Load(row + 88u)));

    uint indexSlot = a280.Load(row + 12u);
    uint indexBase = a280.Load(row + 24u);
    uint3 indices;
    [branch]
    if ((indexBase & 0x80000000u) != 0u)
    {
        indices = LocalPackedTriangle(indexSlot, h.primitive, false);
    }
    else
    {
        uint start = indexBase + 3u * h.primitive;
        indices.x = LocalTypedUint(indexSlot, start);
        indices.y = LocalTypedUint(indexSlot, start + 1u);
        indices.z = LocalTypedUint(indexSlot, start + 2u);
    }

    // The stream stores motion in element 1 of each vertex.
    uint2 vtxMeta = a280.Load2(row + 28u);
    uint3 elements = (indices + vtxMeta.x) * vtxMeta.y + 1u;
    float3 a = LocalMaterialVector(LocalTypedUint(vectorSlot, elements.x));
    float3 b = LocalMaterialVector(LocalTypedUint(vectorSlot, elements.y));
    float3 c = LocalMaterialVector(LocalTypedUint(vectorSlot, elements.z));
    precise float residual = (1.0f - h.bary.x) - h.bary.y;
    precise float3 ab = mad(h.bary.x, b, residual * a);
    precise float3 result = mad(h.bary.y, c, ab);
    return LocalMaterialLength(result);
}

// Ray traversal
LocalHit TraceLocal(RayDesc ray, uint tlasSlot, uint2 matchKeys, float matchLimit, float coneSlope)
{
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
             RAY_FLAG_CULL_BACK_FACING_TRIANGLES |
             RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;

    // A360 + 0x60, low 24 bits. A stale light slot may have been recycled.
    bool useLightScene = false;
    if (tlasSlot != 0u && tlasSlot < TITLE_LIMIT)
        useLightScene = (SlotShift(tlasSlot) & 0x80u) != 0u;
    [branch]
    if (useLightScene)
    {
        RaytracingAccelerationStructure lightScene =
            ResourceDescriptorHeap[NonUniformResourceIndex(tlasSlot)];
        query.TraceRayInline(lightScene, RAY_FLAG_NONE, 0xd5u, ray);
    }
    else
    {
        query.TraceRayInline(LocalDefaultScene, RAY_FLAG_NONE, 0xd5u, ray);
    }

    LocalBuf a280 = LocalOpenA(0x280u);
    LocalHit h = (LocalHit)0;
    uint passes = 0u;
    [loop]
    while (query.Proceed())
    {
        // DXR exposes candidate passes here. Internal BVH node visits are hidden.
        h.capped = ++passes > 0xfffeu;
        // Full checks the cap before intersection. The paired walks in
        // the other variants process the last node before stopping.
#if LOCAL_SCALE == 1 && !LOCAL_ADAPTIVE
        bool processCandidate = !h.capped;
#else
        bool processCandidate = true;
#endif
        if (processCandidate && query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            bool committedFront = false;
            if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
                committedFront = query.CommittedTriangleFrontFace();

            if (LocalAcceptCandidate(a280, query.CandidateInstanceID(),
                                     query.CandidateInstanceContributionToHitGroupIndex(),
                                     query.CandidateGeometryIndex(), query.CandidatePrimitiveIndex(),
                                     query.CandidateTriangleBarycentrics(), query.CandidateTriangleRayT(),
                                     committedFront, matchKeys, matchLimit, coneSlope))
                query.CommitNonOpaqueTriangleHit();
        }
        if (h.capped)
        {
            query.Abort();
            break;
        }
    }

    // The traversal limit also produces an occluder. Without a committed
    // triangle the distance still holds TMax and there is no material to read.
    h.t = h.capped ? ray.TMax : -1000.0f;
    h.visibility = h.capped ? 0.0f : 1.0f;
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        h.hit = true;
        h.t = query.CommittedRayT();
        h.instance = query.CommittedInstanceID();
        h.contribution = query.CommittedInstanceContributionToHitGroupIndex();
        h.geometry = query.CommittedGeometryIndex();
        h.primitive = query.CommittedPrimitiveIndex();
        h.bary = query.CommittedTriangleBarycentrics();
        h.front = query.CommittedTriangleFrontFace();
        h.visibility = 0.0f;
        h.weight = LocalMaterialWeight(a280, h);
#if LOCAL_ADAPTIVE
        h.adaptiveSkip = LocalMaterialAdaptiveSkip(a280, h);
#endif
    }
    return h;
}

// Shadow resolve
// Local shadow reconstruction. The dispatch maps consecutive sets of four
// SV_GroupIndex values onto 2x2 quads of ray origins.
struct ResolveRay
{
    float visibility;
    float blockerT;
    float motion;
    float depth;
    float3 position;
    float3 toLight;
    bool adaptiveSkip;
};

#if LOCAL_ADAPTIVE
static const uint RsPixels = 2;
groupshared uint RsVotes;
#else
static const uint RsPixels = LOCAL_SCALE;
#endif
static const uint RsThreads = RsPixels == 1 ? 64 : 32;
static const uint RsWidth = RsPixels == 8 ? 4 : min(RsPixels, 2u);
static const uint RsTileThreads = 64 / RsPixels;
static const uint RsTiles = RsThreads / RsTileThreads;

float RsFootprint(LocalBuf a360, uint lightBase, float3 position, float t)
{
    float3 center = asfloat(a360.Load3(lightBase));
    uint radii = a360.Load(lightBase + 128u);
    float radius = max(0.0001, max(f16tof32(radii), f16tof32(radii >> 16)));
    return max(0.0, radius * (t / length(center - position)));
}

bool RsMoving(LocalBuf a360, float a1640_c0, uint a16c0_d4, uint lightBase, ResolveRay ray, float footprint)
{
    float extra = (a360.Load(lightBase + 108u) & (1u << 22)) ? f16tof32(a360.Load(lightBase + 132u)) : 0.0;
    float change = ray.motion + extra;
    float unit = a1640_c0 * ray.depth;
    return (change > max(0.001, footprint * 0.02) && change > unit * RsPixels)
        || a16c0_d4 != 0;
}

bool ResolveNeedsExtra(uint lane, uint lightBase, uint oldFlags, ResolveRay first)
{
#if LOCAL_ADAPTIVE
    LocalBuf a360 = LocalOpenA(0x360u);
    float a1640_c0 = asfloat(A1640(0xc0));
    uint a16c0_d4 = A16C0(0xd4);
    bool moving = RsMoving(a360, a1640_c0, a16c0_d4, lightBase, first,
                           RsFootprint(a360, lightBase, first.position, first.blockerT));
    uint vote = uint(moving || (oldFlags & 2u) != 0) | (uint(first.adaptiveSkip) << 1)
              | (first.visibility == 0.0 ? 4u : 8u);
    uint votes = WaveActiveBitOr(vote);
    if (WaveGetLaneCount() < RsThreads)
    {
        if (lane == 0) RsVotes = 0;
        GroupMemoryBarrierWithGroupSync();
        if (WaveIsFirstLane()) InterlockedOr(RsVotes, votes);
        GroupMemoryBarrierWithGroupSync();
        votes = RsVotes;
    }
    bool refine = (a360.Load(lightBase + 108u) & (1u << 21)) != 0 && votes == 13u;
    return refine;
#else
    return false;
#endif
}

struct RsValue
{
    float shadow;
    uint count;
};

struct RsContext
{
    float bc0_8;
    float bc0_12;
    float2 size;
    float2 invSize;
    float unitScale;
    float3 currMat0;
    float3 currMat1;
    float3 currMat2;
    float3 prevMat0;
    float3 prevMat1;
    float3 prevMat2;
    float3 shift;
    uint columns;
    uint phase;
    uint b80Min;
    uint b80Max;
    int2 ba0Origin;
    float4 quadSamples;
    float4 quadDepths;
};

groupshared float2 RsSource[RsThreads];
groupshared uint RsReset;
groupshared uint RsMinimum;
groupshared uint RsVariation;
groupshared uint RsAddress[RsTiles];

float RsDepth(Texture2D<uint4> texA6C0, Texture2D<float> texADC0, RsContext ctx, uint2 pixel)
{
    uint tag = texA6C0.Load(int3(pixel, 0)).y;
    bool negative = (tag & 3u) == 1 || (tag & 7u) == 2 || (tag & 64u) != 0;
    float raw = texADC0.Load(int3(pixel, 0));
    float z = ctx.bc0_8 / (ctx.bc0_12 + 1.0 - raw);
    return negative ? -z : z;
}

RsValue RsSpatial(RsContext ctx, float z, bool moving)
{
    float4 weights = float4(abs(1.0 - abs(z) / abs(ctx.quadDepths)) < 0.025);
    float n = dot(weights, 1.0.xxxx);
    RsValue result;
    result.count = uint(!moving && n > 0.0);
    result.shadow = n > 0.0 ? dot(ctx.quadSamples, weights / n) : dot(ctx.quadSamples, 0.25.xxxx);
    return result;
}

uint2 RsHistoryPixel(uint columns, uint slot, uint2 withinTile)
{
    return uint2(slot % columns, slot / columns) * 8 + withinTile;
}

// Select one of the four bilinear taps using the cumulative row weights.
uint2 RsCorner(Texture2DArray<float> texA1120, uint phase, float2 fraction, uint2 localPixel)
{
    float noise = texA1120.Load(int4(localPixel & 63u, 0, 0));
    float random = frac(mad(0.61803398875, float(phase), noise));
    float left = 1.0 - fraction.x;
    float top = 1.0 - fraction.y;
    float split = mad(left, fraction.y, top);
    float test = random * mad(fraction.x, fraction.y, split);
    return uint2(test > top ? test > split : test > left * top, test > top);
}

RsValue RsReadPast(Texture2D<uint> texB140, Texture2D<uint> texB160, Texture2D<uint> texBE0,
                   RsContext ctx, uint2 basePixel, uint2 corner, float current)
{
    uint2 within = (basePixel & 7u) + corner;
    int2 tile = (ctx.ba0Origin + int2(basePixel)) / 8 + int2(within >> 3);
    uint key = texB140.Load(int3(tile, 0));
    RsValue history;
    history.shadow = current;
    history.count = 0;
    if (key != 0xffffffffu)
    {
        if (key < 256)
        {
            history.shadow = float(key) / 255.0;
            history.count = texB160.Load(int3(tile, 0));
        }
        else
        {
            uint data = texBE0.Load(int3(RsHistoryPixel(ctx.columns, key - 256, within & 7u), 0));
            float root = float(data & 63u) / 63.0;
            history.shadow = root * root;
            history.count = (data >> 6) & 3u;
        }
    }
    return history;
}

float3 RsViewRayCached(float3 r0, float3 r1, float3 r2, float2 ndc)
{
    return float3(
        mad(r0.x, ndc.x, mad(r0.y, ndc.y, r0.z)),
        mad(r1.x, ndc.x, mad(r1.y, ndc.y, r1.z)),
        mad(r2.x, ndc.x, mad(r2.y, ndc.y, r2.z)));
}

bool RsAccept(Texture2D<float> texB100, RsContext ctx, float2 center, float2 uv, float z, float3 direction)
{
    float2 pastNdc = uv * float2(2, -2) + float2(-1, 1);
    if (any(abs(pastNdc) >= 1.0)) return false;
    float pastZ = texB100.SampleLevel(LocalClamp, uv, 0);
    float2 currentNdc = center * float2(2, -2) * ctx.invSize + float2(-1, 1);
    float3 delta = ctx.shift
                 + (RsViewRayCached(ctx.currMat0, ctx.currMat1, ctx.currMat2, currentNdc) * abs(z)
                    - RsViewRayCached(ctx.prevMat0, ctx.prevMat1, ctx.prevMat2, pastNdc) * abs(pastZ));
    float along = dot(delta, direction);
    float error = sqrt(dot(delta, delta) - along * along);
    float unit = abs(z) * ctx.unitScale;
    return error < unit * (z < 0.0 ? 6.0 : 36.0);
}

// Full 7e14..85bc. A valid reprojected tap accumulates a new sample only
// at a traced pixel. Otherwise it carries the old count and value forward.
RsValue RsTemporal(Texture2DArray<float> texA1120, Texture2D<float> texB100, Texture2D<float4> texB120,
                   Texture2D<uint> texB140, Texture2D<uint> texB160, Texture2D<uint> texBE0,
                   RsContext ctx, uint2 pixel, uint2 localPixel, float z,
                   float3 direction, bool traced, float current)
{
    RsValue value;
    value.shadow = current;
    value.count = 1;
    float2 center = float2(pixel) + 0.5;
    float2 offset = texB120.Load(int3(pixel, 0)).xy;
    float2 target = ((center + offset) * ctx.invSize) * ctx.size - 0.5;
    uint2 basePixel = uint2(max(0.0, target));
    if (basePixel.x >= ctx.b80Min && basePixel.x <= ctx.b80Max)
    {
        uint2 corner = RsCorner(texA1120, ctx.phase, frac(target), localPixel);
        RsValue history = RsReadPast(texB140, texB160, texBE0, ctx, basePixel, corner, current);
        float2 uv = (float2(int2(target) + int2(corner)) + 0.5) * ctx.invSize;
        if (history.count != 0 && RsAccept(texB100, ctx, center, uv, z, direction))
        {
            value = history;
            if (traced)
            {
                value.count = min(3u, history.count + 1);
                value.shadow = mad(1.0 / value.count, current - history.shadow, history.shadow);
            }
        }
        else if (!traced && abs(1.0 - abs(ctx.quadDepths.y) / abs(z)) >= 0.02)
        {
            value = RsSpatial(ctx, z, false);
        }
    }
    if (value.shadow < 0.00006103515625) value.shadow = 0.0;
    return value;
}

RsValue RsReconstruct(Texture2D<uint4> texA6C0, Texture2D<float> texADC0, Texture2DArray<float> texA1120,
                      Texture2D<float> texB100, Texture2D<float4> texB120, Texture2D<uint> texB140,
                      Texture2D<uint> texB160, Texture2D<uint> texBE0,
                      RsContext ctx, uint2 screenTile, uint2 localPixel,
                      float3 direction, bool temporal, bool moving, bool selected, bool refined,
                      float alternate)
{
    uint2 pixel = screenTile * 8 + localPixel;
    float z = RsDepth(texA6C0, texADC0, ctx, pixel);
    bool other = refined && !selected;
    float current = other ? alternate : ctx.quadSamples.y;
    if (temporal)
        return RsTemporal(texA1120, texB100, texB120, texB140, texB160, texBE0,
                          ctx, pixel, localPixel, z, direction, selected || refined, current);

    RsValue value;
    value.shadow = current;
    value.count = 0;
    float sourceY = ctx.quadDepths.y;
    bool close = abs(1.0 - abs(sourceY) / abs(z)) < 0.02 && sign(sourceY) == sign(z);
    if (!other && !close) value = RsSpatial(ctx, z, moving);
    return value;
}

struct RsStatistics
{
    uint2 lo;
    uint2 hi;
#if LOCAL_SCALE >= 4
    uint2 moments;
#else
    float2 moments;
#endif
};

groupshared RsStatistics RsSums[RsThreads];

RsStatistics RsCombine(RsStatistics a, RsStatistics b)
{
    a.lo = min(a.lo, b.lo);
    a.hi = max(a.hi, b.hi);
    a.moments += b.moments;
    return a;
}

// Reserve a contiguous range for the participating tile leaders only.
uint RsReserve(RWByteAddressBuffer counters, uint byteAddress)
{
    uint base = 0;
    uint amount = WaveActiveCountBits(true);
    if (WaveIsFirstLane()) counters.InterlockedAdd(byteAddress, amount, base);
    return WaveReadLaneFirst(base) + WavePrefixCountBits(true);
}

void RsAppend(uint2 screenTile, uint2 atlasTile, uint filter, uint counter)
{
    uint index = RsReserve(B180, counter + 16);
    uint packedTile = (atlasTile.x & 0x3fffu) | ((atlasTile.y & 0x3ffu) << 14) | (filter << 24);
    uint3 job = uint3(packedTile, (screenTile.y << 16) | screenTile.x, 0);
#if LOCAL_SCALE == 2 || LOCAL_SCALE == 8
    B1A0.Store3(LocalBufferBase(LocalB(0x1a0)) + 12 * index, job);
#else
    B1C0.Store3(LocalBufferBase(LocalB(0x1c0)) + 12 * index, job);
#endif
}

uint RsPublish(uint2 screenTile, uint2 atlasTile, uint lightID, uint maxSlots, uint oldFlags,
               uint2 direct, bool moving, float radius, bool enabled, bool groupVariation, RsStatistics stats)
{
    bool uniformShadow = stats.lo.x == stats.hi.x;
    bool uniformCount = stats.lo.y == stats.hi.y;
    uint count = max(1u, stats.lo.y);
    float width = moving ? max(radius, 1.5 * RsPixels) : radius;
    uint filter = uniformShadow ? 0 : uint(clamp(width / float(count), 0.0, 64.0));
    uint flags = (oldFlags & 16u) | (moving ? 2u : 0u);
    B200[atlasTile] = filter;

    uint counter = LocalBufferBase(LocalB(0x180));
    float threshold = 0.0;
    if (uniformCount) threshold = asfloat(B180.Load(counter + 12));
#if LOCAL_SCALE >= 4
    float2 means = float2(stats.moments) * (1.0 / 536870912.0);
    bool eligible = groupVariation;
#else
    float2 means = stats.moments * (1.0 / 64.0);
    bool eligible = !uniformShadow && uint(radius) > 4;
#endif
    float variance = means.y - means.x * means.x;
    if ((!uniformShadow || !uniformCount) && variance > threshold)
    {
        uint slot = RsReserve(B180, counter);
        if (slot < maxSlots)
        {
            B180.InterlockedMax(counter + 4, slot);
            direct = 256 + slot;
            if (eligible && enabled && (flags & 16u) != 0)
            {
                RsAppend(screenTile, atlasTile, filter, counter);
                flags |= 1u;
            }
        }
    }

    B2A0[atlasTile] = flags;
    B280[atlasTile] = direct.x;
    B220[atlasTile] = direct.y;
    B1E0[atlasTile] = lightID;
    return direct.x;
}

uint2 RsOffset(uint i)
{
    return uint2(i % RsWidth, i / RsWidth);
}

void ResolveLocal(uint lane, uint2 screenTile, uint2 atlasTile, uint2 localPixel,
                  uint2 noisePixel, uint lightBase, uint oldFlags, uint2 jitter,
                  bool refined, ResolveRay first, ResolveRay extra)
{
    LocalBuf a360 = LocalOpenA(0x360u);
    LocalBuf a1640 = LocalOpenA(0x1640u);
    LocalBuf a16c0 = LocalOpenA(0x16c0u);
    LocalBuf bc0 = LocalOpenB(0xc0u);

    float a1640_c0 = asfloat(a1640.Load(0xc0u));
    uint a16c0_d4 = a16c0.Load(0xd4u);

    // The input flags must have been read by every thread before publication.
    // First-hit motion is tested before an optional second adaptive ray.
    float footprint = RsFootprint(a360, lightBase, first.position, first.blockerT);
    bool waveMotion = WaveActiveAnyTrue(RsMoving(a360, a1640_c0, a16c0_d4, lightBase, first, footprint));
    float hitT = first.blockerT;
#if LOCAL_ADAPTIVE
    // Unrefined lanes pass a copy of first. A second miss leaves the original radius intact.
    if (extra.blockerT != -1000.0)
    {
        hitT = hitT == -1000.0 ? extra.blockerT : min(hitT, extra.blockerT);
        footprint = RsFootprint(a360, lightBase, first.position, hitT);
    }
#endif
    float pixelSize = a1640_c0 * first.depth;
    float waveRadius = WaveActiveMin(hitT == -1000.0 ? 10000.0 : footprint / pixelSize);
    bool singleWave = WaveGetLaneCount() >= RsThreads;

    bool moving;
    float radius;
    RsContext ctx = (RsContext)0;
    RsSource[lane] = float2(first.visibility, first.depth);
    if (singleWave)
    {
        moving = waveMotion;
        radius = max(0.0, waveRadius);
        // 2D threadgroup wave lane order is driver-defined, so RsSource uses
        // SV_GroupIndex in LDS with a single lightweight group barrier.
        GroupMemoryBarrierWithGroupSync();
    }
    else
    {
        if (lane == 0)
        {
            RsMinimum = 0x7f800000u;
            RsReset = 0;
            RsVariation = 0;
        }
        // B2A0 supplies oldFlags and later receives the new flags. Order the UAV
        // reads as well as the shared writes before any leader can publish a tile.
        AllMemoryBarrierWithGroupSync();
        if (WaveIsFirstLane())
        {
            InterlockedMin(RsMinimum, asuint(max(0.0, waveRadius)));
            if (waveMotion) InterlockedOr(RsReset, 1u);
        }
        GroupMemoryBarrierWithGroupSync();
        moving = RsReset != 0;
        radius = asfloat(RsMinimum);
    }
    float2 h = RsSource[lane ^ 1u];
    float2 c = RsSource[lane];
    float2 v = RsSource[lane ^ 2u];
    float2 d = RsSource[lane ^ 3u];
    ctx.quadSamples = float4(h.x, c.x, v.x, d.x);
    ctx.quadDepths = float4(h.y, c.y, v.y, d.y);

    if (radius == 10000.0) radius = 0;
    bool enabled = (a360.Load(lightBase + 108u) & (1u << 21)) != 0;
    uint historyID = (a360.Load(lightBase + 52u) >> 16) & 511u;
    uint lightID = a360.Load(lightBase + 84u) & 511u;
    bool temporal = enabled && !moving && historyID < 511;
    float len2 = dot(first.toLight, first.toLight);
    float3 direction = len2 > 0.0 ? first.toLight * rsqrt(len2) : 0.0;

    uint maxSlots = a1640.Load(0x54u);
    ctx.columns = max(a1640.Load(0x50u), 1u);
    uint2 bc0_8_12 = bc0.Load2(8u);
    ctx.bc0_8 = asfloat(bc0_8_12.x);
    ctx.bc0_12 = asfloat(bc0_8_12.y);

    Texture2D<uint4> texA6C0 = A6C0;
    Texture2D<float> texADC0 = ADC0;
    Texture2DArray<float> texA1120 = A1120;
    Texture2D<float> texB100 = B100;
    Texture2D<float4> texB120 = B120;
    Texture2D<uint> texB140 = B140;
    Texture2D<uint> texB160 = B160;
    Texture2D<uint> texBE0 = BE0;

    if (temporal)
    {
        ctx.phase = uint(asfloat(a1640.Load(0xc4u))) & 63u;
        float4 dims = asfloat(bc0.Load4(0x44u));
        ctx.size = dims.xy;
        ctx.invSize = dims.zw;
        ctx.unitScale = (2.0 * asfloat(bc0.Load(4u))) / dims.y;
        ctx.currMat0 = asfloat(bc0.Load3(16u));
        ctx.currMat1 = asfloat(bc0.Load3(28u));
        ctx.currMat2 = asfloat(bc0.Load3(40u));
        ctx.prevMat0 = asfloat(a16c0.Load3(0u));
        ctx.prevMat1 = asfloat(a16c0.Load3(16u));
        ctx.prevMat2 = asfloat(a16c0.Load3(32u));
        ctx.shift = asfloat(a16c0.Load3(48u));
        uint tileOffset = historyID * 8u;
        uint2 b80Range = LocalOpenB(0x80u).Load2(tileOffset);
        ctx.b80Min = b80Range.x;
        ctx.b80Max = b80Range.y;
        ctx.ba0Origin = asint(LocalOpenB(0xa0u).Load2(tileOffset));
    }

    uint2 raw[RsPixels];
    uint2 lo = uint2(0xffffffffu, 0xffffffffu);
    uint2 hi = 0;
    float2 moments = 0;
    [loop] for (uint i = 0; i < RsPixels; ++i)
    {
        uint2 sub = RsOffset(i);
        RsValue value = RsReconstruct(texA6C0, texADC0, texA1120, texB100, texB120, texB140, texB160, texBE0,
                                      ctx, screenTile, localPixel + sub, direction,
                                      temporal, moving, all(jitter == sub), refined, extra.visibility);
        uint2 q = uint2(uint(mad(value.shadow, 255.0, 0.5)), value.count);
        raw[i] = q;
        lo = min(lo, q);
        hi = max(hi, q);
        moments += value.shadow * float2(1.0, value.shadow);
    }

    // Quarter and Eighth have two and four interleaved tiles per group.
    // Whole-group reduction of radius and motion precedes per-tile moments.
    // The pre-jitter noise grid identifies the tile. RsCorner independently
    // indexes the expanded local output pixel, including the subpixel offset.
#if LOCAL_SCALE == 8
    uint tileIndex = (noisePixel.x >> 2) + (noisePixel.y & 2u);
#elif LOCAL_SCALE == 4
    uint tileIndex = noisePixel.x >> 2;
#else
    uint tileIndex = 0;
#endif
    uint within = (lane / (8 * RsTiles)) * 8 + lane % 8;
    RsStatistics partial;
    partial.lo = lo;
    partial.hi = hi;
#if LOCAL_SCALE >= 4
    partial.moments = uint2(moments * 8388608.0);
#else
    partial.moments = moments;
#endif

    uint key = 0u;
    if (singleWave)
    {
        // All wave reductions and broadcasts below are permutation-invariant
        // so 2D compute wave lane swizzling on any GPU vendor remains exact.
#if LOCAL_SCALE >= 4
        RsStatistics tileStats = (RsStatistics)0;
        bool groupVariation = false;
        [unroll] for (uint t = 0; t < RsTiles; ++t)
        {
            bool mine = (tileIndex == t);
            uint2 tLo = uint2(WaveActiveMin(mine ? partial.lo.x : 0xffffffffu),
                              WaveActiveMin(mine ? partial.lo.y : 0xffffffffu));
            uint2 tHi = uint2(WaveActiveMax(mine ? partial.hi.x : 0u),
                              WaveActiveMax(mine ? partial.hi.y : 0u));
            uint2 tMom = uint2(WaveActiveSum(mine ? partial.moments.x : 0u),
                               WaveActiveSum(mine ? partial.moments.y : 0u));
            groupVariation = groupVariation || (tLo.x != tHi.x);
            if (mine)
            {
                tileStats.lo = tLo;
                tileStats.hi = tHi;
                tileStats.moments = tMom;
            }
        }
        uint publishedKey = 0u;
        if (within == 0)
            publishedKey = RsPublish(screenTile, atlasTile, lightID, maxSlots, oldFlags, raw[0], moving, radius, enabled, groupVariation, tileStats);
        [unroll] for (uint t = 0; t < RsTiles; ++t)
        {
            uint tKey = WaveActiveBitOr((tileIndex == t) ? publishedKey : 0u);
            if (tileIndex == t) key = tKey;
        }
#else
        partial.lo = uint2(WaveActiveMin(partial.lo.x), WaveActiveMin(partial.lo.y));
        partial.hi = uint2(WaveActiveMax(partial.hi.x), WaveActiveMax(partial.hi.y));
        partial.moments = float2(WaveActiveSum(partial.moments.x), WaveActiveSum(partial.moments.y));
        uint publishedKey = 0u;
        if (within == 0)
            publishedKey = RsPublish(screenTile, atlasTile, lightID, maxSlots, oldFlags, raw[0], moving, radius, enabled, false, partial);
        key = WaveActiveBitOr(publishedKey);
#endif
    }
    else
    {
        uint dst = tileIndex * RsTileThreads + within;
        // Merge two levels of the pairwise tree per barrier, preserving the
        // native float pairing and keeping each tile in a disjoint LDS range.
        [unroll] for (uint step = 1; step < RsTileThreads; step *= 4)
        {
            if ((within & (step - 1)) == 0) RsSums[dst] = partial;
            GroupMemoryBarrierWithGroupSync();
            if ((within & (4 * step - 1)) == 0)
            {
                partial = RsCombine(partial, RsSums[dst + step]);
                if (step * 2 < RsTileThreads)
                    partial = RsCombine(partial, RsCombine(RsSums[dst + 2 * step], RsSums[dst + 3 * step]));
            }
        }
#if LOCAL_SCALE >= 4
        if (within == 0 && partial.lo.x != partial.hi.x) InterlockedOr(RsVariation, 1u);
        GroupMemoryBarrierWithGroupSync();
        bool groupVariation = RsVariation != 0;
#else
        bool groupVariation = false;
#endif
        if (within == 0)
            RsAddress[tileIndex] = RsPublish(screenTile, atlasTile, lightID, maxSlots, oldFlags, raw[0], moving, radius, enabled, groupVariation, partial);
        GroupMemoryBarrierWithGroupSync();
        key = RsAddress[tileIndex];
    }

    if (key >= 256 && key - 256 < maxSlots)
    {
        uint2 start = RsHistoryPixel(ctx.columns, key - 256, localPixel);
        RWTexture2D<uint> texB240 = B240;
        RWTexture2D<uint> texB260 = B260;
        [unroll] for (uint j = 0; j < RsPixels; ++j)
        {
            uint2 address = start + RsOffset(j);
            float root = sqrt(float(raw[j].x) / 255.0);
            uint packed = (min(raw[j].y, 3u) << 6) | uint(mad(63.0, root, 0.5));
            texB240[address] = packed;
            texB260[address] = packed;
        }
    }
}

// Tile dispatch
// Receiver setup. PC references here and below are hexadecimal offsets in Full.
struct ShadowReceiver
{
    float depth;
    float3 position;
    float3 normal;
    float3 offsetNormal;
    float3 face;
    float layer;
    float span;
    uint profile;
    uint category;
    uint features;
    uint group;
    uint objectIndex;
    bool distantBias;
};

float3 ShadowUnit(float3 v)
{
    float square = dot(v, v);
    return square > 0.0f ? v * rsqrt(square) : 0.0f;
}

float3 ShadowOct(float2 pair)
{
    float2 p = pair * 2.0f - 1.0f;
    float z = 1.0f - abs(p.x) - abs(p.y);
    float fold = saturate(-z);
    p += float2(p.x >= 0.0f ? -fold : fold, p.y >= 0.0f ? -fold : fold);
    return ShadowUnit(float3(p, z));
}

float3 ShadowNormal24(float3 encoded)
{
    uint3 bytes = (uint3)(encoded * 255.0f);
    uint bits = bytes.x | (bytes.y << 8) | (bytes.z << 16);
    return ShadowOct(float2(bits & 4095u, (bits >> 12) & 4095u) * (1.0f / 4095.0f));
}

float3 ShadowViewRayMat(float3 r0, float3 r1, float3 r2, float2 clip)
{
    float3 h = float3(clip, 1.0f);
    return float3(dot(h, r0), dot(h, r1), dot(h, r2));
}

// 046c..0678. Cases 28 and 29 precede 13 in the ISA.
uint ShadowFeatures(uint category)
{
    static const uint values[32] = {
        0, 1, 4, 2, 64, 16, 128, 8,
        0x1000, 0x200, 0x4000, 0x8000, 0x18000, 5, 0x8001, 0x18001,
        3, 0x1001, 12, 44, 10, 0x422, 0x622, 0x240,
        0x8040, 0x8200, 0x21000, 0x21010, 0x40000, 0x2020, 0, 0
    };
    return values[category];
}

// 0ca8..11fc. These two branches modify the normal used for the origin offset.
void ShadowLayerNormal(inout ShadowReceiver r, uint2 pixel, float width,
                       float4 surface, float3 detail, float packed)
{
    uint linearIndex = (uint)(width * float(pixel.y) + float(pixel.x));
    bool enabled = (A1A0(linearIndex >> 5) & (1u << (linearIndex & 31u))) != 0u;
    float4 layerData = ADA0.Load(int3(pixel, 0));
    float strength = 1.0f - layerData.w;
    float3 layerNormal = ShadowNormal24(layerData.xyz);
    bool blend = ((uint)(packed * 255.0f) & 64u) != 0u;
    r.span = 0.0f;

    if ((r.features & 0x2000u) != 0u)
    {
        r.features |= 16u;
        r.profile = (uint)(surface.x * 255.0f) & 127u;
        r.layer = surface.w;
        if (enabled && blend)
        {
            float3 intermediate = ShadowUnit(lerp(r.normal, layerNormal, strength));
            r.normal = ShadowUnit(lerp(r.normal, intermediate, strength));
        }
        return;
    }

    uint field = (uint)(surface.y * 255.0f);
    uint index = (uint)(surface.x * 255.0f) | ((field & 7u) << 8);
    float amount = (field & 8u) != 0u ? 0.0f : surface.z;
    float3 displaced = r.normal;
    float3 baseNormal = r.normal;
    r.features |= 1u;
    r.profile = A300(0x5dc);
    r.layer = 0.0f;

    if (index != 0x7ffu)
    {
        float3 a = asfloat(uint3(A3E0(index, 0), A3E0(index, 4), A3E0(index, 8)));
        float3 b = asfloat(uint3(A3E0(index, 12), A3E0(index, 16), A3E0(index, 20)));
        float3 tangent = ShadowUnit(a - dot(a, b) * b);
        float3 side = ShadowUnit(cross(a, b));
        if (surface.z < 1.0f)
        {
            float2 uv = detail.xy * asfloat(A15C0(0x3c));
            float2 n = A5C0.SampleLevel(LocalWrap, uv, 0.0f).xy;
            n = (2.0f * n - 1.0f) * asfloat(A15C0(0x38));
            displaced = ShadowUnit(r.normal + (1.0f - surface.z) * (tangent * n.x + side * n.y));
        }
        if (amount > 5.0f / 255.0f)
        {
            float2 p = 2.0f * detail.xy - 1.0f;
            float3 target = -ShadowUnit(tangent * p.x + side * p.y);
            float radius = saturate(length(p) * asfloat(A15C0(0x50)));
            float f = exp2(asfloat(A15C0(0x58)) * log2(radius));
            float3 bend = lerp(b, target, asfloat(A15C0(0x54)));
            baseNormal = ShadowUnit(lerp(r.normal, ShadowUnit(lerp(bend, b, f)), amount));
            r.features |= 0x805u;
        }
    }
    if (blend)
    {
        float3 intermediate = ShadowUnit(lerp(displaced, layerNormal, strength));
        baseNormal = ShadowUnit(lerp(baseNormal, intermediate, strength));
    }
    r.normal = baseNormal;
}

ShadowReceiver ShadowReadReceiver(LocalBuf bc0, uint2 pixel, float4 dimensions)
{
    ShadowReceiver r = (ShadowReceiver)0;
    int3 p = int3(pixel, 0);
    float2 clip = (float2(pixel) + 0.5f) * dimensions.zw * float2(2, -2) + float2(-1, 1);
    float2 zParams = asfloat(bc0.Load2(8u));
    float scale = zParams.x;
    float base = 1.0f + zParams.y;
    float3 vr0 = asfloat(bc0.Load3(0x10u));
    float3 vr1 = asfloat(bc0.Load3(0x1cu));
    float3 vr2 = asfloat(bc0.Load3(0x28u));
    Texture2D<float> texAF80 = AF80;
    r.depth = scale / (base - abs(texAF80.Load(p)));
    r.position = ShadowViewRayMat(vr0, vr1, vr2, clip) * r.depth;

    // 0684..09a4. The last row and column use inward differences.
    int2 edge = int2(dimensions.xy) - 1;
    int2 step = int2(p.x == edge.x ? -1 : 1, p.y == edge.y ? -1 : 1);
    int2 x = clamp(p.xy + int2(step.x, 0), 0, edge);
    int2 y = clamp(p.xy + int2(0, step.y), 0, edge);
    float2 delta = float2(step) * float2(2, -2) * dimensions.zw;
    float3 dx = ShadowViewRayMat(vr0, vr1, vr2, clip + float2(delta.x, 0))
              * (scale / (base - abs(texAF80.Load(int3(x, 0))))) - r.position;
    float3 dy = ShadowViewRayMat(vr0, vr1, vr2, clip + float2(0, delta.y))
              * (scale / (base - abs(texAF80.Load(int3(y, 0))))) - r.position;
    float3 face = ShadowUnit(cross(dy, dx));
    r.face = ShadowUnit(step.x == step.y ? face : -face);

    uint tag = (uint)(A920.Load(p).w * 255.0f);
    r.category = tag & 31u;
    r.features = ShadowFeatures(r.category);
    r.group = A6C0.Load(p).y & 7u;
    r.distantBias = r.group == 4u && ((tag & 128u) != 0u || r.depth > 75.0f);
    r.normal = ShadowNormal24(A1240.Load(p).yzw);
    float4 packed = AFA0.Load(p);
    r.objectIndex = (uint)(packed.z * 255.0f) | ((uint)(packed.w * 255.0f) << 8);
    float signedSpan = packed.x * 2.0f - 1.0f;
    float range = 0.5f * asfloat(A300(0x134));
    r.span = 3.0f * min(abs(signedSpan * abs(signedSpan) * (asfloat(0x40b84a12u) * range)), range);
    float4 surface = A13C0.Load(p);
    float3 detail = ABC0.Load(p).yzw;
    uint flags = r.features;
    r.layer = detail.z;
    if ((flags & 128u) != 0u)
    {
        r.span = 0.0f;
        r.offsetNormal = r.group == 5u ? r.normal : ShadowOct(surface.zw);
        return r;
    }
    if ((flags & 0x2400u) != 0u)
    {
        ShadowLayerNormal(r, pixel, dimensions.x, surface, detail, packed.x);
    }
    else if ((flags & 5u) == 5u || (flags & 0x8001u) == 0x8001u ||
             (flags & 3u) == 3u || (flags & 0x1001u) == 0x1001u)
    {
        r.layer = 0.0f;
    }
    else if ((flags & 12u) == 12u || (flags & 10u) == 10u)
    {
        if ((flags & 44u) == 44u)
            r.profile = A300((uint)(surface.w * 255.0f) >= 128u ? 0x5e0u : 0x5e4u);
        if (r.layer > 0.0f) r.features |= 16u;
    }
    else if ((flags & 0x8040u) == 0x8040u)
    {
        r.layer = 0.0f;
    }
    else if ((flags & 0x1000u) != 0u)
    {
        r.layer = (flags & 0x20010u) == 0x20010u ?
                  float((uint)(detail.z * 255.0f) >> 4) / 15.0f : 0.0f;
    }
    else if ((flags & 16u) == 0u)
    {
        if ((flags & 0x4201u) != 0u || flags == 0u) r.layer = 0.0f;
        if (r.layer > 0.0f) r.features |= 16u;
    }
    r.offsetNormal = r.normal;
    return r;
}

float3 ShadowHalfAxis(uint a, uint b)
{
    return ShadowUnit(f16tof32(uint3(a & 0xffffu, a >> 16, b & 0xffffu)));
}

// 17bc..1818 and 18a0..18fc. The byte samples use bin centers, avoiding 0/0.
float2 ShadowDisk(float2 square)
{
    bool alongX = abs(square.x) > abs(square.y);
    float radius = alongX ? square.x : square.y;
    float theta = alongX ? 0.7853981634f * (square.y / radius)
                         : 1.5707963268f - 0.7853981634f * (square.x / radius);
    return radius * float2(cos(theta), sin(theta));
}

// 1954..1b28. Sample the angular extent of the segment, then its width.
float3 ShadowSegment(float3 center, float3 axis, float2 size, float2 random)
{
    float3 start = center - (0.5f * size.y) * axis;
    float nearProj = dot(axis, start);
    float farProj = nearProj + size.y;
    float radius2 = dot(start, start) - nearProj * nearProj;
    if (radius2 <= 0.0f) return center;
    float from = nearProj * rsqrt(dot(start, start));
    float to = farProj * rsqrt(radius2 + farProj * farProj);
    float alpha = lerp(from, to, random.x);
    float3 radial = (start - nearProj * axis) * rsqrt(radius2);
    float3 d = alpha * axis + sqrt(max(0.0f, 1.0f - alpha * alpha)) * radial;
    float3 side = ShadowUnit(dot(d, axis) * axis - d);
    float denom = dot(side, d);
    float t = -1.0f;
    if (abs(denom) > 0.0001f)
    {
        float test = dot(start + size.x * side, side) / denom;
        if (test >= 0.0f) t = test;
    }
    return t * d + size.x * ((2.0f * random.y - 1.0f) * ShadowUnit(cross(d, axis)));
}

// Returns the unnormalized v16:18 vector. The later backside offset does not
// change this vector. Size floors affect sampling, not cone slope.
float3 ShadowSampleLight(uint shape, float3 light, float3 origin, float3 axis,
                         float3 tangent, float2 size, float2 random)
{
    float2 square = 2.0f * random - 1.0f;
    float3 side = cross(axis, tangent);
    if (shape == 3u)
    {
        float3 target = light + size.x * (square.x * tangent) + size.y * (square.y * side);
        return target - origin;
    }
    if (shape == 1u)
    {
        float2 disc = ShadowDisk(square);
        return (light + size.x * (disc.x * tangent + disc.y * side)) - origin;
    }
    if (shape == 2u)
        return ShadowSegment(light - origin, axis, size, random);

    // 16e4..187c. Build an orthogonal basis around the center direction.
    float3 center = light - origin;
    float d2 = dot(center, center);
    float dist = sqrt(d2);
    if (dist == 0.0f) return center;
    float3 n = center / dist;
    float3 seed = abs(n.z) < 0.99f ? float3(0, 0, 1) : float3(1, 0, 0);
    float3 u = ShadowUnit(cross(seed, n));
    float3 v = cross(n, u);
    float2 xy = ShadowDisk(square) * sqrt((size.x * size.x) / max(d2, 0.0001f));
    if (dot(xy, xy) >= 1.0f) return center;
    float3 d = n * sqrt(max(0.0f, 1.0f - dot(xy, xy))) + u * xy.x + v * xy.y;
    return d * (dist / max(0.0001f, dot(d, n)));
}

float3 ShadowRandom(uint2 pixel, uint phase)
{
#if LOCAL_ADAPTIVE
    uint slice = (phase >> 1) & 7u;
#else
    uint slice = (phase / LOCAL_SCALE) & 7u;
#endif
    uint index = (slice << 14) | ((pixel.y & 127u) << 7) | (pixel.x & 127u);
    uint word = A520(index);
    return (float3(uint3(word, word >> 8, word >> 16) & 255u) + 0.5f) * (1.0f / 256.0f);
}

float ShadowBackOffset(uint profile, float layer, bool shortBias)
{
    if (profile == 0u) return shortBias ? 0.03f : 0.1f;
    float curve = asfloat(A5A0(profile, 36));
    float lo = asfloat(A5A0(profile, 40));
    float hi = asfloat(A5A0(profile, 44));
    return lerp(lo, hi, exp2(curve * log2(1.0f - layer)));
}

uint ShadowObjectFlags(uint index)
{
    uint record = A540(index, 12) >> 16;
    return AE0(record, 24);
}

ResolveRay ShadowTracePixel(uint2 pixel, uint lightBase, uint phase)
{
    LocalBuf bc0 = LocalOpenB(0xc0u);
    LocalBuf a360 = LocalOpenA(0x360u);
    float4 dimensions = asfloat(bc0.Load4(0x44u));
    ShadowReceiver r = ShadowReadReceiver(bc0, pixel, dimensions);
    ResolveRay sampleRay = (ResolveRay)0;
    sampleRay.position = r.position;
    sampleRay.depth = r.depth;
    sampleRay.blockerT = -1000.0f;
    if (any(float2(pixel) >= dimensions.xy)) return sampleRay;
    sampleRay.visibility = 1.0f;

    // 12f4..1384. The two light-disabled paths pass different vectors to resolve.
    float3 light = asfloat(a360.Load3(lightBase));
    uint key = a360.Load(lightBase + 0x6cu);
    if ((key & (1u << 21)) == 0u)
    {
        sampleRay.toLight = light - r.position;
        return sampleRay;
    }
    uint2 axisWords = a360.Load2(lightBase + 0x14u);
    uint selector = axisWords.y;
    if ((selector & (1u << 28)) == 0u) return sampleRay;

    // 13a4..1620. Bias along the packed surface normal or its alternate.
    float3 random = ShadowRandom(pixel, phase);
    bool shortBias = (r.group & 3u) == 1u;
    float depthBias = shortBias ? 0.0f : 0.005f * (0.5f * r.depth);
    float grazing = dot(r.face, r.normal);
    grazing *= grazing;
    bool layered = r.layer > 0.0f && (r.features & 0xc20u) == 0u && r.group != 5u;
    float angleBias = saturate(1.0f - grazing * grazing)
                    * ((layered ? 0.005f : 0.001f) * (1.0f + random.z));
    uint objectFlags = 0u;
    if (r.objectIndex != 0xffffu) objectFlags = ShadowObjectFlags(r.objectIndex);
    float bias = min(0.05f, max(angleBias, depthBias)) + (r.distantBias ? 0.155f : 0.0f);
    bias = max(bias, float(objectFlags >> 24) / 255.0f);

    RayDesc ray;
    ray.Origin = r.position + bias * r.offsetNormal;
    uint2 tangentWords = a360.Load2(lightBase + 0x20u);
    uint tangentWord = tangentWords.y;
    uint packedSize = a360.Load(lightBase + 0x80u);
    float2 size = f16tof32(uint2(packedSize & 0xffffu, packedSize >> 16));
    uint shape = selector >> 30;
    float3 axis = ShadowHalfAxis(axisWords.x, selector);
    float3 tangent = ShadowHalfAxis(tangentWords.x, tangentWord);
    sampleRay.toLight = ShadowSampleLight(shape, light, ray.Origin, axis, tangent,
                                         max(size, 0.01f), random.xy);
    float distance2 = dot(sampleRay.toLight, sampleRay.toLight);
    if (distance2 <= 0.0f) return sampleRay;
    float distanceToSample = sqrt(distance2);
    ray.Direction = sampleRay.toLight * rsqrt(distance2);
    float alignment = dot(ray.Direction, r.offsetNormal);

    // 1bbc..1cbc. Change the origin after sampling, leaving direction intact.
    if (r.group != 5u && r.layer > 0.0f && alignment < 0.0f)
    {
        if (r.group == 0u && r.objectIndex == 0xffffu)
            objectFlags = ShadowObjectFlags(r.objectIndex);
        if (r.group != 0u || (objectFlags & (1u << 20)) == 0u)
        {
            bias = -ShadowBackOffset(r.profile, r.layer, shortBias);
            ray.Origin = r.position + bias * r.offsetNormal;
        }
    }

    // 1cc4..1d40. Candidate rejection uses a separate distance limit.
    float margin = f16tof32(a360.Load(lightBase + 0x68u) & 0xffffu);
    float trim = asfloat(A140((lightBase >> 9) * 8u + 4u));
    float shapeTrim = shape == 1u ? float(a360.Load(lightBase + 0x40u) >> 24) / 255.0f : 0.0f;
    ray.TMin = 0.001f + 0.001f * random.z + r.span;
    ray.TMax = max(ray.TMin, (distanceToSample - margin - trim - shapeTrim) - abs(alignment) * bias);
    float limit = distanceToSample - ray.TMin - margin;
    float slope = max(max(size.x, size.y), 0.0001f) / length(light - r.position);
    uint2 keys = uint2(((tangentWord << 5) & 0xffe00000u) | (key & 0x1fffffu),
                       ((a360.Load(lightBase + 0x8cu) >> 3) & 0x1fffffu) | ((key & 0x800000u) << 8));
    uint tlas = a360.Load(lightBase + 0x60u) & 0xffffffu;
    LocalHit result = TraceLocal(ray, tlas, keys, limit, slope);
    sampleRay.visibility = result.visibility;
    sampleRay.blockerT = result.t;
    sampleRay.motion = result.weight;
    sampleRay.adaptiveSkip = result.adaptiveSkip;
    return sampleRay;
}

// Group sizes are in the PSV0 records. Each group uses one packed tile-list
// entry. Quarter covers two neighboring tiles and Eighth covers four.
#if LOCAL_SCALE == 2 || LOCAL_ADAPTIVE
[numthreads(4, 8, 1)]
#elif LOCAL_SCALE == 4 || LOCAL_SCALE == 8
[numthreads(8, 4, 1)]
#else
[numthreads(8, 8, 1)]
#endif
void main(uint3 groupID : SV_GroupID, uint3 threadID : SV_GroupThreadID, uint lane : SV_GroupIndex)
{
    if ((A1640(0x88) & 1u) != 0u) return;

    uint index = LocalGroupBase + groupID.x;
#if LOCAL_SCALE == 2 || LOCAL_SCALE == 8
    uint entry = B1C0(index, 0);
#else
    uint entry = B1A0(index, 0);
#endif
    uint2 tile = uint2(entry, entry >> 11) & 0x7ffu;
    uint lightBase = ((entry >> 22) & 0x1ffu) << 9;
    uint address = (A360(lightBase + 0x54) & 0x1ffu) * 8u;
    int2 atlasOffset = asint(uint2(B40(address), B40(address + 4u))) / 8;

    // The low two bits of the lane always select a 2x2 set of samples.
    uint2 noisePixel;
#if LOCAL_SCALE == 2 || LOCAL_ADAPTIVE
    noisePixel.x = (threadID.x & 1u) | ((threadID.y & 1u) << 1);
#else
    noisePixel.x = (threadID.x & 1u) | ((threadID.x >> 1) & 2u) | ((threadID.y & 1u) << 2);
#endif
    noisePixel.y = (threadID.y & ~1u) | ((threadID.x >> 1) & 1u);
    uint2 localPixel;
#if LOCAL_SCALE == 8
    tile += uint2(noisePixel.x >> 2, noisePixel.y >> 1);
    localPixel = uint2(4u * (noisePixel.x & 1u), 2u * ((noisePixel.x >> 1) & 1u) + 4u * (noisePixel.y & 1u));
#elif LOCAL_SCALE == 4
    tile.x += noisePixel.x >> 2;
    localPixel = 2u * uint2(noisePixel.x & 3u, noisePixel.y);
#elif LOCAL_SCALE == 2 || LOCAL_ADAPTIVE
    localPixel = uint2(2u * noisePixel.x, noisePixel.y);
#else
    localPixel = noisePixel;
#endif

    uint2 atlasTile = uint2(int2(tile) + atlasOffset);
    uint oldFlags = B2A0[atlasTile];
    uint phase = (oldFlags & 2u) == 0u ? (uint)asfloat(A1640(0xc4)) : 0u;
    uint2 jitter = 0u;
#if LOCAL_SCALE > 1 || LOCAL_ADAPTIVE
    float noise = A1120.Load(int4(noisePixel, 0, 0));
    float pick = frac(noise + asfloat(0x3f1e377au) * float(phase & 63u));
#if LOCAL_SCALE == 8
    uint j = (uint)(pick * 8.0f);
    jitter = uint2(j & 3u, j >> 2);
#elif LOCAL_SCALE == 4
    uint j = (uint)(pick * 4.0f);
    jitter = uint2(j & 1u, j >> 1);
#else
    jitter.x = (uint)(pick * 2.0f);
#endif
#endif

    uint2 screen = tile * 8u + localPixel;
    ResolveRay first = ShadowTracePixel(screen + jitter, lightBase, phase);
    ResolveRay extra = first;
    bool refine = ResolveNeedsExtra(lane, lightBase, oldFlags, first);
#if LOCAL_ADAPTIVE
    if (refine)
        extra = ShadowTracePixel(screen + uint2(1u - jitter.x, 0u), lightBase, phase);
#endif
    ResolveLocal(lane, tile, atlasTile, localPixel, noisePixel, lightBase, oldFlags, jitter, refine, first, extra);
}

#endif
