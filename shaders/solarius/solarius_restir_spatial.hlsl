// Project Solarius Pass 4: Visibility-verified Rao-Blackwellized spatial GI integration.
//
// Dispatches [numthreads(8, 8, 1)] over the active DRS viewport, combining the center
// pixel's temporally-accumulated 48-byte pre-exposed SolariusReservoir with 8 rotated
// two-ring Poisson neighbors (radius = 14 px). Handles both geometry hits and sky-miss
// directional samples uniformly with depth/normal edge stops, shift-mapping Jacobians,
// mandatory RayQuery visibility rays, and a 3x3 neighborhood median firefly limiter.
// Writes the final pre-exposed diffuse GI radiance into the pre-TemporalResolve GI input
// (table1 + 0x1e0 standard / table1 + 0x200 wide) right before #5046 executes.

#include "solarius_common.hlsli"

static const float SOLARIUS_SPATIAL_SKY_DISTANCE = 1000.0f;
static const float SOLARIUS_SPATIAL_DEPTH_REL_MAX = 0.06f;
static const float SOLARIUS_SPATIAL_NORMAL_DOT_MIN = 0.78f;
static const float SOLARIUS_SPATIAL_FIREFLY_SCALE = 2.5f;
static const float SOLARIUS_SPATIAL_FIREFLY_FLOOR = 0.015f;
static const float SOLARIUS_SPATIAL_MIN_PDF = 1e-4f;
static const uint SOLARIUS_SPATIAL_FEEDBACK_MAX_M = 6u;
static const float SOLARIUS_SPATIAL_FEEDBACK_MAX_W = 2.5f;

uint SolariusSpatialNextRng(inout uint state)
{
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float SolariusSpatialRand01(inout uint state)
{
    return float(SolariusSpatialNextRng(state) >> 8u) * (1.0f / 16777216.0f);
}

float SolariusReservoirMedianLum(RWByteAddressBuffer resBuf, uint pixIdx)
{
    uint base = pixIdx * SOLARIUS_RESERVOIR_BYTES;
    uint4 w1 = resBuf.Load4(base + 16u);
    uint mAndFlags = resBuf.Load(base + 44u);
    if ((mAndFlags & SOLARIUS_RESERVOIR_FLAG_VALID) == 0u ||
        (mAndFlags & SOLARIUS_RESERVOIR_FLAG_DEBUG) != 0u)
        return 0.0f;

    float3 rgb = SolariusSanitizeNonNeg(SolariusUnpackHalf4(w1.xy).rgb);
    float w = asfloat(w1.z);
    float validW = (SolariusIsFinite(w) && w > 0.0f) ? w : 0.0f;
    float lum = SolariusLuminance(rgb * validW);
    return (SolariusIsFinite(lum) && lum > 0.0f) ? lum : 0.0f;
}

void SolariusCompareSwap(inout float a, inout float b)
{
    float lo = min(a, b);
    float hi = max(a, b);
    a = lo;
    b = hi;
}

// Register-only optimal 25-comparator 9-element sorting network (Knuth TAOCP Vol 3).
// Produces full ascending order v0 <= v1 <= ... <= v8 (exact median v4 and exact
// upper quartile v6 on all 512 0-1 inputs) with zero arrays, zero loops, zero allocas.
// Uses median (v4) on continuous surfaces and falls back to upper quartile (v6) on thin
// 1-2px geometry (railing slats, grass blades) where half the 3x3 neighborhood is sky.
float SolariusMedian9(
    float v0, float v1, float v2,
    float v3, float v4, float v5,
    float v6, float v7, float v8)
{
    SolariusCompareSwap(v0, v3); SolariusCompareSwap(v1, v7); SolariusCompareSwap(v2, v5); SolariusCompareSwap(v4, v8);
    SolariusCompareSwap(v0, v7); SolariusCompareSwap(v2, v4); SolariusCompareSwap(v3, v8); SolariusCompareSwap(v5, v6);
    SolariusCompareSwap(v0, v2); SolariusCompareSwap(v1, v3); SolariusCompareSwap(v4, v5); SolariusCompareSwap(v7, v8);
    SolariusCompareSwap(v1, v4); SolariusCompareSwap(v3, v6); SolariusCompareSwap(v5, v7);
    SolariusCompareSwap(v0, v1); SolariusCompareSwap(v2, v4); SolariusCompareSwap(v3, v5); SolariusCompareSwap(v6, v8);
    SolariusCompareSwap(v2, v3); SolariusCompareSwap(v4, v5); SolariusCompareSwap(v6, v7);
    SolariusCompareSwap(v1, v2); SolariusCompareSwap(v3, v4); SolariusCompareSwap(v5, v6);
    return (v4 > 1e-4f) ? v4 : v6;
}

float3 SolariusApplyFireflyLimit(
    RWByteAddressBuffer resBuf,
    uint2 pix,
    uint maxX,
    uint maxY,
    uint rowStride,
    float3 rad)
{
    uint px0 = pix.x > 0u ? (pix.x - 1u) : 0u;
    uint px1 = pix.x;
    uint px2 = pix.x < maxX ? (pix.x + 1u) : maxX;
    uint py0 = pix.y > 0u ? (pix.y - 1u) : 0u;
    uint py1 = pix.y;
    uint py2 = pix.y < maxY ? (pix.y + 1u) : maxY;

    float l0 = SolariusReservoirMedianLum(resBuf, py0 * rowStride + px0);
    float l1 = SolariusReservoirMedianLum(resBuf, py0 * rowStride + px1);
    float l2 = SolariusReservoirMedianLum(resBuf, py0 * rowStride + px2);
    float l3 = SolariusReservoirMedianLum(resBuf, py1 * rowStride + px0);
    float l4 = SolariusReservoirMedianLum(resBuf, py1 * rowStride + px1);
    float l5 = SolariusReservoirMedianLum(resBuf, py1 * rowStride + px2);
    float l6 = SolariusReservoirMedianLum(resBuf, py2 * rowStride + px0);
    float l7 = SolariusReservoirMedianLum(resBuf, py2 * rowStride + px1);
    float l8 = SolariusReservoirMedianLum(resBuf, py2 * rowStride + px2);

    float medianLum = SolariusMedian9(l0, l1, l2, l3, l4, l5, l6, l7, l8);
    float fireflyCap = max(medianLum * SOLARIUS_SPATIAL_FIREFLY_SCALE, SOLARIUS_SPATIAL_FIREFLY_FLOOR);
    float outLum = SolariusLuminance(rad);
    if (SolariusIsFinite(outLum) && outLum > fireflyCap)
        rad *= fireflyCap / outLum;
    return SolariusSanitizeNonNeg(rad);
}

bool SolariusSpatialTraceOccludedSingle(
    RaytracingAccelerationStructure tlas,
    SolariusBuf hitRecords,
    float3 origin,
    float3 dir,
    float tMax,
    float coneSlope)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.001f;
    ray.TMax = tMax;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | SOLARIUS_BOUNCE_RAY_FLAGS> rq;
    rq.TraceRayInline(tlas, RAY_FLAG_NONE, SOLARIUS_BOUNCE_INSTANCE_MASK, ray);
    while (rq.Proceed())
    {
        if (rq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            if (SolariusAcceptCandidate(
                    hitRecords,
                    rq.CandidateInstanceContributionToHitGroupIndex(),
                    rq.CandidateGeometryIndex(),
                    rq.CandidatePrimitiveIndex(),
                    rq.CandidateTriangleBarycentrics(),
                    rq.CandidateTriangleRayT(),
                    coneSlope))
            {
                rq.CommitNonOpaqueTriangleHit();
            }
        }
    }
    return rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

bool SolariusSampleVisible(
    SolariusBuf hitRecords,
    float3 origin,
    float3 samplePos,
    bool isSky,
    float visBias,
    float coneSlope)
{
    float3 dir;
    float tMax;
    if (isSky)
    {
        float dLenSq = dot(samplePos, samplePos);
        if (!SolariusIsFinite(dLenSq) || dLenSq < 1e-8f)
            return false;
        dir = samplePos * rsqrt(dLenSq);
        tMax = SOLARIUS_SPATIAL_SKY_DISTANCE;
    }
    else
    {
        float3 vec = samplePos - origin;
        float distSq = dot(vec, vec);
        if (!SolariusIsFinite(distSq) || distSq < 1e-8f)
            return false;
        float invDist = rsqrt(distSq);
        float dist = distSq * invDist;
        dir = vec * invDist;
        tMax = max(dist - max(visBias, 0.02f), 0.001f);
    }

    if (SolariusSpatialTraceOccludedSingle(SolariusNearTlas, hitRecords, origin, dir, tMax, coneSlope))
        return false;

    if ((SolariusCB.flags & SOLARIUS_FLAG_HAS_FAR_TLAS) != 0u)
    {
        if (SolariusSpatialTraceOccludedSingle(SolariusFarTlas, hitRecords, origin, dir, tMax, coneSlope))
            return false;
    }

    return true;
}

bool SolariusDecodePixelSurface(
    Texture2D<float4> depthTex,
    Texture2D<float4> normalTex,
    float4 vRow0,
    float4 vRow1,
    float4 vRow2,
    uint2 pix,
    float2 activeInvDims,
    out float outHwDepth,
    out float outLinDepth,
    out float3 outPos,
    out float3 outNormal)
{
    outHwDepth = depthTex.Load(int3(pix, 0)).x;
    outLinDepth = 0.0f;
    outPos = float3(0.0f, 0.0f, 0.0f);
    outNormal = float3(0.0f, 0.0f, 1.0f);
    if (!(outHwDepth > 0.0f))
        return false;

    float denom = (vRow0.y + 1.0f) - outHwDepth;
    if (!SolariusIsFinite(denom) || abs(denom) < 1e-6f)
        return false;

    outLinDepth = vRow0.x * rcp(denom);
    if (!SolariusIsFinite(outLinDepth) || outLinDepth <= 0.0f)
        return false;

    float2 uv = saturate((float2(pix) + 0.5f) * activeInvDims);
    float2 ndc = float2(uv.x * 2.0f - 1.0f, uv.y * -2.0f + 1.0f);
    float3 viewRay = float3(
        vRow0.z * ndc.x + vRow0.w * ndc.y + vRow1.x,
        vRow1.y * ndc.x + vRow1.z * ndc.y + vRow1.w,
        vRow2.x * ndc.x + vRow2.y * ndc.y + vRow2.z);
    outPos = viewRay * outLinDepth;
    if (!SolariusIsFinite3(outPos))
        return false;

    outNormal = SolariusDecodeRageOct12(normalTex.Load(int3(pix, 0)).xyz);
    return SolariusIsFinite3(outNormal);
}

// Two-ring 8-tap Poisson disk offsets: 4 tight inner taps (1.5..4 px) catch thin railings/grass,
// 4 mid/outer taps (6..14 px) smooth broad walls, ceilings, floors, and furniture.
float2 SolariusUnitDiskOffset8(uint idx)
{
    if (idx == 0u) return float2( 0.14f,  0.07f);
    if (idx == 1u) return float2(-0.08f,  0.18f);
    if (idx == 2u) return float2(-0.22f, -0.10f);
    if (idx == 3u) return float2( 0.11f, -0.24f);
    if (idx == 4u) return float2( 0.52f,  0.28f);
    if (idx == 5u) return float2(-0.36f,  0.62f);
    if (idx == 6u) return float2(-0.78f, -0.36f);
    return float2( 0.56f, -0.74f);
}

void SolariusAccumSpatialTap(
    uint idx,
    uint2 centerPix,
    uint2 activeDims,
    float2 activeInvDims,
    uint rowStride,
    uint resH,
    float spatialRadius,
    float cosRot,
    float sinRot,
    float centerLinDepth,
    float3 centerPos,
    float3 centerNormal,
    float visBias,
    float coneSlope,
    Texture2D<float4> depthTex,
    Texture2D<float4> normalTex,
    float4 vRow0,
    float4 vRow1,
    float4 vRow2,
    RWByteAddressBuffer resBuf,
    SolariusBuf hitRecords,
    inout float3 accumRad,
    inout float accumWeight,
    inout uint fbRng,
    inout float fbWsum,
    inout float fbMs,
    inout bool fbIsSky,
    inout float3 fbSamplePos,
    inout uint fbSampleNormalOct,
    inout float3 fbRad,
    inout float fbHitDist,
    inout float fbLum)
{
    float2 baseOff = SolariusUnitDiskOffset8(idx);
    float2 rotOff = float2(
        baseOff.x * cosRot - baseOff.y * sinRot,
        baseOff.x * sinRot + baseOff.y * cosRot) * spatialRadius;
    int2 nPixI = int2(centerPix) + int2(round(rotOff));
    if (nPixI.x < 0 || nPixI.y < 0 ||
        nPixI.x >= int(activeDims.x) || nPixI.y >= int(activeDims.y) ||
        nPixI.x >= int(rowStride) || nPixI.y >= int(resH))
        return;

    uint2 nPix = uint2(nPixI);
    if (nPix.x == centerPix.x && nPix.y == centerPix.y)
        return;

    float nHwDepth;
    float nLinDepth;
    float3 nPos;
    float3 nNormal;
    if (!SolariusDecodePixelSurface(
            depthTex, normalTex, vRow0, vRow1, vRow2, nPix, activeInvDims,
            nHwDepth, nLinDepth, nPos, nNormal))
        return;

    float relDepth = abs(nLinDepth - centerLinDepth) / max(centerLinDepth, 1e-3f);
    if (!SolariusIsFinite(relDepth) || relDepth > SOLARIUS_SPATIAL_DEPTH_REL_MAX)
        return;

    float nDot = dot(centerNormal, nNormal);
    if (nDot < SOLARIUS_SPATIAL_NORMAL_DOT_MIN)
        return;

    SolariusReservoir nR = SolariusLoadReservoir(resBuf, nPix.y * rowStride + nPix.x);
    uint nFlags = nR.m_and_flags;
    if ((nFlags & SOLARIUS_RESERVOIR_FLAG_VALID) == 0u ||
        (nFlags & SOLARIUS_RESERVOIR_FLAG_DEBUG) != 0u)
        return;

    uint nMu = nFlags & 0xffffu;
    if (nMu == 0u || !SolariusIsFinite(nR.weight_sum) || nR.weight_sum < 0.0f)
        return;

    // Gentle spatial Gaussian + smooth normal falloff keeps 90-deg corners sharp while
    // eliminating normal-map isolation noise on wood grain, stucco, and woven fabric.
    float distSq = dot(baseOff, baseOff);
    float nDot2 = nDot * nDot;
    float normalW = nDot2 * nDot2;
    float tapWeight = float(min(nMu, 8u)) * exp(-distSq * 1.15f) * normalW;
    // Feedback reservoir pulls only from inner/mid taps (idx < 6) so samples stay local
    // and never smear across walls over consecutive frames.
    bool allowFeedback = (idx < 6u);
    float fbTapM = float(min(nMu, 4u)) * exp(-distSq * 1.5f) * normalW;

    if (nR.weight_sum == 0.0f)
    {
        // Valid dark/shadow neighbor on the same surface contributes 0 radiance and pulls weight honestly.
        accumWeight += tapWeight;
        if (allowFeedback)
            fbMs += fbTapM;
        return;
    }

    bool nIsSky = (nFlags & SOLARIUS_RESERVOIR_FLAG_SKY_MISS) != 0u;
    float scaleToC = 0.0f;
    uint shiftStatus = SolariusEvalSampleShift(
        centerPos, centerNormal, nPos, nNormal,
        nR.sample_pos, nR.sample_normal_oct, nIsSky, scaleToC);
    if (shiftStatus == 0u)
        return;

    // Always include validated same-surface neighbor in denominator; only add radiance when
    // sample lies in center's positive hemisphere AND passes RayQuery visibility (zero leaks).
    accumWeight += tapWeight;
    if (allowFeedback)
        fbMs += fbTapM;
    if (shiftStatus == 1u)
        return;

    float3 visOrigin = centerPos + centerNormal * visBias;
    if (!SolariusSampleVisible(hitRecords, visOrigin, nR.sample_pos, nIsSky, visBias, coneSlope))
        return;

    float4 nRadHalf = SolariusUnpackHalf4(nR.radiance_f16_packed);
    float3 nRad = SolariusSanitizeNonNeg(nRadHalf.rgb);
    accumRad += (nRad * (scaleToC * nR.weight_sum)) * tapWeight;

    if (allowFeedback)
    {
        float nLum = SolariusLuminance(nRad);
        float candW = fbTapM * nLum * (nR.weight_sum * scaleToC);
        if (SolariusIsFinite(candW) && candW > 0.0f)
        {
            fbWsum += candW;
            if (SolariusSpatialRand01(fbRng) * fbWsum < candW)
            {
                fbIsSky = nIsSky;
                fbSamplePos = nR.sample_pos;
                fbSampleNormalOct = nR.sample_normal_oct;
                fbRad = nRad;
                fbHitDist = nRadHalf.w;
                fbLum = nLum;
            }
        }
    }
}

void SolariusStoreOutGi(uint2 pix, float3 rgb)
{
    float3 safeRgb = SolariusSanitizeNonNeg(rgb);
    if ((SolariusCB.flags & SOLARIUS_FLAG_OUT_GI_PACK_9E5) != 0u)
    {
        RWTexture2D<uint> outGiU32 = ResourceDescriptorHeap[SolariusCB.out_gi_uav_slot];
        outGiU32[pix] = SolariusPackRgb9e5(safeRgb);
    }
    else
    {
        RWTexture2D<float4> outGiF = ResourceDescriptorHeap[SolariusCB.out_gi_uav_slot];
        outGiF[pix] = float4(safeRgb, 1.0f);
    }
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (SolariusCB.out_gi_uav_slot >= NULL_SLOT || SolariusCB.reservoir_slot >= NULL_SLOT)
        return;

    uint2 activeDims = SolariusCB.dims;
    float2 activeInvDims = SolariusCB.inv_dims;
    if (SolariusCB.temporal_cb_main_off != 0u)
    {
        SolariusBuf cbMain = SolariusOpenTableBuf(
            SolariusCB.temporal_table1_base, SolariusCB.temporal_cb_main_off);
        if (cbMain.slot < NULL_SLOT)
        {
            float4 cbDims = asfloat(cbMain.Load4(0x10u));
            if (SolariusIsFinite3(cbDims.xyz) && SolariusIsFinite(cbDims.w) &&
                cbDims.x >= 1.0f && cbDims.y >= 1.0f && cbDims.z > 0.0f && cbDims.w > 0.0f)
            {
                activeDims = uint2(cbDims.xy);
                activeInvDims = cbDims.zw;
            }
        }
    }

    // Critical row-stride invariant: index reservoirs by SolariusCB.dims.x (backing width),
    // never activeDims.x, so dynamic resolution scaling never produces diagonal row shear.
    uint rowStride = SolariusCB.dims.x > 0u ? SolariusCB.dims.x : activeDims.x;
    uint resH = SolariusCB.dims.y > 0u ? SolariusCB.dims.y : activeDims.y;
    uint2 pix = dtid.xy;
    if (pix.x >= activeDims.x || pix.y >= activeDims.y || pix.x >= rowStride || pix.y >= resH)
        return;

    uint depthSlot = SolariusTableWord(SolariusCB.temporal_table0_base, 0xac0u);
    uint normalSlot = SolariusTableWord(SolariusCB.temporal_table1_base, 0x40u);
    bool hasFeedback = SolariusCB.prev_reservoir_slot < NULL_SLOT;
    uint centerIdx = pix.y * rowStride + pix.x;
    if (depthSlot >= NULL_SLOT || normalSlot >= NULL_SLOT)
    {
        if (hasFeedback)
        {
            RWByteAddressBuffer fbBuf = ResourceDescriptorHeap[SolariusCB.prev_reservoir_slot];
            SolariusStoreEmptyReservoir(fbBuf, centerIdx);
        }
        return;
    }

    Texture2D<float4> depthTex = ResourceDescriptorHeap[depthSlot];
    float hwDepth = depthTex.Load(int3(pix, 0)).x;
    if (!(hwDepth > 0.0f))
    {
        if (hasFeedback)
        {
            RWByteAddressBuffer fbBuf = ResourceDescriptorHeap[SolariusCB.prev_reservoir_slot];
            SolariusStoreEmptyReservoir(fbBuf, centerIdx);
        }
        return;
    }

    RWByteAddressBuffer resBuf = ResourceDescriptorHeap[SolariusCB.reservoir_slot];
    SolariusReservoir centerR = SolariusLoadReservoir(resBuf, centerIdx);
    float4 cRadHalf = SolariusUnpackHalf4(centerR.radiance_f16_packed);
    float3 cRad = SolariusSanitizeNonNeg(cRadHalf.rgb);

    if (SolariusCB.debug_view != 0u || (centerR.m_and_flags & SOLARIUS_RESERVOIR_FLAG_DEBUG) != 0u)
    {
        SolariusStoreOutGi(pix, cRad);
        if (hasFeedback)
        {
            RWByteAddressBuffer fbBuf = ResourceDescriptorHeap[SolariusCB.prev_reservoir_slot];
            SolariusStoreEmptyReservoir(fbBuf, centerIdx);
        }
        return;
    }

    if ((centerR.m_and_flags & SOLARIUS_RESERVOIR_FLAG_VALID) == 0u)
    {
        SolariusStoreOutGi(pix, float3(0.0f, 0.0f, 0.0f));
        if (hasFeedback)
        {
            RWByteAddressBuffer fbBuf = ResourceDescriptorHeap[SolariusCB.prev_reservoir_slot];
            SolariusStoreEmptyReservoir(fbBuf, centerIdx);
        }
        return;
    }

    uint maxX = min(activeDims.x, rowStride) - 1u;
    uint maxY = min(activeDims.y, resH) - 1u;
    float cW = (SolariusIsFinite(centerR.weight_sum) && centerR.weight_sum > 0.0f)
        ? centerR.weight_sum
        : 0.0f;

    SolariusBuf srvView = SolariusOpenTableBuf(SolariusCB.temporal_table1_base, 0x000u);
    if (srvView.slot >= NULL_SLOT)
    {
        float3 fallbackOut = SolariusApplyFireflyLimit(
            resBuf, pix, maxX, maxY, rowStride, SolariusSanitizeNonNeg(cRad * cW));
        SolariusStoreOutGi(pix, fallbackOut);
        if (hasFeedback)
        {
            RWByteAddressBuffer fbBuf = ResourceDescriptorHeap[SolariusCB.prev_reservoir_slot];
            SolariusStoreReservoir(fbBuf, centerIdx, centerR);
        }
        return;
    }

    float4 vRow0 = asfloat(srvView.Load4(0x08u));
    float4 vRow1 = asfloat(srvView.Load4(0x18u));
    float4 vRow2 = asfloat(srvView.Load4(0x28u));
    Texture2D<float4> normalTex = ResourceDescriptorHeap[normalSlot];

    float cHwDepth;
    float linDepth;
    float3 curPos;
    float3 curN;
    if (!SolariusDecodePixelSurface(
            depthTex, normalTex, vRow0, vRow1, vRow2, pix, activeInvDims,
            cHwDepth, linDepth, curPos, curN))
    {
        float3 fallbackOut = SolariusApplyFireflyLimit(
            resBuf, pix, maxX, maxY, rowStride, SolariusSanitizeNonNeg(cRad * cW));
        SolariusStoreOutGi(pix, fallbackOut);
        if (hasFeedback)
        {
            RWByteAddressBuffer fbBuf = ResourceDescriptorHeap[SolariusCB.prev_reservoir_slot];
            SolariusStoreReservoir(fbBuf, centerIdx, centerR);
        }
        return;
    }

    // Interleaved Gradient Noise blue-noise disk rotation + resolution-scaled radius
    // eliminates low-frequency white-noise boiling across 832p Balanced through 1440p DLAA.
    float angle = SolariusIGN(pix, SolariusCB.frame_index) * SOLARIUS_TWO_PI;
    float sinRot;
    float cosRot;
    sincos(angle, sinRot, cosRot);
    float spatialRadius = clamp(float(activeDims.y) * (12.0f / 1080.0f), 10.0f, 18.0f);

    float visBias = clamp(0.002f * length(curPos), 0.02f, 0.25f);
    float coneSlope = max(activeInvDims.x, activeInvDims.y) * 2.0f;
    SolariusBuf hitRecords = SolariusOpenBuf(
        SolariusCB.hit_records_slot, SolariusCB.hit_records_byte_base);

    uint cMuRaw = max(min(centerR.m_and_flags & 0xffffu, 8u), 1u);
    float cWeight = float(cMuRaw);
    float3 accumRad = (cRad * cW) * cWeight;
    float accumWeight = cWeight;

    uint fbRng = SolariusHash32(pix.x ^ (pix.y * 0x9e3779b1u) ^ (SolariusCB.frame_index * 0x27d4eb2fu)) | 1u;
    float cFbM = float(min(cMuRaw, SOLARIUS_SPATIAL_FEEDBACK_MAX_M));
    float fbLum = SolariusLuminance(cRad);
    float fbWsum = cFbM * fbLum * cW;
    float fbMs = cFbM;
    bool fbIsSky = (centerR.m_and_flags & SOLARIUS_RESERVOIR_FLAG_SKY_MISS) != 0u;
    float3 fbSamplePos = centerR.sample_pos;
    uint fbSampleNormalOct = centerR.sample_normal_oct;
    float3 fbRad = cRad;
    float fbHitDist = cRadHalf.w;

    SolariusAccumSpatialTap(
        0u, pix, activeDims, activeInvDims, rowStride, resH, spatialRadius, cosRot, sinRot,
        linDepth, curPos, curN, visBias, coneSlope, depthTex, normalTex,
        vRow0, vRow1, vRow2, resBuf, hitRecords, accumRad, accumWeight,
        fbRng, fbWsum, fbMs, fbIsSky, fbSamplePos, fbSampleNormalOct, fbRad, fbHitDist, fbLum);
    SolariusAccumSpatialTap(
        1u, pix, activeDims, activeInvDims, rowStride, resH, spatialRadius, cosRot, sinRot,
        linDepth, curPos, curN, visBias, coneSlope, depthTex, normalTex,
        vRow0, vRow1, vRow2, resBuf, hitRecords, accumRad, accumWeight,
        fbRng, fbWsum, fbMs, fbIsSky, fbSamplePos, fbSampleNormalOct, fbRad, fbHitDist, fbLum);
    SolariusAccumSpatialTap(
        2u, pix, activeDims, activeInvDims, rowStride, resH, spatialRadius, cosRot, sinRot,
        linDepth, curPos, curN, visBias, coneSlope, depthTex, normalTex,
        vRow0, vRow1, vRow2, resBuf, hitRecords, accumRad, accumWeight,
        fbRng, fbWsum, fbMs, fbIsSky, fbSamplePos, fbSampleNormalOct, fbRad, fbHitDist, fbLum);
    SolariusAccumSpatialTap(
        3u, pix, activeDims, activeInvDims, rowStride, resH, spatialRadius, cosRot, sinRot,
        linDepth, curPos, curN, visBias, coneSlope, depthTex, normalTex,
        vRow0, vRow1, vRow2, resBuf, hitRecords, accumRad, accumWeight,
        fbRng, fbWsum, fbMs, fbIsSky, fbSamplePos, fbSampleNormalOct, fbRad, fbHitDist, fbLum);
    SolariusAccumSpatialTap(
        4u, pix, activeDims, activeInvDims, rowStride, resH, spatialRadius, cosRot, sinRot,
        linDepth, curPos, curN, visBias, coneSlope, depthTex, normalTex,
        vRow0, vRow1, vRow2, resBuf, hitRecords, accumRad, accumWeight,
        fbRng, fbWsum, fbMs, fbIsSky, fbSamplePos, fbSampleNormalOct, fbRad, fbHitDist, fbLum);
    SolariusAccumSpatialTap(
        5u, pix, activeDims, activeInvDims, rowStride, resH, spatialRadius, cosRot, sinRot,
        linDepth, curPos, curN, visBias, coneSlope, depthTex, normalTex,
        vRow0, vRow1, vRow2, resBuf, hitRecords, accumRad, accumWeight,
        fbRng, fbWsum, fbMs, fbIsSky, fbSamplePos, fbSampleNormalOct, fbRad, fbHitDist, fbLum);
    SolariusAccumSpatialTap(
        6u, pix, activeDims, activeInvDims, rowStride, resH, spatialRadius, cosRot, sinRot,
        linDepth, curPos, curN, visBias, coneSlope, depthTex, normalTex,
        vRow0, vRow1, vRow2, resBuf, hitRecords, accumRad, accumWeight,
        fbRng, fbWsum, fbMs, fbIsSky, fbSamplePos, fbSampleNormalOct, fbRad, fbHitDist, fbLum);
    SolariusAccumSpatialTap(
        7u, pix, activeDims, activeInvDims, rowStride, resH, spatialRadius, cosRot, sinRot,
        linDepth, curPos, curN, visBias, coneSlope, depthTex, normalTex,
        vRow0, vRow1, vRow2, resBuf, hitRecords, accumRad, accumWeight,
        fbRng, fbWsum, fbMs, fbIsSky, fbSamplePos, fbSampleNormalOct, fbRad, fbHitDist, fbLum);

    float3 outRad = accumRad / max(accumWeight, 1.0f);
    outRad = SolariusApplyFireflyLimit(resBuf, pix, maxX, maxY, rowStride, outRad);
    SolariusStoreOutGi(pix, outRad);

    // True spatiotemporal ReSTIR GI feedback: persist the inner/mid-ring visibility-verified
    // spatially-merged reservoir into `prev_reservoir_slot` for next frame's Pass 2 so
    // disoccluded surfaces in motion immediately seed from converged local neighbors.
    if (hasFeedback)
    {
        float fbPhat = max(fbLum, SOLARIUS_SPATIAL_MIN_PDF);
        float fbW = (fbWsum > 0.0f && fbLum > 0.0f && fbMs > 0.0f)
            ? min(fbWsum / max(fbMs * fbPhat, 1e-6f), SOLARIUS_SPATIAL_FEEDBACK_MAX_W)
            : 0.0f;
        uint fbOutM = clamp(uint(round(fbMs)), 1u, SOLARIUS_SPATIAL_FEEDBACK_MAX_M);
        float3 fbRadClamped = clamp(SolariusSanitizeNonNeg(fbRad), 0.0f, SOLARIUS_RESERVOIR_MAX_RADIANCE);

        SolariusReservoir fbRes;
        fbRes.sample_pos = fbSamplePos;
        fbRes.sample_normal_oct = fbIsSky ? 0u : fbSampleNormalOct;
        fbRes.radiance_f16_packed = SolariusPackHalf4(float4(fbRadClamped, fbHitDist));
        fbRes.weight_sum = SolariusIsFinite(fbW) ? max(fbW, 0.0f) : 0.0f;
        fbRes.target_pdf = fbPhat;
        fbRes.visible_pos = curPos;
        fbRes.m_and_flags = SOLARIUS_RESERVOIR_FLAG_VALID
            | (fbIsSky ? SOLARIUS_RESERVOIR_FLAG_SKY_MISS : 0u)
            | (fbOutM & 0xffffu);

        RWByteAddressBuffer fbBuf = ResourceDescriptorHeap[SolariusCB.prev_reservoir_slot];
        SolariusStoreReservoir(fbBuf, centerIdx, fbRes);
    }
}
