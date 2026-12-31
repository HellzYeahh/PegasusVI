// Project Solarius Pass 2: Multi-bounce diffuse GI inline path tracer.
//
// Dispatches [numthreads(8, 8, 1)] over the active DRS viewport, writing one
// 48-byte pre-exposed SolariusReservoir per pixel for Pass 4 spatial reuse.
//
// Verified RAGE 9 radiometric contracts:
// - Primary G-buffer (#5046 TemporalResolve, 34fb51b8a0312e82.compute.hlsl L205..L285):
//   cb_main_buf + 0x10 holds active dims (w, h, 1/w, 1/h), table0 + 0xac0 is hw_depth,
//   table1 + 0x000 is srv_view_buf, table1 + 0x040 is RGB8 12-bit oct normal, and
//   table0 + 0x2e0 + 0x00 holds float2(inv_exp, exp_val).
// - Sun GI scale (a53a7977fe762268_CS_IrradianceCache_Shade.ll L9413..L9684):
//   SunGiDir (sun_buf + 0x120) and SunDir (sun_buf + 0x110) point FROM sun TO ground
//   and are negated to form L_toward_sun. SunGI (sun_buf + 0x13C) * SunScale
//   (sun_scale_buf + 0xB4) is scaled by 0x3FD45F3060000000 (1/PI, L9658/L9661) and
//   directly initializes the local-light accumulator loop (L9682..L9769, L12748..L12750).
//   SunTint (+0x148) blends from 1.0 by a per-probe factor defaulting to 0.0 (L2399,
//   L9543..L9568), so unperturbed bounce Sun GI uses sunGiColor * sunScale * NdotL / PI.
// - Local lights (SolariusEvalLightRecord + Pass 1 LightGrid at cellIdx * 52u, fallback
//   top-16 tail at 131072u * 52u) already return cosine-weighted E / PI. Every selected
//   RIS candidate traces a RayQuery shadow ray (zero unoccluded local lights).
// - Sky Probe miss (a53a7977 L17823..L17878, L33713..L33808): SkyCube0 is sampled in
//   un-swizzled world direction and converted to unexposed linear radiance via * inv_exp.
//   Never reads the pre-TemporalResolve GI buffer or any snapshot buffer on ray misses.
// - SHaRC (32 B/slot, 524,288 slots): lock-free 2-key InterlockedCompareExchange claim
//   with zero spin-locks, fixed-point 1024x u32 accumulators clamped at 64.0f unexposed
//   linear radiance per deposit, and unexposed E / PI cached per world-locked voxel.

#include "solarius_common.hlsli"

static const float SOLARIUS_SKY_DISTANCE = 1000.0f;
static const float SOLARIUS_MIN_PDF = 1e-4f;
static const uint SOLARIUS_MAX_BOUNCES = 4u;
static const uint SOLARIUS_MAX_RPP = 2u;
static const uint SOLARIUS_TEMPORAL_MAX_M = 8u;
static const float SOLARIUS_TEMPORAL_MAX_W = 3.0f;
static const float SOLARIUS_BOUNCE_MAX_LUMA = 8.0f;
static const float SOLARIUS_TEMPORAL_DEPTH_REL_BASE = 0.06f;
static const float SOLARIUS_TEMPORAL_NORMAL_DOT_MIN = 0.85f;

struct SolariusRayHit
{
    bool hit;
    bool useFar;
    float t;
    float3 pos;
    uint instanceIndex;
    uint contribution;
    uint geometryIndex;
    uint primitiveIndex;
    float2 bary;
    float3x4 worldToObj;
};

uint SolariusNextRng(inout uint state)
{
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float SolariusRand01(inout uint state)
{
    // Exact 24-bit mantissa scaling keeps output strictly in [0.0f, 1.0f).
    return float(SolariusNextRng(state) >> 8u) * (1.0f / 16777216.0f);
}

float3 SolariusSampleSky(float3 rayDir, float invExp)
{
    if ((SolariusCB.flags & SOLARIUS_FLAG_HAS_SKY_CUBE0) == 0u ||
        SolariusCB.sky_cube0_slot >= NULL_SLOT)
        return float3(0.0f, 0.0f, 0.0f);

    TextureCube<float4> skyCube0 = ResourceDescriptorHeap[SolariusCB.sky_cube0_slot];
    float3 sampled = skyCube0.SampleLevel(SolariusLinearClamp, rayDir, 0.0f).rgb;
    return SolariusSanitizeNonNeg(sampled * invExp);
}

void SolariusLoadSunGi(out float3 outDirToward, out float3 outGiIrradOverPi)
{
    float3 dir = SolariusCB.sun_dir_toward;
    float dLenSq = dot(dir, dir);
    outDirToward = (SolariusIsFinite3(dir) && dLenSq > 1e-8f)
        ? (dir * rsqrt(dLenSq))
        : float3(0.0f, 0.0f, 1.0f);

    float3 sunColor = SolariusSanitizeNonNeg(SolariusCB.sun_color);
    float sunScale = (SolariusIsFinite(SolariusCB.sun_scale) && SolariusCB.sun_scale > 0.0f)
        ? SolariusCB.sun_scale
        : 0.0f;

    if ((SolariusCB.flags & SOLARIUS_FLAG_HAS_SUN_BUF) != 0u &&
        SolariusCB.sun_buf_slot < NULL_SLOT)
    {
        SolariusBuf sunBuf = SolariusOpenBuf(SolariusCB.sun_buf_slot, SolariusCB.sun_buf_byte_base);
        float3 giDir = asfloat(sunBuf.Load3(SOLARIUS_SUN_GI_DIR_OFF));
        float giLenSq = dot(giDir, giDir);
        if (SolariusIsFinite3(giDir) && giLenSq > 1e-8f)
        {
            outDirToward = -giDir * rsqrt(giLenSq);
        }
        else
        {
            float3 rawDir = asfloat(sunBuf.Load3(SOLARIUS_SUN_DIR_OFF));
            float rawLenSq = dot(rawDir, rawDir);
            if (SolariusIsFinite3(rawDir) && rawLenSq > 1e-8f)
                outDirToward = -rawDir * rsqrt(rawLenSq);
        }
        sunColor = SolariusSanitizeNonNeg(asfloat(sunBuf.Load3(SOLARIUS_SUN_GI_COLOR_OFF)));
    }

    if ((SolariusCB.flags & SOLARIUS_FLAG_HAS_SUN_SCALE) != 0u &&
        SolariusCB.sun_scale_slot < NULL_SLOT)
    {
        SolariusBuf scaleBuf = SolariusOpenBuf(SolariusCB.sun_scale_slot, SolariusCB.sun_scale_byte_base);
        float s = asfloat(scaleBuf.Load(SOLARIUS_SUN_SCALE_OFF));
        sunScale = (SolariusIsFinite(s) && s > 0.0f) ? s : 0.0f;
    }

    outGiIrradOverPi = sunColor * (sunScale * SOLARIUS_INV_PI);
}

bool SolariusTraceShadowSingle(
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

bool SolariusTraceShadowRay(
    SolariusBuf hitRecords,
    float3 origin,
    float3 dir,
    float tMax,
    float coneSlope)
{
    if (SolariusTraceShadowSingle(SolariusNearTlas, hitRecords, origin, dir, tMax, coneSlope))
        return true;

    if ((SolariusCB.flags & SOLARIUS_FLAG_HAS_FAR_TLAS) != 0u)
        return SolariusTraceShadowSingle(SolariusFarTlas, hitRecords, origin, dir, tMax, coneSlope);

    return false;
}

SolariusRayHit SolariusTraceBounceSingle(
    RaytracingAccelerationStructure tlas,
    SolariusBuf hitRecords,
    float3 origin,
    float3 dir,
    float tMax,
    float coneSlope,
    bool useFar)
{
    SolariusRayHit result;
    result.hit = false;
    result.useFar = useFar;
    result.t = tMax;
    result.pos = origin + dir * tMax;
    result.instanceIndex = 0u;
    result.contribution = 0u;
    result.geometryIndex = 0u;
    result.primitiveIndex = 0u;
    result.bary = float2(0.0f, 0.0f);
    result.worldToObj = (float3x4)0;

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.001f;
    ray.TMax = tMax;

    RayQuery<SOLARIUS_BOUNCE_RAY_FLAGS> rq;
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

    if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        result.hit = true;
        result.t = rq.CommittedRayT();
        result.pos = origin + dir * result.t;
        result.instanceIndex = rq.CommittedInstanceIndex();
        result.contribution = rq.CommittedInstanceContributionToHitGroupIndex();
        result.geometryIndex = rq.CommittedGeometryIndex();
        result.primitiveIndex = rq.CommittedPrimitiveIndex();
        result.bary = rq.CommittedTriangleBarycentrics();
        result.worldToObj = rq.CommittedWorldToObject3x4();
    }
    return result;
}

SolariusRayHit SolariusTraceBounceRay(
    SolariusBuf hitRecords,
    float3 origin,
    float3 dir,
    float coneSlope)
{
    SolariusRayHit nearHit = SolariusTraceBounceSingle(
        SolariusNearTlas, hitRecords, origin, dir, SOLARIUS_SKY_DISTANCE, coneSlope, false);
    if ((SolariusCB.flags & SOLARIUS_FLAG_HAS_FAR_TLAS) != 0u)
    {
        float farMax = nearHit.hit ? nearHit.t : SOLARIUS_SKY_DISTANCE;
        SolariusRayHit farHit = SolariusTraceBounceSingle(
            SolariusFarTlas, hitRecords, origin, dir, farMax, coneSlope, true);
        if (farHit.hit && (!nearHit.hit || farHit.t < nearHit.t))
            return farHit;
    }
    return nearHit;
}

float3 SolariusSharcCanonicalPos(float3 hitPos, float3 clipOrigin)
{
    return hitPos - clipOrigin;
}

uint2 SolariusComputeSharcTag(float3 hitPos, float3 hitNormal, float3 clipOrigin, out uint outLod)
{
    float camDist = length(hitPos);
    float cellSize = (SolariusIsFinite(SolariusCB.sharc_cell_size) && SolariusCB.sharc_cell_size > 0.0f)
        ? SolariusCB.sharc_cell_size
        : 0.5f;
    float lodF = floor(log2(max(camDist / 16.0f, 1.0f)));
    outLod = min(uint(max(lodF, 0.0f)), 7u);
    uint2 key = SolariusSharcKey(
        SolariusSharcCanonicalPos(hitPos, clipOrigin), hitNormal, camDist, cellSize);
    return uint2(key.x | 1u, key.y | 1u);
}

uint SolariusSharcBaseSlot(uint2 tag, uint capacity, bool isPow2)
{
    uint h = SolariusHash32(tag.x ^ (tag.y * 0x9e3779b1u));
    return isPow2 ? (h & (capacity - 1u)) : (h % capacity);
}

uint SolariusSharcProbeSlot(uint baseSlot, uint probe, uint capacity, bool isPow2)
{
    uint idx = baseSlot + probe;
    return isPow2 ? (idx & (capacity - 1u)) : (idx % capacity);
}

bool SolariusSharcLookup(uint2 tag, out float3 outRadUnexposed, out uint outCount)
{
    outRadUnexposed = float3(0.0f, 0.0f, 0.0f);
    outCount = 0u;
    uint capacity = SolariusCB.sharc_capacity;
    if (capacity == 0u || SolariusCB.sharc_resolved_slot >= NULL_SLOT)
        return false;

    bool isPow2 = (capacity & (capacity - 1u)) == 0u;
    uint baseSlot = SolariusSharcBaseSlot(tag, capacity, isPow2);
    RWByteAddressBuffer resolved = ResourceDescriptorHeap[SolariusCB.sharc_resolved_slot];
    // Scan all probe slots because Pass 3 evicts stale entries without tombstones.
    [unroll]
    for (uint probe = 0u; probe < SOLARIUS_SHARC_MAX_PROBES; ++probe)
    {
        uint slot = SolariusSharcProbeSlot(baseSlot, probe, capacity, isPow2);
        uint base = slot * SOLARIUS_SHARC_SLOT_BYTES;
        uint4 w0 = resolved.Load4(base);
        if (w0.x == tag.x && w0.y == tag.y)
        {
            uint4 w1 = resolved.Load4(base + 16u);
            if (w1.y > 0u)
            {
                outRadUnexposed = SolariusSanitizeNonNeg(asfloat(uint3(w0.z, w0.w, w1.x)));
                outCount = w1.y;
                return true;
            }
            return false;
        }
    }
    return false;
}

bool SolariusTryDepositToSlot(
    RWByteAddressBuffer staging,
    uint slot,
    uint2 tag,
    uint lod,
    float3 radUnexposed)
{
    uint base = slot * SOLARIUS_SHARC_SLOT_BYTES;

    uint origLo = 0u;
    staging.InterlockedCompareExchange(base + 0u, 0u, tag.x, origLo);
    if (origLo != 0u && origLo != tag.x)
        return false;

    uint origHi = 0u;
    staging.InterlockedCompareExchange(base + 4u, 0u, tag.y, origHi);
    if (origHi != 0u && origHi != tag.y)
        return false;

    float3 clamped = clamp(
        SolariusSanitizeNonNeg(radUnexposed), 0.0f, SOLARIUS_SHARC_MAX_RADIANCE);
    uint3 q = uint3(clamped * SOLARIUS_SHARC_FIXED_SCALE + 0.5f);
    staging.InterlockedAdd(base + 8u, q.x);
    staging.InterlockedAdd(base + 12u, q.y);
    staging.InterlockedAdd(base + 16u, q.z);
    staging.InterlockedAdd(base + 20u, 1u);
    staging.Store(base + 24u, SolariusCB.frame_index);
    staging.Store(base + 28u, (lod & 0xffu) | 0x100u);
    return true;
}

// Lock-free 2-key InterlockedCompareExchange claim + fixed-point deposit into SHaRC staging.
// Prefers existing matching resolved/staging slots before claiming an empty slot so
// tombstoneless Pass 3 eviction cannot fork duplicate live keys across a probe chain.
// Uses zero spin-locks so divergent SIMT lanes can never deadlock.
void SolariusSharcDeposit(uint2 tag, uint lod, float3 radUnexposed)
{
    uint capacity = SolariusCB.sharc_capacity;
    if (capacity == 0u || SolariusCB.sharc_staging_slot >= NULL_SLOT)
        return;

    bool isPow2 = (capacity & (capacity - 1u)) == 0u;
    uint baseSlot = SolariusSharcBaseSlot(tag, capacity, isPow2);
    RWByteAddressBuffer staging = ResourceDescriptorHeap[SolariusCB.sharc_staging_slot];

    if (SolariusCB.sharc_resolved_slot < NULL_SLOT)
    {
        RWByteAddressBuffer resolved = ResourceDescriptorHeap[SolariusCB.sharc_resolved_slot];
        [loop]
        for (uint probe = 0u; probe < SOLARIUS_SHARC_MAX_PROBES; ++probe)
        {
            uint slot = SolariusSharcProbeSlot(baseSlot, probe, capacity, isPow2);
            uint base = slot * SOLARIUS_SHARC_SLOT_BYTES;
            uint2 existingKey = resolved.Load2(base);
            if (existingKey.x == tag.x && existingKey.y == tag.y)
            {
                if (SolariusTryDepositToSlot(staging, slot, tag, lod, radUnexposed))
                    return;
            }
        }
    }

    [loop]
    for (uint probe = 0u; probe < SOLARIUS_SHARC_MAX_PROBES; ++probe)
    {
        uint slot = SolariusSharcProbeSlot(baseSlot, probe, capacity, isPow2);
        uint base = slot * SOLARIUS_SHARC_SLOT_BYTES;
        uint2 stagedKey = staging.Load2(base);
        if (stagedKey.x == tag.x && stagedKey.y == tag.y)
        {
            if (SolariusTryDepositToSlot(staging, slot, tag, lod, radUnexposed))
                return;
        }
    }

    [loop]
    for (uint probe = 0u; probe < SOLARIUS_SHARC_MAX_PROBES; ++probe)
    {
        uint slot = SolariusSharcProbeSlot(baseSlot, probe, capacity, isPow2);
        if (SolariusTryDepositToSlot(staging, slot, tag, lod, radUnexposed))
            return;
    }
}

// Evaluates Sun NEE + LightGrid local-light NEE (both shadow-ray occluded).
// On Bounce 0 (`splitDominant == true`), splits out the single brightest dominant local
// light deterministically (zero Monte Carlo noise on the primary room/street lamp!) while
// running exact unbiased 1-candidate streaming RIS across all remaining lights in one pass.
// On deeper bounces (`splitDominant == false`), uses fast 1-candidate RIS.
// Returns unexposed diffuse irradiance over PI (E / PI).
float3 SolariusEvalDirectNee(
    SolariusBuf hitRecords,
    SolariusBuf lightRecords,
    SolariusBuf lightColors,
    float3 hitPos,
    float3 hitNormal,
    float3 sunDirToward,
    float3 sunGiIrradOverPi,
    float coneSlope,
    bool splitDominant,
    inout uint rngState)
{
    float shadowBias = clamp(0.002f * length(hitPos), 0.015f, 0.25f);
    float3 shadowOrigin = hitPos + hitNormal * shadowBias;
    float3 totalNee = float3(0.0f, 0.0f, 0.0f);

    float sunNdl = saturate(dot(hitNormal, sunDirToward));
    if (sunNdl > 0.0f && any(sunGiIrradOverPi > 0.0f))
    {
        if (!SolariusTraceShadowRay(hitRecords, shadowOrigin, sunDirToward, SOLARIUS_SKY_DISTANCE, coneSlope))
            totalNee += sunGiIrradOverPi * sunNdl;
    }

    if (SolariusCB.lightgrid_slot < NULL_SLOT &&
        SolariusCB.light_records_slot < NULL_SLOT &&
        SolariusCB.light_colors_slot < NULL_SLOT)
    {
        RWByteAddressBuffer gridBuf = ResourceDescriptorHeap[SolariusCB.lightgrid_slot];
        uint cellIdx = 0u;
        uint baseOff = SOLARIUS_LIGHTGRID_FALLBACK_OFF;
        uint maxLights = SOLARIUS_LIGHTGRID_FALLBACK_MAX;
        if (SolariusLightGridCellIndex(hitPos, cellIdx))
        {
            baseOff = cellIdx * SOLARIUS_LIGHTGRID_CELL_BYTES;
            maxLights = SOLARIUS_LIGHTGRID_MAX_PER_CELL;
        }

        uint cellCount = min(gridBuf.Load(baseOff), maxLights);
        bool hasDom = false;
        float domW = 0.0f;
        float3 domContrib = float3(0.0f, 0.0f, 0.0f);
        float3 domSamplePos = hitPos;
        float domMaxT = 0.0f;

        float wSum = 0.0f;
        float selW = 0.0f;
        float3 selContrib = float3(0.0f, 0.0f, 0.0f);
        float3 selSamplePos = hitPos;
        float selMaxT = 0.0f;
        uint selCount = 0u;

        [loop]
        for (uint k = 0u; k < cellCount; ++k)
        {
            uint pair = gridBuf.Load(baseOff + 4u + (k >> 1u) * 4u);
            uint lightIdx = (pair >> ((k & 1u) * 16u)) & 0xffffu;
            float3 candPos;
            float candMaxT;
            float3 candContrib = SolariusEvalLightRecord(
                lightRecords, lightColors, lightIdx, hitPos, hitNormal, candPos, candMaxT);
            float w = SolariusLuminance(candContrib);
            if (!(w > 0.0f) || !(candMaxT > 0.002f))
                continue;

            float risW = w;
            float3 risContrib = candContrib;
            float3 risPos = candPos;
            float risMaxT = candMaxT;
            bool foldIntoRis = true;

            if (splitDominant)
            {
                if (!hasDom)
                {
                    hasDom = true;
                    domW = w;
                    domContrib = candContrib;
                    domSamplePos = candPos;
                    domMaxT = candMaxT;
                    foldIntoRis = false;
                }
                else if (w > domW)
                {
                    // Demote previous dominant light cleanly into the unbiased rest-RIS pool.
                    risW = domW;
                    risContrib = domContrib;
                    risPos = domSamplePos;
                    risMaxT = domMaxT;
                    domW = w;
                    domContrib = candContrib;
                    domSamplePos = candPos;
                    domMaxT = candMaxT;
                }
            }

            if (foldIntoRis)
            {
                wSum += risW;
                selCount += 1u;
                if (selCount == 1u || SolariusRand01(rngState) * wSum < risW)
                {
                    selContrib = risContrib;
                    selSamplePos = risPos;
                    selMaxT = risMaxT;
                    selW = risW;
                }
            }
        }

        if (hasDom)
        {
            float3 toSample = domSamplePos - shadowOrigin;
            float distSq = dot(toSample, toSample);
            float minDist = shadowBias + 0.001f;
            if (distSq > minDist * minDist)
            {
                float invDist = rsqrt(distSq);
                float dist = distSq * invDist;
                float3 shadowDir = toSample * invDist;
                float tMax = max(min(domMaxT - shadowBias, dist - 0.005f), 0.001f);
                if (!SolariusTraceShadowRay(hitRecords, shadowOrigin, shadowDir, tMax, coneSlope))
                    totalNee += domContrib;
            }
        }

        if (selCount > 0u && selW > 1e-6f && wSum > 0.0f)
        {
            float3 toSample = selSamplePos - shadowOrigin;
            float distSq = dot(toSample, toSample);
            float minDist = shadowBias + 0.001f;
            if (distSq > minDist * minDist)
            {
                float invDist = rsqrt(distSq);
                float dist = distSq * invDist;
                float3 shadowDir = toSample * invDist;
                float tMax = max(min(selMaxT - shadowBias, dist - 0.005f), 0.001f);
                if (!SolariusTraceShadowRay(hitRecords, shadowOrigin, shadowDir, tMax, coneSlope))
                    totalNee += selContrib * (wSum / max(selW, 1e-6f));
            }
        }
    }

    return SolariusSanitizeNonNeg(totalNee);
}

void SolariusCommitSharcPath(
    uint hitCount,
    bool endedOnSky,
    float3 skyTail,
    bool usedSharcTail,
    float3 sharcTailRad,
    uint2 k0, uint2 k1, uint2 k2, uint2 k3,
    uint lod0, uint lod1, uint lod2, uint lod3,
    float3 d0, float3 d1, float3 d2, float3 d3,
    float3 a1, float3 a2, float3 a3)
{
    if (hitCount == 0u)
        return;

    float3 suffix = endedOnSky ? skyTail : float3(0.0f, 0.0f, 0.0f);
    bool suffixIsOutgoing = endedOnSky;

    if (hitCount >= 4u)
    {
        if (!endedOnSky)
        {
            suffix = usedSharcTail ? sharcTailRad : d3;
            suffixIsOutgoing = false;
            if (!usedSharcTail)
                SolariusSharcDeposit(k3, lod3, d3);
        }
        float3 incoming = suffixIsOutgoing ? suffix : (a3 * suffix);
        suffix = d2 + incoming;
        suffixIsOutgoing = false;
        SolariusSharcDeposit(k2, lod2, suffix);
    }
    else if (hitCount == 3u)
    {
        if (!endedOnSky)
        {
            suffix = usedSharcTail ? sharcTailRad : d2;
            suffixIsOutgoing = false;
            if (!usedSharcTail)
                SolariusSharcDeposit(k2, lod2, d2);
        }
        else
        {
            suffix = d2 + skyTail;
            suffixIsOutgoing = false;
            SolariusSharcDeposit(k2, lod2, suffix);
        }
    }

    if (hitCount >= 3u)
    {
        float3 incoming = suffixIsOutgoing ? suffix : (a2 * suffix);
        suffix = d1 + incoming;
        suffixIsOutgoing = false;
        SolariusSharcDeposit(k1, lod1, suffix);
    }
    else if (hitCount == 2u)
    {
        if (!endedOnSky)
        {
            suffix = usedSharcTail ? sharcTailRad : d1;
            suffixIsOutgoing = false;
            if (!usedSharcTail)
                SolariusSharcDeposit(k1, lod1, d1);
        }
        else
        {
            suffix = d1 + skyTail;
            suffixIsOutgoing = false;
            SolariusSharcDeposit(k1, lod1, suffix);
        }
    }

    if (hitCount >= 2u)
    {
        float3 incoming = suffixIsOutgoing ? suffix : (a1 * suffix);
        suffix = d0 + incoming;
        SolariusSharcDeposit(k0, lod0, suffix);
    }
    else
    {
        if (!endedOnSky)
        {
            if (!usedSharcTail)
                SolariusSharcDeposit(k0, lod0, d0);
        }
        else
        {
            SolariusSharcDeposit(k0, lod0, d0 + skyTail);
        }
    }
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (SolariusCB.reservoir_slot >= NULL_SLOT)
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

    uint resW = SolariusCB.dims.x > 0u ? SolariusCB.dims.x : activeDims.x;
    uint resH = SolariusCB.dims.y > 0u ? SolariusCB.dims.y : activeDims.y;
    uint2 pix = dtid.xy;
    if (pix.x >= activeDims.x || pix.y >= activeDims.y || pix.x >= resW || pix.y >= resH)
        return;

    uint pixIdx = pix.y * resW + pix.x;
    RWByteAddressBuffer resBuf = ResourceDescriptorHeap[SolariusCB.reservoir_slot];

    uint depthSlot = SolariusTableWord(SolariusCB.temporal_table0_base, 0xac0u);
    uint normalSlot = SolariusTableWord(SolariusCB.temporal_table1_base, 0x40u);
    if (depthSlot >= NULL_SLOT || normalSlot >= NULL_SLOT)
    {
        SolariusStoreEmptyReservoir(resBuf, pixIdx);
        return;
    }

    Texture2D<float4> depthTex = ResourceDescriptorHeap[depthSlot];
    float hwDepth = depthTex.Load(int3(pix, 0)).x;
    if (!(hwDepth > 0.0f))
    {
        SolariusStoreEmptyReservoir(resBuf, pixIdx);
        return;
    }

    SolariusBuf srvView = SolariusOpenTableBuf(SolariusCB.temporal_table1_base, 0x000u);
    if (srvView.slot >= NULL_SLOT)
    {
        SolariusStoreEmptyReservoir(resBuf, pixIdx);
        return;
    }

    float4 v_row0 = asfloat(srvView.Load4(0x08u));
    float4 v_row1 = asfloat(srvView.Load4(0x18u));
    float4 v_row2 = asfloat(srvView.Load4(0x28u));
    float denom = (v_row0.y + 1.0f) - hwDepth;
    if (!SolariusIsFinite(denom) || abs(denom) < 1e-6f)
    {
        SolariusStoreEmptyReservoir(resBuf, pixIdx);
        return;
    }

    float lin_depth = v_row0.x * rcp(denom);
    if (!SolariusIsFinite(lin_depth) || lin_depth <= 0.0f)
    {
        SolariusStoreEmptyReservoir(resBuf, pixIdx);
        return;
    }

    float2 uv = saturate((float2(pix) + 0.5f) * activeInvDims);
    float2 ndc = float2(uv.x * 2.0f - 1.0f, uv.y * -2.0f + 1.0f);
    float3 view_ray = float3(
        v_row0.z * ndc.x + v_row0.w * ndc.y + v_row1.x,
        v_row1.y * ndc.x + v_row1.z * ndc.y + v_row1.w,
        v_row2.x * ndc.x + v_row2.y * ndc.y + v_row2.z);
    float3 cur_pos = view_ray * lin_depth;
    if (!SolariusIsFinite3(cur_pos))
    {
        SolariusStoreEmptyReservoir(resBuf, pixIdx);
        return;
    }

    Texture2D<float4> normalTex = ResourceDescriptorHeap[normalSlot];
    float3 cur_n = SolariusDecodeRageOct12(normalTex.Load(int3(pix, 0)).xyz);

    float exp_val = 1.0f;
    float inv_exp = 1.0f;
    SolariusBuf expBuf = SolariusOpenTableBuf(SolariusCB.temporal_table0_base, 0x2e0u);
    if (expBuf.slot < NULL_SLOT)
    {
        float2 expPair = asfloat(expBuf.Load2(0x00u));
        exp_val = (SolariusIsFinite(expPair.y) && expPair.y > 1e-6f) ? expPair.y : 1.0f;
        inv_exp = (SolariusIsFinite(expPair.x) && expPair.x > 1e-6f) ? expPair.x : rcp(exp_val);
    }

    SolariusBuf hitRecords = SolariusOpenBuf(
        SolariusCB.hit_records_slot, SolariusCB.hit_records_byte_base);
    SolariusBuf lightRecords = SolariusOpenBuf(
        SolariusCB.light_records_slot, SolariusCB.light_records_byte_base);
    SolariusBuf lightColors = SolariusOpenBuf(
        SolariusCB.light_colors_slot, SolariusCB.light_colors_byte_base);

    float3 clipOrigin = SolariusCB.cam_origin;
    if ((SolariusCB.flags & SOLARIUS_FLAG_HAS_T12) != 0u && SolariusCB.t12_slot < NULL_SLOT)
    {
        SolariusBuf t12 = SolariusOpenBuf(SolariusCB.t12_slot, SolariusCB.t12_byte_base);
        float3 t12Origin = asfloat(t12.Load3(SOLARIUS_IC_T12_CAM_ORIGIN_OFF));
        if (SolariusIsFinite3(t12Origin))
            clipOrigin = t12Origin;
    }

    float3 sunDirToward;
    float3 sunGiIrradOverPi;
    SolariusLoadSunGi(sunDirToward, sunGiIrradOverPi);

    uint rpp = clamp(SolariusCB.rays_per_pixel, 1u, SOLARIUS_MAX_RPP);
    uint maxBounces = clamp(SolariusCB.max_bounces, 1u, SOLARIUS_MAX_BOUNCES);
    uint debugView = SolariusCB.debug_view;
    float coneSlope = max(activeInvDims.x, activeInvDims.y) * 2.0f;
    float primaryBias = clamp(0.002f * length(cur_pos), 0.02f, 0.25f);
    uint pixHash = SolariusHash32(pix.x ^ (pix.y * 0x9e3779b1u) ^ (SolariusCB.frame_index * 0x85ebca6bu));
    uint rngState = pixHash | 1u;
    float2 blueJitter = float2(
        SolariusIGN(pix, SolariusCB.frame_index),
        SolariusIGN(pix + uint2(17u, 31u), SolariusCB.frame_index + 7u));

    float wSum = 0.0f;
    bool selIsSky = false;
    float3 selSamplePos = cur_pos;
    float3 selSampleNormal = cur_n;
    float3 selRadPreExp = float3(0.0f, 0.0f, 0.0f);
    float selHitDist = 0.0f;
    float selPdf = 0.0f;
    float3 debugColor = float3(0.0f, 0.0f, 0.0f);

    [loop]
    for (uint r = 0u; r < rpp; ++r)
    {
        uint sampleIdx = SolariusCB.frame_index * rpp + r;
        float2 u = SolariusScrambledSobol2D(
            sampleIdx,
            pixHash ^ (r * 0x27d4eb2fu),
            SolariusHash32(pixHash ^ (r + 17u)));
        float hemPdf = 0.0f;
        float3 rayDir = SolariusCosineHemisphere(cur_n, u, hemPdf);
        float3 rayOrigin = cur_pos + cur_n * primaryBias;
        // 25% rotating 2x2 spatial-temporal cohort traces full bounce depth and refreshes
        // SHaRC voxels every 4 frames; 75% terminate early into converged warm SHaRC voxels
        // at b >= 1, cutting secondary-bounce variance and RT ray load by ~50%.
        bool isSharcRefreshRay = (((pix.x ^ pix.y) + SolariusCB.frame_index + r) & 3u) == 0u;

        float3 throughput = float3(1.0f, 1.0f, 1.0f);
        float3 pathRad = float3(0.0f, 0.0f, 0.0f);
        float3 skyContrib = float3(0.0f, 0.0f, 0.0f);
        float3 directBounce1 = float3(0.0f, 0.0f, 0.0f);
        float3 emissiveBounce1 = float3(0.0f, 0.0f, 0.0f);
        float3 albedoBounce1 = float3(0.0f, 0.0f, 0.0f);
        float3 sharcBounce1 = float3(0.0f, 0.0f, 0.0f);

        bool firstIsSky = false;
        float3 firstPos = cur_pos + rayDir * SOLARIUS_SKY_DISTANCE;
        float3 firstNormal = float3(0.0f, 0.0f, 1.0f);
        float firstDist = SOLARIUS_SKY_DISTANCE;

        uint hitCount = 0u;
        bool endedOnSky = false;
        float3 skyTail = float3(0.0f, 0.0f, 0.0f);
        bool usedSharcTail = false;
        float3 sharcTailRad = float3(0.0f, 0.0f, 0.0f);

        uint2 k0 = uint2(0u, 0u);
        uint2 k1 = uint2(0u, 0u);
        uint2 k2 = uint2(0u, 0u);
        uint2 k3 = uint2(0u, 0u);
        uint lod0 = 0u;
        uint lod1 = 0u;
        uint lod2 = 0u;
        uint lod3 = 0u;
        float3 d0 = float3(0.0f, 0.0f, 0.0f);
        float3 d1 = float3(0.0f, 0.0f, 0.0f);
        float3 d2 = float3(0.0f, 0.0f, 0.0f);
        float3 d3 = float3(0.0f, 0.0f, 0.0f);
        float3 a1 = float3(0.0f, 0.0f, 0.0f);
        float3 a2 = float3(0.0f, 0.0f, 0.0f);
        float3 a3 = float3(0.0f, 0.0f, 0.0f);

        [loop]
        for (uint b = 0u; b < maxBounces; ++b)
        {
            SolariusRayHit hit = SolariusTraceBounceRay(hitRecords, rayOrigin, rayDir, coneSlope);
            if (!hit.hit)
            {
                float3 skyUnexposed = SolariusSampleSky(rayDir, inv_exp);
                if (b == 0u)
                {
                    firstIsSky = true;
                    firstPos = rayDir;
                    firstDist = SOLARIUS_SKY_DISTANCE;
                }
                pathRad += throughput * skyUnexposed;
                skyContrib += throughput * skyUnexposed;
                endedOnSky = true;
                skyTail = skyUnexposed;
                break;
            }

            float3 hitNormal = SolariusDecodeHitNormalWorld(
                hit.useFar, hit.instanceIndex, hit.geometryIndex, hit.primitiveIndex, hit.worldToObj, rayDir);
            float mip = clamp(log2(max(hit.t * coneSlope * 128.0f, 1.0f)), 0.0f, 6.0f);
            float3 hitAlbedo = SolariusDecodeHitAlbedo(
                hitRecords, hit.contribution, hit.geometryIndex, hit.primitiveIndex, hit.bary, mip);
            float3 hitEmissive = SolariusDecodeHitEmissive(
                hitRecords, hit.contribution, hit.geometryIndex);

            uint lod = 0u;
            uint2 tag = SolariusComputeSharcTag(hit.pos, hitNormal, clipOrigin, lod);
            float3 cachedRad = float3(0.0f, 0.0f, 0.0f);
            uint cachedCount = 0u;
            bool isLastBounce = (b + 1u >= maxBounces);

            if (b == 0u)
            {
                firstIsSky = false;
                firstPos = hit.pos;
                firstNormal = hitNormal;
                firstDist = hit.t;
                albedoBounce1 = hitAlbedo;
                emissiveBounce1 = hitEmissive;
                if (debugView == SOLARIUS_DEBUG_SHARC)
                {
                    if (SolariusSharcLookup(tag, cachedRad, cachedCount))
                        sharcBounce1 = cachedRad;
                }
            }

            pathRad += throughput * hitEmissive;
            throughput *= hitAlbedo;

            bool sharcHit = false;
            if (b >= 1u && !isSharcRefreshRay)
                sharcHit = SolariusSharcLookup(tag, cachedRad, cachedCount);

            // Bounce 0 always runs exact direct NEE (keeps contact creases crisp and 1B pure).
            // On Bounce 1+, non-refresh rays terminate into warm (>= 2 frames) SHaRC voxels
            // for fast multi-bounce propagation & low variance; refresh rays + cold voxels
            // trace full depth and deposit fresh multi-bounce energy back into SHaRC.
            bool terminateInSharc = (b >= 1u) && sharcHit && ((cachedCount >= 2u) || isLastBounce);

            float3 directNee = float3(0.0f, 0.0f, 0.0f);
            if (terminateInSharc)
            {
                usedSharcTail = true;
                sharcTailRad = cachedRad;
                pathRad += throughput * cachedRad;
            }
            else
            {
                directNee = SolariusEvalDirectNee(
                    hitRecords,
                    lightRecords,
                    lightColors,
                    hit.pos,
                    hitNormal,
                    sunDirToward,
                    sunGiIrradOverPi,
                    coneSlope,
                    b == 0u,
                    rngState);
                pathRad += throughput * directNee;
                if (b == 0u)
                    directBounce1 = throughput * directNee;
            }

            if (b == 0u)
            {
                k0 = tag; lod0 = lod; d0 = directNee;
            }
            else if (b == 1u)
            {
                k1 = tag; lod1 = lod; d1 = directNee; a1 = hitAlbedo;
            }
            else if (b == 2u)
            {
                k2 = tag; lod2 = lod; d2 = directNee; a2 = hitAlbedo;
            }
            else
            {
                k3 = tag; lod3 = lod; d3 = directNee; a3 = hitAlbedo;
            }
            hitCount = b + 1u;

            if (isLastBounce || terminateInSharc)
                break;

            float bounceBias = clamp(0.002f * length(hit.pos), 0.015f, 0.25f);
            float2 uNext = SolariusR2((b + 1u) * SOLARIUS_MAX_RPP + r, blueJitter);
            float nextPdf = 0.0f;
            rayDir = SolariusCosineHemisphere(hitNormal, uNext, nextPdf);
            rayOrigin = hit.pos + hitNormal * bounceBias;
        }

        SolariusCommitSharcPath(
            hitCount, endedOnSky, skyTail, usedSharcTail, sharcTailRad,
            k0, k1, k2, k3, lod0, lod1, lod2, lod3,
            d0, d1, d2, d3, a1, a2, a3);

        float3 candRadPreExp = SolariusSanitizeNonNeg(pathRad * exp_val);
        float candLuma = SolariusLuminance(candRadPreExp);
        if (candLuma > SOLARIUS_BOUNCE_MAX_LUMA)
            candRadPreExp *= SOLARIUS_BOUNCE_MAX_LUMA / candLuma;
        candRadPreExp = clamp(candRadPreExp, 0.0f, SOLARIUS_RESERVOIR_MAX_RADIANCE);
        float candPdf = SolariusLuminance(candRadPreExp);
        wSum += candPdf;

        bool selectThis = (r == 0u) || (candPdf > 0.0f && SolariusRand01(rngState) * wSum < candPdf);
        if (selectThis)
        {
            selIsSky = firstIsSky;
            selSamplePos = firstPos;
            selSampleNormal = firstNormal;
            selRadPreExp = candRadPreExp;
            selHitDist = firstDist;
            selPdf = candPdf;

            if (debugView == SOLARIUS_DEBUG_ALBEDO)
                debugColor = albedoBounce1;
            else if (debugView == SOLARIUS_DEBUG_EMISSIVE)
                debugColor = emissiveBounce1 * exp_val;
            else if (debugView == SOLARIUS_DEBUG_SKY)
                debugColor = skyContrib * exp_val;
            else if (debugView == SOLARIUS_DEBUG_DIRECT_NEE)
                debugColor = directBounce1 * exp_val;
            else if (debugView == SOLARIUS_DEBUG_BOUNCE_ONLY)
                debugColor = max(pathRad - directBounce1, 0.0f) * exp_val;
            else if (debugView == SOLARIUS_DEBUG_SHARC)
                debugColor = sharcBounce1 * exp_val;
        }
    }

    SolariusReservoir outRes;
    outRes.visible_pos = cur_pos;

    if (debugView >= SOLARIUS_DEBUG_ALBEDO && debugView <= SOLARIUS_DEBUG_SHARC)
    {
        float3 dbgClamped = clamp(
            SolariusSanitizeNonNeg(debugColor), 0.0f, SOLARIUS_RESERVOIR_MAX_RADIANCE);
        outRes.sample_pos = selSamplePos;
        outRes.sample_normal_oct = selIsSky ? 0u : SolariusPackOct16x2(selSampleNormal);
        outRes.radiance_f16_packed = SolariusPackHalf4(float4(dbgClamped, selHitDist));
        outRes.weight_sum = 1.0f;
        outRes.target_pdf = max(SolariusLuminance(dbgClamped), SOLARIUS_MIN_PDF);
        outRes.m_and_flags = SOLARIUS_RESERVOIR_FLAG_VALID | SOLARIUS_RESERVOIR_FLAG_DEBUG | 1u;
        SolariusStoreReservoir(resBuf, pixIdx, outRes);
        return;
    }

    float pHat = max(selPdf, SOLARIUS_MIN_PDF);
    float normWeight = (wSum > 0.0f && selPdf > 0.0f)
        ? (wSum / (float(rpp) * pHat))
        : 0.0f;
    float curW = SolariusIsFinite(normWeight) ? max(normWeight, 0.0f) : 0.0f;
    uint curM = clamp(rpp, 1u, SOLARIUS_TEMPORAL_MAX_M);

    // Temporal ReSTIR GI reuse: reproject into previous frame's read-only reservoir buffer
    // using #5046 TemporalResolve's verified motion vectors, prev depth/normal, and exposure
    // scale, plus camera-delta geometric disocclusion rejection to prevent character ghosting.
    if ((SolariusCB.flags & SOLARIUS_FLAG_HAS_PREV_RESERVOIRS) != 0u &&
        SolariusCB.prev_reservoir_slot < NULL_SLOT)
    {
        uint mvSlot = SolariusTableWord(
            SolariusCB.temporal_table0_base, SOLARIUS_TEMPORAL_MV_T0_OFF);
        uint prevDepthSlot = SolariusTableWord(
            SolariusCB.temporal_table1_base, SOLARIUS_TEMPORAL_PREV_DEPTH_T1_OFF);
        uint prevNormalOff = ((SolariusCB.flags & SOLARIUS_FLAG_TEMPORAL_WIDE_CB) != 0u)
            ? SOLARIUS_TEMPORAL_WIDE_PREV_NORMAL_T1_OFF
            : SOLARIUS_TEMPORAL_PREV_NORMAL_T1_OFF;
        uint prevNormalSlot = SolariusTableWord(
            SolariusCB.temporal_table1_base, prevNormalOff);
        SolariusBuf prevExpBuf = SolariusOpenTableBuf(
            SolariusCB.temporal_table0_base, SOLARIUS_TEMPORAL_PREV_EXP_T0_OFF);

        if (mvSlot < NULL_SLOT && prevDepthSlot < NULL_SLOT && prevNormalSlot < NULL_SLOT)
        {
            float2 mvScale = asfloat(srvView.Load2(0x4cu));
            Texture2D<float4> mvTex = ResourceDescriptorHeap[mvSlot];
            float2 mv = mvTex.Load(int3(pix, 0)).xy;
            float2 prevUv = uv + mv * mvScale;

            float prevInvExp = inv_exp;
            if (prevExpBuf.slot < NULL_SLOT)
                prevInvExp = asfloat(prevExpBuf.Load(0x00u));

            // table0 + 0x4c0 stores 1 / prev_exp (34fb51b8a0312e82 L295, L441), so
            // multiplying by cur exp_val converts previous pre-exposed radiance into
            // current pre-exposed space (exact 1.0 in steady exposure).
            float prevToCurExp = prevInvExp * exp_val;
            bool expOk = SolariusIsFinite(prevInvExp) && prevInvExp > 0.0f &&
                SolariusIsFinite(prevToCurExp) && prevToCurExp >= 0.25f && prevToCurExp <= 4.0f;
            if (expOk && SolariusIsFinite(prevUv.x) && SolariusIsFinite(prevUv.y) &&
                prevUv.x >= 0.0f && prevUv.x < 1.0f && prevUv.y >= 0.0f && prevUv.y < 1.0f)
            {
                // 2x2 bilinear footprint candidate search: prevents fractional motion vectors
                // on grazing floors, brick edges, and foliage from falsely dropping temporal lock.
                float2 prevPxF = prevUv * float2(activeDims) - 0.5f;
                int2 basePx = int2(floor(prevPxF));
                float2 fracPx = saturate(prevPxF - float2(basePx));
                float viewLen = max(length(cur_pos), 1e-4f);
                float ndotv = abs(dot(cur_n, -cur_pos / viewLen));
                float depthRelMax = SOLARIUS_TEMPORAL_DEPTH_REL_BASE + 0.06f * (1.0f - ndotv);
                float disoccMax = max(0.10f * lin_depth, 0.12f);

                Texture2D<float4> prevDepthTex = ResourceDescriptorHeap[prevDepthSlot];
                Texture2D<float4> prevNormalTex = ResourceDescriptorHeap[prevNormalSlot];
                RWByteAddressBuffer prevResBuf =
                    ResourceDescriptorHeap[SolariusCB.prev_reservoir_slot];

                bool foundBest = false;
                float bestScore = 1e9f;
                SolariusReservoir bestPrevR;
                bestPrevR.sample_pos = float3(0.0f, 0.0f, 0.0f);
                bestPrevR.sample_normal_oct = 0u;
                bestPrevR.radiance_f16_packed = uint2(0u, 0u);
                bestPrevR.weight_sum = 0.0f;
                bestPrevR.target_pdf = 0.0f;
                bestPrevR.visible_pos = float3(0.0f, 0.0f, 0.0f);
                bestPrevR.m_and_flags = 0u;
                float3 bestPrevSamplePosCur = float3(0.0f, 0.0f, 0.0f);
                bool bestPrevIsSky = false;
                float bestPrevScale = 1.0f;
                uint bestShiftStatus = 0u;

                [unroll]
                for (uint tap = 0u; tap < 4u; ++tap)
                {
                    int ox = int(tap & 1u);
                    int oy = int(tap >> 1u);
                    int2 candPxI = basePx + int2(ox, oy);
                    if (candPxI.x < 0 || candPxI.y < 0 ||
                        candPxI.x >= int(activeDims.x) || candPxI.y >= int(activeDims.y) ||
                        candPxI.x >= int(resW) || candPxI.y >= int(resH))
                        continue;

                    uint2 candPx = uint2(candPxI);
                    float prevLinDepth = abs(prevDepthTex.Load(int3(candPx, 0)).x);
                    float relDepth = abs(prevLinDepth - lin_depth) / max(lin_depth, 1e-3f);
                    if (!SolariusIsFinite(prevLinDepth) || prevLinDepth <= 1e-4f ||
                        !SolariusIsFinite(relDepth) || relDepth > depthRelMax)
                        continue;

                    float2 prevOct = prevNormalTex.Load(int3(candPx, 0)).xy * 2.0f - 1.0f;
                    float3 prevN = SolariusDecodeOct(prevOct);
                    float nDot = dot(cur_n, prevN);
                    if (!SolariusIsFinite3(prevN) || nDot < SOLARIUS_TEMPORAL_NORMAL_DOT_MIN)
                        continue;

                    SolariusReservoir candR =
                        SolariusLoadReservoir(prevResBuf, candPx.y * resW + candPx.x);
                    uint candFlags = candR.m_and_flags;
                    uint candMu = candFlags & 0xffffu;
                    bool candValid = (candFlags & SOLARIUS_RESERVOIR_FLAG_VALID) != 0u &&
                        (candFlags & SOLARIUS_RESERVOIR_FLAG_DEBUG) == 0u &&
                        candMu > 0u &&
                        SolariusIsFinite(candR.weight_sum) &&
                        candR.weight_sum >= 0.0f;
                    if (!candValid)
                        continue;

                    float3 prevVisCur = candR.visible_pos - SolariusCB.cam_delta;
                    float disoccDist = length(cur_pos - prevVisCur);
                    if (!SolariusIsFinite(disoccDist) || disoccDist > disoccMax)
                        continue;

                    bool candIsSky = (candFlags & SOLARIUS_RESERVOIR_FLAG_SKY_MISS) != 0u;
                    float3 candSamplePosCur = candIsSky
                        ? candR.sample_pos
                        : (candR.sample_pos - SolariusCB.cam_delta);
                    float candScale = 1.0f;
                    uint candShift = 2u;
                    if (candR.weight_sum > 0.0f)
                    {
                        candShift = SolariusEvalSampleShift(
                            cur_pos, cur_n, prevVisCur, prevN,
                            candSamplePosCur, candR.sample_normal_oct,
                            candIsSky, candScale);
                    }
                    if (candShift == 0u)
                        continue;

                    float wx = ox == 0 ? (1.0f - fracPx.x) : fracPx.x;
                    float wy = oy == 0 ? (1.0f - fracPx.y) : fracPx.y;
                    float bilW = wx * wy;
                    float score = (relDepth / max(depthRelMax, 1e-4f))
                        + ((1.0f - nDot) / 0.15f)
                        + (disoccDist / max(disoccMax, 1e-4f))
                        - 0.35f * bilW;
                    if (!foundBest || score < bestScore)
                    {
                        foundBest = true;
                        bestScore = score;
                        bestPrevR = candR;
                        bestPrevSamplePosCur = candSamplePosCur;
                        bestPrevIsSky = candIsSky;
                        bestPrevScale = candScale;
                        bestShiftStatus = candShift;
                    }
                }

                if (foundBest)
                {
                    uint prevMu = bestPrevR.m_and_flags & 0xffffu;
                    uint clampedPrevM = min(prevMu, SOLARIUS_TEMPORAL_MAX_M);
                    float cMf = float(curM);
                    float pMf = float(clampedPrevM);

                    // Keep L_o(H_1) exposure-rescaled only (never compounded by Jacobian);
                    // apply Jacobian solely to the reprojected reservoir weight.
                    float3 prevRadRaw = SolariusSanitizeNonNeg(
                        SolariusUnpackHalf4(bestPrevR.radiance_f16_packed).rgb);
                    float3 prevRadCur = (bestShiftStatus == 2u && bestPrevR.weight_sum > 0.0f)
                        ? clamp(
                            prevRadRaw * prevToCurExp,
                            0.0f,
                            SOLARIUS_RESERVOIR_MAX_RADIANCE)
                        : float3(0.0f, 0.0f, 0.0f);
                    float prevLum = SolariusLuminance(prevRadCur);
                    float curLum = SolariusLuminance(selRadPreExp);

                    float wCur = cMf * curLum * curW;
                    float wPrev = (bestShiftStatus == 2u && bestPrevR.weight_sum > 0.0f)
                        ? (pMf * prevLum * (bestPrevR.weight_sum * bestPrevScale))
                        : 0.0f;
                    float totalW = wCur + wPrev;
                    uint mergedM = min(curM + clampedPrevM, SOLARIUS_TEMPORAL_MAX_M);
                    float denomM = cMf + pMf;

                    if (totalW > 0.0f && wPrev > 0.0f &&
                        SolariusRand01(rngState) * totalW < wPrev)
                    {
                        selIsSky = bestPrevIsSky;
                        selSamplePos = bestPrevSamplePosCur;
                        selSampleNormal = bestPrevIsSky
                            ? float3(0.0f, 0.0f, 1.0f)
                            : SolariusUnpackOct16x2(bestPrevR.sample_normal_oct);
                        selRadPreExp = prevRadCur;
                        selHitDist = SolariusUnpackHalf4(bestPrevR.radiance_f16_packed).w;
                        pHat = max(prevLum, SOLARIUS_MIN_PDF);
                        curW = min(totalW / max(denomM * pHat, 1e-6f), SOLARIUS_TEMPORAL_MAX_W);
                    }
                    else
                    {
                        pHat = max(curLum, SOLARIUS_MIN_PDF);
                        curW = (totalW > 0.0f && curLum > 0.0f)
                            ? min(totalW / max(denomM * pHat, 1e-6f), SOLARIUS_TEMPORAL_MAX_W)
                            : 0.0f;
                    }
                    curM = mergedM;
                }
            }
        }
    }

    outRes.sample_pos = selSamplePos;
    outRes.sample_normal_oct = selIsSky ? 0u : SolariusPackOct16x2(selSampleNormal);
    outRes.radiance_f16_packed = SolariusPackHalf4(float4(selRadPreExp, selHitDist));
    outRes.weight_sum = SolariusIsFinite(curW) ? max(curW, 0.0f) : 0.0f;
    outRes.target_pdf = pHat;
    outRes.m_and_flags = SOLARIUS_RESERVOIR_FLAG_VALID
        | (selIsSky ? SOLARIUS_RESERVOIR_FLAG_SKY_MISS : 0u)
        | (curM & 0xffffu);

    SolariusStoreReservoir(resBuf, pixIdx, outRes);
}
