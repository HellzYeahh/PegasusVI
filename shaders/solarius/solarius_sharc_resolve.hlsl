// Project Solarius Pass 3: SHaRC staging resolve, EMA blend, and age eviction.
//
// Dispatches [numthreads(64, 1, 1)] across SolariusCB.sharc_capacity (524,288 slots
// -> 8,192 thread groups). Reads each 32-byte staging slot, zeroes it when non-empty
// for the next frame, blends fixed-point unexposed linear radiance into the matching
// resolved slot using bounded EMA (default 12 frames), and evicts stale resolved slots
// older than evictFrames (default 16 frames) with unsigned wrap-safe age subtraction.

#include "solarius_common.hlsli"

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    uint slotIdx = dtid.x;
    if (slotIdx >= SolariusCB.sharc_capacity)
        return;

    if (SolariusCB.sharc_staging_slot >= NULL_SLOT ||
        SolariusCB.sharc_resolved_slot >= NULL_SLOT)
        return;

    uint base = slotIdx * SOLARIUS_SHARC_SLOT_BYTES;
    RWByteAddressBuffer staging = ResourceDescriptorHeap[SolariusCB.sharc_staging_slot];
    RWByteAddressBuffer resolved = ResourceDescriptorHeap[SolariusCB.sharc_resolved_slot];

    uint4 st0 = staging.Load4(base);
    uint4 st1 = staging.Load4(base + 16u);
    if (any(st0 != 0u) || any(st1 != 0u))
    {
        uint4 zero4 = uint4(0u, 0u, 0u, 0u);
        staging.Store4(base, zero4);
        staging.Store4(base + 16u, zero4);
    }

    uint4 res0 = resolved.Load4(base);
    uint4 res1 = resolved.Load4(base + 16u);

    uint emaMax = max(SolariusCB.sharc_ema_and_evict & 0xffffu, 1u);
    uint evictFrames = (SolariusCB.sharc_ema_and_evict >> 16u) & 0xffffu;

    uint stKeyLo = st0.x;
    uint stKeyHi = st0.y;
    uint accumCount = st1.y;

    if (accumCount > 0u && stKeyLo != 0u && stKeyHi != 0u)
    {
        float invScale = SOLARIUS_SHARC_INV_FIXED_SCALE / float(accumCount);
        float3 newRad = clamp(
            SolariusSanitizeNonNeg(float3(st0.z, st0.w, st1.x) * invScale),
            0.0f,
            SOLARIUS_SHARC_MAX_RADIANCE);

        uint resKeyLo = res0.x;
        uint resKeyHi = res0.y;
        uint resCount = res1.y;

        if (resKeyLo == stKeyLo && resKeyHi == stKeyHi && resCount > 0u)
        {
            float3 resRad = SolariusSanitizeNonNeg(asfloat(uint3(res0.z, res0.w, res1.x)));
            float resLum = SolariusLuminance(resRad);
            float newLum = SolariusLuminance(newRad);
            float relDiff = abs(newLum - resLum) / max(max(newLum, resLum), 0.02f);

            // Fast reactive response when lighting genuinely shifts (headlights, doors,
            // moving into new rooms) while keeping smooth multi-frame averaging on steady voxels.
            uint nextCount = min(resCount + 1u, emaMax);
            float alpha = rcp(float(nextCount));
            if (relDiff > 0.55f)
            {
                float react = saturate((relDiff - 0.55f) * 0.65f);
                alpha = max(alpha, max(0.35f, react));
                nextCount = min(nextCount, 2u);
            }
            float3 blended = lerp(resRad, newRad, alpha);
            resolved.Store4(base, uint4(stKeyLo, stKeyHi, asuint(blended.x), asuint(blended.y)));
            resolved.Store4(base + 16u, uint4(asuint(blended.z), nextCount, SolariusCB.frame_index, st1.w));
        }
        else
        {
            resolved.Store4(base, uint4(stKeyLo, stKeyHi, asuint(newRad.x), asuint(newRad.y)));
            resolved.Store4(base + 16u, uint4(asuint(newRad.z), 1u, SolariusCB.frame_index, st1.w));
        }
        return;
    }

    if ((res0.x | res0.y) != 0u)
    {
        uint age = SolariusCB.frame_index - res1.z;
        if (age > evictFrames)
        {
            uint4 zero4 = uint4(0u, 0u, 0u, 0u);
            resolved.Store4(base, zero4);
            resolved.Store4(base + 16u, zero4);
        }
    }
}
