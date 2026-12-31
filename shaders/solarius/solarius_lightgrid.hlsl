// Project Solarius Pass 1: Deterministic AABB-clustered LightGrid builder.
//
// Dispatches 16 x 16 x 8 groups of [numthreads(4, 4, 4)] covering 64 x 64 x 32
// camera-relative cells (2.0 m/cell -> [-64, +64] m X/Y, [-32, +32] m Z).
// Maintains a strictly deterministic descending top-24 list per cell in
// registers (tie-breaking on smaller light index) with zero atomic operations.
// Thread (0, 0, 0) also emits a global top-16 long-range fallback tail for
// bounce hits outside the grid bounds.

#include "solarius_common.hlsli"

uint SolariusLoadActiveLightCount()
{
    if (SolariusCB.light_records_slot >= NULL_SLOT || SolariusCB.light_colors_slot >= NULL_SLOT)
        return 0u;

    uint count = SolariusCB.light_count;
    if ((SolariusCB.flags & SOLARIUS_FLAG_HAS_T12) != 0u && SolariusCB.t12_slot < NULL_SLOT)
    {
        SolariusBuf t12 = SolariusOpenBuf(SolariusCB.t12_slot, SolariusCB.t12_byte_base);
        count = t12.Load(SOLARIUS_IC_T12_LIGHT_COUNT_OFF);
    }
    return min(count, SOLARIUS_LIGHT_RECORDS_MAX);
}

void SolariusWriteEmptyCell(RWByteAddressBuffer gridBuf, uint byteBase)
{
    [unroll]
    for (uint w = 0u; w < SOLARIUS_LIGHTGRID_CELL_WORDS; ++w)
        gridBuf.Store(byteBase + w * 4u, 0u);
}

void SolariusWriteEmptyFallback(RWByteAddressBuffer gridBuf)
{
    [unroll]
    for (uint w = 0u; w < SOLARIUS_LIGHTGRID_FALLBACK_WORDS; ++w)
        gridBuf.Store(SOLARIUS_LIGHTGRID_FALLBACK_OFF + w * 4u, 0u);
}

void SolariusBuildGlobalFallback(
    RWByteAddressBuffer gridBuf,
    SolariusBuf lightRecords,
    SolariusBuf lightColors,
    uint lightCount)
{
    uint topIdx[SOLARIUS_LIGHTGRID_FALLBACK_MAX];
    float topW[SOLARIUS_LIGHTGRID_FALLBACK_MAX];
    [unroll]
    for (uint k = 0u; k < SOLARIUS_LIGHTGRID_FALLBACK_MAX; ++k)
    {
        topIdx[k] = 0xffffffffu;
        topW[k] = 0.0f;
    }

    uint kept = 0u;
    [loop]
    for (uint i = 0u; i < lightCount; ++i)
    {
        float score = SolariusLightGlobalScore(lightRecords, lightColors, i);
        if (score <= 0.0f)
            continue;

        kept = min(kept + 1u, SOLARIUS_LIGHTGRID_FALLBACK_MAX);
        float candW = score;
        uint candIdx = i;
        [unroll]
        for (uint k = 0u; k < SOLARIUS_LIGHTGRID_FALLBACK_MAX; ++k)
        {
            if (candW > topW[k] || (candW == topW[k] && candIdx < topIdx[k]))
            {
                float prevW = topW[k];
                uint prevIdx = topIdx[k];
                topW[k] = candW;
                topIdx[k] = candIdx;
                candW = prevW;
                candIdx = prevIdx;
            }
        }
    }

    gridBuf.Store(SOLARIUS_LIGHTGRID_FALLBACK_OFF, kept);
    [unroll]
    for (uint p = 0u; p < (SOLARIUS_LIGHTGRID_FALLBACK_MAX / 2u); ++p)
    {
        uint i0 = topIdx[p * 2u];
        uint i1 = topIdx[p * 2u + 1u];
        uint packed = ((p * 2u < kept ? i0 : 0u) & 0xffffu)
            | (((p * 2u + 1u < kept ? i1 : 0u) & 0xffffu) << 16u);
        gridBuf.Store(SOLARIUS_LIGHTGRID_FALLBACK_OFF + (1u + p) * 4u, packed);
    }
    [unroll]
    for (uint r = 9u; r < SOLARIUS_LIGHTGRID_FALLBACK_WORDS; ++r)
        gridBuf.Store(SOLARIUS_LIGHTGRID_FALLBACK_OFF + r * 4u, 0u);
}

[numthreads(4, 4, 4)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= SOLARIUS_LIGHTGRID_DIM_X ||
        dtid.y >= SOLARIUS_LIGHTGRID_DIM_Y ||
        dtid.z >= SOLARIUS_LIGHTGRID_DIM_Z)
        return;

    if (SolariusCB.lightgrid_slot >= NULL_SLOT)
        return;

    RWByteAddressBuffer gridBuf = ResourceDescriptorHeap[SolariusCB.lightgrid_slot];
    uint cellIdx = dtid.x
        + dtid.y * SOLARIUS_LIGHTGRID_DIM_X
        + dtid.z * (SOLARIUS_LIGHTGRID_DIM_X * SOLARIUS_LIGHTGRID_DIM_Y);
    uint cellByteBase = cellIdx * SOLARIUS_LIGHTGRID_CELL_BYTES;
    bool isOriginCell = (dtid.x == 0u && dtid.y == 0u && dtid.z == 0u);

    uint lightCount = SolariusLoadActiveLightCount();
    if (lightCount == 0u)
    {
        SolariusWriteEmptyCell(gridBuf, cellByteBase);
        if (isOriginCell)
            SolariusWriteEmptyFallback(gridBuf);
        return;
    }

    SolariusBuf lightRecords = SolariusOpenBuf(
        SolariusCB.light_records_slot, SolariusCB.light_records_byte_base);
    SolariusBuf lightColors = SolariusOpenBuf(
        SolariusCB.light_colors_slot, SolariusCB.light_colors_byte_base);

    float cellSize = SolariusCB.lightgrid_cell_size > 0.0f
        ? SolariusCB.lightgrid_cell_size
        : SOLARIUS_LIGHTGRID_CELL_SIZE_M;
    float3 halfExtent = float3(
        float(SOLARIUS_LIGHTGRID_DIM_X) * 0.5f,
        float(SOLARIUS_LIGHTGRID_DIM_Y) * 0.5f,
        float(SOLARIUS_LIGHTGRID_DIM_Z) * 0.5f) * cellSize;
    float3 cellMin = float3(dtid) * cellSize - halfExtent;
    float3 cellMax = cellMin + cellSize;

    uint topIdx[SOLARIUS_LIGHTGRID_MAX_PER_CELL];
    float topW[SOLARIUS_LIGHTGRID_MAX_PER_CELL];
    [unroll]
    for (uint k = 0u; k < SOLARIUS_LIGHTGRID_MAX_PER_CELL; ++k)
    {
        topIdx[k] = 0xffffffffu;
        topW[k] = 0.0f;
    }

    uint kept = 0u;
    [loop]
    for (uint i = 0u; i < lightCount; ++i)
    {
        float weight = SolariusLightCellWeight(lightRecords, lightColors, i, cellMin, cellMax);
        if (weight <= 0.0f)
            continue;

        kept = min(kept + 1u, SOLARIUS_LIGHTGRID_MAX_PER_CELL);
        float candW = weight;
        uint candIdx = i;
        [unroll]
        for (uint k = 0u; k < SOLARIUS_LIGHTGRID_MAX_PER_CELL; ++k)
        {
            if (candW > topW[k] || (candW == topW[k] && candIdx < topIdx[k]))
            {
                float prevW = topW[k];
                uint prevIdx = topIdx[k];
                topW[k] = candW;
                topIdx[k] = candIdx;
                candW = prevW;
                candIdx = prevIdx;
            }
        }
    }

    gridBuf.Store(cellByteBase, kept);
    [unroll]
    for (uint p = 0u; p < (SOLARIUS_LIGHTGRID_MAX_PER_CELL / 2u); ++p)
    {
        uint i0 = topIdx[p * 2u];
        uint i1 = topIdx[p * 2u + 1u];
        uint packed = ((p * 2u < kept ? i0 : 0u) & 0xffffu)
            | (((p * 2u + 1u < kept ? i1 : 0u) & 0xffffu) << 16u);
        gridBuf.Store(cellByteBase + (1u + p) * 4u, packed);
    }

    if (isOriginCell)
        SolariusBuildGlobalFallback(gridBuf, lightRecords, lightColors, lightCount);
}
