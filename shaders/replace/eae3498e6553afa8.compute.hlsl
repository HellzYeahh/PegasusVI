// eae3498e6553afa8, compute: CS_CalcRasterClassificationListCounts_71bbdf9d_Wrapped. Counts, per group of 1024
// of the screen's 16 x 16 tiles, the tiles in each class of the raster shadow lists: one thread a tile. The
// program and what this file keeps and leaves of it: classification_list_counts.hlsli.
//
// Its classes (0x13c-0x284), none unless bit 0 of the word is set: with A = !bit9 && (bit4 || bit 8 of s8),
//   bit1 == 0: bit11 ? (bit10 ? 15 : A ? 12 : 10) : (bit10 ? 6 : A ? 3 : 1)
//   bit1 == 1: bit11 ? (A ? (bit10 ? 14 : 11) : (bit10 ? 13 : 9)) : (A ? (bit10 ? 5 : 2) : (bit10 ? 4 : 0))
// and a second one, 18 + bit6 + (bit13 ? 2 : 0), when bit2 or bit13 is set: the classes of
// CS_WriteRasterClassificationResults (b8f3f7979d6bbc50.compute.hlsl), instruction for instruction.

uint classes(uint word, uint s8)
{
    uint mask = 0u;
    if ((word & 1u) != 0u)                      // 0x150
    {
        bool b10 = ((word >> 10u) & 1u) != 0u;
        bool b11 = ((word >> 11u) & 1u) != 0u;
        bool b13 = ((word >> 13u) & 1u) != 0u;
        bool a = (word & 0x200u) == 0u && ((word & 16u) | ((s8 >> 8u) & 1u)) != 0u;      // 0x158, 0x16c, 0x1c8
        uint c0;
        if ((word & 2u) == 0u)                  // 0x1d0
        {
            if (b11) c0 = b10 ? 15u : (a ? 12u : 10u);                                    // 0x1dc, 0x1e4
            else c0 = b10 ? 6u : (a ? 3u : 1u);                                           // 0x1f0, 0x1f8
        }
        else
        {
            if (b11) c0 = a ? (b10 ? 14u : 11u) : (b10 ? 13u : 9u);                       // 0x20c-0x220
            else c0 = a ? (b10 ? 5u : 2u) : (b10 ? 4u : 0u);                              // 0x22c, 0x234
        }
        mask = 1u << c0;                        // 0x260, 0x274
        if ((word & 0x2004u) != 0u)             // 0x194, 0x1b4, 0x244
        {
            uint c1 = (((word >> 6u) & 1u) | 18u) + (b13 ? 2u : 0u);                      // 0x248-0x258
            mask |= 1u << c1;                   // 0x27c, 0x284
        }
    }
    return mask;
}

#include "classification_list_counts.hlsli"
