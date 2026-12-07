// The classes of a tile's word in the ray-traced shadow lists: CS_CalcRTClassificationListCounts
// (67353810417f6c19, 0x13c-0x274) and CS_WriteRTClassificationResults (4e9b58cc637d9272, 0x138-0x270; the
// same instructions 4 lower). Addresses are 67353810417f6c19's. s8 is dword 0 of table 1 +0x60's constants.
//
// None unless bit 0 of the word is set (0x150). The first:
//   bit1 == 0, bit15 == 0: bit11 ? (bit10 ? 15 : 10) : (bit10 ? 6 : 1)        (0x190-0x1b0)
//   bit1 == 0, bit15 == 1: bit11 ? 16 + bit10 : 7 + bit10                    (0x1b4-0x1cc)
//   bit1 == 1:             bit11 ? (bit10 ? 13 : 9) : (bit10 ? 4 : 0)        (0x1d0-0x1e0)
// and always a second, 22 + n (0x1e4-0x248): n = L, bits 22-23 of s8, or max(L - 1, 0) when bit 6 of the word
// and bit 18 of s8 are set; then, when bit 7 of s8 is set, n = min(2, bit5 + bit4 + n) (signed, 0x244).
// The second is 22 to 25: the lists are of classes 0 to 24 (the programs' loops stop at 25), and a class of
// 25 (L = 3 without bit 7 of s8) is in none, here as on the console.
uint rt_tile_classes(uint word, uint s8)
{
    uint mask = 0u;
    if ((word & 1u) != 0u)                      // 0x150
    {
        uint b10 = (word >> 10u) & 1u;          // 0x15c
        bool b11 = ((word >> 11u) & 1u) != 0u;  // 0x158, 0x16c, 0x170
        uint c0;
        if ((word & 2u) == 0u)                  // 0x164, 0x174
        {
            if ((word & 0x8000u) == 0u)         // 0x17c, 0x188
                c0 = b11 ? (b10 != 0u ? 15u : 10u) : (b10 != 0u ? 6u : 1u);               // 0x19c, 0x1a8
            else
                c0 = b11 ? (16u | b10) : (7u + b10);                                      // 0x1b8-0x1c8
        }
        else
            c0 = b11 ? (b10 != 0u ? 13u : 9u) : (b10 != 0u ? 4u : 0u);                    // 0x1d4-0x1dc
        int levels = int((s8 >> 22u) & 3u);     // 0x1f0
        bool lower = ((word >> 6u) & 1u) != 0u && ((s8 >> 18u) & 1u) != 0u;               // 0x1e4-0x208
        int n = lower ? max(levels - 1, 0) : levels;                                      // 0x20c-0x224
        if (((s8 >> 7u) & 1u) != 0u)            // 0x218-0x228
            n = min(2, int((word >> 5u) & 1u) + int((word >> 4u) & 1u) + n);              // 0x22c-0x244
#ifdef FULL_RT
        // The build for Full RT (the folder's full-rt/, `pegasus_gpu::fullrt`): the lists 22, 23 and 24 are
        // the sun's shadow trace at one ray in two, four and eight pixels (the frame dispatches
        // CS_RTShadowTrace32TemporalHQ_OneOver2RPP_Tiled, _OneOver4RPP_Tiled and _OneOver8RPP_Tiled from
        // three arguments in a row); a tile in one of them takes the first, whatever the title's cost
        // balance (bits 4 and 5 of the word) and level asked for. A tile in none (25) stays in none.
        if (n < 3)
            n = 0;
#endif
        uint c1 = uint(22 + n);                 // 0x248
        mask = (1u << c0) | (1u << c1);         // 0x250-0x274
    }
    return mask;
}
