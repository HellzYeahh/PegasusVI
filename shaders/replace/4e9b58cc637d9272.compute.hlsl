// 4e9b58cc637d9272, compute: CS_WriteRTClassificationResults. Sorts the screen's 16 x 16 tiles into the lists
// of their classes for the ray-traced shadows: one thread a tile, 1024 a group (16 console waves of 64).
//
// Its console code is CS_WriteRasterClassificationResults's (b8f3f7979d6bbc50.compute.hlsl) but for the classes
// of a tile's word: the same instructions to 0x134, the classes at 0x138-0x270 (rt_tile_classes.hlsli; there
// 0x138-0x280), and from 0x278 on the same instructions 0x10 lower (compared listing against listing, the
// registers renamed: no difference). This file is that one with those classes, and that file's reading of the
// program, of what the translation had and of what is not established holds here word for word; the addresses
// below are this program's.
//
// The tile: gid = (s6 << 10) + v0 (0x24; s6 the group, plus the first group of this part, Other(260)); its
// x = gid % s10 and y = gid / s10 (0x50-0xc4; s8, s9, s10 = dwords 0-2 of table 1 +0x60's constants). A thread
// with 16 x < f17 and 16 y < f18 (floats at bytes 68, 72 of table 1 +0x0) and gid < s9 reads its word, element
// 2 s9 + gid of table 0 +0x780's typed buffer, and is live.
//
// The lists (0x27c-0x10fc): thread 0, if live, clears group-shared dwords 0-799; a barrier (0xf24); per class
// c the console wave's count of its live lanes in c goes to dword c * 32 + w and each lane keeps the count of
// those below it; a barrier (0xfac); thread 0, if live, makes the counts exclusive sums over the 16 waves and
// puts the group's first element of class c, the dword at element s6, byte 4 c of table 1 +0x40 (written by
// CS_CalcRTClassificationListCounts, 67353810417f6c19, and summed by the program between them), into dword
// 800 + c; a barrier (0x104c); then each live thread, per class c of its mask, stores
// (y << 8) | x | (word << 16) in the four components of table 0 +0x780's typed buffer at element (dword c of
// table 1 +0x20) + dword 800 + c + dword c * 32 + w + its count below.
//
// The interface is the translation's: user data b0 space0, 8 dwords (4: table 0, root parameter 0; 5: table 1,
// root parameter 1; 6: Other(260)); t252, t253 space1; views from the heap typed as the translation's handles
// (table 0 +0x780 RWBuffer<float4>; table 1 +0x0 a raw SRV; +0x20 and +0x40 raw UAVs, read only, strides 8
// and 100; +0x60 a constant view read as raw bytes). [numthreads(1024, 1, 1)] as the console's and
// [WaveSize(32)]: the code takes host waves of 32 (the translation asks for waves of 64, which a host of
// 32-lane waves refuses: "host pipeline: refused", and the program's dispatches were dropped).

#include "rt_tile_classes.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };   // ud[1].x table 0 (dword 4), .y table 1 (dword 5), .z Other(260)

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint NULL_SLOT = 999999u;
static const uint HEAP_VIEW_SLOT = 606783u;
static const uint MAX_BYTE = 2147483584u;
static const uint MAX_ELEMENT = 134217727u;

// The console's group-shared dwords: 0..799 the counts, dword c * 32 + w for class c and console wave w, then
// their exclusive sums over the waves; 800..824 the group's first element per class. 928: the count of the
// group's host waves, for the numbering of the threads.
groupshared uint lds[929];
// Per host wave h (0..31): dwords h * 26 + c its count of lanes in class c, h * 26 + 25 whether it has a live
// lane; written before the barrier 0xf24, read after it by the other host wave of the console wave.
groupshared uint xch[32 * 26];

// The heap slot of the list entry for byte b of a table (its user-data dword's value).
uint list_word(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }
// The bytes the raw view at slot e begins before the title's view.
uint view_shift(uint e) { return view_shifts.Load(min(e, 2097151u) << 2u); }

// n / d and n % d as the console divides (0x50-0xc4): the reciprocal of d scaled, one step, the quotient and
// two corrections.
void divide(uint n, uint d, out uint q, out uint r)
{
    precise float rd = 1.0f / float(d);
    precise float rds = 4294966784.0f * rd;
    uint e = uint(rds);
    q = uint((uint64_t(n) * uint64_t(e + uint((uint64_t(e) * uint64_t((0u - d) * e)) >> 32ull))) >> 32ull);
    r = n - q * d;
    if (d <= r) { r -= d; q += 1u; }
    if (d <= r) { r -= d; q += 1u; }
}

[numthreads(1024, 1, 1)]
[WaveSize(32)]
void main(uint3 group_id : SV_GroupID)
{
    uint4 u = ud[1u];
    uint table0 = u.x;
    uint table1 = u.y;
    uint group = group_id.x + u.z;              // s6

    // The numbering of the console's threads: host wave by host wave, in the order they come.
    lds[928u] = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint first;
    InterlockedAdd(lds[928u], (WaveGetLaneIndex() == 0u) ? 32u : 0u, first);
    uint t = (WaveReadLaneFirst(first) + WaveGetLaneIndex()) % 1024u;   // v0
    uint lane = WaveGetLaneIndex();
    uint host_wave = t >> 5u;                   // 0..31
    uint w = t >> 6u;                           // the console wave, 0..15
    bool upper = (host_wave & 1u) != 0u;        // the console wave's lanes 32..63

    uint gid = (group << 10u) + t;              // 0x24

    // 0x2c-0x44: table 1 +0x60, constants: s8 = .x, s9 = .y (the count), s10 = .z (tiles in a row).
    uint ce = list_word(table1, 96u);
    bool ce_heap = (ce >> 31u) != 0u;
    ByteAddressBuffer cv = ResourceDescriptorHeap[min(ce_heap ? HEAP_VIEW_SLOT : ce, NULL_SLOT)];
    uint4 k = cv.Load4(min(ce_heap ? (ce << 4u) : 0u, MAX_BYTE));
    uint count = k.y;
    uint width = k.z;
    // 0x38: table 0 +0x780, the typed buffer read at 0x124 and written at 0x10e4.
    RWBuffer<float4> words = ResourceDescriptorHeap[min(list_word(table0, 1920u), NULL_SLOT)];

    uint x, y;
    divide(gid, width, y, x);                   // v1 = x, v2 = y

    // 0x80, 0xa4, 0xdc-0xf8: table 1 +0x0, the floats at bytes 68 and 72.
    uint se = list_word(table1, 0u);
    uint ss = view_shift(se);
    ByteAddressBuffer sv = ResourceDescriptorHeap[min(se, NULL_SLOT)];
    float edge_x = asfloat(sv.Load(68u + ss));
    float edge_y = asfloat(sv.Load(72u + ss));
    bool in_x = edge_x > float(x << 4u);
    bool in_y = edge_y > float(y << 4u);

    // 0xfc-0x130: a thread inside both and below the count reads its word, element 2 s9 + gid of table 0
    // +0x780's typed buffer; it alone is live after 0x130.
    bool live = false;
    uint word = 0u;
    if (in_x && in_y && gid < count)
    {
        word = asuint(words[min((count << 1u) + gid, MAX_ELEMENT)].x);
        live = true;
    }

    // Thread 0's test (0xfc-0x130 for gid = s6 << 10), which every thread makes for itself: thread 0 alone
    // clears the counts (0x27c-0xf1c) and makes their sums (0xfb0-0x1040), and only when it is live.
    uint x0, y0;
    divide(group << 10u, width, y0, x0);
    bool live0 = edge_x > float(x0 << 4u) && edge_y > float(y0 << 4u) && (group << 10u) < count;

    // 0x138-0x270: its classes, two, as a mask; the lists are of classes 0 to 24 (0xfa0, 0x10f8).
    uint mask = live ? (rt_tile_classes(word, k.x) & 0x1FFFFFFu) : 0u;

    // 0xf2c-0xfa4, the counts: per class, each host wave's count of its live lanes in the class and, per
    // lane, of those below it; the console's are over its wave of 64, the two host waves of it together.
    uint below[25];
    uint live_lanes = WaveActiveBallot(live).x;
    [unroll]
    for (uint c = 0u; c < 25u; c += 1u)         // 0xfa0
    {
        bool in_c = live && (mask & (1u << c)) != 0u;
        below[c] = WavePrefixCountBits(in_c);
        uint n = WaveActiveCountBits(in_c);
        if (lane == 0u)
            xch[host_wave * 26u + c] = n;
    }
    if (lane == 0u)
        xch[host_wave * 26u + 25u] = (live_lanes != 0u) ? 1u : 0u;

    // 0x27c-0xf1c: the counts cleared, dwords 0 to 799, when thread 0 is live.
    if (live0 && t < 800u)
        lds[t] = 0u;
    GroupMemoryBarrierWithGroupSync();          // 0xf24

    // 0xf5c-0xf8c: the first live lane of the console wave writes its count per class.
    uint lower_wave = (host_wave & ~1u) * 26u;
    uint upper_wave = lower_wave + 26u;
    bool writer = live && lane == firstbitlow(live_lanes) && (!upper || xch[lower_wave + 25u] == 0u);
    if (writer)
    {
        [unroll]
        for (uint c = 0u; c < 25u; c += 1u)
            lds[(w + (c << 5u))] = xch[lower_wave + c] + xch[upper_wave + c];
    }
    GroupMemoryBarrierWithGroupSync();          // 0xfac

    // 0xfb0-0x1040, when thread 0 is live, class c by thread c: the counts made exclusive sums over the 16
    // waves (0xfec), and the group's first element, the dword at element s6, byte 4 c of table 1 +0x40 (its
    // stride 100; descriptor 0xfb8, load 0x1028).
    if (live0 && t < 25u)
    {
        uint c = t;
        uint sum = 0u;
        [unroll]
        for (uint v = 0u; v < 16u; v += 1u)
        {
            uint at = v + (c << 5u);
            uint n = lds[at];
            lds[at] = sum;
            sum += n;
        }
        uint be = list_word(table1, 64u);
        uint bs = view_shift(be);
        RWByteAddressBuffer bv = ResourceDescriptorHeap[min(be, NULL_SLOT)];
        uint off = group * 100u + (c << 2u);
        uint off_s = off + bs;
        lds[800u + c] = bv.Load(min(off_s < bs ? off : off_s, MAX_BYTE));
    }
    GroupMemoryBarrierWithGroupSync();          // 0x104c

    // 0x1050-0x10fc: per class of the thread, its element: the class's first, dword 2 c of table 1 +0x20
    // (stride 8; descriptor 0x1050, load 0x10a8), plus the group's, the wave's and the lane's; there the word
    // (y << 8) | x | (word << 16), in the four components of table 0 +0x780's typed buffer.
    if (live)
    {
        uint fe = list_word(table1, 32u);
        uint fs = view_shift(fe);
        RWByteAddressBuffer fv = ResourceDescriptorHeap[min(fe, NULL_SLOT)];
        uint value = (y << 8u) | x | (word << 16u);
        [unroll]
        for (uint c = 0u; c < 25u; c += 1u)     // 0x10f8
        {
            if ((mask & (1u << c)) != 0u)
            {
                uint first_c = fv.Load((c << 3u) + fs);
                uint in_wave = below[c] + (upper ? xch[lower_wave + c] : 0u);
                uint at = first_c + lds[800u + c] + lds[w + (c << 5u)] + in_wave;
                words[min(at, MAX_ELEMENT)] = asfloat(uint4(value, value, value, value));
            }
        }
    }
}
