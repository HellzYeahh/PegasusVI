// CS_CalcRasterClassificationListCounts (eae3498e6553afa8) and CS_CalcRTClassificationListCounts
// (67353810417f6c19), compute: per group of 1024 of the screen's 16 x 16 tiles, how many tiles are in each of
// the 25 classes. The two programs are one console code but for the classes of a tile's word (the including
// file's `classes`); the addresses below are eae3498e6553afa8's, and 67353810417f6c19's are 0x10 lower from
// 0x28c on (its classes are 0x10 shorter).
//
// The tile, as in CS_WriteRasterClassificationResults (b8f3f7979d6bbc50.compute.hlsl, the same code to 0x134):
// gid = (s6 << 10) + v0 (0x24; s6 the group, plus the first group of this part, Other(260)); its x = gid % s10
// and y = gid / s10 (0x4c-0xbc, the console's division by the reciprocal; s8, s9, s10 = dwords 0-2 of table 1
// +0x60's constants, 0x34-0x40). A thread with 16 x < f17 and 16 y < f18 (floats at bytes 68, 72 of table 1
// +0x0, 0xc4, 0xd8-0xdc) and gid < s9 (0x104) reads its word, element 2 s9 + gid of table 0 +0x780's typed
// buffer (0x110-0x128), and is live: the others leave EXEC for good (0x134), and a console wave with no live
// lane ends (0x138).
//
// The counts (0x28c-0x1240): thread 0, if live, clears group-shared dwords 0-799 (0x28c-0xf28); a barrier
// (0xf38); per class c (25 of them, 0xfa0) the console wave's count of its live lanes in c goes to dword
// c * 32 + w (w = v0 >> 6; its first live lane writes it, 0xf4c-0xf8c); a barrier (0xfac); thread 0, if live,
// makes the counts of each class exclusive sums over the 16 waves and puts their total in dword 800 + c
// (0xfbc-0x1028); and thread 0 alone, if live, goes on (0x102c-0x1038) to store dwords 800-824 at bytes 4 c
// of element s6 of table 1 +0x40's buffer (stride 100; descriptor 0x1044, stores 0x106c-0x1238). The program
// writes memory there alone.
//
// What is stored is, per class, the number of the group's live threads whose mask has the class: the sums over
// the waves of the waves' counts, of dwords thread 0 cleared. Here each live thread adds one to its classes'
// totals (at most two classes a thread), between two barriers, and thread 0 stores the totals; the exclusive
// sums the console leaves in dwords c * 32 + w are read by nothing (the program ends).
//
// The interface is the translation's: user data b0 space0, 8 dwords (4: table 0, root parameter 0; 5: table 1,
// root parameter 1; 6: Other(260)); t252, t253 space1; views from the heap typed as the translation's handles
// (table 0 +0x780 RWBuffer<float4>, read .x; table 1 +0x0 a raw SRV; +0x40 a raw UAV, stored to at index x
// its stride 100; +0x60 a constant view read as raw bytes, README "Descriptors"). [numthreads(1024, 1, 1)] as
// the console's; no wave size: no operation here crosses lanes, so the host's waves may be of any size (the
// translation asks for waves of 64, which a host of 32-lane waves refuses: "host pipeline: refused", and the
// program's dispatches were dropped).
//
// What the translation had and this file does not:
// - the console's threads numbered by the host's waves (WaveReadLaneFirst of the thread index, the lanes
//   after it): the thread is SV_GroupIndex. Nothing here depends on which threads share a wave.
// - the counts per console wave (v_mbcnt, s_bcnt1, the first live lane's store, 0xf4c-0xf8c) and thread 0's
//   sums of them (0xfbc-0x1028): each live thread's own atomic add to the class's total.
// - thread 0's clears of dwords 0-799 (0x28c-0xf28): the 25 totals cleared, total t by thread t. On the
//   console the totals of a group whose thread 0 is not live are not made (and nothing is stored); here they
//   are made and not stored.
// - the barriers' order of all memory: each orders group-shared memory alone. Every buffer read comes before
//   the first barrier and the stores follow the last.
// - bounds: the read of a table's list, none; the shift's index into t253, min 2097151 alone; table 1 +0x0's
//   offsets, none: the console's are the literal 0x44 and 0x48 (0xc4).
// Bounds kept: a slot from a list, min 999999; the constant view's offset, min 2147483584; table 1 +0x40's
// offset, 100 s6 + 4 c (s6 not bounded in the listing), the wrap test and min 2147483584; the typed buffer's
// element, 2 s9 + gid, min 134217727.
// - the legacy multiply's test for a zero operand in the division (0x58): the plain product, as in
//   b8f3f7979d6bbc50.compute.hlsl.
//
// Not established:
// - Thread 0 can be not live while another thread is only through the x test (b8f3f7979d6bbc50.compute.hlsl,
//   "Not established"): the element is then left as it was, here as on the console.
// - The console's v_rcp_iflag_f32 (0x54) is an approximation; here, as in the translation, a division.
// - The typed buffer is read as the translation types it, RWBuffer<float4>, the word as the bits of x.
// - The stride of table 1 +0x40 (100) is the console descriptor's, as the layout's used-resource entry has it.

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };   // ud[1].x table 0 (dword 4), .y table 1 (dword 5), .z Other(260)

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint NULL_SLOT = 999999u;
static const uint HEAP_VIEW_SLOT = 606783u;
static const uint MAX_BYTE = 2147483584u;
static const uint MAX_ELEMENT = 134217727u;

// The group's tiles in each class (the console's group-shared dwords 800-824, 0x1020).
groupshared uint totals[25];

// The heap slot of the list entry for byte b of a table (its user-data dword's value).
uint list_word(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }
// The bytes the raw view at slot e begins before the title's view.
uint view_shift(uint e) { return view_shifts.Load(min(e, 2097151u) << 2u); }

// n / d and n % d as the console divides (0x4c-0xbc): the reciprocal of d scaled, one step, the quotient and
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

// The classes of a tile's word as a mask (the including file's: 0x13c-0x284 of its program); s8 is dword 0 of
// table 1 +0x60's constants.
uint classes(uint word, uint s8);

[numthreads(1024, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint t : SV_GroupIndex)
{
    uint4 u = ud[1u];
    uint table0 = u.x;
    uint table1 = u.y;
    uint group = group_id.x + u.z;              // s6
    uint gid = (group << 10u) + t;              // 0x24

    // 0x34-0x40: table 1 +0x60, constants: s8 = .x, s9 = .y (the count), s10 = .z (tiles in a row).
    uint ce = list_word(table1, 96u);
    bool ce_heap = (ce >> 31u) != 0u;
    ByteAddressBuffer cv = ResourceDescriptorHeap[min(ce_heap ? HEAP_VIEW_SLOT : ce, NULL_SLOT)];
    uint4 k = cv.Load4(min(ce_heap ? (ce << 4u) : 0u, MAX_BYTE));
    uint count = k.y;
    uint width = k.z;

    uint x, y;
    divide(gid, width, y, x);

    // 0x2c, 0xc4, 0xd8-0xdc: table 1 +0x0, the floats at bytes 68 and 72.
    uint se = list_word(table1, 0u);
    uint ss = view_shift(se);
    ByteAddressBuffer sv = ResourceDescriptorHeap[min(se, NULL_SLOT)];
    float edge_x = asfloat(sv.Load(68u + ss));
    float edge_y = asfloat(sv.Load(72u + ss));

    // 0xec-0x134: a thread inside both and below the count reads its word, element 2 s9 + gid of table 0
    // +0x780's typed buffer (descriptor 0x118); it alone is live.
    bool live = false;
    uint mask = 0u;
    if (edge_x > float(x << 4u) && edge_y > float(y << 4u) && gid < count)
    {
        RWBuffer<float4> words = ResourceDescriptorHeap[min(list_word(table0, 1920u), NULL_SLOT)];
        uint word = asuint(words[min((count << 1u) + gid, MAX_ELEMENT)].x);
        live = true;
        // 0x13c-0x284: its classes; those the counts go over are 0 to 24 (0xfa0).
        mask = classes(word, k.x) & 0x1FFFFFFu;
    }

    if (t < 25u)
        totals[t] = 0u;
    GroupMemoryBarrierWithGroupSync();          // 0xf38
    while (mask != 0u)
    {
        InterlockedAdd(totals[firstbitlow(mask)], 1u);
        mask &= mask - 1u;
    }
    GroupMemoryBarrierWithGroupSync();          // 0xfac

    // 0x102c-0x1238: thread 0, when it is live, stores the totals at bytes 4 c of element s6 of table 1
    // +0x40's buffer (stride 100).
    if (t == 0u && live)
    {
        uint be = list_word(table1, 64u);
        uint bs = view_shift(be);
        RWByteAddressBuffer bv = ResourceDescriptorHeap[min(be, NULL_SLOT)];
        uint first = group * 100u;
        [unroll]
        for (uint c = 0u; c < 25u; c += 1u)
        {
            uint off = first + (c << 2u);
            uint off_s = off + bs;
            bv.Store(min(off_s < bs ? off : off_s, MAX_BYTE), totals[c]);
        }
    }
}
