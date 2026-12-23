// 02384a60fda6f2d0, compute: CS_DefragHeap_ComputeRelocations (Xbox Series 1.0.2.1, clean-room HLSL 6.6).
// Replaces serial/Wave64-readlane relocation scan & emulated-exec CAS loop with portable Wave32/Wave64
// dual-wave scanning (tid 0 forward free scan || tid 64 backward alloc scan), wave-compacted relocation
// append, hoisted descriptors, and 3 top-level barriers (down from 5).
// Dual-heap (1M NVIDIA / 2M AMD RADV) via view_heap_layout.hlsli; zero [WaveSize] lock.
//
// Interface matches the translator's interface for 02384a60fda6f2d0:
// - b0 space0 (8 dwords): ud[1].y = table 1 byte offset (slot 1)
// - t252 space1: table view slot list; t253 space1: per-slot raw-view byte shift
// - Table 1 views: +0x00 heap RWByteAddressBuffer (lb 6, stride 1), +0x20 indirect-args
//   RWByteAddressBuffer (lb 9, stride 12), +0x40 reloc-list RWByteAddressBuffer (lb 8, stride 8),
//   +0x60 params CBV (lb 5).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint MAX_BYTE = 2147483584u;
static const uint MAX_LIST_ENTRIES = 1024u;
static const uint MAGIC_FOOT = 0xf0070000u;
static const uint MAGIC_ALLOC = 0x010ca7e0u;

groupshared uint g_alloc_count;
groupshared uint g_free_count;
groupshared uint g_reloc_count;
groupshared uint g_alloc_tags[MAX_LIST_ENTRIES];
groupshared uint g_alloc_hdrs[MAX_LIST_ENTRIES];
groupshared uint g_free_tags[MAX_LIST_ENTRIES];
groupshared uint g_free_ftrs[MAX_LIST_ENTRIES];

uint list_word(uint table_base, uint byte_off)
{
    return table_lists.Load(((table_base + byte_off) >> 5u) << 2u);
}

uint view_shift(uint e)
{
    return view_shifts.Load(min(e, NULL_SLOT) << 2u);
}

uint raw_off(uint sh, uint off)
{
    uint x = off + sh;
    return min(select(x < sh, off, x), MAX_BYTE);
}

ByteAddressBuffer heap_bab(uint i)
{
    ByteAddressBuffer r = ResourceDescriptorHeap[i];
    return r;
}

RWByteAddressBuffer heap_rwbab(uint i)
{
    RWByteAddressBuffer r = ResourceDescriptorHeap[i];
    return r;
}

[numthreads(128, 1, 1)]
void main(uint gi : SV_GroupIndex)
{
    const uint table1 = ud[1].y;

    // Hoist all 4 table-1 descriptors once per thread.
    const uint e_heap = list_word(table1, 0x00u);
    const uint sh_heap = view_shift(e_heap);
    const RWByteAddressBuffer heap_buf = heap_rwbab(min(e_heap, NULL_SLOT));

    const uint e_cb = list_word(table1, 0x60u);
    const bool cb_placed = (e_cb >> 31u) != 0u;
    const uint cb_base = cb_placed ? (e_cb << 4u) : 0u;
    const ByteAddressBuffer cb = heap_bab(min(cb_placed ? HEAP_VIEW_SLOT : e_cb, NULL_SLOT));

    // Read uniform defrag parameters directly (cb[0x0c..0x20]).
    const uint unit_shift = cb.Load(min(cb_base + 0x0cu, MAX_BYTE));
    const uint4 cb_10 = cb.Load4(min(cb_base + 0x10u, MAX_BYTE));
    const uint pad_units = cb_10.x;
    const uint tag_size = cb_10.y;
    const uint heap_start = cb_10.z;
    const uint heap_end = cb_10.w;
    const uint list_cap = min(cb.Load(min(cb_base + 0x20u, MAX_BYTE)), MAX_LIST_ENTRIES);

    // Phase 1: Parallel forward free-block scan (tid 0, Wave 0) and backward allocated-block
    // scan (tid 64, Wave 2 on Wave32 / Wave 1 on Wave64). Stopping once `count == list_cap`
    // matches console's clamped list contents exactly while avoiding wasted trailing loads.
    if (gi == 0u) {
        g_reloc_count = 0u;
        uint count = 0u;
        if (heap_start != 0xffffffffu && list_cap != 0u) {
            uint addr = heap_start;
            while (addr <= heap_end) {
                const uint tag = heap_buf.Load(raw_off(sh_heap, addr));
                const uint ftr = addr + tag_size + ((tag & 0x00ffffffu) << unit_shift);
                if (int(tag) >= 0 && (tag & 0x00fffffeu) > 1u) {
                    g_free_tags[count] = tag;
                    g_free_ftrs[count] = ftr;
                    count += 1u;
                    if (count >= list_cap) {
                        break;
                    }
                }
                const uint next_addr = ftr + tag_size;
                if (next_addr > heap_end) {
                    break;
                }
                addr = next_addr;
            }
        }
        g_free_count = count;
    } else if (gi == 64u) {
        uint count = 0u;
        if (heap_end != 0xffffffffu && list_cap != 0u) {
            uint addr = heap_end;
            while (int(addr) >= int(heap_start)) {
                const uint tag = heap_buf.Load(raw_off(sh_heap, addr));
                const uint hdr = addr - tag_size - ((tag & 0x00ffffffu) << unit_shift);
                if (int(tag) < 0) {
                    g_alloc_tags[count] = tag;
                    g_alloc_hdrs[count] = hdr;
                    count += 1u;
                    if (count >= list_cap) {
                        break;
                    }
                }
                const uint next_addr = hdr - tag_size;
                if (int(next_addr) < int(heap_start)) {
                    break;
                }
                addr = next_addr;
            }
        }
        g_alloc_count = count;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint alloc_n = g_alloc_count;
    const uint free_n = g_free_count;

    // Phase 2: Parallel first-fit relocation matching across all 128 threads.
    if (gi < alloc_n) {
        const uint e_reloc = list_word(table1, 0x40u);
        const uint sh_reloc = view_shift(e_reloc);
        const RWByteAddressBuffer reloc_buf = heap_rwbab(min(e_reloc, NULL_SLOT));
        const uint two_tags = tag_size << 1u;

        for (uint i = gi; i < alloc_n; i += 128u) {
            const uint alloc_hdr = g_alloc_hdrs[i];
            const uint src_addr = alloc_hdr + tag_size;
            uint dst_addr = src_addr;

            if (free_n != 0u) {
                const uint alloc_units = g_alloc_tags[i] & 0x00ffffffu;
                const uint needed_units = alloc_units + pad_units;

                for (uint j = 0u; j < free_n; ++j) {
                    const uint free_ftr = g_free_ftrs[j];
                    if (free_ftr >= alloc_hdr) {
                        dst_addr = src_addr;
                        break;
                    }

                    uint cur = g_free_tags[j];
                    bool claimed = false;
                    uint placed_units = alloc_units;
                    uint dst_ftr = free_ftr;
                    uint dst_gen = 0u;

                    while (true) {
                        const uint avail = ((cur & 0x80000000u) == 0u) ? (cur & 0x00ffffffu) : 0u;
                        if (avail < needed_units) {
                            break;
                        }
                        const uint rem = avail - needed_units;
                        const bool consume_all = (rem < 3u);
                        const uint new_units = consume_all ? avail : rem;
                        const uint next_gen = ((cur & 0x7f000000u) + 0x01000000u) & 0x7f000000u;
                        const uint new_tag = (consume_all ? 0x80000000u : 0u) | next_gen | new_units;

                        uint prev = 0u;
                        InterlockedCompareExchange(g_free_tags[j], cur, new_tag, prev);
                        if (prev == cur) {
                            claimed = true;
                            placed_units = consume_all ? avail : alloc_units;
                            dst_ftr = consume_all
                                ? free_ftr
                                : (free_ftr - (new_units << unit_shift) - two_tags);
                            dst_gen = next_gen;
                            break;
                        }
                        cur = prev;
                    }

                    if (claimed) {
                        const uint dst_tag = 0x80000000u | dst_gen | (placed_units & 0x00ffffffu);
                        const uint dst_payload = dst_ftr - (placed_units << unit_shift);
                        const uint dst_hdr = dst_payload - tag_size;
                        heap_buf.Store2(raw_off(sh_heap, dst_ftr), uint2(dst_tag, MAGIC_FOOT));
                        heap_buf.Store2(raw_off(sh_heap, dst_hdr), uint2(dst_tag, MAGIC_ALLOC));
                        dst_addr = dst_payload;
                        if (dst_addr != 0xffffffffu) {
                            break;
                        }
                    }
                    dst_addr = src_addr;
                }
            }

            if (dst_addr != src_addr) {
                const uint lane_off = WavePrefixCountBits(true);
                const uint wave_cnt = WaveActiveCountBits(true);
                uint wave_base = 0u;
                if (WaveIsFirstLane()) {
                    InterlockedAdd(g_reloc_count, wave_cnt, wave_base);
                }
                const uint slot = WaveReadLaneFirst(wave_base) + lane_off;
                reloc_buf.Store2(raw_off(sh_reloc, slot * 8u), uint2(src_addr, dst_addr));
            }
        }
    }

    AllMemoryBarrierWithGroupSync();

    // Phase 3: Commit updated free-block footers and preserve allocated-block headers in heap.
    for (uint j = gi; j < free_n; j += 128u) {
        heap_buf.Store(raw_off(sh_heap, g_free_ftrs[j]), g_free_tags[j]);
    }
    for (uint i = gi; i < alloc_n; i += 128u) {
        heap_buf.Store(raw_off(sh_heap, g_alloc_hdrs[i]), g_alloc_tags[i]);
    }

    AllMemoryBarrierWithGroupSync();

    // Phase 4: Synchronize each free block's header tag with its committed footer tag.
    for (uint j = gi; j < free_n; j += 128u) {
        const uint ftr = g_free_ftrs[j];
        const uint tag = heap_buf.Load(raw_off(sh_heap, ftr));
        const uint hdr = ftr - tag_size - ((tag & 0x00ffffffu) << unit_shift);
        heap_buf.Store(raw_off(sh_heap, hdr), tag);
    }

    // Epilogue: Write indirect dispatch arguments (reloc_count, 1, 1).
    if (gi == 0u) {
        const uint e_ind = list_word(table1, 0x20u);
        const uint sh_ind = view_shift(e_ind);
        const RWByteAddressBuffer ind_buf = heap_rwbab(min(e_ind, NULL_SLOT));
        ind_buf.Store3(raw_off(sh_ind, 0u), uint3(g_reloc_count, 1u, 1u));
    }
}
