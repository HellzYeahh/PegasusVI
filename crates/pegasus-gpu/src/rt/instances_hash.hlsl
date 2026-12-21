// Clean-room PegasusVI SM 6.6 open-addressed L2 hash-table TLAS instance patcher (Pass 11, Strike 11-3).
// Replaces 14-step binary search with O(1) L2-resident 32-byte slot lookup (title_addr -> host_addr + copy_offset).
// Compiled offline via Windows Kits dxc.exe (-T cs_6_6 -E main -O3 -Qstrip_debug -Qstrip_reflect).

#define GROUP_WIDTH 64
#define NO_COPY 0xFFFFFFFFu

cbuffer InstanceHashRewrite : register(b0) {
    uint instance_count;
    uint table_mask;
    uint descs_at;
    uint entry_count;
};

ByteAddressBuffer title_descs : register(t0);
// Power-of-2 open-addressed hash table, 32 bytes per slot (load factor <= 0.5):
//   bytes  0..15: uint4(key_lo, key_hi, host_lo, host_hi)   -- key == (0,0) denotes empty slot
//   bytes 16..31: uint4(copy_offset, 0, 0, 0)
ByteAddressBuffer hash_slots : register(t1);
RWByteAddressBuffer host_descs : register(u0);
RWByteAddressBuffer unknown_bottoms : register(u1);
RWByteAddressBuffer instance_copies : register(u2);

uint hash_u64(uint2 k) {
    uint h = k.x ^ (k.y * 0x9E3779B9u);
    h ^= h >> 16u;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13u;
    h *= 0xC2B2AE35u;
    h ^= h >> 16u;
    return h;
}

// Wave-size-agnostic (no wave intrinsics) so AMD RDNA 2/3/4 runs native Wave64
// and NVIDIA runs native Wave32 without driver WaveSize(32) rejection or overhead.
[numthreads(GROUP_WIDTH, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    uint instance = thread.x;
    if (instance >= instance_count) {
        return;
    }
    uint from = descs_at + instance * 64u;
    uint to = instance * 64u;

    // Pass 3x4 affine transform through verbatim.
    [unroll]
    for (uint part = 0u; part < 48u; part += 16u) {
        host_descs.Store4(to + part, title_descs.Load4(from + part));
    }

    uint4 tail = title_descs.Load4(from + 48u);
    // Strip console-only flags above D3D12's 4 instance flag bits.
    tail.y &= 0x0FFFFFFFu;

    uint copy_offset = NO_COPY;
    uint2 bottom = tail.zw;
    if (any(bottom != 0u)) {
        bool known = false;
        if (entry_count != 0u) {
            uint slot = hash_u64(bottom) & table_mask;
            uint max_probes = table_mask + 1u;
            [loop]
            for (uint step = 0u; step < max_probes; ++step) {
                uint base = slot * 32u;
                uint4 kv = hash_slots.Load4(base);
                if (all(kv.xy == bottom)) {
                    tail.zw = kv.zw;
                    copy_offset = hash_slots.Load(base + 16u);
                    known = true;
                    break;
                }
                if (all(kv.xy == 0u)) {
                    break;
                }
                slot = (slot + 1u) & table_mask;
            }
        }
        if (!known) {
            tail.x &= 0x00FFFFFFu;
            tail.zw = uint2(0u, 0u);
            uint earlier;
            unknown_bottoms.InterlockedAdd(0u, 1u, earlier);
        }
    }

    host_descs.Store4(to + 48u, tail);
    instance_copies.Store(instance * 4u, copy_offset);
}
