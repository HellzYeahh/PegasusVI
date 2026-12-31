// Cross-vendor, wave-agnostic SM 6.6 GFX10.3 2D texture detiler compute shader.
//
// Decodes AMD RDNA2 / GFX10.3 thin tiled 2D surfaces (SW_256B_S/D, SW_4KB_S/D,
// SW_64KB_S/D) from raw console bytes into D3D12 256-byte row-pitch linear
// footprints ready for CopyTextureRegion.
//
// Portability invariants:
// - Zero wave-size attributes or wave intrinsics (works on NVIDIA Wave32,
//   AMD Wave32/Wave64, and Intel Arc SIMD8/16/32).
// - Zero descriptor-heap indexing or 1M/2M view-heap assumptions (self-contained
//   root constants b0 + root SRV t0 + root UAV u0).
// - Sub-4-byte elements (1B and 2B) pack 4 or 2 consecutive X elements per
//   thread into one 32-bit aligned RWByteAddressBuffer.Store with zero races.

cbuffer DetileParams : register(b0) {
    uint src_base_offset;
    uint dst_base_offset;
    uint width_elems;
    uint height_elems;
    uint dst_row_pitch;
    uint tiles_x;
    uint tail_x;
    uint tail_y;
    uint bpe_log2;
    uint tile_log2;
    uint is_display;
    uint work_width;
};

ByteAddressBuffer srcTiled : register(t0);
RWByteAddressBuffer dstLinear : register(u0);

// Spreads 4-bit coordinate bits [3:0] into even bit positions [6, 4, 2, 0].
uint spread4(uint v) {
    v &= 0xFu;
    v = (v | (v << 2u)) & 0x33u;
    v = (v | (v << 1u)) & 0x55u;
    return v;
}

// Computes the intra-256-byte RB+ micro-tile byte offset for thin 2D layouts.
// Matches crates/pegasus-formats/src/texture.rs MICRO_LANE_MAP[0..=1].
uint micro_offset_256b(uint x, uint y, uint elem_log2, uint display_mode) {
    if (display_mode == 0u) {
        // Family 0: thin Standard (_S)
        if (elem_log2 == 4u) {
            // 16 B/elem (BC2/3/5/6H/7, RGBA32): [ELx4, cy0, cy1, cx0, cx1]
            return ((y & 3u) << 4u) | ((x & 3u) << 6u);
        } else if (elem_log2 == 3u) {
            // 8 B/elem (BC1/4, RGBA16): [ELx3, cx0, cy0, cy1, cx1, cx2]
            return ((x & 1u) << 3u) | ((y & 3u) << 4u) | (((x >> 1u) & 3u) << 6u);
        } else if (elem_log2 == 2u) {
            // 4 B/elem (RGBA8, R32): [ELx2, cx0, cx1, cy0, cy1, cy2, cx2]
            return ((x & 3u) << 2u) | ((y & 7u) << 4u) | (((x >> 2u) & 1u) << 7u);
        } else if (elem_log2 == 1u) {
            // 2 B/elem (R16, RG8): [EL, cx0, cx1, cx2, cy0, cy1, cy2, cx3]
            return ((x & 7u) << 1u) | ((y & 7u) << 4u) | (((x >> 3u) & 1u) << 7u);
        } else {
            // 1 B/elem (R8): [cx0, cx1, cx2, cx3, cy0, cy1, cy2, cy3]
            return (x & 15u) | ((y & 15u) << 4u);
        }
    } else {
        // Family 1: thin Display (_D)
        if (elem_log2 == 4u) {
            // 16 B/elem: [ELx4, cx0, cy0, cx1, cy1]
            return ((x & 1u) << 4u)
                 | ((y & 1u) << 5u)
                 | (((x >> 1u) & 1u) << 6u)
                 | (((y >> 1u) & 1u) << 7u);
        } else if (elem_log2 == 3u) {
            // 8 B/elem: [ELx3, cx0, cy0, cx1, cx2, cy1]
            return ((x & 1u) << 3u)
                 | ((y & 1u) << 4u)
                 | (((x >> 1u) & 3u) << 5u)
                 | (((y >> 1u) & 1u) << 7u);
        } else if (elem_log2 == 2u) {
            // 4 B/elem: [ELx2, cx0, cx1, cy0, cy1, cx2, cy2]
            return ((x & 3u) << 2u)
                 | ((y & 3u) << 4u)
                 | (((x >> 2u) & 1u) << 6u)
                 | (((y >> 2u) & 1u) << 7u);
        } else if (elem_log2 == 1u) {
            // 2 B/elem: [EL, cx0, cx1, cx2, cy0, cy1, cy2, cx3]
            return ((x & 7u) << 1u) | ((y & 7u) << 4u) | (((x >> 3u) & 1u) << 7u);
        } else {
            // 1 B/elem: [cx0, cx1, cx2, cy1, cy0, cy2, cx3, cy3]
            return (x & 7u)
                 | (((y >> 1u) & 1u) << 3u)
                 | ((y & 1u) << 4u)
                 | (((y >> 2u) & 1u) << 5u)
                 | (((x >> 3u) & 1u) << 6u)
                 | (((y >> 3u) & 1u) << 7u);
        }
    }
}

uint compute_tiled_offset(uint x, uint y) {
    uint gx = x + tail_x;
    uint gy = y + tail_y;

    uint micro_elems_log2 = 8u - bpe_log2;
    uint x_micro_bits = (micro_elems_log2 + 1u) >> 1u;
    uint y_micro_bits = micro_elems_log2 >> 1u;
    uint macro_pairs = (tile_log2 - 8u) >> 1u;
    uint x_shift = x_micro_bits + macro_pairs;
    uint y_shift = y_micro_bits + macro_pairs;

    uint tile_x = gx >> x_shift;
    uint tile_y = gy >> y_shift;
    uint tile_off = (tile_y * tiles_x + tile_x) << tile_log2;

    uint x_local = gx & ((1u << x_shift) - 1u);
    uint y_local = gy & ((1u << y_shift) - 1u);

    uint micro_off = micro_offset_256b(x_local, y_local, bpe_log2, is_display);
    uint mx = x_local >> x_micro_bits;
    uint my = y_local >> y_micro_bits;
    uint macro_off = (spread4(my) << 8u) | (spread4(mx) << 9u);

    return src_base_offset + tile_off + macro_off + micro_off;
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint wx = tid.x;
    uint y = tid.y;
    if (wx >= work_width || y >= height_elems) {
        return;
    }

    uint dst_row_base = dst_base_offset + y * dst_row_pitch;

    if (bpe_log2 == 4u) {
        uint src_off = compute_tiled_offset(wx, y);
        uint4 v = srcTiled.Load4(src_off);
        dstLinear.Store4(dst_row_base + (wx << 4u), v);
    } else if (bpe_log2 == 3u) {
        uint src_off = compute_tiled_offset(wx, y);
        uint2 v = srcTiled.Load2(src_off);
        dstLinear.Store2(dst_row_base + (wx << 3u), v);
    } else if (bpe_log2 == 2u) {
        uint src_off = compute_tiled_offset(wx, y);
        uint v = srcTiled.Load(src_off);
        dstLinear.Store(dst_row_base + (wx << 2u), v);
    } else if (bpe_log2 == 1u) {
        uint x0 = wx << 1u;
        uint packed = 0u;
        if ((x0 + 2u) <= width_elems && ((tail_x & 1u) == 0u) && ((src_base_offset & 3u) == 0u)) {
            uint src_off = compute_tiled_offset(x0, y);
            packed = srcTiled.Load(src_off);
        } else {
            uint off0 = compute_tiled_offset(x0, y);
            uint w0 = srcTiled.Load(off0 & ~3u);
            uint lo = (w0 >> ((off0 & 2u) * 8u)) & 0xFFFFu;
            uint hi = 0u;
            if ((x0 + 1u) < width_elems) {
                uint off1 = compute_tiled_offset(x0 + 1u, y);
                uint w1 = srcTiled.Load(off1 & ~3u);
                hi = (w1 >> ((off1 & 2u) * 8u)) & 0xFFFFu;
            }
            packed = lo | (hi << 16u);
        }
        dstLinear.Store(dst_row_base + (wx << 2u), packed);
    } else {
        uint x0 = wx << 2u;
        uint packed = 0u;
        if ((x0 + 4u) <= width_elems && ((tail_x & 3u) == 0u) && ((src_base_offset & 3u) == 0u)) {
            uint src_off = compute_tiled_offset(x0, y);
            packed = srcTiled.Load(src_off);
        } else {
            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                uint xk = x0 + k;
                if (xk < width_elems) {
                    uint offk = compute_tiled_offset(xk, y);
                    uint wk = srcTiled.Load(offk & ~3u);
                    uint byte_val = (wk >> ((offk & 3u) * 8u)) & 0xFFu;
                    packed |= (byte_val << (k * 8u));
                }
            }
        }
        dstLinear.Store(dst_row_base + (wx << 2u), packed);
    }
}
