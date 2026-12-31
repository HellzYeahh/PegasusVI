//! Pass 42 — Clean-room multi-CPU vectorized (AVX-512 / AVX2+FMA / scalar)
//! software occlusion rasterizer kernels for retail `game_scarlett_master.exe`.
//!
//! Independently reverse-engineered directly from retail `.text` (build BLAKE3
//! `b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93`). Every
//! target below is a verified zero-call leaf kernel with a single retail caller,
//! standard Win64 ABI, and exact byte-verified prologue:
//! - `+0x0528_36E0` (`occl_rasterize_small_tris`): 4x4-quad (8x8 px) small-tri
//!   rasterizer (replaces 14-spill AVX2 with zero-spill 512-bit masked ops).
//! - `+0x0528_4D30` (`occl_downsample_tile_depth`): 64x48 -> 32x24 HiZ tile
//!   downsampler + active bounding box (upgrades 4-wide SSE to 16-wide AVX-512
//!   or 8-wide AVX2).
//! - `+0x0528_36A0` (`occl_clear_tile_depth`): 12 KiB (`0x3000` B) tile depth
//!   clear broadcast (512-bit / 256-bit unrolled stores).
//! - `+0x04DE_A210` (`occl_transform_verts_clip`): 4x4 column-major clip-space
//!   vertex batch transform (upgrades 1-vert SSE to 4-vert AVX-512 / 2-vert AVX2).
//! - `+0x04DE_A0F0` (`occl_transform_verts_project`): 4x4 perspective-projected
//!   vertex batch transform with `z_scale` at `ctx+0x6C` (4-vert AVX-512 / 2-vert AVX2).
//!
//! Kill-switches:
//! - `PEGASUS_OCCLUSION_SIMD=0` (or `off`/`false`/`no`) disables this module.
//! - `PEGASUS_RAGE_HOOKS=0` disables all Pass 4 / Pass 42 RAGE SIMD hooks.

use std::sync::OnceLock;

use crate::title_mem::TitleImage;

const RETAIL_TITLE_HASH: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Runtime CPU SIMD tier detected once via `is_x86_feature_detected!`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CpuTier {
    Avx512,
    Avx2,
    Scalar,
}

#[inline]
pub(crate) fn detect_cpu_tier() -> CpuTier {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma")
        {
            return CpuTier::Avx512;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return CpuTier::Avx2;
        }
    }
    CpuTier::Scalar
}

fn parse_enabled_env(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_none_or(|val| {
        val != "0"
            && !val.eq_ignore_ascii_case("off")
            && !val.eq_ignore_ascii_case("false")
            && !val.eq_ignore_ascii_case("no")
    })
}

/// Kill-switch for Pass 42 software occlusion SIMD replacements. Defaults to
/// enabled; set `PEGASUS_OCCLUSION_SIMD=0` (or `off`) to keep stock title code.
#[inline]
pub fn occlusion_simd_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_OCCLUSION_SIMD");
        let active = parse_enabled_env(raw.as_deref().and_then(|v| v.to_str()));
        tracing::info!(
            active,
            "perf: Pass 42 software occlusion SIMD kernels (PEGASUS_OCCLUSION_SIMD)"
        );
        active
    })
}

// === Retail ABI Layouts & Verified Target Descriptors ===

/// 64-byte prepared occluder triangle record (`tris[idx]`, stride `0x40`).
///
/// Edge equations are evaluated as `e[k](x, y) = c[k] + y * dy[k] - x * dx[k]`
/// for `k in 0..3`, with depth plane in channel `3` and screen-space quad bbox
/// `[min_x, max_x, min_y, max_y]` at `+0x30`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct OcclTri64 {
    pub c: [f32; 4],
    pub dy: [f32; 4],
    pub dx: [f32; 4],
    pub bbox: [f32; 4],
}

/// Vertex projection context passed in `rcx` to `+0x04DE_A0F0`.
///
/// Holds a column-major 4x4 projection matrix at `+0x00..0x40` and scalar
/// `z_scale` at `+0x6C`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct OcclProjCtx {
    pub mat: [[f32; 4]; 4],
    pub _reserved: [u8; 0x2C],
    pub z_scale: f32,
}

const _OCCL_ABI_CHECKS: () = {
    assert!(std::mem::size_of::<OcclTri64>() == 0x40);
    assert!(std::mem::offset_of!(OcclTri64, c) == 0x00);
    assert!(std::mem::offset_of!(OcclTri64, dy) == 0x10);
    assert!(std::mem::offset_of!(OcclTri64, dx) == 0x20);
    assert!(std::mem::offset_of!(OcclTri64, bbox) == 0x30);
    assert!(std::mem::offset_of!(OcclProjCtx, mat) == 0x00);
    assert!(std::mem::offset_of!(OcclProjCtx, z_scale) == 0x6C);
};

/// `occl_rasterize_small_tris` at `+0x0528_36E0` (1287 B, 0 calls, 1 caller `+0x0528_35CF`).
const OCCL_SMALL_TRIS_FN: pegasus_game::hooks::Function = pegasus_game::hooks::Function {
    rva: 0x0528_36E0,
    entry: &[
        0x56, 0x48, 0x81, 0xEC, 0xD0, 0x01, 0x00, 0x00, 0xC5, 0x78, 0x29, 0xBC, 0x24, 0xC0, 0x01,
        0x00, 0x00,
    ],
    rip_fixups: &[],
};

/// `occl_downsample_tile_depth` at `+0x0528_4D30` (1118 B, 0 calls, 1 caller `+0x0528_363E`).
const OCCL_DOWNSAMPLE_FN: pegasus_game::hooks::Function = pegasus_game::hooks::Function {
    rva: 0x0528_4D30,
    entry: &[
        0x48, 0x81, 0xEC, 0xF8, 0x00, 0x00, 0x00, 0xC5, 0x78, 0x29, 0xBC, 0x24, 0xE0, 0x00, 0x00,
        0x00,
    ],
    rip_fixups: &[],
};

/// `occl_clear_tile_depth` at `+0x0528_36A0` (53 B, 0 calls, 1 caller `+0x0528_351D`).
const OCCL_CLEAR_TILE_FN: pegasus_game::hooks::Function = pegasus_game::hooks::Function {
    rva: 0x0528_36A0,
    entry: &[0xC4, 0xE2, 0x7D, 0x1A, 0x02, 0xB8, 0xFC, 0xFF, 0xFF, 0xFF],
    rip_fixups: &[],
};

/// `occl_transform_verts_clip` at `+0x04DE_A210` (99 B, 0 calls, 1 caller `+0x04DE_A1D6`).
const OCCL_XFORM_CLIP_FN: pegasus_game::hooks::Function = pegasus_game::hooks::Function {
    rva: 0x04DE_A210,
    entry: &[
        0x45, 0x85, 0xC9, 0x7E, 0x5D, 0xC5, 0xF8, 0x28, 0x01, 0xC5, 0xF8, 0x28, 0x49, 0x10,
    ],
    rip_fixups: &[],
};

/// `occl_transform_verts_project` at `+0x04DE_A0F0` (153 B, 0 calls, 1 caller `+0x04DE_97C4`).
const OCCL_XFORM_PROJ_FN: pegasus_game::hooks::Function = pegasus_game::hooks::Function {
    rva: 0x04DE_A0F0,
    entry: &[
        0x45, 0x85, 0xC9, 0x0F, 0x8E, 0x8F, 0x00, 0x00, 0x00, 0xC4, 0xE2, 0x79, 0x18, 0x41, 0x6C,
    ],
    rip_fixups: &[],
};

/// Tile depth buffer dimensions: 32x24 2x2-quads = 768 quads = 3072 floats = 0x3000 B.
const TILE_DEPTH_QUADS: usize = 768;
const TILE_DEPTH_FLOATS: usize = TILE_DEPTH_QUADS * 4;
const TILE_ROW_STRIDE_FLOATS: isize = 128; // 0x200 bytes = 32 quads = 128 floats

const POS_FLT_MAX: f32 = f32::from_bits(0x7F7F_FFFF);
const NEG_FLT_MAX: f32 = f32::from_bits(0xFF7F_FFFF);

#[inline(always)]
fn x86_min_f32(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline(always)]
fn x86_max_f32(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[inline(always)]
fn fma_f32(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

#[inline(always)]
fn fnmadd_f32(a: f32, b: f32, c: f32) -> f32 {
    (-a).mul_add(b, c)
}

// ============================================================================
// Kernel A1: occl_rasterize_small_tris (+0x0528_36E0)
// ============================================================================

// Float-space clamping alone is insufficient: the rounded sum of a large
// origin and the limit can be a whole quad past the edge. Bound the converted
// indices before constructing any pointer to the 4x4 footprint.
#[inline(always)]
fn tile_block_offset(qx: i32, qy: i32) -> isize {
    qy.clamp(0, 20) as isize * TILE_ROW_STRIDE_FLOATS + qx.clamp(0, 28) as isize * 4
}

/// Portable scalar reference implementation of `+0x0528_36E0`.
pub(crate) unsafe fn occl_rasterize_small_tris_scalar_impl(
    indices: *const u16,
    count: u32,
    tris: *const OcclTri64,
    tile_depth: *mut f32,
    tile_origin: *const [f32; 4],
) {
    if count == 0 {
        return;
    }
    const SUB_X: [f32; 4] = [0.0, 0.5, 0.0, 0.5];
    const SUB_Y: [f32; 4] = [0.0, 0.0, 0.5, 0.5];
    const COLS: [f32; 4] = [0.0, 1.0, 2.0, 3.0];

    // SAFETY: Caller passes a valid `[f32; 4]` tile origin (`[ox, oy, _, _]`).
    let orig = unsafe { *tile_origin };
    if !orig[0].is_finite() || !orig[1].is_finite() {
        return;
    }
    let tile_min = [orig[0], orig[0], orig[1], orig[1]];
    let tile_max = [
        tile_min[0] + 28.0,
        tile_min[1] + 28.0,
        tile_min[2] + 20.0,
        tile_min[3] + 20.0,
    ];

    for i in 0..count as usize {
        // SAFETY: Caller guarantees `indices[0..count]` and indexed `tris` are valid.
        let tri_idx = unsafe { *indices.add(i) } as usize;
        let tri = unsafe { &*tris.add(tri_idx) };

        let clamped = [
            x86_min_f32(x86_max_f32(tri.bbox[0], tile_min[0]), tile_max[0]),
            x86_min_f32(x86_max_f32(tri.bbox[1], tile_min[1]), tile_max[1]),
            x86_min_f32(x86_max_f32(tri.bbox[2], tile_min[2]), tile_max[2]),
            x86_min_f32(x86_max_f32(tri.bbox[3], tile_min[3]), tile_max[3]),
        ];
        let qx = (clamped[0] - tile_min[0]) as i32;
        let qy = (clamped[2] - tile_min[2]) as i32;
        let base_off = tile_block_offset(qx, qy);

        let neg_dx = [-tri.dx[0], -tri.dx[1], -tri.dx[2], -tri.dx[3]];
        let neg_dy = [-tri.dy[0], -tri.dy[1], -tri.dy[2], -tri.dy[3]];

        let mut base = [0.0f32; 4];
        let mut o = [[0.0f32; 4]; 4];
        let mut val = [[0.0f32; 4]; 4];
        for ch in 0..4 {
            let cy = fma_f32(tri.dy[ch], clamped[2], tri.c[ch]);
            base[ch] = fnmadd_f32(tri.dx[ch], clamped[0], cy);
            for s in 0..4 {
                o[ch][s] = fnmadd_f32(SUB_X[s], tri.dx[ch], SUB_Y[s] * tri.dy[ch]);
            }
            for col in 0..4 {
                val[ch][col] = fma_f32(neg_dx[ch], COLS[col], base[ch]);
            }
        }

        // Row 0 (`+0x000` bytes).
        for col in 0..4 {
            for s in 0..4 {
                let in_tri = (-o[0][s] < val[0][col])
                    && (-o[1][s] < val[1][col])
                    && (-o[2][s] < val[2][col]);
                let mz = if in_tri { val[3][col] + o[3][s] } else { 0.0 };
                // SAFETY: Clamped quad coordinate lies inside the `0x3000`-byte tile buffer.
                unsafe {
                    let p = tile_depth.offset(base_off + (col * 4 + s) as isize);
                    *p = x86_max_f32(*p, mz);
                }
            }
        }

        // Rows 1, 2, 3 (`+0x200`, `+0x400`, `+0x600` bytes).
        let mut t = [[0.0f32; 4]; 4];
        for ch in 0..4 {
            for s in 0..4 {
                t[ch][s] = neg_dy[ch] - o[ch][s];
            }
        }
        for row in 1..=3isize {
            if row > 1 {
                for ch in 0..4 {
                    for s in 0..4 {
                        t[ch][s] += neg_dy[ch];
                    }
                }
            }
            let row_off = base_off + row * TILE_ROW_STRIDE_FLOATS;
            for col in 0..4 {
                for s in 0..4 {
                    let in_tri = (t[0][s] < val[0][col])
                        && (t[1][s] < val[1][col])
                        && (t[2][s] < val[2][col]);
                    let mz = if in_tri { val[3][col] - t[3][s] } else { 0.0 };
                    // SAFETY: Clamped quad coordinate lies inside the `0x3000`-byte tile buffer.
                    unsafe {
                        let p = tile_depth.offset(row_off + (col * 4 + s) as isize);
                        *p = x86_max_f32(*p, mz);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn occl_rasterize_small_tris_avx2_impl(
    indices: *const u16,
    count: u32,
    tris: *const OcclTri64,
    tile_depth: *mut f32,
    tile_origin: *const [f32; 4],
) {
    use std::arch::x86_64::*;

    if count == 0 {
        return;
    }

    // SAFETY: Caller passes valid pointers; AVX2+FMA verified by caller.
    unsafe {
        let orig = *tile_origin;
        if !orig[0].is_finite() || !orig[1].is_finite() {
            return;
        }
        let tile_min = _mm_setr_ps(orig[0], orig[0], orig[1], orig[1]);
        let tile_max = _mm_add_ps(tile_min, _mm_setr_ps(28.0, 28.0, 20.0, 20.0));
        let sub_x = _mm_setr_ps(0.0, 0.5, 0.0, 0.5);
        let sub_y = _mm_setr_ps(0.0, 0.0, 0.5, 0.5);
        let sign_mask = _mm_set1_ps(-0.0);
        let col01_idx = _mm256_setr_ps(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0);
        let col23_idx = _mm256_setr_ps(2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0);

        for i in 0..count as usize {
            let tri_idx = *indices.add(i) as usize;
            let tri = &*tris.add(tri_idx);

            let c = _mm_loadu_ps(tri.c.as_ptr());
            let dy = _mm_loadu_ps(tri.dy.as_ptr());
            let dx = _mm_loadu_ps(tri.dx.as_ptr());
            let bbox = _mm_loadu_ps(tri.bbox.as_ptr());

            let clamped = _mm_min_ps(_mm_max_ps(bbox, tile_min), tile_max);
            let rel = _mm_cvttps_epi32(_mm_sub_ps(clamped, tile_min));
            let qx = _mm_cvtsi128_si32(rel);
            let qy = _mm_extract_epi32::<2>(rel);
            let base_off = tile_block_offset(qx, qy);

            let cx_splat = _mm_permute_ps::<0x00>(clamped);
            let cy_splat = _mm_permute_ps::<0xAA>(clamped);
            let base = _mm_fnmadd_ps(dx, cx_splat, _mm_fmadd_ps(dy, cy_splat, c));
            let neg_dx = _mm_xor_ps(dx, sign_mask);
            let neg_dy = _mm_xor_ps(dy, sign_mask);

            // Sub-quad edge & depth offsets (4 subpixels each).
            let dx0 = _mm_permute_ps::<0x00>(dx);
            let dx1 = _mm_permute_ps::<0x55>(dx);
            let dx2 = _mm_permute_ps::<0xAA>(dx);
            let dx3 = _mm_permute_ps::<0xFF>(dx);
            let dy0 = _mm_permute_ps::<0x00>(dy);
            let dy1 = _mm_permute_ps::<0x55>(dy);
            let dy2 = _mm_permute_ps::<0xAA>(dy);
            let dy3 = _mm_permute_ps::<0xFF>(dy);

            let o0 = _mm_fnmadd_ps(sub_x, dx0, _mm_mul_ps(sub_y, dy0));
            let o1 = _mm_fnmadd_ps(sub_x, dx1, _mm_mul_ps(sub_y, dy1));
            let o2 = _mm_fnmadd_ps(sub_x, dx2, _mm_mul_ps(sub_y, dy2));
            let o3 = _mm_fnmadd_ps(sub_x, dx3, _mm_mul_ps(sub_y, dy3));

            let ndx0 = _mm256_broadcastss_ps(neg_dx);
            let ndx1 = _mm256_broadcastss_ps(_mm_permute_ps::<0x55>(neg_dx));
            let ndx2 = _mm256_broadcastss_ps(_mm_permute_ps::<0xAA>(neg_dx));
            let ndx3 = _mm256_broadcastss_ps(_mm_permute_ps::<0xFF>(neg_dx));

            let b0 = _mm256_broadcastss_ps(base);
            let b1 = _mm256_broadcastss_ps(_mm_permute_ps::<0x55>(base));
            let b2 = _mm256_broadcastss_ps(_mm_permute_ps::<0xAA>(base));
            let b3 = _mm256_broadcastss_ps(_mm_permute_ps::<0xFF>(base));

            let v0_01 = _mm256_fmadd_ps(ndx0, col01_idx, b0);
            let v1_01 = _mm256_fmadd_ps(ndx1, col01_idx, b1);
            let v2_01 = _mm256_fmadd_ps(ndx2, col01_idx, b2);
            let v3_01 = _mm256_fmadd_ps(ndx3, col01_idx, b3);

            let v0_23 = _mm256_fmadd_ps(ndx0, col23_idx, b0);
            let v1_23 = _mm256_fmadd_ps(ndx1, col23_idx, b1);
            let v2_23 = _mm256_fmadd_ps(ndx2, col23_idx, b2);
            let v3_23 = _mm256_fmadd_ps(ndx3, col23_idx, b3);

            // Row 0 (`+0x000` bytes).
            let t0_0 = _mm256_set_m128(_mm_xor_ps(o0, sign_mask), _mm_xor_ps(o0, sign_mask));
            let t0_1 = _mm256_set_m128(_mm_xor_ps(o1, sign_mask), _mm_xor_ps(o1, sign_mask));
            let t0_2 = _mm256_set_m128(_mm_xor_ps(o2, sign_mask), _mm_xor_ps(o2, sign_mask));
            let o3_8 = _mm256_set_m128(o3, o3);

            let p0 = tile_depth.offset(base_off);
            let m0_01 = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LT_OQ>(t0_0, v0_01),
                    _mm256_cmp_ps::<_CMP_LT_OQ>(t0_1, v1_01),
                ),
                _mm256_cmp_ps::<_CMP_LT_OQ>(t0_2, v2_01),
            );
            let mz0_01 = _mm256_and_ps(_mm256_add_ps(v3_01, o3_8), m0_01);
            _mm256_storeu_ps(p0, _mm256_max_ps(_mm256_loadu_ps(p0), mz0_01));

            let m0_23 = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LT_OQ>(t0_0, v0_23),
                    _mm256_cmp_ps::<_CMP_LT_OQ>(t0_1, v1_23),
                ),
                _mm256_cmp_ps::<_CMP_LT_OQ>(t0_2, v2_23),
            );
            let mz0_23 = _mm256_and_ps(_mm256_add_ps(v3_23, o3_8), m0_23);
            _mm256_storeu_ps(p0.add(8), _mm256_max_ps(_mm256_loadu_ps(p0.add(8)), mz0_23));

            // Rows 1, 2, 3 (`+0x200`, `+0x400`, `+0x600` bytes).
            let ndy0 = _mm_permute_ps::<0x00>(neg_dy);
            let ndy1 = _mm_permute_ps::<0x55>(neg_dy);
            let ndy2 = _mm_permute_ps::<0xAA>(neg_dy);
            let ndy3 = _mm_permute_ps::<0xFF>(neg_dy);

            let mut t0 = _mm_sub_ps(ndy0, o0);
            let mut t1 = _mm_sub_ps(ndy1, o1);
            let mut t2 = _mm_sub_ps(ndy2, o2);
            let mut t3 = _mm_sub_ps(ndy3, o3);

            for row in 1..=3isize {
                if row > 1 {
                    t0 = _mm_add_ps(t0, ndy0);
                    t1 = _mm_add_ps(t1, ndy1);
                    t2 = _mm_add_ps(t2, ndy2);
                    t3 = _mm_add_ps(t3, ndy3);
                }
                let tr0 = _mm256_set_m128(t0, t0);
                let tr1 = _mm256_set_m128(t1, t1);
                let tr2 = _mm256_set_m128(t2, t2);
                let tr3 = _mm256_set_m128(t3, t3);

                let pr = tile_depth.offset(base_off + row * TILE_ROW_STRIDE_FLOATS);
                let mr_01 = _mm256_and_ps(
                    _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_LT_OQ>(tr0, v0_01),
                        _mm256_cmp_ps::<_CMP_LT_OQ>(tr1, v1_01),
                    ),
                    _mm256_cmp_ps::<_CMP_LT_OQ>(tr2, v2_01),
                );
                let mzr_01 = _mm256_and_ps(_mm256_sub_ps(v3_01, tr3), mr_01);
                _mm256_storeu_ps(pr, _mm256_max_ps(_mm256_loadu_ps(pr), mzr_01));

                let mr_23 = _mm256_and_ps(
                    _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_LT_OQ>(tr0, v0_23),
                        _mm256_cmp_ps::<_CMP_LT_OQ>(tr1, v1_23),
                    ),
                    _mm256_cmp_ps::<_CMP_LT_OQ>(tr2, v2_23),
                );
                let mzr_23 = _mm256_and_ps(_mm256_sub_ps(v3_23, tr3), mr_23);
                _mm256_storeu_ps(pr.add(8), _mm256_max_ps(_mm256_loadu_ps(pr.add(8)), mzr_23));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
pub(crate) unsafe fn occl_rasterize_small_tris_avx512_impl(
    indices: *const u16,
    count: u32,
    tris: *const OcclTri64,
    tile_depth: *mut f32,
    tile_origin: *const [f32; 4],
) {
    use std::arch::x86_64::*;

    if count == 0 {
        return;
    }

    // SAFETY: Caller passes valid pointers; AVX-512F+VL+FMA verified by caller.
    unsafe {
        let orig = *tile_origin;
        if !orig[0].is_finite() || !orig[1].is_finite() {
            return;
        }
        let tile_min = _mm_setr_ps(orig[0], orig[0], orig[1], orig[1]);
        let tile_max = _mm_add_ps(tile_min, _mm_setr_ps(28.0, 28.0, 20.0, 20.0));
        let sub_x = _mm_setr_ps(0.0, 0.5, 0.0, 0.5);
        let sub_y = _mm_setr_ps(0.0, 0.0, 0.5, 0.5);
        let sign_mask = _mm_set1_ps(-0.0);
        let col_idx = _mm512_setr_ps(
            0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0,
        );

        for i in 0..count as usize {
            let tri_idx = *indices.add(i) as usize;
            let tri = &*tris.add(tri_idx);

            let c = _mm_loadu_ps(tri.c.as_ptr());
            let dy = _mm_loadu_ps(tri.dy.as_ptr());
            let dx = _mm_loadu_ps(tri.dx.as_ptr());
            let bbox = _mm_loadu_ps(tri.bbox.as_ptr());

            let clamped = _mm_min_ps(_mm_max_ps(bbox, tile_min), tile_max);
            let rel = _mm_cvttps_epi32(_mm_sub_ps(clamped, tile_min));
            let qx = _mm_cvtsi128_si32(rel);
            let qy = _mm_extract_epi32::<2>(rel);
            let base_off = tile_block_offset(qx, qy);

            let cx_splat = _mm_permute_ps::<0x00>(clamped);
            let cy_splat = _mm_permute_ps::<0xAA>(clamped);
            let base = _mm_fnmadd_ps(dx, cx_splat, _mm_fmadd_ps(dy, cy_splat, c));
            let neg_dx = _mm_xor_ps(dx, sign_mask);
            let neg_dy = _mm_xor_ps(dy, sign_mask);

            let o0 = _mm_fnmadd_ps(
                sub_x,
                _mm_permute_ps::<0x00>(dx),
                _mm_mul_ps(sub_y, _mm_permute_ps::<0x00>(dy)),
            );
            let o1 = _mm_fnmadd_ps(
                sub_x,
                _mm_permute_ps::<0x55>(dx),
                _mm_mul_ps(sub_y, _mm_permute_ps::<0x55>(dy)),
            );
            let o2 = _mm_fnmadd_ps(
                sub_x,
                _mm_permute_ps::<0xAA>(dx),
                _mm_mul_ps(sub_y, _mm_permute_ps::<0xAA>(dy)),
            );
            let o3 = _mm_fnmadd_ps(
                sub_x,
                _mm_permute_ps::<0xFF>(dx),
                _mm_mul_ps(sub_y, _mm_permute_ps::<0xFF>(dy)),
            );

            // 16-wide column values (4 quads = 16 floats) per channel in 4 ZMMs.
            let val0 = _mm512_fmadd_ps(
                _mm512_broadcastss_ps(neg_dx),
                col_idx,
                _mm512_broadcastss_ps(base),
            );
            let val1 = _mm512_fmadd_ps(
                _mm512_broadcastss_ps(_mm_permute_ps::<0x55>(neg_dx)),
                col_idx,
                _mm512_broadcastss_ps(_mm_permute_ps::<0x55>(base)),
            );
            let val2 = _mm512_fmadd_ps(
                _mm512_broadcastss_ps(_mm_permute_ps::<0xAA>(neg_dx)),
                col_idx,
                _mm512_broadcastss_ps(_mm_permute_ps::<0xAA>(base)),
            );
            let val3 = _mm512_fmadd_ps(
                _mm512_broadcastss_ps(_mm_permute_ps::<0xFF>(neg_dx)),
                col_idx,
                _mm512_broadcastss_ps(_mm_permute_ps::<0xFF>(base)),
            );

            // Broadcast sub-quad offsets once per tri into ZMMs (32 ZMMs -> 0 spills).
            // Use pure AVX512F `vpxord` (`_mm512_xor_epi32`) for sign-bit flips rather than
            // `_mm512_xor_ps` (which requires `avx512dq`).
            let o0_z = _mm512_broadcast_f32x4(o0);
            let o1_z = _mm512_broadcast_f32x4(o1);
            let o2_z = _mm512_broadcast_f32x4(o2);
            let o3_z = _mm512_broadcast_f32x4(o3);
            let sign_bits_z = _mm512_set1_epi32(i32::MIN);

            // Row 0 (`+0x000` bytes): 1 full 64-byte ZMM load/max/store.
            let neg_o0_z =
                _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(o0_z), sign_bits_z));
            let neg_o1_z =
                _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(o1_z), sign_bits_z));
            let neg_o2_z =
                _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(o2_z), sign_bits_z));
            let k0 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(neg_o0_z, val0)
                & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(neg_o1_z, val1)
                & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(neg_o2_z, val2);
            let mz0 = _mm512_maskz_add_ps(k0, val3, o3_z);
            let p0 = tile_depth.offset(base_off);
            _mm512_storeu_ps(p0, _mm512_max_ps(_mm512_loadu_ps(p0), mz0));

            let ndy0 = _mm512_broadcastss_ps(neg_dy);
            let ndy1 = _mm512_broadcastss_ps(_mm_permute_ps::<0x55>(neg_dy));
            let ndy2 = _mm512_broadcastss_ps(_mm_permute_ps::<0xAA>(neg_dy));
            let ndy3 = _mm512_broadcastss_ps(_mm_permute_ps::<0xFF>(neg_dy));

            // Row 1 (`+0x200` bytes).
            let t1_0 = _mm512_sub_ps(ndy0, o0_z);
            let t1_1 = _mm512_sub_ps(ndy1, o1_z);
            let t1_2 = _mm512_sub_ps(ndy2, o2_z);
            let t1_3 = _mm512_sub_ps(ndy3, o3_z);
            let k1 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(t1_0, val0)
                & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(t1_1, val1)
                & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(t1_2, val2);
            let mz1 = _mm512_maskz_sub_ps(k1, val3, t1_3);
            let p1 = p0.offset(TILE_ROW_STRIDE_FLOATS);
            _mm512_storeu_ps(p1, _mm512_max_ps(_mm512_loadu_ps(p1), mz1));

            // Row 2 (`+0x400` bytes).
            let t2_0 = _mm512_add_ps(t1_0, ndy0);
            let t2_1 = _mm512_add_ps(t1_1, ndy1);
            let t2_2 = _mm512_add_ps(t1_2, ndy2);
            let t2_3 = _mm512_add_ps(t1_3, ndy3);
            let k2 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(t2_0, val0)
                & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(t2_1, val1)
                & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(t2_2, val2);
            let mz2 = _mm512_maskz_sub_ps(k2, val3, t2_3);
            let p2 = p0.offset(2 * TILE_ROW_STRIDE_FLOATS);
            _mm512_storeu_ps(p2, _mm512_max_ps(_mm512_loadu_ps(p2), mz2));

            // Row 3 (`+0x600` bytes).
            let t3_0 = _mm512_add_ps(t2_0, ndy0);
            let t3_1 = _mm512_add_ps(t2_1, ndy1);
            let t3_2 = _mm512_add_ps(t2_2, ndy2);
            let t3_3 = _mm512_add_ps(t2_3, ndy3);
            let k3 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(t3_0, val0)
                & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(t3_1, val1)
                & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(t3_2, val2);
            let mz3 = _mm512_maskz_sub_ps(k3, val3, t3_3);
            let p3 = p0.offset(3 * TILE_ROW_STRIDE_FLOATS);
            _mm512_storeu_ps(p3, _mm512_max_ps(_mm512_loadu_ps(p3), mz3));
        }
    }
}

extern "system" fn occl_rasterize_small_tris_avx512(
    indices: *const u16,
    count: u32,
    tris: *const OcclTri64,
    tile_depth: *mut f32,
    tile_origin: *const [f32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX-512F + VL + FMA is detected at runtime.
    unsafe {
        occl_rasterize_small_tris_avx512_impl(indices, count, tris, tile_depth, tile_origin);
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        occl_rasterize_small_tris_scalar_impl(indices, count, tris, tile_depth, tile_origin);
    }
}

extern "system" fn occl_rasterize_small_tris_avx2(
    indices: *const u16,
    count: u32,
    tris: *const OcclTri64,
    tile_depth: *mut f32,
    tile_origin: *const [f32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX2 + FMA is detected at runtime.
    unsafe {
        occl_rasterize_small_tris_avx2_impl(indices, count, tris, tile_depth, tile_origin);
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        occl_rasterize_small_tris_scalar_impl(indices, count, tris, tile_depth, tile_origin);
    }
}

extern "system" fn occl_rasterize_small_tris_scalar(
    indices: *const u16,
    count: u32,
    tris: *const OcclTri64,
    tile_depth: *mut f32,
    tile_origin: *const [f32; 4],
) {
    // SAFETY: ABI-verified portable scalar fallback matching `+0x0528_36E0`.
    unsafe {
        occl_rasterize_small_tris_scalar_impl(indices, count, tris, tile_depth, tile_origin);
    }
}

// ============================================================================
// Kernel A2: occl_downsample_tile_depth (+0x0528_4D30)
// ============================================================================

#[inline(always)]
fn min4_x86(q: [f32; 4]) -> f32 {
    x86_min_f32(x86_min_f32(q[0], q[1]), x86_min_f32(q[2], q[3]))
}

/// Portable scalar reference implementation of `+0x0528_4D30`.
pub(crate) unsafe fn occl_downsample_tile_depth_scalar_impl(
    out_max_depth4: *mut [f32; 4],
    src_tile: *const f32,
    base_x: f32,
    base_y: f32,
    dst_hiz: *mut f32,
    out_bounds: *mut [f32; 4],
) {
    let x_row0 = [base_x, base_x + 1.0, base_x + 2.0, base_x + 3.0];
    let mut y_cur = base_y;

    let mut acc = [[NEG_FLT_MAX; 4]; 4];
    let mut min_x = [POS_FLT_MAX; 4];
    let mut max_x = [NEG_FLT_MAX; 4];
    let mut min_y = [POS_FLT_MAX; 4];
    let mut max_y = [NEG_FLT_MAX; 4];

    for row in 0..12usize {
        // SAFETY: Caller supplies a 0x3000-byte tile and 12 rows of 0x400-byte HiZ stride.
        let src_row_top = unsafe { src_tile.add(row * 256) };
        let src_row_bot = unsafe { src_row_top.add(128) };
        let dst_row = unsafe { dst_hiz.add(row * 256) };

        let mut x_vec = x_row0;
        for iter in 0..4usize {
            let src_off = iter * 32;
            let dst_off = iter * 16;

            for q in 0..4usize {
                let s_base = src_off + q * 8;
                // SAFETY: `s_base + 8 <= 128` for both top and bottom rows.
                let (t0, t1, b0, b1) = unsafe {
                    (
                        *(src_row_top.add(s_base) as *const [f32; 4]),
                        *(src_row_top.add(s_base + 4) as *const [f32; 4]),
                        *(src_row_bot.add(s_base) as *const [f32; 4]),
                        *(src_row_bot.add(s_base + 4) as *const [f32; 4]),
                    )
                };
                let out_q = [min4_x86(t0), min4_x86(t1), min4_x86(b0), min4_x86(b1)];
                // SAFETY: `dst_off + q * 4 + 4 <= 64`.
                unsafe {
                    *(dst_row.add(dst_off + q * 4) as *mut [f32; 4]) = out_q;
                }
                for lane in 0..4 {
                    acc[q][lane] = x86_max_f32(acc[q][lane], out_q[lane]);
                }
                let active =
                    (1.0 < out_q[0]) || (1.0 < out_q[1]) || (1.0 < out_q[2]) || (1.0 < out_q[3]);
                let cand_min_x = if active { x_vec[q] } else { POS_FLT_MAX };
                let cand_max_x = if active { x_vec[q] } else { NEG_FLT_MAX };
                let cand_min_y = if active { y_cur } else { POS_FLT_MAX };
                let cand_max_y = if active { y_cur } else { NEG_FLT_MAX };
                min_x[q] = x86_min_f32(cand_min_x, min_x[q]);
                max_x[q] = x86_max_f32(cand_max_x, max_x[q]);
                min_y[q] = x86_min_f32(cand_min_y, min_y[q]);
                max_y[q] = x86_max_f32(cand_max_y, max_y[q]);
            }

            for x in &mut x_vec {
                *x += 4.0;
            }
        }
        y_cur += 1.0;
    }

    let mut max_depth = [0.0f32; 4];
    for lane in 0..4 {
        let m01 = x86_max_f32(acc[0][lane], acc[1][lane]);
        let m23 = x86_max_f32(acc[2][lane], acc[3][lane]);
        max_depth[lane] = x86_max_f32(m01, m23);
    }

    let bx_min = x86_min_f32(
        x86_min_f32(min_x[0], min_x[1]),
        x86_min_f32(min_x[2], min_x[3]),
    );
    let by_min = x86_min_f32(
        x86_min_f32(min_y[0], min_y[1]),
        x86_min_f32(min_y[2], min_y[3]),
    );
    let bx_max = x86_max_f32(
        x86_max_f32(max_x[0], max_x[1]),
        x86_max_f32(max_x[2], max_x[3]),
    ) + 1.0;
    let by_max = x86_max_f32(
        x86_max_f32(max_y[0], max_y[1]),
        x86_max_f32(max_y[2], max_y[3]),
    ) + 1.0;

    // SAFETY: Caller supplies valid 16-byte output pointers.
    unsafe {
        *out_max_depth4 = max_depth;
        *out_bounds = [bx_min, by_min, bx_max, by_max];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn occl_downsample_tile_depth_avx2_impl(
    out_max_depth4: *mut [f32; 4],
    src_tile: *const f32,
    base_x: f32,
    base_y: f32,
    dst_hiz: *mut f32,
    out_bounds: *mut [f32; 4],
) {
    use std::arch::x86_64::*;

    // SAFETY: Caller passes valid buffers; AVX2+FMA verified by caller.
    unsafe {
        let perm8 = _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7);
        let ones8 = _mm256_set1_ps(1.0);
        let ones4 = _mm_set1_ps(1.0);
        let four4 = _mm_set1_ps(4.0);
        let pos_max4 = _mm_set1_ps(POS_FLT_MAX);
        let neg_max4 = _mm_set1_ps(NEG_FLT_MAX);

        let x_row0 = _mm_setr_ps(base_x, base_x + 1.0, base_x + 2.0, base_x + 3.0);
        let mut y_vec = _mm_set1_ps(base_y);

        let mut acc01 = _mm256_set1_ps(NEG_FLT_MAX);
        let mut acc23 = _mm256_set1_ps(NEG_FLT_MAX);
        let mut min_x = pos_max4;
        let mut max_x = neg_max4;
        let mut min_y = pos_max4;
        let mut max_y = neg_max4;

        for row in 0..12usize {
            let src_top = src_tile.add(row * 256);
            let src_bot = src_top.add(128);
            let dst_row = dst_hiz.add(row * 256);
            let mut x_vec = x_row0;

            for iter in 0..4usize {
                let s_off = iter * 32;
                let d_off = iter * 16;

                // Output quads 0 and 1 (8 floats = 1 YMM).
                let t01_a = _mm256_loadu_ps(src_top.add(s_off));
                let t01_b = _mm256_loadu_ps(src_top.add(s_off + 8));
                let b01_a = _mm256_loadu_ps(src_bot.add(s_off));
                let b01_b = _mm256_loadu_ps(src_bot.add(s_off + 8));

                let pt01 = _mm256_min_ps(
                    _mm256_shuffle_ps::<0b10_00_10_00>(t01_a, t01_b),
                    _mm256_shuffle_ps::<0b11_01_11_01>(t01_a, t01_b),
                );
                let pb01 = _mm256_min_ps(
                    _mm256_shuffle_ps::<0b10_00_10_00>(b01_a, b01_b),
                    _mm256_shuffle_ps::<0b11_01_11_01>(b01_a, b01_b),
                );
                let m01 = _mm256_min_ps(
                    _mm256_shuffle_ps::<0b10_00_10_00>(pt01, pb01),
                    _mm256_shuffle_ps::<0b11_01_11_01>(pt01, pb01),
                );
                let out01 = _mm256_permutevar8x32_ps(m01, perm8);
                _mm256_storeu_ps(dst_row.add(d_off), out01);
                acc01 = _mm256_max_ps(acc01, out01);

                // Output quads 2 and 3 (8 floats = 1 YMM).
                let t23_a = _mm256_loadu_ps(src_top.add(s_off + 16));
                let t23_b = _mm256_loadu_ps(src_top.add(s_off + 24));
                let b23_a = _mm256_loadu_ps(src_bot.add(s_off + 16));
                let b23_b = _mm256_loadu_ps(src_bot.add(s_off + 24));

                let pt23 = _mm256_min_ps(
                    _mm256_shuffle_ps::<0b10_00_10_00>(t23_a, t23_b),
                    _mm256_shuffle_ps::<0b11_01_11_01>(t23_a, t23_b),
                );
                let pb23 = _mm256_min_ps(
                    _mm256_shuffle_ps::<0b10_00_10_00>(b23_a, b23_b),
                    _mm256_shuffle_ps::<0b11_01_11_01>(b23_a, b23_b),
                );
                let m23 = _mm256_min_ps(
                    _mm256_shuffle_ps::<0b10_00_10_00>(pt23, pb23),
                    _mm256_shuffle_ps::<0b11_01_11_01>(pt23, pb23),
                );
                let out23 = _mm256_permutevar8x32_ps(m23, perm8);
                _mm256_storeu_ps(dst_row.add(d_off + 8), out23);
                acc23 = _mm256_max_ps(acc23, out23);

                let gt01 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(ones8, out01));
                let gt23 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(ones8, out23));
                let active_mask = _mm_castsi128_ps(_mm_setr_epi32(
                    -i32::from((gt01 & 0x0F) != 0),
                    -i32::from((gt01 & 0xF0) != 0),
                    -i32::from((gt23 & 0x0F) != 0),
                    -i32::from((gt23 & 0xF0) != 0),
                ));

                min_x = _mm_min_ps(_mm_blendv_ps(pos_max4, x_vec, active_mask), min_x);
                max_x = _mm_max_ps(_mm_blendv_ps(neg_max4, x_vec, active_mask), max_x);
                min_y = _mm_min_ps(_mm_blendv_ps(pos_max4, y_vec, active_mask), min_y);
                max_y = _mm_max_ps(_mm_blendv_ps(neg_max4, y_vec, active_mask), max_y);

                x_vec = _mm_add_ps(x_vec, four4);
            }
            y_vec = _mm_add_ps(y_vec, ones4);
        }

        let max01 = _mm_max_ps(
            _mm256_castps256_ps128(acc01),
            _mm256_extractf128_ps::<1>(acc01),
        );
        let max23 = _mm_max_ps(
            _mm256_castps256_ps128(acc23),
            _mm256_extractf128_ps::<1>(acc23),
        );
        _mm_storeu_ps(out_max_depth4 as *mut f32, _mm_max_ps(max01, max23));

        let reduce_min4 = |v: __m128| {
            let v01 = _mm_min_ps(_mm_permute_ps::<0x00>(v), _mm_permute_ps::<0x55>(v));
            let v23 = _mm_min_ps(_mm_permute_ps::<0xAA>(v), _mm_permute_ps::<0xFF>(v));
            _mm_cvtss_f32(_mm_min_ps(v01, v23))
        };
        let reduce_max4 = |v: __m128| {
            let v01 = _mm_max_ps(_mm_permute_ps::<0x00>(v), _mm_permute_ps::<0x55>(v));
            let v23 = _mm_max_ps(_mm_permute_ps::<0xAA>(v), _mm_permute_ps::<0xFF>(v));
            _mm_cvtss_f32(_mm_max_ps(v01, v23))
        };

        *out_bounds = [
            reduce_min4(min_x),
            reduce_min4(min_y),
            reduce_max4(max_x) + 1.0,
            reduce_max4(max_y) + 1.0,
        ];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
pub(crate) unsafe fn occl_downsample_tile_depth_avx512_impl(
    out_max_depth4: *mut [f32; 4],
    src_tile: *const f32,
    base_x: f32,
    base_y: f32,
    dst_hiz: *mut f32,
    out_bounds: *mut [f32; 4],
) {
    use std::arch::x86_64::*;

    // SAFETY: Caller passes valid buffers; AVX-512F+VL+FMA verified by caller.
    unsafe {
        let perm16 = _mm512_setr_epi32(0, 4, 2, 6, 8, 12, 10, 14, 1, 5, 3, 7, 9, 13, 11, 15);
        let ones16 = _mm512_set1_ps(1.0);
        let ones4 = _mm_set1_ps(1.0);
        let four4 = _mm_set1_ps(4.0);
        let pos_max4 = _mm_set1_ps(POS_FLT_MAX);
        let neg_max4 = _mm_set1_ps(NEG_FLT_MAX);

        let x_row0 = _mm_setr_ps(base_x, base_x + 1.0, base_x + 2.0, base_x + 3.0);
        let mut y_vec = _mm_set1_ps(base_y);

        let mut acc16 = _mm512_set1_ps(NEG_FLT_MAX);
        let mut min_x = pos_max4;
        let mut max_x = neg_max4;
        let mut min_y = pos_max4;
        let mut max_y = neg_max4;

        for row in 0..12usize {
            let src_top = src_tile.add(row * 256);
            let src_bot = src_top.add(128);
            let dst_row = dst_hiz.add(row * 256);
            let mut x_vec = x_row0;

            for iter in 0..4usize {
                let s_off = iter * 32;
                let d_off = iter * 16;

                let top_a = _mm512_loadu_ps(src_top.add(s_off));
                let top_b = _mm512_loadu_ps(src_top.add(s_off + 16));
                let bot_a = _mm512_loadu_ps(src_bot.add(s_off));
                let bot_b = _mm512_loadu_ps(src_bot.add(s_off + 16));

                let p_top = _mm512_min_ps(
                    _mm512_shuffle_ps::<0b10_00_10_00>(top_a, top_b),
                    _mm512_shuffle_ps::<0b11_01_11_01>(top_a, top_b),
                );
                let p_bot = _mm512_min_ps(
                    _mm512_shuffle_ps::<0b10_00_10_00>(bot_a, bot_b),
                    _mm512_shuffle_ps::<0b11_01_11_01>(bot_a, bot_b),
                );
                let mins = _mm512_min_ps(
                    _mm512_shuffle_ps::<0b10_00_10_00>(p_top, p_bot),
                    _mm512_shuffle_ps::<0b11_01_11_01>(p_top, p_bot),
                );
                let out16 = _mm512_permutexvar_ps(perm16, mins);
                _mm512_storeu_ps(dst_row.add(d_off), out16);
                acc16 = _mm512_max_ps(acc16, out16);

                let gt1 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(ones16, out16);
                let a4: __mmask8 = u8::from((gt1 & 0x000F) != 0)
                    | (u8::from((gt1 & 0x00F0) != 0) << 1)
                    | (u8::from((gt1 & 0x0F00) != 0) << 2)
                    | (u8::from((gt1 & 0xF000) != 0) << 3);

                min_x = _mm_min_ps(_mm_mask_mov_ps(pos_max4, a4, x_vec), min_x);
                max_x = _mm_max_ps(_mm_mask_mov_ps(neg_max4, a4, x_vec), max_x);
                min_y = _mm_min_ps(_mm_mask_mov_ps(pos_max4, a4, y_vec), min_y);
                max_y = _mm_max_ps(_mm_mask_mov_ps(neg_max4, a4, y_vec), max_y);

                x_vec = _mm_add_ps(x_vec, four4);
            }
            y_vec = _mm_add_ps(y_vec, ones4);
        }

        let acc0 = _mm512_castps512_ps128(acc16);
        let acc1 = _mm512_extractf32x4_ps::<1>(acc16);
        let acc2 = _mm512_extractf32x4_ps::<2>(acc16);
        let acc3 = _mm512_extractf32x4_ps::<3>(acc16);
        let max_depth = _mm_max_ps(_mm_max_ps(acc0, acc1), _mm_max_ps(acc2, acc3));
        _mm_storeu_ps(out_max_depth4 as *mut f32, max_depth);

        let reduce_min4 = |v: __m128| {
            let v01 = _mm_min_ps(_mm_permute_ps::<0x00>(v), _mm_permute_ps::<0x55>(v));
            let v23 = _mm_min_ps(_mm_permute_ps::<0xAA>(v), _mm_permute_ps::<0xFF>(v));
            _mm_cvtss_f32(_mm_min_ps(v01, v23))
        };
        let reduce_max4 = |v: __m128| {
            let v01 = _mm_max_ps(_mm_permute_ps::<0x00>(v), _mm_permute_ps::<0x55>(v));
            let v23 = _mm_max_ps(_mm_permute_ps::<0xAA>(v), _mm_permute_ps::<0xFF>(v));
            _mm_cvtss_f32(_mm_max_ps(v01, v23))
        };

        *out_bounds = [
            reduce_min4(min_x),
            reduce_min4(min_y),
            reduce_max4(max_x) + 1.0,
            reduce_max4(max_y) + 1.0,
        ];
    }
}

extern "system" fn occl_downsample_tile_depth_avx512(
    out_max_depth4: *mut [f32; 4],
    src_tile: *const f32,
    base_x: f32,
    base_y: f32,
    dst_hiz: *mut f32,
    out_bounds: *mut [f32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX-512F + VL + FMA is detected at runtime.
    unsafe {
        occl_downsample_tile_depth_avx512_impl(
            out_max_depth4,
            src_tile,
            base_x,
            base_y,
            dst_hiz,
            out_bounds,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        occl_downsample_tile_depth_scalar_impl(
            out_max_depth4,
            src_tile,
            base_x,
            base_y,
            dst_hiz,
            out_bounds,
        );
    }
}

extern "system" fn occl_downsample_tile_depth_avx2(
    out_max_depth4: *mut [f32; 4],
    src_tile: *const f32,
    base_x: f32,
    base_y: f32,
    dst_hiz: *mut f32,
    out_bounds: *mut [f32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX2 + FMA is detected at runtime.
    unsafe {
        occl_downsample_tile_depth_avx2_impl(
            out_max_depth4,
            src_tile,
            base_x,
            base_y,
            dst_hiz,
            out_bounds,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        occl_downsample_tile_depth_scalar_impl(
            out_max_depth4,
            src_tile,
            base_x,
            base_y,
            dst_hiz,
            out_bounds,
        );
    }
}

extern "system" fn occl_downsample_tile_depth_scalar(
    out_max_depth4: *mut [f32; 4],
    src_tile: *const f32,
    base_x: f32,
    base_y: f32,
    dst_hiz: *mut f32,
    out_bounds: *mut [f32; 4],
) {
    // SAFETY: ABI-verified portable scalar fallback matching `+0x0528_4D30`.
    unsafe {
        occl_downsample_tile_depth_scalar_impl(
            out_max_depth4,
            src_tile,
            base_x,
            base_y,
            dst_hiz,
            out_bounds,
        );
    }
}

// ============================================================================
// Kernel A3: occl_clear_tile_depth (+0x0528_36A0)
// ============================================================================

/// Portable scalar reference implementation of `+0x0528_36A0`.
pub(crate) unsafe fn occl_clear_tile_depth_scalar_impl(dst: *mut f32, val4: *const [f32; 4]) {
    // SAFETY: Caller supplies a 0x3000-byte destination buffer and valid `[f32; 4]`.
    let v = unsafe { *val4 };
    let out = dst as *mut [f32; 4];
    for i in 0..TILE_DEPTH_QUADS {
        unsafe {
            *out.add(i) = v;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn occl_clear_tile_depth_avx2_impl(dst: *mut f32, val4: *const [f32; 4]) {
    use std::arch::x86_64::*;

    // SAFETY: Caller supplies a 0x3000-byte destination buffer and valid `[f32; 4]`.
    unsafe {
        let v4 = _mm_loadu_ps(val4 as *const f32);
        let v8 = _mm256_set_m128(v4, v4);
        let mut p = dst;
        let end = dst.add(TILE_DEPTH_FLOATS);
        while p < end {
            _mm256_storeu_ps(p, v8);
            _mm256_storeu_ps(p.add(8), v8);
            _mm256_storeu_ps(p.add(16), v8);
            _mm256_storeu_ps(p.add(24), v8);
            p = p.add(32);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
pub(crate) unsafe fn occl_clear_tile_depth_avx512_impl(dst: *mut f32, val4: *const [f32; 4]) {
    use std::arch::x86_64::*;

    // SAFETY: Caller supplies a 0x3000-byte destination buffer and valid `[f32; 4]`.
    unsafe {
        let v16 = _mm512_broadcast_f32x4(_mm_loadu_ps(val4 as *const f32));
        let mut p = dst;
        let end = dst.add(TILE_DEPTH_FLOATS);
        while p < end {
            _mm512_storeu_ps(p, v16);
            _mm512_storeu_ps(p.add(16), v16);
            _mm512_storeu_ps(p.add(32), v16);
            _mm512_storeu_ps(p.add(48), v16);
            p = p.add(64);
        }
    }
}

extern "system" fn occl_clear_tile_depth_avx512(dst: *mut f32, val4: *const [f32; 4]) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX-512F + VL + FMA is detected at runtime.
    unsafe {
        occl_clear_tile_depth_avx512_impl(dst, val4);
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        occl_clear_tile_depth_scalar_impl(dst, val4);
    }
}

extern "system" fn occl_clear_tile_depth_avx2(dst: *mut f32, val4: *const [f32; 4]) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX2 + FMA is detected at runtime.
    unsafe {
        occl_clear_tile_depth_avx2_impl(dst, val4);
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        occl_clear_tile_depth_scalar_impl(dst, val4);
    }
}

extern "system" fn occl_clear_tile_depth_scalar(dst: *mut f32, val4: *const [f32; 4]) {
    // SAFETY: ABI-verified portable scalar fallback matching `+0x0528_36A0`.
    unsafe {
        occl_clear_tile_depth_scalar_impl(dst, val4);
    }
}

// ============================================================================
// Kernel A4: occl_transform_verts_clip (+0x04DE_A210)
// ============================================================================

/// Portable scalar reference implementation of `+0x04DE_A210`.
pub(crate) unsafe fn occl_transform_verts_clip_scalar_impl(
    mat: *const [f32; 16],
    src: *const [f32; 4],
    dst: *mut [f32; 4],
    count: i32,
) {
    if count <= 0 {
        return;
    }
    // SAFETY: Caller provides valid 4x4 matrix and `count` vertices in `src` / `dst`.
    let m = unsafe { *mat };
    let c0 = [m[0], m[1], m[2], m[3]];
    let c1 = [m[4], m[5], m[6], m[7]];
    let c2 = [m[8], m[9], m[10], m[11]];
    let c3 = [m[12], m[13], m[14], m[15]];

    for i in 0..count as usize {
        let v = unsafe { *src.add(i) };
        let mut out = [0.0f32; 4];
        for lane in 0..4 {
            let t0 = fma_f32(c0[lane], v[0], c3[lane]);
            let t1 = fma_f32(c1[lane], v[1], t0);
            out[lane] = fma_f32(c2[lane], v[2], t1);
        }
        unsafe {
            *dst.add(i) = out;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn occl_transform_verts_clip_avx2_impl(
    mat: *const [f32; 16],
    src: *const [f32; 4],
    dst: *mut [f32; 4],
    count: i32,
) {
    use std::arch::x86_64::*;

    if count <= 0 {
        return;
    }
    // SAFETY: Caller provides valid matrix and `count` vertices; AVX2+FMA enabled.
    unsafe {
        let mp = mat as *const f32;
        let c0_4 = _mm_loadu_ps(mp);
        let c1_4 = _mm_loadu_ps(mp.add(4));
        let c2_4 = _mm_loadu_ps(mp.add(8));
        let c3_4 = _mm_loadu_ps(mp.add(12));

        let c0 = _mm256_set_m128(c0_4, c0_4);
        let c1 = _mm256_set_m128(c1_4, c1_4);
        let c2 = _mm256_set_m128(c2_4, c2_4);
        let c3 = _mm256_set_m128(c3_4, c3_4);

        let n = count as usize;
        let mut i = 0usize;
        while i + 2 <= n {
            let v = _mm256_loadu_ps(src.add(i) as *const f32);
            let x = _mm256_permute_ps::<0x00>(v);
            let y = _mm256_permute_ps::<0x55>(v);
            let z = _mm256_permute_ps::<0xAA>(v);
            let res = _mm256_fmadd_ps(c2, z, _mm256_fmadd_ps(c1, y, _mm256_fmadd_ps(c0, x, c3)));
            _mm256_storeu_ps(dst.add(i) as *mut f32, res);
            i += 2;
        }
        if i < n {
            let v = _mm_loadu_ps(src.add(i) as *const f32);
            let x = _mm_permute_ps::<0x00>(v);
            let y = _mm_permute_ps::<0x55>(v);
            let z = _mm_permute_ps::<0xAA>(v);
            let res = _mm_fmadd_ps(c2_4, z, _mm_fmadd_ps(c1_4, y, _mm_fmadd_ps(c0_4, x, c3_4)));
            _mm_storeu_ps(dst.add(i) as *mut f32, res);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
pub(crate) unsafe fn occl_transform_verts_clip_avx512_impl(
    mat: *const [f32; 16],
    src: *const [f32; 4],
    dst: *mut [f32; 4],
    count: i32,
) {
    use std::arch::x86_64::*;

    if count <= 0 {
        return;
    }
    // SAFETY: Caller provides valid matrix and `count` vertices; AVX-512F+VL+FMA enabled.
    unsafe {
        let mp = mat as *const f32;
        let c0_4 = _mm_loadu_ps(mp);
        let c1_4 = _mm_loadu_ps(mp.add(4));
        let c2_4 = _mm_loadu_ps(mp.add(8));
        let c3_4 = _mm_loadu_ps(mp.add(12));

        let c0 = _mm512_broadcast_f32x4(c0_4);
        let c1 = _mm512_broadcast_f32x4(c1_4);
        let c2 = _mm512_broadcast_f32x4(c2_4);
        let c3 = _mm512_broadcast_f32x4(c3_4);

        let n = count as usize;
        let mut i = 0usize;
        while i + 4 <= n {
            let v = _mm512_loadu_ps(src.add(i) as *const f32);
            let x = _mm512_permute_ps::<0x00>(v);
            let y = _mm512_permute_ps::<0x55>(v);
            let z = _mm512_permute_ps::<0xAA>(v);
            let res = _mm512_fmadd_ps(c2, z, _mm512_fmadd_ps(c1, y, _mm512_fmadd_ps(c0, x, c3)));
            _mm512_storeu_ps(dst.add(i) as *mut f32, res);
            i += 4;
        }
        if i + 2 <= n {
            let v = _mm256_loadu_ps(src.add(i) as *const f32);
            let x = _mm256_permute_ps::<0x00>(v);
            let y = _mm256_permute_ps::<0x55>(v);
            let z = _mm256_permute_ps::<0xAA>(v);
            let res = _mm256_fmadd_ps(
                _mm512_castps512_ps256(c2),
                z,
                _mm256_fmadd_ps(
                    _mm512_castps512_ps256(c1),
                    y,
                    _mm256_fmadd_ps(_mm512_castps512_ps256(c0), x, _mm512_castps512_ps256(c3)),
                ),
            );
            _mm256_storeu_ps(dst.add(i) as *mut f32, res);
            i += 2;
        }
        if i < n {
            let v = _mm_loadu_ps(src.add(i) as *const f32);
            let x = _mm_permute_ps::<0x00>(v);
            let y = _mm_permute_ps::<0x55>(v);
            let z = _mm_permute_ps::<0xAA>(v);
            let res = _mm_fmadd_ps(c2_4, z, _mm_fmadd_ps(c1_4, y, _mm_fmadd_ps(c0_4, x, c3_4)));
            _mm_storeu_ps(dst.add(i) as *mut f32, res);
        }
    }
}

extern "system" fn occl_transform_verts_clip_avx512(
    mat: *const [f32; 16],
    src: *const [f32; 4],
    dst: *mut [f32; 4],
    count: i32,
) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX-512F + VL + FMA is detected at runtime.
    unsafe {
        occl_transform_verts_clip_avx512_impl(mat, src, dst, count);
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        occl_transform_verts_clip_scalar_impl(mat, src, dst, count);
    }
}

extern "system" fn occl_transform_verts_clip_avx2(
    mat: *const [f32; 16],
    src: *const [f32; 4],
    dst: *mut [f32; 4],
    count: i32,
) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX2 + FMA is detected at runtime.
    unsafe {
        occl_transform_verts_clip_avx2_impl(mat, src, dst, count);
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        occl_transform_verts_clip_scalar_impl(mat, src, dst, count);
    }
}

extern "system" fn occl_transform_verts_clip_scalar(
    mat: *const [f32; 16],
    src: *const [f32; 4],
    dst: *mut [f32; 4],
    count: i32,
) {
    // SAFETY: ABI-verified portable scalar fallback matching `+0x04DE_A210`.
    unsafe {
        occl_transform_verts_clip_scalar_impl(mat, src, dst, count);
    }
}

// ============================================================================
// Kernel A5: occl_transform_verts_project (+0x04DE_A0F0)
// ============================================================================

/// Portable scalar reference implementation of `+0x04DE_A0F0`.
///
/// Uses IEEE-754 exact `1.0 / p.w` so AVX-512, AVX2, and scalar are 100%
/// bit-exact across all x86-64 vendors (and match retail's 2x Newton-Raphson
/// `vrcpps` to 0..1 ULP for all positive `w`).
pub(crate) unsafe fn occl_transform_verts_project_scalar_impl(
    ctx: *const OcclProjCtx,
    src: *const [f32; 4],
    dst: *mut [f32; 4],
    count: i32,
) {
    if count <= 0 {
        return;
    }
    // SAFETY: Caller supplies valid `OcclProjCtx` and `count` vertices in `src` / `dst`.
    let c = unsafe { &*ctx };
    let c0 = c.mat[0];
    let c1 = c.mat[1];
    let c2 = c.mat[2];
    let c3 = c.mat[3];
    let z_scale = c.z_scale;

    for i in 0..count as usize {
        let v = unsafe { *src.add(i) };
        let mut p = [0.0f32; 4];
        for lane in 0..4 {
            let t0 = fma_f32(v[0], c0[lane], c3[lane]);
            let t1 = fma_f32(v[1], c1[lane], t0);
            p[lane] = fma_f32(v[2], c2[lane], t1);
        }
        let rcp_w = 1.0_f32 / p[3];
        let out = [rcp_w * p[0], rcp_w * p[1], p[2] * z_scale, rcp_w * p[3]];
        unsafe {
            *dst.add(i) = out;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn occl_transform_verts_project_avx2_impl(
    ctx: *const OcclProjCtx,
    src: *const [f32; 4],
    dst: *mut [f32; 4],
    count: i32,
) {
    use std::arch::x86_64::*;

    if count <= 0 {
        return;
    }
    // SAFETY: Caller provides valid `OcclProjCtx` and `count` vertices; AVX2+FMA enabled.
    unsafe {
        let mp = (*ctx).mat.as_ptr() as *const f32;
        let c0_4 = _mm_loadu_ps(mp);
        let c1_4 = _mm_loadu_ps(mp.add(4));
        let c2_4 = _mm_loadu_ps(mp.add(8));
        let c3_4 = _mm_loadu_ps(mp.add(12));
        let z_scale_4 = _mm_set1_ps((*ctx).z_scale);
        let one_4 = _mm_set1_ps(1.0);

        let c0 = _mm256_set_m128(c0_4, c0_4);
        let c1 = _mm256_set_m128(c1_4, c1_4);
        let c2 = _mm256_set_m128(c2_4, c2_4);
        let c3 = _mm256_set_m128(c3_4, c3_4);
        let z_scale = _mm256_set_m128(z_scale_4, z_scale_4);
        let one = _mm256_set1_ps(1.0);

        let n = count as usize;
        let mut i = 0usize;
        while i + 2 <= n {
            let v = _mm256_loadu_ps(src.add(i) as *const f32);
            let x = _mm256_permute_ps::<0x00>(v);
            let y = _mm256_permute_ps::<0x55>(v);
            let z = _mm256_permute_ps::<0xAA>(v);
            let p = _mm256_fmadd_ps(z, c2, _mm256_fmadd_ps(y, c1, _mm256_fmadd_ps(x, c0, c3)));
            let w = _mm256_permute_ps::<0xFF>(p);
            let rcp_w = _mm256_div_ps(one, w);
            let proj = _mm256_mul_ps(rcp_w, p);
            let z_scaled = _mm256_mul_ps(p, z_scale);
            let res = _mm256_blend_ps::<0b0100_0100>(proj, z_scaled);
            _mm256_storeu_ps(dst.add(i) as *mut f32, res);
            i += 2;
        }
        if i < n {
            let v = _mm_loadu_ps(src.add(i) as *const f32);
            let x = _mm_permute_ps::<0x00>(v);
            let y = _mm_permute_ps::<0x55>(v);
            let z = _mm_permute_ps::<0xAA>(v);
            let p = _mm_fmadd_ps(z, c2_4, _mm_fmadd_ps(y, c1_4, _mm_fmadd_ps(x, c0_4, c3_4)));
            let w = _mm_permute_ps::<0xFF>(p);
            let rcp_w = _mm_div_ps(one_4, w);
            let proj = _mm_mul_ps(rcp_w, p);
            let z_scaled = _mm_mul_ps(p, z_scale_4);
            let res = _mm_blend_ps::<0b0100>(proj, z_scaled);
            _mm_storeu_ps(dst.add(i) as *mut f32, res);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
pub(crate) unsafe fn occl_transform_verts_project_avx512_impl(
    ctx: *const OcclProjCtx,
    src: *const [f32; 4],
    dst: *mut [f32; 4],
    count: i32,
) {
    use std::arch::x86_64::*;

    if count <= 0 {
        return;
    }
    // SAFETY: Caller provides valid `OcclProjCtx` and `count` vertices; AVX-512F+VL+FMA enabled.
    unsafe {
        let mp = (*ctx).mat.as_ptr() as *const f32;
        let c0_4 = _mm_loadu_ps(mp);
        let c1_4 = _mm_loadu_ps(mp.add(4));
        let c2_4 = _mm_loadu_ps(mp.add(8));
        let c3_4 = _mm_loadu_ps(mp.add(12));
        let z_scale_s = (*ctx).z_scale;

        let c0 = _mm512_broadcast_f32x4(c0_4);
        let c1 = _mm512_broadcast_f32x4(c1_4);
        let c2 = _mm512_broadcast_f32x4(c2_4);
        let c3 = _mm512_broadcast_f32x4(c3_4);
        let z_scale = _mm512_set1_ps(z_scale_s);
        let one = _mm512_set1_ps(1.0);

        let n = count as usize;
        let mut i = 0usize;
        while i + 4 <= n {
            let v = _mm512_loadu_ps(src.add(i) as *const f32);
            let x = _mm512_permute_ps::<0x00>(v);
            let y = _mm512_permute_ps::<0x55>(v);
            let z = _mm512_permute_ps::<0xAA>(v);
            let p = _mm512_fmadd_ps(z, c2, _mm512_fmadd_ps(y, c1, _mm512_fmadd_ps(x, c0, c3)));
            let w = _mm512_permute_ps::<0xFF>(p);
            let rcp_w = _mm512_div_ps(one, w);
            let proj = _mm512_mul_ps(rcp_w, p);
            // Overwrite lane 2 of each of the 4 vertices with `p.z * z_scale`.
            let res = _mm512_mask_mul_ps(proj, 0x4444, p, z_scale);
            _mm512_storeu_ps(dst.add(i) as *mut f32, res);
            i += 4;
        }
        if i + 2 <= n {
            let v = _mm256_loadu_ps(src.add(i) as *const f32);
            let x = _mm256_permute_ps::<0x00>(v);
            let y = _mm256_permute_ps::<0x55>(v);
            let z = _mm256_permute_ps::<0xAA>(v);
            let p = _mm256_fmadd_ps(
                z,
                _mm512_castps512_ps256(c2),
                _mm256_fmadd_ps(
                    y,
                    _mm512_castps512_ps256(c1),
                    _mm256_fmadd_ps(x, _mm512_castps512_ps256(c0), _mm512_castps512_ps256(c3)),
                ),
            );
            let w = _mm256_permute_ps::<0xFF>(p);
            let rcp_w = _mm256_div_ps(_mm512_castps512_ps256(one), w);
            let proj = _mm256_mul_ps(rcp_w, p);
            let res = _mm256_mask_mul_ps(proj, 0x44, p, _mm512_castps512_ps256(z_scale));
            _mm256_storeu_ps(dst.add(i) as *mut f32, res);
            i += 2;
        }
        if i < n {
            let v = _mm_loadu_ps(src.add(i) as *const f32);
            let x = _mm_permute_ps::<0x00>(v);
            let y = _mm_permute_ps::<0x55>(v);
            let z = _mm_permute_ps::<0xAA>(v);
            let p = _mm_fmadd_ps(z, c2_4, _mm_fmadd_ps(y, c1_4, _mm_fmadd_ps(x, c0_4, c3_4)));
            let w = _mm_permute_ps::<0xFF>(p);
            let rcp_w = _mm_div_ps(_mm512_castps512_ps128(one), w);
            let proj = _mm_mul_ps(rcp_w, p);
            let res = _mm_mask_mul_ps(proj, 0x4, p, _mm512_castps512_ps128(z_scale));
            _mm_storeu_ps(dst.add(i) as *mut f32, res);
        }
    }
}

extern "system" fn occl_transform_verts_project_avx512(
    ctx: *const OcclProjCtx,
    src: *const [f32; 4],
    dst: *mut [f32; 4],
    count: i32,
) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX-512F + VL + FMA is detected at runtime.
    unsafe {
        occl_transform_verts_project_avx512_impl(ctx, src, dst, count);
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        occl_transform_verts_project_scalar_impl(ctx, src, dst, count);
    }
}

extern "system" fn occl_transform_verts_project_avx2(
    ctx: *const OcclProjCtx,
    src: *const [f32; 4],
    dst: *mut [f32; 4],
    count: i32,
) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX2 + FMA is detected at runtime.
    unsafe {
        occl_transform_verts_project_avx2_impl(ctx, src, dst, count);
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        occl_transform_verts_project_scalar_impl(ctx, src, dst, count);
    }
}

extern "system" fn occl_transform_verts_project_scalar(
    ctx: *const OcclProjCtx,
    src: *const [f32; 4],
    dst: *mut [f32; 4],
    count: i32,
) {
    // SAFETY: ABI-verified portable scalar fallback matching `+0x04DE_A0F0`.
    unsafe {
        occl_transform_verts_project_scalar_impl(ctx, src, dst, count);
    }
}

// ============================================================================
// Runtime Hook Installer
// ============================================================================

fn select_hooks(
    tier: CpuTier,
) -> [(&'static str, &'static pegasus_game::hooks::Function, usize); 5] {
    match tier {
        CpuTier::Avx512 => [
            (
                "occl_rasterize_small_tris",
                &OCCL_SMALL_TRIS_FN,
                occl_rasterize_small_tris_avx512 as *const () as usize,
            ),
            (
                "occl_downsample_tile_depth",
                &OCCL_DOWNSAMPLE_FN,
                occl_downsample_tile_depth_avx512 as *const () as usize,
            ),
            (
                "occl_clear_tile_depth",
                &OCCL_CLEAR_TILE_FN,
                occl_clear_tile_depth_avx512 as *const () as usize,
            ),
            (
                "occl_transform_verts_clip",
                &OCCL_XFORM_CLIP_FN,
                occl_transform_verts_clip_avx512 as *const () as usize,
            ),
            (
                "occl_transform_verts_project",
                &OCCL_XFORM_PROJ_FN,
                occl_transform_verts_project_avx512 as *const () as usize,
            ),
        ],
        CpuTier::Avx2 => [
            (
                "occl_rasterize_small_tris",
                &OCCL_SMALL_TRIS_FN,
                occl_rasterize_small_tris_avx2 as *const () as usize,
            ),
            (
                "occl_downsample_tile_depth",
                &OCCL_DOWNSAMPLE_FN,
                occl_downsample_tile_depth_avx2 as *const () as usize,
            ),
            (
                "occl_clear_tile_depth",
                &OCCL_CLEAR_TILE_FN,
                occl_clear_tile_depth_avx2 as *const () as usize,
            ),
            (
                "occl_transform_verts_clip",
                &OCCL_XFORM_CLIP_FN,
                occl_transform_verts_clip_avx2 as *const () as usize,
            ),
            (
                "occl_transform_verts_project",
                &OCCL_XFORM_PROJ_FN,
                occl_transform_verts_project_avx2 as *const () as usize,
            ),
        ],
        CpuTier::Scalar => [
            (
                "occl_rasterize_small_tris",
                &OCCL_SMALL_TRIS_FN,
                occl_rasterize_small_tris_scalar as *const () as usize,
            ),
            (
                "occl_downsample_tile_depth",
                &OCCL_DOWNSAMPLE_FN,
                occl_downsample_tile_depth_scalar as *const () as usize,
            ),
            (
                "occl_clear_tile_depth",
                &OCCL_CLEAR_TILE_FN,
                occl_clear_tile_depth_scalar as *const () as usize,
            ),
            (
                "occl_transform_verts_clip",
                &OCCL_XFORM_CLIP_FN,
                occl_transform_verts_clip_scalar as *const () as usize,
            ),
            (
                "occl_transform_verts_project",
                &OCCL_XFORM_PROJ_FN,
                occl_transform_verts_project_scalar as *const () as usize,
            ),
        ],
    }
}

/// Installs Pass 42 software occlusion SIMD replacements on retail title code.
///
/// Dispatches AVX-512 on AVX-512F+VL+FMA CPUs (Zen 4/5, Xeon/Ice/Rocket Lake),
/// AVX2+FMA on AVX2-only CPUs (Zen 2/3, Intel 12th-15th gen / Arrow Lake), and
/// portable scalar fallback otherwise. Respects both `PEGASUS_RAGE_HOOKS=0`
/// (checked by caller) and `PEGASUS_OCCLUSION_SIMD=0`.
pub fn install(build_hash: &str, img: TitleImage) {
    if build_hash != RETAIL_TITLE_HASH || !occlusion_simd_enabled() {
        return;
    }

    let tier = detect_cpu_tier();
    let hooks = select_hooks(tier);

    let mut installed = 0usize;
    for &(name, func, hook_va) in &hooks {
        // SAFETY: Exact retail build hash verified above, byte-checked whole-instruction
        // prologue, single-threaded boot before title execution begins.
        match unsafe { img.install_replace(func, hook_va) } {
            Ok(()) => {
                installed += 1;
                tracing::info!(
                    kernel = name,
                    tier = ?tier,
                    rva = format_args!("{:#x}", func.rva),
                    "title_hooks: installed Pass 42 occlusion SIMD kernel"
                );
            }
            Err(err) => {
                tracing::warn!(
                    kernel = name,
                    tier = ?tier,
                    rva = format_args!("{:#x}", func.rva),
                    "title_hooks: Pass 42 occlusion SIMD replace failed: {err}"
                );
            }
        }
    }
    tracing::info!(
        installed,
        total = hooks.len(),
        tier = ?tier,
        "title_hooks: Pass 42 software occlusion SIMD setup complete"
    );
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::Path;
    use std::time::Instant;

    use super::*;

    /// Deterministic SplitMix64 PRNG for zero-dependency differential fuzzing.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_u32(&mut self) -> u32 {
            (self.next_u64() >> 32) as u32
        }

        fn next_f32_range(&mut self, lo: f32, hi: f32) -> f32 {
            let unit = (self.next_u32() >> 8) as f32 * (1.0 / ((1u32 << 24) as f32));
            lo + (hi - lo) * unit
        }

        /// Produces normal floats plus edge cases (NaN, ±Inf, ±0.0, subnormals, ±FLT_MAX).
        fn next_edge_f32(&mut self) -> f32 {
            match self.next_u32() & 0x1F {
                0 => 0.0,
                1 => -0.0,
                2 => f32::NAN,
                3 => f32::from_bits(0xFFC0_0001),
                4 => f32::INFINITY,
                5 => f32::NEG_INFINITY,
                6 => POS_FLT_MAX,
                7 => NEG_FLT_MAX,
                8 => f32::from_bits(0x0000_0001),
                9 => f32::from_bits(0x8000_0001),
                10 => 1.0,
                11 => -1.0,
                _ => self.next_f32_range(-200.0, 200.0),
            }
        }
    }

    fn assert_f32_bit_eq(a: f32, b: f32, ctx: &str) {
        if a.is_nan() && b.is_nan() {
            return;
        }
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "f32 bit mismatch ({ctx}): left={a} ({:#010x}) right={b} ({:#010x})",
            a.to_bits(),
            b.to_bits()
        );
    }

    fn assert_slice_bit_eq(a: &[f32], b: &[f32], ctx: &str) {
        assert_eq!(a.len(), b.len(), "len mismatch ({ctx})");
        for (idx, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            if x.is_nan() && y.is_nan() {
                continue;
            }
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "slice mismatch at [{idx}] ({ctx}): left={x} ({:#010x}) right={y} ({:#010x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    #[test]
    fn kill_switch_parsing() {
        assert!(parse_enabled_env(None));
        assert!(parse_enabled_env(Some("")));
        assert!(parse_enabled_env(Some("1")));
        assert!(parse_enabled_env(Some("true")));
        assert!(!parse_enabled_env(Some("0")));
        assert!(!parse_enabled_env(Some(" 0 ")));
        assert!(!parse_enabled_env(Some("off")));
        assert!(!parse_enabled_env(Some("OFF")));
        assert!(!parse_enabled_env(Some("false")));
        assert!(!parse_enabled_env(Some("no")));
    }

    #[test]
    fn raster_tile_edges_stay_in_bounds_after_float_rounding() {
        let mut kernels = vec![
            occl_rasterize_small_tris_scalar_impl
                as unsafe fn(*const u16, u32, *const OcclTri64, *mut f32, *const [f32; 4]),
        ];
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            kernels.push(occl_rasterize_small_tris_avx2_impl);
        }
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma")
        {
            kernels.push(occl_rasterize_small_tris_avx512_impl);
        }
        // At these origins, adding 28 and 20 in f32 rounds up to 32 and 24.
        // Five extra rows contain the original overrun entirely within canaries.
        for origin in [
            [134_217_728.0, 67_108_872.0, 0.0, 0.0],
            [0.0; 4],
            [f32::NAN, 0.0, 0.0, 0.0],
            [0.0, f32::INFINITY, 0.0, 0.0],
        ] {
            for edge in [0.0, 1.0] {
                let tri = OcclTri64 {
                    c: [edge, 1.0, 1.0, 2.0],
                    dx: [0.0; 4],
                    dy: [0.0; 4],
                    bbox: [f32::MAX; 4],
                };
                for &kernel in &kernels {
                    let mut tile = [-1.0; TILE_DEPTH_FLOATS + 5 * 128];
                    // SAFETY: Single valid triangle and index, full tile, features checked above.
                    unsafe {
                        kernel(&0u16, 1, &tri, tile.as_mut_ptr(), &origin);
                    }
                    for (lane, &depth) in tile.iter().enumerate() {
                        let inside = origin[0].is_finite()
                            && origin[1].is_finite()
                            && (20..24).contains(&(lane / 128))
                            && lane % 128 >= 112;
                        let expected = if !inside {
                            -1.0
                        } else if edge == 0.0 {
                            0.0
                        } else {
                            2.0
                        };
                        assert_eq!(
                            depth, expected,
                            "origin {origin:?}, edge {edge}, lane {lane}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn diff_fuzz_a1_small_tris_10k() {
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let has_avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma");

        let mut rng = Rng::new(0xA1_5EED_0042);
        let mut depth_scalar = vec![1.0f32; TILE_DEPTH_FLOATS];
        let mut depth_avx2 = vec![1.0f32; TILE_DEPTH_FLOATS];
        let mut depth_avx512 = vec![1.0f32; TILE_DEPTH_FLOATS];

        // 10,000 randomized differential cases including zero count, degenerate,
        // backface, clip-boundary, NaN/Inf edge equations, and overlapping tris.
        for case in 0..10_000usize {
            let tri_count: u32 = match case {
                0 => 0,
                1 => 1,
                2 => 3,
                3 => 7,
                _ => (rng.next_u32() % 5) + 1,
            };
            let ox = ((rng.next_u32() % 4) * 32) as f32;
            let oy = ((rng.next_u32() % 3) * 24) as f32;
            let tile_origin = [ox, oy, 0.0, 0.0];

            let mut tris = Vec::with_capacity(tri_count as usize + 2);
            let mut indices = Vec::with_capacity(tri_count as usize);
            let edge_case_mode = (case & 7) == 0;
            for t in 0..tri_count {
                let tri = if edge_case_mode {
                    OcclTri64 {
                        c: [
                            rng.next_edge_f32(),
                            rng.next_edge_f32(),
                            rng.next_edge_f32(),
                            rng.next_edge_f32(),
                        ],
                        dy: [
                            rng.next_edge_f32(),
                            rng.next_edge_f32(),
                            rng.next_edge_f32(),
                            rng.next_edge_f32(),
                        ],
                        dx: [
                            rng.next_edge_f32(),
                            rng.next_edge_f32(),
                            rng.next_edge_f32(),
                            rng.next_edge_f32(),
                        ],
                        bbox: [
                            rng.next_edge_f32(),
                            rng.next_edge_f32(),
                            rng.next_edge_f32(),
                            rng.next_edge_f32(),
                        ],
                    }
                } else {
                    let bx = ox + rng.next_f32_range(-4.0, 32.0);
                    let by = oy + rng.next_f32_range(-4.0, 24.0);
                    OcclTri64 {
                        c: [
                            rng.next_f32_range(-40.0, 40.0),
                            rng.next_f32_range(-40.0, 40.0),
                            rng.next_f32_range(-40.0, 40.0),
                            rng.next_f32_range(0.0, 10.0),
                        ],
                        dy: [
                            rng.next_f32_range(-2.0, 2.0),
                            rng.next_f32_range(-2.0, 2.0),
                            rng.next_f32_range(-2.0, 2.0),
                            rng.next_f32_range(-0.1, 0.1),
                        ],
                        dx: [
                            rng.next_f32_range(-2.0, 2.0),
                            rng.next_f32_range(-2.0, 2.0),
                            rng.next_f32_range(-2.0, 2.0),
                            rng.next_f32_range(-0.1, 0.1),
                        ],
                        bbox: [bx, bx + 4.0, by, by + 4.0],
                    }
                };
                tris.push(tri);
                indices.push(t as u16);
            }

            // Reset for every case so high depths cannot mask later edge decisions.
            let fill = if (case & 1) == 0 { 1.0 } else { -0.0 };
            depth_scalar.fill(fill);
            depth_avx2.fill(fill);
            depth_avx512.fill(fill);

            unsafe {
                occl_rasterize_small_tris_scalar_impl(
                    indices.as_ptr(),
                    tri_count,
                    tris.as_ptr(),
                    depth_scalar.as_mut_ptr(),
                    &tile_origin,
                );
                if has_avx2 {
                    occl_rasterize_small_tris_avx2_impl(
                        indices.as_ptr(),
                        tri_count,
                        tris.as_ptr(),
                        depth_avx2.as_mut_ptr(),
                        &tile_origin,
                    );
                }
                if has_avx512 {
                    occl_rasterize_small_tris_avx512_impl(
                        indices.as_ptr(),
                        tri_count,
                        tris.as_ptr(),
                        depth_avx512.as_mut_ptr(),
                        &tile_origin,
                    );
                }
            }

            // Compare before the next case can overwrite a divergent depth.
            if has_avx2 {
                assert_slice_bit_eq(&depth_scalar, &depth_avx2, "A1 scalar vs avx2");
            }
            if has_avx512 {
                assert_slice_bit_eq(&depth_scalar, &depth_avx512, "A1 scalar vs avx512");
            }
        }
    }

    #[test]
    fn diff_fuzz_a2_downsample_10k() {
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let has_avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma");

        let mut rng = Rng::new(0xA2_5EED_0042);
        let mut src = vec![1.0f32; TILE_DEPTH_FLOATS];
        let mut dst_scalar = vec![0.0f32; 12 * 256];
        let mut dst_avx2 = vec![0.0f32; 12 * 256];
        let mut dst_avx512 = vec![0.0f32; 12 * 256];

        // Canary fill outside the 64 written floats per row to verify zero over-writes.
        let canary = f32::from_bits(0xDEAD_BEEF_u32 & 0x7F7F_FFFF);
        dst_scalar.fill(canary);
        dst_avx2.fill(canary);
        dst_avx512.fill(canary);

        for case in 0..10_000usize {
            match case {
                0 => src.fill(1.0), // All cleared (no active quads)
                1 => src.fill(2.5), // All active
                2 => {
                    for (i, slot) in src.iter_mut().enumerate() {
                        *slot = if (i & 3) == 0 {
                            rng.next_edge_f32()
                        } else {
                            rng.next_f32_range(-5.0, 5.0)
                        };
                    }
                }
                _ => {
                    // Mutate 32 random entries per case so 10,000 full-tile runs stay fast
                    // while exercising every row/column/edge-value combination.
                    if (case & 255) == 0 {
                        src.fill(1.0);
                    }
                    for _ in 0..32 {
                        let idx = (rng.next_u32() as usize) % TILE_DEPTH_FLOATS;
                        src[idx] = if (case & 15) == 0 {
                            rng.next_edge_f32()
                        } else {
                            rng.next_f32_range(-2.0, 8.0)
                        };
                    }
                }
            }

            let base_x = if (case & 127) == 0 {
                rng.next_edge_f32()
            } else {
                ((rng.next_u32() % 4) * 16) as f32
            };
            let base_y = if (case & 127) == 0 {
                rng.next_edge_f32()
            } else {
                ((rng.next_u32() % 3) * 12) as f32
            };

            let (mut max_s, mut bnd_s) = ([0.0f32; 4], [0.0f32; 4]);
            let (mut max_2, mut bnd_2) = ([0.0f32; 4], [0.0f32; 4]);
            let (mut max_5, mut bnd_5) = ([0.0f32; 4], [0.0f32; 4]);

            unsafe {
                occl_downsample_tile_depth_scalar_impl(
                    &mut max_s,
                    src.as_ptr(),
                    base_x,
                    base_y,
                    dst_scalar.as_mut_ptr(),
                    &mut bnd_s,
                );
                if has_avx2 {
                    occl_downsample_tile_depth_avx2_impl(
                        &mut max_2,
                        src.as_ptr(),
                        base_x,
                        base_y,
                        dst_avx2.as_mut_ptr(),
                        &mut bnd_2,
                    );
                }
                if has_avx512 {
                    occl_downsample_tile_depth_avx512_impl(
                        &mut max_5,
                        src.as_ptr(),
                        base_x,
                        base_y,
                        dst_avx512.as_mut_ptr(),
                        &mut bnd_5,
                    );
                }
            }

            for row in dst_scalar.chunks_exact(256) {
                assert!(
                    row[64..].iter().all(|&d| d == canary),
                    "A2 padding (case {case})"
                );
            }
            if has_avx2 {
                assert_slice_bit_eq(&max_s, &max_2, "A2 max_depth scalar vs avx2");
                assert_slice_bit_eq(&bnd_s, &bnd_2, "A2 bounds scalar vs avx2");
                assert_slice_bit_eq(&dst_scalar, &dst_avx2, "A2 hiz scalar vs avx2");
            }
            if has_avx512 {
                assert_slice_bit_eq(&max_s, &max_5, "A2 max_depth scalar vs avx512");
                assert_slice_bit_eq(&bnd_s, &bnd_5, "A2 bounds scalar vs avx512");
                assert_slice_bit_eq(&dst_scalar, &dst_avx512, "A2 hiz scalar vs avx512");
            }
        }
    }

    #[test]
    fn diff_fuzz_a3_clear_tile_10k() {
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let has_avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma");

        let mut rng = Rng::new(0xA3_5EED_0042);
        let canary = f32::from_bits(0x1357_9BDF);
        let mut buf_s = vec![canary; TILE_DEPTH_FLOATS + 16];
        let mut buf_2 = vec![canary; TILE_DEPTH_FLOATS + 16];
        let mut buf_5 = vec![canary; TILE_DEPTH_FLOATS + 16];

        for _ in 0..10_000usize {
            let val = [
                rng.next_edge_f32(),
                rng.next_edge_f32(),
                rng.next_edge_f32(),
                rng.next_edge_f32(),
            ];
            unsafe {
                occl_clear_tile_depth_scalar_impl(buf_s.as_mut_ptr(), &val);
                if has_avx2 {
                    occl_clear_tile_depth_avx2_impl(buf_2.as_mut_ptr(), &val);
                }
                if has_avx512 {
                    occl_clear_tile_depth_avx512_impl(buf_5.as_mut_ptr(), &val);
                }
            }
            if has_avx2 {
                assert_slice_bit_eq(&buf_s, &buf_2, "A3 scalar vs avx2");
            }
            if has_avx512 {
                assert_slice_bit_eq(&buf_s, &buf_5, "A3 scalar vs avx512");
            }
            // Trailing canary untouched.
            for lane in TILE_DEPTH_FLOATS..TILE_DEPTH_FLOATS + 16 {
                assert_f32_bit_eq(buf_s[lane], canary, "A3 canary scalar");
                if has_avx2 {
                    assert_f32_bit_eq(buf_2[lane], canary, "A3 canary avx2");
                }
                if has_avx512 {
                    assert_f32_bit_eq(buf_5[lane], canary, "A3 canary avx512");
                }
            }
        }
    }

    #[test]
    fn diff_fuzz_a4_transform_verts_clip_10k() {
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let has_avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma");

        let mut rng = Rng::new(0xA4_5EED_0042);
        let canary = [f32::from_bits(0x3141_5926); 4];

        for case in 0..10_000usize {
            let count: i32 = match case {
                0 => -5,
                1 => 0,
                2 => 1,
                3 => 2,
                4 => 3,
                5 => 4,
                6 => 5,
                7 => 7,
                8 => 15,
                9 => 17,
                _ => (rng.next_u32() % 23) as i32,
            };
            let n = count.max(0) as usize;
            let mut mat = [0.0f32; 16];
            for m in &mut mat {
                *m = if (case & 15) == 0 {
                    rng.next_edge_f32()
                } else {
                    rng.next_f32_range(-10.0, 10.0)
                };
            }
            let mut src = Vec::with_capacity(n);
            for _ in 0..n {
                src.push([
                    if (case & 15) == 0 {
                        rng.next_edge_f32()
                    } else {
                        rng.next_f32_range(-100.0, 100.0)
                    },
                    rng.next_f32_range(-100.0, 100.0),
                    rng.next_f32_range(-100.0, 100.0),
                    rng.next_edge_f32(),
                ]);
            }
            let mut dst_s = vec![canary; n + 4];
            let mut dst_2 = vec![canary; n + 4];
            let mut dst_5 = vec![canary; n + 4];

            unsafe {
                occl_transform_verts_clip_scalar_impl(
                    &mat,
                    src.as_ptr(),
                    dst_s.as_mut_ptr(),
                    count,
                );
                if has_avx2 {
                    occl_transform_verts_clip_avx2_impl(
                        &mat,
                        src.as_ptr(),
                        dst_2.as_mut_ptr(),
                        count,
                    );
                }
                if has_avx512 {
                    occl_transform_verts_clip_avx512_impl(
                        &mat,
                        src.as_ptr(),
                        dst_5.as_mut_ptr(),
                        count,
                    );
                }
            }

            for i in 0..n + 4 {
                if has_avx2 {
                    assert_slice_bit_eq(&dst_s[i], &dst_2[i], "A4 scalar vs avx2");
                }
                if has_avx512 {
                    assert_slice_bit_eq(&dst_s[i], &dst_5[i], "A4 scalar vs avx512");
                }
            }
        }
    }

    #[test]
    fn diff_fuzz_a5_transform_verts_project_10k() {
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let has_avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma");

        let mut rng = Rng::new(0xA5_5EED_0042);
        let canary = [f32::from_bits(0x2718_2818); 4];

        for case in 0..10_000usize {
            let count: i32 = match case {
                0 => -3,
                1 => 0,
                2 => 1,
                3 => 2,
                4 => 3,
                5 => 4,
                6 => 5,
                7 => 7,
                8 => 15,
                9 => 17,
                _ => (rng.next_u32() % 23) as i32,
            };
            let n = count.max(0) as usize;
            let mut mat = [[0.0f32; 4]; 4];
            for col in &mut mat {
                for m in col {
                    *m = if (case & 15) == 0 {
                        rng.next_edge_f32()
                    } else {
                        rng.next_f32_range(-10.0, 10.0)
                    };
                }
            }
            let ctx = OcclProjCtx {
                mat,
                _reserved: [0u8; 0x2C],
                z_scale: if (case & 15) == 0 {
                    rng.next_edge_f32()
                } else {
                    rng.next_f32_range(0.01, 4.0)
                },
            };

            let mut src = Vec::with_capacity(n);
            for _ in 0..n {
                src.push([
                    rng.next_f32_range(-100.0, 100.0),
                    rng.next_f32_range(-100.0, 100.0),
                    if (case & 15) == 0 {
                        rng.next_edge_f32()
                    } else {
                        rng.next_f32_range(0.5, 500.0)
                    },
                    1.0,
                ]);
            }
            let mut dst_s = vec![canary; n + 4];
            let mut dst_2 = vec![canary; n + 4];
            let mut dst_5 = vec![canary; n + 4];

            unsafe {
                occl_transform_verts_project_scalar_impl(
                    &ctx,
                    src.as_ptr(),
                    dst_s.as_mut_ptr(),
                    count,
                );
                if has_avx2 {
                    occl_transform_verts_project_avx2_impl(
                        &ctx,
                        src.as_ptr(),
                        dst_2.as_mut_ptr(),
                        count,
                    );
                }
                if has_avx512 {
                    occl_transform_verts_project_avx512_impl(
                        &ctx,
                        src.as_ptr(),
                        dst_5.as_mut_ptr(),
                        count,
                    );
                }
            }

            for i in 0..n + 4 {
                if has_avx2 {
                    assert_slice_bit_eq(&dst_s[i], &dst_2[i], "A5 scalar vs avx2");
                }
                if has_avx512 {
                    assert_slice_bit_eq(&dst_s[i], &dst_5[i], "A5 scalar vs avx512");
                }
            }
        }
    }

    #[test]
    fn retail_pe_prologue_bytes_verified() {
        let Ok(raw_path) = std::env::var("PEGASUS_RETAIL_EXE") else {
            // Skips cleanly when PEGASUS_RETAIL_EXE is not configured.
            return;
        };
        let exe_path = Path::new(&raw_path);
        if !exe_path.exists() {
            return;
        }
        let mut f = File::open(exe_path).expect("open retail exe");
        // Retail `.text` section maps VA 0x1000 -> raw file offset 0x400 (delta = 0xC00).
        const TEXT_RVA_TO_FILE_DELTA: u64 = 0x0C00;
        let targets: &[(&str, &pegasus_game::hooks::Function)] = &[
            ("A1_small_tris", &OCCL_SMALL_TRIS_FN),
            ("A2_downsample", &OCCL_DOWNSAMPLE_FN),
            ("A3_clear_tile", &OCCL_CLEAR_TILE_FN),
            ("A4_xform_clip", &OCCL_XFORM_CLIP_FN),
            ("A5_xform_proj", &OCCL_XFORM_PROJ_FN),
        ];
        for &(name, func) in targets {
            let file_off = (func.rva as u64) - TEXT_RVA_TO_FILE_DELTA;
            f.seek(SeekFrom::Start(file_off)).expect("seek retail exe");
            let mut got = vec![0u8; func.entry.len()];
            f.read_exact(&mut got).expect("read prologue bytes");
            assert_eq!(
                got.as_slice(),
                func.entry,
                "retail prologue mismatch for {name} at RVA {:#x}",
                func.rva
            );
        }
    }

    #[test]
    fn microbench_occlusion_simd_tiers() {
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let has_avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma");

        let mut rng = Rng::new(0xBEEF_0042);

        // A1 benchmark: 256 small triangles x 200 iterations.
        let mut tris = Vec::with_capacity(256);
        let mut indices = Vec::with_capacity(256);
        for i in 0..256u16 {
            let bx = rng.next_f32_range(0.0, 28.0);
            let by = rng.next_f32_range(0.0, 20.0);
            tris.push(OcclTri64 {
                c: [1.0, 1.0, 1.0, 2.0],
                dy: [0.25, -0.25, 0.1, 0.01],
                dx: [0.25, 0.1, -0.25, 0.01],
                bbox: [bx, bx + 4.0, by, by + 4.0],
            });
            indices.push(i);
        }
        let tile_origin = [0.0f32; 4];
        let mut depth = vec![1.0f32; TILE_DEPTH_FLOATS];

        let t0 = Instant::now();
        for _ in 0..200 {
            unsafe {
                occl_rasterize_small_tris_scalar_impl(
                    indices.as_ptr(),
                    256,
                    tris.as_ptr(),
                    depth.as_mut_ptr(),
                    &tile_origin,
                );
            }
        }
        let a1_scalar_ns = t0.elapsed().as_nanos() as f64 / 200.0;

        let a1_avx2_ns = if has_avx2 {
            let t = Instant::now();
            for _ in 0..200 {
                unsafe {
                    occl_rasterize_small_tris_avx2_impl(
                        indices.as_ptr(),
                        256,
                        tris.as_ptr(),
                        depth.as_mut_ptr(),
                        &tile_origin,
                    );
                }
            }
            t.elapsed().as_nanos() as f64 / 200.0
        } else {
            a1_scalar_ns
        };

        let a1_avx512_ns = if has_avx512 {
            let t = Instant::now();
            for _ in 0..200 {
                unsafe {
                    occl_rasterize_small_tris_avx512_impl(
                        indices.as_ptr(),
                        256,
                        tris.as_ptr(),
                        depth.as_mut_ptr(),
                        &tile_origin,
                    );
                }
            }
            t.elapsed().as_nanos() as f64 / 200.0
        } else {
            a1_avx2_ns
        };

        // A2 benchmark: 1000 tile downsamples.
        let mut hiz = vec![0.0f32; 12 * 256];
        let (mut m4, mut b4) = ([0.0f32; 4], [0.0f32; 4]);
        let t0 = Instant::now();
        for _ in 0..1000 {
            unsafe {
                occl_downsample_tile_depth_scalar_impl(
                    &mut m4,
                    depth.as_ptr(),
                    0.0,
                    0.0,
                    hiz.as_mut_ptr(),
                    &mut b4,
                );
            }
        }
        let a2_scalar_ns = t0.elapsed().as_nanos() as f64 / 1000.0;
        let a2_avx2_ns = if has_avx2 {
            let t = Instant::now();
            for _ in 0..1000 {
                unsafe {
                    occl_downsample_tile_depth_avx2_impl(
                        &mut m4,
                        depth.as_ptr(),
                        0.0,
                        0.0,
                        hiz.as_mut_ptr(),
                        &mut b4,
                    );
                }
            }
            t.elapsed().as_nanos() as f64 / 1000.0
        } else {
            a2_scalar_ns
        };
        let a2_avx512_ns = if has_avx512 {
            let t = Instant::now();
            for _ in 0..1000 {
                unsafe {
                    occl_downsample_tile_depth_avx512_impl(
                        &mut m4,
                        depth.as_ptr(),
                        0.0,
                        0.0,
                        hiz.as_mut_ptr(),
                        &mut b4,
                    );
                }
            }
            t.elapsed().as_nanos() as f64 / 1000.0
        } else {
            a2_avx2_ns
        };

        // A3 benchmark: 12 KiB tile clear x 10,000 iterations.
        let clear_val = [1.0f32; 4];
        let t0 = Instant::now();
        for _ in 0..10_000 {
            unsafe {
                occl_clear_tile_depth_scalar_impl(depth.as_mut_ptr(), &clear_val);
            }
        }
        let a3_scalar_ns = t0.elapsed().as_nanos() as f64 / 10_000.0;
        let a3_avx2_ns = if has_avx2 {
            let t = Instant::now();
            for _ in 0..10_000 {
                unsafe {
                    occl_clear_tile_depth_avx2_impl(depth.as_mut_ptr(), &clear_val);
                }
            }
            t.elapsed().as_nanos() as f64 / 10_000.0
        } else {
            a3_scalar_ns
        };
        let a3_avx512_ns = if has_avx512 {
            let t = Instant::now();
            for _ in 0..10_000 {
                unsafe {
                    occl_clear_tile_depth_avx512_impl(depth.as_mut_ptr(), &clear_val);
                }
            }
            t.elapsed().as_nanos() as f64 / 10_000.0
        } else {
            a3_avx2_ns
        };

        // A4 + A5 benchmark: 512 vertices x 2000 iterations.
        let ctx = OcclProjCtx {
            mat: [
                [1.2, 0.0, 0.0, 0.0],
                [0.0, 1.5, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 0.1, 1.0],
            ],
            _reserved: [0u8; 0x2C],
            z_scale: 0.5,
        };
        let flat_mat: [f32; 16] = [
            1.2, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.1, 1.0,
        ];
        let src_v = vec![[1.0f32, 2.0, 10.0, 1.0]; 512];
        let mut dst_v = vec![[0.0f32; 4]; 512];

        let t0 = Instant::now();
        for _ in 0..2000 {
            unsafe {
                occl_transform_verts_clip_scalar_impl(
                    &flat_mat,
                    src_v.as_ptr(),
                    dst_v.as_mut_ptr(),
                    512,
                );
            }
        }
        let a4_scalar_ns = t0.elapsed().as_nanos() as f64 / 2000.0;
        let a4_avx2_ns = if has_avx2 {
            let t = Instant::now();
            for _ in 0..2000 {
                unsafe {
                    occl_transform_verts_clip_avx2_impl(
                        &flat_mat,
                        src_v.as_ptr(),
                        dst_v.as_mut_ptr(),
                        512,
                    );
                }
            }
            t.elapsed().as_nanos() as f64 / 2000.0
        } else {
            a4_scalar_ns
        };
        let a4_avx512_ns = if has_avx512 {
            let t = Instant::now();
            for _ in 0..2000 {
                unsafe {
                    occl_transform_verts_clip_avx512_impl(
                        &flat_mat,
                        src_v.as_ptr(),
                        dst_v.as_mut_ptr(),
                        512,
                    );
                }
            }
            t.elapsed().as_nanos() as f64 / 2000.0
        } else {
            a4_avx2_ns
        };

        let t0 = Instant::now();
        for _ in 0..2000 {
            unsafe {
                occl_transform_verts_project_scalar_impl(
                    &ctx,
                    src_v.as_ptr(),
                    dst_v.as_mut_ptr(),
                    512,
                );
            }
        }
        let a5_scalar_ns = t0.elapsed().as_nanos() as f64 / 2000.0;
        let a5_avx2_ns = if has_avx2 {
            let t = Instant::now();
            for _ in 0..2000 {
                unsafe {
                    occl_transform_verts_project_avx2_impl(
                        &ctx,
                        src_v.as_ptr(),
                        dst_v.as_mut_ptr(),
                        512,
                    );
                }
            }
            t.elapsed().as_nanos() as f64 / 2000.0
        } else {
            a5_scalar_ns
        };
        let a5_avx512_ns = if has_avx512 {
            let t = Instant::now();
            for _ in 0..2000 {
                unsafe {
                    occl_transform_verts_project_avx512_impl(
                        &ctx,
                        src_v.as_ptr(),
                        dst_v.as_mut_ptr(),
                        512,
                    );
                }
            }
            t.elapsed().as_nanos() as f64 / 2000.0
        } else {
            a5_avx2_ns
        };

        std::hint::black_box((depth[0], hiz[0], dst_v[0], m4, b4));
        eprintln!(
            "[P42-BENCH occlusion] \
             A1(256 tris): scalar={a1_scalar_ns:.0}ns avx2={a1_avx2_ns:.0}ns avx512={a1_avx512_ns:.0}ns | \
             A2(tile): scalar={a2_scalar_ns:.0}ns avx2={a2_avx2_ns:.0}ns avx512={a2_avx512_ns:.0}ns | \
             A3(12KiB): scalar={a3_scalar_ns:.0}ns avx2={a3_avx2_ns:.0}ns avx512={a3_avx512_ns:.0}ns | \
             A4(512 clip): scalar={a4_scalar_ns:.0}ns avx2={a4_avx2_ns:.0}ns avx512={a4_avx512_ns:.0}ns | \
             A5(512 proj): scalar={a5_scalar_ns:.0}ns avx2={a5_avx2_ns:.0}ns avx512={a5_avx512_ns:.0}ns"
        );
    }

    #[test]
    fn tier_table_covers_all_five_kernels() {
        for tier in [CpuTier::Avx512, CpuTier::Avx2, CpuTier::Scalar] {
            let hooks = select_hooks(tier);
            assert_eq!(hooks.len(), 5);
            for &(_, _, addr) in &hooks {
                assert_ne!(addr, 0);
            }
        }
    }
}
