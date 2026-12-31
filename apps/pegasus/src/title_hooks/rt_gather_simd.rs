//! Pass 42 — Clean-room multi-CPU vectorized (AVX-512 / AVX2+FMA / scalar)
//! spatial scene gather & bounding-sphere/capsule culling kernels for retail
//! `game_scarlett_master.exe`.
//!
//! Independently reverse-engineered directly from retail `.text` (build BLAKE3
//! `b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93`). Every
//! target below is a verified zero-call leaf kernel with a single retail caller,
//! standard Win64 ABI, and exact byte-verified prologue:
//! - `+0x0298_7E60` (`gather_capsule_sphere_cull`): 8-wide line-segment/capsule
//!   to bounding-sphere SoA8 gather+compact sibling of Pass 4's `sphere_cull`
//!   (`+0x054C_03E0`); upgraded to 16-wide AVX-512 hardware `vpcompressd` /
//!   `vcompressps` (and zero-overwrite AVX2+FMA).
//! - `+0x055B_6100` (`gather_component_soa4_sphere_cull`): component-table SoA4
//!   sphere gather+compact (upgrades 4-wide SSE to 16-wide AVX-512 / 8-wide AVX2).
//! - `+0x055C_01F0` (`gather_global_soa4_sphere_cull`): global component-table
//!   (`title+0x099A_9FB0`) SoA4 sphere gather+compact (upgrades 4-wide SSE to
//!   16-wide AVX-512 / 8-wide AVX2).
//! - `+0x051F_9AE0` (`gather_soa4_sphere_indices`): pointer-table SoA4 sphere
//!   index-only gather+compact (upgrades 4-wide SSE to 16-wide AVX-512 / 8-wide AVX2).
//!
//! Outer orchestrators (`phase_78` `+0x016E_F290` / `+0x0326_0DB0` / `+0x0326_1FD0`,
//! global hash mutator `+0x0326_C790`, master visibility scan `+0x0009_6F50`)
//! invoke dozens of TLS/allocator/virtual helpers and remain untouched.
//!
//! Kill-switches:
//! - `PEGASUS_RT_GATHER_SIMD=0` (or `off`/`false`/`no`) disables this module.
//! - `PEGASUS_RAGE_HOOKS=0` disables all Pass 4 / Pass 42 RAGE SIMD hooks.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::occlusion_simd::{CpuTier, detect_cpu_tier};
use crate::title_mem::TitleImage;

const RETAIL_TITLE_HASH: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Retail global `ComponentTableView` RVA read by `+0x055C_01F0`:
/// - `+0x099A_9FB8`: `columns` (`table + 0x08`)
/// - `+0x099A_9FC0..0x099A_9FC4`: `count/x/y/z/r2` column indices (`table + 0x10..0x14`)
const GLOBAL_SOA4_TABLE_RVA: usize = 0x099A_9FB0;

static GLOBAL_SOA4_TABLE_ADDR: AtomicUsize = AtomicUsize::new(0);

fn parse_enabled_env(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_none_or(|val| {
        val != "0"
            && !val.eq_ignore_ascii_case("off")
            && !val.eq_ignore_ascii_case("false")
            && !val.eq_ignore_ascii_case("no")
    })
}

/// Kill-switch for Pass 42 RT/spatial scene gather SIMD replacements. Defaults
/// to enabled; set `PEGASUS_RT_GATHER_SIMD=0` (or `off`) to keep stock code.
#[inline]
pub fn rt_gather_simd_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_RT_GATHER_SIMD");
        let active = parse_enabled_env(raw.as_deref().and_then(|v| v.to_str()));
        tracing::info!(
            active,
            "perf: Pass 42 RT/spatial scene gather SIMD kernels (PEGASUS_RT_GATHER_SIMD)"
        );
        active
    })
}

// === Retail ABI Layouts & Verified Target Descriptors ===

/// 8-wide SoA bounding-sphere header passed in `r9` to `+0x0298_7E60`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct SphereSoA8 {
    pub count: i32,
    pub _pad: u32,
    pub xs: *const f32,
    pub ys: *const f32,
    pub zs: *const f32,
    pub r2s: *const f32,
}

/// 40-byte (`0x28`) column descriptor inside a RAGE spatial component table.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ComponentColumn {
    pub _pad0: u32,
    pub stride_a: u32,
    pub data: *const f32,
    pub _pad1: u32,
    pub count_b: u32,
    pub _pad2: [u8; 0x10],
}

/// Spatial component table view passed in `r9` to `+0x055B_6100` and located
/// statically at `title + 0x099A_9FB0` for `+0x055C_01F0`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ComponentTableView {
    pub _reserved: usize,
    pub columns: *const ComponentColumn,
    pub count_col_idx: u8,
    pub x_col_idx: u8,
    pub y_col_idx: u8,
    pub z_col_idx: u8,
    pub r2_col_idx: u8,
    pub _pad: [u8; 3],
}

/// 64-byte pointer-table SoA4 descriptor passed as 5th arg to `+0x051F_9AE0`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpherePtrSoA4 {
    pub _pad0: usize,
    pub xs: *const f32,
    pub _pad1: usize,
    pub ys: *const f32,
    pub _pad2: usize,
    pub zs: *const f32,
    pub _pad3: usize,
    pub r2s: *const f32,
}

const _GATHER_ABI_CHECKS: () = {
    assert!(std::mem::size_of::<SphereSoA8>() == 0x28);
    assert!(std::mem::offset_of!(SphereSoA8, count) == 0x00);
    assert!(std::mem::offset_of!(SphereSoA8, xs) == 0x08);
    assert!(std::mem::offset_of!(SphereSoA8, ys) == 0x10);
    assert!(std::mem::offset_of!(SphereSoA8, zs) == 0x18);
    assert!(std::mem::offset_of!(SphereSoA8, r2s) == 0x20);

    assert!(std::mem::size_of::<ComponentColumn>() == 0x28);
    assert!(std::mem::offset_of!(ComponentColumn, stride_a) == 0x04);
    assert!(std::mem::offset_of!(ComponentColumn, data) == 0x08);
    assert!(std::mem::offset_of!(ComponentColumn, count_b) == 0x14);

    assert!(std::mem::offset_of!(ComponentTableView, columns) == 0x08);
    assert!(std::mem::offset_of!(ComponentTableView, count_col_idx) == 0x10);
    assert!(std::mem::offset_of!(ComponentTableView, x_col_idx) == 0x11);
    assert!(std::mem::offset_of!(ComponentTableView, y_col_idx) == 0x12);
    assert!(std::mem::offset_of!(ComponentTableView, z_col_idx) == 0x13);
    assert!(std::mem::offset_of!(ComponentTableView, r2_col_idx) == 0x14);

    assert!(std::mem::size_of::<SpherePtrSoA4>() == 0x40);
    assert!(std::mem::offset_of!(SpherePtrSoA4, xs) == 0x08);
    assert!(std::mem::offset_of!(SpherePtrSoA4, ys) == 0x18);
    assert!(std::mem::offset_of!(SpherePtrSoA4, zs) == 0x28);
    assert!(std::mem::offset_of!(SpherePtrSoA4, r2s) == 0x38);
};

/// `gather_capsule_sphere_cull` at `+0x0298_7E60` (633 B, 0 calls, 1 caller `+0x023D_435E`).
const GATHER_CAPSULE_SPHERE_FN: pegasus_game::hooks::Function = pegasus_game::hooks::Function {
    rva: 0x0298_7E60,
    entry: &[
        0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xC0, 0x00, 0x00, 0x00,
    ],
    rip_fixups: &[],
};

/// `gather_component_soa4_sphere_cull` at `+0x055B_6100` (499 B, 0 calls, 1 caller `+0x02BF_D57D`).
const GATHER_COMP_SOA4_FN: pegasus_game::hooks::Function = pegasus_game::hooks::Function {
    rva: 0x055B_6100,
    entry: &[
        0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30, 0xC5, 0x79, 0x7F, 0x44,
        0x24, 0x20,
    ],
    rip_fixups: &[],
};

/// `gather_global_soa4_sphere_cull` at `+0x055C_01F0` (515 B, 0 calls, 1 caller `+0x011C_3603`).
const GATHER_GLOBAL_SOA4_FN: pegasus_game::hooks::Function = pegasus_game::hooks::Function {
    rva: 0x055C_01F0,
    entry: &[
        0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30, 0xC5, 0x79, 0x7F, 0x44,
        0x24, 0x20,
    ],
    rip_fixups: &[],
};

/// `gather_soa4_sphere_indices` at `+0x051F_9AE0` (263 B, 0 calls, 1 caller `+0x0034_2F62`).
const GATHER_IDX_SOA4_FN: pegasus_game::hooks::Function = pegasus_game::hooks::Function {
    rva: 0x051F_9AE0,
    entry: &[
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x38, 0xC5, 0x78, 0x29, 0x44, 0x24, 0x20,
    ],
    rip_fixups: &[],
};

// === Clean-Room Compile-Time AVX2 Compaction Tables ===

#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct Compress8Lut([[i32; 8]; 256]);

#[cfg(target_arch = "x86_64")]
const fn build_compress8_lut() -> Compress8Lut {
    let mut table = [[0i32; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut dst = 0usize;
        let mut lane = 0usize;
        while lane < 8 {
            if (mask & (1 << lane)) != 0 {
                table[mask][dst] = lane as i32;
                dst += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    Compress8Lut(table)
}

#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct Prefix8Masks([[i32; 8]; 9]);

#[cfg(target_arch = "x86_64")]
const fn build_prefix8_masks() -> Prefix8Masks {
    let mut table = [[0i32; 8]; 9];
    let mut k = 0usize;
    while k <= 8 {
        let mut lane = 0usize;
        while lane < k {
            table[k][lane] = -1;
            lane += 1;
        }
        k += 1;
    }
    Prefix8Masks(table)
}

#[cfg(target_arch = "x86_64")]
static AVX2_COMPRESS8_LUT: Compress8Lut = build_compress8_lut();

#[cfg(target_arch = "x86_64")]
static AVX2_PREFIX8_MASK: Prefix8Masks = build_prefix8_masks();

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
fn fnmsub_f32(a: f32, b: f32, c: f32) -> f32 {
    (-a).mul_add(b, -c)
}

/// Precomputes segment direction and inverse squared length for `+0x0298_7E60`.
///
/// Matches retail's degenerate `len2 == 0.0 -> NaN -> clamped t == 0.0` behavior
/// while avoiding vendor-dependent `vrcpps` rounding differences across CPUs.
#[inline(always)]
fn capsule_segment_params(p0: [f32; 4], p1: [f32; 4]) -> ([f32; 3], [f32; 3]) {
    let seg = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let len2 = (seg[0] * seg[0] + seg[1] * seg[1]) + seg[2] * seg[2];
    let inv_len2 = if len2 == 0.0 {
        f32::NAN
    } else {
        1.0_f32 / len2
    };
    let inv_seg = [inv_len2 * seg[0], inv_len2 * seg[1], inv_len2 * seg[2]];
    (seg, inv_seg)
}

/// Resolves SoA4 pointers and element count from a `ComponentTableView`.
#[inline(always)]
unsafe fn resolve_component_table(
    table: *const ComponentTableView,
) -> (i32, *const f32, *const f32, *const f32, *const f32) {
    // SAFETY: Caller supplies a valid `ComponentTableView` pointer.
    let view = unsafe { &*table };
    let cols = view.columns;

    let resolve_ptr = |idx: u8| -> *const f32 {
        if idx == 0xFF {
            std::ptr::null()
        } else {
            // SAFETY: Non-sentinel column index addresses `view.columns[idx]`.
            unsafe { (*cols.add(idx as usize)).data }
        }
    };

    let xs = resolve_ptr(view.x_col_idx);
    let ys = resolve_ptr(view.y_col_idx);
    let zs = resolve_ptr(view.z_col_idx);
    let r2s = resolve_ptr(view.r2_col_idx);
    let count = if view.count_col_idx == 0xFF {
        0i32
    } else {
        // SAFETY: Non-sentinel count column index addresses `view.columns[idx]`.
        let col = unsafe { &*cols.add(view.count_col_idx as usize) };
        ((u64::from(col.stride_a).wrapping_mul(u64::from(col.count_b))) >> 2) as i32
    };
    (count, xs, ys, zs, r2s)
}

// ============================================================================
// Kernel B1: gather_capsule_sphere_cull (+0x0298_7E60)
// ============================================================================

/// Portable scalar reference implementation of `+0x0298_7E60`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gather_capsule_sphere_cull_scalar_impl(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    soa: *const SphereSoA8,
    start_chunk: u32,
    end_chunk: u32,
    seg_start: *const [f32; 4],
    seg_end: *const [f32; 4],
) -> u32 {
    if start_chunk >= end_chunk {
        return out_count;
    }
    // SAFETY: Caller supplies valid SoA8 header, segment endpoints, and outputs.
    let hdr = unsafe { &*soa };
    let p0 = unsafe { *seg_start };
    let p1 = unsafe { *seg_end };
    let (seg, inv_seg) = capsule_segment_params(p0, p1);

    let mut out = out_count as usize;
    let total_chunks = (end_chunk - start_chunk) as usize;
    let base_elem = (start_chunk as usize) * 8;
    let base_idx = start_chunk.wrapping_mul(8);

    for k in 0..(total_chunks * 8) {
        let elem = base_elem + k;
        let idx = base_idx.wrapping_add(k as u32) as i32;
        // SAFETY: Caller guarantees arrays span `start_chunk..end_chunk` chunks of 8 floats.
        let (vx, vy, vz, vr2) = unsafe {
            (
                *hdr.xs.add(elem),
                *hdr.ys.add(elem),
                *hdr.zs.add(elem),
                *hdr.r2s.add(elem),
            )
        };

        let dot0 = (vx - p0[0]) * inv_seg[0];
        let dot1 = fma_f32(vy - p0[1], inv_seg[1], dot0);
        let t_raw = fma_f32(vz - p0[2], inv_seg[2], dot1);
        let t = x86_min_f32(x86_max_f32(t_raw, 0.0), 1.0);

        let cx = vx + fnmsub_f32(seg[0], t, p0[0]);
        let cy = vy + fnmsub_f32(seg[1], t, p0[1]);
        let cz = vz + fnmsub_f32(seg[2], t, p0[2]);
        // Retail FMA order (`14298800c..01b`): `cy*cy` first, then `cx*cx`, then `cz*cz`.
        let d2 = fma_f32(cz, cz, fma_f32(cx, cx, cy * cy));

        if d2 <= vr2 && hdr.count > idx {
            unsafe {
                *out_indices.add(out) = idx as u32;
                *out_dist2.add(out) = d2;
            }
            out += 1;
        }
    }
    out as u32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gather_capsule_sphere_cull_avx2_impl(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    soa: *const SphereSoA8,
    start_chunk: u32,
    end_chunk: u32,
    seg_start: *const [f32; 4],
    seg_end: *const [f32; 4],
) -> u32 {
    use std::arch::x86_64::*;

    if start_chunk >= end_chunk {
        return out_count;
    }
    // SAFETY: Caller supplies valid SoA8 header, segment endpoints, and outputs; AVX2+FMA enabled.
    unsafe {
        let hdr = &*soa;
        let p0 = *seg_start;
        let p1 = *seg_end;
        let (seg, inv_seg) = capsule_segment_params(p0, p1);

        let vp0x = _mm256_set1_ps(p0[0]);
        let vp0y = _mm256_set1_ps(p0[1]);
        let vp0z = _mm256_set1_ps(p0[2]);
        let vsegx = _mm256_set1_ps(seg[0]);
        let vsegy = _mm256_set1_ps(seg[1]);
        let vsegz = _mm256_set1_ps(seg[2]);
        let vinvx = _mm256_set1_ps(inv_seg[0]);
        let vinvy = _mm256_set1_ps(inv_seg[1]);
        let vinvz = _mm256_set1_ps(inv_seg[2]);
        let vzero = _mm256_setzero_ps();
        let vone = _mm256_set1_ps(1.0);
        let vcount = _mm256_set1_epi32(hdr.count);
        let step8 = _mm256_set1_epi32(8);
        let base_idx = start_chunk.wrapping_mul(8) as i32;
        let mut vidx = _mm256_add_epi32(
            _mm256_set1_epi32(base_idx),
            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
        );

        let mut out = out_count as usize;
        for chunk in (start_chunk as usize)..(end_chunk as usize) {
            let elem = chunk * 8;
            let vx = _mm256_loadu_ps(hdr.xs.add(elem));
            let vy = _mm256_loadu_ps(hdr.ys.add(elem));
            let vz = _mm256_loadu_ps(hdr.zs.add(elem));
            let vr2 = _mm256_loadu_ps(hdr.r2s.add(elem));

            let dot = _mm256_fmadd_ps(
                _mm256_sub_ps(vz, vp0z),
                vinvz,
                _mm256_fmadd_ps(
                    _mm256_sub_ps(vy, vp0y),
                    vinvy,
                    _mm256_mul_ps(_mm256_sub_ps(vx, vp0x), vinvx),
                ),
            );
            let t = _mm256_min_ps(_mm256_max_ps(dot, vzero), vone);

            let cx = _mm256_add_ps(vx, _mm256_fnmsub_ps(vsegx, t, vp0x));
            let cy = _mm256_add_ps(vy, _mm256_fnmsub_ps(vsegy, t, vp0y));
            let cz = _mm256_add_ps(vz, _mm256_fnmsub_ps(vsegz, t, vp0z));
            let d2 = _mm256_fmadd_ps(cz, cz, _mm256_fmadd_ps(cx, cx, _mm256_mul_ps(cy, cy)));

            let m_dist = _mm256_cmp_ps::<_CMP_LE_OQ>(d2, vr2);
            let m_bound = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vcount, vidx));
            let mask = _mm256_movemask_ps(_mm256_and_ps(m_dist, m_bound)) as u32;

            if mask != 0 {
                if mask == 0xFF {
                    _mm256_storeu_si256(out_indices.add(out) as *mut __m256i, vidx);
                    _mm256_storeu_ps(out_dist2.add(out), d2);
                    out += 8;
                } else {
                    let k = mask.count_ones() as usize;
                    let perm = _mm256_load_si256(
                        AVX2_COMPRESS8_LUT.0[mask as usize].as_ptr() as *const __m256i
                    );
                    let pmask =
                        _mm256_load_si256(AVX2_PREFIX8_MASK.0[k].as_ptr() as *const __m256i);
                    let packed_idx = _mm256_permutevar8x32_epi32(vidx, perm);
                    let packed_d2 = _mm256_permutevar8x32_ps(d2, perm);
                    _mm256_maskstore_epi32(out_indices.add(out) as *mut i32, pmask, packed_idx);
                    _mm256_maskstore_ps(out_dist2.add(out), pmask, packed_d2);
                    out += k;
                }
            }
            vidx = _mm256_add_epi32(vidx, step8);
        }
        out as u32
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gather_capsule_sphere_cull_avx512_impl(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    soa: *const SphereSoA8,
    start_chunk: u32,
    end_chunk: u32,
    seg_start: *const [f32; 4],
    seg_end: *const [f32; 4],
) -> u32 {
    use std::arch::x86_64::*;

    if start_chunk >= end_chunk {
        return out_count;
    }
    // SAFETY: Caller supplies valid SoA8 header, segment endpoints, and outputs; AVX-512 enabled.
    unsafe {
        let hdr = &*soa;
        let p0 = *seg_start;
        let p1 = *seg_end;
        let (seg, inv_seg) = capsule_segment_params(p0, p1);

        let vp0x = _mm512_set1_ps(p0[0]);
        let vp0y = _mm512_set1_ps(p0[1]);
        let vp0z = _mm512_set1_ps(p0[2]);
        let vsegx = _mm512_set1_ps(seg[0]);
        let vsegy = _mm512_set1_ps(seg[1]);
        let vsegz = _mm512_set1_ps(seg[2]);
        let vinvx = _mm512_set1_ps(inv_seg[0]);
        let vinvy = _mm512_set1_ps(inv_seg[1]);
        let vinvz = _mm512_set1_ps(inv_seg[2]);
        let vzero = _mm512_setzero_ps();
        let vone = _mm512_set1_ps(1.0);
        let vcount = _mm512_set1_epi32(hdr.count);
        let step16 = _mm512_set1_epi32(16);
        let base_idx = start_chunk.wrapping_mul(8) as i32;
        let mut vidx = _mm512_add_epi32(
            _mm512_set1_epi32(base_idx),
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        );

        let mut out = out_count as usize;
        let mut chunk = start_chunk as usize;
        let end = end_chunk as usize;

        while chunk + 2 <= end {
            let elem = chunk * 8;
            let vx = _mm512_loadu_ps(hdr.xs.add(elem));
            let vy = _mm512_loadu_ps(hdr.ys.add(elem));
            let vz = _mm512_loadu_ps(hdr.zs.add(elem));
            let vr2 = _mm512_loadu_ps(hdr.r2s.add(elem));

            let dot = _mm512_fmadd_ps(
                _mm512_sub_ps(vz, vp0z),
                vinvz,
                _mm512_fmadd_ps(
                    _mm512_sub_ps(vy, vp0y),
                    vinvy,
                    _mm512_mul_ps(_mm512_sub_ps(vx, vp0x), vinvx),
                ),
            );
            let t = _mm512_min_ps(_mm512_max_ps(dot, vzero), vone);

            let cx = _mm512_add_ps(vx, _mm512_fnmsub_ps(vsegx, t, vp0x));
            let cy = _mm512_add_ps(vy, _mm512_fnmsub_ps(vsegy, t, vp0y));
            let cz = _mm512_add_ps(vz, _mm512_fnmsub_ps(vsegz, t, vp0z));
            let d2 = _mm512_fmadd_ps(cz, cz, _mm512_fmadd_ps(cx, cx, _mm512_mul_ps(cy, cy)));

            let mask =
                _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr2) & _mm512_cmpgt_epi32_mask(vcount, vidx);
            if mask != 0 {
                if mask == 0xFFFF {
                    _mm512_storeu_si512(out_indices.add(out) as *mut __m512i, vidx);
                    _mm512_storeu_ps(out_dist2.add(out), d2);
                    out += 16;
                } else {
                    // Register-only `vpcompressd`/`vcompressps` + prefix-masked store avoids
                    // the slow microcoded memory-compress-store path on Zen 4 / Ice Lake.
                    let k = mask.count_ones();
                    let pmask = ((1u32 << k) - 1) as __mmask16;
                    let c_idx = _mm512_maskz_compress_epi32(mask, vidx);
                    let c_d2 = _mm512_maskz_compress_ps(mask, d2);
                    _mm512_mask_storeu_epi32(out_indices.add(out) as *mut i32, pmask, c_idx);
                    _mm512_mask_storeu_ps(out_dist2.add(out), pmask, c_d2);
                    out += k as usize;
                }
            }
            vidx = _mm512_add_epi32(vidx, step16);
            chunk += 2;
        }

        if chunk < end {
            let elem = chunk * 8;
            let vx = _mm256_loadu_ps(hdr.xs.add(elem));
            let vy = _mm256_loadu_ps(hdr.ys.add(elem));
            let vz = _mm256_loadu_ps(hdr.zs.add(elem));
            let vr2 = _mm256_loadu_ps(hdr.r2s.add(elem));

            let dot = _mm256_fmadd_ps(
                _mm256_sub_ps(vz, _mm512_castps512_ps256(vp0z)),
                _mm512_castps512_ps256(vinvz),
                _mm256_fmadd_ps(
                    _mm256_sub_ps(vy, _mm512_castps512_ps256(vp0y)),
                    _mm512_castps512_ps256(vinvy),
                    _mm256_mul_ps(
                        _mm256_sub_ps(vx, _mm512_castps512_ps256(vp0x)),
                        _mm512_castps512_ps256(vinvx),
                    ),
                ),
            );
            let t = _mm256_min_ps(
                _mm256_max_ps(dot, _mm512_castps512_ps256(vzero)),
                _mm512_castps512_ps256(vone),
            );

            let cx = _mm256_add_ps(
                vx,
                _mm256_fnmsub_ps(
                    _mm512_castps512_ps256(vsegx),
                    t,
                    _mm512_castps512_ps256(vp0x),
                ),
            );
            let cy = _mm256_add_ps(
                vy,
                _mm256_fnmsub_ps(
                    _mm512_castps512_ps256(vsegy),
                    t,
                    _mm512_castps512_ps256(vp0y),
                ),
            );
            let cz = _mm256_add_ps(
                vz,
                _mm256_fnmsub_ps(
                    _mm512_castps512_ps256(vsegz),
                    t,
                    _mm512_castps512_ps256(vp0z),
                ),
            );
            let d2 = _mm256_fmadd_ps(cz, cz, _mm256_fmadd_ps(cx, cx, _mm256_mul_ps(cy, cy)));

            let vidx8 = _mm512_castsi512_si256(vidx);
            let vcount8 = _mm512_castsi512_si256(vcount);
            let mask =
                _mm256_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr2) & _mm256_cmpgt_epi32_mask(vcount8, vidx8);
            if mask != 0 {
                let k = mask.count_ones();
                let pmask = ((1u16 << k) - 1) as __mmask8;
                let c_idx = _mm256_maskz_compress_epi32(mask, vidx8);
                let c_d2 = _mm256_maskz_compress_ps(mask, d2);
                _mm256_mask_storeu_epi32(out_indices.add(out) as *mut i32, pmask, c_idx);
                _mm256_mask_storeu_ps(out_dist2.add(out), pmask, c_d2);
                out += k as usize;
            }
        }
        out as u32
    }
}

extern "system" fn gather_capsule_sphere_cull_avx512(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    soa: *const SphereSoA8,
    start_chunk: u32,
    end_chunk: u32,
    seg_start: *const [f32; 4],
    seg_end: *const [f32; 4],
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX-512F + VL + FMA is detected at runtime.
    unsafe {
        gather_capsule_sphere_cull_avx512_impl(
            out_indices,
            out_dist2,
            out_count,
            soa,
            start_chunk,
            end_chunk,
            seg_start,
            seg_end,
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        gather_capsule_sphere_cull_scalar_impl(
            out_indices,
            out_dist2,
            out_count,
            soa,
            start_chunk,
            end_chunk,
            seg_start,
            seg_end,
        )
    }
}

extern "system" fn gather_capsule_sphere_cull_avx2(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    soa: *const SphereSoA8,
    start_chunk: u32,
    end_chunk: u32,
    seg_start: *const [f32; 4],
    seg_end: *const [f32; 4],
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX2 + FMA is detected at runtime.
    unsafe {
        gather_capsule_sphere_cull_avx2_impl(
            out_indices,
            out_dist2,
            out_count,
            soa,
            start_chunk,
            end_chunk,
            seg_start,
            seg_end,
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        gather_capsule_sphere_cull_scalar_impl(
            out_indices,
            out_dist2,
            out_count,
            soa,
            start_chunk,
            end_chunk,
            seg_start,
            seg_end,
        )
    }
}

extern "system" fn gather_capsule_sphere_cull_scalar(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    soa: *const SphereSoA8,
    start_chunk: u32,
    end_chunk: u32,
    seg_start: *const [f32; 4],
    seg_end: *const [f32; 4],
) -> u32 {
    // SAFETY: ABI-verified portable scalar fallback matching `+0x0298_7E60`.
    unsafe {
        gather_capsule_sphere_cull_scalar_impl(
            out_indices,
            out_dist2,
            out_count,
            soa,
            start_chunk,
            end_chunk,
            seg_start,
            seg_end,
        )
    }
}

// ============================================================================
// Shared SoA4 Sphere Gather Core (used by Kernels B2 & B3)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gather_soa4_core_scalar(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    count: i32,
    xs: *const f32,
    ys: *const f32,
    zs: *const f32,
    r2s: *const f32,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    if start_chunk4 >= end_chunk4 || xs.is_null() || ys.is_null() || zs.is_null() || r2s.is_null() {
        return out_count;
    }
    // SAFETY: Caller supplies valid origin and SoA4 buffers spanning `start_chunk4..end_chunk4`.
    let orig = unsafe { *origin };
    let mut out = out_count as usize;
    let total_chunks = (end_chunk4 - start_chunk4) as usize;
    let base_elem = (start_chunk4 as usize) * 4;
    let base_idx = start_chunk4.wrapping_mul(4);

    for k in 0..(total_chunks * 4) {
        let elem = base_elem + k;
        let idx = base_idx.wrapping_add(k as u32) as i32;
        let (dx, dy, dz, vr2) = unsafe {
            (
                *xs.add(elem) - orig[0],
                *ys.add(elem) - orig[1],
                *zs.add(elem) - orig[2],
                *r2s.add(elem),
            )
        };
        let d2 = fma_f32(dz, dz, fma_f32(dy, dy, dx * dx));
        if d2 <= vr2 && count > idx {
            unsafe {
                *out_indices.add(out) = idx as u32;
                *out_dist2.add(out) = d2;
            }
            out += 1;
        }
    }
    out as u32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gather_soa4_core_avx2(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    count: i32,
    xs: *const f32,
    ys: *const f32,
    zs: *const f32,
    r2s: *const f32,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    use std::arch::x86_64::*;

    if start_chunk4 >= end_chunk4 || xs.is_null() || ys.is_null() || zs.is_null() || r2s.is_null() {
        return out_count;
    }
    // SAFETY: Caller guarantees valid SoA4 arrays and output buffers; AVX2+FMA enabled.
    unsafe {
        let orig = *origin;
        let vox = _mm256_set1_ps(orig[0]);
        let voy = _mm256_set1_ps(orig[1]);
        let voz = _mm256_set1_ps(orig[2]);
        let vcount = _mm256_set1_epi32(count);
        let step8 = _mm256_set1_epi32(8);
        let base_idx = start_chunk4.wrapping_mul(4) as i32;
        let mut vidx = _mm256_add_epi32(
            _mm256_set1_epi32(base_idx),
            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
        );

        let mut out = out_count as usize;
        let mut chunk = start_chunk4 as usize;
        let end = end_chunk4 as usize;

        while chunk + 2 <= end {
            let elem = chunk * 4;
            let dx = _mm256_sub_ps(_mm256_loadu_ps(xs.add(elem)), vox);
            let dy = _mm256_sub_ps(_mm256_loadu_ps(ys.add(elem)), voy);
            let dz = _mm256_sub_ps(_mm256_loadu_ps(zs.add(elem)), voz);
            let vr2 = _mm256_loadu_ps(r2s.add(elem));
            let d2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));

            let m_dist = _mm256_cmp_ps::<_CMP_LE_OQ>(d2, vr2);
            let m_bound = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vcount, vidx));
            let mask = _mm256_movemask_ps(_mm256_and_ps(m_dist, m_bound)) as u32;

            if mask != 0 {
                if mask == 0xFF {
                    _mm256_storeu_si256(out_indices.add(out) as *mut __m256i, vidx);
                    _mm256_storeu_ps(out_dist2.add(out), d2);
                    out += 8;
                } else {
                    let k = mask.count_ones() as usize;
                    let perm = _mm256_load_si256(
                        AVX2_COMPRESS8_LUT.0[mask as usize].as_ptr() as *const __m256i
                    );
                    let pmask =
                        _mm256_load_si256(AVX2_PREFIX8_MASK.0[k].as_ptr() as *const __m256i);
                    let packed_idx = _mm256_permutevar8x32_epi32(vidx, perm);
                    let packed_d2 = _mm256_permutevar8x32_ps(d2, perm);
                    _mm256_maskstore_epi32(out_indices.add(out) as *mut i32, pmask, packed_idx);
                    _mm256_maskstore_ps(out_dist2.add(out), pmask, packed_d2);
                    out += k;
                }
            }
            vidx = _mm256_add_epi32(vidx, step8);
            chunk += 2;
        }

        if chunk < end {
            let elem = chunk * 4;
            let dx = _mm_sub_ps(_mm_loadu_ps(xs.add(elem)), _mm256_castps256_ps128(vox));
            let dy = _mm_sub_ps(_mm_loadu_ps(ys.add(elem)), _mm256_castps256_ps128(voy));
            let dz = _mm_sub_ps(_mm_loadu_ps(zs.add(elem)), _mm256_castps256_ps128(voz));
            let vr2 = _mm_loadu_ps(r2s.add(elem));
            let d2 = _mm_fmadd_ps(dz, dz, _mm_fmadd_ps(dy, dy, _mm_mul_ps(dx, dx)));

            let vidx4 = _mm256_castsi256_si128(vidx);
            let vcount4 = _mm256_castsi256_si128(vcount);
            let m_dist = _mm_cmp_ps::<_CMP_LE_OQ>(d2, vr2);
            let m_bound = _mm_castsi128_ps(_mm_cmpgt_epi32(vcount4, vidx4));
            let mut mask = _mm_movemask_ps(_mm_and_ps(m_dist, m_bound)) as u32;
            if mask != 0 {
                let mut idx_arr = [0u32; 4];
                let mut d2_arr = [0.0f32; 4];
                _mm_storeu_si128(idx_arr.as_mut_ptr() as *mut __m128i, vidx4);
                _mm_storeu_ps(d2_arr.as_mut_ptr(), d2);
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    *out_indices.add(out) = idx_arr[lane];
                    *out_dist2.add(out) = d2_arr[lane];
                    out += 1;
                    mask &= mask - 1;
                }
            }
        }
        out as u32
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gather_soa4_core_avx512(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    count: i32,
    xs: *const f32,
    ys: *const f32,
    zs: *const f32,
    r2s: *const f32,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    use std::arch::x86_64::*;

    if start_chunk4 >= end_chunk4 || xs.is_null() || ys.is_null() || zs.is_null() || r2s.is_null() {
        return out_count;
    }
    // SAFETY: Caller guarantees valid SoA4 arrays and output buffers; AVX-512 enabled.
    unsafe {
        let orig = *origin;
        let vox = _mm512_set1_ps(orig[0]);
        let voy = _mm512_set1_ps(orig[1]);
        let voz = _mm512_set1_ps(orig[2]);
        let vcount = _mm512_set1_epi32(count);
        let step16 = _mm512_set1_epi32(16);
        let base_idx = start_chunk4.wrapping_mul(4) as i32;
        let mut vidx = _mm512_add_epi32(
            _mm512_set1_epi32(base_idx),
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        );

        let mut out = out_count as usize;
        let mut chunk = start_chunk4 as usize;
        let end = end_chunk4 as usize;

        while chunk + 4 <= end {
            let elem = chunk * 4;
            let dx = _mm512_sub_ps(_mm512_loadu_ps(xs.add(elem)), vox);
            let dy = _mm512_sub_ps(_mm512_loadu_ps(ys.add(elem)), voy);
            let dz = _mm512_sub_ps(_mm512_loadu_ps(zs.add(elem)), voz);
            let vr2 = _mm512_loadu_ps(r2s.add(elem));
            let d2 = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));

            let mask =
                _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr2) & _mm512_cmpgt_epi32_mask(vcount, vidx);
            if mask != 0 {
                if mask == 0xFFFF {
                    _mm512_storeu_si512(out_indices.add(out) as *mut __m512i, vidx);
                    _mm512_storeu_ps(out_dist2.add(out), d2);
                    out += 16;
                } else {
                    // Register-only `vpcompressd`/`vcompressps` + prefix-masked store avoids
                    // the slow microcoded memory-compress-store path on Zen 4 / Ice Lake.
                    let k = mask.count_ones();
                    let pmask = ((1u32 << k) - 1) as __mmask16;
                    let c_idx = _mm512_maskz_compress_epi32(mask, vidx);
                    let c_d2 = _mm512_maskz_compress_ps(mask, d2);
                    _mm512_mask_storeu_epi32(out_indices.add(out) as *mut i32, pmask, c_idx);
                    _mm512_mask_storeu_ps(out_dist2.add(out), pmask, c_d2);
                    out += k as usize;
                }
            }
            vidx = _mm512_add_epi32(vidx, step16);
            chunk += 4;
        }

        if chunk + 2 <= end {
            let elem = chunk * 4;
            let dx = _mm256_sub_ps(_mm256_loadu_ps(xs.add(elem)), _mm512_castps512_ps256(vox));
            let dy = _mm256_sub_ps(_mm256_loadu_ps(ys.add(elem)), _mm512_castps512_ps256(voy));
            let dz = _mm256_sub_ps(_mm256_loadu_ps(zs.add(elem)), _mm512_castps512_ps256(voz));
            let vr2 = _mm256_loadu_ps(r2s.add(elem));
            let d2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));

            let vidx8 = _mm512_castsi512_si256(vidx);
            let vcount8 = _mm512_castsi512_si256(vcount);
            let mask =
                _mm256_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr2) & _mm256_cmpgt_epi32_mask(vcount8, vidx8);
            if mask != 0 {
                let k = mask.count_ones();
                let pmask = ((1u16 << k) - 1) as __mmask8;
                let c_idx = _mm256_maskz_compress_epi32(mask, vidx8);
                let c_d2 = _mm256_maskz_compress_ps(mask, d2);
                _mm256_mask_storeu_epi32(out_indices.add(out) as *mut i32, pmask, c_idx);
                _mm256_mask_storeu_ps(out_dist2.add(out), pmask, c_d2);
                out += k as usize;
            }
            vidx = _mm512_add_epi32(vidx, _mm512_set1_epi32(8));
            chunk += 2;
        }

        if chunk < end {
            let elem = chunk * 4;
            let dx = _mm_sub_ps(_mm_loadu_ps(xs.add(elem)), _mm512_castps512_ps128(vox));
            let dy = _mm_sub_ps(_mm_loadu_ps(ys.add(elem)), _mm512_castps512_ps128(voy));
            let dz = _mm_sub_ps(_mm_loadu_ps(zs.add(elem)), _mm512_castps512_ps128(voz));
            let vr2 = _mm_loadu_ps(r2s.add(elem));
            let d2 = _mm_fmadd_ps(dz, dz, _mm_fmadd_ps(dy, dy, _mm_mul_ps(dx, dx)));

            let vidx4 = _mm512_castsi512_si128(vidx);
            let vcount4 = _mm512_castsi512_si128(vcount);
            let mask =
                _mm_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr2) & _mm_cmpgt_epi32_mask(vcount4, vidx4);
            if mask != 0 {
                let k = mask.count_ones();
                let pmask = ((1u16 << k) - 1) as __mmask8;
                let c_idx = _mm_maskz_compress_epi32(mask, vidx4);
                let c_d2 = _mm_maskz_compress_ps(mask, d2);
                _mm_mask_storeu_epi32(out_indices.add(out) as *mut i32, pmask, c_idx);
                _mm_mask_storeu_ps(out_dist2.add(out), pmask, c_d2);
                out += k as usize;
            }
        }
        out as u32
    }
}

// ============================================================================
// Kernel B2: gather_component_soa4_sphere_cull (+0x055B_6100)
// ============================================================================

pub(crate) unsafe fn gather_component_soa4_scalar_impl(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    table: *const ComponentTableView,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    // SAFETY: Caller supplies valid component table and slice bounds.
    let (count, xs, ys, zs, r2s) = unsafe { resolve_component_table(table) };
    unsafe {
        gather_soa4_core_scalar(
            out_indices,
            out_dist2,
            out_count,
            count,
            xs,
            ys,
            zs,
            r2s,
            start_chunk4,
            end_chunk4,
            origin,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn gather_component_soa4_avx2_impl(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    table: *const ComponentTableView,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    // SAFETY: Caller supplies valid component table and AVX2+FMA CPU.
    let (count, xs, ys, zs, r2s) = unsafe { resolve_component_table(table) };
    unsafe {
        gather_soa4_core_avx2(
            out_indices,
            out_dist2,
            out_count,
            count,
            xs,
            ys,
            zs,
            r2s,
            start_chunk4,
            end_chunk4,
            origin,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
pub(crate) unsafe fn gather_component_soa4_avx512_impl(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    table: *const ComponentTableView,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    // SAFETY: Caller supplies valid component table and AVX-512F+VL+FMA CPU.
    let (count, xs, ys, zs, r2s) = unsafe { resolve_component_table(table) };
    unsafe {
        gather_soa4_core_avx512(
            out_indices,
            out_dist2,
            out_count,
            count,
            xs,
            ys,
            zs,
            r2s,
            start_chunk4,
            end_chunk4,
            origin,
        )
    }
}

extern "system" fn gather_component_soa4_avx512(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    table: *const ComponentTableView,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX-512F + VL + FMA is detected at runtime.
    unsafe {
        gather_component_soa4_avx512_impl(
            out_indices,
            out_dist2,
            out_count,
            table,
            start_chunk4,
            end_chunk4,
            origin,
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        gather_component_soa4_scalar_impl(
            out_indices,
            out_dist2,
            out_count,
            table,
            start_chunk4,
            end_chunk4,
            origin,
        )
    }
}

extern "system" fn gather_component_soa4_avx2(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    table: *const ComponentTableView,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX2 + FMA is detected at runtime.
    unsafe {
        gather_component_soa4_avx2_impl(
            out_indices,
            out_dist2,
            out_count,
            table,
            start_chunk4,
            end_chunk4,
            origin,
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        gather_component_soa4_scalar_impl(
            out_indices,
            out_dist2,
            out_count,
            table,
            start_chunk4,
            end_chunk4,
            origin,
        )
    }
}

extern "system" fn gather_component_soa4_scalar(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    table: *const ComponentTableView,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    // SAFETY: ABI-verified portable scalar fallback matching `+0x055B_6100`.
    unsafe {
        gather_component_soa4_scalar_impl(
            out_indices,
            out_dist2,
            out_count,
            table,
            start_chunk4,
            end_chunk4,
            origin,
        )
    }
}

// ============================================================================
// Kernel B3: gather_global_soa4_sphere_cull (+0x055C_01F0)
// ============================================================================

extern "system" fn gather_global_soa4_avx512(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    let table = GLOBAL_SOA4_TABLE_ADDR.load(Ordering::Acquire) as *const ComponentTableView;
    if table.is_null() {
        return out_count;
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `GLOBAL_SOA4_TABLE_ADDR` is populated with `title + 0x099A_9FB0` before install.
    unsafe {
        gather_component_soa4_avx512_impl(
            out_indices,
            out_dist2,
            out_count,
            table,
            start_chunk4,
            end_chunk4,
            origin,
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        gather_component_soa4_scalar_impl(
            out_indices,
            out_dist2,
            out_count,
            table,
            start_chunk4,
            end_chunk4,
            origin,
        )
    }
}

extern "system" fn gather_global_soa4_avx2(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    let table = GLOBAL_SOA4_TABLE_ADDR.load(Ordering::Acquire) as *const ComponentTableView;
    if table.is_null() {
        return out_count;
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `GLOBAL_SOA4_TABLE_ADDR` is populated with `title + 0x099A_9FB0` before install.
    unsafe {
        gather_component_soa4_avx2_impl(
            out_indices,
            out_dist2,
            out_count,
            table,
            start_chunk4,
            end_chunk4,
            origin,
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        gather_component_soa4_scalar_impl(
            out_indices,
            out_dist2,
            out_count,
            table,
            start_chunk4,
            end_chunk4,
            origin,
        )
    }
}

extern "system" fn gather_global_soa4_scalar(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    let table = GLOBAL_SOA4_TABLE_ADDR.load(Ordering::Acquire) as *const ComponentTableView;
    if table.is_null() {
        return out_count;
    }
    // SAFETY: `GLOBAL_SOA4_TABLE_ADDR` is populated with `title + 0x099A_9FB0` before install.
    unsafe {
        gather_component_soa4_scalar_impl(
            out_indices,
            out_dist2,
            out_count,
            table,
            start_chunk4,
            end_chunk4,
            origin,
        )
    }
}

// ============================================================================
// Kernel B4: gather_soa4_sphere_indices (+0x051F_9AE0)
// ============================================================================

/// Portable scalar reference implementation of `+0x051F_9AE0`.
pub(crate) unsafe fn gather_soa4_sphere_indices_scalar_impl(
    origin: *const [f32; 3],
    chunk4_count: u32,
    total_count: i32,
    out_indices: *mut u32,
    soa: *const SpherePtrSoA4,
) -> u32 {
    if chunk4_count == 0 {
        return 0;
    }
    // SAFETY: Caller supplies valid origin, `SpherePtrSoA4`, and output buffer.
    let orig = unsafe { *origin };
    let hdr = unsafe { &*soa };
    let mut out = 0usize;
    let total_elems = (chunk4_count as usize) * 4;

    for elem in 0..total_elems {
        let idx = elem as i32;
        let (dx, dy, dz, vr2) = unsafe {
            (
                *hdr.xs.add(elem) - orig[0],
                *hdr.ys.add(elem) - orig[1],
                *hdr.zs.add(elem) - orig[2],
                *hdr.r2s.add(elem),
            )
        };
        let d2 = fma_f32(dz, dz, fma_f32(dy, dy, dx * dx));
        if d2 <= vr2 && total_count > idx {
            unsafe {
                *out_indices.add(out) = elem as u32;
            }
            out += 1;
        }
    }
    out as u32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn gather_soa4_sphere_indices_avx2_impl(
    origin: *const [f32; 3],
    chunk4_count: u32,
    total_count: i32,
    out_indices: *mut u32,
    soa: *const SpherePtrSoA4,
) -> u32 {
    use std::arch::x86_64::*;

    if chunk4_count == 0 {
        return 0;
    }
    // SAFETY: Caller supplies valid origin, `SpherePtrSoA4`, and output buffer; AVX2+FMA enabled.
    unsafe {
        let orig = *origin;
        let hdr = &*soa;
        let vox = _mm256_set1_ps(orig[0]);
        let voy = _mm256_set1_ps(orig[1]);
        let voz = _mm256_set1_ps(orig[2]);
        let vcount = _mm256_set1_epi32(total_count);
        let step8 = _mm256_set1_epi32(8);
        let mut vidx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

        let mut out = 0usize;
        let mut chunk = 0usize;
        let end = chunk4_count as usize;

        while chunk + 2 <= end {
            let elem = chunk * 4;
            let dx = _mm256_sub_ps(_mm256_loadu_ps(hdr.xs.add(elem)), vox);
            let dy = _mm256_sub_ps(_mm256_loadu_ps(hdr.ys.add(elem)), voy);
            let dz = _mm256_sub_ps(_mm256_loadu_ps(hdr.zs.add(elem)), voz);
            let vr2 = _mm256_loadu_ps(hdr.r2s.add(elem));
            let d2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));

            let m_dist = _mm256_cmp_ps::<_CMP_LE_OQ>(d2, vr2);
            let m_bound = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vcount, vidx));
            let mask = _mm256_movemask_ps(_mm256_and_ps(m_dist, m_bound)) as u32;

            if mask != 0 {
                if mask == 0xFF {
                    _mm256_storeu_si256(out_indices.add(out) as *mut __m256i, vidx);
                    out += 8;
                } else {
                    let k = mask.count_ones() as usize;
                    let perm = _mm256_load_si256(
                        AVX2_COMPRESS8_LUT.0[mask as usize].as_ptr() as *const __m256i
                    );
                    let pmask =
                        _mm256_load_si256(AVX2_PREFIX8_MASK.0[k].as_ptr() as *const __m256i);
                    let packed_idx = _mm256_permutevar8x32_epi32(vidx, perm);
                    _mm256_maskstore_epi32(out_indices.add(out) as *mut i32, pmask, packed_idx);
                    out += k;
                }
            }
            vidx = _mm256_add_epi32(vidx, step8);
            chunk += 2;
        }

        if chunk < end {
            let elem = chunk * 4;
            let dx = _mm_sub_ps(_mm_loadu_ps(hdr.xs.add(elem)), _mm256_castps256_ps128(vox));
            let dy = _mm_sub_ps(_mm_loadu_ps(hdr.ys.add(elem)), _mm256_castps256_ps128(voy));
            let dz = _mm_sub_ps(_mm_loadu_ps(hdr.zs.add(elem)), _mm256_castps256_ps128(voz));
            let vr2 = _mm_loadu_ps(hdr.r2s.add(elem));
            let d2 = _mm_fmadd_ps(dz, dz, _mm_fmadd_ps(dy, dy, _mm_mul_ps(dx, dx)));

            let vidx4 = _mm256_castsi256_si128(vidx);
            let vcount4 = _mm256_castsi256_si128(vcount);
            let m_dist = _mm_cmp_ps::<_CMP_LE_OQ>(d2, vr2);
            let m_bound = _mm_castsi128_ps(_mm_cmpgt_epi32(vcount4, vidx4));
            let mut mask = _mm_movemask_ps(_mm_and_ps(m_dist, m_bound)) as u32;
            if mask != 0 {
                let mut idx_arr = [0u32; 4];
                _mm_storeu_si128(idx_arr.as_mut_ptr() as *mut __m128i, vidx4);
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    *out_indices.add(out) = idx_arr[lane];
                    out += 1;
                    mask &= mask - 1;
                }
            }
        }
        out as u32
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
pub(crate) unsafe fn gather_soa4_sphere_indices_avx512_impl(
    origin: *const [f32; 3],
    chunk4_count: u32,
    total_count: i32,
    out_indices: *mut u32,
    soa: *const SpherePtrSoA4,
) -> u32 {
    use std::arch::x86_64::*;

    if chunk4_count == 0 {
        return 0;
    }
    // SAFETY: Caller supplies valid origin, `SpherePtrSoA4`, and output buffer; AVX-512 enabled.
    unsafe {
        let orig = *origin;
        let hdr = &*soa;
        let vox = _mm512_set1_ps(orig[0]);
        let voy = _mm512_set1_ps(orig[1]);
        let voz = _mm512_set1_ps(orig[2]);
        let vcount = _mm512_set1_epi32(total_count);
        let step16 = _mm512_set1_epi32(16);
        let mut vidx = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);

        let mut out = 0usize;
        let mut chunk = 0usize;
        let end = chunk4_count as usize;

        while chunk + 4 <= end {
            let elem = chunk * 4;
            let dx = _mm512_sub_ps(_mm512_loadu_ps(hdr.xs.add(elem)), vox);
            let dy = _mm512_sub_ps(_mm512_loadu_ps(hdr.ys.add(elem)), voy);
            let dz = _mm512_sub_ps(_mm512_loadu_ps(hdr.zs.add(elem)), voz);
            let vr2 = _mm512_loadu_ps(hdr.r2s.add(elem));
            let d2 = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));

            let mask =
                _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr2) & _mm512_cmpgt_epi32_mask(vcount, vidx);
            if mask != 0 {
                if mask == 0xFFFF {
                    _mm512_storeu_si512(out_indices.add(out) as *mut __m512i, vidx);
                    out += 16;
                } else {
                    let k = mask.count_ones();
                    let pmask = ((1u32 << k) - 1) as __mmask16;
                    let c_idx = _mm512_maskz_compress_epi32(mask, vidx);
                    _mm512_mask_storeu_epi32(out_indices.add(out) as *mut i32, pmask, c_idx);
                    out += k as usize;
                }
            }
            vidx = _mm512_add_epi32(vidx, step16);
            chunk += 4;
        }

        if chunk + 2 <= end {
            let elem = chunk * 4;
            let dx = _mm256_sub_ps(
                _mm256_loadu_ps(hdr.xs.add(elem)),
                _mm512_castps512_ps256(vox),
            );
            let dy = _mm256_sub_ps(
                _mm256_loadu_ps(hdr.ys.add(elem)),
                _mm512_castps512_ps256(voy),
            );
            let dz = _mm256_sub_ps(
                _mm256_loadu_ps(hdr.zs.add(elem)),
                _mm512_castps512_ps256(voz),
            );
            let vr2 = _mm256_loadu_ps(hdr.r2s.add(elem));
            let d2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));

            let vidx8 = _mm512_castsi512_si256(vidx);
            let vcount8 = _mm512_castsi512_si256(vcount);
            let mask =
                _mm256_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr2) & _mm256_cmpgt_epi32_mask(vcount8, vidx8);
            if mask != 0 {
                let k = mask.count_ones();
                let pmask = ((1u16 << k) - 1) as __mmask8;
                let c_idx = _mm256_maskz_compress_epi32(mask, vidx8);
                _mm256_mask_storeu_epi32(out_indices.add(out) as *mut i32, pmask, c_idx);
                out += k as usize;
            }
            vidx = _mm512_add_epi32(vidx, _mm512_set1_epi32(8));
            chunk += 2;
        }

        if chunk < end {
            let elem = chunk * 4;
            let dx = _mm_sub_ps(_mm_loadu_ps(hdr.xs.add(elem)), _mm512_castps512_ps128(vox));
            let dy = _mm_sub_ps(_mm_loadu_ps(hdr.ys.add(elem)), _mm512_castps512_ps128(voy));
            let dz = _mm_sub_ps(_mm_loadu_ps(hdr.zs.add(elem)), _mm512_castps512_ps128(voz));
            let vr2 = _mm_loadu_ps(hdr.r2s.add(elem));
            let d2 = _mm_fmadd_ps(dz, dz, _mm_fmadd_ps(dy, dy, _mm_mul_ps(dx, dx)));

            let vidx4 = _mm512_castsi512_si128(vidx);
            let vcount4 = _mm512_castsi512_si128(vcount);
            let mask =
                _mm_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr2) & _mm_cmpgt_epi32_mask(vcount4, vidx4);
            if mask != 0 {
                let k = mask.count_ones();
                let pmask = ((1u16 << k) - 1) as __mmask8;
                let c_idx = _mm_maskz_compress_epi32(mask, vidx4);
                _mm_mask_storeu_epi32(out_indices.add(out) as *mut i32, pmask, c_idx);
                out += k as usize;
            }
        }
        out as u32
    }
}

extern "system" fn gather_soa4_sphere_indices_avx512(
    origin: *const [f32; 3],
    chunk4_count: u32,
    total_count: i32,
    out_indices: *mut u32,
    soa: *const SpherePtrSoA4,
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX-512F + VL + FMA is detected at runtime.
    unsafe {
        gather_soa4_sphere_indices_avx512_impl(origin, chunk4_count, total_count, out_indices, soa)
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        gather_soa4_sphere_indices_scalar_impl(origin, chunk4_count, total_count, out_indices, soa)
    }
}

extern "system" fn gather_soa4_sphere_indices_avx2(
    origin: *const [f32; 3],
    chunk4_count: u32,
    total_count: i32,
    out_indices: *mut u32,
    soa: *const SpherePtrSoA4,
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Installed only when AVX2 + FMA is detected at runtime.
    unsafe {
        gather_soa4_sphere_indices_avx2_impl(origin, chunk4_count, total_count, out_indices, soa)
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        gather_soa4_sphere_indices_scalar_impl(origin, chunk4_count, total_count, out_indices, soa)
    }
}

extern "system" fn gather_soa4_sphere_indices_scalar(
    origin: *const [f32; 3],
    chunk4_count: u32,
    total_count: i32,
    out_indices: *mut u32,
    soa: *const SpherePtrSoA4,
) -> u32 {
    // SAFETY: ABI-verified portable scalar fallback matching `+0x051F_9AE0`.
    unsafe {
        gather_soa4_sphere_indices_scalar_impl(origin, chunk4_count, total_count, out_indices, soa)
    }
}

// ============================================================================
// Phase 2 (v4.1): 2-Phase 64-Entity Software-Prefetched Parallel RT Gather
// ============================================================================

/// Entities processed per lockstep software-prefetched Look block.
pub const BLOCK_ENTITIES: usize = 64;

/// Kill-switch for the 2-phase 64-entity software-prefetched parallel RT gather
/// pipeline (`PEGASUS_RT_GATHER_2PHASE=1` default ON, `=0` opt-out).
#[inline]
pub fn rt_gather_2phase_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_RT_GATHER_2PHASE");
        let active = parse_enabled_env(raw.as_deref().and_then(|v| v.to_str()));
        tracing::info!(
            active,
            block_entities = BLOCK_ENTITIES,
            "perf: 2-phase 64-entity prefetched parallel RT gather (PEGASUS_RT_GATHER_2PHASE)"
        );
        active
    })
}

/// Depth-3 leaf model descriptor reached at the end of `entity -> component -> part -> model`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct GatherModel {
    pub blas_handle: u64,
    pub lod_flags: u32,
    pub min_screen_size: f32,
}

/// Depth-2 renderable part carrying bounding sphere, linear fade parameters, and `model` link.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct GatherPart {
    pub model: *const GatherModel,
    pub center: [f32; 3],
    pub radius: f32,
    pub fade_far_scaled: f32,
    pub inv_fade_span: f32,
    pub visible: u8,
    pub _pad: [u8; 7],
}

/// Depth-1 spatial/RT component pointing to its active [`GatherPart`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct GatherComponent {
    pub part: *const GatherPart,
    pub rt_mask: u32,
    pub _pad: u32,
}

/// Depth-0 scene entity root pointing to its [`GatherComponent`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct GatherEntity {
    pub component: *const GatherComponent,
    pub entity_id: u32,
    pub active: u8,
    pub _pad: [u8; 3],
}

/// Read-only camera & culling parameters shared by all blocks in a gather walk.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct GatherCameraParams {
    pub origin: [f32; 3],
    pub max_dist2: f32,
    pub size_scale: f32,
    pub required_rt_mask: u32,
}

/// Deterministic surviving entity verdict produced by the read-only Look phase and
/// consumed in strict original entity order by the walk thread's Commit phase.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(dead_code)]
pub struct LookVerdict {
    pub entity_index: u32,
    pub entity_id: u32,
    pub model_ptr: usize,
    pub blas_handle: u64,
    pub dist2: f32,
    pub fade: f32,
}

#[allow(dead_code)]
impl LookVerdict {
    const EMPTY: Self = Self {
        entity_index: 0,
        entity_id: 0,
        model_ptr: 0,
        blas_handle: 0,
        dist2: 0.0,
        fade: 0.0,
    };
}

/// Fixed-capacity output of one 64-entity Look block (zero heap allocation per block).
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct LookBlockResult {
    pub count: usize,
    pub verdicts: [LookVerdict; BLOCK_ENTITIES],
}

#[allow(dead_code)]
impl LookBlockResult {
    pub const fn empty() -> Self {
        Self {
            count: 0,
            verdicts: [LookVerdict::EMPTY; BLOCK_ENTITIES],
        }
    }

    #[inline]
    pub fn slice(&self) -> &[LookVerdict] {
        &self.verdicts[..self.count]
    }
}

/// Aligned 64-lane Structure-of-Arrays staging block populated by the lockstep
/// 4-hop software-prefetched pointer-chase waves prior to SIMD distance-size-fade math.
#[repr(C, align(64))]
#[allow(dead_code)]
pub(crate) struct LookSoa64 {
    pub px: [f32; BLOCK_ENTITIES],
    pub py: [f32; BLOCK_ENTITIES],
    pub pz: [f32; BLOCK_ENTITIES],
    pub radius: [f32; BLOCK_ENTITIES],
    pub min_size: [f32; BLOCK_ENTITIES],
    pub fade_far_scaled: [f32; BLOCK_ENTITIES],
    pub inv_fade_span: [f32; BLOCK_ENTITIES],
    pub valid_mask: u64,
    pub entity_ids: [u32; BLOCK_ENTITIES],
    pub model_ptrs: [usize; BLOCK_ENTITIES],
    pub blas_handles: [u64; BLOCK_ENTITIES],
}

#[allow(dead_code)]
impl LookSoa64 {
    const fn zeroed() -> Self {
        Self {
            px: [0.0; BLOCK_ENTITIES],
            py: [0.0; BLOCK_ENTITIES],
            pz: [0.0; BLOCK_ENTITIES],
            radius: [0.0; BLOCK_ENTITIES],
            min_size: [0.0; BLOCK_ENTITIES],
            fade_far_scaled: [0.0; BLOCK_ENTITIES],
            inv_fade_span: [0.0; BLOCK_ENTITIES],
            valid_mask: 0,
            entity_ids: [0; BLOCK_ENTITIES],
            model_ptrs: [0; BLOCK_ENTITIES],
            blas_handles: [0; BLOCK_ENTITIES],
        }
    }
}

#[inline(always)]
unsafe fn prefetch_l1<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `_mm_prefetch` is a non-faulting architectural hint on valid non-null pointers.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(ptr.cast());
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// Lockstep 4-hop software-prefetched pointer-chase across up to 64 entities:
/// - Wave 0: prefetch all `entity` headers
/// - Wave 1: read `entity.component`, prefetch all valid `component` headers
/// - Wave 2: read `component.part`, prefetch all valid `part` headers
/// - Wave 3: read `part.model`, prefetch all valid `model` headers + stage coordinates/fade
/// - Wave 4: read `model` leaf descriptors + build `valid_mask`
///
/// # Safety
/// Every non-null pointer in `entity_ptrs` and its reachable `component -> part -> model`
/// chain must remain valid for read-only access for the duration of this call.
#[allow(dead_code)]
unsafe fn prefetch_and_unpack_block_64(
    entity_ptrs: &[usize],
    required_rt_mask: u32,
    soa: &mut LookSoa64,
) {
    let n = entity_ptrs.len().min(BLOCK_ENTITIES);
    let mut comp_ptrs = [std::ptr::null::<GatherComponent>(); BLOCK_ENTITIES];
    let mut part_ptrs = [std::ptr::null::<GatherPart>(); BLOCK_ENTITIES];
    let mut model_ptrs = [std::ptr::null::<GatherModel>(); BLOCK_ENTITIES];
    let mut valid_mask = 0u64;

    // Wave 0: issue L1 prefetches for every entity header in the 64-entity block.
    for &addr in &entity_ptrs[..n] {
        if addr != 0 {
            // SAFETY: Non-null hint prefetch.
            unsafe { prefetch_l1(addr as *const GatherEntity) };
        }
    }

    // Wave 1: dereference entities -> prefetch component pointers.
    for (i, &addr) in entity_ptrs[..n].iter().enumerate() {
        if addr == 0 {
            continue;
        }
        // SAFETY: Caller guarantees readable `GatherEntity`.
        let ent = unsafe { &*(addr as *const GatherEntity) };
        if ent.active != 0 && !ent.component.is_null() {
            soa.entity_ids[i] = ent.entity_id;
            comp_ptrs[i] = ent.component;
            unsafe { prefetch_l1(ent.component) };
        }
    }

    // Wave 2: dereference components -> prefetch part pointers.
    for i in 0..n {
        let comp_ptr = comp_ptrs[i];
        if comp_ptr.is_null() {
            continue;
        }
        // SAFETY: Caller guarantees readable `GatherComponent`.
        let comp = unsafe { &*comp_ptr };
        if (comp.rt_mask & required_rt_mask) == required_rt_mask && !comp.part.is_null() {
            part_ptrs[i] = comp.part;
            unsafe { prefetch_l1(comp.part) };
        }
    }

    // Wave 3: dereference parts -> prefetch model pointers and stage coordinates/fade.
    for i in 0..n {
        let part_ptr = part_ptrs[i];
        if part_ptr.is_null() {
            continue;
        }
        // SAFETY: Caller guarantees readable `GatherPart`.
        let part = unsafe { &*part_ptr };
        if part.visible != 0 && !part.model.is_null() {
            model_ptrs[i] = part.model;
            soa.px[i] = part.center[0];
            soa.py[i] = part.center[1];
            soa.pz[i] = part.center[2];
            soa.radius[i] = part.radius;
            soa.fade_far_scaled[i] = part.fade_far_scaled;
            soa.inv_fade_span[i] = part.inv_fade_span;
            unsafe { prefetch_l1(part.model) };
        }
    }

    // Wave 4: dereference models -> finalize min_screen_size, blas_handle, and valid bitmask.
    for i in 0..n {
        let model_ptr = model_ptrs[i];
        if model_ptr.is_null() {
            continue;
        }
        // SAFETY: Caller guarantees readable `GatherModel`.
        let model = unsafe { &*model_ptr };
        soa.min_size[i] = model.min_screen_size;
        soa.model_ptrs[i] = model_ptr as usize;
        soa.blas_handles[i] = model.blas_handle;
        valid_mask |= 1u64 << i;
    }

    soa.valid_mask = valid_mask;
}

/// Scalar reference distance-size-fade evaluator over a 64-lane [`LookSoa64`] block.
///
/// Exact IEEE-754 operation ordering matches [`eval_distance_size_fade_64_avx2`] and
/// [`eval_distance_size_fade_64_avx512`] bit-for-bit (including `vmaxps`/`vminps` NaN
/// operand ordering and ordered `_CMP_*_OQ` comparisons).
#[allow(dead_code)]
pub(crate) fn eval_distance_size_fade_64_scalar(
    soa: &LookSoa64,
    len: usize,
    cam: &GatherCameraParams,
    out_dist2: &mut [f32; BLOCK_ENTITIES],
    out_fade: &mut [f32; BLOCK_ENTITIES],
) -> u64 {
    let n = len.min(BLOCK_ENTITIES);
    let mut survive = 0u64;
    for i in 0..n {
        if ((soa.valid_mask >> i) & 1) == 0 {
            continue;
        }
        let dx = soa.px[i] - cam.origin[0];
        let dy = soa.py[i] - cam.origin[1];
        let dz = soa.pz[i] - cam.origin[2];
        let d2 = fma_f32(dz, dz, fma_f32(dy, dy, dx * dx));
        let dist = d2.sqrt();
        let projected = soa.radius[i] * cam.size_scale;
        let threshold = soa.min_size[i] * dist;
        let fade_raw = fma_f32(-dist, soa.inv_fade_span[i], soa.fade_far_scaled[i]);
        let fade = x86_min_f32(x86_max_f32(fade_raw, 0.0), 1.0);
        out_dist2[i] = d2;
        out_fade[i] = fade;
        if d2 <= cam.max_dist2 && projected >= threshold && fade > 0.0 {
            survive |= 1u64 << i;
        }
    }
    survive
}

/// 8-strand AVX2+FMA distance-size-fade evaluator over a 64-lane [`LookSoa64`] block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(dead_code)]
pub(crate) unsafe fn eval_distance_size_fade_64_avx2(
    soa: &LookSoa64,
    len: usize,
    cam: &GatherCameraParams,
    out_dist2: &mut [f32; BLOCK_ENTITIES],
    out_fade: &mut [f32; BLOCK_ENTITIES],
) -> u64 {
    use std::arch::x86_64::*;

    let n = len.min(BLOCK_ENTITIES);
    if n == 0 || soa.valid_mask == 0 {
        return 0;
    }
    // SAFETY: `LookSoa64`, `out_dist2`, and `out_fade` all have 64 `f32` lanes; AVX2+FMA enabled.
    unsafe {
        let vox = _mm256_set1_ps(cam.origin[0]);
        let voy = _mm256_set1_ps(cam.origin[1]);
        let voz = _mm256_set1_ps(cam.origin[2]);
        let vmax_d2 = _mm256_set1_ps(cam.max_dist2);
        let vsize_scale = _mm256_set1_ps(cam.size_scale);
        let vzero = _mm256_setzero_ps();
        let vone = _mm256_set1_ps(1.0);

        let mut survive = 0u64;
        let groups = n.div_ceil(8);
        for g in 0..groups {
            let base = g * 8;
            let group_valid = ((soa.valid_mask >> base) & 0xFF) as u32;
            if group_valid == 0 {
                continue;
            }
            let dx = _mm256_sub_ps(_mm256_load_ps(soa.px.as_ptr().add(base)), vox);
            let dy = _mm256_sub_ps(_mm256_load_ps(soa.py.as_ptr().add(base)), voy);
            let dz = _mm256_sub_ps(_mm256_load_ps(soa.pz.as_ptr().add(base)), voz);
            let d2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
            let dist = _mm256_sqrt_ps(d2);

            let radius = _mm256_load_ps(soa.radius.as_ptr().add(base));
            let min_sz = _mm256_load_ps(soa.min_size.as_ptr().add(base));
            let projected = _mm256_mul_ps(radius, vsize_scale);
            let threshold = _mm256_mul_ps(min_sz, dist);

            let inv_span = _mm256_load_ps(soa.inv_fade_span.as_ptr().add(base));
            let far_scaled = _mm256_load_ps(soa.fade_far_scaled.as_ptr().add(base));
            let fade_raw = _mm256_fnmadd_ps(dist, inv_span, far_scaled);
            let fade = _mm256_min_ps(_mm256_max_ps(fade_raw, vzero), vone);

            _mm256_storeu_ps(out_dist2.as_mut_ptr().add(base), d2);
            _mm256_storeu_ps(out_fade.as_mut_ptr().add(base), fade);

            let m_dist = _mm256_cmp_ps::<_CMP_LE_OQ>(d2, vmax_d2);
            let m_size = _mm256_cmp_ps::<_CMP_GE_OQ>(projected, threshold);
            let m_fade = _mm256_cmp_ps::<_CMP_GT_OQ>(fade, vzero);
            let mask8 = (_mm256_movemask_ps(_mm256_and_ps(_mm256_and_ps(m_dist, m_size), m_fade))
                as u32)
                & group_valid;
            survive |= u64::from(mask8) << base;
        }
        let len_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        survive & len_mask
    }
}

/// 16-strand AVX-512F+VL+FMA distance-size-fade evaluator over a 64-lane [`LookSoa64`] block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
#[allow(dead_code)]
pub(crate) unsafe fn eval_distance_size_fade_64_avx512(
    soa: &LookSoa64,
    len: usize,
    cam: &GatherCameraParams,
    out_dist2: &mut [f32; BLOCK_ENTITIES],
    out_fade: &mut [f32; BLOCK_ENTITIES],
) -> u64 {
    use std::arch::x86_64::*;

    let n = len.min(BLOCK_ENTITIES);
    if n == 0 || soa.valid_mask == 0 {
        return 0;
    }
    // SAFETY: `LookSoa64` is 64-byte aligned with 64 `f32` lanes; AVX-512F+VL+FMA enabled.
    unsafe {
        let vox = _mm512_set1_ps(cam.origin[0]);
        let voy = _mm512_set1_ps(cam.origin[1]);
        let voz = _mm512_set1_ps(cam.origin[2]);
        let vmax_d2 = _mm512_set1_ps(cam.max_dist2);
        let vsize_scale = _mm512_set1_ps(cam.size_scale);
        let vzero = _mm512_setzero_ps();
        let vone = _mm512_set1_ps(1.0);

        let mut survive = 0u64;
        let groups = n.div_ceil(16);
        for g in 0..groups {
            let base = g * 16;
            let group_valid = ((soa.valid_mask >> base) & 0xFFFF) as __mmask16;
            if group_valid == 0 {
                continue;
            }
            let dx = _mm512_sub_ps(_mm512_load_ps(soa.px.as_ptr().add(base)), vox);
            let dy = _mm512_sub_ps(_mm512_load_ps(soa.py.as_ptr().add(base)), voy);
            let dz = _mm512_sub_ps(_mm512_load_ps(soa.pz.as_ptr().add(base)), voz);
            let d2 = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
            let dist = _mm512_sqrt_ps(d2);

            let radius = _mm512_load_ps(soa.radius.as_ptr().add(base));
            let min_sz = _mm512_load_ps(soa.min_size.as_ptr().add(base));
            let projected = _mm512_mul_ps(radius, vsize_scale);
            let threshold = _mm512_mul_ps(min_sz, dist);

            let inv_span = _mm512_load_ps(soa.inv_fade_span.as_ptr().add(base));
            let far_scaled = _mm512_load_ps(soa.fade_far_scaled.as_ptr().add(base));
            let fade_raw = _mm512_fnmadd_ps(dist, inv_span, far_scaled);
            let fade = _mm512_min_ps(_mm512_max_ps(fade_raw, vzero), vone);

            _mm512_storeu_ps(out_dist2.as_mut_ptr().add(base), d2);
            _mm512_storeu_ps(out_fade.as_mut_ptr().add(base), fade);

            let m_dist = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, vmax_d2);
            let m_size = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(projected, threshold);
            let m_fade = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(fade, vzero);
            let mask16 = m_dist & m_size & m_fade & group_valid;
            survive |= u64::from(mask16) << base;
        }
        let len_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        survive & len_mask
    }
}

/// Dispatches 64-entity distance-size-fade math across runtime-detected AVX-512 / AVX2+FMA / scalar.
#[inline]
#[allow(dead_code)]
pub(crate) fn eval_distance_size_fade_64(
    soa: &LookSoa64,
    len: usize,
    cam: &GatherCameraParams,
    tier: CpuTier,
    out_dist2: &mut [f32; BLOCK_ENTITIES],
    out_fade: &mut [f32; BLOCK_ENTITIES],
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    match tier {
        CpuTier::Avx512
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("fma") =>
        {
            // SAFETY: Runtime CPUID verified AVX-512F + VL + FMA.
            unsafe { eval_distance_size_fade_64_avx512(soa, len, cam, out_dist2, out_fade) }
        }
        CpuTier::Avx512 | CpuTier::Avx2
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") =>
        {
            // SAFETY: Runtime CPUID verified AVX2 + FMA.
            unsafe { eval_distance_size_fade_64_avx2(soa, len, cam, out_dist2, out_fade) }
        }
        _ => eval_distance_size_fade_64_scalar(soa, len, cam, out_dist2, out_fade),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        eval_distance_size_fade_64_scalar(soa, len, cam, out_dist2, out_fade)
    }
}

/// Executes the read-only Look phase on one 64-entity block (`block_start..block_start + len`):
/// lockstep 4-hop software prefetching + SIMD distance-size-fade evaluation + deterministic
/// ascending-lane compaction into `out`.
///
/// # Safety
/// Every non-null address in `entity_ptrs` and its `component -> part -> model` chain must be
/// valid for read-only access for the duration of this call.
#[allow(dead_code)]
pub unsafe fn look_block_64(
    entity_ptrs: &[usize],
    block_start: u32,
    cam: &GatherCameraParams,
    tier: CpuTier,
    out: &mut LookBlockResult,
) {
    let len = entity_ptrs.len().min(BLOCK_ENTITIES);
    if len == 0 {
        out.count = 0;
        return;
    }
    let mut soa = LookSoa64::zeroed();
    // SAFETY: Caller upholds read-only pointer validity.
    unsafe { prefetch_and_unpack_block_64(&entity_ptrs[..len], cam.required_rt_mask, &mut soa) };
    if soa.valid_mask == 0 {
        out.count = 0;
        return;
    }
    let mut dist2 = [0.0f32; BLOCK_ENTITIES];
    let mut fade = [0.0f32; BLOCK_ENTITIES];
    let mut mask = eval_distance_size_fade_64(&soa, len, cam, tier, &mut dist2, &mut fade);
    let mut count = 0usize;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        out.verdicts[count] = LookVerdict {
            entity_index: block_start + lane as u32,
            entity_id: soa.entity_ids[lane],
            model_ptr: soa.model_ptrs[lane],
            blas_handle: soa.blas_handles[lane],
            dist2: dist2[lane],
            fade: fade[lane],
        };
        count += 1;
        mask &= mask - 1;
    }
    out.count = count;
}

#[allow(dead_code)]
const BLOCK_FREE: u8 = 0;
#[allow(dead_code)]
const BLOCK_HELPER_CLAIMED: u8 = 1;
#[allow(dead_code)]
const BLOCK_HELPER_READY: u8 = 2;
#[allow(dead_code)]
const BLOCK_WALKER_STOLEN: u8 = 3;

#[allow(dead_code)]
struct TwoPhaseJob {
    entities: Arc<[usize]>,
    cam: GatherCameraParams,
    tier: CpuTier,
    num_blocks: usize,
    walker_block: AtomicUsize,
    cancelled: AtomicBool,
    states: Vec<AtomicU8>,
    results: Vec<UnsafeCell<LookBlockResult>>,
    helper_blocks_completed: AtomicU64,
    helper_blocks_discarded: AtomicU64,
    #[cfg(test)]
    test_stall_gate: Option<Arc<(Mutex<bool>, Condvar)>>,
    #[cfg(test)]
    test_helper_entered_stall: Option<Arc<AtomicBool>>,
}

// SAFETY: `results[b]` is written ONLY by the single helper thread while `states[b]` is
// `BLOCK_HELPER_CLAIMED`, published via `Release` CAS to `BLOCK_HELPER_READY`, and read by
// the walk thread ONLY after `Acquire` observing `BLOCK_HELPER_READY`. Stolen blocks are
// computed in stack-local memory on the walk thread and discarded by the helper.
unsafe impl Sync for TwoPhaseJob {}
unsafe impl Send for TwoPhaseJob {}

#[allow(dead_code)]
struct HelperShared {
    lock: Mutex<HelperState>,
    cv: Condvar,
}

#[allow(dead_code)]
struct HelperState {
    active_job: Option<Arc<TwoPhaseJob>>,
    job_epoch: u64,
    shutdown: bool,
}

/// Telemetry returned by one [`ParallelRtGatherHelper::walk_two_phase`] pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(dead_code)]
pub struct TwoPhaseWalkStats {
    pub blocks_total: usize,
    pub blocks_from_helper: usize,
    pub blocks_stolen_or_local: usize,
    pub entities_committed: usize,
}

/// Non-blocking low-priority background Look helper paired with an ordered walk-thread Commit.
///
/// The helper runs at `THREAD_PRIORITY_BELOW_NORMAL` so it never preempts render, subrender,
/// or job-pool threads. If the helper is preempted mid-block, the walk thread immediately
/// steals the block and computes it locally with zero waiting; the helper later discards the
/// stale block atomically when it resumes.
#[allow(dead_code)]
pub struct ParallelRtGatherHelper {
    shared: Arc<HelperShared>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[allow(dead_code)]
impl ParallelRtGatherHelper {
    /// Spawns the low-priority `pegasus-rt-look` helper thread.
    pub fn spawn() -> Self {
        let shared = Arc::new(HelperShared {
            lock: Mutex::new(HelperState {
                active_job: None,
                job_epoch: 0,
                shutdown: false,
            }),
            cv: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("pegasus-rt-look".to_owned())
            .spawn(move || {
                #[cfg(windows)]
                {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    // SAFETY: Current thread pseudo-handle and documented Win32 priority constant.
                    unsafe {
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                    }
                }
                Self::worker_loop(worker_shared);
            })
            .ok();
        Self { shared, handle }
    }

    fn worker_loop(shared: Arc<HelperShared>) {
        let mut last_epoch = 0u64;
        loop {
            let job = {
                let mut guard = shared.lock.lock().unwrap_or_else(|e| e.into_inner());
                while !guard.shutdown
                    && (guard.active_job.is_none() || guard.job_epoch == last_epoch)
                {
                    guard = shared.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                if guard.shutdown {
                    return;
                }
                last_epoch = guard.job_epoch;
                guard.active_job.clone()
            };
            let Some(job) = job else {
                continue;
            };
            let mut next_block = 1usize;
            while !job.cancelled.load(Ordering::Acquire) {
                let ahead = job.walker_block.load(Ordering::Acquire).saturating_add(1);
                if next_block < ahead {
                    next_block = ahead;
                }
                if next_block >= job.num_blocks {
                    break;
                }
                let b = next_block;
                next_block += 1;
                if job.states[b]
                    .compare_exchange(
                        BLOCK_FREE,
                        BLOCK_HELPER_CLAIMED,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_err()
                {
                    continue;
                }

                #[cfg(test)]
                if let Some(gate) = &job.test_stall_gate {
                    if let Some(flag) = &job.test_helper_entered_stall {
                        flag.store(true, Ordering::Release);
                    }
                    let mut released = gate.0.lock().unwrap_or_else(|e| e.into_inner());
                    while !*released {
                        released = gate.1.wait(released).unwrap_or_else(|e| e.into_inner());
                    }
                }

                let start = b * BLOCK_ENTITIES;
                let end = (start + BLOCK_ENTITIES).min(job.entities.len());
                // SAFETY: `states[b] == BLOCK_HELPER_CLAIMED` grants this single helper exclusive
                // mutable ownership of `results[b]`; walker never reads `results[b]` unless
                // `states[b] == BLOCK_HELPER_READY`.
                unsafe {
                    let out = &mut *job.results[b].get();
                    look_block_64(
                        &job.entities[start..end],
                        start as u32,
                        &job.cam,
                        job.tier,
                        out,
                    );
                }

                if job.states[b]
                    .compare_exchange(
                        BLOCK_HELPER_CLAIMED,
                        BLOCK_HELPER_READY,
                        Ordering::Release,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    job.helper_blocks_completed.fetch_add(1, Ordering::Relaxed);
                } else {
                    // Walker stole this block while helper was computing/preempted -> discard cleanly!
                    job.helper_blocks_discarded.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// Executes a 2-phase 64-entity gather walk:
    /// - Publishes read-only Look blocks to the low-priority helper thread,
    /// - Steals and runs any unfinished block immediately on the walk thread (zero stall!),
    /// - Runs `commit` strictly on the walk thread in deterministic ascending entity order.
    ///
    /// # Safety
    /// Every non-null entity pointer in `entities` and its `component -> part -> model` chain
    /// must remain valid for read-only access until the walk finishes and no helper holds the job.
    pub unsafe fn walk_two_phase<F>(
        &self,
        entities: Arc<[usize]>,
        cam: GatherCameraParams,
        tier: CpuTier,
        mut commit: F,
    ) -> TwoPhaseWalkStats
    where
        F: FnMut(&LookVerdict),
    {
        #[cfg(test)]
        {
            unsafe {
                self.walk_two_phase_inner(entities, cam, tier, None, None, &mut commit)
                    .0
            }
        }
        #[cfg(not(test))]
        {
            unsafe { self.walk_two_phase_inner(entities, cam, tier, &mut commit) }
        }
    }

    #[cfg(not(test))]
    unsafe fn walk_two_phase_inner<F>(
        &self,
        entities: Arc<[usize]>,
        cam: GatherCameraParams,
        tier: CpuTier,
        commit: &mut F,
    ) -> TwoPhaseWalkStats
    where
        F: FnMut(&LookVerdict),
    {
        let num_blocks = entities.len().div_ceil(BLOCK_ENTITIES);
        if num_blocks == 0 {
            return TwoPhaseWalkStats::default();
        }
        let job = Arc::new(TwoPhaseJob {
            entities,
            cam,
            tier,
            num_blocks,
            walker_block: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            states: (0..num_blocks).map(|_| AtomicU8::new(BLOCK_FREE)).collect(),
            results: (0..num_blocks)
                .map(|_| UnsafeCell::new(LookBlockResult::empty()))
                .collect(),
            helper_blocks_completed: AtomicU64::new(0),
            helper_blocks_discarded: AtomicU64::new(0),
        });
        unsafe { self.drive_walk_job(job, commit) }
    }

    #[cfg(test)]
    unsafe fn walk_two_phase_inner<F>(
        &self,
        entities: Arc<[usize]>,
        cam: GatherCameraParams,
        tier: CpuTier,
        test_stall_gate: Option<Arc<(Mutex<bool>, Condvar)>>,
        test_helper_entered_stall: Option<Arc<AtomicBool>>,
        commit: &mut F,
    ) -> (TwoPhaseWalkStats, Arc<TwoPhaseJob>)
    where
        F: FnMut(&LookVerdict),
    {
        let num_blocks = entities.len().div_ceil(BLOCK_ENTITIES);
        let job = Arc::new(TwoPhaseJob {
            entities,
            cam,
            tier,
            num_blocks,
            walker_block: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            states: (0..num_blocks).map(|_| AtomicU8::new(BLOCK_FREE)).collect(),
            results: (0..num_blocks)
                .map(|_| UnsafeCell::new(LookBlockResult::empty()))
                .collect(),
            helper_blocks_completed: AtomicU64::new(0),
            helper_blocks_discarded: AtomicU64::new(0),
            test_stall_gate,
            test_helper_entered_stall,
        });
        if num_blocks == 0 {
            return (TwoPhaseWalkStats::default(), job);
        }
        let stats = unsafe { self.drive_walk_job(Arc::clone(&job), commit) };
        (stats, job)
    }

    unsafe fn drive_walk_job<F>(&self, job: Arc<TwoPhaseJob>, commit: &mut F) -> TwoPhaseWalkStats
    where
        F: FnMut(&LookVerdict),
    {
        if job.num_blocks > 1 && self.handle.is_some() {
            let mut guard = self.shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.job_epoch = guard.job_epoch.wrapping_add(1);
            guard.active_job = Some(Arc::clone(&job));
            drop(guard);
            self.shared.cv.notify_one();
        }

        let mut stats = TwoPhaseWalkStats {
            blocks_total: job.num_blocks,
            ..Default::default()
        };
        let mut local_result = LookBlockResult::empty();

        for b in 0..job.num_blocks {
            job.walker_block.store(b, Ordering::Release);
            let prev = if job.states[b].load(Ordering::Acquire) == BLOCK_HELPER_READY {
                BLOCK_HELPER_READY
            } else {
                // Non-blocking steal: never wait on a preempted or busy helper!
                job.states[b].swap(BLOCK_WALKER_STOLEN, Ordering::AcqRel)
            };

            let verdicts: &[LookVerdict] = if prev == BLOCK_HELPER_READY {
                stats.blocks_from_helper += 1;
                // SAFETY: Helper published `BLOCK_HELPER_READY` with `Release` and will never
                // write `results[b]` again.
                unsafe { (&*job.results[b].get()).slice() }
            } else {
                stats.blocks_stolen_or_local += 1;
                let start = b * BLOCK_ENTITIES;
                let end = (start + BLOCK_ENTITIES).min(job.entities.len());
                // SAFETY: Walk thread computes locally into stack-owned `local_result`.
                unsafe {
                    look_block_64(
                        &job.entities[start..end],
                        start as u32,
                        &job.cam,
                        job.tier,
                        &mut local_result,
                    );
                }
                local_result.slice()
            };

            // Ordered Commit phase on walk thread preserving exact deterministic RAGE order.
            for v in verdicts {
                commit(v);
                stats.entities_committed += 1;
            }
        }

        // Cancel immediately without blocking on any preempted helper.
        job.cancelled.store(true, Ordering::Release);
        {
            let mut guard = self.shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            if guard
                .active_job
                .as_ref()
                .is_some_and(|cur| Arc::ptr_eq(cur, &job))
            {
                guard.active_job = None;
            }
        }
        stats
    }
}

impl Drop for ParallelRtGatherHelper {
    fn drop(&mut self) {
        {
            let mut guard = self.shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = &guard.active_job {
                job.cancelled.store(true, Ordering::Release);
            }
            guard.active_job = None;
            guard.shutdown = true;
        }
        self.shared.cv.notify_all();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Prefetches the next 64-entity SoA block (`elem + BLOCK_ENTITIES`) across all 4
/// columns (`xs`, `ys`, `zs`, `r2s`) into L1 cache (`_MM_HINT_T0`) on x86-64.
#[inline(always)]
unsafe fn prefetch_soa_block_64(
    xs: *const f32,
    ys: *const f32,
    zs: *const f32,
    r2s: *const f32,
    next_elem: usize,
) {
    // 64 f32s = 256 bytes = 4 cache lines (64 B each) per SoA column.
    for line in [0usize, 16, 32, 48] {
        let off = next_elem + line;
        // SAFETY: Caller verified `next_elem + 64 <= total_elems` (non-faulting L1 hint).
        unsafe {
            prefetch_l1(xs.add(off));
            prefetch_l1(ys.add(off));
            prefetch_l1(zs.add(off));
            prefetch_l1(r2s.add(off));
        }
    }
}

/// 2-phase 64-entity Look+Commit live hook for B1 (`+0x0298_7E60`):
/// processes 8 SoA8 chunks (64 entities) per block, issuing L1 software prefetch
/// waves for the next 64-entity block, running read-only SIMD Look into a cache-hot
/// stack staging buffer (zero output-buffer aliasing during Look), and then performing
/// deterministic ordered Commit to `out_indices`/`out_dist2`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gather_capsule_sphere_cull_2phase_impl(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    soa: *const SphereSoA8,
    start_chunk: u32,
    end_chunk: u32,
    seg_start: *const [f32; 4],
    seg_end: *const [f32; 4],
    tier: CpuTier,
) -> u32 {
    if start_chunk >= end_chunk {
        return out_count;
    }
    // SAFETY: Caller guarantees valid SoA8 header, endpoints, and output buffers.
    let hdr = unsafe { &*soa };
    let mut out = out_count as usize;
    let mut blk_start = start_chunk;
    let mut stage_idx = [0u32; BLOCK_ENTITIES];
    let mut stage_d2 = [0.0f32; BLOCK_ENTITIES];

    while blk_start < end_chunk {
        let blk_end = blk_start.saturating_add(8).min(end_chunk);
        if blk_end.saturating_add(8) <= end_chunk {
            // SAFETY: `blk_end * 8 + 64 <= end_chunk * 8`.
            unsafe {
                prefetch_soa_block_64(hdr.xs, hdr.ys, hdr.zs, hdr.r2s, (blk_end as usize) * 8);
            }
        }
        // Phase 1 (Read-only Look into stack staging buffer):
        let k = match tier {
            #[cfg(target_arch = "x86_64")]
            CpuTier::Avx512 => unsafe {
                gather_capsule_sphere_cull_avx512_impl(
                    stage_idx.as_mut_ptr(),
                    stage_d2.as_mut_ptr(),
                    0,
                    soa,
                    blk_start,
                    blk_end,
                    seg_start,
                    seg_end,
                )
            },
            #[cfg(target_arch = "x86_64")]
            CpuTier::Avx2 => unsafe {
                gather_capsule_sphere_cull_avx2_impl(
                    stage_idx.as_mut_ptr(),
                    stage_d2.as_mut_ptr(),
                    0,
                    soa,
                    blk_start,
                    blk_end,
                    seg_start,
                    seg_end,
                )
            },
            _ => unsafe {
                gather_capsule_sphere_cull_scalar_impl(
                    stage_idx.as_mut_ptr(),
                    stage_d2.as_mut_ptr(),
                    0,
                    soa,
                    blk_start,
                    blk_end,
                    seg_start,
                    seg_end,
                )
            },
        } as usize;
        // Phase 2 (Ordered Commit in strict ascending entity index order):
        if k > 0 {
            // SAFETY: Output buffers hold at least `out + k` slots.
            unsafe {
                std::ptr::copy_nonoverlapping(stage_idx.as_ptr(), out_indices.add(out), k);
                std::ptr::copy_nonoverlapping(stage_d2.as_ptr(), out_dist2.add(out), k);
            }
            out += k;
        }
        blk_start = blk_end;
    }
    out as u32
}

/// 2-phase 64-entity Look+Commit live core for B2/B3 (`+0x055B_6100`, `+0x055C_01F0`).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gather_soa4_core_2phase_impl(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    count: i32,
    xs: *const f32,
    ys: *const f32,
    zs: *const f32,
    r2s: *const f32,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
    tier: CpuTier,
) -> u32 {
    if start_chunk4 >= end_chunk4 || xs.is_null() || ys.is_null() || zs.is_null() || r2s.is_null() {
        return out_count;
    }
    let mut out = out_count as usize;
    let mut blk_start = start_chunk4;
    let mut stage_idx = [0u32; BLOCK_ENTITIES];
    let mut stage_d2 = [0.0f32; BLOCK_ENTITIES];

    while blk_start < end_chunk4 {
        let blk_end = blk_start.saturating_add(16).min(end_chunk4);
        if blk_end.saturating_add(16) <= end_chunk4 {
            // SAFETY: `blk_end * 4 + 64 <= end_chunk4 * 4`.
            unsafe {
                prefetch_soa_block_64(xs, ys, zs, r2s, (blk_end as usize) * 4);
            }
        }
        let k = match tier {
            #[cfg(target_arch = "x86_64")]
            CpuTier::Avx512 => unsafe {
                gather_soa4_core_avx512(
                    stage_idx.as_mut_ptr(),
                    stage_d2.as_mut_ptr(),
                    0,
                    count,
                    xs,
                    ys,
                    zs,
                    r2s,
                    blk_start,
                    blk_end,
                    origin,
                )
            },
            #[cfg(target_arch = "x86_64")]
            CpuTier::Avx2 => unsafe {
                gather_soa4_core_avx2(
                    stage_idx.as_mut_ptr(),
                    stage_d2.as_mut_ptr(),
                    0,
                    count,
                    xs,
                    ys,
                    zs,
                    r2s,
                    blk_start,
                    blk_end,
                    origin,
                )
            },
            _ => unsafe {
                gather_soa4_core_scalar(
                    stage_idx.as_mut_ptr(),
                    stage_d2.as_mut_ptr(),
                    0,
                    count,
                    xs,
                    ys,
                    zs,
                    r2s,
                    blk_start,
                    blk_end,
                    origin,
                )
            },
        } as usize;
        if k > 0 {
            // SAFETY: Output buffers hold at least `out + k` slots.
            unsafe {
                std::ptr::copy_nonoverlapping(stage_idx.as_ptr(), out_indices.add(out), k);
                std::ptr::copy_nonoverlapping(stage_d2.as_ptr(), out_dist2.add(out), k);
            }
            out += k;
        }
        blk_start = blk_end;
    }
    out as u32
}

/// 2-phase 64-entity Look+Commit live hook for B4 (`+0x051F_9AE0`).
pub(crate) unsafe fn gather_soa4_sphere_indices_2phase_impl(
    origin: *const [f32; 3],
    chunk4_count: u32,
    total_count: i32,
    out_indices: *mut u32,
    soa: *const SpherePtrSoA4,
    tier: CpuTier,
) -> u32 {
    if chunk4_count == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees valid `SpherePtrSoA4` header and output buffer.
    let hdr = unsafe { &*soa };
    let mut out = 0usize;
    let mut blk_start = 0u32;
    let mut stage_idx = [0u32; BLOCK_ENTITIES];
    let mut stage_d2 = [0.0f32; BLOCK_ENTITIES];

    while blk_start < chunk4_count {
        let blk_end = blk_start.saturating_add(16).min(chunk4_count);
        if blk_end.saturating_add(16) <= chunk4_count {
            // SAFETY: `blk_end * 4 + 64 <= chunk4_count * 4`.
            unsafe {
                prefetch_soa_block_64(hdr.xs, hdr.ys, hdr.zs, hdr.r2s, (blk_end as usize) * 4);
            }
        }
        let k = match tier {
            #[cfg(target_arch = "x86_64")]
            CpuTier::Avx512 => unsafe {
                gather_soa4_core_avx512(
                    stage_idx.as_mut_ptr(),
                    stage_d2.as_mut_ptr(),
                    0,
                    total_count,
                    hdr.xs,
                    hdr.ys,
                    hdr.zs,
                    hdr.r2s,
                    blk_start,
                    blk_end,
                    origin,
                )
            },
            #[cfg(target_arch = "x86_64")]
            CpuTier::Avx2 => unsafe {
                gather_soa4_core_avx2(
                    stage_idx.as_mut_ptr(),
                    stage_d2.as_mut_ptr(),
                    0,
                    total_count,
                    hdr.xs,
                    hdr.ys,
                    hdr.zs,
                    hdr.r2s,
                    blk_start,
                    blk_end,
                    origin,
                )
            },
            _ => unsafe {
                gather_soa4_core_scalar(
                    stage_idx.as_mut_ptr(),
                    stage_d2.as_mut_ptr(),
                    0,
                    total_count,
                    hdr.xs,
                    hdr.ys,
                    hdr.zs,
                    hdr.r2s,
                    blk_start,
                    blk_end,
                    origin,
                )
            },
        } as usize;
        if k > 0 {
            // SAFETY: Output buffer holds at least `out + k` slots.
            unsafe {
                std::ptr::copy_nonoverlapping(stage_idx.as_ptr(), out_indices.add(out), k);
            }
            out += k;
        }
        blk_start = blk_end;
    }
    out as u32
}

extern "system" fn gather_capsule_sphere_cull_2phase_avx512(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    soa: *const SphereSoA8,
    start_chunk: u32,
    end_chunk: u32,
    seg_start: *const [f32; 4],
    seg_end: *const [f32; 4],
) -> u32 {
    // SAFETY: Installed only on AVX-512F+VL+FMA CPUs when `PEGASUS_RT_GATHER_2PHASE=1`.
    unsafe {
        gather_capsule_sphere_cull_2phase_impl(
            out_indices,
            out_dist2,
            out_count,
            soa,
            start_chunk,
            end_chunk,
            seg_start,
            seg_end,
            CpuTier::Avx512,
        )
    }
}

extern "system" fn gather_capsule_sphere_cull_2phase_avx2(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    soa: *const SphereSoA8,
    start_chunk: u32,
    end_chunk: u32,
    seg_start: *const [f32; 4],
    seg_end: *const [f32; 4],
) -> u32 {
    // SAFETY: Installed only on AVX2+FMA CPUs when `PEGASUS_RT_GATHER_2PHASE=1`.
    unsafe {
        gather_capsule_sphere_cull_2phase_impl(
            out_indices,
            out_dist2,
            out_count,
            soa,
            start_chunk,
            end_chunk,
            seg_start,
            seg_end,
            CpuTier::Avx2,
        )
    }
}

extern "system" fn gather_capsule_sphere_cull_2phase_scalar(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    soa: *const SphereSoA8,
    start_chunk: u32,
    end_chunk: u32,
    seg_start: *const [f32; 4],
    seg_end: *const [f32; 4],
) -> u32 {
    // SAFETY: Portable 2-phase 64-entity Look+Commit scalar fallback.
    unsafe {
        gather_capsule_sphere_cull_2phase_impl(
            out_indices,
            out_dist2,
            out_count,
            soa,
            start_chunk,
            end_chunk,
            seg_start,
            seg_end,
            CpuTier::Scalar,
        )
    }
}

extern "system" fn gather_component_soa4_2phase_avx512(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    table: *const ComponentTableView,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    // SAFETY: Installed only on AVX-512F+VL+FMA CPUs when `PEGASUS_RT_GATHER_2PHASE=1`.
    let (count, xs, ys, zs, r2s) = unsafe { resolve_component_table(table) };
    unsafe {
        gather_soa4_core_2phase_impl(
            out_indices,
            out_dist2,
            out_count,
            count,
            xs,
            ys,
            zs,
            r2s,
            start_chunk4,
            end_chunk4,
            origin,
            CpuTier::Avx512,
        )
    }
}

extern "system" fn gather_component_soa4_2phase_avx2(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    table: *const ComponentTableView,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    // SAFETY: Installed only on AVX2+FMA CPUs when `PEGASUS_RT_GATHER_2PHASE=1`.
    let (count, xs, ys, zs, r2s) = unsafe { resolve_component_table(table) };
    unsafe {
        gather_soa4_core_2phase_impl(
            out_indices,
            out_dist2,
            out_count,
            count,
            xs,
            ys,
            zs,
            r2s,
            start_chunk4,
            end_chunk4,
            origin,
            CpuTier::Avx2,
        )
    }
}

extern "system" fn gather_component_soa4_2phase_scalar(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    table: *const ComponentTableView,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    // SAFETY: Portable 2-phase 64-entity Look+Commit scalar fallback.
    let (count, xs, ys, zs, r2s) = unsafe { resolve_component_table(table) };
    unsafe {
        gather_soa4_core_2phase_impl(
            out_indices,
            out_dist2,
            out_count,
            count,
            xs,
            ys,
            zs,
            r2s,
            start_chunk4,
            end_chunk4,
            origin,
            CpuTier::Scalar,
        )
    }
}

extern "system" fn gather_global_soa4_2phase_avx512(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    let table = GLOBAL_SOA4_TABLE_ADDR.load(Ordering::Acquire) as *const ComponentTableView;
    if table.is_null() {
        return out_count;
    }
    gather_component_soa4_2phase_avx512(
        out_indices,
        out_dist2,
        out_count,
        table,
        start_chunk4,
        end_chunk4,
        origin,
    )
}

extern "system" fn gather_global_soa4_2phase_avx2(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    let table = GLOBAL_SOA4_TABLE_ADDR.load(Ordering::Acquire) as *const ComponentTableView;
    if table.is_null() {
        return out_count;
    }
    gather_component_soa4_2phase_avx2(
        out_indices,
        out_dist2,
        out_count,
        table,
        start_chunk4,
        end_chunk4,
        origin,
    )
}

extern "system" fn gather_global_soa4_2phase_scalar(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    start_chunk4: u32,
    end_chunk4: u32,
    origin: *const [f32; 3],
) -> u32 {
    let table = GLOBAL_SOA4_TABLE_ADDR.load(Ordering::Acquire) as *const ComponentTableView;
    if table.is_null() {
        return out_count;
    }
    gather_component_soa4_2phase_scalar(
        out_indices,
        out_dist2,
        out_count,
        table,
        start_chunk4,
        end_chunk4,
        origin,
    )
}

extern "system" fn gather_soa4_sphere_indices_2phase_avx512(
    origin: *const [f32; 3],
    chunk4_count: u32,
    total_count: i32,
    out_indices: *mut u32,
    soa: *const SpherePtrSoA4,
) -> u32 {
    // SAFETY: Installed only on AVX-512F+VL+FMA CPUs when `PEGASUS_RT_GATHER_2PHASE=1`.
    unsafe {
        gather_soa4_sphere_indices_2phase_impl(
            origin,
            chunk4_count,
            total_count,
            out_indices,
            soa,
            CpuTier::Avx512,
        )
    }
}

extern "system" fn gather_soa4_sphere_indices_2phase_avx2(
    origin: *const [f32; 3],
    chunk4_count: u32,
    total_count: i32,
    out_indices: *mut u32,
    soa: *const SpherePtrSoA4,
) -> u32 {
    // SAFETY: Installed only on AVX2+FMA CPUs when `PEGASUS_RT_GATHER_2PHASE=1`.
    unsafe {
        gather_soa4_sphere_indices_2phase_impl(
            origin,
            chunk4_count,
            total_count,
            out_indices,
            soa,
            CpuTier::Avx2,
        )
    }
}

extern "system" fn gather_soa4_sphere_indices_2phase_scalar(
    origin: *const [f32; 3],
    chunk4_count: u32,
    total_count: i32,
    out_indices: *mut u32,
    soa: *const SpherePtrSoA4,
) -> u32 {
    // SAFETY: Portable 2-phase 64-entity Look+Commit scalar fallback.
    unsafe {
        gather_soa4_sphere_indices_2phase_impl(
            origin,
            chunk4_count,
            total_count,
            out_indices,
            soa,
            CpuTier::Scalar,
        )
    }
}

// ============================================================================
// Runtime Hook Installer
// ============================================================================

fn select_hooks(
    tier: CpuTier,
    two_phase: bool,
) -> [(&'static str, &'static pegasus_game::hooks::Function, usize); 4] {
    match (tier, two_phase) {
        (CpuTier::Avx512, true) => [
            (
                "gather_capsule_sphere_cull",
                &GATHER_CAPSULE_SPHERE_FN,
                gather_capsule_sphere_cull_2phase_avx512 as *const () as usize,
            ),
            (
                "gather_component_soa4_sphere_cull",
                &GATHER_COMP_SOA4_FN,
                gather_component_soa4_2phase_avx512 as *const () as usize,
            ),
            (
                "gather_global_soa4_sphere_cull",
                &GATHER_GLOBAL_SOA4_FN,
                gather_global_soa4_2phase_avx512 as *const () as usize,
            ),
            (
                "gather_soa4_sphere_indices",
                &GATHER_IDX_SOA4_FN,
                gather_soa4_sphere_indices_2phase_avx512 as *const () as usize,
            ),
        ],
        (CpuTier::Avx2, true) => [
            (
                "gather_capsule_sphere_cull",
                &GATHER_CAPSULE_SPHERE_FN,
                gather_capsule_sphere_cull_2phase_avx2 as *const () as usize,
            ),
            (
                "gather_component_soa4_sphere_cull",
                &GATHER_COMP_SOA4_FN,
                gather_component_soa4_2phase_avx2 as *const () as usize,
            ),
            (
                "gather_global_soa4_sphere_cull",
                &GATHER_GLOBAL_SOA4_FN,
                gather_global_soa4_2phase_avx2 as *const () as usize,
            ),
            (
                "gather_soa4_sphere_indices",
                &GATHER_IDX_SOA4_FN,
                gather_soa4_sphere_indices_2phase_avx2 as *const () as usize,
            ),
        ],
        (CpuTier::Scalar, true) => [
            (
                "gather_capsule_sphere_cull",
                &GATHER_CAPSULE_SPHERE_FN,
                gather_capsule_sphere_cull_2phase_scalar as *const () as usize,
            ),
            (
                "gather_component_soa4_sphere_cull",
                &GATHER_COMP_SOA4_FN,
                gather_component_soa4_2phase_scalar as *const () as usize,
            ),
            (
                "gather_global_soa4_sphere_cull",
                &GATHER_GLOBAL_SOA4_FN,
                gather_global_soa4_2phase_scalar as *const () as usize,
            ),
            (
                "gather_soa4_sphere_indices",
                &GATHER_IDX_SOA4_FN,
                gather_soa4_sphere_indices_2phase_scalar as *const () as usize,
            ),
        ],
        (CpuTier::Avx512, false) => [
            (
                "gather_capsule_sphere_cull",
                &GATHER_CAPSULE_SPHERE_FN,
                gather_capsule_sphere_cull_avx512 as *const () as usize,
            ),
            (
                "gather_component_soa4_sphere_cull",
                &GATHER_COMP_SOA4_FN,
                gather_component_soa4_avx512 as *const () as usize,
            ),
            (
                "gather_global_soa4_sphere_cull",
                &GATHER_GLOBAL_SOA4_FN,
                gather_global_soa4_avx512 as *const () as usize,
            ),
            (
                "gather_soa4_sphere_indices",
                &GATHER_IDX_SOA4_FN,
                gather_soa4_sphere_indices_avx512 as *const () as usize,
            ),
        ],
        (CpuTier::Avx2, false) => [
            (
                "gather_capsule_sphere_cull",
                &GATHER_CAPSULE_SPHERE_FN,
                gather_capsule_sphere_cull_avx2 as *const () as usize,
            ),
            (
                "gather_component_soa4_sphere_cull",
                &GATHER_COMP_SOA4_FN,
                gather_component_soa4_avx2 as *const () as usize,
            ),
            (
                "gather_global_soa4_sphere_cull",
                &GATHER_GLOBAL_SOA4_FN,
                gather_global_soa4_avx2 as *const () as usize,
            ),
            (
                "gather_soa4_sphere_indices",
                &GATHER_IDX_SOA4_FN,
                gather_soa4_sphere_indices_avx2 as *const () as usize,
            ),
        ],
        (CpuTier::Scalar, false) => [
            (
                "gather_capsule_sphere_cull",
                &GATHER_CAPSULE_SPHERE_FN,
                gather_capsule_sphere_cull_scalar as *const () as usize,
            ),
            (
                "gather_component_soa4_sphere_cull",
                &GATHER_COMP_SOA4_FN,
                gather_component_soa4_scalar as *const () as usize,
            ),
            (
                "gather_global_soa4_sphere_cull",
                &GATHER_GLOBAL_SOA4_FN,
                gather_global_soa4_scalar as *const () as usize,
            ),
            (
                "gather_soa4_sphere_indices",
                &GATHER_IDX_SOA4_FN,
                gather_soa4_sphere_indices_scalar as *const () as usize,
            ),
        ],
    }
}

/// Installs Pass 42 + Phase 2 RT/spatial scene gather SIMD replacements on retail code.
///
/// Dispatches 2-phase 64-entity L1-prefetched Look+Commit kernels when
/// `PEGASUS_RT_GATHER_2PHASE=1` (default ON), or single-pass non-prefetched SIMD
/// kernels when `PEGASUS_RT_GATHER_2PHASE=0`, across AVX-512, AVX2+FMA, and scalar.
pub fn install(build_hash: &str, img: TitleImage) {
    if build_hash != RETAIL_TITLE_HASH || !rt_gather_simd_enabled() {
        return;
    }

    let tier = detect_cpu_tier();
    let two_phase_on = rt_gather_2phase_enabled();
    let hooks = select_hooks(tier, two_phase_on);

    // Publish global `ComponentTableView` address before patching `+0x055C_01F0`.
    GLOBAL_SOA4_TABLE_ADDR.store(img.rva(GLOBAL_SOA4_TABLE_RVA), Ordering::Release);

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
                    "title_hooks: installed Pass 42 RT/spatial gather SIMD kernel"
                );
            }
            Err(err) => {
                tracing::warn!(
                    kernel = name,
                    tier = ?tier,
                    rva = format_args!("{:#x}", func.rva),
                    "title_hooks: Pass 42 RT/spatial gather SIMD replace failed: {err}"
                );
            }
        }
    }
    tracing::info!(
        installed,
        total = hooks.len(),
        tier = ?tier,
        two_phase = two_phase_on,
        "title_hooks: Pass 42 RT/spatial gather SIMD setup complete"
    );
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::Path;
    use std::time::Instant;

    use super::*;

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

        fn next_edge_f32(&mut self) -> f32 {
            match self.next_u32() & 0x1F {
                0 => 0.0,
                1 => -0.0,
                2 => f32::NAN,
                3 => f32::from_bits(0xFFC0_0001),
                4 => f32::INFINITY,
                5 => f32::NEG_INFINITY,
                6 => f32::MAX,
                7 => f32::MIN,
                8 => f32::from_bits(0x0000_0001),
                9 => f32::from_bits(0x8000_0001),
                _ => self.next_f32_range(-50.0, 50.0),
            }
        }
    }

    fn assert_f32_slice_bit_eq(a: &[f32], b: &[f32], ctx: &str) {
        assert_eq!(a.len(), b.len(), "len mismatch ({ctx})");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            if x.is_nan() && y.is_nan() {
                continue;
            }
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "f32 mismatch at [{i}] ({ctx}): left={x} ({:#010x}) right={y} ({:#010x})",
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
        assert!(!parse_enabled_env(Some("0")));
        assert!(!parse_enabled_env(Some("off")));
        assert!(!parse_enabled_env(Some("FALSE")));
        assert!(!parse_enabled_env(Some("no")));
    }

    #[test]
    fn gather_tangent_one_ulp_and_count_boundaries() {
        // One 16-lane group, an 8-lane tail and (for SoA4) a 4-lane tail.
        // Each group has an exact tangent, a miss, a hit and an unordered radius.
        let r2s = [1.0, 1.0f32.next_down(), 1.0f32.next_up(), f32::NAN].repeat(7);
        let zeros = [0.0; 28];
        let ones = [1.0; 28];
        let xs = [0.0, 0.5, 1.0, 0.5].repeat(7);
        let spheres = SphereSoA8 {
            count: 22,
            _pad: 0,
            xs: xs.as_ptr(),
            ys: ones.as_ptr(),
            zs: zeros.as_ptr(),
            r2s: r2s.as_ptr(),
        };
        let points = SpherePtrSoA4 {
            _pad0: 0,
            xs: zeros.as_ptr(),
            _pad1: 0,
            ys: ones.as_ptr(),
            _pad2: 0,
            zs: zeros.as_ptr(),
            _pad3: 0,
            r2s: r2s.as_ptr(),
        };
        let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma");
        for (enabled, capsule, indices) in [
            (
                true,
                gather_capsule_sphere_cull_scalar
                    as extern "system" fn(_, _, _, _, _, _, _, _) -> _,
                gather_soa4_sphere_indices_scalar as extern "system" fn(_, _, _, _, _) -> _,
            ),
            (
                avx2,
                gather_capsule_sphere_cull_avx2,
                gather_soa4_sphere_indices_avx2,
            ),
            (
                avx512,
                gather_capsule_sphere_cull_avx512,
                gather_soa4_sphere_indices_avx512,
            ),
        ] {
            if !enabled {
                continue;
            }
            let mut out = [u32::MAX; 32];
            let mut distances = [-1.0; 32];
            let n = capsule(
                out.as_mut_ptr(),
                distances.as_mut_ptr(),
                1,
                &spheres,
                0,
                3,
                &[0.0; 4],
                &[1.0, 0.0, 0.0, 0.0],
            );
            assert_eq!(n, 12);
            assert_eq!(
                &out[..12],
                &[u32::MAX, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
            );
            assert_eq!(distances[0], -1.0);
            assert_eq!(&distances[1..12], &[1.0; 11]);
            assert_eq!(&distances[12..], &[-1.0; 20]);
            assert_eq!(&out[12..], &[u32::MAX; 20]);

            out.fill(u32::MAX);
            assert_eq!(indices(&[0.0; 3], 7, 26, out.as_mut_ptr(), &points), 13);
            assert_eq!(&out[..13], &[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]);
            assert_eq!(&out[13..], &[u32::MAX; 19]);
        }
    }

    #[test]
    fn diff_fuzz_b1_capsule_sphere_cull_10k() {
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let has_avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma");

        let mut rng = Rng::new(0xB1_5EED_0042);
        let canary_u32 = 0xCAFE_BABEu32;
        let canary_f32 = f32::from_bits(0x3F12_3456);

        for case in 0..10_000usize {
            let total_chunks = match case {
                0 => 0u32,
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 5,
                5 => 7,
                _ => (rng.next_u32() % 9) + 1,
            };
            let start_chunk = if case == 6 {
                total_chunks
            } else if case == 7 {
                total_chunks + 1
            } else if total_chunks == 0 {
                0
            } else {
                rng.next_u32() % total_chunks
            };
            let end_chunk = if case == 6 || case == 7 {
                total_chunks
            } else {
                start_chunk + (rng.next_u32() % (total_chunks - start_chunk + 1))
            };
            let n_elems = (total_chunks as usize) * 8;
            let count = if case == 8 {
                -1i32
            } else if case == 9 || n_elems == 0 {
                0i32
            } else {
                (rng.next_u32() as usize % (n_elems + 3)) as i32
            };

            let edge = (case & 15) == 0;
            let mut xs = Vec::with_capacity(n_elems);
            let mut ys = Vec::with_capacity(n_elems);
            let mut zs = Vec::with_capacity(n_elems);
            let mut r2s = Vec::with_capacity(n_elems);
            for _ in 0..n_elems {
                if edge {
                    xs.push(rng.next_edge_f32());
                    ys.push(rng.next_edge_f32());
                    zs.push(rng.next_edge_f32());
                    r2s.push(rng.next_edge_f32());
                } else {
                    xs.push(rng.next_f32_range(-20.0, 20.0));
                    ys.push(rng.next_f32_range(-20.0, 20.0));
                    zs.push(rng.next_f32_range(-20.0, 20.0));
                    r2s.push(rng.next_f32_range(-5.0, 400.0));
                }
            }

            let seg_start = [
                rng.next_f32_range(-10.0, 10.0),
                rng.next_f32_range(-10.0, 10.0),
                rng.next_f32_range(-10.0, 10.0),
                0.0,
            ];
            let seg_end = if case == 10 || (case & 63) == 10 {
                // Degenerate zero-length segment (`len2 == 0.0 -> NaN -> t = 0.0`).
                seg_start
            } else if case == 11 {
                [f32::NAN, 0.0, 0.0, 0.0]
            } else {
                [
                    rng.next_f32_range(-10.0, 10.0),
                    rng.next_f32_range(-10.0, 10.0),
                    rng.next_f32_range(-10.0, 10.0),
                    0.0,
                ]
            };

            let soa = SphereSoA8 {
                count,
                _pad: 0,
                xs: xs.as_ptr(),
                ys: ys.as_ptr(),
                zs: zs.as_ptr(),
                r2s: r2s.as_ptr(),
            };
            let init_out = rng.next_u32() % 5;
            let cap = (init_out as usize) + n_elems + 16;

            let (mut idx_s, mut d2_s) = (vec![canary_u32; cap], vec![canary_f32; cap]);
            let (mut idx_2, mut d2_2) = (vec![canary_u32; cap], vec![canary_f32; cap]);
            let (mut idx_5, mut d2_5) = (vec![canary_u32; cap], vec![canary_f32; cap]);

            let n_s = unsafe {
                gather_capsule_sphere_cull_scalar_impl(
                    idx_s.as_mut_ptr(),
                    d2_s.as_mut_ptr(),
                    init_out,
                    &soa,
                    start_chunk,
                    end_chunk,
                    &seg_start,
                    &seg_end,
                )
            };

            if has_avx2 {
                let n_2 = unsafe {
                    gather_capsule_sphere_cull_avx2_impl(
                        idx_2.as_mut_ptr(),
                        d2_2.as_mut_ptr(),
                        init_out,
                        &soa,
                        start_chunk,
                        end_chunk,
                        &seg_start,
                        &seg_end,
                    )
                };
                assert_eq!(n_s, n_2, "B1 count mismatch scalar vs avx2 (case {case})");
                assert_eq!(
                    idx_s, idx_2,
                    "B1 idx/canary mismatch scalar vs avx2 (case {case})"
                );
                assert_f32_slice_bit_eq(&d2_s, &d2_2, "B1 d2/canary scalar vs avx2");
            }
            if has_avx512 {
                let n_5 = unsafe {
                    gather_capsule_sphere_cull_avx512_impl(
                        idx_5.as_mut_ptr(),
                        d2_5.as_mut_ptr(),
                        init_out,
                        &soa,
                        start_chunk,
                        end_chunk,
                        &seg_start,
                        &seg_end,
                    )
                };
                assert_eq!(n_s, n_5, "B1 count mismatch scalar vs avx512 (case {case})");
                assert_eq!(
                    idx_s, idx_5,
                    "B1 idx/canary mismatch scalar vs avx512 (case {case})"
                );
                assert_f32_slice_bit_eq(&d2_s, &d2_5, "B1 d2/canary scalar vs avx512");
            }
        }
    }

    #[test]
    fn diff_fuzz_b2_b3_component_soa4_10k() {
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let has_avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma");

        let mut rng = Rng::new(0xB2_5EED_0042);
        let canary_u32 = 0xDEAD_C0DEu32;
        let canary_f32 = f32::from_bits(0x3F87_6543);

        for case in 0..10_000usize {
            // Exercise odd/non-SIMD-aligned chunk counts (0, 1, 2, 3, 5, 7, 15, 17).
            let total_chunks = match case {
                0 => 0u32,
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 4,
                5 => 5,
                6 => 7,
                7 => 15,
                8 => 17,
                _ => (rng.next_u32() % 19) + 1,
            };
            let start_chunk = if case == 9 {
                total_chunks
            } else if case == 10 {
                total_chunks + 2
            } else if total_chunks == 0 {
                0
            } else {
                rng.next_u32() % total_chunks
            };
            let end_chunk = if case == 9 || case == 10 {
                total_chunks
            } else {
                start_chunk + (rng.next_u32() % (total_chunks - start_chunk + 1))
            };

            let n_elems = (total_chunks as usize) * 4;
            let edge = (case & 15) == 0;
            let mut xs = Vec::with_capacity(n_elems);
            let mut ys = Vec::with_capacity(n_elems);
            let mut zs = Vec::with_capacity(n_elems);
            let mut r2s = Vec::with_capacity(n_elems);
            for _ in 0..n_elems {
                if edge {
                    xs.push(rng.next_edge_f32());
                    ys.push(rng.next_edge_f32());
                    zs.push(rng.next_edge_f32());
                    r2s.push(rng.next_edge_f32());
                } else {
                    xs.push(rng.next_f32_range(-30.0, 30.0));
                    ys.push(rng.next_f32_range(-30.0, 30.0));
                    zs.push(rng.next_f32_range(-30.0, 30.0));
                    r2s.push(rng.next_f32_range(-10.0, 900.0));
                }
            }

            let count_elems = if n_elems == 0 {
                0u32
            } else {
                rng.next_u32() % (n_elems as u32 + 3)
            };
            let cols = [
                ComponentColumn {
                    _pad0: 0,
                    stride_a: 4,
                    data: std::ptr::null(),
                    _pad1: 0,
                    count_b: count_elems,
                    _pad2: [0; 0x10],
                },
                ComponentColumn {
                    _pad0: 0,
                    stride_a: 0,
                    data: xs.as_ptr(),
                    _pad1: 0,
                    count_b: 0,
                    _pad2: [0; 0x10],
                },
                ComponentColumn {
                    _pad0: 0,
                    stride_a: 0,
                    data: ys.as_ptr(),
                    _pad1: 0,
                    count_b: 0,
                    _pad2: [0; 0x10],
                },
                ComponentColumn {
                    _pad0: 0,
                    stride_a: 0,
                    data: zs.as_ptr(),
                    _pad1: 0,
                    count_b: 0,
                    _pad2: [0; 0x10],
                },
                ComponentColumn {
                    _pad0: 0,
                    stride_a: 0,
                    data: r2s.as_ptr(),
                    _pad1: 0,
                    count_b: 0,
                    _pad2: [0; 0x10],
                },
            ];

            // Exercise `0xFF` sentinel column index on case 11 and 12.
            let table = ComponentTableView {
                _reserved: 0,
                columns: cols.as_ptr(),
                count_col_idx: if case == 11 { 0xFF } else { 0 },
                x_col_idx: if case == 12 { 0xFF } else { 1 },
                y_col_idx: 2,
                z_col_idx: 3,
                r2_col_idx: 4,
                _pad: [0; 3],
            };
            let origin = [
                rng.next_f32_range(-10.0, 10.0),
                rng.next_f32_range(-10.0, 10.0),
                rng.next_f32_range(-10.0, 10.0),
            ];
            let init_out = rng.next_u32() % 5;
            let cap = (init_out as usize) + n_elems + 16;

            let (mut idx_s, mut d2_s) = (vec![canary_u32; cap], vec![canary_f32; cap]);
            let (mut idx_2, mut d2_2) = (vec![canary_u32; cap], vec![canary_f32; cap]);
            let (mut idx_5, mut d2_5) = (vec![canary_u32; cap], vec![canary_f32; cap]);

            let n_s = unsafe {
                gather_component_soa4_scalar_impl(
                    idx_s.as_mut_ptr(),
                    d2_s.as_mut_ptr(),
                    init_out,
                    &table,
                    start_chunk,
                    end_chunk,
                    &origin,
                )
            };

            if has_avx2 {
                let n_2 = unsafe {
                    gather_component_soa4_avx2_impl(
                        idx_2.as_mut_ptr(),
                        d2_2.as_mut_ptr(),
                        init_out,
                        &table,
                        start_chunk,
                        end_chunk,
                        &origin,
                    )
                };
                assert_eq!(n_s, n_2, "B2 count mismatch scalar vs avx2 (case {case})");
                assert_eq!(
                    idx_s, idx_2,
                    "B2 idx/canary mismatch scalar vs avx2 (case {case})"
                );
                assert_f32_slice_bit_eq(&d2_s, &d2_2, "B2 d2/canary scalar vs avx2");
            }
            if has_avx512 {
                let n_5 = unsafe {
                    gather_component_soa4_avx512_impl(
                        idx_5.as_mut_ptr(),
                        d2_5.as_mut_ptr(),
                        init_out,
                        &table,
                        start_chunk,
                        end_chunk,
                        &origin,
                    )
                };
                assert_eq!(n_s, n_5, "B2 count mismatch scalar vs avx512 (case {case})");
                assert_eq!(
                    idx_s, idx_5,
                    "B2 idx/canary mismatch scalar vs avx512 (case {case})"
                );
                assert_f32_slice_bit_eq(&d2_s, &d2_5, "B2 d2/canary scalar vs avx512");
            }

            // Exercise all global wrappers on the same cases as the direct calls.
            {
                struct RestoreTable(usize);
                impl Drop for RestoreTable {
                    fn drop(&mut self) {
                        GLOBAL_SOA4_TABLE_ADDR.store(self.0, Ordering::Release);
                    }
                }
                let _restore = RestoreTable(
                    GLOBAL_SOA4_TABLE_ADDR.swap(&table as *const _ as usize, Ordering::AcqRel),
                );
                let (mut idx_g, mut d2_g) = (vec![canary_u32; cap], vec![canary_f32; cap]);
                let n_g = gather_global_soa4_scalar(
                    idx_g.as_mut_ptr(),
                    d2_g.as_mut_ptr(),
                    init_out,
                    start_chunk,
                    end_chunk,
                    &origin,
                );
                assert_eq!(n_s, n_g, "B3 scalar count mismatch (case {case})");
                assert_eq!(idx_s, idx_g, "B3 scalar idx mismatch (case {case})");
                assert_f32_slice_bit_eq(&d2_s, &d2_g, "B3 scalar d2 mismatch");
                if has_avx512 {
                    let (mut idx_g, mut d2_g) = (vec![canary_u32; cap], vec![canary_f32; cap]);
                    let n_g = gather_global_soa4_avx512(
                        idx_g.as_mut_ptr(),
                        d2_g.as_mut_ptr(),
                        init_out,
                        start_chunk,
                        end_chunk,
                        &origin,
                    );
                    assert_eq!(n_s, n_g, "B3 avx512 count mismatch (case {case})");
                    assert_eq!(idx_s, idx_g, "B3 avx512 idx mismatch (case {case})");
                    assert_f32_slice_bit_eq(&d2_s, &d2_g, "B3 avx512 d2 mismatch");
                }
                if has_avx2 {
                    let (mut idx_g, mut d2_g) = (vec![canary_u32; cap], vec![canary_f32; cap]);
                    let n_g = gather_global_soa4_avx2(
                        idx_g.as_mut_ptr(),
                        d2_g.as_mut_ptr(),
                        init_out,
                        start_chunk,
                        end_chunk,
                        &origin,
                    );
                    assert_eq!(n_s, n_g, "B3 avx2 count mismatch (case {case})");
                    assert_eq!(idx_s, idx_g, "B3 avx2 idx mismatch (case {case})");
                    assert_f32_slice_bit_eq(&d2_s, &d2_g, "B3 avx2 d2 mismatch");
                }
            }
        }
    }

    #[test]
    fn diff_fuzz_b4_soa4_sphere_indices_10k() {
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let has_avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma");

        let mut rng = Rng::new(0xB4_5EED_0042);
        let canary_u32 = 0x5A5A_A5A5u32;

        for case in 0..10_000usize {
            let chunk4_count = match case {
                0 => 0u32,
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 4,
                5 => 5,
                6 => 7,
                7 => 15,
                8 => 17,
                _ => (rng.next_u32() % 19) + 1,
            };
            let n_elems = (chunk4_count as usize) * 4;
            let total_count = if case == 9 {
                -4i32
            } else if n_elems == 0 {
                0i32
            } else {
                (rng.next_u32() as usize % (n_elems + 3)) as i32
            };

            let edge = (case & 15) == 0;
            let mut xs = Vec::with_capacity(n_elems);
            let mut ys = Vec::with_capacity(n_elems);
            let mut zs = Vec::with_capacity(n_elems);
            let mut r2s = Vec::with_capacity(n_elems);
            for _ in 0..n_elems {
                if edge {
                    xs.push(rng.next_edge_f32());
                    ys.push(rng.next_edge_f32());
                    zs.push(rng.next_edge_f32());
                    r2s.push(rng.next_edge_f32());
                } else {
                    xs.push(rng.next_f32_range(-30.0, 30.0));
                    ys.push(rng.next_f32_range(-30.0, 30.0));
                    zs.push(rng.next_f32_range(-30.0, 30.0));
                    r2s.push(rng.next_f32_range(-5.0, 800.0));
                }
            }
            let soa = SpherePtrSoA4 {
                _pad0: 0,
                xs: xs.as_ptr(),
                _pad1: 0,
                ys: ys.as_ptr(),
                _pad2: 0,
                zs: zs.as_ptr(),
                _pad3: 0,
                r2s: r2s.as_ptr(),
            };
            let origin = [
                rng.next_f32_range(-10.0, 10.0),
                rng.next_f32_range(-10.0, 10.0),
                rng.next_f32_range(-10.0, 10.0),
            ];
            let cap = n_elems + 16;
            let mut out_s = vec![canary_u32; cap];
            let mut out_2 = vec![canary_u32; cap];
            let mut out_5 = vec![canary_u32; cap];

            let n_s = unsafe {
                gather_soa4_sphere_indices_scalar_impl(
                    &origin,
                    chunk4_count,
                    total_count,
                    out_s.as_mut_ptr(),
                    &soa,
                )
            };
            if has_avx2 {
                let n_2 = unsafe {
                    gather_soa4_sphere_indices_avx2_impl(
                        &origin,
                        chunk4_count,
                        total_count,
                        out_2.as_mut_ptr(),
                        &soa,
                    )
                };
                assert_eq!(n_s, n_2, "B4 count mismatch scalar vs avx2 (case {case})");
                assert_eq!(
                    out_s, out_2,
                    "B4 idx/canary mismatch scalar vs avx2 (case {case})"
                );
            }
            if has_avx512 {
                let n_5 = unsafe {
                    gather_soa4_sphere_indices_avx512_impl(
                        &origin,
                        chunk4_count,
                        total_count,
                        out_5.as_mut_ptr(),
                        &soa,
                    )
                };
                assert_eq!(n_s, n_5, "B4 count mismatch scalar vs avx512 (case {case})");
                assert_eq!(
                    out_s, out_5,
                    "B4 idx/canary mismatch scalar vs avx512 (case {case})"
                );
            }
        }
    }

    #[test]
    fn retail_pe_prologue_bytes_verified() {
        let Ok(raw_path) = std::env::var("PEGASUS_RETAIL_EXE") else {
            return;
        };
        let exe_path = Path::new(&raw_path);
        if !exe_path.exists() {
            return;
        }
        let mut f = File::open(exe_path).expect("open retail exe");
        const TEXT_RVA_TO_FILE_DELTA: u64 = 0x0C00;
        let targets: &[(&str, &pegasus_game::hooks::Function)] = &[
            ("B1_capsule_cull", &GATHER_CAPSULE_SPHERE_FN),
            ("B2_comp_soa4", &GATHER_COMP_SOA4_FN),
            ("B3_glob_soa4", &GATHER_GLOBAL_SOA4_FN),
            ("B4_idx_soa4", &GATHER_IDX_SOA4_FN),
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
    fn microbench_rt_gather_simd_tiers() {
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let has_avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma");

        let mut rng = Rng::new(0xC0DE_0042);
        let n_elems = 4096usize;
        let mut xs = Vec::with_capacity(n_elems);
        let mut ys = Vec::with_capacity(n_elems);
        let mut zs = Vec::with_capacity(n_elems);
        let mut r2s = Vec::with_capacity(n_elems);
        for _ in 0..n_elems {
            xs.push(rng.next_f32_range(-100.0, 100.0));
            ys.push(rng.next_f32_range(-100.0, 100.0));
            zs.push(rng.next_f32_range(-100.0, 100.0));
            // ~15% hit rate (typical spatial gather selectivity).
            r2s.push(rng.next_f32_range(0.0, 1800.0));
        }

        let mut out_idx = vec![0u32; n_elems + 16];
        let mut out_d2 = vec![0.0f32; n_elems + 16];

        // B1 benchmark: 4096 spheres (512 chunks x 8) x 500 iters.
        let soa8 = SphereSoA8 {
            count: n_elems as i32,
            _pad: 0,
            xs: xs.as_ptr(),
            ys: ys.as_ptr(),
            zs: zs.as_ptr(),
            r2s: r2s.as_ptr(),
        };
        let p0 = [0.0f32, 0.0, 0.0, 0.0];
        let p1 = [25.0f32, 10.0, -5.0, 0.0];

        let mut sink = 0u32;
        let t0 = Instant::now();
        for _ in 0..500 {
            sink = sink.wrapping_add(unsafe {
                gather_capsule_sphere_cull_scalar_impl(
                    out_idx.as_mut_ptr(),
                    out_d2.as_mut_ptr(),
                    0,
                    &soa8,
                    0,
                    (n_elems / 8) as u32,
                    &p0,
                    &p1,
                )
            });
        }
        let b1_scalar_ns = t0.elapsed().as_nanos() as f64 / 500.0;

        let b1_avx2_ns = if has_avx2 {
            let t = Instant::now();
            for _ in 0..500 {
                sink = sink.wrapping_add(unsafe {
                    gather_capsule_sphere_cull_avx2_impl(
                        out_idx.as_mut_ptr(),
                        out_d2.as_mut_ptr(),
                        0,
                        &soa8,
                        0,
                        (n_elems / 8) as u32,
                        &p0,
                        &p1,
                    )
                });
            }
            t.elapsed().as_nanos() as f64 / 500.0
        } else {
            b1_scalar_ns
        };

        let b1_avx512_ns = if has_avx512 {
            let t = Instant::now();
            for _ in 0..500 {
                sink = sink.wrapping_add(unsafe {
                    gather_capsule_sphere_cull_avx512_impl(
                        out_idx.as_mut_ptr(),
                        out_d2.as_mut_ptr(),
                        0,
                        &soa8,
                        0,
                        (n_elems / 8) as u32,
                        &p0,
                        &p1,
                    )
                });
            }
            t.elapsed().as_nanos() as f64 / 500.0
        } else {
            b1_avx2_ns
        };

        // B2/B3 SoA4 core benchmark: 4096 spheres (1024 chunks x 4) x 500 iters.
        let origin = [0.0f32, 0.0, 0.0];
        let t0 = Instant::now();
        for _ in 0..500 {
            sink = sink.wrapping_add(unsafe {
                gather_soa4_core_scalar(
                    out_idx.as_mut_ptr(),
                    out_d2.as_mut_ptr(),
                    0,
                    n_elems as i32,
                    xs.as_ptr(),
                    ys.as_ptr(),
                    zs.as_ptr(),
                    r2s.as_ptr(),
                    0,
                    (n_elems / 4) as u32,
                    &origin,
                )
            });
        }
        let b2_scalar_ns = t0.elapsed().as_nanos() as f64 / 500.0;

        let b2_avx2_ns = if has_avx2 {
            let t = Instant::now();
            for _ in 0..500 {
                sink = sink.wrapping_add(unsafe {
                    gather_soa4_core_avx2(
                        out_idx.as_mut_ptr(),
                        out_d2.as_mut_ptr(),
                        0,
                        n_elems as i32,
                        xs.as_ptr(),
                        ys.as_ptr(),
                        zs.as_ptr(),
                        r2s.as_ptr(),
                        0,
                        (n_elems / 4) as u32,
                        &origin,
                    )
                });
            }
            t.elapsed().as_nanos() as f64 / 500.0
        } else {
            b2_scalar_ns
        };

        let b2_avx512_ns = if has_avx512 {
            let t = Instant::now();
            for _ in 0..500 {
                sink = sink.wrapping_add(unsafe {
                    gather_soa4_core_avx512(
                        out_idx.as_mut_ptr(),
                        out_d2.as_mut_ptr(),
                        0,
                        n_elems as i32,
                        xs.as_ptr(),
                        ys.as_ptr(),
                        zs.as_ptr(),
                        r2s.as_ptr(),
                        0,
                        (n_elems / 4) as u32,
                        &origin,
                    )
                });
            }
            t.elapsed().as_nanos() as f64 / 500.0
        } else {
            b2_avx2_ns
        };

        // B4 benchmark: 4096 spheres index-only x 500 iters.
        let soa4 = SpherePtrSoA4 {
            _pad0: 0,
            xs: xs.as_ptr(),
            _pad1: 0,
            ys: ys.as_ptr(),
            _pad2: 0,
            zs: zs.as_ptr(),
            _pad3: 0,
            r2s: r2s.as_ptr(),
        };
        let t0 = Instant::now();
        for _ in 0..500 {
            sink = sink.wrapping_add(unsafe {
                gather_soa4_sphere_indices_scalar_impl(
                    &origin,
                    (n_elems / 4) as u32,
                    n_elems as i32,
                    out_idx.as_mut_ptr(),
                    &soa4,
                )
            });
        }
        let b4_scalar_ns = t0.elapsed().as_nanos() as f64 / 500.0;
        let b4_avx2_ns = if has_avx2 {
            let t = Instant::now();
            for _ in 0..500 {
                sink = sink.wrapping_add(unsafe {
                    gather_soa4_sphere_indices_avx2_impl(
                        &origin,
                        (n_elems / 4) as u32,
                        n_elems as i32,
                        out_idx.as_mut_ptr(),
                        &soa4,
                    )
                });
            }
            t.elapsed().as_nanos() as f64 / 500.0
        } else {
            b4_scalar_ns
        };
        let b4_avx512_ns = if has_avx512 {
            let t = Instant::now();
            for _ in 0..500 {
                sink = sink.wrapping_add(unsafe {
                    gather_soa4_sphere_indices_avx512_impl(
                        &origin,
                        (n_elems / 4) as u32,
                        n_elems as i32,
                        out_idx.as_mut_ptr(),
                        &soa4,
                    )
                });
            }
            t.elapsed().as_nanos() as f64 / 500.0
        } else {
            b4_avx2_ns
        };

        std::hint::black_box((sink, out_idx[0], out_d2[0]));
        eprintln!(
            "[P42-BENCH rt_gather] B1(4096 capsule): scalar={b1_scalar_ns:.0}ns avx2={b1_avx2_ns:.0}ns avx512={b1_avx512_ns:.0}ns | \
             B2/B3(4096 soa4): scalar={b2_scalar_ns:.0}ns avx2={b2_avx2_ns:.0}ns avx512={b2_avx512_ns:.0}ns | \
             B4(4096 idx): scalar={b4_scalar_ns:.0}ns avx2={b4_avx2_ns:.0}ns avx512={b4_avx512_ns:.0}ns"
        );
    }

    #[test]
    fn tier_table_covers_all_four_kernels() {
        for tier in [CpuTier::Avx512, CpuTier::Avx2, CpuTier::Scalar] {
            let hooks_2p = select_hooks(tier, true);
            let hooks_base = select_hooks(tier, false);
            assert_eq!(hooks_2p.len(), 4);
            assert_eq!(hooks_base.len(), 4);
            for ((name_2p, _, addr_2p), (name_b, _, addr_b)) in
                hooks_2p.iter().zip(hooks_base.iter())
            {
                assert_eq!(name_2p, name_b);
                assert_ne!(*addr_2p, 0);
                assert_ne!(*addr_b, 0);
                assert_ne!(
                    addr_2p, addr_b,
                    "PEGASUS_RT_GATHER_2PHASE must select distinct 2-phase vs baseline hook for {name_2p} ({tier:?})"
                );
            }
        }
    }

    #[test]
    fn two_phase_live_hooks_bit_exact_parity_all_four_kernels_and_tiers() {
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let has_avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma");
        let mut rng = Rng::new(0x2B_5EED_4444);

        // Exercise > 256 elements (multiple 64-entity blocks + odd tail) across B1, B2/B3, B4.
        let n_chunks8 = 37u32; // 296 entities (4 full 64-entity blocks + 40 tail)
        let n_elems = (n_chunks8 as usize) * 8;
        let xs: Vec<f32> = (0..n_elems)
            .map(|_| rng.next_f32_range(-30.0, 30.0))
            .collect();
        let ys: Vec<f32> = (0..n_elems)
            .map(|_| rng.next_f32_range(-30.0, 30.0))
            .collect();
        let zs: Vec<f32> = (0..n_elems)
            .map(|_| rng.next_f32_range(-30.0, 30.0))
            .collect();
        let r2s: Vec<f32> = (0..n_elems)
            .map(|_| rng.next_f32_range(5.0, 500.0))
            .collect();
        let count = (n_elems - 5) as i32;
        let seg_start = [1.0f32, -2.0, 3.0, 0.0];
        let seg_end = [8.0f32, 4.0, -1.0, 0.0];
        let origin = [1.0f32, -2.0, 3.0];

        let soa8 = SphereSoA8 {
            count,
            _pad: 0,
            xs: xs.as_ptr(),
            ys: ys.as_ptr(),
            zs: zs.as_ptr(),
            r2s: r2s.as_ptr(),
        };
        let soa4 = SpherePtrSoA4 {
            _pad0: 0,
            xs: xs.as_ptr(),
            _pad1: 0,
            ys: ys.as_ptr(),
            _pad2: 0,
            zs: zs.as_ptr(),
            _pad3: 0,
            r2s: r2s.as_ptr(),
        };

        let canary_u32 = 0xFEED_FACEu32;
        let canary_f32 = f32::from_bits(0x3F22_1100);
        let cap = n_elems + 16;

        // Baseline scalar references.
        let (mut b1_ref_i, mut b1_ref_d) = (vec![canary_u32; cap], vec![canary_f32; cap]);
        let b1_ref_n = unsafe {
            gather_capsule_sphere_cull_scalar_impl(
                b1_ref_i.as_mut_ptr(),
                b1_ref_d.as_mut_ptr(),
                3,
                &soa8,
                1,
                n_chunks8,
                &seg_start,
                &seg_end,
            )
        };
        let (mut b2_ref_i, mut b2_ref_d) = (vec![canary_u32; cap], vec![canary_f32; cap]);
        let b2_ref_n = unsafe {
            gather_soa4_core_scalar(
                b2_ref_i.as_mut_ptr(),
                b2_ref_d.as_mut_ptr(),
                2,
                count,
                xs.as_ptr(),
                ys.as_ptr(),
                zs.as_ptr(),
                r2s.as_ptr(),
                3,
                (n_elems / 4) as u32,
                &origin,
            )
        };
        let mut b4_ref_i = vec![canary_u32; cap];
        let b4_ref_n = unsafe {
            gather_soa4_sphere_indices_scalar_impl(
                &origin,
                (n_elems / 4) as u32,
                count,
                b4_ref_i.as_mut_ptr(),
                &soa4,
            )
        };

        for (enabled, tier) in [
            (true, CpuTier::Scalar),
            (has_avx2, CpuTier::Avx2),
            (has_avx512, CpuTier::Avx512),
        ] {
            if !enabled {
                continue;
            }
            let (mut b1_i, mut b1_d) = (vec![canary_u32; cap], vec![canary_f32; cap]);
            let b1_n = unsafe {
                gather_capsule_sphere_cull_2phase_impl(
                    b1_i.as_mut_ptr(),
                    b1_d.as_mut_ptr(),
                    3,
                    &soa8,
                    1,
                    n_chunks8,
                    &seg_start,
                    &seg_end,
                    tier,
                )
            };
            assert_eq!(b1_n, b1_ref_n, "B1 2-phase count mismatch ({tier:?})");
            assert_eq!(
                b1_i, b1_ref_i,
                "B1 2-phase indices/canary mismatch ({tier:?})"
            );
            assert_f32_slice_bit_eq(&b1_d, &b1_ref_d, "B1 2-phase dist2");

            let (mut b2_i, mut b2_d) = (vec![canary_u32; cap], vec![canary_f32; cap]);
            let b2_n = unsafe {
                gather_soa4_core_2phase_impl(
                    b2_i.as_mut_ptr(),
                    b2_d.as_mut_ptr(),
                    2,
                    count,
                    xs.as_ptr(),
                    ys.as_ptr(),
                    zs.as_ptr(),
                    r2s.as_ptr(),
                    3,
                    (n_elems / 4) as u32,
                    &origin,
                    tier,
                )
            };
            assert_eq!(b2_n, b2_ref_n, "B2/B3 2-phase count mismatch ({tier:?})");
            assert_eq!(
                b2_i, b2_ref_i,
                "B2/B3 2-phase indices/canary mismatch ({tier:?})"
            );
            assert_f32_slice_bit_eq(&b2_d, &b2_ref_d, "B2/B3 2-phase dist2");

            let mut b4_i = vec![canary_u32; cap];
            let b4_n = unsafe {
                gather_soa4_sphere_indices_2phase_impl(
                    &origin,
                    (n_elems / 4) as u32,
                    count,
                    b4_i.as_mut_ptr(),
                    &soa4,
                    tier,
                )
            };
            assert_eq!(b4_n, b4_ref_n, "B4 2-phase count mismatch ({tier:?})");
            assert_eq!(
                b4_i, b4_ref_i,
                "B4 2-phase indices/canary mismatch ({tier:?})"
            );
        }
    }

    #[test]
    fn two_phase_distance_size_fade_bit_exact_parity_avx512_avx2_scalar() {
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let has_avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma");
        let mut rng = Rng::new(0x2A_5EED_6464);

        for case in 0..2_000usize {
            let len = match case {
                0 => 0,
                1 => 1,
                2 => 7,
                3 => 8,
                4 => 15,
                5 => 16,
                6 => 31,
                7 => 32,
                8 => 63,
                9 => 64,
                _ => (rng.next_u32() as usize % BLOCK_ENTITIES) + 1,
            };
            let mut soa = LookSoa64::zeroed();
            let edge = (case & 15) == 0;
            for i in 0..len {
                if (rng.next_u32() & 7) != 0 {
                    soa.valid_mask |= 1u64 << i;
                }
                if edge {
                    soa.px[i] = rng.next_edge_f32();
                    soa.py[i] = rng.next_edge_f32();
                    soa.pz[i] = rng.next_edge_f32();
                    soa.radius[i] = rng.next_edge_f32();
                    soa.min_size[i] = rng.next_edge_f32();
                    soa.fade_far_scaled[i] = rng.next_edge_f32();
                    soa.inv_fade_span[i] = rng.next_edge_f32();
                } else {
                    soa.px[i] = rng.next_f32_range(-300.0, 300.0);
                    soa.py[i] = rng.next_f32_range(-300.0, 300.0);
                    soa.pz[i] = rng.next_f32_range(-80.0, 80.0);
                    soa.radius[i] = rng.next_f32_range(0.05, 30.0);
                    soa.min_size[i] = rng.next_f32_range(0.0, 0.25);
                    if (rng.next_u32() & 3) == 0 {
                        soa.inv_fade_span[i] = 0.0;
                        soa.fade_far_scaled[i] = 1.0;
                    } else {
                        let near = rng.next_f32_range(10.0, 180.0);
                        let far = near + rng.next_f32_range(5.0, 120.0);
                        let inv_span = 1.0 / (far - near);
                        soa.inv_fade_span[i] = inv_span;
                        soa.fade_far_scaled[i] = far * inv_span;
                    }
                }
            }
            let cam = GatherCameraParams {
                origin: [
                    rng.next_f32_range(-50.0, 50.0),
                    rng.next_f32_range(-50.0, 50.0),
                    rng.next_f32_range(-20.0, 20.0),
                ],
                max_dist2: rng.next_f32_range(100.0, 90_000.0),
                size_scale: rng.next_f32_range(0.5, 4.0),
                required_rt_mask: 1,
            };

            let (mut d2_s, mut fade_s) = ([0.0f32; BLOCK_ENTITIES], [0.0f32; BLOCK_ENTITIES]);
            let mask_s = eval_distance_size_fade_64_scalar(&soa, len, &cam, &mut d2_s, &mut fade_s);

            if has_avx2 {
                let (mut d2_2, mut fade_2) = ([0.0f32; BLOCK_ENTITIES], [0.0f32; BLOCK_ENTITIES]);
                let mask_2 = unsafe {
                    eval_distance_size_fade_64_avx2(&soa, len, &cam, &mut d2_2, &mut fade_2)
                };
                assert_eq!(
                    mask_s, mask_2,
                    "AVX2 survivor mask mismatch (case {case}, len {len})"
                );
                for i in 0..len {
                    if ((mask_s >> i) & 1) != 0 {
                        assert_eq!(
                            d2_s[i].to_bits(),
                            d2_2[i].to_bits(),
                            "AVX2 dist2 mismatch lane {i}"
                        );
                        assert_eq!(
                            fade_s[i].to_bits(),
                            fade_2[i].to_bits(),
                            "AVX2 fade mismatch lane {i}"
                        );
                    }
                }
            }

            if has_avx512 {
                let (mut d2_5, mut fade_5) = ([0.0f32; BLOCK_ENTITIES], [0.0f32; BLOCK_ENTITIES]);
                let mask_5 = unsafe {
                    eval_distance_size_fade_64_avx512(&soa, len, &cam, &mut d2_5, &mut fade_5)
                };
                assert_eq!(
                    mask_s, mask_5,
                    "AVX-512 survivor mask mismatch (case {case}, len {len})"
                );
                for i in 0..len {
                    if ((mask_s >> i) & 1) != 0 {
                        assert_eq!(
                            d2_s[i].to_bits(),
                            d2_5[i].to_bits(),
                            "AVX-512 dist2 mismatch lane {i}"
                        );
                        assert_eq!(
                            fade_s[i].to_bits(),
                            fade_5[i].to_bits(),
                            "AVX-512 fade mismatch lane {i}"
                        );
                    }
                }
            }
        }
    }

    struct SyntheticScene {
        _models: Vec<GatherModel>,
        _parts: Vec<GatherPart>,
        _comps: Vec<GatherComponent>,
        _entities: Vec<GatherEntity>,
        ptrs: Arc<[usize]>,
    }

    fn build_synthetic_rt_scene(count: usize, seed: u64) -> SyntheticScene {
        let mut rng = Rng::new(seed);
        let mut models = Vec::with_capacity(count);
        for i in 0..count {
            models.push(GatherModel {
                blas_handle: 0xBEEF_0000_0000 + i as u64,
                lod_flags: (i as u32) & 7,
                min_screen_size: rng.next_f32_range(0.0, 0.08),
            });
        }
        let mut parts = Vec::with_capacity(count);
        for (i, model) in models.iter().enumerate() {
            let near = 40.0f32;
            let far = 200.0f32;
            let inv_span = 1.0 / (far - near);
            parts.push(GatherPart {
                model: if i % 19 == 0 {
                    std::ptr::null()
                } else {
                    model as *const GatherModel
                },
                center: [
                    rng.next_f32_range(-180.0, 180.0),
                    rng.next_f32_range(-180.0, 180.0),
                    rng.next_f32_range(-20.0, 20.0),
                ],
                radius: rng.next_f32_range(0.25, 12.0),
                fade_far_scaled: far * inv_span,
                inv_fade_span: inv_span,
                visible: u8::from(i % 13 != 0),
                _pad: [0; 7],
            });
        }
        let mut comps = Vec::with_capacity(count);
        for (i, part) in parts.iter().enumerate() {
            comps.push(GatherComponent {
                part: if i % 23 == 0 {
                    std::ptr::null()
                } else {
                    part as *const GatherPart
                },
                rt_mask: if i % 11 == 0 { 0 } else { 0x3 },
                _pad: 0,
            });
        }
        let mut entities = Vec::with_capacity(count);
        for (i, comp) in comps.iter().enumerate() {
            entities.push(GatherEntity {
                component: if i % 17 == 0 {
                    std::ptr::null()
                } else {
                    comp as *const GatherComponent
                },
                entity_id: 10_000 + i as u32,
                active: u8::from(i % 9 != 0),
                _pad: [0; 3],
            });
        }
        let ptrs: Arc<[usize]> = entities
            .iter()
            .enumerate()
            .map(|(i, e)| {
                if i % 29 == 0 {
                    0
                } else {
                    e as *const GatherEntity as usize
                }
            })
            .collect::<Vec<_>>()
            .into();
        SyntheticScene {
            _models: models,
            _parts: parts,
            _comps: comps,
            _entities: entities,
            ptrs,
        }
    }

    #[test]
    fn two_phase_prefetched_parallel_gather_matches_deterministic_scalar_order() {
        let scene = build_synthetic_rt_scene(1_003, 0xCAFE_1003);
        let cam = GatherCameraParams {
            origin: [12.5, -8.25, 1.5],
            max_dist2: 220.0 * 220.0,
            size_scale: 1.5,
            required_rt_mask: 0x1,
        };

        let mut expected = Vec::new();
        let mut block_out = LookBlockResult::empty();
        for b in 0..scene.ptrs.len().div_ceil(BLOCK_ENTITIES) {
            let start = b * BLOCK_ENTITIES;
            let end = (start + BLOCK_ENTITIES).min(scene.ptrs.len());
            unsafe {
                look_block_64(
                    &scene.ptrs[start..end],
                    start as u32,
                    &cam,
                    CpuTier::Scalar,
                    &mut block_out,
                );
            }
            expected.extend_from_slice(block_out.slice());
        }
        assert!(
            expected.len() > 200,
            "scene should produce substantial survivors"
        );

        let helper = ParallelRtGatherHelper::spawn();
        let tier = detect_cpu_tier();
        let mut actual = Vec::with_capacity(expected.len());
        let stats = unsafe {
            helper.walk_two_phase(Arc::clone(&scene.ptrs), cam, tier, |v| {
                actual.push(*v);
            })
        };
        drop(helper);

        assert_eq!(stats.blocks_total, 16);
        assert_eq!(stats.blocks_from_helper + stats.blocks_stolen_or_local, 16);
        assert_eq!(stats.entities_committed, expected.len());
        assert_eq!(actual.len(), expected.len());
        for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(a.entity_index, e.entity_index, "order mismatch at {idx}");
            assert_eq!(a.entity_id, e.entity_id);
            assert_eq!(a.model_ptr, e.model_ptr);
            assert_eq!(a.blas_handle, e.blas_handle);
            assert_eq!(a.dist2.to_bits(), e.dist2.to_bits());
            assert_eq!(a.fade.to_bits(), e.fade.to_bits());
        }
    }

    #[test]
    fn two_phase_nonblocking_helper_steal_and_discard_never_stalls_walk_thread() {
        let scene = build_synthetic_rt_scene(1_536, 0x57EA_1536);
        let cam = GatherCameraParams {
            origin: [0.0, 0.0, 0.0],
            max_dist2: 200.0 * 200.0,
            size_scale: 1.0,
            required_rt_mask: 0x1,
        };

        let mut expected = Vec::new();
        let mut block_out = LookBlockResult::empty();
        for b in 0..scene.ptrs.len().div_ceil(BLOCK_ENTITIES) {
            let start = b * BLOCK_ENTITIES;
            let end = (start + BLOCK_ENTITIES).min(scene.ptrs.len());
            unsafe {
                look_block_64(
                    &scene.ptrs[start..end],
                    start as u32,
                    &cam,
                    CpuTier::Scalar,
                    &mut block_out,
                );
            }
            expected.extend_from_slice(block_out.slice());
        }

        let stall_gate = Arc::new((Mutex::new(false), Condvar::new()));
        let entered_stall = Arc::new(AtomicBool::new(false));
        let helper = ParallelRtGatherHelper::spawn();
        let mut actual = Vec::with_capacity(expected.len());

        let t0 = Instant::now();
        let (stats, job) = unsafe {
            helper.walk_two_phase_inner(
                Arc::clone(&scene.ptrs),
                cam,
                detect_cpu_tier(),
                Some(Arc::clone(&stall_gate)),
                Some(Arc::clone(&entered_stall)),
                &mut |v| actual.push(*v),
            )
        };
        let elapsed = t0.elapsed();

        assert!(
            elapsed.as_millis() < 500,
            "walk thread must NEVER stall when helper is preempted (took {elapsed:?})"
        );
        assert_eq!(stats.blocks_total, 24);
        assert_eq!(
            stats.blocks_stolen_or_local, 24,
            "walker must steal/execute all 24 blocks when helper is frozen"
        );
        assert_eq!(stats.blocks_from_helper, 0);
        assert_eq!(actual, expected);

        {
            let mut released = stall_gate.0.lock().unwrap();
            *released = true;
            stall_gate.1.notify_all();
        }
        drop(helper);
        if entered_stall.load(Ordering::Acquire) {
            assert!(
                job.helper_blocks_discarded.load(Ordering::Acquire) >= 1,
                "resumed preempted helper must discard its stolen block"
            );
        }
    }
}
