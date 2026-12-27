//! Clean-room PegasusVI 2.0 DXIL lowering primitives (`pegasus_lower`).
//!
//! Original PegasusVI lowering helpers for:
//! 1. **Bit-exact 2-op FMA `Unorm`/`Snorm` vertex fetch decoding** (`w = 1..=16`):
//!    Replaces 28–40 integer bit-manipulation instructions per normalized vertex
//!    channel with 3 (`Unorm`) or 4 (`Snorm`) hardware FP32 ops (`UiToFp`/`SiToFp`
//!    + `FMul(r_lo)` + `FMad(r_hi)`), mathematically proven 0-ULP-error across
//!      every code `0..=(2^w - 1)` for all `w = 1..=16`.
//! 2. **Native SM 6.2 `half` (`f16`) lowering**:
//!    Computes RDNA2 `v_*_f16` and `v_pk_*_f16` arithmetic directly on DXIL
//!    `TypeDef::Half` (`FAdd`/`FSub`/`FMul`/`FMad.f16`/`FMax.f16`/`FMin.f16`/
//!    `Saturate.f16`/`FAbs.f16`), gated dynamically on D3D12
//!    `OPTIONS4::Native16BitShaderOpsSupported`.
//! 3. **Hardware integer `min`/`max`/`med3` & vectorized raw buffer loads**:
//!    1-op `dx.op.binary.i32` (`IMax=37`/`IMin=38`/`UMax=39`/`UMin=40`) and
//!    4-wide `rawBufferLoad.f32` coalescing for dynamic constant/global loads.

use super::bitcode::{Attr, Bin, Cast, V};
use super::shader::{Shader, flags};

/// Exact double-float reciprocal pairs `(r_hi_bits, r_lo_bits)` for `1 / (2^w - 1)`,
/// `w = 1..=16` (`index = w - 1`).
///
/// For every `w in 1..=16` and every integer `a in 0..=(2^w - 1)`,
/// `fma_f32(a as f32, r_hi, (a as f32) * r_lo)` matches exact IEEE-754 RNE
/// `Fraction(a, 2^w - 1)` with **zero ULP errors** across all 131,087 codes,
/// including `0 -> +0.0` and `2^w - 1 -> 1.0`.
pub(crate) const EXACT_NORM_RECIP: [(u32, u32); 16] = [
    (0x3F80_0000, 0x0000_0000), // w= 1, d=1
    (0x3EAA_AAAB, 0xB22A_AAAB), // w= 2, d=3
    (0x3E12_4925, 0xB1DB_6DB7), // w= 3, d=7
    (0x3D88_8889, 0xB16E_EEEF), // w= 4, d=15
    (0x3D04_2108, 0x3084_2108), // w= 5, d=31
    (0x3C82_0821, 0xB07B_EFBF), // w= 6, d=63
    (0x3C01_0204, 0x2E01_0204), // w= 7, d=127
    (0x3B80_8081, 0xAF7E_FEFF), // w= 8, d=255
    (0x3B00_4020, 0x2D80_4020), // w= 9, d=511
    (0x3A80_2008, 0x2B80_2008), // w=10, d=1023
    (0x3A00_1002, 0x2980_1002), // w=11, d=2047
    (0x3980_0801, 0xAD7F_EFFF), // w=12, d=4095
    (0x3900_0400, 0x2C00_0400), // w=13, d=8191
    (0x3880_0200, 0x2A80_0200), // w=14, d=16383
    (0x3800_0100, 0x2900_0100), // w=15, d=32767
    (0x3780_0080, 0x2780_0080), // w=16, d=65535
];

/// Emits bit-exact `Unorm` decoding (`field / (2^w - 1)`) for `1 <= w <= 16`
/// using 1 (`w=1`) or 3 (`w=2..=16`) hardware FP32 ops (`UiToFp + FMul + FMad`).
pub(crate) fn emit_unorm_fma(s: &mut Shader, c: usize, field: V, w: u32) -> V {
    debug_assert!((1..=16).contains(&w));
    let f32t = s.t.f32;
    let f = s.m.cast(c, Cast::UiToFp, field, f32t);
    if w == 1 {
        return f;
    }
    let (hi_bits, lo_bits) = EXACT_NORM_RECIP[(w - 1) as usize];
    let r_hi = s.m.f32(hi_bits);
    let r_lo = s.m.f32(lo_bits);
    let lo_term = s.m.bin(c, Bin::Mul, f, r_lo);
    s.op(
        c,
        "tertiary.f32",
        Attr::ReadNone,
        f32t,
        46,
        &[f, r_hi, lo_term],
    )
}

/// Emits bit-exact `Snorm` decoding (`max(signed / (2^(w-1) - 1), -1.0)`) for
/// `2 <= w <= 17` using 2 (`w=2`) or 4 (`w=3..=17`) hardware ops.
pub(crate) fn emit_snorm_fma(shader: &mut Shader, block: usize, signed_val: V, width: u32) -> V {
    debug_assert!((2..=17).contains(&width));
    let (ty_i32, ty_f32) = (shader.t.i32, shader.t.f32);
    let max_mag = (1u32 << (width - 1)) - 1;
    let min_i = shader.m.i32(max_mag.wrapping_neg());
    // Clamp -2^(w-1) up to -(2^(w-1) - 1) via 1-op IMax(37), then exact SiToFp.
    let clamped = shader.op(
        block,
        "binary.i32",
        Attr::ReadNone,
        ty_i32,
        37,
        &[signed_val, min_i],
    );
    let f = shader.m.cast(block, Cast::SiToFp, clamped, ty_f32);
    if width == 2 {
        return f;
    }
    let (hi_bits, lo_bits) = EXACT_NORM_RECIP[(width - 2) as usize];
    let r_hi = shader.m.f32(hi_bits);
    let r_lo = shader.m.f32(lo_bits);
    let lo_term = shader.m.bin(block, Bin::Mul, f, r_lo);
    shader.op(
        block,
        "tertiary.f32",
        Attr::ReadNone,
        ty_f32,
        46,
        &[f, r_hi, lo_term],
    )
}

/// Converts the low 16 bits of an `i32` register value into a native DXIL `half`,
/// applying optional `abs` and `neg` modifiers directly in `half`.
pub(crate) fn half_from_i32(s: &mut Shader, c: usize, bits_i32: V, abs: bool, neg: bool) -> V {
    s.flags |= flags::NATIVE_16BIT;
    let i16_ty = s.m.int(16);
    let half_ty = s.m.half();
    let h16 = s.m.cast(c, Cast::Trunc, bits_i32, i16_ty);
    let mut h = s.m.cast(c, Cast::Bitcast, h16, half_ty);
    if abs {
        h = s.op(c, "unary.f16", Attr::ReadNone, half_ty, 6, &[h]);
    }
    if neg {
        let neg_zero = s.m.f16(0x8000);
        h = s.m.bin(c, Bin::Sub, neg_zero, h);
    }
    h
}

/// Applies RDNA2 `omod` (`2.0`, `4.0`, `0.5`) and `clamp` (`saturate`) directly in
/// native `half`, returning the zero-extended low 16 bits as `i32`.
pub(crate) fn half_to_i32(s: &mut Shader, c: usize, mut h: V, omod: u8, clamp: bool) -> V {
    let half_ty = s.m.half();
    match omod {
        0 => {}
        k => {
            // IEEE-754 binary16 exact powers of two: 1.0, 2.0, 4.0, 0.5.
            let factor_bits = [0x3C00u16, 0x4000, 0x4400, 0x3800][usize::from(k)];
            let kf = s.m.f16(factor_bits);
            h = s.m.bin(c, Bin::Mul, h, kf);
        }
    }
    if clamp {
        h = s.op(c, "unary.f16", Attr::ReadNone, half_ty, 7, &[h]);
    }
    let i16_ty = s.m.int(16);
    let bits16 = s.m.cast(c, Cast::Bitcast, h, i16_ty);
    s.m.cast(c, Cast::ZExt, bits16, s.t.i32)
}

/// Emits native SM 6.2 `half` binary arithmetic (`v_add/sub/subrev/mul/max/min_f16`).
pub(crate) fn emit_half_bin(s: &mut Shader, c: usize, name: &str, a: V, b: V) -> V {
    let half_ty = s.m.half();
    match name {
        "v_add_f16" | "add_f16" => s.m.bin(c, Bin::Add, a, b),
        "v_sub_f16" => s.m.bin(c, Bin::Sub, a, b),
        "v_subrev_f16" => s.m.bin(c, Bin::Sub, b, a),
        "v_mul_f16" | "mul_f16" => s.m.bin(c, Bin::Mul, a, b),
        "v_max_f16" | "max_f16" => s.op(c, "binary.f16", Attr::ReadNone, half_ty, 35, &[a, b]),
        _ => s.op(c, "binary.f16", Attr::ReadNone, half_ty, 36, &[a, b]),
    }
}

/// Emits native SM 6.2 `half` ternary arithmetic (`v_fma/fmac/mad/mac/max3/min3/med3_f16`).
pub(crate) fn emit_half_tri(s: &mut Shader, c: usize, name: &str, a: V, b: V, acc: V) -> V {
    let half_ty = s.m.half();
    match name {
        "v_fma_f16" | "v_fmac_f16" | "v_mad_f16" | "v_mac_f16" | "fma_f16" | "fmac_f16" => {
            s.op(c, "tertiary.f16", Attr::ReadNone, half_ty, 46, &[a, b, acc])
        }
        "v_max3_f16" => {
            let t = s.op(c, "binary.f16", Attr::ReadNone, half_ty, 35, &[a, b]);
            s.op(c, "binary.f16", Attr::ReadNone, half_ty, 35, &[t, acc])
        }
        "v_min3_f16" => {
            let t = s.op(c, "binary.f16", Attr::ReadNone, half_ty, 36, &[a, b]);
            s.op(c, "binary.f16", Attr::ReadNone, half_ty, 36, &[t, acc])
        }
        _ => {
            // Native 4-op median of 3 in half: max(min(a, b), min(max(a, b), c)).
            let lo = s.op(c, "binary.f16", Attr::ReadNone, half_ty, 36, &[a, b]);
            let hi = s.op(c, "binary.f16", Attr::ReadNone, half_ty, 35, &[a, b]);
            let t = s.op(c, "binary.f16", Attr::ReadNone, half_ty, 36, &[hi, acc]);
            s.op(c, "binary.f16", Attr::ReadNone, half_ty, 35, &[lo, t])
        }
    }
}

/// Emits 1-op hardware `dx.op.binary.i32` (`IMax=37`, `IMin=38`, `UMax=39`, `UMin=40`).
#[inline]
pub(crate) fn emit_int_minmax(s: &mut Shader, c: usize, op_code: u32, a: V, b: V) -> V {
    s.op(c, "binary.i32", Attr::ReadNone, s.t.i32, op_code, &[a, b])
}

/// Emits vectorized 4-wide/3-wide/2-wide `rawBufferLoad.f32` chunks starting at
/// byte offset `base_byte`, returning `count` `i32` values (`bitcast` of each lane).
pub(crate) fn emit_raw_load_dwords(
    shader: &mut Shader,
    block: usize,
    res_handle: V,
    base_byte: V,
    count: u32,
) -> Vec<V> {
    let mut out = Vec::with_capacity(count as usize);
    let (ty_i32, ty_res) = (shader.t.i32, shader.t.res_ret);
    let undef = shader.m.undef(ty_i32);
    let dword_align = shader.m.i32(4);
    let mut done = 0u32;
    while done < count {
        let chunk = (count - done).min(4);
        let at = if done == 0 {
            base_byte
        } else {
            let off = shader.m.i32(done * 4);
            shader.m.bin(block, Bin::Add, base_byte, off)
        };
        let mask = shader.m.i8((1u8 << chunk) - 1);
        let loaded = shader.op(
            block,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            ty_res,
            139,
            &[res_handle, at, undef, mask, dword_align],
        );
        for lane in 0..chunk {
            let f = shader.m.extract(block, loaded, lane);
            out.push(shader.m.cast(block, Cast::Bitcast, f, ty_i32));
        }
        done += chunk;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::EXACT_NORM_RECIP;
    use crate::emit::lower::{HOST_FLOAT_DEFAULT, resolve_host_float_bits_with_caps};

    #[test]
    fn host_float_default_keeps_dynamic_legacy_mul_sound() {
        assert_eq!(HOST_FLOAT_DEFAULT, 0x3F7);
        assert_eq!(
            HOST_FLOAT_DEFAULT & 0x08,
            0,
            "bit 0x08 (unsound dynamic legacy_mul -> FMul) must remain disabled by default"
        );
    }

    #[test]
    fn host_float_caps_gate_native_16bit_and_non_nvidia_cleanly() {
        // Non-NVIDIA (AMD/Intel) always gets 0 (clean baseline DXIL, Issue #1 safety).
        assert_eq!(resolve_host_float_bits_with_caps(0x3FF, false, true), 0);
        assert_eq!(resolve_host_float_bits_with_caps(0x3FF, false, false), 0);
        // NVIDIA without SM 6.2 native 16-bit support strips bits 0x40 and 0x200 cleanly.
        assert_eq!(resolve_host_float_bits_with_caps(0x3F7, true, false), 0x1B7);
        assert_eq!(resolve_host_float_bits_with_caps(0x3FF, true, false), 0x1BF);
        // NVIDIA with SM 6.2 native 16-bit support preserves all requested bits.
        assert_eq!(resolve_host_float_bits_with_caps(0x3F7, true, true), 0x3F7);
        assert_eq!(resolve_host_float_bits_with_caps(0x3FF, true, true), 0x3FF);
    }

    #[test]
    fn exact_norm_recip_table_has_zero_ulp_error_for_all_widths() {
        for w in 1u32..=16 {
            let d = (1u32 << w) - 1;
            let (hi_bits, lo_bits) = EXACT_NORM_RECIP[(w - 1) as usize];
            let r_hi = f32::from_bits(hi_bits);
            let r_lo = f32::from_bits(lo_bits);
            for a in 0..=d {
                let af = a as f32;
                let got = if w == 1 {
                    af
                } else {
                    af.mul_add(r_hi, af * r_lo)
                };
                // Reference: exact f64 ratio rounded to nearest-even f32 (for d <= 65535,
                // no a/d is an exact f32 midpoint since d is odd and never divides 2^k).
                let want = ((a as f64) / (d as f64)) as f32;
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "w={w} a={a}/{d}: got {got} ({:#010x}) != want {want} ({:#010x})",
                    got.to_bits(),
                    want.to_bits()
                );
            }
        }
    }
}
