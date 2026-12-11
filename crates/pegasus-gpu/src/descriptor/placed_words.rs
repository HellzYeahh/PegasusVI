//! The descriptor module's one test from before the rewrite, with all of
//! its checks, rebuilt around small description builders.

use super::table::{normalize_placed_desc, shape_of};

/// Filler for words a placed description leaves unused.
const JUNK: u32 = 0xDEAD_BEEF;

/// A placed shader view description of a 1D texture array as the title
/// leaves it: R8G8B8A8_UNORM, levels 0..4, slices 1..3, the given minimum
/// level of detail clamp, rubbish in the pad word and the union's unused
/// tail, the placed address in words 10 and 11, and junk after that.
fn srv_1d_array(min_lod: f32) -> [u32; 16] {
    let mut desc = [JUNK; 16];
    let format = 28;
    let dimension = 3;
    let mapping = 0x1688;
    let pad_word = 0xCAFE_BABE;
    let (first_mip, mips, first_slice, slices) = (0, 4, 1, 2);
    let tail = 0xBAAD_F00D;
    desc[..10].copy_from_slice(&[
        format,
        dimension,
        mapping,
        pad_word,
        first_mip,
        mips,
        first_slice,
        slices,
        min_lod.to_bits(),
        tail,
    ]);
    desc[10..12].copy_from_slice(&[0x1111_2222, 0x0000_0001]);
    desc
}

/// A placed unordered view description of a 1D texture array: mip 0,
/// slices 1..3, junk everywhere else except the address in words 10, 11.
fn uav_1d_array() -> [u32; 16] {
    let mut desc = [JUNK; 16];
    desc[..5].copy_from_slice(&[28, 3, 0, 1, 2]);
    desc[10..12].copy_from_slice(&[0x3333_4444, 0x0000_0002]);
    desc
}

#[test]
fn placed_1d_array_views_keep_their_fields_and_lose_their_junk() {
    let srv = srv_1d_array(2.0);
    let cleaned = normalize_placed_desc(false, &srv);
    assert_eq!(cleaned[3], 0, "the pad word (3) is cleared");
    assert_eq!(
        cleaned[8],
        2.0_f32.to_bits(),
        "word 8, the 1D array's min LOD clamp, survives"
    );
    assert_eq!(cleaned[9], 0, "the union's unused word 9 is cleared");
    assert_eq!(cleaned[10], srv[10]);
    assert_eq!(cleaned[11], srv[11]);
    assert_eq!(
        &cleaned[12..],
        &[0, 0, 0, 0],
        "the console's words 12 to 15 are cleared"
    );

    // Shapes are keyed with the resource description all zero.
    let no_shape = [0u32; 14];
    let key = |desc: &[u32; 16]| shape_of(false, &no_shape, desc).0;
    let mut other_clamp = srv;
    other_clamp[8] = 3.0f32.to_bits();
    assert_ne!(
        key(&srv),
        key(&other_clamp),
        "a different min LOD clamp gives a different shape key"
    );

    let mut noisy = srv;
    noisy[3] = 0x1234_5678;
    noisy[9] = 0x8765_4321;
    noisy[12] = 0xAAAA_BBBB;
    assert_eq!(
        key(&srv),
        key(&noisy),
        "junk in the pad, the tail or past the address leaves the shape key alone"
    );

    // Only words 0 to 4 mean something in an unordered 1D array view, so
    // words 5 to 9 come back zero.
    let uav = uav_1d_array();
    let cleaned = normalize_placed_desc(true, &uav);
    assert_eq!(&cleaned[..5], &uav[..5]);
    assert_eq!(&cleaned[5..10], &[0; 5]);
    assert_eq!(cleaned[10], uav[10]);
    assert_eq!(cleaned[11], uav[11]);
    assert_eq!(&cleaned[12..], &[0; 4]);
}
