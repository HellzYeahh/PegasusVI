//! The chunk arithmetic on inputs built by hand. The hash pin was taken from the code before
//! its rewrite; its value is not to change.

use super::{TILE, chunk_range, chunk_width};

#[test]
fn widths_round_up_to_whole_chunks_and_never_overflow() {
    let cases = [
        ((0, 4), Some(4)),
        ((4, 4), Some(4)),
        ((5, 4), Some(8)),
        ((u64::MAX, 4), None),
        ((1, 0), None),
    ];
    for ((size, chunk), width) in cases {
        assert_eq!(chunk_width(size, chunk), width, "{size} on {chunk}");
    }
}

#[test]
fn a_use_of_no_bytes_holds_one_and_ranges_stop_at_the_end() {
    let width = 16;
    assert_eq!(chunk_range(width, 4, 3, 0), Some((0, 0)));
    assert_eq!(chunk_range(width, 4, 3, 2), Some((0, 1)));
    assert_eq!(chunk_range(width, 4, 12, 100), Some((3, 3)));
    assert_eq!(chunk_range(width, 4, 16, 1), None);
}

#[test]
fn a_length_past_the_top_reaches_the_end_of_the_buffer() {
    assert_eq!(chunk_range(16, 4, 15, u64::MAX), Some((3, 3)));
    assert_eq!(chunk_range(16, 4, 8, u64::MAX), Some((2, 3)));
}

#[test]
fn pin_chunks() {
    let mut text = String::new();
    for chunk in [0u64, 1, TILE, 3 * TILE, 1 << 20] {
        for size in [0u64, 1, TILE - 1, TILE, TILE + 1, 5 << 20, u64::MAX - 3] {
            text += &format!("{:?};", chunk_width(size, chunk));
            for (offset, bytes) in [
                (0u64, 0u64),
                (0, 1),
                (TILE - 1, 2),
                (TILE, TILE),
                (3 << 20, u64::MAX),
                (size, 1),
            ] {
                text += &format!("{:?}", chunk_range(size, chunk, offset, bytes));
            }
        }
    }
    let fnv = text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    assert_eq!(fnv, 4381946499218285994, "{text}");
}
