//! Clean-room hashing helpers matching GTA VI 1.0.2.1 runtime keys:
//! - `joaat`: classic Jenkins one-at-a-time 32-bit hash (case-folded ASCII lowercase).
//! - `model_key`: low 64 bits of MurmurHash3_x64_128(seed = 0) over lowercase ASCII.

/// Jenkins one-at-a-time 32-bit hash (case-insensitive ASCII).
#[inline]
pub fn joaat(text: &str) -> u32 {
    let mut h: u32 = 0;
    for b in text.bytes() {
        let lower = if b.is_ascii_uppercase() { b + 32 } else { b };
        h = h.wrapping_add(u32::from(lower));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h = h.wrapping_add(h << 15);
    h
}

#[inline]
fn fmix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    k ^= k >> 33;
    k
}

/// Computes GTA VI's 64-bit model key: low 64 bits of `MurmurHash3_x64_128(lowercase, seed = 0)`.
pub fn model_key(name: &str) -> u64 {
    const C1: u64 = 0x87c3_7b91_1142_53d5;
    const C2: u64 = 0x4cf5_ad43_2745_937f;

    let bytes: Vec<u8> = name
        .bytes()
        .map(|b| if b.is_ascii_uppercase() { b + 32 } else { b })
        .collect();
    let len = bytes.len();
    let nblocks = len / 16;

    let mut h1: u64 = 0;
    let mut h2: u64 = 0;

    for i in 0..nblocks {
        let off = i * 16;
        let mut k1 = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        let mut k2 = u64::from_le_bytes(bytes[off + 8..off + 16].try_into().unwrap());

        k1 = k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 ^= k1;
        h1 = h1
            .rotate_left(27)
            .wrapping_add(h2)
            .wrapping_mul(5)
            .wrapping_add(0x52dc_e729);

        k2 = k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 ^= k2;
        h2 = h2
            .rotate_left(31)
            .wrapping_add(h1)
            .wrapping_mul(5)
            .wrapping_add(0x3849_5ab5);
    }

    let tail = &bytes[nblocks * 16..];
    let mut k1: u64 = 0;
    let mut k2: u64 = 0;
    let rem = tail.len();
    if rem >= 15 {
        k2 ^= u64::from(tail[14]) << 48;
    }
    if rem >= 14 {
        k2 ^= u64::from(tail[13]) << 40;
    }
    if rem >= 13 {
        k2 ^= u64::from(tail[12]) << 32;
    }
    if rem >= 12 {
        k2 ^= u64::from(tail[11]) << 24;
    }
    if rem >= 11 {
        k2 ^= u64::from(tail[10]) << 16;
    }
    if rem >= 10 {
        k2 ^= u64::from(tail[9]) << 8;
    }
    if rem >= 9 {
        k2 ^= u64::from(tail[8]);
        k2 = k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 ^= k2;
    }
    if rem >= 8 {
        k1 ^= u64::from(tail[7]) << 56;
    }
    if rem >= 7 {
        k1 ^= u64::from(tail[6]) << 48;
    }
    if rem >= 6 {
        k1 ^= u64::from(tail[5]) << 40;
    }
    if rem >= 5 {
        k1 ^= u64::from(tail[4]) << 32;
    }
    if rem >= 4 {
        k1 ^= u64::from(tail[3]) << 24;
    }
    if rem >= 3 {
        k1 ^= u64::from(tail[2]) << 16;
    }
    if rem >= 2 {
        k1 ^= u64::from(tail[1]) << 8;
    }
    if rem >= 1 {
        k1 ^= u64::from(tail[0]);
        k1 = k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 ^= k1;
    }

    let len64 = len as u64;
    h1 ^= len64;
    h2 ^= len64;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix64(h1);
    h2 = fmix64(h2);
    h1.wrapping_add(h2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_hashes_match_rage_1021() {
        assert_eq!(joaat("player_jason"), 0x072B_3FF4);
        assert_eq!(joaat("player_lucia"), 0xD058_819F);
        assert_eq!(joaat("currency_cash"), 0x7C40_7083);
        assert_eq!(model_key("player_story000_00"), 0x6B13_B6B4_3F95_9856);
    }
}
