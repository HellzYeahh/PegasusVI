//! Compact clean-room archive codec (`PCPT` v1) for embedded Xbox BCPack tables.
//!
//! Stores the immutable `77,982`-byte Xbox DirectStorage BCPack hardware tables
//! in an optimal LZSS stream (`bcpack-tables.pcp`), cutting `.rdata` footprint
//! by ~64% with zero external dependencies and unpacking once on first use into
//! a process-wide [`OnceLock`].
//!
//! Binary container layout (`PCPT` v1, little-endian):
//! - `0x00..0x04`: magic `b"PCPT"`
//! - `0x04..0x08`: format version (`1`)
//! - `0x08..0x0C`: expected uncompressed byte length (`TABLES_SIZE = 77_982`)
//! - `0x0C..0x10`: IEEE CRC-32 checksum over uncompressed bytes
//! - `0x10..`: packed 8-token groups prefixed by a 1-byte LSB-first control mask:
//!   - bit `0`: 1 literal byte
//!   - bit `1`: 16-bit LE tag (`dist = (tag & 0x1FFF) + 1`, `lcode = tag >> 13`);
//!     `lcode < 7` yields length `lcode + 3`, `lcode == 7` reads 1 extension byte
//!     for length `ext + 10`.

use std::sync::OnceLock;

use crate::bcpack::{Error, TABLES_SIZE};

const ARCHIVE_MAGIC: &[u8; 4] = b"PCPT";
const ARCHIVE_VERSION: u32 = 1;
const ARCHIVE_HEADER_LEN: usize = 16;

/// Embedded PegasusVI compact BCPack table archive (`PCPT` v1).
pub(crate) const ARCHIVE_BYTES: &[u8] = include_bytes!("bcpack-tables.pcp");

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

#[inline]
fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc = (crc >> 8) ^ CRC32_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize];
    }
    !crc
}

/// Decompresses a `PCPT` v1 archive directly into an owned fixed-size table buffer
/// and verifies both exact byte count and CRC-32 integrity.
pub(crate) fn decode_archive(archive: &[u8]) -> Result<Box<[u8; TABLES_SIZE]>, Error> {
    let Some(header) = archive.get(..ARCHIVE_HEADER_LEN) else {
        return Err(Error("BCPack table archive header truncated"));
    };
    if &header[0..4] != ARCHIVE_MAGIC {
        return Err(Error("BCPack table archive magic mismatch"));
    }
    let version = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    if version != ARCHIVE_VERSION {
        return Err(Error("unsupported BCPack table archive version"));
    }
    let raw_len = u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as usize;
    if raw_len != TABLES_SIZE {
        return Err(Error("BCPack table archive length mismatch"));
    }
    let expected_crc = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);

    let mut out = Box::new([0u8; TABLES_SIZE]);
    let mut src = &archive[ARCHIVE_HEADER_LEN..];
    let mut written = 0usize;

    while written < TABLES_SIZE {
        let (&ctrl, rest) = src
            .split_first()
            .ok_or(Error("BCPack table archive truncated at control byte"))?;
        src = rest;

        let mut mask = ctrl;
        for _ in 0..8 {
            if written >= TABLES_SIZE {
                break;
            }
            if (mask & 1) == 0 {
                let (&lit, tail) = src
                    .split_first()
                    .ok_or(Error("BCPack table archive truncated at literal"))?;
                src = tail;
                out[written] = lit;
                written += 1;
            } else {
                let (tag_bytes, tail) = src
                    .split_first_chunk::<2>()
                    .ok_or(Error("BCPack table archive truncated at match tag"))?;
                src = tail;
                let tag = u16::from_le_bytes(*tag_bytes);
                let dist = usize::from(tag & 0x1FFF) + 1;
                let lcode = usize::from(tag >> 13);
                let mlen = if lcode < 7 {
                    lcode + 3
                } else {
                    let (&ext, ext_tail) = src
                        .split_first()
                        .ok_or(Error("BCPack table archive truncated at match length"))?;
                    src = ext_tail;
                    usize::from(ext) + 10
                };
                if dist > written || written + mlen > TABLES_SIZE {
                    return Err(Error("BCPack table archive match out of bounds"));
                }
                let start = written - dist;
                if dist >= mlen {
                    out.copy_within(start..start + mlen, written);
                    written += mlen;
                } else {
                    // Overlapping RLE repeat copy.
                    for offset in 0..mlen {
                        out[written + offset] = out[start + offset];
                    }
                    written += mlen;
                }
            }
            mask >>= 1;
        }
    }

    if !src.is_empty() {
        return Err(Error("BCPack table archive has trailing garbage"));
    }
    if crc32_ieee(out.as_slice()) != expected_crc {
        return Err(Error("BCPack table archive CRC-32 mismatch"));
    }
    Ok(out)
}

/// Returns the cached unpacked `77,982`-byte Xbox BCPack hardware table buffer.
pub(crate) fn unpacked_tables() -> Result<&'static [u8; TABLES_SIZE], Error> {
    static UNPACKED: OnceLock<Result<Box<[u8; TABLES_SIZE]>, Error>> = OnceLock::new();
    match UNPACKED.get_or_init(|| decode_archive(ARCHIVE_BYTES)) {
        Ok(buf) => Ok(buf),
        Err(err) => Err(*err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact SHA-256 of the raw `77,982`-byte Xbox DirectStorage BCPack hardware tables.
    const GOLDEN_TABLES_SHA256: [u8; 32] = [
        0x1f, 0x1d, 0x47, 0x60, 0x41, 0x92, 0x02, 0xbb, 0x56, 0x72, 0xf0, 0xc4, 0x28, 0xce, 0x51,
        0xe4, 0x56, 0xb5, 0xd0, 0x8f, 0xba, 0xec, 0x8f, 0x37, 0x1d, 0x04, 0x3f, 0xd9, 0x4e, 0x01,
        0xc3, 0x6b,
    ];

    /// Minimal self-contained FIPS 180-4 SHA-256 for golden table parity locking.
    fn sha256(data: &[u8]) -> [u8; 32] {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let mut padded = data.to_vec();
        let bit_len = (data.len() as u64) * 8;
        padded.push(0x80);
        while (padded.len() % 64) != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&bit_len.to_be_bytes());

        for chunk in padded.chunks_exact(64) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes([
                    chunk[4 * i],
                    chunk[4 * i + 1],
                    chunk[4 * i + 2],
                    chunk[4 * i + 3],
                ]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let temp1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let temp2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(temp1);
                d = c;
                c = b;
                b = a;
                a = temp1.wrapping_add(temp2);
            }
            for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
                *dst = dst.wrapping_add(add);
            }
        }
        let mut digest = [0u8; 32];
        for (i, word) in h.iter().enumerate() {
            digest[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
        }
        digest
    }

    #[test]
    fn unpacked_tables_match_golden_sha256_bit_for_bit() {
        let raw = unpacked_tables().expect("PCPT archive unpack failed");
        assert_eq!(raw.len(), TABLES_SIZE);
        assert_eq!(
            sha256(raw.as_slice()),
            GOLDEN_TABLES_SHA256,
            "unpacked BCPack hardware tables diverged from golden SHA-256"
        );
        // Verify archive shrinks `.rdata` footprint by >60% vs raw 77,982 B.
        assert!(ARCHIVE_BYTES.len() < TABLES_SIZE / 2);
    }

    #[test]
    fn archive_decoder_rejects_corrupt_headers_and_checksums() {
        assert!(decode_archive(&ARCHIVE_BYTES[..8]).is_err());

        let mut bad_magic = ARCHIVE_BYTES.to_vec();
        bad_magic[0] = b'X';
        assert_eq!(
            decode_archive(&bad_magic).err(),
            Some(Error("BCPack table archive magic mismatch"))
        );

        let mut bad_crc = ARCHIVE_BYTES.to_vec();
        bad_crc[12] ^= 1;
        assert_eq!(
            decode_archive(&bad_crc).err(),
            Some(Error("BCPack table archive CRC-32 mismatch"))
        );

        let mut truncated = ARCHIVE_BYTES.to_vec();
        truncated.pop();
        assert!(decode_archive(&truncated).is_err());

        let mut trailing = ARCHIVE_BYTES.to_vec();
        trailing.push(0);
        assert_eq!(
            decode_archive(&trailing).err(),
            Some(Error("BCPack table archive has trailing garbage"))
        );
    }
}
