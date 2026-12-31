//! 100% clean-room zero-dependency pure-Rust LZ4 standard block codec with an
//! HC4 hash-chain matcher encoder and a high-speed bounds-checked decoder.
//!
//! # Wire Format
//! Produces and consumes strictly standard LZ4 block streams (no frame wrapper):
//! each sequence carries a 1-byte token `(literal_len_nib << 4) | match_len_nib`,
//! optional multi-byte literal length extension (`0xFF` run), literal payload,
//! and (except on the terminal literal-only sequence) a 16-bit little-endian
//! backreference `offset` (`1..=65535`) plus optional match length extension.
//!
//! # Safety
//! Zero `unsafe` code. Every slice read, write, and length accumulation is
//! bounds-checked and overflow-checked so malformed or adversarial streams
//! return a clean [`HyperionError::Lz4`] error without panics or UB.

use crate::error::{HyperionError, Result};

/// Minimum match length encoded by standard LZ4 block format.
const MIN_MATCH: usize = 4;

/// Number of trailing bytes always emitted as literals (LZ4 block end-of-block invariant).
const LAST_LITERALS: usize = 5;

/// Minimum remaining input length required to start a new match (LZ4 MFLIMIT = 12).
const MF_LIMIT: usize = 12;

/// Maximum backward match distance representable in a 16-bit LZ4 offset.
const MAX_DISTANCE: usize = 65_535;

/// Hash table bit width (`32,768` head entries = 128 KiB L2-resident table).
const HASH_LOG: u32 = 15;
const HASH_SIZE: usize = 1 << HASH_LOG;

/// Circular chain table size covering the full 64 KiB LZ4 sliding window.
const CHAIN_SIZE: usize = 1 << 16;
const CHAIN_MASK: usize = CHAIN_SIZE - 1;

/// Sentinel indicating an empty hash-table bucket.
const NO_POS: u32 = u32::MAX;

/// Knuth multiplicative hash constant for 4-byte sequence hashing.
const HASH_PRIME: u32 = 2_654_435_761;

/// Compression effort level for the clean-room LZ4 HC4 hash-chain encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lz4Hc4Level {
    /// Fast hash-chain search (16 chain steps) — high throughput.
    Fast,
    /// Balanced HC4 search (64 chain steps + lazy evaluation) — ~60% ratio on geometry/RAGE buffers.
    #[default]
    Default,
    /// Deep HC4 search (256 chain steps + lazy evaluation) — maximum LZ4 block ratio.
    Best,
}

impl Lz4Hc4Level {
    #[inline]
    const fn max_chain_steps(self) -> usize {
        match self {
            Self::Fast => 16,
            Self::Default => 64,
            Self::Best => 256,
        }
    }

    #[inline]
    const fn good_enough_match(self) -> usize {
        match self {
            Self::Fast => 64,
            Self::Default => 128,
            Self::Best => 512,
        }
    }
}

/// Conservative worst-case output size in bytes for compressing `input_len` bytes
/// into a standard LZ4 block.
#[inline]
#[must_use]
pub const fn compress_bound(input_len: usize) -> usize {
    if input_len == 0 {
        return 0;
    }
    input_len.saturating_add(input_len / 255).saturating_add(16)
}

#[inline]
fn read_u32_le(src: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]])
}

#[inline]
fn hash4(val: u32) -> usize {
    (val.wrapping_mul(HASH_PRIME) >> (32 - HASH_LOG)) as usize
}

/// Counts matching bytes between `src[a..limit]` and `src[b..limit]` using 8-byte
/// word comparisons before finishing the remaining tail bytes.
#[inline]
fn count_match_len(src: &[u8], a: usize, b: usize, limit: usize) -> usize {
    let mut len = 0usize;
    let max_len = limit - b;
    while len + 8 <= max_len {
        let wa = u64::from_le_bytes([
            src[a + len],
            src[a + len + 1],
            src[a + len + 2],
            src[a + len + 3],
            src[a + len + 4],
            src[a + len + 5],
            src[a + len + 6],
            src[a + len + 7],
        ]);
        let wb = u64::from_le_bytes([
            src[b + len],
            src[b + len + 1],
            src[b + len + 2],
            src[b + len + 3],
            src[b + len + 4],
            src[b + len + 5],
            src[b + len + 6],
            src[b + len + 7],
        ]);
        let diff = wa ^ wb;
        if diff != 0 {
            return len + (diff.trailing_zeros() as usize >> 3);
        }
        len += 8;
    }
    while len < max_len && src[a + len] == src[b + len] {
        len += 1;
    }
    len
}

/// Writes an LZ4 multi-byte length extension (`len` must already have `15` subtracted).
#[inline]
fn push_ext_len(out: &mut Vec<u8>, mut extra: usize) {
    while extra >= 255 {
        out.push(255);
        extra -= 255;
    }
    out.push(extra as u8);
}

/// Emits one complete LZ4 sequence (literals + match).
#[inline]
fn emit_sequence(out: &mut Vec<u8>, literals: &[u8], offset: u16, match_len: usize) {
    debug_assert!(offset >= 1);
    debug_assert!(match_len >= MIN_MATCH);

    let lit_len = literals.len();
    let ml_code = match_len - MIN_MATCH;
    let lit_nib = lit_len.min(15) as u8;
    let ml_nib = ml_code.min(15) as u8;

    out.push((lit_nib << 4) | ml_nib);
    if lit_len >= 15 {
        push_ext_len(out, lit_len - 15);
    }
    out.extend_from_slice(literals);
    out.extend_from_slice(&offset.to_le_bytes());
    if ml_code >= 15 {
        push_ext_len(out, ml_code - 15);
    }
}

/// Emits the mandatory terminal literal-only sequence at the end of an LZ4 block.
#[inline]
fn emit_last_literals(out: &mut Vec<u8>, literals: &[u8]) {
    let lit_len = literals.len();
    let lit_nib = lit_len.min(15) as u8;
    out.push(lit_nib << 4);
    if lit_len >= 15 {
        push_ext_len(out, lit_len - 15);
    }
    out.extend_from_slice(literals);
}

/// Reusable HC4 hash-chain matcher state so repeated block encodes avoid reallocating tables.
pub struct Lz4Hc4Encoder {
    head: Vec<u32>,
    chain: Vec<u16>,
    level: Lz4Hc4Level,
}

impl Lz4Hc4Encoder {
    /// Creates a new reusable HC4 encoder at `level`.
    #[must_use]
    pub fn new(level: Lz4Hc4Level) -> Self {
        Self {
            head: vec![NO_POS; HASH_SIZE],
            chain: vec![0u16; CHAIN_SIZE],
            level,
        }
    }

    #[inline]
    fn insert_pos(&mut self, src: &[u8], pos: usize) {
        let h = hash4(read_u32_le(src, pos));
        let prev = self.head[h];
        let delta = if prev != NO_POS {
            let d = pos.saturating_sub(prev as usize);
            if d > 0 && d <= MAX_DISTANCE {
                d as u16
            } else {
                0
            }
        } else {
            0
        };
        self.chain[pos & CHAIN_MASK] = delta;
        self.head[h] = pos as u32;
    }

    /// Searches the hash chain rooted at `pos` for the longest match up to `match_limit`.
    /// Returns `(best_len, best_offset)` where `best_len == 0` means no match `>= MIN_MATCH`.
    fn find_best_match(
        &self,
        src: &[u8],
        pos: usize,
        match_limit: usize,
        min_len: usize,
    ) -> (usize, usize) {
        let target = read_u32_le(src, pos);
        let h = hash4(target);
        let first = self.head[h];
        if first == NO_POS {
            return (0, 0);
        }

        let min_pos = pos.saturating_sub(MAX_DISTANCE);
        let mut cand = first as usize;
        let mut best_len = min_len.saturating_sub(1);
        let mut best_off = 0usize;
        let max_steps = self.level.max_chain_steps();
        let good_enough = self.level.good_enough_match();
        let mut steps = 0usize;

        while cand >= min_pos && cand < pos && steps < max_steps {
            // Fast end-byte rejection before full 4-byte + 8-byte extension.
            if (best_len < MIN_MATCH || src[cand + best_len] == src[pos + best_len])
                && read_u32_le(src, cand) == target
            {
                let mlen = MIN_MATCH
                    + count_match_len(src, cand + MIN_MATCH, pos + MIN_MATCH, match_limit);
                if mlen > best_len {
                    best_len = mlen;
                    best_off = pos - cand;
                    if best_len >= good_enough || pos + best_len >= match_limit {
                        break;
                    }
                }
            }
            let delta = self.chain[cand & CHAIN_MASK] as usize;
            if delta == 0 || delta > cand {
                break;
            }
            cand -= delta;
            steps += 1;
        }

        if best_len >= min_len {
            (best_len, best_off)
        } else {
            (0, 0)
        }
    }

    /// Compresses `src` into a standard LZ4 block using HC4 hash chains and lazy matching.
    #[must_use]
    pub fn compress(&mut self, src: &[u8]) -> Vec<u8> {
        if src.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(compress_bound(src.len()).min(src.len() + 64));
        if src.len() < MF_LIMIT {
            emit_last_literals(&mut out, src);
            return out;
        }

        // Reset tables cleanly for this block.
        self.head.fill(NO_POS);
        self.chain.fill(0);

        let match_limit = src.len() - LAST_LITERALS;
        let mf_limit = src.len() - MF_LIMIT;

        let mut anchor = 0usize;
        let mut ip = 0usize;
        let mut next_insert = 0usize;

        while ip <= mf_limit {
            while next_insert < ip {
                self.insert_pos(src, next_insert);
                next_insert += 1;
            }

            let (mut best_len, mut best_off) =
                self.find_best_match(src, ip, match_limit, MIN_MATCH);
            self.insert_pos(src, ip);
            next_insert = ip + 1;

            if best_len < MIN_MATCH {
                ip += 1;
                continue;
            }

            // Lazy evaluation (HC step): shift 1 byte forward only when the next position
            // yields a strictly net-profitable match (`>= best_len + 2`, offsetting the +1 literal).
            let mut match_pos = ip;
            while match_pos < mf_limit {
                let probe = match_pos + 1;
                let (next_len, next_off) =
                    self.find_best_match(src, probe, match_limit, best_len + 2);
                self.insert_pos(src, probe);
                next_insert = probe + 1;
                if next_len >= best_len + 2 {
                    match_pos = probe;
                    best_len = next_len;
                    best_off = next_off;
                } else {
                    break;
                }
            }

            emit_sequence(&mut out, &src[anchor..match_pos], best_off as u16, best_len);
            let match_end = match_pos + best_len;
            anchor = match_end;

            // Populate hash chains inside the matched span (bounded so huge RLE runs stay fast).
            let insert_cap = match_end.min(mf_limit + 1);
            if insert_cap.saturating_sub(next_insert) <= 256 {
                while next_insert < insert_cap {
                    self.insert_pos(src, next_insert);
                    next_insert += 1;
                }
            } else {
                // Insert first 32 and last 32 positions of long runs to keep chains fresh in O(1).
                let head_end = (next_insert + 32).min(insert_cap);
                while next_insert < head_end {
                    self.insert_pos(src, next_insert);
                    next_insert += 1;
                }
                let tail_start = insert_cap.saturating_sub(32).max(next_insert);
                next_insert = tail_start;
                while next_insert < insert_cap {
                    self.insert_pos(src, next_insert);
                    next_insert += 1;
                }
            }

            ip = match_end;
        }

        emit_last_literals(&mut out, &src[anchor..]);
        out
    }
}

/// Compresses `src` into a standard LZ4 block at [`Lz4Hc4Level::Default`].
#[must_use]
pub fn compress_hc4(src: &[u8]) -> Vec<u8> {
    compress_hc4_level(src, Lz4Hc4Level::Default)
}

/// Compresses `src` into a standard LZ4 block using the clean-room HC4 encoder at `level`.
#[must_use]
pub fn compress_hc4_level(src: &[u8], level: Lz4Hc4Level) -> Vec<u8> {
    if src.is_empty() {
        return Vec::new();
    }
    if src.len() < MF_LIMIT {
        let mut out = Vec::with_capacity(src.len() + 2);
        emit_last_literals(&mut out, src);
        return out;
    }
    let mut enc = Lz4Hc4Encoder::new(level);
    enc.compress(src)
}

/// Decodes a standard LZ4 block from `src` directly into `dst`, returning the exact
/// number of decoded bytes written.
///
/// Strictly bounds-checked with zero `unsafe`: rejects truncated streams, zero offsets,
/// out-of-bounds backreferences, integer overflows, and destination buffer overruns.
pub fn decompress_block_into(src: &[u8], dst: &mut [u8]) -> Result<usize> {
    if src.is_empty() {
        return Ok(0);
    }

    let mut sp = 0usize;
    let mut dp = 0usize;
    let src_len = src.len();
    let dst_len = dst.len();

    loop {
        if sp >= src_len {
            return Err(HyperionError::Lz4 {
                reason: "unexpected end of LZ4 block while reading sequence token",
            });
        }
        let token = src[sp];
        sp += 1;

        // 1. Literal length + literal copy.
        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            loop {
                if sp >= src_len {
                    return Err(HyperionError::Lz4 {
                        reason: "truncated LZ4 literal length extension",
                    });
                }
                let ext = src[sp];
                sp += 1;
                lit_len = lit_len
                    .checked_add(usize::from(ext))
                    .ok_or(HyperionError::Lz4 {
                        reason: "LZ4 literal length overflow",
                    })?;
                if ext != 255 {
                    break;
                }
            }
        }

        let lit_src_end = sp.checked_add(lit_len).ok_or(HyperionError::Lz4 {
            reason: "LZ4 literal source range overflow",
        })?;
        if lit_src_end > src_len {
            return Err(HyperionError::Lz4 {
                reason: "truncated LZ4 literal payload",
            });
        }
        let lit_dst_end = dp.checked_add(lit_len).ok_or(HyperionError::Lz4 {
            reason: "LZ4 literal destination range overflow",
        })?;
        if lit_dst_end > dst_len {
            return Err(HyperionError::Lz4 {
                reason: "LZ4 literal copy exceeds destination capacity",
            });
        }
        if lit_len > 0 {
            dst[dp..lit_dst_end].copy_from_slice(&src[sp..lit_src_end]);
            sp = lit_src_end;
            dp = lit_dst_end;
        }

        // Standard LZ4 block ends immediately after the terminal literal sequence.
        if sp == src_len {
            // Terminal sequence must not carry a non-zero match nibble with no offset.
            if (token & 0x0F) != 0 {
                return Err(HyperionError::Lz4 {
                    reason: "truncated LZ4 stream: missing match offset on final sequence",
                });
            }
            return Ok(dp);
        }

        // 2. Match backreference offset (2 bytes LE, must be 1..=dp).
        if sp + 2 > src_len {
            return Err(HyperionError::Lz4 {
                reason: "truncated LZ4 match offset",
            });
        }
        let offset = usize::from(u16::from_le_bytes([src[sp], src[sp + 1]]));
        sp += 2;
        if offset == 0 || offset > dp {
            return Err(HyperionError::Lz4 {
                reason: "invalid LZ4 match offset (zero or before output start)",
            });
        }

        // 3. Match length (minimum 4 + optional 0xFF extension bytes).
        let mut match_len = usize::from(token & 0x0F) + MIN_MATCH;
        if (token & 0x0F) == 15 {
            loop {
                if sp >= src_len {
                    return Err(HyperionError::Lz4 {
                        reason: "truncated LZ4 match length extension",
                    });
                }
                let ext = src[sp];
                sp += 1;
                match_len = match_len
                    .checked_add(usize::from(ext))
                    .ok_or(HyperionError::Lz4 {
                        reason: "LZ4 match length overflow",
                    })?;
                if ext != 255 {
                    break;
                }
            }
        }

        let match_dst_end = dp.checked_add(match_len).ok_or(HyperionError::Lz4 {
            reason: "LZ4 match destination range overflow",
        })?;
        if match_dst_end > dst_len {
            return Err(HyperionError::Lz4 {
                reason: "LZ4 match copy exceeds destination capacity",
            });
        }

        let match_start = dp - offset;
        if offset >= match_len {
            // Fast non-overlapping copy.
            dst.copy_within(match_start..match_start + match_len, dp);
        } else if offset == 1 {
            // Fast single-byte RLE fill (vectorizes to memset).
            let byte = dst[match_start];
            dst[dp..match_dst_end].fill(byte);
        } else {
            // Doubling chunk copy for overlapping RLE patterns (`2 <= offset < match_len`).
            let mut copied = offset;
            dst.copy_within(match_start..dp, dp);
            while copied < match_len {
                let chunk = copied.min(match_len - copied);
                dst.copy_within(dp..dp + chunk, dp + copied);
                copied += chunk;
            }
        }
        dp = match_dst_end;
    }
}

/// Decodes a standard LZ4 block into a newly allocated buffer of exact length `expected_len`.
///
/// Rejects both short outputs and overruns so callers get exact byte-length verification.
pub fn decompress_block(src: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    if expected_len == 0 {
        if src.is_empty() {
            return Ok(Vec::new());
        }
        // Standard LZ4 allows a single 0x00 token encoding 0 literals and 0 matches.
        if src == [0u8] {
            return Ok(Vec::new());
        }
        return Err(HyperionError::Lz4 {
            reason: "non-empty LZ4 stream for zero-length expected output",
        });
    }
    let mut out = vec![0u8; expected_len];
    let written = decompress_block_into(src, &mut out)?;
    if written != expected_len {
        return Err(HyperionError::Lz4 {
            reason: "decompressed LZ4 block length mismatch",
        });
    }
    Ok(out)
}

#[cfg(test)]
mod lz4_hc4_tests {
    use super::*;

    fn prng_bytes(len: usize, mut state: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            out.push((state >> 24) as u8);
        }
        out
    }

    fn structured_geometry_buffer(len: usize) -> Vec<u8> {
        // Simulates a realistic 1 MiB RAGE vertex/index/header buffer with repeating strides,
        // quantized vertex coords, zero padding, and index runs.
        let mut out = Vec::with_capacity(len);
        let mut idx: u32 = 0;
        while out.len() < len {
            let chunk = idx % 64;
            let x = ((idx.wrapping_mul(17) & 0x0FFF) as u16).to_le_bytes();
            let y = ((chunk.wrapping_mul(31) & 0x0FFF) as u16).to_le_bytes();
            let z = (((idx / 64).wrapping_mul(13) & 0x03FF) as u16).to_le_bytes();
            let norm = [0x00, 0x7F, 0x00, 0x00];
            let uv = [(chunk as u8) & 0x3F, 0x40];
            for &b in [
                x[0], x[1], y[0], y[1], z[0], z[1], norm[0], norm[1], norm[2], norm[3], uv[0],
                uv[1],
            ]
            .iter()
            {
                if out.len() < len {
                    out.push(b);
                }
            }
            idx = idx.wrapping_add(1);
        }
        out
    }

    #[test]
    fn roundtrip_empty_and_small_buffers() {
        assert!(compress_hc4(b"").is_empty());
        assert!(decompress_block(b"", 0).unwrap().is_empty());
        assert!(decompress_block(&[0u8], 0).unwrap().is_empty());

        for len in 1..=64 {
            let input: Vec<u8> = (0..len).map(|i| (i * 7 + 3) as u8).collect();
            for level in [Lz4Hc4Level::Fast, Lz4Hc4Level::Default, Lz4Hc4Level::Best] {
                let comp = compress_hc4_level(&input, level);
                let dec = decompress_block(&comp, input.len()).expect("decode small");
                assert_eq!(dec, input, "mismatch for len={len} level={level:?}");
            }
        }
    }

    #[test]
    fn roundtrip_incompressible_random_data() {
        for &len in &[17usize, 255, 256, 257, 4096, 65_537] {
            let random = prng_bytes(len, 0x9E37_79B9_7F4A_7C15 ^ (len as u64));
            let comp = compress_hc4(&random);
            assert!(comp.len() <= compress_bound(len));
            let dec = decompress_block(&comp, len).expect("decode random");
            assert_eq!(dec, random);
        }
    }

    #[test]
    fn roundtrip_repetitive_and_overlapping_rle_offsets() {
        // offset = 1 (single-byte run)
        let rle1 = vec![0xA5u8; 131_072];
        let c1 = compress_hc4(&rle1);
        assert!(
            c1.len() < 600,
            "RLE-1 should compress >200x, got {} B",
            c1.len()
        );
        assert_eq!(decompress_block(&c1, rle1.len()).unwrap(), rle1);

        // offset = 2, 3, 4, 7 (overlapping RLE patterns)
        for pat in [&b"AB"[..], &b"XYZ"[..], &b"1234"[..], &b"RAGE6VI"[..]] {
            let mut data = Vec::with_capacity(65_536);
            while data.len() < 65_536 {
                data.extend_from_slice(pat);
            }
            data.truncate(65_536);
            let comp = compress_hc4(&data);
            assert!(
                comp.len() < 400,
                "pattern {:?} should compress tightly, got {} B",
                pat,
                comp.len()
            );
            assert_eq!(decompress_block(&comp, data.len()).unwrap(), data);
        }
    }

    #[test]
    fn roundtrip_1_mib_structured_binary_geometry_buffer() {
        let geom = structured_geometry_buffer(1 << 20);
        let comp = compress_hc4(&geom);
        assert!(
            comp.len() < (geom.len() * 65) / 100,
            "expected <65% ratio on 1 MiB geometry buffer, got {} / {} B",
            comp.len(),
            geom.len()
        );
        let dec = decompress_block(&comp, geom.len()).expect("decode 1 MiB geometry");
        assert_eq!(dec, geom);

        // Best level should produce at least as compact output as Fast level.
        let comp_fast = compress_hc4_level(&geom, Lz4Hc4Level::Fast);
        let comp_best = compress_hc4_level(&geom, Lz4Hc4Level::Best);
        assert_eq!(decompress_block(&comp_fast, geom.len()).unwrap(), geom);
        assert_eq!(decompress_block(&comp_best, geom.len()).unwrap(), geom);
        assert!(comp_best.len() <= comp_fast.len() + 64);
    }

    #[test]
    fn corrupted_streams_are_rejected_cleanly_without_panicking() {
        // 1. Truncated literal length extension
        assert!(decompress_block(&[0xF0, 0xFF], 512).is_err());
        // 2. Truncated literal payload
        assert!(decompress_block(&[0x50, b'a', b'b'], 5).is_err());
        // 3. Final sequence carrying non-zero match nibble without offset
        assert!(decompress_block(&[0x21, b'x', b'y'], 2).is_err());
        // 4. Truncated 1-byte match offset
        assert!(decompress_block(&[0x10, b'a', 0x01], 16).is_err());
        // 5. Zero match offset
        assert!(decompress_block(&[0x40, b'a', b'b', b'c', b'd', 0x00, 0x00], 16).is_err());
        // 6. Out-of-bounds backreference offset (> dst_pos)
        assert!(decompress_block(&[0x20, b'a', b'b', 0x05, 0x00], 16).is_err());
        // 7. Output overrun (match exceeds dst capacity)
        assert!(decompress_block(&[0x10, b'a', 0x01, 0x00], 3).is_err());
        // 8. Truncated match length extension
        assert!(decompress_block(&[0x1F, b'a', 0x01, 0x00, 0xFF], 512).is_err());
        // 9. Exact length mismatch (short output)
        let valid = compress_hc4(b"hello world hello world hello world");
        assert!(decompress_block(&valid, 100).is_err());
        // 10. Non-empty stream for zero expected output
        assert!(decompress_block(&[0x10, b'a'], 0).is_err());
    }
}
