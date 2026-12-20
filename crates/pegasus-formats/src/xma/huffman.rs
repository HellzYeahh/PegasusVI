//! MSB-first frame bitstream reader and two-level O(1) canonical Huffman tables.

use std::sync::OnceLock;

use super::tables::*;

pub(super) struct BitReader<'a> {
    payload: &'a [u8],
    cursor: usize,
    pub(super) limit: usize,
}

impl<'a> BitReader<'a> {
    #[inline]
    pub(super) fn new(payload: &'a [u8], bit_limit: usize) -> Self {
        let clamped = bit_limit.min(payload.len().saturating_mul(8));
        Self {
            payload,
            cursor: 0,
            limit: clamped,
        }
    }

    #[inline]
    pub(super) fn peek_u32(&self) -> u32 {
        let byte_pos = self.cursor >> 3;
        let bit_off = self.cursor & 7;
        if let Some(chunk) = self.payload.get(byte_pos..byte_pos + 8) {
            let word = u64::from_be_bytes(chunk.try_into().unwrap());
            ((word << bit_off) >> 32) as u32
        } else {
            self.peek_u32_tail(byte_pos, bit_off)
        }
    }

    /// Cold fallback for peeking within the final 8 bytes of a frame buffer.
    #[cold]
    #[inline(never)]
    fn peek_u32_tail(&self, byte_pos: usize, bit_off: usize) -> u32 {
        let mut padded = [0u8; 8];
        if let Some(rem) = self.payload.get(byte_pos..) {
            let count = rem.len().min(8);
            padded[..count].copy_from_slice(&rem[..count]);
        }
        ((u64::from_be_bytes(padded) << bit_off) >> 32) as u32
    }

    #[inline]
    pub(super) fn take_bits(&mut self, width: u32) -> u32 {
        if width == 0 {
            return 0;
        }
        let val = self.peek_u32() >> (32 - width);
        self.cursor += width as usize;
        val
    }

    #[inline]
    pub(super) fn take_flag(&mut self) -> bool {
        self.take_bits(1) != 0
    }

    #[inline]
    pub(super) fn take_signed(&mut self, width: u32) -> i32 {
        let shift = 32 - width;
        ((self.take_bits(width) << shift) as i32) >> shift
    }

    #[inline]
    pub(super) fn skip_bits(&mut self, count: usize) {
        self.cursor += count;
    }

    #[inline]
    pub(super) fn position(&self) -> usize {
        self.cursor
    }

    #[inline]
    pub(super) fn is_past_end(&self) -> bool {
        self.cursor > self.limit
    }

    #[inline]
    pub(super) fn has_bits_left(&self) -> bool {
        self.cursor < self.limit
    }
}

/// Root lookup width for two-level canonical Huffman decoding (1024 x 4 B = 4 KiB).
const ROOT_LOOKUP_BITS: usize = 10;
const BRANCH_TAG_BIT: u32 = 1 << 31;

/// Compact 32-bit cell for two-level prefix code lookup:
/// - Leaf (`bit 31 == 0`): `(bit_len << 24) | (symbol as i16 as u16 as u32)`
/// - Branch (`bit 31 == 1`): `BRANCH_TAG_BIT | (sub_bits << 24) | (base_index & 0x00FF_FFFF)`
#[derive(Clone, Copy)]
struct LookupCell(u32);

impl LookupCell {
    const EMPTY: Self = Self(0);

    #[inline]
    fn leaf(symbol: i16, bit_len: u8) -> Self {
        debug_assert!((1..=31).contains(&bit_len));
        Self((u32::from(bit_len) << 24) | u32::from(symbol as u16))
    }

    #[inline]
    fn branch(sub_bits: u8, base: usize) -> Self {
        debug_assert!((1..=21).contains(&sub_bits));
        debug_assert!(base <= 0x00FF_FFFF);
        Self(BRANCH_TAG_BIT | (u32::from(sub_bits) << 24) | (base as u32))
    }

    #[inline]
    fn is_branch(self) -> bool {
        (self.0 & BRANCH_TAG_BIT) != 0
    }

    #[inline]
    fn width_field(self) -> u32 {
        (self.0 >> 24) & 0x7F
    }

    #[inline]
    fn branch_base(self) -> usize {
        (self.0 & 0x00FF_FFFF) as usize
    }

    #[inline]
    fn leaf_symbol(self) -> i32 {
        i32::from((self.0 & 0xFFFF) as u16 as i16)
    }
}

/// Two-level O(1) prefix code decoder table built from canonical `(symbol, len)` specs.
pub(super) struct PrefixTable {
    root: [LookupCell; 1 << ROOT_LOOKUP_BITS],
    overflow: Vec<LookupCell>,
    #[cfg(test)]
    pub(super) canonical: Vec<(u32, u8, i32)>,
}

impl PrefixTable {
    fn from_canonical(entries: impl Iterator<Item = (i32, u8)>) -> Self {
        let mut assigned = Vec::new();
        let mut next_code = 0u64;
        for (sym, bits) in entries {
            debug_assert!((1..=31).contains(&bits));
            let sym_i16 = i16::try_from(sym).expect("XMA Huffman symbol fits in i16");
            assigned.push((next_code as u32, bits, sym_i16));
            next_code += 1u64 << (32 - u32::from(bits));
        }

        let mut root = [LookupCell::EMPTY; 1 << ROOT_LOOKUP_BITS];
        let mut bucket_max_bits = [0u8; 1 << ROOT_LOOKUP_BITS];
        let root_shift = 32 - ROOT_LOOKUP_BITS;

        for &(code, bits, sym) in &assigned {
            let bucket = (code >> root_shift) as usize;
            if usize::from(bits) <= ROOT_LOOKUP_BITS {
                let span = 1usize << (ROOT_LOOKUP_BITS - usize::from(bits));
                let cell = LookupCell::leaf(sym, bits);
                root[bucket..bucket + span].fill(cell);
            } else if bits > bucket_max_bits[bucket] {
                bucket_max_bits[bucket] = bits;
            }
        }

        let mut overflow = Vec::new();
        for (bucket, &deepest) in bucket_max_bits.iter().enumerate() {
            if usize::from(deepest) > ROOT_LOOKUP_BITS {
                let sub_bits = usize::from(deepest) - ROOT_LOOKUP_BITS;
                let base = overflow.len();
                overflow.resize(base + (1usize << sub_bits), LookupCell::EMPTY);
                root[bucket] = LookupCell::branch(sub_bits as u8, base);
            }
        }

        for &(code, bits, sym) in &assigned {
            if usize::from(bits) <= ROOT_LOOKUP_BITS {
                continue;
            }
            let bucket = (code >> root_shift) as usize;
            let branch = root[bucket];
            let sub_bits = branch.width_field() as usize;
            let base = branch.branch_base();
            let sub_idx = ((code << ROOT_LOOKUP_BITS) >> (32 - sub_bits)) as usize;
            let span = 1usize << (ROOT_LOOKUP_BITS + sub_bits - usize::from(bits));
            let cell = LookupCell::leaf(sym, bits);
            overflow[base + sub_idx..base + sub_idx + span].fill(cell);
        }

        Self {
            root,
            overflow,
            #[cfg(test)]
            canonical: assigned
                .into_iter()
                .map(|(code, bits, sym)| (code, bits, i32::from(sym)))
                .collect(),
        }
    }

    #[inline]
    pub(super) fn decode(&self, reader: &mut BitReader<'_>) -> i32 {
        let lookahead = reader.peek_u32();
        let mut cell = self.root[(lookahead >> (32 - ROOT_LOOKUP_BITS)) as usize];
        if cell.is_branch() {
            let sub_w = cell.width_field();
            let sub_off = ((lookahead << ROOT_LOOKUP_BITS) >> (32 - sub_w)) as usize;
            cell = self.overflow[cell.branch_base() + sub_off];
        }
        reader.skip_bits(cell.width_field() as usize);
        cell.leaf_symbol()
    }
}

pub(super) struct HuffmanBank {
    pub(super) sf_delta: PrefixTable,
    pub(super) sf_run_level: PrefixTable,
    pub(super) coeff_rl: [PrefixTable; 2],
    pub(super) vec4: PrefixTable,
    pub(super) vec2: PrefixTable,
    pub(super) vec1: PrefixTable,
}

pub(super) fn huffman_bank() -> &'static HuffmanBank {
    static BANK: OnceLock<HuffmanBank> = OnceLock::new();
    BANK.get_or_init(|| {
        let from_pairs = |src: &'static [(u16, u8)], bias: i32| {
            PrefixTable::from_canonical(src.iter().map(move |&(s, l)| (i32::from(s) + bias, l)))
        };
        HuffmanBank {
            sf_delta: from_pairs(&SCALE, -60),
            sf_run_level: from_pairs(&SCALE_RL, 0),
            coeff_rl: [
                PrefixTable::from_canonical(
                    COEF0_SYMS
                        .iter()
                        .zip(COEF0_LENS)
                        .map(|(&s, l)| (i32::from(s), l)),
                ),
                from_pairs(&COEF1, 0),
            ],
            vec4: PrefixTable::from_canonical(
                VEC4_SYMS
                    .iter()
                    .zip(VEC4_LENS)
                    .map(|(&s, l)| (i32::from(s) - 1, l)),
            ),
            vec2: from_pairs(&VEC2, -1),
            vec1: from_pairs(&VEC1, 0),
        }
    })
}

/// Reads an escape-coded unsigned integer (8, 16, 24, or 31 payload bits).
#[inline]
pub(super) fn read_escape_uint(reader: &mut BitReader<'_>) -> u32 {
    let width = if !reader.take_flag() {
        8
    } else if !reader.take_flag() {
        16
    } else if !reader.take_flag() {
        24
    } else {
        31
    };
    reader.take_bits(width)
}

#[inline]
pub(super) fn floor_log2(val: usize) -> u32 {
    val.max(1).ilog2()
}
