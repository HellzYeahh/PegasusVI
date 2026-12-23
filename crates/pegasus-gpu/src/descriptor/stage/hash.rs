//! A small multiplicative hasher for keys that are already well spread
//! (pointers, addresses, packed record words). Also backs `crate::host`'s
//! `FastHash` maps, so its output fixes their iteration order and must not
//! change.

use std::hash::Hasher;

/// Golden-ratio multiplier used to mix each word.
const MIX: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Default)]
pub(crate) struct WordHasher(u64);

impl WordHasher {
    /// Hash of a single word, as a fresh hasher would finish it.
    #[inline(always)]
    pub(super) fn one(word: u64) -> u64 {
        let mut hasher = WordHasher::default();
        hasher.write_u64(word);
        hasher.finish()
    }
}

impl Hasher for WordHasher {
    #[inline(always)]
    fn write_u64(&mut self, word: u64) {
        let folded = word ^ (word >> 32);
        let spread = (self.0 ^ folded).wrapping_mul(MIX);
        self.0 = spread ^ (spread >> 29);
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&byte| self.write_u64(byte.into()));
    }

    #[inline(always)]
    fn write_u8(&mut self, byte: u8) {
        self.write_u64(byte.into());
    }

    #[inline(always)]
    fn write_u32(&mut self, word: u32) {
        self.write_u64(word.into());
    }

    #[inline(always)]
    fn write_usize(&mut self, word: usize) {
        self.write_u64(word as u64);
    }

    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
}

/// A `HashMap` keyed by a `u64` and hashed with [`WordHasher`].
pub(super) type WordMap<T> =
    std::collections::HashMap<u64, T, std::hash::BuildHasherDefault<WordHasher>>;
