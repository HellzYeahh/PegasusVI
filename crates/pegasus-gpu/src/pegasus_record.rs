//! Clean-room PegasusVI Command-List Recording & Descriptor Fast-Path Helpers.
//!
//! Pure, zero-allocation, multi-hardware-portable primitives engineered to cut
//! hot CPU overhead across all 8 parallel RAGE recording workers (`draw::State`
//! `lay_out_stage` `9.3–9.8%` global self CPU, `bind` `20.0–20.7%` inclusive).
//!
//! All SIMD paths probe CPU features dynamically or compile to portable
//! word-level operations so x86-64 CPUs without AVX-512 (or AVX2) run with
//! zero illegal instructions and identical bit-exact results.

/// Single-entry direct-mapped cache for `(heap_key, chunk) -> view_slot`,
/// eliminating per-stage `HashMap` lookups in `draw::State::lay_out_stage` and
/// `draw::State::place` (over 20,000 hits/frame across 8 workers).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct LastListViewCache {
    valid: bool,
    heap: usize,
    piece: usize,
    slot: u32,
}

impl LastListViewCache {
    #[inline(always)]
    pub(crate) fn get(&self, heap_key: usize, chunk: usize) -> Option<u32> {
        if self.valid && self.heap == heap_key && self.piece == chunk {
            Some(self.slot)
        } else {
            None
        }
    }

    #[inline(always)]
    pub(crate) fn set(&mut self, heap_key: usize, chunk: usize, view: u32) {
        *self = Self {
            valid: true,
            heap: heap_key,
            piece: chunk,
            slot: view,
        };
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.valid = false;
    }
}

/// Branchless 32-byte console descriptor record equality (`[u32; 8]`).
///
/// Reduces 8 separate 32-bit comparisons into 4 64-bit XOR-OR reductions
/// (auto-vectorizing cleanly to 256-bit `vpcmpeqq`/`vptest` on AVX2/Zen 4 and
/// 4× GPR `xor`/`or` on baseline x86-64).
#[inline(always)]
pub(crate) fn eq_record32(a: &[u32; 8], b: &[u32; 8]) -> bool {
    let a0 = u64::from(a[0]) | (u64::from(a[1]) << 32);
    let b0 = u64::from(b[0]) | (u64::from(b[1]) << 32);
    let a1 = u64::from(a[2]) | (u64::from(a[3]) << 32);
    let b1 = u64::from(b[2]) | (u64::from(b[3]) << 32);
    let a2 = u64::from(a[4]) | (u64::from(a[5]) << 32);
    let b2 = u64::from(b[4]) | (u64::from(b[5]) << 32);
    let a3 = u64::from(a[6]) | (u64::from(a[7]) << 32);
    let b3 = u64::from(b[6]) | (u64::from(b[7]) << 32);
    ((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) == 0
}

/// Computes the aligned bump offset and next cursor inside a scratch chunk of
/// `chunk_size` bytes when allocating `raw_len` bytes with power-of-two
/// alignment `align` (`16` for `SLOT_TABLES` raw SRVs, `256` for CBVs).
///
/// Returns `Some((aligned_offset, new_used))` if the allocation fits in the
/// chunk, or `None` if the caller must advance to the next chunk.
#[inline(always)]
pub(crate) fn bump_aligned(
    used: u64,
    chunk_size: u64,
    raw_len: u64,
    align: u64,
) -> Option<(u64, u64)> {
    debug_assert!(align.is_power_of_two() && align >= 4);
    let mask = align - 1;
    let at = (used.checked_add(mask)?) & !mask;
    let size = (raw_len.max(1).checked_add(mask)?) & !mask;
    let stop = at.checked_add(size)?;
    (stop <= chunk_size).then_some((at, stop))
}

/// Bit-mixed stripe index for `HostHeap::made_locks` (`512` cache-line-padded
/// stripes), spreading sequential and strided descriptor heap copies evenly
/// across stripes to eliminate `copy_simple` / `make_from` lock contention.
#[inline(always)]
pub(crate) fn made_stripe_index(index: u32, stripe_count: usize) -> usize {
    debug_assert!(stripe_count.is_power_of_two());
    let x = index as usize;
    (x ^ (x >> 9) ^ (x >> 18)) & (stripe_count - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_list_view_cache_hits_misses_and_clears() {
        let mut cache = LastListViewCache::default();
        assert_eq!(cache.get(0x1000, 0x2000), None);
        cache.set(0x1000, 0x2000, 42);
        assert_eq!(cache.get(0x1000, 0x2000), Some(42));
        assert_eq!(cache.get(0x1000, 0x3000), None);
        assert_eq!(cache.get(0x1001, 0x2000), None);
        cache.clear();
        assert_eq!(cache.get(0x1000, 0x2000), None);
    }

    #[test]
    fn eq_record32_detects_single_bit_differences_at_every_word() {
        let base = [
            0x1122_3344,
            0x5566_7788,
            0x99AA_BBCC,
            0xDDEE_FF00,
            1,
            2,
            3,
            4,
        ];
        assert!(eq_record32(&base, &base));
        for word in 0..8 {
            for bit in [0u32, 15, 31] {
                let mut diff = base;
                diff[word] ^= 1u32 << bit;
                assert!(
                    !eq_record32(&base, &diff),
                    "missed diff at word {word} bit {bit}"
                );
            }
        }
    }

    #[test]
    fn bump_aligned_packs_raw_16b_and_cbv_256b_without_overlap() {
        // Pack 4 small 32B table lists at 16B alignment -> 128B total (vs 1024B at 256B alignment!).
        let mut cursor: u64 = 0;
        for list in 0..4u64 {
            let (at, next) = bump_aligned(cursor, 4096, 32, 16).unwrap();
            assert_eq!(at, list * 32);
            assert_eq!(at % 16, 0);
            cursor = next;
        }
        assert_eq!(cursor, 128);
        // Next CBV requires 256B alignment -> advances cleanly from 128 to 256.
        let (cbv_at, next) = bump_aligned(cursor, 4096, 64, 256).unwrap();
        assert_eq!(cbv_at, 256);
        assert_eq!(next, 512);
        // Overflow returns None.
        assert_eq!(bump_aligned(4000, 4096, 256, 256), None);
    }

    #[test]
    fn made_stripe_index_stays_in_bounds_and_distributes() {
        let mut seen = [false; 512];
        for i in 0..512u32 {
            let s = made_stripe_index(i, 512);
            assert!(s < 512);
            seen[s] = true;
        }
        assert!(
            seen.iter().all(|&b| b),
            "bijective across first 512 indices"
        );
    }
}
