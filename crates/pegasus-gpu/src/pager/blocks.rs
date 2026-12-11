//! Free blocks of arena pages, by size: a buddy system. A block of order `k` is `2^k` pages and
//! starts at a page that is a multiple of `2^k`; two free buddies of one order join into one
//! block of the next.

use std::collections::BTreeSet;

/// A page's bytes, as the block arithmetic counts them.
const PAGE_BYTES: u64 = super::PAGE as u64;

/// The largest order: blocks of up to `2^20` pages (64 GiB).
pub(super) const TOP_ORDER: usize = 20;

/// The free blocks, a sorted set of first pages per order.
pub(super) struct FreeBlocks {
    pub(super) by_order: Vec<BTreeSet<u32>>,
}

impl FreeBlocks {
    /// All of `pages` pages free, cut from the start into the largest aligned blocks that fit.
    pub(super) fn whole(pages: u32) -> FreeBlocks {
        let mut by_order: Vec<BTreeSet<u32>> = (0..=TOP_ORDER).map(|_| BTreeSet::new()).collect();
        let mut start = 0u32;
        while start < pages {
            let left = pages - start;
            let aligned = start.trailing_zeros() as usize;
            let fits = left.ilog2() as usize;
            let order = aligned.min(fits).min(TOP_ORDER);
            by_order[order].insert(start);
            start += 1 << order;
        }
        FreeBlocks { by_order }
    }

    /// Takes a free block of `order`: the lowest-addressed free block of that order or larger,
    /// split down to size with the upper halves left free. `None` when none is free.
    pub(super) fn take(&mut self, order: usize) -> Option<u32> {
        let mut lowest: Option<(u32, usize)> = None;
        for size in order..=TOP_ORDER {
            if let Some(&start) = self.by_order[size].first()
                && lowest.is_none_or(|(best, _)| start < best)
            {
                lowest = Some((start, size));
            }
        }
        let (start, size) = lowest?;
        self.by_order[size].remove(&start);
        for half in (order..size).rev() {
            self.by_order[half].insert(start + (1 << half));
        }
        Some(start)
    }

    /// Frees the block of `order` at `start`, joined with its free buddies as far as they go.
    pub(super) fn give(&mut self, start: u32, order: usize) {
        let mut merged = (start, order);
        while merged.1 < TOP_ORDER {
            let (at, size) = merged;
            if !self.by_order[size].remove(&(at ^ (1 << size))) {
                break;
            }
            merged = (at & !(1 << size), size + 1);
        }
        self.by_order[merged.1].insert(merged.0);
    }
}

/// The order of the block that holds `bytes`: the power of two of pages that is not less.
pub(super) fn order_for(bytes: u64) -> usize {
    let whole = bytes.div_ceil(PAGE_BYTES).max(1);
    (u64::BITS - (whole - 1).leading_zeros()) as usize
}

/// `bytes` rounded up to whole pages (wrapping past the top, as the title's arithmetic does).
pub(super) fn round64k(bytes: u64) -> u64 {
    bytes.wrapping_add(PAGE_BYTES - 1) & !(PAGE_BYTES - 1)
}
