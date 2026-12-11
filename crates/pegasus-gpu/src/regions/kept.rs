//! Ranges that are added once and stay for the run, read without locks.
//!
//! The title makes its heaps (one write-combined, a few coherent) once and
//! keeps them until it ends, so a list of them only ever grows. The ranges
//! sit in blocks of [`PER_BLOCK`] slots; the first block lives in the list
//! itself, next to the count, so a lookup over the handful the title has
//! reads two cache lines and follows no pointer. A slot is written before
//! the count that covers it is raised with `Release`; readers load the count
//! with `Acquire` and read only the slots below it. More blocks, which the
//! title never needs, are chained behind the first and published the same
//! way. Additions take a mutex among themselves; blocks are freed only when
//! the list itself is dropped.

use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicPtr, AtomicUsize};

/// Ranges per block.
const PER_BLOCK: usize = 8;

struct Block {
    /// `[from, to)` per slot.
    starts: [AtomicUsize; PER_BLOCK],
    ends: [AtomicUsize; PER_BLOCK],
    /// The block after this one, once there is one.
    later: AtomicPtr<Block>,
}

impl Block {
    const fn new() -> Self {
        Self {
            starts: [const { AtomicUsize::new(0) }; PER_BLOCK],
            ends: [const { AtomicUsize::new(0) }; PER_BLOCK],
            later: AtomicPtr::new(ptr::null_mut()),
        }
    }
}

#[repr(C, align(64))]
pub(super) struct KeptRanges {
    /// Ranges published.
    published: AtomicUsize,
    first: Block,
    adding: Mutex<()>,
}

impl KeptRanges {
    pub(super) const fn new() -> Self {
        Self {
            published: AtomicUsize::new(0),
            first: Block::new(),
            adding: Mutex::new(()),
        }
    }

    /// Whether `hit` holds for any published range, scanned in the order
    /// added.
    #[inline]
    fn any(&self, mut hit: impl FnMut(usize, usize) -> bool) -> bool {
        let mut left = self.published.load(Acquire);
        let mut block = &self.first;
        loop {
            let here = left.min(PER_BLOCK);
            for slot in 0..here {
                if hit(
                    block.starts[slot].load(Relaxed),
                    block.ends[slot].load(Relaxed),
                ) {
                    return true;
                }
            }
            left -= here;
            if left == 0 {
                return false;
            }
            // SAFETY: a count past this block was published after the
            // pointer to the next one, and blocks live as long as the list.
            match unsafe { block.later.load(Acquire).as_ref() } {
                Some(next) => block = next,
                None => return false,
            }
        }
    }

    /// Adds `[base, base + len)` unless one range in the list already holds
    /// all of it. True if it was added.
    pub(super) fn add(&self, base: usize, len: usize) -> bool {
        let to = base.saturating_add(len);
        let _alone = self.adding.lock().unwrap_or_else(|e| e.into_inner());
        if self.any(|from, upto| from <= base && to <= upto) {
            return false;
        }
        let index = self.published.load(Relaxed);
        let mut block = &self.first;
        for _ in 0..index / PER_BLOCK {
            let mut next = block.later.load(Acquire);
            if next == ptr::null_mut() {
                next = Box::into_raw(Box::new(Block::new()));
                block.later.store(next, Release);
            }
            // SAFETY: made just now or earlier, freed only on drop.
            block = unsafe { &*next };
        }
        let slot = index % PER_BLOCK;
        block.starts[slot].store(base, Relaxed);
        block.ends[slot].store(to, Relaxed);
        self.published.store(index + 1, Release);
        true
    }

    /// How many ranges were added.
    #[cfg(test)]
    pub(super) fn ranges_added(&self) -> usize {
        self.published.load(Acquire)
    }

    /// Whether one range holds all of `[addr, addr + size)`; a `size` of 0
    /// asks about the byte at `addr`.
    #[inline]
    pub(super) fn holds(&self, addr: usize, size: usize) -> bool {
        let last = addr.saturating_add(size.max(1));
        self.any(|from, to| from <= addr && last <= to)
    }

    /// Whether any range shares a byte with `[addr, addr + size)`; a `size`
    /// of 0 asks about the byte at `addr`.
    #[inline]
    pub(super) fn meets(&self, addr: usize, size: usize) -> bool {
        let last = addr.saturating_add(size.max(1));
        self.any(|from, to| from < last && addr < to)
    }

    /// The pieces of `[lo, hi)` inside ranges of the list, in address order.
    #[cfg(feature = "diagnostics")]
    pub(super) fn clip(&self, lo: usize, hi: usize) -> Vec<(usize, usize)> {
        let mut clipped = Vec::new();
        if hi > lo {
            self.any(|from, to| {
                if from < hi && lo < to {
                    clipped.push((from.max(lo), to.min(hi)));
                }
                false
            });
        }
        clipped.sort_unstable();
        clipped
    }
}

impl Drop for KeptRanges {
    fn drop(&mut self) {
        let mut next = *self.first.later.get_mut();
        while !next.is_null() {
            // SAFETY: every later block was made by `Box::into_raw` in `add`,
            // and `&mut self` means no reader is scanning.
            let mut block = unsafe { Box::from_raw(next) };
            next = *block.later.get_mut();
        }
    }
}
