//! A sequence lock over a fixed row of words.
//!
//! Writers are serialized by the caller (each user holds a lock of its own
//! while it writes). Readers take no lock and do no read-modify-write: they
//! load a stamp, look at the words, and keep what they saw only if the stamp
//! is even and unchanged afterwards. A reader that met a write gets `None`
//! and asks the locked table instead, so a write never blocks a reader.

use std::sync::atomic::{
    self, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

#[repr(align(64))]
pub(super) struct Seq<const N: usize> {
    /// Odd while a write is under way; bumped twice per write.
    stamp: AtomicU64,
    words: [AtomicUsize; N],
}

impl<const N: usize> Seq<N> {
    pub(super) const fn new() -> Self {
        Self {
            stamp: AtomicU64::new(0),
            words: [const { AtomicUsize::new(0) }; N],
        }
    }

    /// Rewrites the words through `fill`, which stores with `Relaxed`. The
    /// caller makes sure no two writes overlap.
    pub(super) fn write(&self, fill: impl FnOnce(&[AtomicUsize; N])) {
        let opened = self.stamp.load(Relaxed).wrapping_add(1);
        debug_assert!(opened % 2 == 1, "two writers of one sequence lock at once");
        self.stamp.store(opened, Relaxed);
        // Keeps the stores of `fill` after the odd stamp (Boehm 2012, the
        // fence form of the sequence lock).
        atomic::fence(Release);
        fill(&self.words);
        self.stamp.store(opened.wrapping_add(1), Release);
    }

    /// What `look` makes of the words, or `None` if a write was under way
    /// or overlapped the look. `look` loads with `Relaxed` and must cope
    /// with torn values without panicking: they are thrown away.
    #[inline]
    pub(super) fn read<R>(&self, look: impl FnOnce(&[AtomicUsize; N]) -> R) -> Option<R> {
        let stamp = self.stamp.load(Acquire);
        if stamp % 2 == 1 {
            return None;
        }
        let seen = look(&self.words);
        // Keeps the loads of `look` before the stamp is checked again.
        atomic::fence(Acquire);
        (self.stamp.load(Relaxed) == stamp).then_some(seen)
    }
}
