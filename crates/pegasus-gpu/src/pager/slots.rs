//! Small pages: 64 KiB pages cut into sixteen 4 KiB slots, a bitmap of which are taken, and
//! an index that finds the lowest page of a class with a free run long enough.

use std::collections::{BTreeMap, BTreeSet};

/// A slot of a small page.
pub(super) const SLOT: usize = 4 << 10;
/// Slots in a small page.
pub(super) const PER_PAGE: u32 = 16;

/// The bitmap of `count` slots from slot 0 (`count` from 0 to 16).
pub(super) fn run_bits(count: u32) -> u16 {
    ((1u32 << count) - 1) as u16
}

/// The slots a small chunk of `bytes` takes: its 4 KiB pages, at least one (so that a chunk of
/// no bytes still has an address of its own) and at most sixteen.
pub(super) fn slots_for(bytes: u64) -> u32 {
    let pages = bytes.wrapping_add(SLOT as u64 - 1) / SLOT as u64;
    pages.clamp(1, u64::from(PER_PAGE)) as u32
}

/// The longest run of free slots in `taken`, as (first slot, length); the first such run when
/// several are as long, `(0, 0)` when every slot is taken.
pub(super) fn longest_free(taken: u16) -> (u32, u32) {
    let mut free = u32::from(!taken);
    let mut longest = (0, 0);
    let mut seen = 0;
    while free != 0 {
        let skip = free.trailing_zeros();
        free >>= skip;
        let length = free.trailing_ones();
        free >>= length;
        let start = seen + skip;
        if length > longest.1 {
            longest = (start, length);
        }
        seen = start + length;
    }
    longest
}

/// The first slot from which `count` slots are all free in `taken`.
pub(super) fn first_fit(taken: u16, count: u32) -> Option<u32> {
    let free = u32::from(!taken);
    // A bit stays set at slot `s` while slots `s..s + k` are all free; bits from 16 up are 0 in
    // `free`, so no run reaches past the page.
    let mut starts = (1u32 << (PER_PAGE + 1)) - 1;
    for k in 0..count {
        starts &= free >> k;
    }
    (starts != 0).then(|| starts.trailing_zeros())
}

/// One small page: which class it serves and which slots are taken.
#[derive(Clone, Copy, Debug)]
pub(super) struct SmallPage {
    pub(super) gpu: bool,
    pub(super) taken: u16,
}

impl SmallPage {
    /// The longest free run, 0 for a full page.
    fn room(self) -> usize {
        longest_free(self.taken).1 as usize
    }
}

/// The small pages by arena page, and for each class (CPU 0, GPU 1) and each length of longest
/// free run (1 to 16) the pages that have it.
pub(super) struct SmallPages {
    pages: BTreeMap<u32, SmallPage>,
    by_room: [[BTreeSet<u32>; PER_PAGE as usize + 1]; 2],
}

impl SmallPages {
    pub(super) fn new() -> SmallPages {
        SmallPages {
            pages: BTreeMap::new(),
            by_room: std::array::from_fn(|_| std::array::from_fn(|_| BTreeSet::new())),
        }
    }

    pub(super) fn get(&self, page: u32) -> Option<SmallPage> {
        self.pages.get(&page).copied()
    }

    fn file(&mut self, page: u32, small: SmallPage, present: bool) {
        let room = small.room();
        if room == 0 {
            return;
        }
        let list = &mut self.by_room[usize::from(small.gpu)][room];
        if present {
            list.insert(page);
        } else {
            list.remove(&page);
        }
    }

    /// Records `small` as page `page`, in place of what was recorded there.
    pub(super) fn put(&mut self, page: u32, small: SmallPage) {
        if let Some(before) = self.pages.insert(page, small) {
            self.file(page, before, false);
        }
        self.file(page, small, true);
    }

    /// Forgets page `page`, which is recorded.
    pub(super) fn forget(&mut self, page: u32) {
        if let Some(before) = self.pages.remove(&page) {
            self.file(page, before, false);
        }
    }

    /// The lowest page of the class that has `count` free slots in a row.
    pub(super) fn with_room(&self, count: u32, gpu: bool) -> Option<u32> {
        let lists = &self.by_room[usize::from(gpu)];
        lists[count as usize..]
            .iter()
            .filter_map(|list| list.first().copied())
            .min()
    }
}
