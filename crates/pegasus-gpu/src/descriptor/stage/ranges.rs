//! An index of address ranges by id, answering which ranges a change meets.
//!
//! Ranges are filed by size class (the bit length of their length): a range
//! of class `c` is shorter than `2^c` bytes, so a change can only meet ranges
//! of that class that start less than `2^c` bytes before it. Each class also
//! counts how many of its ranges touch each aligned `2^c`-byte block; a short
//! change that touches no occupied block of a class skips that class without
//! a search. Most changes meet nothing, so this skip is what keeps them cheap.

use std::collections::{BTreeSet, HashMap};
use std::hash::{BuildHasherDefault, Hash};

use super::hash::WordHasher;

type Fast<K, V> = HashMap<K, V, BuildHasherDefault<WordHasher>>;

/// A change spanning more blocks of a class than this searches the class
/// directly instead of asking block by block.
const BLOCK_PROBES: u64 = 4;

/// What is filed for one id.
struct Filed<T> {
    value: T,
    start: u64,
    end: u64,
}

pub(super) struct RangeIndex<K, T> {
    by_id: Fast<K, Filed<T>>,
    /// Per size class, (start, id) in address order. `K::default()` must be
    /// its least value, for range bounds.
    starts: Vec<BTreeSet<(u64, K)>>,
    /// (class, block) -> number of that class's ranges touching the block.
    occupied: Fast<(usize, u64), u32>,
}

impl<K, T> Default for RangeIndex<K, T> {
    fn default() -> Self {
        RangeIndex {
            by_id: Fast::default(),
            starts: Vec::new(),
            occupied: Fast::default(),
        }
    }
}

/// Size class of `[start, end)`; an empty range counts as one byte.
fn class_of(start: u64, end: u64) -> usize {
    let len = end.saturating_sub(start).max(1);
    (u64::BITS - len.leading_zeros()) as usize
}

/// First and last block of `class` that `[start, end)` touches.
fn block_span(class: usize, start: u64, end: u64) -> (u64, u64) {
    let last_byte = end.saturating_sub(1).max(start);
    (block_of(start, class), block_of(last_byte, class))
}

/// The block of size class `class` that address `at` lies in (0 past the
/// widest class).
fn block_of(at: u64, class: usize) -> u64 {
    at.checked_shr(class as u32).unwrap_or(0)
}

impl<K: Copy + Ord + Hash + Default, T> RangeIndex<K, T> {
    /// Files `value` for `id` over `[start, end)`, returning what `id` had.
    pub(super) fn insert(&mut self, id: K, value: T, start: u64, end: u64) -> Option<T> {
        let previous = self.remove(id);
        let class = class_of(start, end);
        if class >= self.starts.len() {
            self.starts.resize_with(class + 1, BTreeSet::new);
        }
        self.starts[class].insert((start, id));
        let (first, last) = block_span(class, start, end);
        for block in first..=last {
            *self.occupied.entry((class, block)).or_insert(0) += 1;
        }
        self.by_id.insert(id, Filed { value, start, end });
        previous
    }

    /// Unfiles `id`, returning its value if it was filed.
    pub(super) fn remove(&mut self, id: K) -> Option<T> {
        let Filed { value, start, end } = self.by_id.remove(&id)?;
        let class = class_of(start, end);
        self.starts[class].remove(&(start, id));
        let (first, last) = block_span(class, start, end);
        for block in first..=last {
            let key = (class, block);
            if let Some(count) = self.occupied.get_mut(&key) {
                *count -= 1;
                if *count == 0 {
                    self.occupied.remove(&key);
                }
            }
        }
        Some(value)
    }

    /// Calls `visit` for each id whose range meets `[start, end)`. Returns
    /// how many filed starts were looked at and how many classes searched.
    pub(super) fn meeting(&self, start: u64, end: u64, mut visit: impl FnMut(K, &T)) -> (u64, u64) {
        let mut starts_looked = 0;
        let mut classes_searched = 0;
        for (class, starts) in self
            .starts
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.is_empty())
        {
            // A range that meets the change shares a byte with it, hence a
            // block of its class.
            let (first, last) = block_span(class, start, end);
            let few = last - first < BLOCK_PROBES;
            if few && !(first..=last).any(|block| self.occupied.contains_key(&(class, block))) {
                continue;
            }
            classes_searched += 1;
            let reach = match 1u64.checked_shl(class as u32) {
                Some(size) => size - 1,
                None => u64::MAX,
            };
            let from = (start.saturating_sub(reach), K::default());
            let to = (end, K::default());
            for &(_, id) in starts.range(from..to) {
                starts_looked += 1;
                match self.by_id.get(&id) {
                    Some(filed) if start < filed.end => visit(id, &filed.value),
                    _ => {}
                }
            }
        }
        (starts_looked, classes_searched)
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn filed(&self) -> usize {
        let Self { by_id, .. } = self;
        by_id.len()
    }
}
