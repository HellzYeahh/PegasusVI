//! Where the runtime maps the title's physical pages. In `pegasus_hle`'s
//! xmem every allocation of physical pages is a section, and every mapping
//! is a view of consecutive pages of one section. This module keeps those
//! views to answer two questions: is a range of title memory shown by views
//! right now ([`shown`]; that is what makes it readable in place), and at
//! which other addresses do the same bytes show ([`aliases_of_block`] and
//! [`aliases_of_range`], for the write guards).

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

/// One view: its length in bytes, and where it starts in which section.
#[derive(Clone, Copy)]
struct Mapping {
    bytes: usize,
    section: usize,
    offset: u64,
}

/// The size the write guards work in, and so the unit of the alias index.
const BLOCK: usize = 64 << 10;

/// A block of a section: the section's handle and the block's offset in it.
type SectionBlock = (usize, u64);

struct ViewMap {
    /// The views, by start address.
    by_address: BTreeMap<usize, Mapping>,
    /// For each block of section bytes that views show, every address
    /// (block start) it shows at. The title maps some physical pages at
    /// more than one address (Bink's video planes: once for the GPU and
    /// once 0x600000000 lower for its decoder), and the write guards must
    /// guard all of them.
    shown_at: BTreeMap<SectionBlock, BTreeSet<usize>>,
}

static MAP: Mutex<ViewMap> = Mutex::new(ViewMap {
    by_address: BTreeMap::new(),
    shown_at: BTreeMap::new(),
});

fn locked() -> MutexGuard<'static, ViewMap> {
    MAP.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

// Only MAP writers advance this sequence, under the mutex and *before*
// editing either index (also safe on unwind). Only a reader holding that
// same mutex can seed a span. Thus no reader can get a new stamp with old
// data, and a hit needs just one acquire to validate its private snapshot.
// At saturation permanently use the locked path instead of reusing a stamp.
static SEQUENCE: AtomicU64 = AtomicU64::new(1);

fn invalidate_spans() {
    let next = SEQUENCE.load(Ordering::Relaxed).saturating_add(1);
    SEQUENCE.store(next, Ordering::Release);
}

// No mapping, section handle or pointer escapes the lock. As in
// aliases_of_range, xmem removes overlapping views before placing new ones.
// Cache positive coverage only. The caller's Reading still pins the bytes.
const SLOTS: usize = 32;
thread_local! {
    static SPANS: [Cell<(u64, usize, usize)>; SLOTS] = const {
        [const { Cell::new((0, 0, 0)) }; SLOTS]
    };
}

impl ViewMap {
    /// The view that holds `address`, with its start.
    fn holding(&self, address: usize) -> Option<(usize, Mapping)> {
        let (&start, &mapping) = self.by_address.range(..=address).next_back()?;
        (address < start + mapping.bytes).then_some((start, mapping))
    }

    /// Records or forgets in [`ViewMap::shown_at`] each block of the view
    /// `mapping` at `start`. Views whose address or offset is not on a block
    /// are not indexed, and a part block at the end is not either.
    fn reindex(&mut self, start: usize, mapping: Mapping, record: bool) {
        if !start.is_multiple_of(BLOCK) || !mapping.offset.is_multiple_of(BLOCK as u64) {
            return;
        }
        for k in 0..mapping.bytes / BLOCK {
            let address = start + k * BLOCK;
            let bytes = (mapping.section, mapping.offset + (k * BLOCK) as u64);
            if record {
                self.shown_at.entry(bytes).or_default().insert(address);
                continue;
            }
            if let Some(addresses) = self.shown_at.get_mut(&bytes) {
                addresses.remove(&address);
                if addresses.is_empty() {
                    self.shown_at.remove(&bytes);
                }
            }
        }
    }

    /// `mapping` now shows at `start`, replacing whatever view started
    /// there.
    fn place(&mut self, start: usize, mapping: Mapping) {
        invalidate_spans();
        if let Some(replaced) = self.by_address.insert(start, mapping) {
            self.reindex(start, replaced, false);
        }
        self.reindex(start, mapping, true);
    }

    /// The addresses showing the bytes that the block at `block` shows,
    /// within the view `(start, mapping)` holding it.
    fn same_bytes(
        &self,
        block: usize,
        (start, mapping): (usize, Mapping),
    ) -> Option<&BTreeSet<usize>> {
        let offset = mapping.offset + (block - start) as u64;
        self.shown_at.get(&(mapping.section, offset))
    }
}

/// The other addresses (block starts) at which the bytes of the block at
/// `block_start` show, if a view holds that block.
pub(crate) fn aliases_of_block(block_start: usize) -> Vec<usize> {
    let map = locked();
    let Some(view) = map.holding(block_start) else {
        return Vec::new();
    };
    match map.same_bytes(block_start, view) {
        Some(addresses) => addresses
            .iter()
            .copied()
            .filter(|&a| a != block_start)
            .collect(),
        None => Vec::new(),
    }
}

/// For each block of `[at, at + len)`, from the block `at` lies in: hands
/// `visit` the other addresses showing its bytes, as [`aliases_of_block`]
/// gives them, when there are fewer than `limit` of them (otherwise
/// none). The views are looked at once for the whole range: a view's blocks
/// follow one another, so the view is looked up again only once a block
/// lies past it. `visit` runs with the map locked.
pub(crate) fn aliases_of_range(at: usize, len: usize, limit: usize, mut visit: impl FnMut(usize)) {
    let map = locked();
    let first_block = at / BLOCK;
    let past_last = at.saturating_add(len).div_ceil(BLOCK);
    let mut current: Option<(usize, Mapping)> = None;
    for block in (first_block..past_last).map(|k| k * BLOCK) {
        let still_inside =
            current.is_some_and(|(start, m)| start <= block && block < start + m.bytes);
        if !still_inside {
            current = map.holding(block);
        }
        let Some(addresses) = current.and_then(|view| map.same_bytes(block, view)) else {
            continue;
        };
        let others = addresses.len() - usize::from(addresses.contains(&block));
        if others >= limit {
            continue;
        }
        for &other in addresses {
            if other != block {
                visit(other);
            }
        }
    }
}

/// The runtime mapped `bytes` bytes from `start` as a view of `section`
/// starting at `offset` in it. Called after
/// [`crate::title_memory_remapped`] for the same range.
pub fn title_view_mapped(start: usize, bytes: usize, section: usize, offset: u64) {
    let mapping = Mapping {
        bytes,
        section,
        offset,
    };
    locked().place(start, mapping);
    // Writable from here on, so guarded blocks at other addresses of these
    // bytes count as written (`crate::watch`). Called with our lock let go,
    // since the guards take it after their own.
    crate::watch::views_mapped(start, bytes);
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// every view touching it is forgotten. The runtime reports again the ones
/// it maps anew.
pub(crate) fn views_gone(at: usize, len: usize) {
    let mut map = locked();
    if map.by_address.is_empty() {
        return;
    }
    let stop = at.saturating_add(len);
    let mut starts: Vec<usize> = Vec::new();
    if let Some((start, _)) = map.holding(at) {
        starts.push(start);
    }
    starts.extend(
        map.by_address
            .range(at.saturating_add(1)..stop)
            .map(|(&s, _)| s),
    );
    if !starts.is_empty() {
        invalidate_spans();
    }
    for start in starts {
        if let Some(mapping) = map.by_address.remove(&start) {
            map.reindex(start, mapping, false);
        }
    }
}

/// Whether, right now, views the runtime mapped show all `bytes` bytes
/// from `from` (at least one) with no gap (`crate::safecopy::read`: what makes a step's source
/// readable in place). It stays true only while the caller keeps the
/// mapping of the range from changing
/// (`crate::watch::title_memory_reading_now`).
pub(crate) fn shown(from: usize, bytes: usize) -> bool {
    let Some(stop) = from.checked_add(bytes.max(1)) else {
        return false;
    };
    let block = from / BLOCK;
    let slot = (block ^ (block >> 5)) % SLOTS;
    let (stamp, lo, hi) = SPANS.with(|spans| spans[slot].get());
    if lo <= from && stop <= hi && stamp == SEQUENCE.load(Ordering::Acquire) {
        return true;
    }
    // A miss or concurrent change goes straight to the authoritative map.
    let map = locked();
    let Some((start, mapping)) = map.holding(from) else {
        return false;
    };
    let mut covered = start + mapping.bytes;
    while covered < stop {
        match map.by_address.get(&covered) {
            Some(next) => covered += next.bytes,
            None => return false,
        }
    }
    let stamp = SEQUENCE.load(Ordering::Relaxed);
    if stamp != u64::MAX {
        SPANS.with(|spans| spans[slot].set((stamp, start, covered)));
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Does what [`title_view_mapped`] does, but leaves the write guards
    /// out of it.
    fn place_view(at: usize, len: usize, section: usize, offset: u64) {
        let mapping = Mapping {
            bytes: len,
            section,
            offset,
        };
        locked().place(at, mapping);
    }

    /// What [`aliases_of_range`] must give: each block's own answer.
    fn block_by_block(at: usize, len: usize, fewer_than: usize) -> Vec<usize> {
        let mut all = Vec::new();
        for k in at / BLOCK..(at + len).div_ceil(BLOCK) {
            let others = aliases_of_block(k * BLOCK);
            if others.len() < fewer_than {
                all.extend(others);
            }
        }
        all
    }

    fn whole_range(at: usize, len: usize, fewer_than: usize) -> Vec<usize> {
        let mut all = Vec::new();
        aliases_of_range(at, len, fewer_than, |a| all.push(a));
        all
    }

    #[test]
    fn whole_range_matches_block_by_block() {
        const SECTION: usize = 0x5ec7_1001;
        const BASE: usize = 0x7400_0000_0000;
        let (section, base) = (SECTION, BASE);
        let b = BLOCK;
        // Two views of 8 blocks, the second showing the first's last 4 and
        // then 4 blocks of its own; a third view at an address off the
        // blocks; and a gap between the views.
        place_view(base, 8 * b, section, 0);
        place_view(base + 16 * b, 8 * b, section, 4 * b as u64);
        place_view(base + 30 * b + 0x1000, 2 * b, section, 0);
        // One block shown at 5 other addresses: listed below 6, not below 5.
        for k in 0..5 {
            place_view(base + (40 + k) * b, b, section, 2 * b as u64);
        }
        // Ranges as (first block, bytes past it, blocks).
        let ranges = [(0, 0, 8), (16, 0, 8), (4, 0x10, 20), (0, 0, 46), (29, 0, 3)];
        for (first, extra, blocks) in ranges {
            let (start, bytes) = (base + first * b + extra, blocks * b);
            for limit in [5, 6, 64] {
                assert_eq!(
                    whole_range(start, bytes, limit),
                    block_by_block(start, bytes, limit),
                    "from {start:#x}, {bytes:#x} bytes, below {limit}"
                );
            }
        }
        // Blocks 0 to 3 of the second view show blocks 4 to 7 of the first.
        let expected: Vec<usize> = (4..8).map(|k| base + k * b).collect();
        assert_eq!(whole_range(base + 16 * b, 4 * b, 64), expected);
    }

    #[test]
    fn no_view_no_aliases() {
        assert!(whole_range(0x7500_0000_0000, 8 * BLOCK, 64).is_empty());
    }

    /// Pinned against the code before the rewrite: what views show, what is
    /// forgotten when memory is remapped, and a view mapped again at its
    /// address.
    #[test]
    fn pinned_shown_gone_and_remapped() {
        let section = 0x5ec7_1003;
        let base = 0x7700_0000_0000usize;
        let b = BLOCK;
        place_view(base, 4 * b, section, 0);
        place_view(base + 4 * b, 2 * b, section, 0x10_0000);
        assert!(shown(base, 6 * b));
        assert!(shown(base + b, 5 * b));
        assert!(shown(base, 0));
        assert!(!shown(base, 6 * b + 1));
        assert!(!shown(base - 1, 2));
        assert!(!shown(base + 6 * b, 1));
        place_view(base + 10 * b, 2 * b, section, 0);
        assert_eq!(aliases_of_block(base), vec![base + 10 * b]);
        assert_eq!(aliases_of_block(base + b), vec![base + 11 * b]);
        assert_eq!(aliases_of_block(base + 10 * b), vec![base]);
        assert_eq!(aliases_of_block(base + 2 * b), Vec::<usize>::new());
        // Gone: every view touching [3b, 5b), the second starting inside.
        views_gone(base + 3 * b, 2 * b);
        assert!(!shown(base, 1));
        assert!(!shown(base + 4 * b, 1));
        assert!(shown(base + 10 * b, 2 * b));
        assert_eq!(aliases_of_block(base + 10 * b), Vec::<usize>::new());
        // Mapped again at the same address: the old bytes are forgotten.
        place_view(base, 2 * b, section, 0);
        assert_eq!(aliases_of_block(base), vec![base + 10 * b]);
        place_view(base, 2 * b, section, 8 * b as u64);
        assert_eq!(aliases_of_block(base), Vec::<usize>::new());
        assert_eq!(aliases_of_block(base + 10 * b), Vec::<usize>::new());
        // A view at an unaligned offset shows its bytes but aliases nothing.
        place_view(base + 20 * b, b, section, 0x1000);
        place_view(base + 22 * b, b, section, 0x1000);
        assert!(shown(base + 20 * b, b));
        assert_eq!(aliases_of_block(base + 20 * b), Vec::<usize>::new());
        views_gone(base, 32 * b);
        assert!(!shown(base + 10 * b, 1));
    }

    #[test]
    fn cached_coverage_follows_other_threads_replacing_and_removing_views() {
        const BASE: usize = 0x7650_0000_0000;
        let phase = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for side in 0..2 {
                let phase = &phase;
                scope.spawn(move || {
                    let start = BASE + side * BLOCK;
                    for round in 0..512 {
                        match round % 3 {
                            0 => place_view(start, BLOCK, 0x5ec7_1010 + side, 0),
                            1 => place_view(start, BLOCK / 2, 0x5ec7_1010 + side, 0),
                            _ => views_gone(start, BLOCK),
                        }
                        phase.wait();
                        phase.wait();
                    }
                });
            }
            for _ in 0..2 {
                let phase = &phase;
                scope.spawn(move || {
                    let mut correct = true;
                    for round in 0..512 {
                        // During publication either result is possible for the
                        // inside, but never coverage past the second block.
                        correct &= !shown(BASE, 2 * BLOCK + 1);
                        phase.wait();
                        for _ in 0..2 {
                            correct &= shown(BASE, 2 * BLOCK) == (round % 3 == 0);
                            correct &= shown(BASE, 0) == (round % 3 != 2);
                            correct &= shown(BASE + BLOCK, BLOCK) == (round % 3 == 0);
                        }
                        phase.wait();
                    }
                    assert!(correct);
                });
            }
        });
        views_gone(BASE, 2 * BLOCK);
        assert!(!shown(usize::MAX, 1));
    }

    /// Not a check: how long the views of a frame reset take to look up,
    /// block by block and as whole ranges (`cargo test --release -p
    /// pegasus-gpu -- --ignored --nocapture titleviews`). Shaped like a game
    /// run: some 28,000 views, most of 5 to 33 or more blocks, most blocks
    /// shown at a few other addresses.
    #[test]
    #[ignore]
    fn time_frame_reset_lookups() {
        const VIEWS: usize = 28_000;
        const BLOCKS_EACH: usize = 24;
        const SHARING: usize = 4;
        let section = 0x5ec7_1002;
        let base = 0x7600_0000_0000usize;
        let starts: Vec<usize> = (0..VIEWS)
            .map(|k| base + k * (BLOCKS_EACH + 1) * BLOCK)
            .collect();
        for (k, &start) in starts.iter().enumerate() {
            // Each run of `SHARING` views shows the same bytes.
            let offset = (k / SHARING) * BLOCKS_EACH * BLOCK;
            place_view(start, BLOCKS_EACH * BLOCK, section, offset as u64);
        }
        let clock = std::time::Instant::now();
        let by_block: usize = starts
            .iter()
            .map(|&s| block_by_block(s, BLOCKS_EACH * BLOCK, 64).len())
            .sum();
        let block_time = clock.elapsed();
        let clock = std::time::Instant::now();
        let mut by_range = 0usize;
        for &s in &starts {
            aliases_of_range(s, BLOCKS_EACH * BLOCK, 64, |_| by_range += 1);
        }
        let range_time = clock.elapsed();
        assert_eq!(by_block, by_range);
        println!(
            "{VIEWS} views of {BLOCKS_EACH} blocks, every {SHARING} sharing bytes: block by block {block_time:?}, \
             whole ranges {range_time:?} ({by_block} aliases)"
        );
    }
}
