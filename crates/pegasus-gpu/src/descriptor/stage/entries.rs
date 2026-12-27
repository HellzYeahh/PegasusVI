//! Entry tables: one slot-answer word per table entry (`super::super::Views`)
//! and per placed entry, plus the naming of placed entries for records of
//! views of placed memory whose end is announced.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64};
use std::sync::{Arc, Mutex, OnceLock};

use super::bind::Kept;
use super::changes::slot_moved;
use super::hash::WordMap;
use super::lock;
use super::ranges::RangeIndex;
use super::report::{Tally, tally};

/// Entries per page, and pages per table: pages are made at first use.
pub(super) const PAGE_LEN: usize = 1 << 12;
const PAGE_COUNT: usize = 1 << 10;

/// Flag in the high half of an entry key: the view shows a texture.
const TEXTURE_FLAG: u32 = 1 << 31;

/// A packed entry key: generation and flags in the high half, heap index of
/// the staged slot in the low half; 0 when the entry answers nothing.
#[inline(always)]
pub(super) fn pack_key(generation: u32, texture: bool, index: u32) -> u64 {
    let flags = if texture { TEXTURE_FLAG } else { 0 };
    (u64::from(generation | flags) << 32) | u64::from(index)
}

/// Heap index a non-zero key names.
#[inline(always)]
pub(super) fn key_index(key: u64) -> u32 {
    key as u32
}

/// Whether a key names a texture view.
#[inline(always)]
pub(super) fn key_texture(key: u64) -> bool {
    (key >> 32) as u32 & TEXTURE_FLAG != 0
}

/// Whether `key` answers for records of `generation`.
#[inline(always)]
pub(super) fn answers(key: u64, generation: u32) -> bool {
    key != 0 && (key >> 32) as u32 & !TEXTURE_FLAG == generation
}

#[derive(Default)]
#[repr(align(64))]
pub(super) struct Entry {
    /// What the entry answers ([`pack_key`]).
    pub(super) key: AtomicU64,
    /// Lock-free mirror of `kept` for binds: stored before the key naming
    /// its slot, cleared or replaced before the view is retired.
    pub(super) view: AtomicPtr<Kept>,
    /// Frame of the last use plus one, written at most once a frame; 0 when
    /// the entry holds no view.
    pub(super) used: AtomicU64,
    /// Placed entries only: the generation handed out (0 never), moved on
    /// when the entry ends ([`left`]).
    pub(super) generation: AtomicU32,
    /// The kept view; made and let go only with this lock held.
    pub(super) kept: Mutex<Option<Arc<Kept>>>,
}

const _: () = assert!(std::mem::size_of::<Entry>() == 64);

pub(super) struct EntryPage {
    /// Count of entries on this page currently holding `Some(Arc<Kept>)`,
    /// allowing idle sweeps to skip completely empty 4096-entry pages in O(1).
    pub(super) live: AtomicU32,
    entries: [Entry; PAGE_LEN],
}

impl EntryPage {
    #[inline(always)]
    pub(super) fn entries(&self) -> &[Entry] {
        &self.entries
    }
}

pub(super) struct EntryPages(pub(super) [OnceLock<Box<EntryPage>>; PAGE_COUNT]);

impl EntryPages {
    const fn new() -> Self {
        EntryPages([const { OnceLock::new() }; PAGE_COUNT])
    }

    /// Entry `i`, making its page if needed; `None` past the table.
    #[inline]
    pub(super) fn entry(&self, i: u32) -> Option<&Entry> {
        let i = i as usize;
        let page = self.0.get(i / PAGE_LEN)?;
        let page = page.get_or_init(|| {
            let boxed: Box<[Entry]> = std::iter::repeat_with(Entry::default)
                .take(PAGE_LEN)
                .collect();
            let entries: Box<[Entry; PAGE_LEN]> = boxed
                .try_into()
                .ok()
                .expect("EntryPages page length matches PAGE_LEN");
            Box::new(EntryPage {
                live: AtomicU32::new(0),
                entries: *entries,
            })
        });
        Some(&page.entries[i & (PAGE_LEN - 1)])
    }

    /// Entry `i` if its page exists.
    #[inline(always)]
    pub(super) fn made(&self, i: u32) -> Option<&Entry> {
        let i = i as usize;
        let page = self.0.get(i / PAGE_LEN)?.get()?;
        Some(&page.entries[i & (PAGE_LEN - 1)])
    }

    /// The page containing entry `i`, if allocated.
    #[inline(always)]
    pub(super) fn page_of(&self, i: u32) -> Option<&EntryPage> {
        self.0.get(i as usize / PAGE_LEN)?.get().map(|p| &**p)
    }

    /// Marks one entry on `i`'s page as holding a live kept view.
    #[inline(always)]
    pub(super) fn inc_live(&self, i: u32) {
        if let Some(page) = self.page_of(i) {
            page.live.fetch_add(1, Relaxed);
        }
    }

    /// Marks one entry on `i`'s page as no longer holding a kept view.
    #[inline(always)]
    pub(super) fn dec_live(&self, i: u32) {
        if let Some(page) = self.page_of(i) {
            page.live.fetch_sub(1, Relaxed);
        }
    }

    /// Every made page with its first entry number.
    #[cfg(feature = "diagnostics")]
    pub(super) fn pages(&self) -> impl Iterator<Item = (usize, &[Entry])> {
        self.0
            .iter()
            .enumerate()
            .filter_map(|(n, page)| page.get().map(|p| (n * PAGE_LEN, &p.entries[..])))
    }

    /// Every made page struct with its first entry number.
    pub(super) fn live_pages(&self) -> impl Iterator<Item = (usize, &EntryPage)> {
        self.0
            .iter()
            .enumerate()
            .filter_map(|(n, page)| page.get().map(|p| (n * PAGE_LEN, &**p)))
    }
}

/// Kept views of table entries, by entry number.
pub(super) static TABLE: EntryPages = EntryPages::new();
/// Kept views of placed entries, by the number the record carries.
pub(super) static PLACED_TABLE: EntryPages = EntryPages::new();

/// Range indexes of the two tables' kept views that have a range: entry
/// number to the generation the view answers.
pub(super) static RANGED: Mutex<Option<RangeIndex<u32, u32>>> = Mutex::new(None);
pub(super) static RANGED_ENTRIES: Mutex<Option<RangeIndex<u32, u32>>> = Mutex::new(None);

/// Which records hold which placed entries.
#[derive(Default)]
pub(super) struct Naming {
    /// Record key -> (entry number, generation handed out).
    pub(super) by_record: WordMap<(u32, u32)>,
    /// Address viewed (a mip handle's value for a view of one) -> entries
    /// handed out there with their record keys.
    by_place: BTreeMap<u64, Vec<(u32, u64)>>,
    /// Numbers given back, reused first.
    spare: Vec<u32>,
    /// Numbers below this were handed out at least once.
    fresh: u32,
}

pub(super) static NAMING: Mutex<Option<Naming>> = Mutex::new(None);

/// The placed entry for record key `record` of a view of what lies at
/// `place`, handed out now if the record has none: (number, generation).
/// Called when the title writes the view; `None` once the table is full.
pub(super) fn named(record: u64, place: u64) -> Option<(u32, u32)> {
    let mut naming = lock(&NAMING);
    let naming = naming.get_or_insert_with(Naming::default);
    if let Some(&given) = naming.by_record.get(&record) {
        tally(Tally::EntriesAskedAgain);
        return Some(given);
    }
    let number = match naming.spare.pop() {
        Some(number) => number,
        None => {
            PLACED_TABLE.entry(naming.fresh)?;
            naming.fresh += 1;
            naming.fresh - 1
        }
    };
    let entry = PLACED_TABLE.entry(number)?;
    // Generations move only under this lock (here and in `left`); the first
    // handed out is 1.
    let generation = entry.generation.load(Acquire).max(1);
    entry.generation.store(generation, Release);
    naming.by_record.insert(record, (number, generation));
    naming
        .by_place
        .entry(place)
        .or_default()
        .push((number, record));
    tally(Tally::EntriesGiven);
    Some((number, generation))
}

/// What lay in `[start, end)` is gone (`crate::texevents`: registry entries
/// removed or a mip handle released; `crate::pieces`: a piece released). The
/// placed entries handed out for views starting there end; their numbers
/// come back at a later generation, so a record still carrying one sees it
/// ended and is looked up by its words. Takes no lock a making holds: the
/// view an ended entry still holds goes at the next sweep or when the entry
/// makes its next view.
pub(crate) fn entries_left(start: u64, end: u64) {
    let mut naming = lock(&NAMING);
    let Some(naming) = naming.as_mut() else {
        return;
    };
    let ended_places: Vec<u64> = naming
        .by_place
        .range(start..end)
        .map(|(&place, _)| place)
        .collect();
    for ended_at in ended_places {
        let given = naming.by_place.remove(&ended_at).unwrap_or_default();
        for (number, record) in given {
            naming.by_record.remove(&record);
            if let Some(entry) = PLACED_TABLE.made(number) {
                // Generation first: a making that publishes after this
                // rechecks it and withdraws what it published.
                let generation = entry.generation.load(Acquire);
                let next = if generation >= super::super::GENERATIONS {
                    1
                } else {
                    generation + 1
                };
                entry.generation.store(next, Release);
                if entry.key.swap(0, AcqRel) != 0 {
                    slot_moved();
                    super::sweep::note_ended_placed(number);
                }
            }
            naming.spare.push(number);
            tally(Tally::EntriesEnded);
        }
    }
}
