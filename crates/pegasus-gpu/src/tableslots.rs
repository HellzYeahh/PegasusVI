//! Diagnostics: what the view slots of a material's texture-index table
//! hold at the moment the title hands that table to the card, by what the
//! title's record of each slot names.
//!
//! A program that reads a texture's slot number from data samples whatever
//! that slot holds: neither the console code nor its translation checks the
//! slot (the resolve programs read the hit geometry's material table). The
//! title has one pool for texture, buffer and constant views, so a table
//! still naming a slot after its view was freed names, once the pool has
//! handed the slot out again, a view of any kind.
//!
//! The title hands a table to the card in two places: when a draw binds
//! it (`gbuf_material_bind_instances_q`), and in a ray-tracing hit record
//! (`sub_144EE0570`, at the record's +64). At either, each slot of the table is
//! counted by what its record names then ([`table`]). An entry whose slot
//! names no texture is reported the first time, then kept with the frames
//! it was seen in ([`line`]).

use std::collections::{HashMap, hash_map::Entry};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::descriptor::{self, SlotHolds, View};

/// The places the title hands a table over: a draw's bind, a hit record.
pub const AT_BIND: usize = 0;
pub const HIT: usize = AT_BIND + 1;
const PLACE_WORDS: [&str; 2] = ["draw binds", "hit records"];

/// What a slot's record names.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Holds {
    TextureView,
    NullTexture,
    UnorderedTexture,
    Buffer,
    Constant,
    /// A freed slot `crate::slotfree` holds back from the pool.
    HeldBack,
    /// A record whose view has ended.
    EndedView,
    /// No record: first word 0, or some other first word.
    Zero,
    OtherWord,
    /// Not a slot of the view heap.
    OutsideHeap,
}

const HOLDS_COUNT: usize = Holds::OutsideHeap as usize + 1;

impl Holds {
    const ALL: [Holds; HOLDS_COUNT] = [
        Holds::TextureView,
        Holds::NullTexture,
        Holds::UnorderedTexture,
        Holds::Buffer,
        Holds::Constant,
        Holds::HeldBack,
        Holds::EndedView,
        Holds::Zero,
        Holds::OtherWord,
        Holds::OutsideHeap,
    ];

    fn describe(self) -> &'static str {
        match self {
            Holds::TextureView => "texture views",
            Holds::NullTexture => "the title's null texture views",
            Holds::UnorderedTexture => "unordered-access views of textures",
            Holds::Buffer => "buffer views",
            Holds::Constant => "constant views",
            Holds::HeldBack => "freed slots held back from the pool",
            Holds::EndedView => "records of ended views",
            Holds::Zero => "no record (first word 0)",
            Holds::OtherWord => "no record (another first word)",
            Holds::OutsideHeap => "addresses outside the view heap",
        }
    }

    /// Whether this is a texture view of either kind, which is what a
    /// material table ought to name.
    fn is_texture(self) -> bool {
        matches!(self, Holds::TextureView | Holds::NullTexture)
    }
}

/// Since the last line, per place: tables seen, and their entries by what
/// they held.
static TABLES_SEEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static ENTRIES: [[AtomicU64; HOLDS_COUNT]; 2] =
    [const { [const { AtomicU64::new(0) }; HOLDS_COUNT] }; 2];

/// A table entry whose slot named no texture. The field order is the order
/// sightings are ranked in on ties.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Sighting {
    place: u8,
    table: usize,
    entry: u16,
    slot: u32,
    holds: Holds,
}

/// The sightings of a [`Sighting`]: the frames of the first and the latest,
/// how many there were, and the material at the first.
struct Sightings {
    first_frame: u64,
    latest_frame: u64,
    sightings: u64,
    material_first: usize,
}

/// Sightings kept at most; past that they are only counted.
const KEEP_AT_MOST: usize = 1 << 16;
/// New sightings reported per kind.
const REPORTED_PER_KIND: u64 = 80;
/// What "lately" means in the line, in frames.
const LATELY: u64 = 600;

static SEEN: Mutex<Option<HashMap<Sighting, Sightings>>> = Mutex::new(None);
static REPORTED: [AtomicU64; HOLDS_COUNT] = [const { AtomicU64::new(0) }; HOLDS_COUNT];
static UNKEPT: AtomicU64 = AtomicU64::new(0);

/// The dimension word of a view description that marks a buffer.
const DIMENSION_BUFFER: u32 = 1;

/// What the record at `record` names, and, for anything but a texture, the
/// words to report of it.
fn holds(record: u64) -> (Holds, String) {
    let view = match descriptor::named(record) {
        SlotHolds::NotInViewHeap => return (Holds::OutsideHeap, String::new()),
        SlotHolds::Foreign(_) if crate::slotfree::waits(record) => {
            return (Holds::HeldBack, String::new());
        }
        SlotHolds::Foreign(0) => return (Holds::Zero, String::new()),
        SlotHolds::Foreign(first_word) => return (Holds::OtherWord, format!("{first_word:#x}")),
        SlotHolds::Freed => return (Holds::EndedView, String::new()),
        SlotHolds::Live(view) => view,
    };
    let described_buffer =
        |d: &Option<[u32; 10]>| d.is_some_and(|words| words[1] == DIMENSION_BUFFER);
    let holding = match &view {
        View::Constant(..) => Holds::Constant,
        View::Shader(resource, desc) => {
            if view.views_buffer() || described_buffer(desc) {
                Holds::Buffer
            } else if *resource == 0 {
                Holds::NullTexture
            } else {
                Holds::TextureView
            }
        }
        View::Unordered(_, _, description) => {
            if view.views_buffer() || described_buffer(description) {
                Holds::Buffer
            } else {
                Holds::UnorderedTexture
            }
        }
        View::Placed(writable, placed, _) => match (placed[0] == DIMENSION_BUFFER, writable) {
            (true, _) => Holds::Buffer,
            (false, true) => Holds::UnorderedTexture,
            (false, false) => Holds::TextureView,
        },
        View::Sampler(_) | View::ConsoleSampler(_) => Holds::OtherWord,
    };
    let said = if holding.is_texture() {
        String::new()
    } else {
        format!("{view:?}")
    };
    (holding, said)
}

/// The title handed the table at `table_at` of the material at
/// `of_material` to the card at `place_index` ([`AT_BIND`] or [`HIT`]). Its
/// entries are the slot numbers `slot_numbers`, counted from the record at
/// `first_record` in steps of the view heap's.
pub fn table(
    place_index: usize,
    of_material: usize,
    table_at: usize,
    first_record: u64,
    slot_numbers: &[u32],
) {
    const RECORD_BYTES: u64 = 32;
    TABLES_SEEN[place_index].fetch_add(1, Relaxed);
    for (entry, &number) in slot_numbers.iter().enumerate() {
        let (kind, said) = holds(first_record.wrapping_add(RECORD_BYTES * u64::from(number)));
        ENTRIES[place_index][kind as usize].fetch_add(1, Relaxed);
        if kind.is_texture() {
            continue;
        }
        let frame = crate::frame::frame_index();
        let sighting = Sighting {
            place: place_index as u8,
            table: table_at,
            entry: entry as u16,
            slot: number,
            holds: kind,
        };
        let is_new = {
            let mut held = SEEN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            let kept = held.get_or_insert_with(HashMap::new);
            let room = kept.len() < KEEP_AT_MOST;
            match kept.entry(sighting) {
                Entry::Occupied(mut again) => {
                    let again = again.get_mut();
                    again.latest_frame = frame;
                    again.sightings += 1;
                    false
                }
                Entry::Vacant(fresh) if room => {
                    fresh.insert(Sightings {
                        first_frame: frame,
                        latest_frame: frame,
                        sightings: 1,
                        material_first: of_material,
                    });
                    true
                }
                Entry::Vacant(_) => {
                    UNKEPT.fetch_add(1, Relaxed);
                    false
                }
            }
        };
        if is_new && REPORTED[kind as usize].fetch_add(1, Relaxed) < REPORTED_PER_KIND {
            let joined = if said.is_empty() { "" } else { ", " };
            tracing::debug!(
                "material tables: in {} the table at {table_at:#x} of material {of_material:#x}, entry {entry} of {}, \
                 slot {number}, holds {}{joined}{said} (frame {frame})",
                PLACE_WORDS[place_index],
                slot_numbers.len(),
                kind.describe(),
            );
        }
    }
}

/// The report's lines: per frame and place, the tables seen and their
/// entries by what they held; then the entries that held no texture since
/// the start, by kind, with those seen over the longest stretch of frames.
pub(crate) fn line(frames: f64) {
    for (place, place_words) in PLACE_WORDS.iter().enumerate() {
        let seen_tables = TABLES_SEEN[place].swap(0, Relaxed);
        let mut by_kind = [0u64; HOLDS_COUNT];
        for (count, counter) in by_kind.iter_mut().zip(&ENTRIES[place]) {
            *count = counter.swap(0, Relaxed);
        }
        if seen_tables == 0 {
            continue;
        }
        let others: Vec<String> = Holds::ALL
            .iter()
            .filter(|&&k| k != Holds::TextureView && by_kind[k as usize] != 0)
            .map(|&k| {
                format!(
                    "{:.2} {}",
                    by_kind[k as usize] as f64 / frames,
                    k.describe()
                )
            })
            .collect();
        tracing::debug!(
            "  material tables in {place_words}, per frame: {:.1} tables, {:.1} entries holding texture views; \
             the rest: {}",
            seen_tables as f64 / frames,
            by_kind[Holds::TextureView as usize] as f64 / frames,
            if others.is_empty() {
                String::from("none")
            } else {
                others.join(", ")
            }
        );
    }
    let held = SEEN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(kept) = held.as_ref().filter(|k| !k.is_empty()) else {
        return;
    };
    let this_frame = crate::frame::frame_index();
    // Per kind: kept in all, and seen lately.
    let mut tally = [(0u64, 0u64); HOLDS_COUNT];
    for (sighting, seen) in kept {
        let t = &mut tally[sighting.holds as usize];
        t.0 += 1;
        t.1 += u64::from(this_frame.saturating_sub(seen.latest_frame) < LATELY);
    }
    let per_kind: Vec<String> = Holds::ALL
        .iter()
        .filter(|&&k| tally[k as usize].0 != 0)
        .map(|&k| {
            let (all, lately) = tally[k as usize];
            format!(
                "{all} of {} ({lately} seen in the last {LATELY} frames)",
                k.describe()
            )
        })
        .collect();
    let mut longest: Vec<(&Sighting, &Sightings)> = kept
        .iter()
        .filter(|(s, _)| {
            matches!(
                s.holds,
                Holds::Buffer
                    | Holds::Constant
                    | Holds::UnorderedTexture
                    | Holds::HeldBack
                    | Holds::EndedView
            )
        })
        .collect();
    longest.sort_unstable_by_key(|(s, seen)| {
        (std::cmp::Reverse(seen.latest_frame - seen.first_frame), **s)
    });
    longest.truncate(8);
    let longest: Vec<String> = longest
        .iter()
        .map(|(s, seen)| {
            format!(
                "in {} table {:#x} of material {:#x} entry {} slot {}, {}: frames {} to {}, {} times",
                PLACE_WORDS[usize::from(s.place)],
                s.table,
                seen.material_first,
                s.entry,
                s.slot,
                s.holds.describe(),
                seen.first_frame,
                seen.latest_frame,
                seen.sightings
            )
        })
        .collect();
    tracing::debug!(
        "  material tables: entries that held no texture since the start: {}; {} more not kept; the 8 seen over \
         the most frames among views of another kind, held-back slots and ended views: {}",
        per_kind.join(", "),
        UNKEPT.load(Relaxed),
        if longest.is_empty() {
            String::from("none")
        } else {
            longest.join("; ")
        }
    );
}

#[cfg(test)]
mod pinned {
    //! Pinned against the code before the rewrite. With no view heap made,
    //! every slot is outside one.
    use super::*;

    fn sights(table: usize) -> Vec<(u8, u16, u32, u8, u64, usize)> {
        let guard = SEEN.lock().unwrap();
        let in_order: std::collections::BTreeSet<_> = guard
            .as_ref()
            .unwrap()
            .iter()
            .filter(|(sighting, _)| sighting.table == table)
            .map(|(sighting, seen)| {
                let what = sighting.holds as u8;
                let at = (sighting.place, sighting.entry, sighting.slot);
                (at.0, at.1, at.2, what, seen.sightings, seen.material_first)
            })
            .collect();
        in_order.into_iter().collect()
    }

    #[test]
    fn slots_outside_the_heap_are_counted_and_kept() {
        const OUTSIDE: usize = Holds::OutsideHeap as usize;
        assert_eq!((AT_BIND, HIT), (0, 1));
        let outside_before = ENTRIES[HIT][OUTSIDE].load(Relaxed);
        let tables_before = TABLES_SEEN[HIT].load(Relaxed);
        table(HIT, 0x77, 0xA1_0000, 0, &[5, 9, 5]);
        table(HIT, 0x78, 0xA1_0000, 0, &[5]);
        assert_eq!(TABLES_SEEN[HIT].load(Relaxed) - tables_before, 2);
        assert_eq!(ENTRIES[HIT][OUTSIDE].load(Relaxed) - outside_before, 4);
        assert_eq!(
            sights(0xA1_0000),
            vec![
                (1, 0, 5, 9, 2, 0x77),
                (1, 1, 9, 9, 1, 0x77),
                (1, 2, 5, 9, 1, 0x77)
            ]
        );
    }
}
