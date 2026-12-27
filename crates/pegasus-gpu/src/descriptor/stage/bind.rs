//! Finding and making staged views for a bind, and what the title's write of
//! a placed view leaves in its record ([`carry`]).

use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Mutex, MutexGuard};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use super::super::{KIND_SHIFT, MIP, PLACED, SlotRecord, View, view_at};
use super::changes::{met_while_made, slot_moved, stamp};
use super::codec::{Carried, carried, carried_entry, carried_words, entry_words};
use super::entries::{
    Entry, PLACED_TABLE, RANGED, RANGED_ENTRIES, TABLE, answers, key_index, key_texture, named,
    pack_key,
};
use super::frames::{Framed, Thread, inside, with_thread};
use super::hash::{WordHasher, WordMap};
use super::lists::{Retired, retire};
use super::ranges::RangeIndex;
use super::region::{Region, StagingSlot, region};
use super::report::{CarryOutcome, Tally, carry_ways, tally};
use super::{BUFFER, lock, note_use, record_key, use_frame};
use crate::object::This;
use crate::shadow::Shadow;

/// The host copy a buffer view reads, as `super::super::host::buffer_copy`
/// finds it, with the title address and length the view starts at in it.
pub(crate) type HostCopy = (Arc<Shadow>, u64, u64);

/// A [`HostCopy`] borrowed from the view that keeps it.
type CopyRef<'a> = (&'a Arc<Shadow>, u64, u64);

/// What `crate::draw`'s `readable` needs from a staged view instead of a
/// second lookup: the copy, the change count the view was made at, and the
/// memory whose changes make it again. Valid while the view answers.
pub(crate) type CopyAnswer<'a> = (CopyRef<'a>, u64, (u64, u64));

/// A kept view: the one staged view every thread names for a record.
///
/// Hot read-only identity fields (`key`, `staged`, `is_texture`, `met`, `used`) sit
/// together in the first cache line ahead of the 124-byte `view: View`, turning every
/// `answering`/`fits` lookup from 2 cache-line misses into 1.
pub(super) struct Kept {
    /// The record key it was made for.
    pub(super) key: u64,
    pub(super) staged: StagingSlot,
    /// Precomputed `host::is_texture_view(&self.view)` so `staged_word` avoids re-decoding `View`.
    pub(super) is_texture: bool,
    /// Kept by address only: a change since its making met `range`, so it
    /// no longer answers.
    pub(super) met: AtomicBool,
    /// Kept by address only: frame of the last use plus one.
    pub(super) used: AtomicU64,
    /// Addresses whose changes make it again ([`view_range`]).
    pub(super) range: Option<(u64, u64)>,
    /// Change count when its making began.
    pub(super) stamp: u64,
    pub(super) view: View,
    /// Buffer views: the host copy, resolved after `stamp`. It never holds
    /// the copy longer than `staged` holds the copy's buffer.
    pub(super) resolved: Option<HostCopy>,
    /// Texture views: what a use finds it to be
    /// (`super::super::host::TextureInUse`), found after `stamp` and after the
    /// host view was made. Kept only when it holds no host resource beyond
    /// the one `staged` holds; a view whose host side has a twin keeps none.
    pub(super) texture: Option<super::super::host::TextureInUse>,
}

/// Shards of the kept-by-address maps, picked by a hash of the record key.
/// A record's shard is locked while its view is made, so it is made once.
pub(super) const SHARD_COUNT: usize = 64;
pub(super) type Shard = Mutex<Option<WordMap<Arc<Kept>>>>;
pub(super) static SHARDS: [Shard; SHARD_COUNT] = [const { Mutex::new(None) }; SHARD_COUNT];
/// Lock-free non-empty hint per kept-by-address shard: set `true` (`Release`) on
/// insert and cleared `false` (`Release`) only when the shard map becomes empty
/// while its shard lock is held, letting read-only lookups and sweeps skip empty
/// shards with zero locks.
pub(super) static SHARD_NONEMPTY: [AtomicBool; SHARD_COUNT] =
    [const { AtomicBool::new(false) }; SHARD_COUNT];

/// Range index of the kept-by-address views that have a range, by record
/// key. Changed only with the view's shard locked (shard first, then this);
/// `super::changes::changed` takes this one alone. A view taken out of it is
/// dropped after this lock is released and after it was retired.
pub(super) static RANGED_PLACED: Mutex<Option<RangeIndex<u64, Arc<Kept>>>> = Mutex::new(None);

#[inline(always)]
pub(super) fn shard_index(key: u64) -> usize {
    (WordHasher::one(key) >> 40) as usize % SHARD_COUNT
}

#[cfg(test)]
pub(super) fn shard_of(key: u64) -> &'static Shard {
    &SHARDS[shard_index(key)]
}

/// The slot a record names, found with no lookup.
#[derive(Clone, Copy)]
pub(crate) struct QuickSlot {
    /// Heap index of the slot.
    pub(crate) heap_index: u32,
    pub(crate) texture: bool,
    /// The record carried the slot (rather than the entry table answering).
    pub(crate) from_record: bool,
}

/// Result of a single-pass [`quick_resolve`] lookup on a `SlotRecord`, keeping
/// the already-resolved table entry or carried slot so a miss on `seen.ready`
/// can resolve the [`TakenSlot`] without re-decoding `carried`/`carried_entry`
/// or re-walking `TABLE`/`PLACED_TABLE`.
pub(crate) struct QuickResolved {
    pub(crate) quick: QuickSlot,
    source: QuickSource,
}

enum QuickSource {
    Table {
        entry: &'static Entry,
        gen_word: u32,
    },
    Placed {
        entry: &'static Entry,
        gen_word: u32,
    },
    Carried(Carried),
}

impl QuickResolved {
    /// Resolves the [`TakenSlot`] for `rec` without making anything, reusing the
    /// table entry or carried slot decoded by [`quick_resolve`].
    #[inline]
    pub(crate) fn into_taken(self, rec: &SlotRecord, live: &super::ListLife) -> Option<TakenSlot> {
        debug_assert!(
            live.number() != 0,
            "staged view found for a list that is not live"
        );
        match self.source {
            QuickSource::Table { entry, gen_word } => {
                let shared = answering(entry, gen_word, None)?;
                Some(TakenSlot {
                    target: Target::Shared(shared),
                    found_by: FoundBy::Table,
                    made_now: false,
                })
            }
            QuickSource::Carried(own_slot) => take_carried(&own_slot)
                .or_else(|| take_placed(rec.view_index, rec.generation_word, false).into_staged()),
            QuickSource::Placed { entry, gen_word } => {
                find_placed_entry(entry, gen_word, rec).into_staged()
            }
        }
    }
}

/// Single-decode equivalent of [`quick`] returning both [`QuickSlot`] and the
/// resolved table entry / carried slot so a caller that needs the [`TakenSlot`]
/// on a miss does not re-decode `carried_entry` or re-walk `PLACED_TABLE`.
#[inline(always)]
pub(crate) fn quick_resolve(rec: &SlotRecord) -> Option<QuickResolved> {
    let kind = rec.generation_word >> KIND_SHIFT;
    if kind == 0 {
        let entry = TABLE.made(rec.view_index)?;
        let entry_key = entry.key.load(Acquire);
        if !answers(entry_key, rec.generation_word) {
            return None;
        }
        return Some(QuickResolved {
            quick: QuickSlot {
                texture: key_texture(entry_key),
                heap_index: key_index(entry_key),
                from_record: false,
            },
            source: QuickSource::Table {
                entry,
                gen_word: rec.generation_word,
            },
        });
    }
    if kind == PLACED
        && let Some(own_slot) = carried(rec)
    {
        return Some(QuickResolved {
            quick: QuickSlot {
                heap_index: own_slot.index,
                texture: false,
                from_record: true,
            },
            source: QuickSource::Carried(own_slot),
        });
    }
    if kind == PLACED || kind == MIP {
        let (number, entry_gen) = carried_entry(rec)?;
        let entry = PLACED_TABLE.made(number)?;
        let entry_key = entry.key.load(Acquire);
        if !answers(entry_key, entry_gen) {
            return None;
        }
        return Some(QuickResolved {
            quick: QuickSlot {
                texture: key_texture(entry_key),
                heap_index: key_index(entry_key),
                from_record: false,
            },
            source: QuickSource::Placed {
                entry,
                gen_word: entry_gen,
            },
        });
    }
    None
}

/// The slot `rec` names when it carries a per-frame slot its set still
/// owns, or when the entry its key leads to answers for it: one load each.
/// A list that named the slot before names it again; a first use asks
/// [`take`].
#[inline(always)]
pub(crate) fn quick(rec: &SlotRecord) -> Option<QuickSlot> {
    quick_resolve(rec).map(|resolved| resolved.quick)
}

/// Which lookup produced a staged slot.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FoundBy {
    /// An entry table.
    Table,
    /// The slot number came straight from the record's carried words.
    RecordWords,
    /// The binding thread's per-frame views, or the kept-by-address maps.
    ByAddress,
}

/// A staged slot as a live list took it, and the view in it. Used only
/// within the bind that took it.
pub(crate) struct TakenSlot {
    target: Target,
    pub(crate) found_by: FoundBy,
    /// Made by this bind.
    pub(crate) made_now: bool,
}

/// The view a taken slot shows, by address, with no count taken: it stays
/// until the list that took it stops being live.
enum Target {
    Shared(*const Kept),
    OfFrame(*const Framed),
}

/// Borrows the view a live list took.
#[inline(always)]
fn live_ref<'a, T>(seen: *const T) -> &'a T {
    // SAFETY: anything a live list found is given back only after the list
    // stops being live (`super::lists`), and a `TakenSlot` is used only within
    // the bind that took it while the list is live.
    unsafe { &*seen }
}

/// Borrows a resolved copy in the shape [`CopyAnswer`] hands out.
fn copy_ref(held: &HostCopy) -> CopyRef<'_> {
    let (shadow, title_at, title_len) = held;
    (shadow, *title_at, *title_len)
}

impl TakenSlot {
    fn of_kept(kept: &Arc<Kept>, found_by: FoundBy, made_now: bool) -> Self {
        TakenSlot {
            target: Target::Shared(Arc::as_ptr(kept)),
            found_by,
            made_now,
        }
    }

    fn of_framed(framed: *const Framed, found_by: FoundBy, made_now: bool) -> Self {
        TakenSlot {
            target: Target::OfFrame(framed),
            found_by,
            made_now,
        }
    }

    /// Heap index of the slot, which the list names.
    #[inline(always)]
    pub(crate) fn heap_index(&self) -> u32 {
        match self.target {
            Target::Shared(shared) => live_ref(shared).staged.index,
            Target::OfFrame(of_frame) => live_ref(of_frame).index,
        }
    }

    #[inline(always)]
    pub(crate) fn shown_view(&self) -> &View {
        match self.target {
            Target::Shared(shared) => &live_ref(shared).view,
            Target::OfFrame(of_frame) => &live_ref(of_frame).view,
        }
    }

    /// Precomputed texture-view classification (`Framed` is always a buffer view).
    #[inline(always)]
    pub(crate) fn is_texture(&self) -> bool {
        match self.target {
            Target::Shared(shared) => live_ref(shared).is_texture,
            Target::OfFrame(_) => false,
        }
    }

    /// The resolved copy, if the making resolved one. A kept view answers
    /// only when it also has a range (a per-frame view always has one).
    pub(crate) fn answer(&self) -> Option<CopyAnswer<'_>> {
        match self.target {
            Target::Shared(shared) => {
                let shown: &Kept = live_ref(shared);
                let remade_by = shown.range?;
                let copy = shown.resolved.as_ref()?;
                Some((copy_ref(copy), shown.stamp, remade_by))
            }
            Target::OfFrame(of_frame) => {
                let shown: &Framed = live_ref(of_frame);
                let copy = shown.resolved.as_ref()?;
                Some((copy_ref(copy), shown.stamp, shown.range))
            }
        }
    }

    /// Texture views: what a use finds it to be, if the making kept it.
    #[inline(always)]
    pub(crate) fn texture(&self) -> Option<&super::super::host::TextureInUse> {
        match self.target {
            Target::Shared(shared) => live_ref(shared).texture.as_ref(),
            Target::OfFrame(_) => None,
        }
    }

    /// Diagnostics: the note the making left (`crate::nullviews::last_note`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn null_note(&self) -> u8 {
        match self.target {
            Target::Shared(shared) => live_ref(shared).staged.null_note,
            Target::OfFrame(of_frame) => live_ref(of_frame).null_note,
        }
    }
}

/// What a record's entry in a table list is.
pub(crate) enum ListEntry {
    /// A staged view was found or made.
    InStaging(TakenSlot),
    /// Make it at a slot of the list's own (no staging slot).
    OwnSlot(View),
    /// The host refused it: a null view of its kind at a slot of the list's.
    HostRefused(View),
    /// Nothing to show: the list uses the null slot.
    NullSlot,
    /// The list makes it itself: a constant buffer view or a sampler.
    ListMade(View),
}

impl ListEntry {
    /// The staged slot, when that is what the entry is.
    fn into_staged(self) -> Option<TakenSlot> {
        let Self::InStaging(found) = self else {
            return None;
        };
        Some(found)
    }
}

/// The list entry for record `rec` (never a constant buffer view), found or
/// made now, for list `live`, which must be live: what it returns stays valid
/// until that list stops being live. Takes no lock or count for the list.
pub(crate) fn take(rec: &SlotRecord, live: &super::ListLife) -> ListEntry {
    debug_assert!(
        live.number() != 0,
        "staged view taken for a list that is not live"
    );
    let kind = rec.generation_word >> KIND_SHIFT;
    if kind == 0 {
        return take_table(rec.view_index, rec.generation_word);
    }
    if kind == PLACED
        && let Some(own) = carried(rec).and_then(|slot| take_carried(&slot))
    {
        return ListEntry::InStaging(own);
    }
    if kind == PLACED || kind == MIP {
        take_entry(rec, true)
    } else {
        ListEntry::NullSlot
    }
}

/// The staged view record `rec` names, if one exists now; nothing is made.
/// For a live list, as [`take`].
pub(crate) fn find(rec: &SlotRecord, live: &super::ListLife) -> Option<TakenSlot> {
    debug_assert!(
        live.number() != 0,
        "staged view found for a list that is not live"
    );
    let kind = rec.generation_word >> KIND_SHIFT;
    if kind == 0 {
        let shared = answering(TABLE.made(rec.view_index)?, rec.generation_word, None)?;
        return Some(TakenSlot {
            target: Target::Shared(shared),
            found_by: FoundBy::Table,
            made_now: false,
        });
    }
    if kind == PLACED
        && let Some(own) = carried(rec).and_then(|slot| take_carried(&slot))
    {
        return Some(own);
    }
    if kind == PLACED || kind == MIP {
        take_entry(rec, false).into_staged()
    } else {
        None
    }
}

/// The per-frame view in the carried slot `own_slot`, whose set owned it
/// when a live list looked: the slot and its view stay until that list
/// ends, so the view published there (before the owner word) is the set's.
fn take_carried(own_slot: &Carried) -> Option<TakenSlot> {
    let published = region()?
        .framed
        .get(own_slot.slot as usize)?
        .load(Acquire)
        .cast_const();
    let ours = !published.is_null() && live_ref(published).slot == own_slot.slot;
    ours.then(|| TakenSlot::of_framed(published, FoundBy::RecordWords, false))
}

/// Whether kept view `candidate` matches an already-verified answering `key` for `gen_word`
/// (and `words` for placed entries).
#[inline(always)]
fn fits_answered(candidate: &Kept, key: u64, gen_word: u32, words: Option<u64>) -> bool {
    let made_for = match words {
        Some(words) => candidate.key == words,
        None => (candidate.key >> 32) as u32 == gen_word,
    };
    candidate.staged.index == key_index(key) && made_for
}

/// Whether kept view `candidate` is the one entry key `key` answers with for
/// `gen_word`; for placed entries `words` is the record key the view must
/// have been made for.
#[inline(always)]
fn fits(candidate: &Kept, key: u64, gen_word: u32, words: Option<u64>) -> bool {
    answers(key, gen_word) && fits_answered(candidate, key, gen_word, words)
}

/// The kept view `entry_ref` answers with, read without the lock through its
/// published pointer. Only for a live list's look: the view stays until the
/// list ends.
#[inline(always)]
fn answering(entry_ref: &Entry, gen_word: u32, words: Option<u64>) -> Option<*const Kept> {
    let key = entry_ref.key.load(Acquire);
    if !answers(key, gen_word) {
        return None;
    }
    let published = entry_ref.view.load(Acquire).cast_const();
    (!published.is_null() && fits_answered(live_ref(published), key, gen_word, words))
        .then_some(published)
}

type Held<'a> = MutexGuard<'a, Option<Arc<Kept>>>;

/// Looks for `entry_ref`'s view: first without the lock, then under it. When
/// nothing answers, returns the entry's lock still held, so the caller makes
/// the view exactly once.
#[inline]
fn look_up(
    entry_ref: &Entry,
    gen_word: u32,
    words: Option<u64>,
    now: u64,
) -> Result<ListEntry, Held<'_>> {
    if let Some(shared) = answering(entry_ref, gen_word, words) {
        note_use(&entry_ref.used, now);
        return Ok(ListEntry::InStaging(TakenSlot {
            target: Target::Shared(shared),
            found_by: FoundBy::Table,
            made_now: false,
        }));
    }
    let held = lock(&entry_ref.kept);
    let key = entry_ref.key.load(Acquire);
    match held
        .as_ref()
        .filter(|candidate| fits(candidate, key, gen_word, words))
    {
        Some(kept) => {
            note_use(&entry_ref.used, now);
            Ok(ListEntry::InStaging(TakenSlot::of_kept(
                kept,
                FoundBy::Table,
                false,
            )))
        }
        None => Err(held),
    }
}

/// Which entry table a view is published in.
#[derive(Clone, Copy)]
enum Book {
    Plain,
    Placed,
}

impl Book {
    fn index(self) -> &'static Mutex<Option<RangeIndex<u32, u32>>> {
        match self {
            Book::Plain => &RANGED,
            Book::Placed => &RANGED_ENTRIES,
        }
    }

    fn table(self) -> &'static super::entries::EntryPages {
        match self {
            Book::Plain => &TABLE,
            Book::Placed => &PLACED_TABLE,
        }
    }

    fn note_ended(self, number: u32) {
        match self {
            Book::Plain => super::sweep::note_ended_table(number),
            Book::Placed => super::sweep::note_ended_placed(number),
        }
    }
}

/// Publishes `kept`, just made under entry `entry_ref`'s lock `held`, as entry
/// `number`'s view for `generation`. The pointer is stored before the key so
/// a bind that reads the key finds it. `still_valid` is asked once the lock
/// is released: if the entry was invalidated while the view was being made
/// (and so the invalidation could not see the new key), the key is withdrawn.
fn publish(
    entry_ref: &Entry,
    mut held: Held<'_>,
    kept: Arc<Kept>,
    (number, gen_word): (u32, u32),
    book: Book,
    now: u64,
    still_valid: impl FnOnce() -> bool,
) -> ListEntry {
    let texture = kept.is_texture;
    let key = pack_key(gen_word, texture, kept.staged.index);
    let replaced = {
        let mut index = lock(book.index());
        let index = index.get_or_insert_with(RangeIndex::default);
        // A change told while it was made met it: this bind uses it, no one
        // else will find it, and it ends at once (counted as a move, so the
        // list naming it is rebuilt at its next bind). A later change finds
        // it in the index and clears the key.
        if kept
            .range
            .is_some_and(|range| met_while_made(kept.stamp, range))
        {
            slot_moved();
            tally(Tally::MetWhileMade);
            retire(Retired::Kept(Arc::clone(&kept)));
            return ListEntry::InStaging(TakenSlot::of_kept(&kept, FoundBy::Table, true));
        }
        if let Some((low, high)) = kept.range {
            index.insert(number, gen_word, low, high);
        } else {
            index.remove(number);
        }
        let previous = held.replace(Arc::clone(&kept));
        if previous.is_none() {
            book.table().inc_live(number);
        }
        entry_ref.view.store(Arc::as_ptr(&kept).cast_mut(), Release);
        entry_ref.used.store(now, Relaxed);
        let was = entry_ref.key.swap(key, AcqRel);
        if was != 0 && was != key {
            slot_moved();
        }
        previous
    };
    drop(held);
    if let Some(previous) = replaced {
        retire(Retired::Kept(previous));
    }
    if !still_valid()
        && entry_ref
            .key
            .compare_exchange(key, 0, AcqRel, Relaxed)
            .is_ok()
    {
        slot_moved();
        book.note_ended(number);
    }
    ListEntry::InStaging(TakenSlot::of_kept(&kept, FoundBy::Table, true))
}

/// The view to make for record (`entry_no`, `gen_word`), or what the list
/// entry is instead: nothing when `make` is off, nothing (counted) when the
/// record names no view any more.
#[allow(clippy::result_large_err)]
fn view_to_make(make: bool, entry_no: u32, gen_word: u32) -> Result<View, ListEntry> {
    if !make {
        return Err(ListEntry::NullSlot);
    }
    view_at(entry_no, gen_word).ok_or_else(|| {
        tally(Tally::NoView);
        ListEntry::NullSlot
    })
}

/// Table entry `entry_no`'s view for `gen_word`, found or made now.
fn take_table(entry_no: u32, gen_word: u32) -> ListEntry {
    let now = use_frame();
    let Some(entry_ref) = TABLE.entry(entry_no) else {
        // Past the table: the list makes it at a slot of its own.
        return view_at(entry_no, gen_word).map_or(ListEntry::NullSlot, |past_table| {
            if is_other(&past_table) {
                ListEntry::ListMade(past_table)
            } else {
                tally(Tally::NoFreeSlot);
                ListEntry::OwnSlot(past_table)
            }
        });
    };
    let held = match look_up(entry_ref, gen_word, None, now) {
        Ok(result) => return result,
        Err(held) => held,
    };
    let to_make = match view_to_make(true, entry_no, gen_word) {
        Ok(to_make) => to_make,
        Err(instead) => return instead,
    };
    if is_other(&to_make) {
        return ListEntry::ListMade(to_make);
    }
    match make_kept(to_make, record_key(entry_no, gen_word)) {
        // A release while it was made found no key to clear: checked after.
        Ok(kept) => publish(
            entry_ref,
            held,
            kept,
            (entry_no, gen_word),
            Book::Plain,
            now,
            || view_at(entry_no, gen_word).is_some(),
        ),
        Err(result) => result,
    }
}

/// Read-only lock-free probe of a resolved placed entry (`make == false`).
/// Never locks `entry_ref.kept`; falls back to [`take_placed`] only if the
/// entry's generation ended.
#[inline]
fn find_placed_entry(entry_ref: &Entry, gen_word: u32, rec: &SlotRecord) -> ListEntry {
    let words = record_key(rec.view_index, rec.generation_word);
    if let Some(shared) = answering(entry_ref, gen_word, Some(words)) {
        note_use(&entry_ref.used, use_frame());
        return ListEntry::InStaging(TakenSlot {
            target: Target::Shared(shared),
            found_by: FoundBy::Table,
            made_now: false,
        });
    }
    if entry_ref.generation.load(Acquire) != gen_word {
        tally(Tally::EntriesFoundEnded);
        return take_placed(rec.view_index, rec.generation_word, false);
    }
    ListEntry::NullSlot
}

/// The staged view of placed record `rec` that carries no live per-frame
/// slot: the view of the placed entry it carries, found or (with `make`)
/// made; by the record's words ([`take_placed`]) if it carries no entry or
/// one that ended.
fn take_entry(rec: &SlotRecord, make: bool) -> ListEntry {
    let entry = carried_entry(rec).and_then(|(n, g)| Some((n, g, PLACED_TABLE.made(n)?)));
    let Some((number, gen_word, entry_ref)) = entry else {
        return take_placed(rec.view_index, rec.generation_word, make);
    };
    if !make {
        return find_placed_entry(entry_ref, gen_word, rec);
    }
    let words = record_key(rec.view_index, rec.generation_word);
    let now = use_frame();
    let held = match look_up(entry_ref, gen_word, Some(words), now) {
        Ok(result) => return result,
        Err(held) => held,
    };
    // The entry ended after the record was written: go by its words.
    if entry_ref.generation.load(Acquire) != gen_word {
        drop(held);
        tally(Tally::EntriesFoundEnded);
        return take_placed(rec.view_index, rec.generation_word, make);
    }
    let to_make = match view_to_make(make, rec.view_index, rec.generation_word) {
        Ok(to_make) => to_make,
        Err(instead) => return instead,
    };
    match make_kept(to_make, words) {
        // The entry ending while it was made found no key to clear.
        Ok(kept) => publish(
            entry_ref,
            held,
            kept,
            (number, gen_word),
            Book::Placed,
            now,
            || entry_ref.generation.load(Acquire) == gen_word,
        ),
        Err(result) => result,
    }
}

/// Whether the list makes `candidate` itself ([`ListEntry::ListMade`]).
fn is_other(candidate: &View) -> bool {
    matches!(
        candidate,
        View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_)
    )
}

/// Whether `candidate` is a placed view of a buffer.
fn placed_buffer(candidate: &View) -> bool {
    matches!(candidate, View::Placed(_, shape, _) if shape[0] == BUFFER)
}

/// Placed record (`entry_no`, `gen_word`) with no usable carried slot: over
/// per-frame memory, the binding thread's own view in its set; otherwise a
/// kept-by-address view. Found, or with `make` made now.
fn take_placed(entry_no: u32, gen_word: u32, make: bool) -> ListEntry {
    let key = record_key(entry_no, gen_word);
    let per_frame = with_thread(|own| per_frame_view(own, key, (entry_no, gen_word), make));
    // `None`: placed textures, and buffer views reaching past the graphics
    // heap.
    per_frame.unwrap_or_else(|| take_by_address(key, entry_no, gen_word, make))
}

/// The binding thread's per-frame view for record key `key`, found, or with
/// `make` made in its set; `None` when the record's memory is not per-frame
/// memory of the graphics heap (or no region exists).
fn per_frame_view(own: &mut Thread, key: u64, record: (u32, u32), make: bool) -> Option<ListEntry> {
    own.prepare();
    let address = super::super::placed_address(record.0, record.1)?;
    if !inside(&own.graphics, address, address + 1) {
        return None;
    }
    let region = region()?;
    if let Some(earlier) = own.at_bind.get(&key)
        && region.owner[earlier.slot as usize].load(Acquire) == own.set.serial
    {
        tally(Tally::AtBindFound);
        return Some(ListEntry::InStaging(TakenSlot::of_framed(
            Arc::as_ptr(earlier),
            FoundBy::ByAddress,
            false,
        )));
    }
    if make {
        make_per_frame(own, region, key, record)
    } else {
        Some(ListEntry::NullSlot)
    }
}

/// Makes record `record`'s per-frame view in the thread's set: again in a
/// new slot after a change met the old one (the old slot stays with the set
/// until the set ends). `None` when the view is not a placed buffer view
/// whose bytes lie in the graphics heap.
fn make_per_frame(
    own: &mut Thread,
    region: &Region,
    key: u64,
    record: (u32, u32),
) -> Option<ListEntry> {
    let fresh = view_at(record.0, record.1)?;
    let bytes = view_range(&fresh).filter(|&(low, high)| inside(&own.graphics, low, high))?;
    if !placed_buffer(&fresh) {
        return None;
    }
    let made = match own.make(region, fresh, bytes) {
        Ok((made, _)) => made,
        Err(instead) => return Some(instead),
    };
    tally(Tally::AtBindMade);
    let taken = TakenSlot::of_framed(Arc::as_ptr(&made), FoundBy::ByAddress, true);
    own.at_bind.insert(key, made);
    Some(ListEntry::InStaging(taken))
}

/// The kept-by-address view of record key `key`, found or with `make` made.
/// The shard stays locked through the making, so the view is made once.
fn take_by_address(key: u64, entry_no: u32, gen_word: u32, make: bool) -> ListEntry {
    let idx = shard_index(key);
    if !make && !SHARD_NONEMPTY[idx].load(Acquire) {
        return ListEntry::NullSlot;
    }
    let now = use_frame();
    let mut shard = lock(&SHARDS[idx]);
    if !make {
        let Some(map) = shard.as_mut() else {
            return ListEntry::NullSlot;
        };
        let Some(present) = map.get(&key) else {
            return ListEntry::NullSlot;
        };
        if !present.met.load(Acquire) {
            note_use(&present.used, now);
            return ListEntry::InStaging(TakenSlot::of_kept(present, FoundBy::ByAddress, false));
        }
        // A change has met it since: take it out of the map and the range
        // index, and let it end.
        let superseded = map.remove(&key);
        if map.is_empty() {
            SHARD_NONEMPTY[idx].store(false, Release);
        }
        let unfiled = lock(&RANGED_PLACED)
            .as_mut()
            .and_then(|index| index.remove(key));
        drop(shard);
        if let Some(superseded) = superseded {
            retire(Retired::Kept(superseded));
        }
        drop(unfiled);
        tally(Tally::FoundFlagged);
        return ListEntry::NullSlot;
    }
    let map = shard.get_or_insert_with(WordMap::default);
    if let Some(present) = map.get(&key) {
        if !present.met.load(Acquire) {
            note_use(&present.used, now);
            return ListEntry::InStaging(TakenSlot::of_kept(present, FoundBy::ByAddress, false));
        }
        // A change has met it since: take it out of the map and the range
        // index, and let it end.
        let superseded = map.remove(&key);
        if map.is_empty() {
            SHARD_NONEMPTY[idx].store(false, Release);
        }
        let unfiled = lock(&RANGED_PLACED)
            .as_mut()
            .and_then(|index| index.remove(key));
        if let Some(superseded) = superseded {
            retire(Retired::Kept(superseded));
        }
        drop(unfiled);
        tally(Tally::FoundFlagged);
    }
    let to_make = match view_to_make(make, entry_no, gen_word) {
        Ok(to_make) => to_make,
        Err(instead) => return instead,
    };
    let fresh = match make_kept(to_make, key) {
        Ok(fresh) => fresh,
        Err(instead) => return instead,
    };
    if let Some((low, high)) = fresh.range {
        let mut index = lock(&RANGED_PLACED);
        // Met while made: used by this bind only and ended at once, as in
        // `publish`. A later change finds it in the index and flags it.
        if met_while_made(fresh.stamp, (low, high)) {
            slot_moved();
            tally(Tally::MetWhileMade);
            retire(Retired::Kept(Arc::clone(&fresh)));
            return ListEntry::InStaging(TakenSlot::of_kept(&fresh, FoundBy::ByAddress, true));
        }
        // An older view under the same key is in no map, so nothing finds it.
        let displaced = index.get_or_insert_with(RangeIndex::default).insert(
            key,
            Arc::clone(&fresh),
            low,
            high,
        );
        drop(index);
        if let Some(displaced) = displaced {
            retire(Retired::Kept(displaced));
        }
    }
    // Never used before, so the frame is always written.
    note_use(&fresh.used, now);
    // The map had no view under the key (checked above under its lock).
    if let Some(displaced) = map.insert(key, Arc::clone(&fresh)) {
        retire(Retired::Kept(displaced));
    }
    SHARD_NONEMPTY[idx].store(true, Release);
    ListEntry::InStaging(TakenSlot::of_kept(&fresh, FoundBy::ByAddress, true))
}

/// The host copy a buffer view reads, as `readable` would resolve it now,
/// when the memory it was found by (the whole registered buffer, or the
/// view's own bytes when it lies in none) is within `(start, end)`: only
/// then do the changes that remake the view also cover the answer.
pub(super) fn resolve_within(asked: &View, (start, end): (u64, u64)) -> Option<HostCopy> {
    let ((copy, at, len), (found_at, found_len)) = super::super::host::buffer_copy_by(asked)?;
    let covered = found_at >= start && found_at.saturating_add(found_len.max(1)) <= end;
    covered.then(|| (copy.into_shared(), at, len))
}

/// Diagnostics: a staged buffer view's making looks up its copy, and
/// resolving it for the view is another look; counted under the last kind
/// of `drawstat::FINDS` (the one just below `RESOLVED_STAGED`).
#[cfg(feature = "diagnostics")]
pub(super) fn count_staged_find() {
    use super::super::host::drawstat;
    drawstat::add(drawstat::RESOLVED_STAGED - 1, 1);
}

/// Writes `to_make`'s host view at staging slot `slot` (heap index `index`)
/// and its raw-view shift. The title's own null views become the host null
/// view of their kind. A refusal gives the slot back to the thread and says
/// what the list entry is instead.
#[allow(clippy::result_large_err)]
fn write_host_view(
    region: &Region,
    slot: u32,
    index: u32,
    to_make: View,
) -> Result<(View, Option<ID3D12Resource>), ListEntry> {
    let at = region.handle(slot);
    let shifts = region.shifts.as_deref();
    #[cfg(feature = "diagnostics")]
    {
        crate::nullviews::forget_note();
        crate::nullviews::path(crate::nullviews::PATH_LIST);
    }
    if let Some((shown, shift)) = super::super::host::make(&to_make, at) {
        super::super::host::write_shift(shifts, index, shift);
        #[cfg(feature = "diagnostics")]
        if let Some(shown) = &shown {
            crate::host::shown_after_let_go(shown, index, "a staged view");
        }
        return Ok((to_make, shown));
    }
    if of_nothing(&to_make) {
        super::super::host::null_for(&to_make, at);
        super::super::host::write_shift(shifts, index, 0);
        return Ok((to_make, None));
    }
    with_thread(|own| own.spare.push(slot));
    tally(Tally::RefusedShaderTexture as usize + refused_kind(&to_make));
    Err(ListEntry::HostRefused(to_make))
}

/// Makes `to_make`'s host view in a fresh staging slot as a kept view for
/// record key `key`, or says what the list entry should be instead.
#[allow(clippy::result_large_err)]
fn make_kept(to_make: View, key: u64) -> Result<Arc<Kept>, ListEntry> {
    let region = region();
    let free = region.and_then(|region| with_thread(|own| own.take_slot(region)));
    let (Some(region), Some(slot)) = (region, free) else {
        tally(Tally::NoFreeSlot);
        return Err(ListEntry::OwnSlot(to_make));
    };
    let index = region.index_of(slot);
    // Stamped before the making: a change it does not see came later.
    let made_at = stamp();
    let nothing = of_nothing(&to_make);
    let (made, shown) = write_host_view(region, slot, index, to_make)?;
    let remade_by = view_range(&made);
    let placed = matches!(made, View::Placed(..));
    // A placed texture's range is its address, not bytes a copy is found by.
    let placed_texture = matches!(&made, View::Placed(false, shape, _) if shape[0] != BUFFER);
    let reads_bytes = remade_by.is_some() && !placed_texture;
    if nothing {
        tally(Tally::KeptNull);
    } else {
        let kind = usize::from(!reads_bytes) + if placed { 2 } else { 0 };
        tally(Tally::KeptTableBuffer as usize + kind);
    }
    #[cfg(feature = "diagnostics")]
    if reads_bytes {
        if placed
            && !nothing
            && let Some(bytes) = remade_by
        {
            let class = with_thread(|own| memory_class(&own.graphics, bytes));
            tally(Tally::KeptInTransient as usize + class);
        }
        count_staged_find();
    }
    let copy_found = remade_by
        .filter(|_| reads_bytes)
        .and_then(|bytes| resolve_within(&made, bytes));
    let texture = if reads_bytes || nothing {
        None
    } else {
        texture_to_keep(&made, shown.as_ref())
    };
    let staging = StagingSlot {
        slot,
        index,
        resource: shown,
        #[cfg(feature = "diagnostics")]
        null_note: crate::nullviews::last_note(),
    };
    let is_texture = super::super::host::is_texture_view(&made);
    let kept = Kept {
        key,
        staged: staging,
        is_texture,
        met: AtomicBool::default(),
        used: AtomicU64::default(),
        range: remade_by,
        stamp: made_at,
        view: made,
        resolved: copy_found,
        texture,
    };
    Ok(Arc::new(kept))
}

/// Texture views: what a use of `made` finds now, kept only if it holds no
/// host resource besides `shown`, the one the staged view already holds.
fn texture_to_keep(
    made: &View,
    shown: Option<&ID3D12Resource>,
) -> Option<super::super::host::TextureInUse> {
    let shown = shown.map(Interface::as_raw);
    let found = super::super::host::texture_use(made)?;
    let own_copy = match &found.host_objects.host_copy {
        Some(host_copy) => Some(host_copy.texture.as_raw()) == shown,
        None => true,
    };
    (found.host_objects.colour_twin.is_none() && own_copy).then_some(found)
}

/// Called when the title writes placed view `asked` with record words
/// `entry_no`, `gen_word`; returns the words its record carries:
/// - a view of a piece of a streamed buffer, or a shader view of a placed
///   texture or mip handle: its placed entry ([`named`]), made at first use;
/// - a raw or structured view of fed-heap bytes: their place, nothing made;
/// - any other placed buffer view over per-frame memory: made now by this
///   thread in its set, and its slot carried;
/// - anything else, or a view that could not be made: zeros.
pub(crate) fn carry(asked: &View, entry_no: u32, gen_word: u32) -> [u32; 5] {
    carry_impl(std::borrow::Cow::Borrowed(asked), entry_no, gen_word)
}

/// Owned variant of [`carry`] used by `write_placed_record` so per-frame placed buffer
/// views move directly into `Framed` without cloning the 124-byte `View` or an `Arc<Framed>`.
pub(crate) fn carry_owned(asked: View, entry_no: u32, gen_word: u32) -> [u32; 5] {
    carry_impl(std::borrow::Cow::Owned(asked), entry_no, gen_word)
}

fn carry_impl(asked: std::borrow::Cow<'_, View>, entry_no: u32, gen_word: u32) -> [u32; 5] {
    const NOTHING: [u32; 5] = [0; 5];
    let View::Placed(unordered, shape_words, desc) = asked.as_ref() else {
        return NOTHING;
    };
    let blank = SlotRecord {
        view_index: entry_no,
        generation_word: gen_word,
        carried_words: NOTHING,
    };
    let by_entry = |place: u64| match named(record_key(entry_no, gen_word), place) {
        Some((number, given)) => entry_words(&blank, number, given),
        None => NOTHING,
    };
    let kind = gen_word >> KIND_SHIFT;
    if shape_words[0] != BUFFER {
        let shader_view = !*unordered && (kind == PLACED || kind == MIP);
        return match view_range(asked.as_ref()) {
            Some((place, _)) if shader_view => by_entry(place),
            _ => NOTHING,
        };
    }
    if kind != PLACED {
        return NOTHING;
    }
    let Some(bytes) = view_range(asked.as_ref()) else {
        return NOTHING;
    };
    let (first, _) = bytes;
    // A piece's release ends the view (`crate::pieces`).
    if crate::pieces::holds(first, 1) {
        tally(Tally::EntriesOfPieces);
        return by_entry(first);
    }
    let outcome = if *unordered {
        CarryOutcome::AsUav
    } else {
        match super::super::host::fed_bytes(shape_words, desc) {
            Ok((place, size)) => {
                carry_ways::add(CarryOutcome::FedBytes);
                return super::codec::bytes_words(&blank, place, size);
            }
            Err(super::super::host::NotFed::Typed) => CarryOutcome::Typed,
            Err(super::super::host::NotFed::BeyondHeap) => CarryOutcome::NotFed,
        }
    };
    carry_ways::add(outcome);
    let Some(region) = region() else {
        return NOTHING;
    };
    with_thread(|own| carry_in_set(own, region, asked, bytes, &blank).unwrap_or(NOTHING))
}

/// Makes `asked`, a placed buffer view of `bytes`, in the thread's set and
/// returns the words its record carries for the slot; `None` when the bytes
/// are not per-frame memory or the view could not be made.
fn carry_in_set(
    own: &mut Thread,
    region: &Region,
    asked: std::borrow::Cow<'_, View>,
    bytes: (u64, u64),
    blank: &SlotRecord,
) -> Option<[u32; 5]> {
    own.prepare();
    if !inside(&own.graphics, bytes.0, bytes.1) {
        return None;
    }
    let (index, slot, place) = own.make_carried(region, asked.into_owned(), bytes).ok()?;
    tally(Tally::CarriedMade);
    #[cfg(feature = "diagnostics")]
    tally(Tally::CarriedInTransient as usize + memory_class(&own.graphics, bytes));
    let in_set = Carried {
        index,
        slot,
        serial: own.set.serial,
        set_place: place,
    };
    Some(carried_words(blank, &in_set))
}

/// Called (with the view table locked) when the title releases a resource
/// whose views sat in the entry table (`super::super::forget`): the staged
/// view of entry `entry_no` at generation `gen_word` stops answering.
pub(crate) fn forgot(entry_no: u32, gen_word: u32) {
    tally(Tally::ReleasesTold);
    let Some(entry_ref) = TABLE.made(entry_no) else {
        return;
    };
    let key = entry_ref.key.load(Acquire);
    if answers(key, gen_word)
        && entry_ref
            .key
            .compare_exchange(key, 0, AcqRel, Relaxed)
            .is_ok()
    {
        slot_moved();
        super::sweep::note_ended_table(entry_no);
        tally(Tally::KeysCleared);
    }
}

/// Whether `view` is one of the title's null views (made of no resource).
/// The title keeps one per kind of view a shader declares and shows them
/// where a pass binds nothing.
pub(crate) fn of_nothing(asked: &View) -> bool {
    matches!(asked, View::Shader(0, _) | View::Unordered(0, ..))
}

/// What a refused view shows, for the report: 0/1 shader view of a
/// texture/buffer, 2/3 unordered view of a texture/buffer, 4 placed buffer
/// view, 5 placed texture view.
pub(super) fn refused_kind(asked: &View) -> usize {
    let of_buffer =
        |handle: usize| usize::from(crate::resource::buffer_bytes(handle as This).is_some());
    match asked {
        View::Shader(handle, _) => of_buffer(*handle),
        View::Unordered(handle, ..) => 2 + of_buffer(*handle),
        View::Placed(_, shape_words, _) if shape_words[0] == BUFFER => 4,
        _ => 5,
    }
}

/// Addresses whose changes remake `asked`: the title memory a buffer view's
/// copy is found by; a placed texture's own address (for texture events and
/// `crate::formatviews`); nothing for other texture views. Every range is at
/// least one byte long.
pub(super) fn view_range(asked: &View) -> Option<(u64, u64)> {
    // A placed view's description holds its address in words 10 and 11.
    let placed_at = |desc: &[u32]| u64::from(desc[10]) | (u64::from(desc[11]) << 32);
    let (start, len) = match asked {
        View::Placed(false, shape, desc) if shape[0] != BUFFER => (placed_at(&desc[..]), 1),
        View::Placed(_, shape, desc) if shape[0] == BUFFER => {
            let size = u64::from(shape[4]) | (u64::from(shape[5]) << 32);
            (placed_at(&desc[..]), size)
        }
        View::Shader(handle, _) | View::Unordered(handle, ..) => {
            let (data, size) = crate::resource::buffer_bytes(*handle as This)?;
            (data as u64, size)
        }
        _ => return None,
    };
    Some((start, start.saturating_add(len.max(1))))
}

/// Diagnostics: where a placed buffer view's memory lies by its lifetime in
/// the title: 0 the transient pool, 1 elsewhere in the graphics heap
/// (`graphics`: frame heaps, pools and record regions), 2 anywhere else.
#[cfg(feature = "diagnostics")]
pub(super) fn memory_class(graphics: &[(u64, u64)], (start, end): (u64, u64)) -> usize {
    let (from, size) = (start as usize, (end - start) as usize);
    if crate::regions::in_execute_read(from, size) {
        return 0;
    }
    if inside(graphics, start, end) { 1 } else { 2 }
}
