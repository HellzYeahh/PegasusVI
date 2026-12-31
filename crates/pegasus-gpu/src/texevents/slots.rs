//! What the host slot of a title view slot shows while a registry texture
//! changes under it: held on the old texture until the new one's copy runs
//! ahead of every list that can read the slot ([`hold`]), kept on a
//! released texture for as long as the console's slot would still name its
//! memory ([`linger`]), and kept on what it showed after the title freed
//! the slot until the title's pool has it back ([`slot_freed`]).
//!
//! Lock order, everywhere: the registry, then the holds, then the lingers,
//! then the freed slots. The queue is only taken inside the registry's lock.

use std::collections::BTreeMap;
use std::sync::atomic::{
    AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, MutexGuard};

use super::View;
use super::hosted::RegistryTexture;
use super::registry::{
    NoTexture, Placements, RegistryAnswer, Shown, address, find, with_placements,
};
use super::tally::*;
use super::upload::with_queue;

/// What a slot showed when a registry record was about to be made in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Showed {
    /// The very texture the record names.
    SameTexture,
    /// Nothing of the registry.
    Nothing,
    /// A registry texture, but the record was copied into the slot (not
    /// its own) and does not name the mip handle the slot shows.
    CopiedRecord,
    /// Another texture.
    Other,
    /// The same texture at the same address: other levels (a swap-in or
    /// drop), or the same levels after a drop and reload or a release and
    /// re-placement.
    SameAddress,
    /// The same texture at another address (a fresh range's swap-in).
    Moved,
}

/// How many [`Showed`] classes there are (counts are kept per class).
#[cfg(feature = "diagnostics")]
pub(super) const SHOWED: usize = 6;

impl Showed {
    /// The same texture at another residency: held until its copy runs.
    fn same_texture(self) -> bool {
        matches!(self, Showed::SameAddress | Showed::Moved)
    }
}

/// Why a hold ended without its flip: the slot is made from a record of no
/// registry texture at once; its record was copied or is another texture's;
/// its record names a view that is not the registry's or none; the texture
/// it waited for left the registry; its record names the shown view again;
/// the drain's remake of a due slot found it still held.
pub(super) const GAVE_UP_NOTHING: usize = 0;
pub(super) const GAVE_UP_OTHER: usize = 1;
pub(super) const GAVE_UP_OTHER_VIEW: usize = 2;
pub(super) const GAVE_UP_NO_TEXTURE: usize = 3;
pub(super) const GAVE_UP_REVERTED: usize = 4;
pub(super) const GAVE_UP_NOT_MADE: usize = 5;

/// A map of title slots with a count beside it, so the hot paths can skip
/// the lock while the map is empty. The count only changes under the lock.
struct Gated<T> {
    map: Mutex<BTreeMap<u64, T>>,
    len: AtomicU64,
}

impl<T> Gated<T> {
    const fn new() -> Self {
        Self {
            map: Mutex::new(BTreeMap::new()),
            len: AtomicU64::new(0),
        }
    }

    fn occupied(&self) -> bool {
        self.len.load(Acquire) != 0
    }

    fn lock(&self) -> MutexGuard<'_, BTreeMap<u64, T>> {
        self.map.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The lock, only if the map may hold something.
    fn lock_if_any(&self) -> Option<MutexGuard<'_, BTreeMap<u64, T>>> {
        self.occupied().then(|| self.lock())
    }

    fn take_in(&self, map: &mut BTreeMap<u64, T>, slot: u64) -> Option<T> {
        let taken = map.remove(&slot);
        if taken.is_some() {
            self.len.fetch_sub(1, Release);
        }
        taken
    }

    fn put_in(&self, map: &mut BTreeMap<u64, T>, slot: u64, value: T) {
        if map.insert(slot, value).is_none() {
            self.len.fetch_add(1, Release);
        }
    }

    /// Takes `slot` out if it is there (no lock while the map is empty).
    fn take(&self, slot: u64) -> Option<T> {
        let mut map = self.lock_if_any()?;
        self.take_in(&mut map, slot)
    }

    fn has(&self, slot: u64) -> bool {
        self.lock_if_any()
            .is_some_and(|map| map.contains_key(&slot))
    }
}

/// A slot whose host slot keeps showing its old texture.
struct SlotHold {
    /// The record it is held for (`crate::descriptor::host` keys) and the
    /// texture that record shows.
    record: u64,
    waits_for: Arc<RegistryTexture>,
    /// The submission count and frame at the start of the hold.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since_submission: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since_frame: u64,
    /// The drain is remaking it now ([`held_slots_due`]).
    remake_due: bool,
    /// It showed nothing when the hold began: once the copy runs first its
    /// making counts as a flip like the others'.
    from_nothing: bool,
}

impl SlotHold {
    /// The hold ended the way it was meant to: the slot shows the texture
    /// it waited for.
    fn count_flip(&self) {
        add(HOLD_FLIPS, 1);
        #[cfg(feature = "diagnostics")]
        {
            let submissions = crate::host::started_through().saturating_sub(self.since_submission);
            let frames = crate::frame::frame_index().saturating_sub(self.since_frame);
            add(HOLD_SUBMISSIONS, submissions);
            add(HOLD_FRAMES, frames);
            HOLD_LONGEST[0].fetch_max(submissions, Relaxed);
            HOLD_LONGEST[1].fetch_max(frames, Relaxed);
        }
    }

    fn count_given_up(&self, why: usize) {
        add(HOLD_ABANDONED + why, 1);
    }
}

static HOLDS: Gated<SlotHold> = Gated::new();
/// Diagnostics: the most submissions and frames a hold lasted since the
/// last report.
#[cfg(feature = "diagnostics")]
static HOLD_LONGEST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`hold`]'s answer for a making of a registry record.
pub(crate) enum Hold {
    /// The slot keeps what it shows.
    Stay,
    /// Make the slot from the record now, from what the registry had for
    /// it at the decision; with a registry texture to show, counted once it
    /// is made ([`slot_made`]).
    MakeNow(Option<LetThrough>, RegistryAnswer),
}

/// A making [`hold`] let through: what the slot showed, and whether a list
/// that may run before the new texture's copy was unfinished (`early`;
/// `Some(true)`: the copy was not sent and the card was idle).
#[derive(Clone, Copy)]
pub(crate) struct LetThrough {
    pub(super) class: Showed,
    pub(super) early: Option<bool>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    note: ExposureNote,
}

/// Diagnostics for `crate::texlevels::exposed`: the slot, the first
/// submission the new copy goes ahead of, for a moved texture whether the
/// old view is the new one but for its address and its texture is still an
/// entry, whose record it was, the new view's address, first level and
/// description, and the address the slot showed.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct ExposureNote {
    in_slot: u64,
    copy_ahead_of: u64,
    old_still_entry: Option<bool>,
    record_from: u8,
    address: u64,
    first: u32,
    desc_key: [u32; 14],
    was_at: Option<u64>,
}
#[cfg(not(feature = "diagnostics"))]
type ExposureNote = ();

/// Whether a write showing `new` now comes before every list that can read
/// the slot is ordered after its copy: `None` if it does not; else whether
/// the card is idle (copy unsent, every started submission finished).
fn exposure(incoming: &RegistryTexture) -> Option<bool> {
    let ordered = incoming.copied_before_any_reader();
    (!ordered).then(|| crate::host::finished_through() >= crate::host::started_through())
}

/// Counts a write (a making or a hold begun) that came while a list could
/// run before the copy, apart when the card was idle.
fn count_exposure(class: Showed, early: Option<bool>) {
    let Some(card_idle) = early else {
        return;
    };
    let base = if card_idle {
        MADE_EARLY_IDLE
    } else {
        MADE_EARLY
    };
    add(base + class as usize, 1);
}

/// A making [`hold`] let through made the slot of a registry texture
/// (`crate::descriptor::host` `HostHeap::mirror`): counted once.
pub(crate) fn slot_made(made: LetThrough) {
    add(SLOT_MADE_FROM + made.class as usize, 1);
    count_exposure(made.class, made.early);
    #[cfg(feature = "diagnostics")]
    if made.early == Some(false) && made.class != Showed::SameTexture {
        let note = made.note;
        let in_flight = crate::texlevels::in_flight(note.in_slot, note.copy_ahead_of);
        let describe = || {
            let (width, height, slices, mips, format) =
                crate::resource::ResourceDesc::brief_of(&note.desc_key);
            let before = match note.was_at {
                Some(old_at) => format!("a texture at {old_at:#x}"),
                None => "nothing of the registry".to_owned(),
            };
            format!(
                "{:#x} from level {} of {width}x{height}x{slices}, format {format}, {mips} levels; the slot showed {before}",
                note.address, note.first,
            )
        };
        crate::texlevels::exposed(
            made.class as usize,
            false,
            note.old_still_entry,
            note.record_from,
            in_flight,
            describe,
        );
    }
}

/// Diagnostics: the first submission `new`'s copy goes ahead of: its
/// drain's, or the next one while it waits.
#[cfg(feature = "diagnostics")]
fn copy_ahead_of(incoming: &RegistryTexture) -> u64 {
    let sent = incoming.sent_in.load(Relaxed);
    if sent != 0 {
        sent
    } else {
        crate::host::started_through() + 1
    }
}

/// The view dimensions the residency comparisons take: 2D, 2D array, 3D,
/// cube, cube array.
fn compared_dimension(dimension: u32) -> bool {
    matches!(dimension, 4 | 5 | 8 | 9 | 10)
}

fn is_array_dimension(dimension: u32) -> bool {
    matches!(dimension, 5 | 10)
}

/// Same view format, dimension and (for arrays) first slice and count.
fn same_view_frame(old: &[u32; 10], new: &[u32; 16]) -> bool {
    let kind = new[1];
    let slices_agree = || !is_array_dimension(kind) || old[6..8] == new[6..8];
    old[0] == new[0] && old[1] == kind && compared_dimension(kind) && slices_agree()
}

/// Whether two views start at the same title level.
fn same_first_level(old: &[u32; 10], new: &[u32; 16]) -> bool {
    crate::resource::first_mip(old) == crate::resource::first_mip(new)
}

/// Whether a slot's view `old` (description `old_desc`) and the view `new`
/// (description `new_desc`) written there are one texture at another
/// residency but the same address: the same description and view words but
/// for the address, the same first level. A fresh range's swap-in names
/// its texture so; at the same address it is the shown view written again
/// for a host texture made since (a drop and a reload before the slot was
/// remade).
pub(super) fn same_but_place(
    old_desc: &[u32; 14],
    old: &[u32; 10],
    new_desc: &[u32; 14],
    new: &[u32; 16],
) -> bool {
    old_desc == new_desc && same_view_frame(old, new) && same_first_level(old, new)
}

/// Whether `old` and `new` show one texture at two residencies: the same
/// view frame and the same description but for size and levels, with
/// either the same description and another first level, or one shifted by
/// whole levels (a cube's rewrite passes the description shifted right by
/// the first level). A volume's depth sits in the slices' half-word, which
/// a shifted description halves, so a volume matches only unshifted. 1D
/// views are never compared (no rewrite writes them).
pub(super) fn same_texture(
    old_desc: &[u32; 14],
    old: &[u32; 10],
    new_desc: &[u32; 14],
    new: &[u32; 16],
) -> bool {
    if !same_view_frame(old, new) {
        return false;
    }
    // Dimension, alignment, format, samples, layout, flags, slices.
    const FIXED: [usize; 8] = [0, 2, 3, 8, 9, 10, 11, 12];
    let fixed_differ = FIXED.iter().any(|&w| old_desc[w] != new_desc[w]);
    if fixed_differ || (old_desc[7] ^ new_desc[7]) & 0xFFFF != 0 {
        return false;
    }
    if old_desc == new_desc {
        return !same_first_level(old, new);
    }
    let levels = |d: &[u32; 14]| d[7] >> 16;
    let (larger, smaller) = if levels(old_desc) > levels(new_desc) {
        (old_desc, new_desc)
    } else {
        (new_desc, old_desc)
    };
    let shift = levels(larger).saturating_sub(levels(smaller));
    let halves_to = |from: u32, to: u32| (from >> shift).max(1) == to;
    const MOST_SHIFT: u32 = 15;
    (1..=MOST_SHIFT).contains(&shift)
        && larger[5] == 0
        && smaller[5] == 0
        && halves_to(larger[4], smaller[4])
        && halves_to(larger[6], smaller[6])
}

/// What the registry said about a making, decided under its lock.
enum Judged {
    /// No registry texture to show; `lingers`: the slot shows a released
    /// texture, which it keeps.
    NoTexture { lingers: bool },
    /// A texture to show, what the slot showed, the exposure, whether the
    /// slot is held instead.
    Shows {
        incoming: Arc<RegistryTexture>,
        showed: Showed,
        early_write: Option<bool>,
        hold_it: bool,
        exposure_note: ExposureNote,
    },
}

/// What the slot shows now: a registry texture with the view it was made
/// from, or one released since that it still shows (`true`).
fn shown_in(book: &Placements, slot: u64) -> (Option<(&Shown, &Arc<RegistryTexture>)>, bool) {
    let Some(made_from) = book.by_handle.get(&slot) else {
        let released = book
            .lingering
            .get(&slot)
            .map(|(view, texture)| (view, texture));
        return (released, true);
    };
    let listed = book.by_address.get(&made_from.address);
    let texture = listed
        .and_then(|showing| showing.iter().find(|(other, _)| *other == slot))
        .map(|(_, texture)| texture);
    (texture.map(|texture| (made_from, texture)), false)
}

/// How what the slot showed relates to `incoming`, the texture of the view
/// `words` (description `desc_key`, at `at`) about to be made there.
fn classify(
    shown: Option<(&Shown, &Arc<RegistryTexture>)>,
    incoming: &Arc<RegistryTexture>,
    own_record: bool,
    at: u64,
    desc_key: &[u32; 14],
    words: &[u32; 16],
) -> Showed {
    let Some((was, old)) = shown else {
        return Showed::Nothing;
    };
    if Arc::ptr_eq(old, incoming) {
        return Showed::SameTexture;
    }
    // A record naming the mip handle the slot shows counts as the slot's own.
    if !own_record && !(was.address == at && crate::mips::is_handle(at)) {
        return Showed::CopiedRecord;
    }
    let residency = same_texture(&was.key, &was.view, desc_key, words)
        || same_but_place(&was.key, &was.view, desc_key, words);
    match (residency, was.address == at) {
        (false, _) => Showed::Other,
        (true, true) => Showed::SameAddress,
        (true, false) => Showed::Moved,
    }
}

/// The registry's judgement of making `slot` from `record`, naming `view`
/// (`words`, description `desc_key`, at `at`), taken under its lock; a slot
/// not held is noted as showing what it is made of.
fn judge(
    book: &mut Placements,
    slot_index: u64,
    record: u64,
    view: &View,
    words: &[u32; 16],
    at: u64,
    desc_key: &[u32; 14],
) -> (RegistryAnswer, Judged) {
    let found = find(book, view);
    let (shown, lingering) = shown_in(book, slot_index);
    let lingers = lingering && shown.is_some();
    let entry_texture = book
        .entries
        .get(&at)
        .filter(|entry| entry.key == *desc_key)
        .map(|entry| Arc::clone(&entry.hosted));
    let Some(incoming) = entry_texture else {
        if !lingers {
            book.show(slot_index, view, &found);
        }
        return (found, Judged::NoTexture { lingers });
    };
    let own_record = book.written.get(&slot_index) == Some(&record);
    let class = classify(shown, &incoming, own_record, at, desc_key, words);
    if lingers {
        add(LINGER_REMADE + usize::from(class.same_texture()), 1);
    }
    #[cfg(feature = "diagnostics")]
    if book.waiting.contains_key(&at) {
        add(HANDLE_JUDGED_OLD, 1);
    }
    if words[1] == 8 && class.same_texture() {
        add(VOLUME_RESIDENCY, 1);
    }
    #[cfg(feature = "diagnostics")]
    let note = {
        let was = shown.map(|(made_from, _)| made_from);
        // Judged another texture or moved: whether the old view is the new
        // one but for its address, and if so whether the texture it showed
        // is still the entry there.
        let old_still_entry = match was {
            Some(made_from)
                if matches!(class, Showed::Other | Showed::Moved)
                    && made_from.address != at
                    && same_but_place(&made_from.key, &made_from.view, desc_key, words) =>
            {
                let shows_entry = |entry: &super::registry::Entry| {
                    shown.is_some_and(|(_, texture)| Arc::ptr_eq(texture, &entry.hosted))
                };
                let still_entry = book
                    .entries
                    .get(&made_from.address)
                    .is_some_and(shows_entry);
                Some(still_entry)
            }
            _ => None,
        };
        let record_from = match own_record {
            true => crate::texlevels::BEFORE_OWN,
            false => crate::texlevels::BEFORE_COPIED,
        };
        ExposureNote {
            in_slot: slot_index,
            copy_ahead_of: copy_ahead_of(&incoming),
            old_still_entry,
            record_from,
            address: at,
            first: crate::resource::first_mip(words),
            desc_key: *desc_key,
            was_at: was.map(|made_from| made_from.address),
        }
    };
    #[cfg(not(feature = "diagnostics"))]
    let note = ();
    let early = match class {
        Showed::SameTexture => None,
        _ => exposure(&incoming),
    };
    let hold_it = early.is_some() && (class.same_texture() || class == Showed::Nothing);
    if !hold_it {
        book.show(slot_index, view, &found);
    }
    let judged = Judged::Shows {
        incoming,
        showed: class,
        early_write: early,
        hold_it,
        exposure_note: note,
    };
    (found, judged)
}

/// The slot keeps what it shows; a bind's making of it is counted.
fn keep_shown(by_bind: bool) -> Hold {
    if by_bind {
        add(HOLD_BINDS, 1);
    }
    Hold::Stay
}

/// Holds `slot` on what it shows for `record`, waiting for `incoming`'s
/// copy: a standing hold is renewed for the record, or a new one begins
/// (counted with its exposure).
fn begin_hold(
    slot_index: u64,
    record_key: u64,
    incoming: Arc<RegistryTexture>,
    class: Showed,
    early_write: Option<bool>,
    _note: ExposureNote,
    for_draw: bool,
) -> Hold {
    let mut map = HOLDS.lock();
    if let Some(standing) = map.get_mut(&slot_index) {
        if !Arc::ptr_eq(&standing.waits_for, &incoming) {
            add(HOLD_RENEWED, 1);
        }
        standing.record = record_key;
        standing.waits_for = incoming;
        standing.remake_due = false;
        standing.from_nothing &= class == Showed::Nothing;
    } else {
        let started = SlotHold {
            record: record_key,
            waits_for: incoming,
            since_submission: crate::host::started_through(),
            since_frame: crate::frame::frame_index(),
            remake_due: false,
            from_nothing: class == Showed::Nothing,
        };
        HOLDS.put_in(&mut map, slot_index, started);
        count_exposure(class, early_write);
        #[cfg(feature = "diagnostics")]
        if let Some(false) = early_write {
            let in_flight = crate::texlevels::in_flight(slot_index, _note.copy_ahead_of);
            let unnamed = String::new;
            crate::texlevels::exposed(
                class as usize,
                true,
                _note.old_still_entry,
                0,
                in_flight,
                unnamed,
            );
        }
    }
    keep_shown(for_draw)
}

/// A hold of the slot, if any, ends because the slot is made now: counted
/// as its flip when the slot shows the texture waited for, else given up.
fn end_hold_for_making(slot: u64, class: Showed) {
    let mut holds = HOLDS.lock_if_any();
    let Some(map) = holds.as_mut() else {
        return;
    };
    let Some(ended) = HOLDS.take_in(map, slot) else {
        return;
    };
    match class {
        Showed::SameAddress | Showed::Moved | Showed::SameTexture => ended.count_flip(),
        Showed::Nothing if ended.from_nothing => ended.count_flip(),
        Showed::Nothing => ended.count_given_up(GAVE_UP_NOTHING),
        Showed::CopiedRecord | Showed::Other => ended.count_given_up(GAVE_UP_OTHER),
    }
}

/// Whether the host slot of the title slot `slot`, about to be made from
/// record `record_key` naming `view` (a registry view, `super::takes`), keeps
/// what it shows instead (`crate::descriptor::host` `HostHeap::mirror`, on
/// every path that makes a slot: the drain's, a bind's (`for_draw`), a
/// a copy's).
///
/// Slots are written from the CPU and the root signatures declare their
/// descriptors volatile, so a list reads a slot when it runs. A list sent
/// before the new texture's copy may run after the write and before the
/// copy, and would read the new texture unfilled. So while the slot shows
/// the same texture at another residency (a swap-in or drop of the title's
/// own slot, a fresh range's swap-in, a drop and reload: [`same_texture`],
/// [`same_but_place`]), or nothing (a program may index any slot), it is
/// held on what it shows until the new copy is queued and every submission
/// sent before it has finished; then the drain remakes it ([`held_slots_due`]). The
/// texture after it in its heap holds the previous texture's texels, which
/// read early show as garbage flashing where textures load in. A slot that
/// showed another texture, or a record copied into it, is made at once, as
/// the console's write is.
///
/// A record at the mip handle the slot shows counts as the slot's own
/// whoever wrote it: the layer remakes every slot of a handle when its
/// texture is exchanged (`Host::mips_send`), from records the title did not
/// write then. A released texture the slot still shows ([`linger`]) counts
/// as what it shows, and a record with no texture yet leaves such a slot
/// as it is. A slot the title freed shows nothing ([`slot_freed`]).
///
/// The slot is built from the texture judged here ([`Hold::MakeNow`]'s
/// [`RegistryAnswer`]), read under the same lock, and noted under it in the same
/// step, so a later change of the registry finds the slot.
pub(crate) fn hold(slot: u64, record_key: u64, view: &View, for_draw: bool) -> Hold {
    let View::Placed(false, resource, words) = view else {
        return Hold::MakeNow(None, RegistryAnswer::miss(NoTexture::Other, None));
    };
    // A hold for this very record stands until the drain marks it due.
    if let Some(holds) = HOLDS.lock_if_any()
        && holds
            .get(&slot)
            .is_some_and(|standing| standing.record == record_key && !standing.remake_due)
    {
        return keep_shown(for_draw);
    }
    let at = address(words);
    let desc_key = crate::resource::placed_desc_key(resource);
    let (found, judged) =
        with_placements(|book| judge(book, slot, record_key, view, words, at, &desc_key));
    match judged {
        Judged::NoTexture { lingers } => {
            let mut holds = HOLDS.lock_if_any();
            if let Some(map) = holds.as_mut()
                && let Some(ended) = HOLDS.take_in(map, slot)
            {
                ended.count_given_up(GAVE_UP_NO_TEXTURE);
            }
            if !lingers {
                return Hold::MakeNow(None, found);
            }
            add(LINGER_STAYED, 1);
            Hold::Stay
        }
        Judged::Shows {
            incoming,
            showed,
            early_write,
            hold_it: true,
            exposure_note,
        } => begin_hold(
            slot,
            record_key,
            incoming,
            showed,
            early_write,
            exposure_note,
            for_draw,
        ),
        Judged::Shows {
            showed,
            early_write,
            exposure_note,
            ..
        } => {
            end_hold_for_making(slot, showed);
            let making = LetThrough {
                class: showed,
                early: early_write,
                note: exposure_note,
            };
            Hold::MakeNow(Some(making), found)
        }
    }
}

/// The held slots whose new copy now runs ahead of every list that can
/// read them, or whose texture left the registry: marked due and listed,
/// for the drain to remake (`Host::texture_send`, every submission), with
/// [`hold`] deciding each from its record.
pub(crate) fn held_slots_due() -> Vec<u64> {
    let Some(mut map) = HOLDS.lock_if_any() else {
        return Vec::new();
    };
    let mut remake = Vec::new();
    for (&slot, standing) in map.iter_mut() {
        let awaited = &standing.waits_for;
        let due_now = awaited.unheld.load(Relaxed) || awaited.copied_before_any_reader();
        standing.remake_due |= due_now;
        if due_now {
            remake.push(slot);
        }
    }
    remake
}

/// A making off a bind found the record the slot was made from: the title
/// wrote the shown view back, and a hold for another record is over.
pub(crate) fn record_as_made(slot: u64) {
    if let Some(h) = HOLDS.take(slot) {
        h.count_given_up(GAVE_UP_REVERTED);
    }
}

/// After the drain remade the due slot `slot`: one still due was not made
/// (no shader-visible heap has it), and its hold is given up.
pub(crate) fn tried(slot: u64) {
    let mut map = HOLDS.lock();
    if map.get(&slot).is_some_and(|standing| standing.remake_due)
        && let Some(h) = HOLDS.take_in(&mut map, slot)
    {
        h.count_given_up(GAVE_UP_NOT_MADE);
    }
}

/// Diagnostics: the drain's remakes of due slots took `micros`.
pub(crate) fn flips_took(micros: u64) {
    add(FLIP_MICROS, micros);
}

/// The slot `slot`, noted by [`hold`] as showing the texture it judged,
/// was not made of it (no memory for it, or the view does not fit): it
/// reads null and shows nothing of the registry (preserving any pending
/// `HandleUnfilled` wake registration so `Host::mips_send` remakes it once
/// the handle's first texture lands).
pub(crate) fn unshown(slot: u64) {
    with_placements(|r| r.forget_shown_only(slot));
}

/// The slot `slot` no longer shows a registry texture.
pub(crate) fn not_shown(slot: u64) {
    with_placements(|r| r.forget_slot(slot));
    not_held(slot);
}

/// The record at `slot` names a view that is not the registry's, or none:
/// a hold of the slot is over.
pub(crate) fn not_held(slot: u64) {
    if let Some(h) = HOLDS.take(slot) {
        h.count_given_up(GAVE_UP_OTHER_VIEW);
    }
}

/// A slot showing a released texture: the last submission sent when the
/// drain heard of the release, the frame then, the slot, the texture.
struct Lingering {
    after_submission: u64,
    since_frame: u64,
    title_slot: u64,
    texture: Arc<RegistryTexture>,
}

static LINGERS: Mutex<Vec<Lingering>> = Mutex::new(Vec::new());
static LINGER_COUNT: AtomicU64 = AtomicU64::new(0);

/// How many frames a slot keeps a released texture, matching the title's
/// wait from a range's last view to its free (`g_frame_render_counter + 2`).
const LINGER_FOR_FRAMES: u64 = 2;

/// The slot `slot` shows `texture`, whose memory the title released (heard
/// by the drain ahead of submission `submission`, `Host::texture_drain`).
/// The console's slot keeps naming that memory until the title writes the
/// slot, so a list that indexes the slot reads the old texture until then:
/// the host slot keeps it until a record remakes it ([`hold`] takes the
/// released texture for what the slot shows), or until `submission` and all
/// before it have finished and [`LINGER_FOR_FRAMES`] frames have passed
/// ([`lingers_expired`]).
pub(crate) fn linger(slot: u64, texture: Arc<RegistryTexture>, submission: u64) {
    add(LINGER_STARTED, 1);
    let started = Lingering {
        after_submission: submission,
        since_frame: crate::frame::frame_index(),
        title_slot: slot,
        texture,
    };
    LINGERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(started);
    LINGER_COUNT.fetch_add(1, Release);
}

/// The lingering slots whose time is up (`finished`: the last submission
/// finished), with what each showed: the drain nulls each that still shows
/// it if its linger is still over then ([`linger_over`]). Slots held for a
/// record stay until the hold ends, and so do slots held as freed until
/// `crate::slotfree` returns them; slots remade since are left out.
pub(crate) fn lingers_expired(finished: u64) -> Vec<(u64, Arc<RegistryTexture>)> {
    if LINGER_COUNT.load(Acquire) == 0 {
        return Vec::new();
    }
    let this_frame = crate::frame::frame_index();
    let mut expired = Vec::new();
    {
        // Lock order: holds, lingers, freed slots.
        let holds = HOLDS.lock_if_any();
        let mut lingers = LINGERS.lock().unwrap_or_else(|e| e.into_inner());
        let kept = KEPT.lock_if_any();
        fn in_map<T>(map: &Option<MutexGuard<'_, BTreeMap<u64, T>>>, slot: u64) -> bool {
            map.as_ref().is_some_and(|m| m.contains_key(&slot))
        }
        let mut staying = Vec::with_capacity(lingers.len());
        for lingering in lingers.drain(..) {
            let slot = lingering.title_slot;
            let time_up = lingering.after_submission <= finished
                && lingering.since_frame + LINGER_FOR_FRAMES <= this_frame
                && !in_map(&holds, slot)
                && !in_map(&kept, slot);
            if time_up {
                expired.push((slot, lingering.texture));
            } else {
                staying.push(lingering);
            }
        }
        *lingers = staying;
    }
    if expired.is_empty() {
        return expired;
    }
    LINGER_COUNT.fetch_sub(expired.len() as u64, Relaxed);
    with_placements(|book| {
        expired.retain(|(slot, texture)| {
            let still_this = book
                .lingering
                .get(slot)
                .is_some_and(|(_, shown)| Arc::ptr_eq(shown, texture));
            if still_this {
                book.lingering.remove(slot);
            }
            // A slot remade since shows what the registry records for it.
            !book.by_handle.contains_key(slot)
        });
    });
    expired
}

/// Whether the linger of `slot`, over by [`lingers_expired`], is still over: not
/// held for a record, not kept as freed, showing no registry texture.
/// [`lingers_expired`] decides without keeping makings out; this asks again under
/// the lock every making holds over its judgement
/// (`crate::descriptor::host` `HostHeap::unmake_shown`), so a hold begun or
/// a registry making in between keeps the slot.
pub(crate) fn linger_over(slot: u64) -> bool {
    with_placements(|book| {
        !book.by_handle.contains_key(&slot) && !HOLDS.has(slot) && !KEPT.has(slot)
    })
}

/// A slot the title freed while it showed a registry or released texture:
/// its host slot keeps showing that texture ([`freed_held`]) until
/// `crate::slotfree` returns the slot to the title's pool
/// ([`slot_returning`]).
struct FreedKeep {
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since_submission: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since_frame: u64,
    /// Held alive while the slot shows it.
    #[allow(dead_code)]
    texture: Arc<RegistryTexture>,
}

static KEPT: Gated<FreedKeep> = Gated::new();
/// Diagnostics: the most submissions and frames a freed slot was kept
/// since the previous report.
#[cfg(feature = "diagnostics")]
static KEPT_LONGEST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title is returning the view slot `slot` to its pool of single views
/// (`crate::descriptor` `view_slot_freeing`, before the free). The pool
/// hands out the slot freed last, so the next record there is as a rule
/// another texture's, often of the same description while the title
/// streams, and compared with what the slot showed it would pass for that
/// texture at another residency. So from here on the slot shows nothing of
/// the registry, its record is no longer its own, and a hold of it ends.
///
/// The title waits for no GPU work at the free: some frees come with frames
/// in flight whose lists index the slot, some recorded after the free, and
/// the console's slot names the old memory for them until rewritten. So a
/// slot that showed a registry or released texture keeps showing it
/// ([`freed_held`]) while `crate::slotfree` keeps the slot out of the pool,
/// which it does until those lists have run ([`slot_returning`]).
pub(crate) fn slot_freed(slot: u64) {
    let since_submission = crate::host::started_through();
    let since_frame = crate::frame::frame_index();
    let was_showing = with_placements(|book| {
        book.written.remove(&slot);
        let released = book
            .lingering
            .get(&slot)
            .map(|(_, texture)| Arc::clone(texture));
        let (shown, lingering) = shown_in(book, slot);
        let registered = match (shown, lingering) {
            (Some((_, texture)), false) => Some(Arc::clone(texture)),
            _ => None,
        };
        book.forget_slot(slot);
        // A released texture is with the drain or lingering already.
        if let Some(texture) = &registered {
            let unbind = (slot, Arc::clone(texture));
            with_queue(|queue| queue.unbind.push(unbind));
        }
        let last_shown = registered.or(released);
        // Under the registry's lock, which makings judge under too.
        let mut kept = KEPT.lock();
        if kept.contains_key(&slot) {
            add(FREED_TWICE, 1);
        } else if let Some(texture) = &last_shown {
            let keep = FreedKeep {
                since_submission,
                since_frame,
                texture: Arc::clone(texture),
            };
            KEPT.put_in(&mut kept, slot, keep);
            add(FREED_KEEPS, 1);
        }
        last_shown.is_some()
    });
    if was_showing {
        add(FREED_WHILE_SHOWING, 1);
    }
    if let Some(h) = HOLDS.take(slot) {
        h.count_given_up(GAVE_UP_OTHER_VIEW);
        add(FREED_WHILE_HELD, 1);
    }
}

/// `crate::slotfree` is about to return `slot` to the title's pool: lists
/// that may index it from before the free have run. Its keep ends and its
/// host slot is remade from its record (no view: null) before the texture
/// it showed is let go. From the return on any thread may get the slot,
/// and its making finds nothing held.
pub(crate) fn slot_returning(slot: u64) {
    // (The lock is let go before the remake, which asks `freed_held`.)
    let Some(kept) = KEPT.take(slot) else { return };
    add(FREED_RETURNED, 1);
    #[cfg(feature = "diagnostics")]
    {
        let submissions = crate::host::started_through().saturating_sub(kept.since_submission);
        let frames = crate::frame::frame_index().saturating_sub(kept.since_frame);
        add(KEEP_SUBMISSIONS, submissions);
        add(KEEP_FRAMES, frames);
        KEPT_LONGEST[0].fetch_max(submissions, Relaxed);
        KEPT_LONGEST[1].fetch_max(frames, Relaxed);
    }
    crate::descriptor::mirror_now(slot);
    drop(kept);
}

/// Whether the host slot of `slot` keeps what it showed when the title
/// freed it ([`slot_freed`]) instead of being made from the record there,
/// naming `record_view` (none: no view, as after the free). Asked by every making
/// that would change the slot, before anything else.
///
/// While kept, `crate::slotfree` holds the slot out of the pool, so the
/// record names no view and the slot keeps its texture. A view there would
/// be the title writing a slot it freed (counted, expected never): the keep
/// ends and the slot is made from it.
pub(crate) fn freed_held(slot: u64, record_view: Option<&View>, by_bind: bool) -> bool {
    let Some(mut kept) = KEPT.lock_if_any() else {
        return false;
    };
    if !kept.contains_key(&slot) {
        return false;
    }
    let written_over = record_view.is_some();
    if written_over {
        KEPT.take_in(&mut kept, slot);
        add(FREED_WRITTEN_OVER, 1);
    } else if by_bind {
        add(KEEP_BINDS, 1);
    }
    !written_over
}

/// Clears any freed-held registry keep on `slot` when a direct native copy overwrites
/// `slot` with a live non-registry view (fast lock-free no-op when `KEPT` is empty).
#[inline]
pub(crate) fn clear_freed_held_overwrite(slot: u64) {
    let Some(mut kept) = KEPT.lock_if_any() else {
        return;
    };
    if kept.contains_key(&slot) {
        KEPT.take_in(&mut kept, slot);
        add(FREED_WRITTEN_OVER, 1);
    }
}

/// Report data: the most submissions and frames a hold lasted since the
/// last report, and the holds now.
#[cfg(feature = "diagnostics")]
pub(super) fn hold_summary() -> (u64, u64, u64) {
    let [submissions, frames] = HOLD_LONGEST.each_ref().map(|n| n.swap(0, Relaxed));
    (submissions, frames, HOLDS.len.load(Relaxed))
}

/// Report data: slots lingering on a released texture now.
#[cfg(feature = "diagnostics")]
pub(super) fn lingering_now() -> u64 {
    LINGER_COUNT.load(Relaxed)
}

/// Report data: the most submissions and frames a freed slot was kept
/// since the last report, and the slots kept now.
#[cfg(feature = "diagnostics")]
pub(super) fn freed_summary() -> (u64, u64, usize) {
    let [submissions, frames] = KEPT_LONGEST.each_ref().map(|n| n.swap(0, Relaxed));
    (submissions, frames, KEPT.lock().len())
}
