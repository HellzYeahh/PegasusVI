//! The registry: textures the title placed in memory (by start address)
//! and mip handles' textures (by handle), the slots that show them, and
//! the events that change them.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use super::View;
use super::hosted::RegistryTexture;
use super::shape::{LevelShape, shape};
use super::tally::*;
use super::upload::{Deferred, hand_to_reader, with_queue};

/// A view's resource description word 0 for a buffer.
const BUFFER: u32 = 1;

/// The address a placed view's words name (words 10 and 11).
pub(super) fn address(words: &[u32; 16]) -> u64 {
    u64::from(words[11]) << 32 | u64::from(words[10])
}

/// The two word blocks of a view of title memory with no resource object:
/// the resource description (14 words) and the view (16 words). Every
/// derived value is computed on demand, so a caller that returns early pays
/// for nothing it did not read.
#[derive(Clone, Copy)]
struct Placement<'v> {
    desc: &'v [u32; 14],
    words: &'v [u32; 16],
}

impl<'v> Placement<'v> {
    /// A shader view (not unordered access) of placed memory.
    fn shader(view: &'v View) -> Option<Self> {
        match view {
            View::Placed(false, desc, words) => Some(Self { desc, words }),
            _ => None,
        }
    }

    /// A shader view of a placed texture, buffers excluded.
    fn shader_texture(view: &'v View) -> Option<Self> {
        Self::shader(view).filter(|p| p.desc[0] != BUFFER)
    }

    /// Any placed view, shader or unordered access.
    fn any(view: &'v View) -> Option<Self> {
        match view {
            View::Placed(_, desc, words) => Some(Self { desc, words }),
            _ => None,
        }
    }

    fn start(self) -> u64 {
        address(self.words)
    }

    fn desc_key(self) -> [u32; 14] {
        crate::resource::placed_desc_key(self.desc)
    }

    fn first_level(self) -> u32 {
        crate::resource::first_mip(self.words)
    }

    /// The first ten view words, the part a host view is made from.
    fn view_words(self) -> [u32; 10] {
        std::array::from_fn(|i| self.words[i])
    }
}

/// Whether `candidate` belongs to the registry: a shader view of a texture placed
/// where no texture object lies, or of a mip handle (`crate::mips`).
pub(crate) fn takes(candidate: &View) -> bool {
    Placement::shader_texture(candidate).is_some_and(|p| {
        let start = p.start();
        crate::mips::is_handle(start) || crate::resource::object_at(start).is_none()
    })
}

/// How an event found the registry at its address: nothing, the same
/// description at other levels, another description, the same description
/// and levels.
pub(super) const NEW: usize = 0;
pub(super) const LEVELS: usize = 1;
pub(super) const OTHER: usize = 2;
pub(super) const AGAIN: usize = 3;

/// Events numbered in order: an entry keeps its last event's number, so a
/// doubt about it is settled by any later event at its address.
static NEXT_EVENT: AtomicU64 = AtomicU64::new(1);

/// The view a slot's host slot was made from while it shows a registry
/// texture: its address, resource description key and view words.
pub(super) struct Shown {
    pub(super) address: u64,
    pub(super) key: [u32; 14],
    pub(super) view: [u32; 10],
}

/// A registry texture at a start (an address or a mip handle).
pub(super) struct Entry {
    pub(super) key: [u32; 14],
    /// First level shown by its latest event.
    pub(super) first: u32,
    /// Its last event's number and kind ([`NEW`] and the others).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) serial: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) kind: usize,
    pub(super) shape: Arc<LevelShape>,
    pub(super) hosted: Arc<RegistryTexture>,
    /// For the check: the hash of the bytes its last upload read, and its
    /// last event's frame.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) hash: Option<blake3::Hash>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) frame: u64,
    /// With the check: the title's return chain at its last event.
    #[cfg(feature = "diagnostics")]
    pub(super) chain: [u64; crate::writers::CHAIN_DEPTH],
}

/// What an event leaves on the entry it makes or refills: its number, kind
/// and frame, and with the check the title's return chain at the event.
#[derive(Clone, Copy)]
struct LastEvent {
    number: u64,
    event_kind: usize,
    at_frame: u64,
    #[cfg(feature = "diagnostics")]
    return_chain: [u64; crate::writers::CHAIN_DEPTH],
}

impl LastEvent {
    /// Event `number` of `event_kind`, in the current frame. With the check,
    /// `with_chain` asks for the title's return chain as well.
    fn now(number: u64, event_kind: usize, _with_chain: bool) -> LastEvent {
        LastEvent {
            number,
            event_kind,
            at_frame: crate::frame::frame_index(),
            #[cfg(feature = "diagnostics")]
            return_chain: if _with_chain && super::hash_checks_on() {
                crate::writers::caller_chain()
            } else {
                Default::default()
            },
        }
    }

    /// A new entry carrying this event, with no upload hashed yet.
    fn entry(
        self,
        desc_key: [u32; 14],
        first: u32,
        levels: Arc<LevelShape>,
        texture: Arc<RegistryTexture>,
    ) -> Entry {
        Entry {
            key: desc_key,
            first,
            shape: levels,
            hosted: texture,
            hash: None,
            serial: self.number,
            kind: self.event_kind,
            frame: self.at_frame,
            #[cfg(feature = "diagnostics")]
            chain: self.return_chain,
        }
    }

    /// An entry refilled by this event: its last upload's hash no longer
    /// holds, and the event is now its last.
    fn restamp(self, onto: &mut Entry) {
        onto.hash = None;
        onto.frame = self.at_frame;
        onto.serial = self.number;
        onto.kind = self.event_kind;
        #[cfg(feature = "diagnostics")]
        {
            onto.chain = self.return_chain;
        }
    }
}

/// Another upload of `entry`'s levels from title memory at `start`, counted
/// on its texture as queued.
fn upload_again(entry: &Entry, start: u64) -> Arc<Deferred> {
    entry.hosted.one_more_queued();
    Deferred::new(entry.hosted.clone(), entry.shape.clone(), start)
}

/// Every entry in `entries` stops holding its texture.
fn let_go(entries: &[Entry]) {
    for gone in entries {
        gone.hosted.leave();
    }
}

#[derive(Default)]
pub(super) struct Placements {
    pub(super) entries: BTreeMap<u64, Entry>,
    /// Slots whose host slot shows a registry texture: the view each was
    /// made from, and per address the slots with their textures.
    pub(super) by_handle: BTreeMap<u64, Shown>,
    pub(super) by_address: BTreeMap<u64, Vec<(u64, Arc<RegistryTexture>)>>,
    /// Slots whose record a texture event wrote (device 0x230 through
    /// [`placed`]: the title's own slot of the texture), with that record's
    /// key (`descriptor::record_key`). A record copied into a slot is not
    /// the slot's own (`super::hold`).
    pub(super) written: BTreeMap<u64, u64>,
    /// Slots still showing a texture whose memory was released
    /// ([`release`]), with the view and texture, until remade or nulled
    /// (`super::linger`): the console's slot names the old memory until
    /// the title rewrites it.
    pub(super) lingering: BTreeMap<u64, (Shown, Arc<RegistryTexture>)>,
    /// Per mip handle, in exchange order: entries queued behind the
    /// handle's entry until a drain has sent their copies
    /// (see [`handle_shows`] and [`handle_sent`]).
    pub(super) waiting: BTreeMap<u64, Vec<Entry>>,
    /// Slots whose mirror hit `NoTexture::HandleUnfilled` for a mip handle
    /// before its first `handle_shows`; drained and remade by `Host::mips_send`
    /// once the handle's texture lands so bindless slots never stay null.
    pub(super) awaiting_handle: BTreeMap<u64, Vec<u64>>,
    pub(super) slot_awaiting: BTreeMap<u64, u64>,
    /// Where the check carries on.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) cursor: u64,
}

impl Placements {
    /// Removes `slot` from any pending `HandleUnfilled` wake list.
    pub(super) fn forget_awaiting(&mut self, slot: u64) {
        let Some(handle) = self.slot_awaiting.remove(&slot) else {
            return;
        };
        if let Some(list) = self.awaiting_handle.get_mut(&handle) {
            list.retain(|&other| other != slot);
            if list.is_empty() {
                self.awaiting_handle.remove(&handle);
            }
        }
    }

    /// Registers `slot` to be remade once mip `handle` lands its first texture.
    fn await_handle(&mut self, slot: u64, handle: u64) {
        self.forget_awaiting(slot);
        self.slot_awaiting.insert(slot, handle);
        let list = self.awaiting_handle.entry(handle).or_default();
        if !list.contains(&slot) {
            list.push(slot);
        }
    }

    /// Slot `slot` is made from `view`, of the texture `found` has, or
    /// shows nothing of the registry.
    pub(super) fn show(&mut self, slot: u64, view: &View, found: &RegistryAnswer) {
        self.forget_slot(slot);
        let Ok((shown_texture, _)) = &found.texture else {
            if matches!(found.texture, Err(NoTexture::HandleUnfilled))
                && let Some(placement) = Placement::any(view)
            {
                self.await_handle(slot, placement.start());
            }
            return;
        };
        let Some(placement) = Placement::any(view) else {
            return;
        };
        let start = placement.start();
        let record = Shown {
            address: start,
            key: placement.desc_key(),
            view: placement.view_words(),
        };
        self.by_handle.insert(slot, record);
        let showing = self.by_address.entry(start).or_default();
        showing.push((slot, Arc::clone(shown_texture)));
    }

    /// Slot `slot` shows no active/lingering registry texture (preserves any
    /// `HandleUnfilled` wake registration just noted by [`Self::show`]).
    pub(super) fn forget_shown_only(&mut self, slot: u64) {
        self.lingering.remove(&slot);
        let Some(Shown { address: start, .. }) = self.by_handle.remove(&slot) else {
            return;
        };
        let Some(list) = self.by_address.get_mut(&start) else {
            return;
        };
        list.retain(|(other, _)| *other != slot);
        if list.is_empty() {
            self.by_address.remove(&start);
        }
    }

    /// Slot `slot` shows nothing of the registry, released or awaiting a handle.
    pub(super) fn forget_slot(&mut self, slot: u64) {
        self.forget_shown_only(slot);
        self.forget_awaiting(slot);
    }

    /// Puts `entry` at `start`; an entry it replaces lets go of its texture.
    fn install(&mut self, start: u64, entry: Entry) {
        if let Some(previous) = self.entries.insert(start, entry) {
            previous.hosted.leave();
        }
    }

    /// No entry at `at` after an event that makes none (the address's last
    /// view write): the staged views of views written there end
    /// (via `crate::descriptor::stage::entries_left`).
    pub(super) fn unplace(&mut self, at: u64) {
        self.remove_entry(at);
        crate::descriptor::stage::entries_left(at, at + 1);
    }

    /// The entry at `at` goes, with any queued behind it.
    fn remove_entry(&mut self, at: u64) {
        if let Some(gone) = self.entries.remove(&at) {
            gone.hosted.leave();
        }
        if let Some(behind) = self.waiting.remove(&at) {
            let_go(&behind);
        }
    }

    /// The start of the entry beginning below `from` whose shown levels
    /// reach into `[from, to)`, if there is one.
    fn reaching_into(&self, from: u64, to: u64) -> Option<u64> {
        let (&below, entry) = self.entries.range(..from).next_back()?;
        entry.shape.meets(below, from, to).then_some(below)
    }

    /// Starts of the entries whose shown levels touch `[from, to)`.
    pub(super) fn meeting(&self, from: u64, to: u64) -> Vec<u64> {
        let inside = self.entries.range(from..to).map(|(&start, _)| start);
        self.reaching_into(from, to)
            .into_iter()
            .chain(inside)
            .collect()
    }
}

static PLACEMENTS: Mutex<Option<Placements>> = Mutex::new(None);

/// Runs `work` on the registry under its lock. The guard lives only for the
/// closure, never through a caller's loop or match.
pub(super) fn with_placements<R>(work: impl FnOnce(&mut Placements) -> R) -> R {
    let mut book = PLACEMENTS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    work(book.get_or_insert_default())
}

/// Serialises events: each one's registry decision, texture and upload.
static ONE_EVENT: Mutex<()> = Mutex::new(());

/// The entry at `at` changed owner or went: a staged view of it
/// (`crate::descriptor::stage`) is rebuilt when next used.
pub(super) fn restage(at: u64) {
    crate::descriptor::stage::changed(at, at + 1);
}

/// An event at `at` made no entry: whatever was there goes.
fn no_entry(at: u64) {
    with_placements(|book| book.unplace(at));
    restage(at);
}

/// Device method 0x230 wrote `written`, a texture view the registry takes
/// [`takes`]): the levels it shows go up into a host texture described
/// for them, or into the entry's own when the description and first level
/// are unchanged. Called before the record is written, so a copy of the
/// record finds the entry. The bytes are read after the call (`Deferred`): the
/// title leaves the memory a view names untouched until it releases it.
pub(crate) fn placed(written: &View) {
    let Some(placement) = Placement::shader(written) else {
        return;
    };
    // (Thousands a second while the title streams; long frames in the
    // profile are runs of these.)
    let _zone = pegasus_tracy::zone!("texture events: a view placed");
    let _one = ONE_EVENT.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let at = placement.start();
    // A mip slot's texture object before its first levels has no memory
    // (`tex_mip_slot_texture_create_unplaced` 0x14501F1A0 views address 0,
    // 15 levels, 4095 slices). The title reads it only after the swap-in
    // gives it a handle and rewrites the view; until then its slot is null.
    if at == 0 {
        add(ADDRESS_ZERO, 1);
        return;
    }
    // A handle's views are `crate::mips::view`'s.
    if crate::mips::is_handle(at) {
        return;
    }
    // A loaded texture of a resource chunk lives at a handle: a view inside
    // a resource chunk is counted (`crate::mips::arena_texture`, expected
    // never) and served as any other.
    if crate::pager::in_arena(at as usize, 1) {
        crate::mips::arena_texture(at, true, placement.desc);
    }
    let desc_key = placement.desc_key();
    let first = placement.first_level();
    let serial = NEXT_EVENT.fetch_add(1, Relaxed);
    let Some(levels) = shape(&desc_key, first, false) else {
        add(UNKNOWN_LAYOUT, 1);
        no_entry(at);
        return;
    };
    let reach = at + levels.shown_bytes().max(1);
    let (kind, own, overlapped) = with_placements(|book| {
        let (kind, own) = book.judge(at, &desc_key, first);
        // Other entries this event's range touches, with their events.
        let overlapped = book.overlapping(at, reach);
        if !overlapped.is_empty() {
            add(EVENTS_OVERLAPPING, 1);
        }
        (kind, own, overlapped)
    });
    add(PLACED_BY_KIND + kind, 1);
    // The entry's own texture is refilled; otherwise one is described here
    // and created by whoever first needs it (`RegistryTexture`).
    let (target, fresh) = match own {
        Some(same) => (same, false),
        None => match RegistryTexture::describe(&levels, kind) {
            Some(described) => (Arc::new(described), true),
            None => {
                add(HOST_REFUSED, 1);
                no_entry(at);
                return;
            }
        },
    };
    if levels.plan(target.host_description()).is_none() {
        add(HOST_REFUSED, 1);
        no_entry(at);
        return;
    }
    let last_event = LastEvent::now(serial, kind, true);
    with_placements(|book| {
        if fresh {
            target.enter();
            book.install(
                at,
                last_event.entry(desc_key, first, levels.clone(), target.clone()),
            );
            restage(at);
        } else if let Some(current) = book.entries.get_mut(&at)
            && Arc::ptr_eq(&current.hosted, &target)
        {
            last_event.restamp(current);
        }
        // Each overlap is followed until one side has a later event or
        // goes; so are shown levels found absent at the read.
        #[cfg(feature = "diagnostics")]
        for &other in &overlapped {
            let this_event = Some((at, serial));
            let no_note = String::new();
            super::doubts::follow(
                super::doubts::OVERLAP,
                other,
                this_event,
                last_event.at_frame,
                no_note,
            );
        }
        // Queued under the registry's lock: the queue keeps the registry's
        // order.
        target.one_more_queued();
        let upload = Deferred::new(target, levels, at);
        with_queue(|q| q.enqueue(upload.clone(), last_event.at_frame));
        let _zone = pegasus_tracy::zone!("texture events: the placement handed to the reader");
        hand_to_reader(&upload);
    });
    #[cfg(not(feature = "diagnostics"))]
    drop(overlapped);
    #[cfg(feature = "diagnostics")]
    add(EVENT_MICROS, began.elapsed().as_micros() as u64);
}

impl Placements {
    /// How an event of description `desc_key` from level `first` finds the
    /// entry at `at` ([`NEW`] and the others), and the entry's texture when
    /// the event only refills it.
    fn judge(
        &self,
        at: u64,
        desc_key: &[u32; 14],
        first: u32,
    ) -> (usize, Option<Arc<RegistryTexture>>) {
        let Some(current) = self.entries.get(&at) else {
            return (NEW, None);
        };
        if current.key != *desc_key {
            (OTHER, None)
        } else if current.first != first {
            (LEVELS, None)
        } else {
            (AGAIN, Some(Arc::clone(&current.hosted)))
        }
    }

    /// The other entries that `[at, reach)` touches, each with its last
    /// event's number.
    fn overlapping(&self, at: u64, reach: u64) -> Vec<(u64, u64)> {
        let mut marks = Vec::new();
        for start in self.meeting(at, reach) {
            if start == at {
                continue;
            }
            if let Some(other) = self.entries.get(&start) {
                marks.push((start, other.serial));
            }
        }
        marks
    }
}

/// An event's record, key `key` (as `crate::descriptor::host`
/// `HostHeap::mirror` reads it), is about to be written at `slot`: the
/// title's own slot of the texture (`super::hold`). Noted under the lock
/// every making holds over its read of the record and its judgement
/// (`crate::descriptor` `event_record`), so a making that reads the record
/// finds the note, and one that read it before finds the note before.
pub(crate) fn slot_writing(slot: u64, key: u64) {
    with_placements(|book| book.written.insert(slot, key));
}

/// The record of an event was written at `slot`: the slot is made at the
/// next drain, after the event's copy.
pub(crate) fn slot_written(slot: u64) {
    with_queue(|q| q.push_mirror(slot));
}

/// A placed texture view left to the texture object at its address at its
/// 0x230 call (counted by the object's kind).
pub(crate) fn left(written: &View) {
    let Some(placement) = Placement::shader_texture(written) else {
        return;
    };
    use crate::resource::ObjectThere;
    let bucket = match crate::resource::object_at(placement.start()) {
        Some(ObjectThere::HostTarget) => LEFT_TO_HOST_TARGET,
        Some(ObjectThere::TitleObject) => LEFT_TO_TITLE_OBJECT,
        None => return,
    };
    add(bucket, 1);
}

/// The reason [`lookup`] has no host texture for a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoTexture {
    /// Nothing registered at the view's address.
    NothingThere,
    /// An entry of another description, or a view that is not of levels.
    Other,
    /// The view names address 0: a mip slot's texture before its memory.
    AddressZero,
    /// A mip handle with no texture yet: its creation view, written before
    /// its reads (`crate::mips`).
    HandleUnfilled,
}

/// A registry record's host texture and view words, or why there are none.
pub(crate) type Served = Result<(Arc<RegistryTexture>, [u32; 10]), NoTexture>;

/// What the registry has for a record ([`find`]): the texture and view
/// words, or why not. Counted when a slot or view is made of it
/// ([`RegistryAnswer::take`]), not when it is only judged (`super::hold`).
pub(crate) struct RegistryAnswer {
    pub(super) texture: Served,
    /// The counts bumped when it is taken: the level-moved count if the
    /// view's first level differs from the entry's, then the miss's count.
    on_take: [Option<usize>; 2],
}

impl RegistryAnswer {
    pub(super) fn miss(why: NoTexture, counted_as: Option<usize>) -> RegistryAnswer {
        RegistryAnswer {
            texture: Err(why),
            on_take: [None, counted_as],
        }
    }

    /// The texture and view words, counted.
    pub(crate) fn take(self) -> Served {
        let RegistryAnswer { texture, on_take } = self;
        for bucket in on_take.into_iter().flatten() {
            add(bucket, 1);
        }
        texture
    }
}

/// [`lookup`] on the registry as it stands, under its lock.
pub(super) fn find(book: &Placements, view: &View) -> RegistryAnswer {
    let Some(placement) = Placement::shader(view) else {
        return RegistryAnswer::miss(NoTexture::Other, None);
    };
    let start = placement.start();
    if start == 0 {
        return RegistryAnswer::miss(NoTexture::AddressZero, None);
    }
    let desc_key = placement.desc_key();
    let Some(entry) = book.entries.get(&start) else {
        let (why, counter) = if crate::mips::is_handle(start) {
            (NoTexture::HandleUnfilled, HANDLE_UNFILLED)
        } else {
            (NoTexture::NothingThere, MISS_NO_ENTRY)
        };
        return RegistryAnswer::miss(why, Some(counter));
    };
    if entry.key != desc_key {
        return RegistryAnswer::miss(NoTexture::Other, Some(MISS_OTHER_DESC));
    }
    let moved = (entry.first != placement.first_level()).then_some(LEVEL_CLAMPED);
    let mut host_words = placement.view_words();
    let (top, first_read) = entry.shape.top_and_first_read();
    let effective_first = entry.hosted.first_populated_level(first_read);
    let held = (effective_first == 0 && top == 0)
        || from_level(
            &mut host_words,
            top,
            effective_first,
            entry.shape.host_levels(),
        );
    let texture = match held {
        true => Ok((Arc::clone(&entry.hosted), host_words)),
        false => Err(NoTexture::Other),
    };
    let missed = (!held).then_some(MISS_OTHER_DESC);
    RegistryAnswer {
        texture,
        on_take: [moved, missed],
    }
}

/// The host texture and view words for a registry record: the entry's at
/// the view's address if it has the view's description, with the view's
/// levels moved onto the host texture's and clamped to those it holds;
/// otherwise why not (counted).
pub(crate) fn lookup(record_view: &View) -> Served {
    let found = with_placements(|book| find(book, record_view));
    let served = found.take();
    // If a draw/slot actively looks up a texture whose deferred upload is still queued
    // behind bulk mip streaming, lend it critical upload priority immediately (lock-free
    // outside `with_placements` to guarantee zero lock inversion).
    if let Ok((ref hosted, _)) = served
        && !hosted.has_drained()
        && hosted.queued.load(Relaxed) > 0
        && let Some(placement) = Placement::shader(record_view)
    {
        crate::texheap::lend_upload(placement.start());
    }
    served
}

/// Which view word holds the minimum LOD clamp, by view dimension (index):
/// 1D, 3D and cube keep it in word 6, 2D in 7, 1D array and cube array in
/// 8, 2D array in 9. Buffers and multisampled views have no levels and
/// none. Every dimension with levels keeps the most detailed level in word
/// 4 and the level count in word 5.
const LOD_CLAMP_WORD: [Option<usize>; 11] = [
    None,
    None,
    Some(6),
    Some(8),
    Some(7),
    Some(9),
    None,
    None,
    Some(6),
    Some(6),
    Some(8),
];

/// Moves a texture view's levels (its words) onto a host texture whose
/// level 0 is title level `top`, which has `count` levels and was filled
/// from title level `first_read` on: the most detailed level and the level
/// count, clamped to the filled levels, and the minimum LOD clamp. False
/// for a view dimension with no levels.
pub(super) fn from_level(words: &mut [u32; 10], top: u32, first_read: u32, count: u32) -> bool {
    let Some(&Some(lod_at)) = LOD_CLAMP_WORD.get(words[1] as usize) else {
        return false;
    };
    let highest = count.max(1) - 1;
    let detailed = words[4];
    let shown_first = detailed.max(first_read).saturating_sub(top).min(highest);
    // All levels (`u32::MAX`) stays all levels.
    if words[5] != u32::MAX {
        let shown_end = detailed.saturating_add(words[5]).saturating_sub(top);
        let room = highest + 1 - shown_first;
        words[5] = shown_end.saturating_sub(shown_first).clamp(1, room);
    }
    words[4] = shown_first;
    let min_lod = f32::from_bits(words[lod_at]) - top as f32;
    words[lod_at] = min_lod.max(0.0).to_bits();
    true
}

/// Diagnostics: whether `record_view`'s entry (same address and
/// description) has drained its first copy; `None` when there is no such
/// entry. Unlike [`lookup`] it counts nothing.
#[cfg(feature = "diagnostics")]
pub(crate) fn peek_ready(record_view: &View) -> Option<bool> {
    let placement = Placement::shader(record_view)?;
    let desc_key = placement.desc_key();
    with_placements(|book| {
        let entry = book.entries.get(&placement.start())?;
        (entry.key == desc_key).then(|| entry.hosted.has_drained())
    })
}

/// Diagnostics: a stage bind reads `bound` (`crate::draw` `readable`): a
/// registry texture with a copy queued and not drained is counted (the copy
/// goes ahead of the bind's submission, so the draw sees it; the count says
/// how often draws land between an event and its drain).
#[cfg(feature = "diagnostics")]
pub(crate) fn picked(bound: &View) {
    let Some(placement) = Placement::shader_texture(bound) else {
        return;
    };
    let desc_key = placement.desc_key();
    let state = with_placements(|book| {
        let entry = book.entries.get(&placement.start())?;
        if entry.key != desc_key {
            return None;
        }
        bound_levels(placement, entry);
        Some((
            entry.hosted.queued.load(Relaxed),
            entry.hosted.has_drained(),
        ))
    });
    if let Some((queued, ready)) = state {
        pick(queued, ready);
    }
}

/// Diagnostics: a stage binds the view `placement` of `entry`: its levels
/// against those its host texture has bytes for (`crate::texlevels`).
#[cfg(feature = "diagnostics")]
fn bound_levels(placement: Placement<'_>, entry: &Entry) {
    use crate::texlevels as levels;
    let level_total = entry.shape.layout().desc.mips;
    let first = placement.first_level();
    let end = if placement.words[5] == u32::MAX {
        level_total
    } else {
        first.saturating_add(placement.words[5]).min(level_total)
    };
    let held_from = entry.shape.first_read();
    let read_from = entry.hosted.present.load(Relaxed);
    let finding = if read_from == levels::NEVER_READ {
        match entry.hosted.has_drained() {
            true => levels::NEVER,
            false => levels::NOT_DRAINED,
        }
    } else if read_from > first.max(held_from) {
        levels::MISSING
    } else {
        match entry.hosted.has_drained() {
            true => levels::FULL,
            false => levels::NOT_DRAINED,
        }
    };
    let describe = || {
        let (w, h, layer_count, level_count, format) =
            crate::resource::ResourceDesc::brief_of(&entry.key);
        levels::TexKey {
            addr: placement.start(),
            size: entry.shape.shown_bytes(),
            wide: w,
            high: h,
            layers: layer_count,
            levels: level_count,
            dxgi: format,
            in_registry: true,
        }
    };
    let below_held = first < held_from;
    levels::bound(
        finding,
        below_held,
        describe,
        (first, end),
        held_from,
        read_from,
    );
}

/// The title returned the placed chunk `[chunk, chunk + chunk_len)` (window B) to
/// the pager (`crate::streamed::released`).
pub(crate) fn released(chunk: usize, chunk_len: usize) {
    release(chunk as u64, chunk_len as u64, CHUNK_RELEASES);
}

/// GPU memory `[gpu_at, gpu_at + bytes)` of the streaming allocator's arena went back
/// (`crate::pager`: a release of GPU chunks, or the mip code's unmap).
/// Called with the allocator's lock held: this takes the staged views'
/// lock, then two of its own, and calls nothing else.
pub fn unmapped(gpu_at: usize, bytes: usize) {
    release(gpu_at as u64, bytes as u64, PAGER_UNMAPS);
}

/// `crate::mips::release` let go of mip handle `mip_handle`: its
/// entry goes, and the slots showing its texture show a released texture
/// from here on (`super::linger`).
pub(crate) fn handle_released(mip_handle: u64) {
    release(mip_handle, 1, HANDLES_RELEASED);
}

impl Placements {
    /// Every entry starting in `[from, to)` goes, with those queued behind
    /// it; a staged view of each is rebuilt when next used. Returns how
    /// many went.
    fn remove_range(&mut self, from: u64, to: u64) -> u64 {
        let starts: Vec<u64> = self
            .entries
            .range(from..to)
            .map(|(&start, _)| start)
            .collect();
        for &start in &starts {
            self.remove_entry(start);
            restage(start);
        }
        starts.len() as u64
    }

    /// Slots showing a texture placed in `[from, to)` stop being listed by
    /// address; those made from a view keep it as a lingering view. Returns
    /// every such slot with its texture, to be unbound at the next drain.
    fn unshow_range(&mut self, from: u64, to: u64) -> Vec<(u64, Arc<RegistryTexture>)> {
        let awaiting_addrs: Vec<u64> = self
            .awaiting_handle
            .range(from..to)
            .map(|(&start, _)| start)
            .collect();
        for start in awaiting_addrs {
            if let Some(slots) = self.awaiting_handle.remove(&start) {
                for slot in slots {
                    self.slot_awaiting.remove(&slot);
                }
            }
        }
        let addresses: Vec<u64> = self
            .by_address
            .range(from..to)
            .map(|(&start, _)| start)
            .collect();
        let mut to_unbind = Vec::new();
        for start in addresses {
            let showing = self.by_address.remove(&start).unwrap_or_default();
            for (slot, shown_texture) in showing {
                if let Some(made_from) = self.by_handle.remove(&slot) {
                    self.lingering
                        .insert(slot, (made_from, Arc::clone(&shown_texture)));
                }
                to_unbind.push((slot, shown_texture));
            }
        }
        to_unbind
    }
}

/// `[from, from + len)` holds no texture any more: entries starting there
/// go, their queued uploads are dropped, and slots showing textures of the
/// range show released textures from the next drain (`super::linger`).
/// Returns how many entries went.
fn release(from: u64, len: u64, cause: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    add(cause, 1);
    let end = from.saturating_add(len);
    // Every staged view written in the range ends, entry or not.
    crate::descriptor::stage::entries_left(from, end);
    with_placements(|book| {
        let gone = book.remove_range(from, end);
        add(ENTRIES_GONE, gone);
        if book.reaching_into(from, end).is_some() {
            add(GONE_REACHING_IN, 1);
        }
        let slots_out = book.unshow_range(from, end);
        with_queue(|queue| {
            // Before the memory goes: a read of it still running is thrown
            // away (`read_late`), and none starts.
            queue.drop_uploads_in(from, end);
            queue.extend_unbind(slots_out);
        });
        gone
    })
}

/// The layer itself wrote title memory `[written_at, written_at + len)`
/// (`crate::watch::writing`): each entry it touches is counted and uploaded
/// again at the next drain. `written_at` may be the pager's CPU window.
pub(crate) fn ours(written_at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let cpu_alias = crate::streamed::alias(written_at);
    for window in [Some(written_at), cpu_alias].into_iter().flatten() {
        let lo = window as u64;
        let hi = lo.saturating_add(len as u64);
        with_placements(|book| {
            let touched = book.meeting(lo, hi);
            if touched.is_empty() {
                return;
            }
            with_queue(|queue| {
                for start in touched {
                    let Some(entry) = book.entries.get(&start) else {
                        continue;
                    };
                    add(SELF_WRITES, 1);
                    // Followed until the entry has a later event or goes.
                    #[cfg(feature = "diagnostics")]
                    super::doubts::follow(
                        super::doubts::OWN_WRITE,
                        (start, entry.serial),
                        None,
                        crate::frame::frame_index(),
                        format!("write {lo:#x}+{:#x}", hi - lo),
                    );
                    // Read at the drain, after the write.
                    queue.enqueue(upload_again(entry, start), crate::frame::frame_index());
                }
            });
        });
    }
}

/// The mip handle `handle` (`crate::mips`) shows `texture`, of `levels`, of
/// description `desc_key` from title level `first` down, from now on (the
/// exchange is queued after the texture's copies under the ops queue's
/// lock). `texture` may already be another handle's entry, or a kept texture
/// coming back (`crate::mips`): it enters the registry again.
///
/// A storage worker exchanges at any time, a drain's moment included: after
/// the drain took the queued ops (`Host::mips_send`) the new copies go
/// ahead of the next submission, not this one, and a slot this drain made
/// of it would be read unfilled by this submission's lists. So a texture no
/// drain has sent ([`RegistryTexture::set_sent`]) does not replace the entry: it is
/// queued behind it, and makings keep showing the entry's texture until the
/// drain that sends the new copies promotes it ([`handle_sent`]) and remakes
/// the handle's slots under `super::hold`. A texture already sent replaces
/// the entry at once and passes over any queued; so does the first texture
/// of a handle with no entry. Either way a staged view of the handle is
/// remade at its next use.
pub(crate) fn handle_shows(
    handle: u64,
    desc_key: [u32; 14],
    first: u32,
    levels: Arc<LevelShape>,
    texture: Arc<RegistryTexture>,
) {
    let last_event = LastEvent::now(NEXT_EVENT.fetch_add(1, Relaxed), LEVELS, false);
    let took_over = with_placements(|book| {
        let unsent = texture.sent_in.load(Relaxed) == 0;
        let behind = unsent && book.entries.contains_key(&handle);
        texture.enter();
        let incoming = last_event.entry(desc_key, first, levels, texture);
        if behind {
            book.waiting.entry(handle).or_default().push(incoming);
            add(HANDLE_QUEUED_BEHIND, 1);
            return false;
        }
        book.install(handle, incoming);
        if let Some(passed_over) = book.waiting.remove(&handle) {
            add(HANDLE_SKIPPED, passed_over.len() as u64);
            let_go(&passed_over);
        }
        true
    });
    if took_over {
        restage(handle);
    }
}

impl Placements {
    /// `sent`, queued behind `handle`'s entry, has had its copies sent: it
    /// becomes the entry, and those queued before it are passed over.
    /// False when it was not queued there, or the handle has no entry.
    fn promote(&mut self, handle: u64, sent: &Arc<RegistryTexture>) -> bool {
        let Some(line) = self.waiting.get_mut(&handle) else {
            return false;
        };
        let Some(at) = line
            .iter()
            .position(|queued| Arc::ptr_eq(&queued.hosted, sent))
        else {
            return false;
        };
        let mut passed: Vec<Entry> = line.drain(..=at).collect();
        if line.is_empty() {
            self.waiting.remove(&handle);
        }
        let Some(promoted) = passed.pop() else {
            return false;
        };
        add(HANDLE_SKIPPED, passed.len() as u64);
        let_go(&passed);
        // The handle's entry only goes at its release, taking those queued.
        let Some(current) = self.entries.get_mut(&handle) else {
            promoted.hosted.leave();
            return false;
        };
        let replaced = std::mem::replace(current, promoted);
        replaced.hosted.leave();
        add(HANDLE_PROMOTED, 1);
        true
    }
}

/// A drain sent `sent`'s copies ahead of its submission (`Host::mips_send`,
/// after [`RegistryTexture::set_sent`], before it remakes the handle's slots): if it
/// is queued behind `handle`'s entry it becomes the entry, and those queued
/// before it, never shown, are passed over. Any queued after it stay for
/// the drain that sends them.
pub(crate) fn handle_sent(handle: u64, sent: &Arc<RegistryTexture>) {
    if with_placements(|book| book.promote(handle, sent)) {
        restage(handle);
    }
}

/// The slots whose host slot shows a texture of the entry at `start` (a mip
/// handle's, `crate::mips`), plus any slots that hit `NoTexture::HandleUnfilled`
/// while awaiting that handle's first texture.
pub(crate) fn slots_showing(start: u64) -> Vec<u64> {
    with_placements(|book| {
        let mut slots: Vec<u64> = match book.by_address.get(&start) {
            Some(showing) => showing.iter().map(|&(slot, _)| slot).collect(),
            None => Vec::new(),
        };
        if let Some(awaiting) = book.awaiting_handle.remove(&start) {
            for slot in awaiting {
                book.slot_awaiting.remove(&slot);
                if !slots.contains(&slot) {
                    slots.push(slot);
                }
            }
        }
        slots
    })
}

/// The textures the title placed in `[from, from + span)` (a resource chunk
/// arena's line of the allocator; mip textures live at handles): how many,
/// the bytes they read there, and the bytes of the whole 4 KiB pages inside
/// them, textures that touch or overlap taken together.
pub(crate) fn placed_in(from: u64, span: u64) -> (u64, u64, u64) {
    const PAGE_BYTES: u64 = 0x1000;
    // Whole pages inside `[lo, hi)`.
    let whole_pages =
        |lo: u64, hi: u64| (hi & !(PAGE_BYTES - 1)).saturating_sub(lo.next_multiple_of(PAGE_BYTES));
    with_placements(|book| {
        let mut found = 0u64;
        let mut read = 0u64;
        let mut paged = 0u64;
        // The run of touching or overlapping textures being gathered.
        let mut open_run: Option<(u64, u64)> = None;
        for (&start, entry) in book.entries.range(from..from.saturating_add(span)) {
            let size = entry.shape.read_span() as u64;
            found += 1;
            read += size;
            let end = start + size;
            match &mut open_run {
                Some((_, run_end)) if start <= *run_end => *run_end = (*run_end).max(end),
                Some((run_start, run_end)) => {
                    paged += whole_pages(*run_start, *run_end);
                    open_run = Some((start, end));
                }
                None => open_run = Some((start, end)),
            }
        }
        if let Some((run_start, run_end)) = open_run {
            paged += whole_pages(run_start, run_end);
        }
        (found, read, paged)
    })
}

/// Report data: entries in the registry and slots showing them.
#[cfg(feature = "diagnostics")]
pub(super) fn registry_size() -> (usize, usize) {
    with_placements(|book| (book.entries.len(), book.by_handle.len()))
}

/// Report data: mip handle textures queued behind their entries.
#[cfg(feature = "diagnostics")]
pub(super) fn handles_waiting() -> usize {
    with_placements(|book| book.waiting.values().map(Vec::len).sum())
}

#[cfg(test)]
mod unfilled_wake_tests {
    use super::*;

    fn placed_view_for_handle(handle: u64) -> View {
        let mut tex = [0u32; 14];
        tex[0] = 3;
        tex[4] = 64;
        tex[6] = 64;
        tex[7] = 1 | (3 << 16);
        tex[8] = 28;
        tex[9] = 1;
        let mut words = [0u32; 16];
        words[0] = 28;
        words[1] = 4; // Texture2D
        words[5] = 3;
        words[10] = handle as u32;
        words[11] = (handle >> 32) as u32;
        View::Placed(false, tex, words)
    }

    #[test]
    fn unfilled_handle_slot_wakes_on_slots_showing_and_cleans_up_on_release() {
        let handle = crate::mips::HANDLE | 0x0001_0000_0000_0042;
        let slot = 0x7000_1234u64;
        let view = placed_view_for_handle(handle);
        let mut book = Placements::default();

        // Mirror hits HandleUnfilled: slot must be registered in awaiting_handle.
        let ans = find(&book, &view);
        assert!(matches!(ans.texture, Err(NoTexture::HandleUnfilled)));
        book.show(slot, &view, &ans);
        assert_eq!(book.slot_awaiting.get(&slot), Some(&handle));
        assert_eq!(
            book.awaiting_handle.get(&handle).map(Vec::as_slice),
            Some(&[slot][..])
        );

        // `forget_shown_only` (called by `unshown`) preserves the pending wake registration.
        book.forget_shown_only(slot);
        assert_eq!(book.slot_awaiting.get(&slot), Some(&handle));

        // `unshow_range` (called on `handle_released`) clears pending wakes with zero leak.
        let _ = book.unshow_range(handle, handle + 1);
        assert!(book.slot_awaiting.is_empty());
        assert!(book.awaiting_handle.is_empty());

        // Re-register and verify `forget_slot` (called on `not_shown` / `slot_freed`) clears it.
        let ans2 = find(&book, &view);
        book.show(slot, &view, &ans2);
        assert_eq!(book.slot_awaiting.get(&slot), Some(&handle));
        book.forget_slot(slot);
        assert!(book.slot_awaiting.is_empty());
        assert!(book.awaiting_handle.is_empty());
    }
}
