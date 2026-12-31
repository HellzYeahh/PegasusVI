//! The word of one entry of a table's list, and the list-owned resources a
//! word may need: single dynamic slots and room in the scratch memory.

use pegasus_shader::ResourceType;
use windows::core::Interface;

use super::constants::{self, ConstSource};
use super::marks::{Ready, Sight, sighted};
use super::readable::{lasts_of, readable};
use super::{Keeps, Walk, WordKind};
use crate::descriptor::View;
use crate::descriptor::host::HostHeap;
use crate::descriptor::stage::{self, FoundBy};
use crate::draw::{KeptAlive, State};
use crate::host::HostList;
use crate::{halves, tablefill};

/// Single dynamic slots taken from the heap at a time.
const SINGLES_BATCH: u32 = 16;

/// The report's counters of how list entries were filled (diagnostics
/// builds; nothing otherwise).
#[derive(Clone, Copy)]
enum Filled {
    Staged,
    Constant,
    Single,
    Null,
    OutsideHeap,
    ConstantMade,
}

#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
#[inline(always)]
fn filled(how: Filled) {
    #[cfg(feature = "diagnostics")]
    {
        use crate::descriptor::host::drawstat as ds;
        let at = match how {
            Filled::Staged => ds::LIST_STAGED,
            Filled::Constant => ds::LIST_CONSTANT,
            Filled::Single => ds::LIST_SINGLE,
            Filled::Null => ds::LIST_NULL,
            Filled::OutsideHeap => ds::LIST_ELSEWHERE,
            Filled::ConstantMade => ds::CONSTANTS_MADE,
        };
        ds::add(at, 1);
    }
}

/// Diagnostics: an entry the layout names as constants whose record is
/// another kind of view (the stage reads that slot as raw constants).
#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
#[inline(always)]
fn other_record(class: ResourceType) {
    #[cfg(feature = "diagnostics")]
    {
        use crate::descriptor::host::drawstat as ds;
        ds::add(
            ds::CONSTANTS_OTHER_RECORD,
            u64::from(class == ResourceType::Cbv),
        );
    }
}

/// Diagnostics: a buffer view the stage reads that was left null, counted
/// by why for the stage's program (`crate::nullviews`); `why` as its making
/// noted it, else the last note.
#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
#[inline(always)]
fn null_noted(stage_reads: bool, why: Option<u8>, view: &View) {
    #[cfg(feature = "diagnostics")]
    if stage_reads {
        let why = why.unwrap_or_else(crate::nullviews::last_note);
        crate::nullviews::note(crate::nullviews::buffer_why(why), 0, 0, view);
    }
}

/// What a walk of an entry is given besides the record.
pub(super) struct Ask<'h> {
    pub(super) host: &'h HostHeap,
    pub(super) heap_id: usize,
    /// Staging covers the view heap.
    pub(super) staged: bool,
    /// The layout's class for the entry.
    pub(super) class: ResourceType,
    /// The binding stage reads the entry: its memory is made readable now.
    pub(super) read: bool,
    /// On a walk again, the word the list had when the list owned it: taken
    /// again if the record still asks for that kind of word.
    pub(super) kept: Option<(WordKind, u32)>,
}

impl Ask<'_> {
    fn kept(&self, kind: WordKind) -> Option<u32> {
        match self.kept {
            Some((was, word)) if was == kind => Some(word),
            _ => None,
        }
    }

    /// The walk of a word the list owns, whose work stands as `ready` says.
    fn owned(&self, word: u32, ready: Option<Ready>, kind: WordKind) -> Walk {
        Walk {
            slot_word: word,
            owed: ready.is_none(),
            keeps: lasts_of(ready),
            kind,
        }
    }
}

/// A staged slot's word, owed unless the host list has it ready.
#[inline(always)]
fn shared(word: u32, ready: Option<Keeps>) -> Walk {
    Walk {
        slot_word: word,
        owed: ready.is_none(),
        keeps: ready.unwrap_or(Keeps::Epochs),
        kind: WordKind::Shared,
    }
}

impl State {
    /// The word a table's list holds for an entry whose 32-byte record is
    /// `raw` (decoded as `record`): the host slot of its staged view; a
    /// single slot of the list's own holding the view when staging does not
    /// cover it (or the null view when staging refused it); for a constant
    /// view, the place of its bytes; the null slot for no view. With it,
    /// whether making the memory readable is still owed at the next read,
    /// and how long the work done stands. None only when a single slot is
    /// needed and none is free.
    ///
    /// A staged slot this state's lists already named and the host list has
    /// ready (or that the stage does not read now) costs one load
    /// (`stage::quick`); otherwise the view is taken (found or made, with
    /// nothing held: [`State::staged_hold`] keeps it) and made readable.
    pub(super) fn entry_word(
        &mut self,
        list: &HostList,
        raw: Option<[u32; 8]>,
        record: Option<crate::descriptor::SlotRecord>,
        ask: &Ask<'_>,
        has_snapshot: &mut bool,
    ) -> Option<Walk> {
        let Some(raw) = raw else {
            filled(Filled::Null);
            return Some(Walk::null(ask.host.null_slot()));
        };
        if ask.staged
            && let Some(rec) = &record
            && let Some(walk) = self.seen_before(list, rec, ask)
        {
            return Some(walk);
        }
        #[cfg(feature = "diagnostics")]
        crate::nullviews::forget_note();
        let resolved = match record {
            Some(r) if ask.staged => match stage::take(&r, &self.staged_hold) {
                stage::ListEntry::InStaging(taken) => {
                    return Some(self.staged_word(list, &taken, ask));
                }
                stage::ListEntry::OwnSlot(direct) | stage::ListEntry::ListMade(direct) => {
                    Some(direct)
                }
                stage::ListEntry::HostRefused(view) => {
                    null_noted(ask.read, None, &view);
                    let word = match ask.kept(WordKind::NullOwn) {
                        Some(word) => word,
                        None => {
                            let word = self.single(ask.heap_id, ask.host)?;
                            ask.host.make_null_for(word, &view);
                            word
                        }
                    };
                    let ready = if ask.read {
                        readable(list, ask.class, &view, None)
                    } else {
                        None
                    };
                    filled(Filled::Single);
                    other_record(ask.class);
                    return Some(ask.owned(word, ready, WordKind::NullOwn));
                }
                stage::ListEntry::NullSlot => None,
            },
            _ => {
                let view = crate::descriptor::view_from_words(raw);
                if record.is_some()
                    && view
                        .as_ref()
                        .is_some_and(|v| !matches!(v, View::Constant(..)))
                {
                    filled(Filled::OutsideHeap);
                }
                view
            }
        };
        match resolved {
            Some(View::Constant(address, size)) => {
                self.constant_word(list, address, size, ask, has_snapshot)
            }
            Some(view) => {
                let word = match ask.kept(WordKind::OwnView) {
                    Some(word) => word,
                    None => {
                        let word = self.single(ask.heap_id, ask.host)?;
                        if let Some(resource) = ask.host.make_held(word, &view) {
                            self.alive.push(KeptAlive(resource));
                        }
                        word
                    }
                };
                null_noted(ask.read, None, &view);
                let ready = if ask.read {
                    readable(list, ask.class, &view, None)
                } else {
                    None
                };
                filled(Filled::Single);
                other_record(ask.class);
                Some(ask.owned(word, ready, WordKind::OwnView))
            }
            None => {
                once!(
                    "table entry: the layout names a slot whose record is no view, the null slot stands in"
                );
                filled(Filled::Null);
                Some(Walk::null(ask.host.null_slot()))
            }
        }
    }

    /// The quick path of [`State::entry_word`]: the record's staged slot,
    /// found with one load, was named by this state's lists already and is
    /// ready for the use (or the stage does not read it now).
    #[inline]
    fn seen_before(
        &mut self,
        list: &HostList,
        r: &crate::descriptor::SlotRecord,
        ask: &Ask<'_>,
    ) -> Option<Walk> {
        let quick = stage::quick(r)?;
        let num = stage::numbered(quick.heap_index)?;
        if !self.tables.seen.listed.test(num) {
            return None;
        }
        let ready = self.tables.seen.ready(list, num, ask.class, quick.texture);
        if ready.is_none() && ask.read {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        self.repeat_checked(list, r, ask.read && !quick.texture);
        sighted(if quick.from_record {
            Sight::ByRecord
        } else {
            Sight::Table
        });
        sighted(Sight::SeenAgain);
        filled(Filled::Staged);
        other_record(ask.class);
        Some(shared(quick.heap_index, ready))
    }

    /// The word of a view staging took for the entry: its slot, named in
    /// the host list from now on, made readable if the stage reads it and
    /// marked ready when that answer stands (and its making noted nothing).
    fn staged_word(&mut self, list: &HostList, taken: &stage::TakenSlot, ask: &Ask<'_>) -> Walk {
        // What making the view noted (a structured view read raw).
        #[cfg(feature = "diagnostics")]
        let made_note = taken.null_note();
        #[cfg(not(feature = "diagnostics"))]
        let made_note: u8 = 0;
        null_noted(ask.read, Some(made_note), taken.shown_view());
        let word = taken.heap_index();
        let num = stage::numbered(word);
        sighted(if taken.made_now {
            Sight::MadeNow
        } else {
            match taken.found_by {
                FoundBy::Table => Sight::Table,
                FoundBy::RecordWords => Sight::ByRecord,
                FoundBy::ByAddress => Sight::ByFallback,
            }
        });
        let seen = &mut self.tables.seen;
        match num {
            Some(num) if seen.listed.test(num) => sighted(Sight::SeenAgain),
            _ => {
                sighted(Sight::First);
                if let Some(num) = num {
                    seen.listed.set(num);
                }
            }
        }
        let of_texture = taken.is_texture();
        let mut ready = num.and_then(|num| seen.ready(list, num, ask.class, of_texture));
        if ready.is_none() && ask.read {
            let made = readable(list, ask.class, taken.shown_view(), Some(taken));
            if let Some(made) = made
                && let Some(num) = num
                && made_note == 0
            {
                seen.made_ready(list, num, made);
                ready = seen.ready(list, num, ask.class, of_texture);
            }
        }
        filled(Filled::Staged);
        other_record(ask.class);
        shared(word, ready)
    }

    /// The word of a constant view of `size` bytes at `address`: the place
    /// of its bytes (kept from a walk before, since its bytes were asked
    /// for when it was made), the slot reading zeros for a view of nothing,
    /// the heap view's offset, or a single slot with a raw view of a copy.
    fn constant_word(
        &mut self,
        list: &HostList,
        address: u64,
        size: u32,
        ask: &Ask<'_>,
        has_snapshot: &mut bool,
    ) -> Option<Walk> {
        if let Some(word) = ask.kept(WordKind::BytePlace) {
            filled(Filled::Constant);
            return Some(Walk::place(word));
        }
        // The console's view of no bytes reads zeros, and so does the raw
        // view the shader reads it through. (A raw view of scratch would
        // hold at least four bytes no fill writes.)
        if address == 0 || size == 0 {
            let word = self.zeros_slot(ask.heap_id, ask.host)?;
            filled(Filled::Constant);
            #[cfg(feature = "diagnostics")]
            crate::descriptor::host::drawstat::add(
                crate::descriptor::host::drawstat::CONSTANTS_NULL,
                1,
            );
            return Some(Walk::place(word));
        }
        let source = constants::table_constants(
            list,
            ask.host,
            &mut self.finds,
            &mut self.counts.constants_in_place,
            address,
            size,
        );
        *has_snapshot |= source.as_ref().is_some_and(ConstSource::is_snapshot);
        match source {
            Some(ConstSource::HeapView(units)) => {
                filled(Filled::Constant);
                // Diagnostics: the bytes kept for the compare after the list
                // ran (`crate::constcheck`), and an entry of another class.
                #[cfg(feature = "diagnostics")]
                {
                    list.heap_constants(address, size, self.pipeline);
                    crate::descriptor::host::drawstat::add(
                        crate::descriptor::host::drawstat::CONSTANTS_OTHER_KIND,
                        u64::from(ask.class != ResourceType::Cbv),
                    );
                }
                Some(Walk::place(pegasus_shader::emit::CONSTANTS_IN_HEAP | units))
            }
            Some(ConstSource::Buffer(buffer, offset) | ConstSource::Snapshot(buffer, offset)) => {
                let word = self.single(ask.heap_id, ask.host)?;
                // Every source keeps the bytes 256-aligned, with the room a
                // constant buffer view of them had.
                ask.host
                    .raw_at(word, &buffer, offset, u64::from(size).next_multiple_of(256));
                filled(Filled::Constant);
                filled(Filled::ConstantMade);
                Some(Walk::place(word))
            }
            None => {
                filled(Filled::Null);
                Some(Walk::null(ask.host.null_slot()))
            }
        }
    }

    /// The readable work owed by an entry of a standing list at a later
    /// bind: `word` is the list's word for the record `raw`, of layout
    /// class `class`. Whether nothing is owed at its next read, and for
    /// how long: the host list has the staged slot ready, or `readable`
    /// gave an answer that stands. The view is the one the record names,
    /// found with nothing taken or made.
    pub(super) fn owed_work(
        &mut self,
        list: &HostList,
        raw: Option<[u32; 8]>,
        slot_word: u32,
        class: ResourceType,
    ) -> Option<Keeps> {
        let Some(raw) = raw else {
            return Some(Keeps::WithList);
        };
        if let Some(r) = crate::descriptor::record_from_words(raw)
            && let Some(resolved) = stage::quick_resolve(&r)
            && resolved.quick.heap_index == slot_word
            && let Some(num) = stage::numbered(slot_word)
        {
            if self.tables.seen.listed.test(num)
                && let Some(keeps) =
                    self.tables
                        .seen
                        .ready(list, num, class, resolved.quick.texture)
            {
                #[cfg(feature = "diagnostics")]
                self.repeat_checked(list, &r, !resolved.quick.texture);
                sighted(Sight::SeenAgain);
                return Some(keeps);
            }
            if let Some(found) = resolved.into_taken(&r, &self.staged_hold)
                && found.heap_index() == slot_word
            {
                let made = readable(list, class, found.shown_view(), Some(&found))?;
                let seen = &mut self.tables.seen;
                if !seen.listed.test(num) {
                    return None;
                }
                seen.made_ready(list, num, made);
                return Some(made.keeps());
            }
        }
        match crate::descriptor::view_from_words(raw) {
            None | Some(View::Constant(..)) => Some(Keeps::WithList),
            Some(view) => readable(list, class, &view, None).map(Ready::keeps),
        }
    }

    /// A single slot of the stage's own copy holding the view whose record
    /// is at `handle`, for a byte-place entry its program takes as a plain
    /// slot; the memory made readable as `class`. The null slot where the
    /// record names no view; None with no free single slot.
    pub(super) fn view_entry(
        &mut self,
        list: &HostList,
        host: &HostHeap,
        heap_id: usize,
        handle: u64,
        class: ResourceType,
    ) -> Option<u32> {
        let Some(record_view) = crate::descriptor::view(handle) else {
            return Some(host.null_slot());
        };
        let word = self.held_view(host, heap_id, &record_view)?;
        readable(list, class, &record_view, None);
        tablefill::add(tablefill::Tally::ByteSlotViews, 1);
        Some(word)
    }

    /// A single slot of the stage's own copy showing `twin`, the unsigned
    /// twin of `view` at a place the shader moves halves through
    /// (`crate::halves`); `view`'s memory made readable as `class`.
    pub(super) fn twin_entry(
        &mut self,
        list: &HostList,
        host: &HostHeap,
        heap_id: usize,
        view: &View,
        unsigned: &View,
        class: ResourceType,
    ) -> Option<u32> {
        let word = self.held_view(host, heap_id, unsigned)?;
        readable(list, class, view, None);
        halves::add(halves::N::Twins, 1);
        Some(word)
    }

    /// A single slot with `view` made in it, its host resource held until
    /// the list ran.
    fn held_view(&mut self, host: &HostHeap, heap_id: usize, view: &View) -> Option<u32> {
        let word = self.single(heap_id, host)?;
        if let Some(resource) = host.make_held(word, view) {
            self.alive.push(KeptAlive(resource));
        }
        Some(word)
    }

    /// Diagnostics: at an entry of record `r` named with no more work as a
    /// staged slot, checks what the marks stand for. `refreshed` (a buffer
    /// view made readable): the list asked for its refresh or holds its
    /// copy; for a buffer object's copy, when no write lock opened since
    /// the bind's look and one on this object is open, the list noted its
    /// use under the open lock.
    #[cfg(feature = "diagnostics")]
    fn repeat_checked(
        &self,
        list: &HostList,
        rec: &crate::descriptor::SlotRecord,
        refreshed: bool,
    ) {
        use crate::descriptor::host::drawstat as ds;
        ds::add(ds::REPEAT_COMPARED, 1);
        let Some(taken) = stage::find(rec, &self.staged_hold) else {
            return;
        };
        if !refreshed {
            return;
        }
        let Some(((copy, address, len), _, _)) = taken.answer() else {
            return;
        };
        if !copy.refresh_asked(list, address, len) {
            crate::draw::repeat_differs(
                "a staged buffer view's refresh or its copy's hold",
                address,
                list.refresh_epoch_key().1,
            );
        }
        let opened = self.tables.seen.opens_seen;
        let unnoted_open_use = |obj: &std::sync::Arc<crate::bufobj::BufferObject>| {
            obj.still_in_class()
                && opened == crate::bufobj::lock_epoch()
                && obj.write_locked()
                && !list.noted_open_use(obj)
        };
        if copy.object().is_some_and(unnoted_open_use) {
            crate::draw::repeat_differs(
                "a buffer object's use under an open write lock",
                address,
                opened,
            );
        }
    }

    /// The list's own slot in view heap `heap_id` that reads zeros as a raw
    /// view, for null constant views; made at first need and kept in the
    /// chunk views under chunk 0.
    fn zeros_slot(&mut self, heap_id: usize, host: &HostHeap) -> Option<u32> {
        if let Some(&word) = self.tables.chunk_views.get(&(heap_id, 0)) {
            return Some(word);
        }
        let word = self.single(heap_id, host)?;
        host.null_raw_at(word);
        self.tables.chunk_views.insert((heap_id, 0), word);
        Some(word)
    }

    /// One dynamic slot of view heap `heap_id` for this list, taken
    /// [`SINGLES_BATCH`] at a time (one when the heap has no run that
    /// long) and given back with the list's other dynamic slots.
    fn single(&mut self, heap_id: usize, host: &HostHeap) -> Option<u32> {
        let (heap, free) = &mut self.tables.spare_slots;
        if *heap != heap_id {
            *heap = heap_id;
            *free = Vec::new();
        }
        if let Some(word) = free.pop() {
            return Some(word);
        }
        let (first, taken) = match host.dynamic(SINGLES_BATCH) {
            Some(first) => (first, SINGLES_BATCH),
            None => (host.dynamic(1)?, 1),
        };
        self.dynamic.push((heap_id, first, taken));
        #[cfg(feature = "diagnostics")]
        crate::descriptor::host::drawstat::add(
            crate::descriptor::host::drawstat::LIST_SINGLES,
            u64::from(taken),
        );
        // Handed out lowest first.
        self.tables
            .spare_slots
            .1
            .extend((first + 1..first + taken).rev());
        Some(first)
    }

    /// Room for `num` words of lists in `list`'s scratch memory: the chunk
    /// (its buffer as a number), the byte offset and the CPU address. The
    /// chunk's raw view, through which stages read their lists, is made at
    /// a single slot when a list first lands in the chunk. None without
    /// scratch memory or a free slot.
    pub(super) fn place(
        &mut self,
        list: &HostList,
        heap_id: usize,
        host: &HostHeap,
        num: usize,
    ) -> Option<(usize, u64, *mut u32)> {
        let fast = crate::perf_flags::opt_fast_record();
        let bytes = 4 * num as u64;
        // The buffer is only lent for this call: the list holds the chunk
        // until its reset (`HostList::scratch_view`).
        let room = if fast {
            list.scratch_raw_view(bytes)
        } else {
            list.scratch_view(bytes)
        };
        let Some((buffer, offset, _, cpu)) = room else {
            once!("draw: dropped, the list has no scratch memory left for a stage's table lists");
            return None;
        };
        // The chunk is known by its buffer's interface pointer.
        let chunk_id = buffer.as_raw() as usize;
        let cpu = cpu.cast::<u32>();
        if fast && self.tables.last_chunk_view.get(heap_id, chunk_id).is_some() {
            return Some((chunk_id, offset, cpu));
        }
        let view = match self.tables.chunk_views.get(&(heap_id, chunk_id)) {
            Some(&view) => view,
            None => {
                let raw_slot = self.single(heap_id, host)?;
                // SAFETY: a live buffer.
                let width = unsafe { buffer.GetDesc() }.Width;
                host.raw_at(raw_slot, &buffer, 0, width);
                self.tables
                    .chunk_views
                    .insert((heap_id, chunk_id), raw_slot);
                raw_slot
            }
        };
        if fast {
            self.tables.last_chunk_view.set(heap_id, chunk_id, view);
        }
        Some((chunk_id, offset, cpu))
    }

    /// Copies `words` into `list`'s scratch memory ([`State::place`]) and
    /// says where: the chunk, and the byte offset in it.
    pub(super) fn put(
        &mut self,
        list: &HostList,
        heap_id: usize,
        host: &HostHeap,
        words: &[u32],
    ) -> Option<(usize, u64)> {
        let (chunk_id, offset, cpu) = self.place(list, heap_id, host, words.len())?;
        // SAFETY: `place` gave room for these words, which nothing else writes.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), cpu, words.len()) };
        Some((chunk_id, offset))
    }
}

/// Of the shader's half places in the table at `table` (`halves`, their
/// dwords, from `HostShader::half_views`), those whose view has an unsigned
/// twin (`crate::halves::twin`): (entry, view, twin), each entry once.
/// Every half place's view is counted by format (`crate::halves::looked`).
pub(super) fn half_twins(
    heap: &crate::descriptor::Heap,
    staged_hold: &crate::descriptor::stage::ListLife,
    table: u64,
    half_dwords: &[u32],
) -> Vec<(u32, View, View)> {
    let mut out: Vec<(u32, View, View)> = Vec::new();
    for k in half_dwords.iter().map(|dword| dword / 8) {
        let handle = table + 32 * u64::from(k);
        // An entry past the heap's end has no record; its list word is null.
        let view = match heap.index(handle) {
            None => None,
            Some(_) => {
                match crate::descriptor::staged_record(handle)
                    .and_then(|r| stage::find(&r, staged_hold))
                {
                    Some(taken) => Some(taken.shown_view().clone()),
                    None => crate::descriptor::view(handle),
                }
            }
        };
        let Some(twin) = crate::halves::looked(view.as_ref()) else {
            continue;
        };
        if let Some(shown) = view
            && out.iter().all(|seen| seen.0 != k)
        {
            out.push((k, shown, twin));
        }
    }
    out
}
