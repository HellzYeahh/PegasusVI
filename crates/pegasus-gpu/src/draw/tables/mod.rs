//! Descriptor tables a translated stage reads, as lists of host view slots.
//!
//! The translated shaders do not read the title's tables through D3D12
//! descriptor tables. Each table a stage reads becomes a list of 32-bit words
//! in the host list's scratch memory, one word per 32-byte slot of the title
//! table, and the stage reads the list through one raw view of the scratch
//! chunk. A word is a host view slot (a staged view, a single slot the list
//! took for itself, or the null slot), or for constant views and fed-heap
//! bytes a place in the heap view.
//!
//! The pieces:
//! - [`TableList`]: the list of one table, with the packed per-entry marks
//!   ([`mark`]) that say what each word is and whether its memory still has
//!   to be made readable for the list.
//! - [`marks`]: which staged slots the host list has already seen and made
//!   ready, so a repeat use does no work.
//! - [`build`]: making a list, carrying a list over from the fill before,
//!   taking it again, and doing the owed work.
//! - [`entries`]: the word of one entry, and the single slots and scratch
//!   room it may need.
//! - [`constants`]: where a constant view's bytes are read from.
//! - [`readable`]: making a view's memory readable for a command.
//!
//! None of this runs in tests beyond its bookkeeping: it needs the title's
//! heaps and a host list.

use pegasus_shader::{ResourceType, RootType, UsedResource};
use windows::Win32::Graphics::Direct3D12::D3D12_GPU_DESCRIPTOR_HANDLE;

use super::{Root, State};
use crate::descriptor::View;
use crate::halves;
use crate::host::{ClearKeepingRoom, HostList};
use crate::object::This;
use crate::pipeline::host::BindPlan;
use crate::tablefill::{TableSource, Tally, add as tally};

mod build;
mod constants;
mod entries;
mod marks;
mod readable;

pub(super) use marks::SlotMarks;
#[cfg(test)]
pub(super) use marks::{Bits, Ready};
pub(super) use readable::CastTextures;
use readable::readable;

pub(crate) use constants::IRON_BIND_IDENTITY;
#[cfg(test)]
pub(super) use constants::entries_in;
pub(in crate::draw) use constants::{
    PromotedCbvFetch, note_raw_srv_cache_hit, note_raw_srv_fallback, note_raw_srv_zero_null,
    promoted_cbv_source, promoted_raw_cbv_srv_source, promoted_zero_cbv_va,
};
#[cfg(test)]
pub(super) use readable::lasts_of;
pub(in crate::draw) use readable::readable as make_readable;

static UNREAD_OWED_SKIPS: crate::native_desc::telemetry::ShardedCounters<1> =
    crate::native_desc::telemetry::ShardedCounters::new();

pub(crate) fn report_space2_raw_srv_line(frames: f64) {
    constants::report_space2_raw_srv_line(frames);
    let [skipped] = UNREAD_OWED_SKIPS.snapshot();
    tracing::info!("descriptor table totals table_unread_owed_skip={skipped}");
}

/// Bits of an entry in [`TableList::entries`] above the slot index and the
/// layout class `crate::tablefill` writes into the low 18 bits.
pub(super) mod mark {
    use pegasus_shader::ResourceType;

    use super::{Keeps, WordKind};

    /// Two bits: what the entry's word is ([`WordKind`]).
    pub(in crate::draw) const KIND_AT: u32 = 30;
    /// Making the entry's memory readable is still owed at its next read.
    pub(in crate::draw) const OWED: u32 = 0x2000_0000;
    /// Two bits: how long the readable work done stands ([`Keeps`]).
    pub(in crate::draw) const KEEPS_AT: u32 = 27;
    /// `TableList::records` holds the 32 bytes the word was found from.
    pub(in crate::draw) const RECORDED: u32 = 0x0400_0000;
    /// Every bit a walk of the list writes.
    const WALK_BITS: u32 = 3 << KIND_AT | OWED | 3 << KEEPS_AT | RECORDED;

    /// The table slot the entry stands for.
    #[inline(always)]
    pub(in crate::draw) fn slot(e: u32) -> u32 {
        e & crate::tablefill::INDEX
    }

    /// The kind of use the layout names the entry for.
    #[inline(always)]
    pub(in crate::draw) fn class(e: u32) -> ResourceType {
        let class = (e >> crate::tablefill::CLASS_SHIFT) & 3;
        if class == crate::tablefill::SRV_RUN {
            ResourceType::Srv
        } else if class == crate::tablefill::UAV_RUN {
            ResourceType::Uav
        } else {
            ResourceType::Cbv
        }
    }

    #[inline(always)]
    pub(in crate::draw) fn kind(e: u32) -> WordKind {
        [
            WordKind::Shared,
            WordKind::OwnView,
            WordKind::NullOwn,
            WordKind::BytePlace,
        ][(e >> KIND_AT) as usize]
    }

    #[inline(always)]
    pub(in crate::draw) fn keeps(e: u32) -> Keeps {
        let bits = (e >> KEEPS_AT) & 3;
        if bits == Keeps::UntilOpen as u32 {
            Keeps::UntilOpen
        } else if bits == Keeps::WithList as u32 {
            Keeps::WithList
        } else {
            Keeps::Epochs
        }
    }

    #[inline(always)]
    pub(in crate::draw) fn owed(e: u32) -> bool {
        e & OWED != 0
    }

    #[inline(always)]
    pub(in crate::draw) fn recorded(e: u32) -> bool {
        e & RECORDED != 0
    }

    /// `e` with the walk bits replaced by what a walk found.
    #[inline]
    pub(in crate::draw) fn stamp(
        e: u32,
        kind: WordKind,
        still_owed: bool,
        keeps: Keeps,
        recorded: bool,
    ) -> u32 {
        let owed_bit = if still_owed { OWED } else { 0 };
        let recorded_bit = if recorded { RECORDED } else { 0 };
        (e & !WALK_BITS)
            | (kind as u32) << KIND_AT
            | (keeps as u32) << KEEPS_AT
            | owed_bit
            | recorded_bit
    }

    /// `e` after the counts its work stood under moved: owed again if the
    /// work lasted only until one that moved.
    #[inline]
    pub(in crate::draw) fn after_move(e: u32, emptied: bool, opened: bool) -> u32 {
        let lapsed = match keeps(e) {
            Keeps::Epochs => emptied,
            Keeps::UntilOpen => opened,
            Keeps::WithList => false,
        };
        if lapsed { e | OWED } else { e }
    }

    /// `e` once its owed work is done, standing for `keeps`.
    #[inline]
    pub(in crate::draw) fn settled(e: u32, keeps: Keeps) -> u32 {
        (e & !(OWED | 3 << KEEPS_AT)) | (keeps as u32) << KEEPS_AT
    }
}

/// What an entry's word is. A shared word (a staged view's slot, the null
/// slot) is looked up again at every walk; the others belong to the list and
/// stand: a single slot with a view of the entry's record, a single slot
/// holding the null view for a view staging refused, or the place of a
/// constant view's bytes or of fed-heap bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub(super) enum WordKind {
    Shared = 0,
    OwnView = 1,
    NullOwn = 2,
    BytePlace = 3,
}

/// How long the work that made an entry's memory readable stands in its
/// list: until the host list's bits for its kind of view are emptied
/// ([`SlotMarks`]); until a write lock on a buffer object opens; or for as long
/// as the list stands (a copy the host list holds, a constant view's place,
/// the null slot).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub(super) enum Keeps {
    Epochs = 0,
    UntilOpen = 1,
    WithList = 2,
}

/// What finding one entry's word gave: the word, whether its readable work
/// is still owed, how long the work done stands, and what the word is.
pub(super) struct Walk {
    pub(super) slot_word: u32,
    pub(super) owed: bool,
    pub(super) keeps: Keeps,
    pub(super) kind: WordKind,
}

impl Walk {
    /// A word that belongs to nobody and needs nothing: the null slot.
    fn null(word: u32) -> Walk {
        Walk {
            slot_word: word,
            owed: false,
            keeps: Keeps::WithList,
            kind: WordKind::Shared,
        }
    }

    /// A place of bytes, which stands with the list.
    fn place(word: u32) -> Walk {
        Walk {
            slot_word: word,
            owed: false,
            keeps: Keeps::WithList,
            kind: WordKind::BytePlace,
        }
    }
}

/// The counters a list's words and readable work were found under: how
/// often a staged slot may have moved (`stage::move_count`), and how often the
/// host list's bits for buffer views, texture views and buffer objects'
/// views were emptied ([`SlotMarks`]).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct Epochs {
    pub(super) moved: u64,
    pub(super) buffers: u64,
    pub(super) textures: u64,
    pub(super) objects: u64,
}

impl Epochs {
    /// Whether, going from `self` to `now`, the buffer or texture bits were
    /// emptied, and whether a write lock on a buffer object opened.
    fn lapsed(&self, now: &Epochs) -> (bool, bool) {
        (
            (self.buffers, self.textures) != (now.buffers, now.textures),
            self.objects != now.objects,
        )
    }
}

/// Where a list was tl and stays valid: the part of the title's list, the
/// host list ([`HostList::id`]), the state's serial in the order of lists,
/// the view heap and, for a persistent table, its write count (else 0).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct Home {
    pub(super) part: u64,
    pub(super) list: u64,
    pub(super) live: u64,
    pub(super) heap: usize,
    pub(super) writes: u64,
}

impl Home {
    /// Same place, whatever the persistent table's writes: the test for
    /// building from the list of the fill before.
    fn same_place(&self, other: &Home) -> bool {
        (self.part, self.list, self.live, self.heap)
            == (other.part, other.list, other.live, other.heap)
    }
}

/// The list of one view table.
///
/// It is tl at the first draw or dispatch that reads the table, from the
/// table's description (`crate::tablefill`), and stays valid while its
/// [`Home`] does: a transient table is not written after its fill, and a
/// persistent one is checked by its write count. Its words are shared by
/// every stage reading the table; a stage that needs some entries replaced
/// reads its own copy ([`State::lay_out_stage`]).
///
/// Each entry keeps packed marks ([`mark`]): what its word is, whether
/// making its memory readable is still owed, and until when the work done
/// holds. A bind does the owed work for just the entries its stage reads,
/// found from bitmaps (`owing` against the stage's named bits), and reads
/// nothing else when nothing is owed.
///
/// A transient table is refilled for nearly every draw with mostly the same
/// records, so a list can be rebuilt from the list of the fill before at the
/// same root slot ([`State::rebuild`]): an entry whose 32-byte record is the
/// one its word came from keeps its word and marks.
#[derive(Default)]
pub(super) struct TableList {
    pub(super) made: bool,
    /// The current bind may use these words, but an ordered GPU copy
    /// must be taken again even when no descriptor or epoch changes.
    pub(super) has_snapshot: bool,
    pub(super) home: Home,
    pub(super) epochs: Epochs,
    /// How many slots the table has.
    pub(super) count: u32,
    /// The entries the layout names, packed ([`mark`]).
    pub(super) entries: Vec<u32>,
    /// How many entries are owed, and a bit per table slot for each.
    pub(super) owed: u32,
    pub(super) owing: Vec<u64>,
    /// By table slot: the entry's index in `entries` plus one (0: none).
    pub(super) at: Vec<u16>,
    /// One word per table slot, at least one.
    pub(super) words: Vec<u32>,
    /// The slots whose word is a place of fed-heap bytes.
    pub(super) bytes: Vec<u32>,
    /// Where the words lie: the scratch chunk (its buffer as a number) and
    /// the byte offset in it.
    pub(super) chunk: usize,
    pub(super) offset: u64,
    /// For a rebuild from the fill before: a list stood here when the new
    /// fill was bound; the layout and its header it was tl from; by entry
    /// the 32-byte record its word came from (valid where [`mark::RECORDED`]).
    pub(super) prior: bool,
    pub(super) layout: u64,
    pub(super) layout_hdr: u64,
    pub(super) records: Vec<[u32; 8]>,
    /// The previous `bytes`, while a rebuild compares against it.
    pub(super) before_bytes: Vec<u32>,
    /// During a rebuild from the fill before: the slots found anew, whose
    /// readable work the rebuild already did.
    pub(super) found: Vec<u64>,
    /// Stage `43B` native descriptor table tracking: title table VA, source kind,
    /// and 64-slot block-mutation epoch stamp captured before reading records.
    pub(super) native_table_addr: u64,
    pub(super) native_source: TableSource,
    pub(super) native_epoch: Option<crate::native_desc::NativeTableEpochStamp>,
}

/// The most bytes of room each plain vector of a [`TableList`] keeps over a reset
/// (4 KiB = up to 1,024 `u32` words/entries).
const KEEP_ROOM: usize = 4096;
/// Retention cap for 32-byte `records: Vec<[u32; 8]>` matching the same 1,024-entry table width
/// as `words`, eliminating per-list heap thrashing in `TableList::drop_words` and `rebuild`.
const KEEP_RECORDS_ROOM: usize = 32768;
/// The most spare lists a state keeps for its persistent tables.
pub(super) const SPARE_LISTS: usize = 8;

/// Maximum tables per stage eligible for [`StageTablesCache`].
const MAX_CACHED_STAGE_TABLES: usize = 8;
/// Maximum persistent (`TableSource::Global`) tables tracked per cached stage entry.
const MAX_CACHED_STAGE_GLOBALS: usize = 4;
/// Inline 8-slot stage-table cache depth (covers VS/MS+PS multi-material alternation with zero alloc).
const STAGE_CACHE_SLOTS: usize = 8;

/// Stack-POD cached output of [`State::lay_out_stage`] for a stage whose tables all stood
/// clean in-place in one scratch chunk with `owed == 0` (`PEGASUS_BIND_OPT=1`).
#[derive(Clone, Copy, Default)]
pub(super) struct StageTablesEntry {
    pub(super) plan_ptr: usize,
    pub(super) pipeline: usize,
    pub(super) root_table_gen: u64,
    pub(super) layout_gen: u64,
    pub(super) cuts: u64,
    pub(super) list_id: u64,
    pub(super) live_serial: u64,
    pub(super) heap_id: usize,
    pub(super) epochs: Epochs,
    pub(super) gpu_handle: u64,
    pub(super) table_count: u8,
    pub(super) dword_len: u8,
    pub(super) dwords: [(u8, u32); MAX_CACHED_STAGE_TABLES],
    pub(super) global_len: u8,
    pub(super) globals: [(u32, u64); MAX_CACHED_STAGE_GLOBALS],
}

impl StageTablesEntry {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn matches(
        &self,
        plan_ptr: usize,
        pipeline: usize,
        root_table_gen: u64,
        layout_gen: u64,
        cuts: u64,
        list_id: u64,
        live_serial: u64,
        heap_id: usize,
        epochs: &Epochs,
        mut global_writes: impl FnMut(u32) -> u64,
    ) -> bool {
        if self.plan_ptr != plan_ptr
            || self.plan_ptr == 0
            || self.pipeline != pipeline
            || self.root_table_gen != root_table_gen
            || self.layout_gen != layout_gen
            || self.cuts != cuts
            || self.list_id != list_id
            || self.live_serial != live_serial
            || self.heap_id != heap_id
            || self.epochs != *epochs
        {
            return false;
        }
        for &(global_idx, expected_writes) in &self.globals[..usize::from(self.global_len)] {
            if global_writes(global_idx) != expected_writes {
                return false;
            }
        }
        true
    }
}

/// 4-slot inline cache of clean standing stage table layouts (zero heap allocations).
#[derive(Default)]
pub(super) struct StageTablesCache {
    entries: [StageTablesEntry; STAGE_CACHE_SLOTS],
    next_evict: u8,
}

impl StageTablesCache {
    #[inline]
    pub(super) fn clear(&mut self) {
        for entry in &mut self.entries {
            entry.plan_ptr = 0;
        }
        self.next_evict = 0;
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lookup(
        &self,
        plan_ptr: usize,
        pipeline: usize,
        root_table_gen: u64,
        layout_gen: u64,
        cuts: u64,
        list_id: u64,
        live_serial: u64,
        heap_id: usize,
        epochs: &Epochs,
        mut global_writes: impl FnMut(u32) -> u64,
    ) -> Option<(u64, &[(u8, u32)], u64)> {
        for entry in &self.entries {
            if entry.plan_ptr != plan_ptr {
                continue;
            }
            if entry.matches(
                plan_ptr,
                pipeline,
                root_table_gen,
                layout_gen,
                cuts,
                list_id,
                live_serial,
                heap_id,
                epochs,
                &mut global_writes,
            ) {
                return Some((
                    entry.gpu_handle,
                    &entry.dwords[..usize::from(entry.dword_len)],
                    u64::from(entry.table_count),
                ));
            }
        }
        None
    }

    #[inline]
    pub(super) fn insert(&mut self, fresh: StageTablesEntry) {
        for entry in &mut self.entries {
            if (entry.plan_ptr == fresh.plan_ptr && entry.pipeline == fresh.pipeline)
                || entry.plan_ptr == 0
            {
                *entry = fresh;
                return;
            }
        }
        let slot = usize::from(self.next_evict) % STAGE_CACHE_SLOTS;
        self.next_evict = self.next_evict.wrapping_add(1);
        self.entries[slot] = fresh;
    }
}

/// Empties `v`, letting its room go when it is above `keep_bytes`.
#[inline]
fn shrink_empty_cap<T>(v: &mut Vec<T>, keep_bytes: usize) {
    let room = v.capacity().saturating_mul(std::mem::size_of::<T>());
    if room <= keep_bytes {
        v.clear();
    } else {
        drop(std::mem::take(v));
    }
}

/// Empties `v`, letting its room go when it is above [`KEEP_ROOM`].
#[inline]
fn shrink_empty<T>(v: &mut Vec<T>) {
    shrink_empty_cap(v, KEEP_ROOM);
}

impl TableList {
    /// Drops the words and marks, keeping where the list stood (a rebuild
    /// does not look at it once `made` and `prior` are off).
    pub(super) fn drop_words(&mut self) {
        self.has_snapshot = false;
        if !self.made
            && !self.prior
            && self.native_epoch.is_none()
            && self.entries.capacity() == 0
            && self.words.capacity() == 0
            && self.records.capacity() == 0
            && self.owing.is_empty()
            && self.at.is_empty()
            && self.bytes.is_empty()
            && self.before_bytes.is_empty()
            && self.found.is_empty()
        {
            self.layout_hdr = 0;
            self.owed = 0;
            self.native_table_addr = 0;
            self.native_source = TableSource::Unknown;
            return;
        }
        let TableList {
            made,
            prior,
            layout_hdr,
            owed,
            entries,
            owing,
            at,
            words,
            bytes,
            records,
            before_bytes,
            found,
            native_table_addr,
            native_source,
            native_epoch,
            ..
        } = self;
        (*made, *prior, *layout_hdr, *owed) = (false, false, 0, 0);
        *native_table_addr = 0;
        *native_source = TableSource::Unknown;
        *native_epoch = None;
        shrink_empty(entries);
        shrink_empty(owing);
        shrink_empty(at);
        shrink_empty(words);
        shrink_empty(bytes);
        shrink_empty_cap(records, KEEP_RECORDS_ROOM);
        shrink_empty(before_bytes);
        shrink_empty(found);
    }

    /// Recounts `owed` and `owing` from the entries' marks.
    pub(super) fn owe(&mut self) {
        self.update_owed(|_| {});
    }

    /// Apply any lapse while recounting, so the marks are visited only once.
    #[inline]
    fn update_owed(&mut self, mut update: impl FnMut(&mut u32)) {
        let TableList {
            entries,
            owing,
            words,
            owed,
            ..
        } = self;
        let mut count = 0u32;
        for entry in entries {
            update(entry);
            if !mark::owed(*entry) {
                continue;
            }
            let slot = mark::slot(*entry);
            // The bitmap is laid out afresh at the first owed entry, and left
            // empty when none is.
            if count == 0 {
                owing.clear();
                owing.resize(words.len().div_ceil(64), 0);
            }
            owing[slot as usize >> 6] |= 1u64 << (slot & 63);
            count += 1;
        }
        if count == 0 {
            owing.clear();
        }
        *owed = count;
    }

    #[inline]
    fn reusable(&self) -> bool {
        self.made && !self.has_snapshot
    }

    /// A snapshot cannot seed either a persistent or a newly filled table.
    fn take_carry(&mut self) -> (bool, bool) {
        let snapshot = std::mem::take(&mut self.has_snapshot);
        let made = std::mem::take(&mut self.made);
        let prior = std::mem::take(&mut self.prior);
        (made && !snapshot, prior && !snapshot)
    }

    /// Made where `home` says, under the counters `now`, with nothing owed:
    /// a bind can read the list as it stands.
    #[inline]
    fn stands_clean(&self, home: &Home, now: &Epochs) -> bool {
        self.reusable() && self.owed == 0 && self.home == *home && self.epochs == *now
    }

    /// For a fixed read set, `pay_owed` would visit exactly the intersection
    /// below. Leave every other bit for later stages. This proof applies to
    /// this call only and cannot admit a partially owed table to the stage cache.
    #[inline]
    fn stands_for_stage(
        &self,
        home: &Home,
        now: &Epochs,
        table: u64,
        source: TableSource,
        tp: &crate::pipeline::host::TableBinds,
    ) -> bool {
        self.reusable()
            && self.home == *home
            && self.epochs == *now
            && self.native_table_addr == table
            && self.native_source == source
            && self.found.is_empty()
            && tp.root_picked.is_empty()
            && tp.half_entry_dwords.is_empty()
            && tp.half_entries.is_empty()
            && !tp.all_slot_only
            && !tp.named_mask.is_empty()
            && tp.entry_kinds.len() <= self.count as usize
            && tp.named_mask.len() == tp.entry_kinds.len().div_ceil(64)
            && self.owing.len() == self.words.len().div_ceil(64)
            && !tp
                .named_mask
                .iter()
                .zip(&self.owing)
                .any(|(r, o)| r & o != 0)
    }

    /// Whether table slot `k` is owed.
    pub(super) fn owes(&self, k: u32) -> bool {
        bit(&self.owing, k)
    }

    /// The entry at table slot `k`, as its index in `entries`.
    fn entry_at(&self, k: u32) -> Option<usize> {
        let plus_one = *self.at.get(k as usize)?;
        usize::from(plus_one).checked_sub(1)
    }

    /// The layout class of the entry at table slot `k`.
    fn class_at(&self, k: u32) -> Option<ResourceType> {
        self.entries.get(self.entry_at(k)?).map(|&e| mark::class(e))
    }
}

#[inline(always)]
fn bit(words: &[u64], k: u32) -> bool {
    words
        .get(k as usize / 64)
        .is_some_and(|w| w >> (k % 64) & 1 != 0)
}

/// The table at one root parameter as the title last bound it: its address,
/// its description, and its list when it is transient (a persistent table's
/// list is kept by index in [`Tables::persistent`]).
#[derive(Default)]
pub(super) struct RootTable {
    pub(super) table: u64,
    pub(super) described: TableSource,
    pub(super) list: Box<TableList>,
}

impl RootTable {
    pub(super) fn forget(&mut self) {
        (self.table, self.described) = (0, TableSource::Unknown);
        self.list.drop_words();
    }
}

/// The entries of a table one stage reads: those it names (by slot and as
/// bits) and, sorted, those it picks besides (by a root constant, or moved
/// halves).
#[derive(Clone, Copy)]
pub(super) struct StageReads<'a> {
    pub(super) named: &'a [Option<ResourceType>],
    pub(super) bits: &'a [u64],
    pub(super) extra: &'a [u32],
}

impl StageReads<'_> {
    pub(super) fn names(&self, k: u32) -> bool {
        matches!(self.named.get(k as usize), Some(Some(_)))
    }

    pub(super) fn has(&self, k: u32) -> bool {
        self.names(k) || self.extra.binary_search(&k).is_ok()
    }
}

/// Which list a stage reads for a table: one of a root slot or a persistent
/// table's.
#[derive(Clone, Copy)]
pub(super) enum Owner {
    Root(u8),
    Global(u32),
}

/// Where a stage reads one table's words: the root parameter, the words
/// (the table's list, or the stage's own words from an offset into the bind's
/// scratch words), how many, and where they lie.
pub(super) struct Placed {
    slot: u8,
    from: From,
    len: usize,
    chunk_id: usize,
    offset: u64,
}

#[derive(Clone, Copy)]
enum From {
    List(Owner),
    Stage(usize),
}

/// The most entries a list holds: a picked entry past it is left out.
pub(super) const MOST_ENTRIES: u32 = 0x4000;

/// The table lists of one title list.
#[derive(Default)]
pub(super) struct Tables {
    /// Graphics, compute: by root parameter.
    pub(super) roots: [Vec<RootTable>; 2],
    /// The lists of persistent tables, by the table's index (`crate::tablefill`).
    pub(super) persistent: crate::host::FastMap<u32, Box<TableList>>,
    /// Emptied lists for `persistent`, at most [`SPARE_LISTS`].
    #[allow(clippy::vec_box)]
    pub(super) spare: Vec<Box<TableList>>,
    /// What sits in a list's place while [`State::fit_list`] works on it.
    pub(super) lent: Option<Box<TableList>>,
    /// Single dynamic slots taken and not yet used, and their title heap.
    pub(super) spare_slots: (usize, Vec<u32>),
    /// The raw view of each scratch chunk holding lists, by (title heap,
    /// chunk); chunk 0 holds the slot that reads zeros.
    pub(super) chunk_views: crate::host::FastMap<(usize, usize), u32>,
    /// The last `chunk_views` answer.
    pub(super) last_chunk_view: crate::pegasus_record::LastListViewCache,
    /// The last heap asked about, and whether staging covers it.
    pub(super) staged_in: (usize, bool),
    /// The staged slots the host list has seen ([`SlotMarks`]).
    pub(super) seen: SlotMarks,
    /// Per-bind-point generation bumped on any `Root::Table` bind/overwrite or heap change.
    pub(super) root_table_gen: [u64; 2],
    /// Monotonic generation bumped whenever any `TableList` is rebuilt, lapsed, relocated, or cleared.
    pub(super) layout_gen: u64,
    /// Per-bind-point 4-slot inline cache of clean standing stage layouts (`PEGASUS_BIND_OPT=1`).
    pub(super) stage_cache: [StageTablesCache; 2],
}

impl Tables {
    #[inline(always)]
    pub(super) fn note_root_table_change(&mut self, compute: bool) {
        let slot = &mut self.root_table_gen[usize::from(compute)];
        *slot = slot.wrapping_add(1);
    }

    #[inline(always)]
    pub(super) fn note_all_tables_changed(&mut self) {
        self.root_table_gen[0] = self.root_table_gen[0].wrapping_add(1);
        self.root_table_gen[1] = self.root_table_gen[1].wrapping_add(1);
    }

    #[inline(always)]
    pub(super) fn note_layout_change(&mut self) {
        self.layout_gen = self.layout_gen.wrapping_add(1);
    }

    /// The list's submission ran: every list is tl again at its next
    /// bind (the tables stay described), and the slots taken go back.
    pub(super) fn give_back(&mut self) {
        for root in self.roots.iter_mut().flatten() {
            root.list.drop_words();
        }
        self.spare_persistent();
        let (_, unused_slots) = &mut self.spare_slots;
        unused_slots.clear();
        self.chunk_views.clear();
        self.last_chunk_view.clear();
        self.stage_cache[0].clear();
        self.stage_cache[1].clear();
        self.note_layout_change();
    }

    /// The list was reset: nothing is described or seen any more.
    pub(super) fn forget(&mut self) {
        self.staged_in = (0, false);
        self.seen.restart();
        for root in self.roots.iter_mut().flatten() {
            root.forget();
        }
        self.spare_persistent();
        if let Some(list) = &mut self.lent {
            list.drop_words();
        }
        self.spare_slots.0 = 0;
        self.spare_slots.1.clear_keeping_room();
        self.chunk_views.clear_keeping_room();
        self.last_chunk_view.clear();
        self.stage_cache[0].clear();
        self.stage_cache[1].clear();
        self.note_all_tables_changed();
        self.note_layout_change();
    }

    /// Empties the persistent tables' lists into the spares.
    fn spare_persistent(&mut self) {
        for (_, mut list) in self.persistent.drain() {
            list.drop_words();
            if self.spare.len() < SPARE_LISTS {
                self.spare.push(list);
            }
        }
        self.persistent.clear_keeping_room();
    }

    /// Whether `host`'s heap is covered by staging, asked once per heap.
    fn staged_in(&mut self, heap_id: usize, host: &crate::descriptor::host::HostHeap) -> bool {
        if self.staged_in.0 != heap_id {
            self.staged_in = (heap_id, crate::descriptor::stage::region_in(&host.heap));
        }
        self.staged_in.1
    }

    fn list(&self, compute: bool, whose: Owner) -> &TableList {
        match whose {
            Owner::Root(root) => &self.roots[usize::from(compute)][usize::from(root)].list,
            Owner::Global(i) => &self.persistent[&i],
        }
    }

    /// The list of `owner`; a persistent table's is made (from a spare)
    /// when it has none.
    fn list_mut(&mut self, compute: bool, whose: Owner) -> &mut Box<TableList> {
        match whose {
            Owner::Root(root) => &mut self.roots[usize::from(compute)][usize::from(root)].list,
            Owner::Global(i) => {
                let spare = &mut self.spare;
                self.persistent
                    .entry(i)
                    .or_insert_with(|| spare.pop().unwrap_or_default())
            }
        }
    }

    #[inline]
    fn find(&self, compute: bool, whose: Owner) -> Option<&TableList> {
        match whose {
            Owner::Root(root) => self.roots[usize::from(compute)]
                .get(usize::from(root))
                .map(|r| &*r.list),
            Owner::Global(i) => self.persistent.get(&i).map(|l| &**l),
        }
    }

    /// The words a placed table reads, out of the list or the bind's own words.
    fn words_of<'a>(&'a self, compute: bool, placed: &Placed, stage_words: &'a [u32]) -> &'a [u32] {
        match placed.from {
            From::List(owner) => &self.list(compute, owner).words,
            From::Stage(start) => &stage_words[start..start + placed.len],
        }
    }
}

/// The bind's state for the stage's tables, worked out once before the
/// first table.
struct Bind<'h> {
    heap: &'h crate::descriptor::Heap,
    host: &'h crate::descriptor::host::HostHeap,
    heap_id: usize,
    staged: bool,
    live_serial: u64,
    now: Epochs,
    fast: bool,
    list_id: u64,
}

impl State {
    /// The submission of the list ran (submissions are waited for), so the
    /// dynamic slots its lists and root views took go back now rather than
    /// at the title's reset. A list the title runs again without a reset
    /// would read slots others may have taken by then; that is logged once.
    pub(crate) fn tables_done(&mut self) {
        self.finds.empty();
        (self.vertex_key, self.index_key) = (None, None);
        self.inputs_held.clear();
        // The staged slots its lists named may go back too.
        self.staged_hold.finish();
        if self.tables_gone {
            if self.dynamic.is_empty() {
                return;
            }
            once!("descriptor tables: a list ran again after they were given back");
        }
        crate::descriptor::release_dynamic_batch(&self.dynamic);
        self.dynamic.clear();
        self.alive.clear();
        self.root_uav_slots.clear();
        self.promoted_tables.clear();
        self.promoted_table_epochs.clear();
        self.promoted_cbvs.clear();
        self.promoted_cbv_fast_len = 0;
        self.promoted_cbv_fast_cursor = 0;
        self.promoted_slots_used = 0;
        self.tables.give_back();
        self.tables_gone = true;
    }

    /// The title table at the root slot entry `res` names.
    fn table_at(&self, res: &UsedResource, compute: bool) -> Option<u64> {
        match self.roots_ref(compute).get(usize::from(res.slot)) {
            Some(&Root::Table(table)) => Some(table),
            _ => None,
        }
    }

    /// Mirrors the title's descriptor that `res` names into its host slot and
    /// makes the view's memory readable for the command.
    fn table_entry(&self, list: &HostList, res: &UsedResource, compute: bool) {
        let Some(table) = self.table_at(res, compute) else {
            return;
        };
        let handle = table + 4 * u64::from(res.table_offset_dwords);
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let Some((host, index)) = heap.host().zip(heap.index(handle)) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        crate::nullviews::forget_note();
        let Some(view) = host.mirror(index, handle, true) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        {
            // Why the slot reads nothing: noted by this mirror, else earlier.
            let why = match crate::nullviews::last_note() {
                0 => host.null_why(index),
                now => now,
            };
            crate::nullviews::note(why, res.slot, res.table_offset_dwords, &view);
        }
        readable(list, res.kind, &view, None);
        #[cfg(feature = "diagnostics")]
        if crate::descriptor::host::is_texture_view(&view) {
            crate::texlevels::bind(std::ptr::from_ref(list) as usize, handle);
        }
    }

    /// Whether the descriptor `res` names lies at or past the host heap's
    /// slot count, where the title slot has no host slot.
    fn past_host(&self, res: &UsedResource, compute: bool) -> bool {
        let Some(table) = self.table_at(res, compute) else {
            return false;
        };
        let Some(heap) = self.heap_of(table) else {
            return false;
        };
        match (
            heap.host(),
            heap.index(table + 4 * u64::from(res.table_offset_dwords)),
        ) {
            (Some(host), Some(index)) => index >= host.count(),
            _ => false,
        }
    }

    /// For a stage that reads no view table through lists: the sampler
    /// descriptors `used` names, mirrored from the title's records. (Such a
    /// stage reads only samplers through tables.)
    pub(super) fn sampler_tables(&self, list: &HostList, used: &[UsedResource], compute: bool) {
        #[cfg(feature = "diagnostics")]
        let _timed = {
            use crate::descriptor::host::drawstat as ds;
            ds::span(ds::TABLES, ds::TABLES_T)
        };
        for res in used {
            let Some(table) = self.table_at(res, compute) else {
                continue;
            };
            let samplers = self.heap_of(table).is_some_and(|h| h.samplers());
            if samplers && !self.past_host(res, compute) {
                self.table_entry(list, res, compute);
            }
        }
    }

    /// Lays out the view tables the stage of `t` reads as lists in the host
    /// list's scratch memory. Returns the handle of the raw view of the one
    /// scratch chunk the stage reads them through, and appends to `made`,
    /// by root parameter, the user-data dword for each table (its list's
    /// byte offset in the chunk, times 8). None when the stage cannot run:
    /// no view heap, a table nothing described, no scratch memory or no
    /// free single slot; `made` is then left as it was.
    pub(super) fn table_lists(
        &mut self,
        list: &HostList,
        xl: &crate::pipeline::Translated,
        plan: &BindPlan,
        compute: bool,
        dwords: &mut Vec<(u8, u32)>,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat as ds;
        #[cfg(feature = "diagnostics")]
        let _timed = (
            ds::span(ds::TABLES, ds::TABLES_T),
            ds::span(ds::LIST_BINDS, ds::LIST_T),
        );
        let bind = self.begin_bind(list)?;
        let use_stage_cache = !cfg!(feature = "diagnostics")
            && crate::draw::bind_opt_enabled()
            && bind.fast
            && xl.host.half_views.is_empty()
            && !plan.table_plans.is_empty()
            && plan.table_plans.len() <= MAX_CACHED_STAGE_TABLES;
        let side = usize::from(compute);
        let plan_ptr = std::ptr::from_ref(plan) as usize;
        let pipeline_id = self.pipeline;
        if use_stage_cache
            && let Some((gpu_ptr, cached_dwords, table_count)) = self.tables.stage_cache[side]
                .lookup(
                    plan_ptr,
                    pipeline_id,
                    self.tables.root_table_gen[side],
                    self.tables.layout_gen,
                    self.cuts,
                    bind.list_id,
                    bind.live_serial,
                    bind.heap_id,
                    &bind.now,
                    crate::tablefill::writes,
                )
        {
            dwords.extend_from_slice(cached_dwords);
            tally(Tally::StandingClean, table_count);
            tally(Tally::StandingUnread, table_count);
            return Some(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_ptr });
        }
        // The bind's vectors live in the state's scratch between binds.
        let mut stage_words = std::mem::take(&mut self.scratch.own_words);
        let mut placed = std::mem::take(&mut self.scratch.placed);
        let mut picked = std::mem::take(&mut self.scratch.table_picks);
        let mut viewed = std::mem::take(&mut self.scratch.viewed);
        stage_words.clear();
        placed.clear();
        let chunk_view = self.lay_out_stage(
            list,
            &bind,
            xl,
            plan,
            compute,
            use_stage_cache,
            dwords,
            (&mut stage_words, &mut placed, &mut picked, &mut viewed),
        );
        self.scratch.own_words = stage_words;
        self.scratch.placed = placed;
        self.scratch.table_picks = picked;
        self.scratch.viewed = viewed;
        #[cfg(feature = "diagnostics")]
        if chunk_view.is_none() {
            ds::add(ds::LIST_DROPPED, 1);
        }
        chunk_view
    }

    /// [`State::table_lists`] with the bind's vectors: the stage's own words
    /// words, where each table is read, the entries a table picks, and the
    /// byte-place entries the stage reads as views.
    ///
    /// A table's list is tl at the first bind that reads it and reused
    /// after ([`State::fit_list`]). A stage reads it as it is unless the
    /// stage is shown an unsigned twin at an entry (`crate::halves`), takes a
    /// fed-heap byte place as a plain slot, or reads past the table's size:
    /// then the stage gets a copy made at this bind with those entries
    /// replaced and the null slot past the end.
    ///
    /// All lists are read through one raw view of one scratch chunk; lists
    /// lying elsewhere are copied into it.
    #[allow(clippy::too_many_arguments)]
    fn lay_out_stage(
        &mut self,
        list: &HostList,
        bind: &Bind<'_>,
        xl: &crate::pipeline::Translated,
        plan: &BindPlan,
        compute: bool,
        allow_stage_cache: bool,
        dwords: &mut Vec<(u8, u32)>,
        (stage_words, placed, picked, viewed): (
            &mut Vec<u32>,
            &mut Vec<Placed>,
            &mut Vec<u32>,
            &mut Vec<(u32, ResourceType)>,
        ),
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        if !xl.host.half_views.is_empty() {
            halves::add(halves::N::Binds, 1);
        }
        let mut cacheable = allow_stage_cache;
        let mut globals = [(0u32, 0u64); MAX_CACHED_STAGE_GLOBALS];
        let mut global_len = 0usize;
        for tp in &plan.table_plans {
            let table_cache = self.place_table(
                list,
                bind,
                xl,
                tp,
                compute,
                (stage_words, placed, picked, viewed),
            )?;
            if cacheable {
                match table_cache {
                    TableCacheInfo::Clean(None) => {}
                    TableCacheInfo::Clean(Some((idx, writes))) => {
                        if !globals[..global_len].iter().any(|&(g, _)| g == idx) {
                            if global_len < MAX_CACHED_STAGE_GLOBALS {
                                globals[global_len] = (idx, writes);
                                global_len += 1;
                            } else {
                                cacheable = false;
                            }
                        }
                    }
                    TableCacheInfo::Uncacheable => cacheable = false,
                }
            }
        }
        // With no view table read here, the stage still reads its view.
        let no_tables = placed.is_empty();
        if no_tables {
            cacheable = false;
            stage_words.push(bind.host.null_slot());
            placed.push(Placed {
                slot: 0,
                from: From::Stage(0),
                len: 1,
                chunk_id: 0,
                offset: 0,
            });
        }
        if !stage_words.is_empty() {
            cacheable = false;
            let (chunk, offset) = self.put(list, bind.heap_id, bind.host, stage_words)?;
            for p in placed.iter_mut() {
                if let From::Stage(start) = p.from {
                    p.chunk_id = chunk;
                    p.offset = offset + 4 * start as u64;
                }
            }
        }
        let (chunk, one) = self.one_chunk(list, bind, compute, stage_words, placed)?;
        #[cfg(feature = "diagnostics")]
        if crate::shows::stale_any() {
            // The slots the lists name that show a destroyed object.
            for p in placed.iter() {
                let words = self.tables.words_of(compute, p, stage_words);
                crate::shows::listed(
                    words,
                    |slot| bind.host.cpu(slot).ptr,
                    || super::report::program_of(self.pipeline, xl),
                );
            }
        }
        let key = (bind.heap_id, chunk);
        let remembered = match bind.fast {
            true => self.tables.last_chunk_view.get(key.0, key.1),
            false => None,
        };
        let view = remembered.or_else(|| {
            let looked_up = self.tables.chunk_views.get(&key).copied()?;
            if bind.fast {
                self.tables.last_chunk_view.set(key.0, key.1, looked_up);
            }
            Some(looked_up)
        });
        let Some(view) = view.filter(|_| one || placed.iter().all(|p| p.chunk_id == chunk)) else {
            once!(
                "draw: dropped, the lists of a stage's tables did not fit in a single scratch chunk"
            );
            return None;
        };
        let handle = bind.host.gpu_handle(view);
        if !no_tables {
            let start_dwords = dwords.len();
            dwords.extend(placed.iter().map(|p| (p.slot, (8 * p.offset) as u32)));
            if cacheable && one && placed.len() <= MAX_CACHED_STAGE_TABLES {
                let mut cached_dwords = [(0u8, 0u32); MAX_CACHED_STAGE_TABLES];
                let added = &dwords[start_dwords..];
                if added.len() <= MAX_CACHED_STAGE_TABLES {
                    cached_dwords[..added.len()].copy_from_slice(added);
                    let side = usize::from(compute);
                    self.tables.stage_cache[side].insert(StageTablesEntry {
                        plan_ptr: std::ptr::from_ref(plan) as usize,
                        pipeline: self.pipeline,
                        root_table_gen: self.tables.root_table_gen[side],
                        layout_gen: self.tables.layout_gen,
                        cuts: self.cuts,
                        list_id: bind.list_id,
                        live_serial: bind.live_serial,
                        heap_id: bind.heap_id,
                        epochs: bind.now,
                        gpu_handle: handle.ptr,
                        table_count: placed.len() as u8,
                        dword_len: added.len() as u8,
                        dwords: cached_dwords,
                        global_len: global_len as u8,
                        globals,
                    });
                }
            }
        }
        Some(handle)
    }

    /// What every table of a bind shares: the view heap, the live serial
    /// (taken before any staged view is looked at) and the counters the
    /// lists stand under (read before any record's slot is loaded, so a
    /// counter that moves later is seen at the next bind).
    fn begin_bind(&mut self, list: &HostList) -> Option<Bind<'static>> {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some(heap) = heap else {
            once!(
                "draw: dropped, a stage reads its tables through lists without a bound view heap"
            );
            return None;
        };
        let host = heap.host()?;
        let heap_id = std::ptr::from_ref(heap) as usize;
        let staged_now = self.tables.staged_in(heap_id, host);
        let serial = self.staged_hold.start();
        let seen = &mut self.tables.seen;
        seen.begin(list, serial);
        let now = seen.epochs(list, crate::descriptor::stage::move_count());
        Some(Bind {
            heap,
            host,
            heap_id,
            staged: staged_now,
            live_serial: serial,
            now,
            fast: crate::perf_flags::opt_fast_record(),
            list_id: list.id(),
        })
    }

    /// One table of the stage's plan: its list made to stand, and where the
    /// stage reads it pushed onto `placed` (with a stage-own copy in `stage_words`
    /// where the stage needs entries replaced).
    fn place_table(
        &mut self,
        list: &HostList,
        bind: &Bind<'_>,
        xl: &crate::pipeline::Translated,
        tp: &crate::pipeline::host::TableBinds,
        compute: bool,
        (stage_words, placed, picked, viewed): (
            &mut Vec<u32>,
            &mut Vec<Placed>,
            &mut Vec<u32>,
            &mut Vec<(u32, ResourceType)>,
        ),
    ) -> Option<TableCacheInfo> {
        #[cfg(not(feature = "diagnostics"))]
        let _ = xl;
        let slot = tp.table_slot;
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return Some(TableCacheInfo::Uncacheable);
        };
        // Not in the view heap: a sampler table, mirrored entry by entry.
        let Some(first) = bind.heap.index(table) else {
            for res in &tp.used {
                if !self.past_host(res, compute) {
                    self.table_entry(list, res, compute);
                }
            }
            return Some(TableCacheInfo::Uncacheable);
        };
        #[cfg(feature = "diagnostics")]
        crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_TABLES, 1);
        let described = match self.tables.roots[usize::from(compute)].get(usize::from(slot)) {
            Some(root) if root.table == table => root.described,
            _ => TableSource::Unknown,
        };
        let picks = self.picks(tp, compute, slot, picked);
        let reads = StageReads {
            named: &tp.entry_kinds,
            bits: &tp.named_mask,
            extra: picks,
        };
        let list_owner = match described {
            TableSource::Filled(_) => Owner::Root(slot),
            TableSource::Global(i) => Owner::Global(i),
            TableSource::Unknown => {
                // Standard D3D12 middleware (such as native Xbox FidelityFX upscaler DLLs)
                // populates its own shader-visible descriptor heap via `Create*View` /
                // `CopyDescriptors*` without calling RAGE's private `tablefill` hooks.
                // When the translated stage declares explicit table entries, synthesize
                // the layout directly from `reads` and rebuild freshly every bind.
                let has_stage_reads =
                    reads.named.iter().any(Option::is_some) || !reads.extra.is_empty();
                if !has_stage_reads {
                    once!(
                        slot,
                        address = format_args!("{table:#x}"),
                        "descriptor table: undescribed (neither filled last on this thread nor a persistent \
                         table), so the draw or dispatch reading it is dropped"
                    );
                    tally(Tally::DroppedUndescribed, 1);
                    return None;
                }
                let side = usize::from(compute);
                let slot_idx = usize::from(slot);
                if slot_idx >= self.tables.roots[side].len() {
                    self.tables.roots[side].resize_with(slot_idx + 1, RootTable::default);
                }
                Owner::Root(slot)
            }
        };
        let write_count = match described {
            TableSource::Global(i) => crate::tablefill::writes(i),
            _ => 0,
        };
        let home = Home {
            part: self.cuts,
            list: bind.list_id,
            live: bind.live_serial,
            heap: bind.heap_id,
            writes: write_count,
        };
        let untouched = !matches!(described, TableSource::Unknown)
            && bind.fast
            && self.tables.find(compute, list_owner).is_some_and(|tl| {
                if tl.owed == 0 {
                    return tl.stands_clean(&home, &bind.now);
                }
                if super::bind_opt_enabled()
                    && tl.stands_for_stage(&home, &bind.now, table, described, tp)
                {
                    UNREAD_OWED_SKIPS.add(0, 1);
                    return true;
                }
                false
            });
        if untouched {
            tally(Tally::StandingClean, 1);
            tally(Tally::StandingUnread, 1);
        } else {
            // Worked on out of its place, with the lent list standing in.
            let stand_in = self.tables.lent.take().unwrap_or_default();
            let mut taken = std::mem::replace(self.tables.list_mut(compute, list_owner), stand_in);
            let fitted = self.fit_list(
                list,
                bind,
                (table, first, described, write_count),
                reads,
                &mut taken,
            );
            self.tables.lent = Some(std::mem::replace(
                self.tables.list_mut(compute, list_owner),
                taken,
            ));
            self.tables.note_layout_change();
            fitted?;
        }
        let reach = (tp.entry_kinds.len() as u32).max(picks.last().map_or(0, |&k| k + 1));
        let unsigned_twins = match tp.half_entry_dwords.is_empty() {
            true => Vec::new(),
            false => {
                entries::half_twins(bind.heap, &self.staged_hold, table, &tp.half_entry_dwords)
            }
        };
        let tl = self.tables.list(compute, list_owner);
        let len = tl.words.len();
        let tl_clean_for_cache = !matches!(described, TableSource::Unknown)
            && tl.owed == 0
            && tl.reusable()
            && tp.root_picked.is_empty()
            && tp.half_entry_dwords.is_empty();
        // Byte-place entries the stage reads whose word its program takes as
        // a plain slot, each with its layout class.
        viewed.clear();
        if !tl.bytes.is_empty() && (tp.all_slot_only || !tp.slot_only_mask.is_empty()) {
            for &k in &tl.bytes {
                let as_slot = tp.all_slot_only || bit(&tp.slot_only_mask, k);
                if as_slot
                    && reads.has(k)
                    && let Some(class) = tl.class_at(k)
                {
                    viewed.push((k, class));
                }
            }
        }
        let read_in_place = unsigned_twins.is_empty() && viewed.is_empty() && len >= reach as usize;
        if read_in_place {
            placed.push(Placed {
                slot,
                from: From::List(list_owner),
                len,
                chunk_id: tl.chunk,
                offset: tl.offset,
            });
        } else {
            let start = self.own_copy(
                list,
                bind,
                list_owner,
                compute,
                (table, slot, reach),
                &unsigned_twins,
                tp.all_slot_only,
                stage_words,
                viewed,
            )?;
            placed.push(Placed {
                slot,
                from: From::Stage(start),
                len: stage_words.len() - start,
                chunk_id: 0,
                offset: 0,
            });
        }
        #[cfg(feature = "diagnostics")]
        self.check_constant_reads(xl, tp, compute, table, stage_words, placed);
        let info = if read_in_place && tl_clean_for_cache {
            let global = match described {
                TableSource::Global(i) => Some((i, write_count)),
                _ => None,
            };
            TableCacheInfo::Clean(global)
        } else {
            TableCacheInfo::Uncacheable
        };
        Some(info)
    }

    /// The entries a table's stage reads besides those it names: picked by
    /// a root constant or moved halves through, sorted, without repeats and
    /// below [`MOST_ENTRIES`].
    fn picks<'p>(
        &self,
        tp: &'p crate::pipeline::host::TableBinds,
        compute: bool,
        slot: u8,
        picked: &'p mut Vec<u32>,
    ) -> &'p [u32] {
        let halves_fit = tp.half_entries.last().is_none_or(|&k| k < MOST_ENTRIES);
        if tp.root_picked.is_empty() && halves_fit {
            return &tp.half_entries;
        }
        picked.clear();
        for index in &tp.root_picked {
            let constant = self.user_value(
                compute,
                index.constant_slot,
                RootType::Constants,
                index.constant_dword,
            );
            // The shader adds a byte offset to the shifted constant; 32 bytes a slot.
            picked.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
        }
        picked.extend_from_slice(&tp.half_entries);
        picked.sort_unstable();
        picked.dedup();
        if picked.last().is_some_and(|&k| k >= MOST_ENTRIES) {
            once!(
                slot,
                "table entry: one selected past the most a list holds is not written"
            );
            picked.retain(|&k| k < MOST_ENTRIES);
        }
        picked
    }

    /// The stage's own copy of a table's list appended to `stage_words`: the list's
    /// words, the null slot out to `reach`, unsigned twins in place and the
    /// byte-place entries in `viewed` replaced by views. Returns where the
    /// copy starts in `stage_words`.
    #[allow(clippy::too_many_arguments)]
    fn own_copy(
        &mut self,
        list: &HostList,
        bind: &Bind<'_>,
        owner: Owner,
        compute: bool,
        (table, slot, reach): (u64, u8, u32),
        unsigned_twins: &[(u32, View, View)],
        every_slot: bool,
        stage_words: &mut Vec<u32>,
        viewed: &[(u32, ResourceType)],
    ) -> Option<usize> {
        let tl = self.tables.list(compute, owner);
        if reach > tl.count {
            once!(
                slot,
                past = reach,
                count = tl.count,
                "table entry: named or selected past the end of its table, the stage is shown the null slot \
                 there"
            );
        }
        let start = stage_words.len();
        stage_words.extend_from_slice(&tl.words);
        stage_words.resize(
            start + tl.words.len().max(reach as usize),
            bind.host.null_slot(),
        );
        // Each twin is made readable as its entry's layout class; a place the
        // layout names nothing at has no record and keeps the null slot.
        let mut on_stack = [None; 8];
        let mut on_heap = Vec::new();
        let classes: &mut [Option<ResourceType>] = if unsigned_twins.len() <= on_stack.len() {
            &mut on_stack[..unsigned_twins.len()]
        } else {
            on_heap.resize(unsigned_twins.len(), None);
            &mut on_heap
        };
        for (class, (k, ..)) in classes.iter_mut().zip(unsigned_twins) {
            *class = tl.class_at(*k);
        }
        if !unsigned_twins.is_empty() {
            halves::add(halves::N::Fresh, 1);
        }
        for ((k, view, twin), class) in unsigned_twins.iter().zip(classes.iter()) {
            if let Some(class) = *class {
                let word = self.twin_entry(list, bind.host, bind.heap_id, view, twin, class)?;
                if let Some(at) = stage_words.get_mut(start + *k as usize) {
                    *at = word;
                }
            }
        }
        if every_slot {
            tally(Tally::ByteSlotViewsAll, viewed.len() as u64);
        }
        for &(k, taken_as) in viewed {
            let handle = table + 32 * u64::from(k);
            let word = self.view_entry(list, bind.host, bind.heap_id, handle, taken_as)?;
            if let Some(at) = stage_words.get_mut(start + k as usize) {
                *at = word;
            }
        }
        Some(start)
    }

    /// Diagnostics: constant views in the heap view this stage reads past
    /// their size (`crate::constcheck::read_past`).
    #[cfg(feature = "diagnostics")]
    fn check_constant_reads(
        &self,
        xl: &crate::pipeline::Translated,
        tp: &crate::pipeline::host::TableBinds,
        compute: bool,
        table: u64,
        stage_words: &[u32],
        placed: &[Placed],
    ) {
        let Some(p) = placed.last() else {
            return;
        };
        let words = self.tables.words_of(compute, p, stage_words);
        for &(dword, end, computed) in &tp.constant_view_reads {
            let entry = dword / 8;
            let in_heap = words
                .get(entry as usize)
                .is_some_and(|w| w & pegasus_shader::emit::CONSTANTS_IN_HEAP != 0);
            if in_heap
                && let Some(View::Constant(address, size)) =
                    crate::descriptor::view(table + 32 * u64::from(entry))
            {
                let at = (std::ptr::from_ref(xl) as usize, tp.table_slot, dword);
                crate::constcheck::read_past(at, address, size, end, computed, || {
                    super::report::program_of(self.pipeline, xl)
                });
            }
        }
    }

    /// Gets every placed list into one scratch chunk: the chunk of the
    /// stage's own words if it has any, else the first table's. Lists in
    /// other chunks are copied together into fresh room; if that room is
    /// in yet another chunk, that becomes the target and the rest follow,
    /// three rounds at most. Returns the chunk and whether every list was
    /// there from the start.
    fn one_chunk(
        &mut self,
        list: &HostList,
        bind: &Bind<'_>,
        compute: bool,
        stage_words: &[u32],
        placed: &mut [Placed],
    ) -> Option<(usize, bool)> {
        let first = placed
            .iter()
            .find(|p| matches!(p.from, From::Stage(_)))
            .unwrap_or(&placed[0]);
        let mut target = first.chunk_id;
        if placed.iter().all(|p| p.chunk_id == target) {
            return Some((target, true));
        }
        for _ in 0..3 {
            let spilled: usize = placed
                .iter()
                .filter(|p| p.chunk_id != target)
                .map(|p| p.len)
                .sum();
            if spilled == 0 {
                break;
            }
            let (fresh_chunk, offset, room) = self.place(list, bind.heap_id, bind.host, spilled)?;
            let mut filled = 0;
            for p in placed.iter_mut().filter(|p| p.chunk_id != target) {
                let words = self.tables.words_of(compute, p, stage_words);
                // SAFETY: `room` has `spilled` words of the list's scratch memory
                // that nothing else writes, and `filled + p.len <= spilled`.
                unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), room.add(filled), p.len) };
                p.chunk_id = fresh_chunk;
                p.offset = offset + 4 * filled as u64;
                if let From::List(owner) = p.from {
                    let moved = self.tables.list_mut(compute, owner);
                    (moved.chunk, moved.offset) = (p.chunk_id, p.offset);
                    self.tables.note_layout_change();
                    tally(Tally::CopiedAhead, 1);
                }
                filled += p.len;
            }
            target = fresh_chunk;
        }
        Some((target, false))
    }
}

/// Cacheability summary returned by [`State::place_table`].
enum TableCacheInfo {
    /// Clean standing in-place view-heap table (`Some((global_idx, writes))` if persistent).
    Clean(Option<(u32, u64)>),
    Uncacheable,
}

#[cfg(test)]
pub(super) fn walked(e: u32, found: &Walk, recorded: bool) -> u32 {
    mark::stamp(e, found.kind, found.owed, found.keeps, recorded)
}

#[cfg(test)]
mod standing_tests {
    use super::*;
    use crate::pipeline::host::TableBinds;

    fn plan(slots: &[usize]) -> TableBinds {
        let len = slots.iter().max().map_or(0, |&k| k + 1);
        let mut entry_kinds = vec![None; len];
        let mut named_mask = vec![0; len.div_ceil(64)];
        for &k in slots {
            entry_kinds[k] = Some(ResourceType::Srv);
            named_mask[k / 64] |= 1u64 << (k % 64);
        }
        TableBinds {
            table_slot: 0,
            used: vec![],
            entry_kinds,
            named_mask,
            root_picked: vec![],
            half_entries: vec![],
            half_entry_dwords: vec![],
            slot_only_mask: vec![],
            all_slot_only: false,
            #[cfg(feature = "diagnostics")]
            constant_view_reads: vec![],
        }
    }

    fn standing() -> TableList {
        let mut tl = TableList {
            made: true,
            count: 130,
            words: vec![0; 130],
            entries: vec![
                0,
                1 | mark::OWED,
                63,
                64 | mark::OWED,
                65,
                128,
                129 | mark::OWED,
            ],
            native_table_addr: 0x2000,
            native_source: TableSource::Global(3),
            ..Default::default()
        };
        tl.owe();
        tl
    }

    #[test]
    fn d47_standing_skips_only_disjoint_reads_and_preserves_later_work() {
        let tl = standing();
        let skip = |slots: &[usize]| {
            tl.stands_for_stage(
                &tl.home,
                &tl.epochs,
                0x2000,
                TableSource::Global(3),
                &plan(slots),
            )
        };
        assert!(skip(&[0]));
        assert!(skip(&[0, 63, 65, 128]));
        for slot in 0..130 {
            assert_eq!(skip(&[slot]), ![1, 64, 129].contains(&slot));
        }
        assert!(!skip(&[0, 63, 64, 128]));
        assert!(!skip(&[63, 65, 129]));
        assert!(!skip(&[130]));
        assert!(!skip(&[]));
        assert_eq!((tl.owed, tl.owing.as_slice()), (3, &[2, 1, 2][..]));
        assert!(!tl.stands_clean(&tl.home, &tl.epochs));
    }

    #[test]
    fn d47_standing_rejects_picks_halves_and_wildcards() {
        let tl = standing();
        let mut tp = plan(&[63]);
        let skip = |tp: &TableBinds| {
            tl.stands_for_stage(&tl.home, &tl.epochs, 0x2000, tl.native_source, tp)
        };
        assert!(skip(&tp));
        tp.root_picked
            .push(pegasus_shader::resource::RootIndexedView {
                table_slot: 0,
                constant_slot: 1,
                constant_dword: 0,
                byte_offset: 64 * 32,
                shift: 5,
            });
        assert!(!skip(&tp));
        tp.root_picked.clear();
        tp.half_entries.push(64);
        tp.half_entry_dwords.push(64 * 8);
        assert!(!skip(&tp));
        tp.half_entries.clear();
        tp.half_entry_dwords.clear();
        tp.all_slot_only = true;
        assert!(!skip(&tp));
    }

    #[test]
    fn d47_standing_rechecks_identity_epochs_and_snapshot() {
        let mut tl = standing();
        let tp = plan(&[0, 128]);
        let (home, now, source) = (tl.home, tl.epochs, tl.native_source);
        let skip = |tl: &TableList| tl.stands_for_stage(&home, &now, 0x2000, source, &tp);
        assert!(skip(&tl));
        assert!(!tl.stands_for_stage(&home, &now, 0x2020, source, &tp));
        assert!(!tl.stands_for_stage(&home, &now, 0x2000, TableSource::Global(4), &tp));
        let mut short_mask = plan(&[0, 129]);
        short_mask.named_mask.pop();
        assert!(!tl.stands_for_stage(&home, &now, 0x2000, source, &short_mask));
        tl.found.push(1);
        assert!(!skip(&tl));
        tl.found.clear();
        tl.home.writes += 1;
        assert!(!skip(&tl));
        tl.home = home;
        for epoch in [
            Epochs { moved: 1, ..now },
            Epochs { textures: 1, ..now },
            Epochs { buffers: 1, ..now },
            Epochs { objects: 1, ..now },
        ] {
            tl.epochs = epoch;
            assert!(!skip(&tl));
        }
        tl.epochs = now;
        tl.owing.pop();
        assert!(!skip(&tl));
        tl.owe();
        assert!(skip(&tl));
        tl.has_snapshot = true;
        assert!(!skip(&tl));
        tl.has_snapshot = false;
        tl.made = false;
        assert!(!skip(&tl));
    }
}

#[cfg(test)]
mod stage_cache_tests {
    use super::*;

    fn sample_entry(plan_ptr: usize, gpu_handle: u64, globals: &[(u32, u64)]) -> StageTablesEntry {
        let mut entry = StageTablesEntry {
            plan_ptr,
            pipeline: 0x5000,
            root_table_gen: 7,
            layout_gen: 3,
            cuts: 1,
            list_id: 99,
            live_serial: 4,
            heap_id: 0x1000,
            epochs: Epochs {
                moved: 10,
                buffers: 20,
                textures: 30,
                objects: 40,
            },
            gpu_handle,
            table_count: 2,
            dword_len: 2,
            ..Default::default()
        };
        entry.dwords[0] = (1, 0x80);
        entry.dwords[1] = (2, 0x140);
        entry.global_len = globals.len() as u8;
        for (i, &g) in globals.iter().enumerate() {
            entry.globals[i] = g;
        }
        entry
    }

    #[test]
    fn stage_cache_hits_and_invalidates_on_every_mutation_dimension() {
        let mut cache = StageTablesCache::default();
        let entry = sample_entry(0xABCD, 0xDEAD_BEEF, &[(5, 11)]);
        cache.insert(entry);

        let ep = entry.epochs;
        // Exact match hits with identical GPU handle and dwords.
        let hit = cache.lookup(0xABCD, 0x5000, 7, 3, 1, 99, 4, 0x1000, &ep, |idx| {
            assert_eq!(idx, 5);
            11
        });
        assert_eq!(hit, Some((0xDEAD_BEEF, &[(1, 0x80), (2, 0x140)][..], 2)));

        // Every single invalidation dimension MUST miss.
        assert!(
            cache
                .lookup(0xABCE, 0x5000, 7, 3, 1, 99, 4, 0x1000, &ep, |_| 11)
                .is_none()
        );
        assert!(
            cache
                .lookup(0xABCD, 0x5001, 7, 3, 1, 99, 4, 0x1000, &ep, |_| 11)
                .is_none()
        );
        assert!(
            cache
                .lookup(0xABCD, 0x5000, 8, 3, 1, 99, 4, 0x1000, &ep, |_| 11)
                .is_none()
        );
        assert!(
            cache
                .lookup(0xABCD, 0x5000, 7, 4, 1, 99, 4, 0x1000, &ep, |_| 11)
                .is_none()
        );
        assert!(
            cache
                .lookup(0xABCD, 0x5000, 7, 3, 2, 99, 4, 0x1000, &ep, |_| 11)
                .is_none()
        );
        assert!(
            cache
                .lookup(0xABCD, 0x5000, 7, 3, 1, 100, 4, 0x1000, &ep, |_| 11)
                .is_none()
        );
        assert!(
            cache
                .lookup(0xABCD, 0x5000, 7, 3, 1, 99, 5, 0x1000, &ep, |_| 11)
                .is_none()
        );
        assert!(
            cache
                .lookup(0xABCD, 0x5000, 7, 3, 1, 99, 4, 0x2000, &ep, |_| 11)
                .is_none()
        );
        assert!(
            cache
                .lookup(0xABCD, 0x5000, 7, 3, 1, 99, 4, 0x1000, &ep, |_| 12)
                .is_none()
        );

        for bad_ep in [
            Epochs { moved: 11, ..ep },
            Epochs { buffers: 21, ..ep },
            Epochs { textures: 31, ..ep },
            Epochs { objects: 41, ..ep },
        ] {
            assert!(
                cache
                    .lookup(0xABCD, 0x5000, 7, 3, 1, 99, 4, 0x1000, &bad_ep, |_| 11)
                    .is_none()
            );
        }

        // Clearing invalidates all slots.
        cache.clear();
        assert!(
            cache
                .lookup(0xABCD, 0x5000, 7, 3, 1, 99, 4, 0x1000, &ep, |_| 11)
                .is_none()
        );
    }

    #[test]
    fn stage_cache_updates_same_plan_in_place_and_evicts_round_robin() {
        let mut cache = StageTablesCache::default();
        for p in 1..=STAGE_CACHE_SLOTS {
            cache.insert(sample_entry(p * 16, (p * 100) as u64, &[]));
        }
        // Re-inserting plan 16 updates in place without evicting others.
        cache.insert(sample_entry(16, 9999, &[]));
        let ep = sample_entry(16, 0, &[]).epochs;
        assert_eq!(
            cache
                .lookup(16, 0x5000, 7, 3, 1, 99, 4, 0x1000, &ep, |_| 0)
                .map(|h| h.0),
            Some(9999)
        );
        for p in 2..=STAGE_CACHE_SLOTS {
            assert_eq!(
                cache
                    .lookup(p * 16, 0x5000, 7, 3, 1, 99, 4, 0x1000, &ep, |_| 0)
                    .map(|h| h.0),
                Some((p * 100) as u64)
            );
        }
        // 5th distinct plan evicts slot 0 cleanly.
        cache.insert(sample_entry(0x500, 5555, &[]));
        assert!(
            cache
                .lookup(16, 0x5000, 7, 3, 1, 99, 4, 0x1000, &ep, |_| 0)
                .is_none()
        );
        assert_eq!(
            cache
                .lookup(0x500, 0x5000, 7, 3, 1, 99, 4, 0x1000, &ep, |_| 0)
                .map(|h| h.0),
            Some(5555)
        );
    }

    #[test]
    fn drop_words_retains_1024_entry_records_while_enforcing_4kib_word_cap() {
        let mut tl = TableList {
            made: true,
            words: Vec::with_capacity(2048),
            records: Vec::with_capacity(512),
            ..Default::default()
        };
        tl.words.push(1);
        tl.records.push([7; 8]);
        tl.drop_words();
        assert_eq!(tl.words.capacity(), 0);
        assert!(tl.records.capacity() >= 512);

        // Oversized > 32 KiB `records` (> 1024 entries) is released.
        tl.records = Vec::with_capacity(2048);
        tl.records.push([9; 8]);
        tl.drop_words();
        assert_eq!(tl.records.capacity(), 0);
    }
}
