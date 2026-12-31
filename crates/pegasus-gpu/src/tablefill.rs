//! What the title says a descriptor table it binds by address holds.
//!
//! # Transient tables
//!
//! For the title a table is made by one fill. When a flush needs a table it
//! takes room in the context's transient page and fills all of it in a
//! single call (`descriptor_table_fill` or
//! `cctx_descriptor_table_fill_impl`, given the table's address and its
//! layout), then binds it within that same call, on that same thread.
//! Nothing writes the table afterwards. A table bound again without a new
//! fill is the same table, since the title drops its cached tables at every
//! list begin and kick. The front end detours both fill functions: once the
//! title's fill has run, the detour leaves the thread a note ([`filled`]),
//! and the bind of that exact address picks it up ([`noted`]).
//!
//! # Persistent tables
//!
//! The tables of the title's global blocks are bound by address with no fill
//! before them. Each is an object the title makes once at init, holding the
//! table's address and its layout (the same layout type), and all of them
//! sit in one array of the title's, read here once the title has made them
//! ([`persistent_tables`]). Their entries change only through the device's
//! `CopyDescriptorsSimple` (`crate::descriptor::copy_simple`), which reports
//! every write here ([`written`]). A table's write count is what a list
//! built from it is valid for ([`writes`]).
//!
//! # What follows
//!
//! A bound address is described in one of those two ways or not at all
//! ([`TableSource`]). `crate::draw` builds its lists from the description
//! (`State::table_lists`) and drops a draw that reads an undescribed table:
//! there is nothing in title memory to derive it from instead.

use std::{
    cell::{Cell, RefCell},
    num::NonZeroU64,
    sync::{
        Mutex, Once, OnceLock,
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
    },
};

/// How a table bound by address is described.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TableSource {
    /// Not the table of the thread's last fill, and no persistent one.
    #[default]
    Unknown,
    /// The table a fill just wrote, with the layout that fill was given
    /// (`rage_desc_table_layout`, title data).
    Filled(u64),
    /// The persistent table at this index of the title's array.
    Global(u32),
}

/// Classes of a layout's entries, in the order the title lays their runs
/// out: shader resource views, then unordered access views, then constant
/// buffer views. An entry given by [`entries`] carries its index in the
/// table in its low bits ([`INDEX`]) and its class above [`CLASS_SHIFT`].
pub(crate) const SRV_RUN: u32 = 0;
pub(crate) const UAV_RUN: u32 = SRV_RUN + 1;
pub(crate) const CBV_RUN: u32 = UAV_RUN + 1;
pub(crate) const CLASS_SHIFT: u32 = u16::BITS;
/// The bits of an entry that hold its index in the table.
pub(crate) const INDEX: u32 = (1 << CLASS_SHIFT) - 1;

/// The byte offsets in a layout: its 8-byte header (the table's size in
/// slots, then one byte per run), and the first of its entry words.
const HEADER_AT: u64 = 8;
const WORDS_AT: u64 = 24;
/// Layout words encode a ten-bit descriptor slot.
const LAYOUT_SLOTS: u32 = 1 << 10;

/// A fill no bind has picked up yet: the table's address and its layout.
#[derive(Clone, Copy)]
struct Note {
    table: u64,
    layout: NonZeroU64,
}

thread_local! {
    /// The calling thread's last fill, until its bind picks it up.
    static LAST_FILL: Cell<Option<Note>> = const { Cell::new(None) };
}

/// Once-only warnings.
static WARNED_ODD_LAYOUT: Once = Once::new();
static WARNED_PAST_SIZE: Once = Once::new();

/// The title has just filled the whole table at `table` as `layout` lays it
/// out. `table` is the CPU address, which is also what the bind passes, as
/// the layer's heaps use one address for CPU and GPU. The front end's
/// detours of both fill functions call this after the title's function
/// returns, on the filling thread. A fill no bind follows (a table of no
/// slots on a compute flush) leaves a note that the next fill replaces.
///
/// The transient fill takes the shader views' word count from +11 and the
/// unordered views' from +13, while the persistent writer adds +10 and +12
/// to those. A transient layout with +10 or +12 set would therefore be read
/// from the wrong words by the title's own fill; such fills are counted, and
/// the first is reported.
pub fn filled(table_at: u64, layout_at: u64) {
    add(Tally::FillsNoted, 1);
    let note = NonZeroU64::new(layout_at).map(|layout| Note {
        table: table_at,
        layout,
    });
    if note.is_some() {
        let runs = layout_header(layout_at).to_le_bytes();
        let size = u32::from(u16::from_le_bytes([runs[0], runs[1]]));
        if size > 0 {
            crate::descriptor::invalidate_native_range(table_at, size);
        }
        if runs[2] != 0 || runs[4] != 0 {
            add(Tally::OddFillLayouts, 1);
            WARNED_ODD_LAYOUT.call_once(|| {
                tracing::warn!(
                    layout = format_args!("{:#x}", layout_at),
                    "descriptor tables: a transient fill's layout sets byte +10 or +12, which that fill never \
                     reads (reported once; counted)"
                );
            });
        }
    }
    LAST_FILL.set(note);
}

/// If the calling thread's last fill wrote the table at `table`, which it
/// is binding now, picks up that note and gives its layout. A table with a
/// note was just filled, whatever was bound at that address before.
pub(crate) fn noted(bound: u64) -> Option<u64> {
    let note = LAST_FILL.get().filter(|n| n.table == bound)?;
    LAST_FILL.set(None);
    Some(note.layout.get())
}

/// The description of the table at `bound` when the calling thread binds it
/// with no fill of its own before: the persistent table starting there, if
/// one does.
pub(crate) fn unfilled(bound: u64) -> TableSource {
    match read_tables().and_then(|t| t.starting_at(bound)) {
        Some(index) => TableSource::Global(index),
        None => TableSource::Unknown,
    }
}

/// A layout's 8-byte header (`layout + 8..+16`: the size in slots, then the
/// run bytes) in one unaligned load, cheap enough to check a cached parse
/// against.
#[inline]
pub(crate) fn layout_header(layout: u64) -> u64 {
    // SAFETY: `layout` points at a `rage_desc_table_layout` (title data),
    // whose header is these 8 bytes.
    unsafe { ((layout + HEADER_AT) as *const u64).read_unaligned() }
}

/// One parsed layout in a thread's cache; `address` 0 marks an unused slot
/// (a layout at 0 is never parsed).
struct Parsed {
    address: u64,
    header: u64,
    as_persistent: bool,
    size: u32,
    words: Vec<u32>,
    /// One bit per declared class, populated only on a promoted lookup.
    classes: Vec<u8>,
}

impl Parsed {
    const UNUSED: Parsed = Parsed {
        address: 0,
        header: 0,
        as_persistent: false,
        size: 0,
        words: Vec::new(),
        classes: Vec::new(),
    };

    fn is(&self, address: u64, header: u64, as_persistent: bool) -> bool {
        (self.address, self.header, self.as_persistent) == (address, header, as_persistent)
    }
}

/// Size of each thread's direct-mapped cache of parsed layouts (power of two).
const CACHED_LAYOUTS: usize = 256;

thread_local! {
    /// Parsed layouts. Layouts are immutable shader-effect data of the
    /// title; checking the header as well as the address also covers a
    /// layout being replaced at the same address.
    static PARSED: RefCell<[Parsed; CACHED_LAYOUTS]> =
        const { RefCell::new([const { Parsed::UNUSED }; CACHED_LAYOUTS]) };
}

/// The cache slot of a layout, apart for its persistent reading.
#[inline(always)]
fn cache_slot(address: u64, as_persistent: bool) -> usize {
    let mixed = (address >> 4) ^ (address >> 11) ^ (address >> 19);
    (mixed as usize ^ usize::from(as_persistent)) & (CACHED_LAYOUTS - 1)
}

#[cfg(test)]
thread_local! {
    static MEMBERSHIP_SCANS: Cell<usize> = const { Cell::new(0) };
    pub(crate) static LAYOUT_LOOKUPS: Cell<usize> = const { Cell::new(0) };
}

/// Promotion must prove exact membership even when descriptor epochs match.
/// Index the immutable layout once, leaving ordinary table walks unchanged.
#[inline]
pub(crate) fn declares(of: TableSource, index: u32, class: u32) -> bool {
    declares_all(of, [(index, class)])
}

/// Check just the requested slots, in any order, under one current layout header.
#[inline]
pub(crate) fn declares_all(of: TableSource, slots: impl IntoIterator<Item = (u32, u32)>) -> bool {
    with_layout(of, |layout| {
        slots
            .into_iter()
            .all(|(index, class)| layout.declares(index, class))
    })
    .unwrap_or(false)
}

impl Parsed {
    #[inline]
    fn declares(&mut self, index: u32, class: u32) -> bool {
        if index >= self.size || index >= LAYOUT_SLOTS || class > CBV_RUN {
            return false;
        }
        if self.classes.is_empty() {
            #[cfg(test)]
            MEMBERSHIP_SCANS.set(MEMBERSHIP_SCANS.get() + 1);
            self.classes.resize(self.size.min(LAYOUT_SLOTS) as usize, 0);
            for &word in &self.words {
                self.classes[(word & INDEX) as usize] |= 1 << (word >> CLASS_SHIFT);
            }
        }
        // Only one class may name this slot. Reject holes and conflicting runs.
        self.classes[index as usize] == 1 << class
    }
}

/// Appends to `into` the entries of the table `of` describes, each its
/// index in the table with its class at [`CLASS_SHIFT`], read from its
/// layout now or taken from the thread's cache when the layout's address
/// and header match. Gives the table's size in slots; nothing for an
/// undescribed table or one without a layout. An entry naming an index at
/// or past the size is left out (reported once).
pub(crate) fn entries(of: TableSource, into: &mut Vec<u32>) -> Option<u32> {
    with_layout(of, |layout| {
        into.extend_from_slice(&layout.words);
        layout.size
    })
}

#[inline]
fn with_layout<T>(of: TableSource, use_layout: impl FnOnce(&mut Parsed) -> T) -> Option<T> {
    let (address, as_persistent) = match of {
        TableSource::Filled(at) => (at, false),
        TableSource::Global(index) => (read_tables()?.layout(index)?, true),
        TableSource::Unknown => (0, false),
    };
    if address == 0 {
        return None;
    }
    #[cfg(test)]
    LAYOUT_LOOKUPS.set(LAYOUT_LOOKUPS.get() + 1);
    let header = layout_header(address);
    let slot = cache_slot(address, as_persistent);
    PARSED.with_borrow_mut(|cache| {
        let kept = &mut cache[slot];
        if !kept.is(address, header, as_persistent) {
            kept.words.clear();
            kept.classes.clear();
            kept.size = parse(address, header, as_persistent, &mut kept.words);
            kept.address = address;
            kept.header = header;
            kept.as_persistent = as_persistent;
        }
        Some(use_layout(kept))
    })
}

/// Reads the entry words of the layout at `address` (whose header is
/// `header`) into `into` and gives the table's size in slots. The run
/// lengths are taken as the title's code that fills such a table takes
/// them: a transient fill uses bytes +11, +13 and +15; the persistent
/// writer adds +10 to the first and +12 to the second.
fn parse(address: u64, header: u64, as_persistent: bool, into: &mut Vec<u32>) -> u32 {
    let h = header.to_le_bytes();
    let size = u32::from(u16::from_le_bytes([h[0], h[1]]));
    let run =
        |own: u8, added: u8| u32::from(own) + if as_persistent { u32::from(added) } else { 0 };
    let shader_end = run(h[3], h[2]);
    let unordered_end = shader_end + run(h[5], h[4]);
    let total = unordered_end + u32::from(h[7]);
    into.reserve(total as usize);
    for position in 0..total {
        // SAFETY: the layout's entry words, title data; `total` of them
        // follow the header.
        let word = unsafe {
            ((address + WORDS_AT + 4 * u64::from(position)) as *const u32).read_unaligned()
        };
        let index = (word >> 16) & (LAYOUT_SLOTS - 1);
        if index >= size {
            WARNED_PAST_SIZE.call_once(|| {
                tracing::warn!(
                    layout = format_args!("{:#x}", address),
                    k = index,
                    count = size,
                    "descriptor tables: a layout lists an entry beyond the table's size; skipped (reported once)"
                );
            });
            continue;
        }
        let class = if position < shader_end {
            SRV_RUN
        } else if position < unordered_end {
            UAV_RUN
        } else {
            CBV_RUN
        };
        into.push(index | class << CLASS_SHIFT);
    }
    size
}

/// Where the front end found the title's array of persistent table objects
/// ([`persistent_tables`]).
struct ObjectsPlace {
    array: AtomicUsize,
    pointers: AtomicUsize,
    made_flag: AtomicUsize,
    layout_at: AtomicUsize,
    table_at: AtomicUsize,
}

static OBJECTS_PLACE: ObjectsPlace = ObjectsPlace {
    array: AtomicUsize::new(0),
    pointers: AtomicUsize::new(0),
    made_flag: AtomicUsize::new(0),
    layout_at: AtomicUsize::new(0),
    table_at: AtomicUsize::new(0),
};

/// Tells where the title keeps its persistent tables: `pointers` pointers
/// from `array`, each to a table object with its layout pointer at
/// `layout_at` (the pointer's low two bits are the table's root index) and
/// the table's address at `table_at`. A null pointer is a block with no
/// layout. The title makes every object in one call at init and then sets
/// the byte at `made_flag`; the array is read once that byte is set. The
/// front end calls this before the title starts.
pub fn persistent_tables(
    array: usize,
    pointers: usize,
    made_flag: usize,
    layout_at: usize,
    table_at: usize,
) {
    let place = &OBJECTS_PLACE;
    place.array.store(array, Relaxed);
    place.pointers.store(pointers, Relaxed);
    place.made_flag.store(made_flag, Relaxed);
    place.layout_at.store(layout_at, Relaxed);
    place.table_at.store(table_at, Relaxed);
}

/// A persistent table's bytes in the view heap, `[start, end)`, and its
/// index in the title's array.
struct TableBytes {
    start: u64,
    end: u64,
    index: u32,
}

/// What is kept per index of the title's array: the table's layout (0 for
/// no table) and the writes into it so far.
struct PerIndex {
    layout_ptr: u64,
    writes: AtomicU64,
}

/// The persistent tables, read once.
struct Tables {
    /// Sorted by start address.
    by_start: Vec<TableBytes>,
    /// By index in the title's array.
    per_index: Box<[PerIndex]>,
    /// The lowest start and the highest end of all of them.
    bounds: (u64, u64),
}

impl Tables {
    /// The index of the table whose bytes start at `address`.
    fn starting_at(&self, address: u64) -> Option<u32> {
        let at = self.by_start.partition_point(|t| t.start < address);
        let found = self.by_start.get(at)?;
        (found.start == address).then_some(found.index)
    }

    /// The layout of the table at `index`, if the array has that index.
    fn layout(&self, index: u32) -> Option<u64> {
        self.per_index.get(index as usize).map(|p| p.layout_ptr)
    }
}

static TABLES: OnceLock<Tables> = OnceLock::new();

/// The persistent tables, read from the title's array the first time they
/// are asked for after the title has made them; nothing before that or if
/// the front end gave no place for them.
fn read_tables() -> Option<&'static Tables> {
    if let Some(ready) = TABLES.get() {
        return Some(ready);
    }
    let place = &OBJECTS_PLACE;
    let array = place.array.load(Relaxed);
    let pointers = place.pointers.load(Relaxed);
    let made_flag = place.made_flag.load(Relaxed);
    let layout_at = place.layout_at.load(Relaxed);
    let table_at = place.table_at.load(Relaxed);
    if array == 0 || pointers == 0 || made_flag == 0 {
        return None;
    }
    // SAFETY: a byte in the title's image, at the place the front end gave.
    if unsafe { (made_flag as *const u8).read_volatile() } == 0 {
        return None;
    }
    let mut by_start = Vec::with_capacity(pointers);
    let mut per_index = Vec::with_capacity(pointers);
    for index in 0..pointers {
        // SAFETY: entry `index` of the title's array of object pointers,
        // in its image.
        let object = unsafe { (array as *const usize).add(index).read_volatile() };
        let mut layout_ptr = 0;
        if object != 0 {
            // SAFETY: a table object the title made at init, alive until
            // the title shuts down.
            let (tagged, start) = unsafe {
                (
                    ((object + layout_at) as *const u64).read(),
                    ((object + table_at) as *const u64).read(),
                )
            };
            let untagged = tagged & !3;
            if untagged != 0 && start != 0 {
                // The table's size in slots, from its layout (title data).
                let header = layout_header(untagged).to_le_bytes();
                let size = u64::from(u16::from_le_bytes([header[0], header[1]]));
                layout_ptr = untagged;
                by_start.push(TableBytes {
                    start,
                    end: start + 32 * size,
                    index: index as u32,
                });
            }
        }
        per_index.push(PerIndex {
            layout_ptr,
            writes: AtomicU64::new(0),
        });
    }
    by_start.sort_by_key(|t| t.start);
    let lowest = by_start.first().map_or(0, |t| t.start);
    let highest = by_start.iter().map(|t| t.end).max().unwrap_or(0);
    let ready = TABLES.get_or_init(|| Tables {
        by_start,
        per_index: per_index.into_boxed_slice(),
        bounds: (lowest, highest),
    });
    tracing::debug!(
        tables = ready.by_start.len(),
        "descriptor tables: persistent tables read from the title's objects, spanning {:#x} to {:#x}",
        ready.bounds.0,
        ready.bounds.1
    );
    Some(ready)
}

/// How many writes persistent table `index` has had so far.
pub(crate) fn writes(index: u32) -> u64 {
    let Some(read) = TABLES.get() else {
        return 0;
    };
    read.per_index
        .get(index as usize)
        .map_or(0, |p| p.writes.load(Relaxed))
}

/// The device wrote the view descriptors in bytes `[from, from + bytes)`:
/// every persistent table those bytes touch counts one more write.
pub(crate) fn written(from: u64, bytes: u64) {
    let Some(read) = TABLES.get() else {
        return;
    };
    let stop = from + bytes;
    let (lowest, highest) = read.bounds;
    if stop <= lowest || from >= highest {
        return;
    }
    // The tables do not overlap, so begin with the last one starting at or
    // before `from`.
    let first = read
        .by_start
        .partition_point(|t| t.start <= from)
        .saturating_sub(1);
    for touched in &read.by_start[first..] {
        if touched.start >= stop {
            break;
        }
        if touched.end > from {
            read.per_index[touched.index as usize]
                .writes
                .fetch_add(1, Relaxed);
        }
    }
}

/// What is counted about the tables' lists, from the start.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Tally {
    /// Fills noted by [`filled`].
    FillsNoted,
    /// Lists built for transient tables and for persistent ones, and the
    /// entries in all of them.
    ListsFromFills,
    ListsFromGlobals,
    ListEntries,
    /// Entries named by where their bytes sit in the heap view
    /// (`crate::draw`'s `bytes_word`); views made from such bytes at a bind
    /// for a stage whose program takes the entry's word as a bare slot; and
    /// of those, the ones for a program that takes every entry of the table
    /// that way (a replacement shader, or a table it reaches at a computed
    /// place).
    ByteEntries,
    ByteSlotViews,
    ByteSlotViewsAll,
    /// Binds whose table list was standing with nothing owed by the entries
    /// the stage reads, and of those, the ones where no entry of the list
    /// was owed at all (none read).
    StandingClean,
    StandingUnread,
    /// Binds that made the entries their stage reads readable, and how many
    /// entries that was.
    MadeReadable,
    MadeReadableEntries,
    /// Standing lists whose entries were taken again (a record's staged slot
    /// may have moved); whose entries' work was owed again because the host
    /// list's buffer or texture view bits were emptied; and whose buffer
    /// object copies' entries were owed again because a write lock on an
    /// object opened.
    TakenAgain,
    OwedForEmptied,
    OwedForOpened,
    /// Lists copied ahead into the scratch chunk a bind reads.
    CopiedAhead,
    /// Transient lists built from the list of the previous fill at the same
    /// root slot (`crate::draw`'s `State::stand`): such lists, the entries
    /// carried over, and the lists that stayed where they were because no
    /// word changed.
    CarriedLists,
    CarriedEntries,
    CarriedInPlace,
    /// Diagnostics check of carried entries: words compared with what a
    /// fresh build finds, and those that differed.
    #[cfg(feature = "diagnostics")]
    CheckCompared,
    #[cfg(feature = "diagnostics")]
    CheckDifferent,
    /// Carried words a build finds differently that are not counted as
    /// different: the slot belongs to an ended set of views of per-frame
    /// memory, and the list's word shows the same view until the list ends.
    #[cfg(feature = "diagnostics")]
    CheckSetEnded,
    /// Root arguments at a bind, as `crate::draw`'s `Sent` has them: the
    /// tables, views and constant blocks sent to the host list, each followed by the count of
    /// those not sent because the list already had them.
    TablesSent,
    TablesKept,
    ViewsSent,
    ViewsKept,
    ConstantsSent,
    ConstantsKept,
    /// Draws and dispatches dropped because a table had no description.
    DroppedUndescribed,
    /// Fills whose layout sets +10 or +12.
    OddFillLayouts,
}

/// How many kinds [`Tally`] has.
const COUNTS: usize = 1 + Tally::OddFillLayouts as usize;

/// Totals of every thread, from the start.
static TOTALS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// A thread's counts not yet added to [`TOTALS`], and the calls of [`add`]
/// since they last were.
struct Unflushed {
    by_kind: [Cell<u64>; COUNTS],
    calls: Cell<u32>,
}

thread_local! {
    static UNFLUSHED: Unflushed = const {
        Unflushed {
            by_kind: [const { Cell::new(0) }; COUNTS],
            calls: Cell::new(0),
        }
    };
}

/// A thread moves its pending counts to [`TOTALS`] every this many calls.
const FLUSH_EVERY: u32 = 256;

impl Unflushed {
    fn add(&self, kind: usize, by: u64) {
        let count = &self.by_kind[kind];
        count.set(count.get() + by);
        let calls = self.calls.get() + 1;
        if calls < FLUSH_EVERY {
            self.calls.set(calls);
            return;
        }
        self.calls.set(0);
        for (total, pending) in TOTALS.iter().zip(&self.by_kind) {
            let moved = pending.replace(0);
            if moved != 0 {
                total.fetch_add(moved, Relaxed);
            }
        }
    }
}

/// Counts `amount` more of `kind`. The recording threads count at every bind of
/// every table, so each thread keeps its own counts and adds them to the
/// totals once per [`FLUSH_EVERY`] calls (a report misses what threads
/// still hold, fewer than that many calls each), and only where a report is
/// printed: a diagnostics build, or with the card's times on. Rare counts
/// that mean an assumption broke go straight to the totals, always.
#[inline(always)]
pub(crate) fn add(kind: Tally, amount: u64) {
    if let Tally::DroppedUndescribed | Tally::OddFillLayouts = kind {
        TOTALS[kind as usize].fetch_add(amount, Relaxed);
        return;
    }
    if cfg!(feature = "diagnostics") || crate::cardzones::times() {
        UNFLUSHED.with(|u| u.add(kind as usize, amount));
    }
}

/// Per frame over `frames`, the counts since the last call with the same
/// `baseline`.
fn since(baseline: &Mutex<[u64; COUNTS]>, frames: f64) -> [f64; COUNTS] {
    let mut last = baseline
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut per_frame = [0.0; COUNTS];
    for ((rate, total), before) in per_frame.iter_mut().zip(&TOTALS).zip(last.iter_mut()) {
        let now = total.load(Relaxed);
        *rate = now.wrapping_sub(*before) as f64 / frames;
        *before = now;
    }
    per_frame
}

/// The report's text for the per-frame counts `rates`.
fn text(rates: &[f64; COUNTS]) -> String {
    let of = |kind: Tally| rates[kind as usize];
    let mut words = format!(
        "{:.0} fills noted; lists built: {:.0} transient, {:.0} persistent, {:.0} entries, of which {:.0} named by \
         their bytes' place in the heap view; views made from such bytes for programs taking the entry as a bare \
         slot {:.1}, for programs taking every entry so {:.1}",
        of(Tally::FillsNoted),
        of(Tally::ListsFromFills),
        of(Tally::ListsFromGlobals),
        of(Tally::ListEntries),
        of(Tally::ByteEntries),
        of(Tally::ByteSlotViews),
        of(Tally::ByteSlotViewsAll),
    );
    words += &format!(
        "; binds of a standing list: {:.0} owing nothing for the entries their stage reads ({:.0} with no entry \
         owed at all, none read), {:.0} making {:.0} entries readable; standing lists retaken (staged slot may \
         have moved) {:.0}, owed again for emptied bits {:.0}, owed again for an opened write lock on a buffer \
         object {:.0}; lists copied ahead into a bind's scratch chunk {:.1}",
        of(Tally::StandingClean),
        of(Tally::StandingUnread),
        of(Tally::MadeReadable),
        of(Tally::MadeReadableEntries),
        of(Tally::TakenAgain),
        of(Tally::OwedForEmptied),
        of(Tally::OwedForOpened),
        of(Tally::CopiedAhead),
    );
    words += &format!(
        "; draws or dispatches dropped for an undescribed table {:.1}; fills with +10 or +12 set in their layout \
         {:.1}; transient lists built from the previous fill's list at their root slot {:.0}, entries carried \
         {:.0}, lists left in place (no word changed) {:.0}",
        of(Tally::DroppedUndescribed),
        of(Tally::OddFillLayouts),
        of(Tally::CarriedLists),
        of(Tally::CarriedEntries),
        of(Tally::CarriedInPlace),
    );
    words += &format!(
        "; root arguments at a bind, sent and skipped as already held by the host list: tables {:.0} and {:.0}, \
         views {:.0} and {:.0}, constant blocks {:.0} and {:.0}",
        of(Tally::TablesSent),
        of(Tally::TablesKept),
        of(Tally::ViewsSent),
        of(Tally::ViewsKept),
        of(Tally::ConstantsSent),
        of(Tally::ConstantsKept),
    );
    #[cfg(feature = "diagnostics")]
    {
        words += &format!(
            "; check: carried words compared with a fresh build {:.0}, different {:.3}, plus {:.3} slots of an \
             ended set of per-frame memory views",
            of(Tally::CheckCompared),
            of(Tally::CheckDifferent),
            of(Tally::CheckSetEnded),
        );
    }
    words
}

/// The line of the diagnostics report (`crate::descriptor::host::drawstat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    static LAST_LINE: Mutex<[u64; COUNTS]> = Mutex::new([0; COUNTS]);
    // The baseline moves only when the line is printed, as the counts are
    // taken inside the macro's arguments.
    tracing::debug!(
        "  descriptor tables from the title's fills, per frame: {}",
        text(&since(&LAST_LINE, frames))
    );
}

/// Part of the card-times report (`PEGASUS_CARD_TIMES`): the counts since
/// the previous report, over the frames it covers (`over`).
pub(crate) fn report(over: f64) {
    static LAST_REPORT: Mutex<[u64; COUNTS]> = Mutex::new([0; COUNTS]);
    tracing::info!(
        "descriptor tables from the title's fills (PEGASUS_CARD_TIMES), per frame over {over:.0} frames: {}",
        text(&since(&LAST_REPORT, over))
    );
}

#[cfg(test)]
mod pinned {
    //! Pinned against the code before the rewrite, through the functions
    //! other modules call.
    use super::*;

    /// A `rage_desc_table_layout` in leaked memory: the table's size in
    /// slots, the run bytes at +10, +11, +12, +13 and +15, then the words.
    fn fake_layout(slots: u16, runs: [u8; 5], words: &[u32]) -> u64 {
        let mut bytes = vec![0u8; 24 + 4 * words.len()];
        bytes[8..10].copy_from_slice(&slots.to_le_bytes());
        for (at, n) in [10, 11, 12, 13, 15].into_iter().zip(runs) {
            bytes[at] = n;
        }
        for (n, w) in words.iter().enumerate() {
            bytes[24 + 4 * n..28 + 4 * n].copy_from_slice(&w.to_le_bytes());
        }
        let mut aligned = vec![0u64; bytes.len().div_ceil(8)];
        for (i, b) in bytes.iter().enumerate() {
            aligned[i / 8] |= u64::from(*b) << (8 * (i % 8));
        }
        Box::leak(aligned.into_boxed_slice()).as_ptr() as u64
    }

    fn word(index: u32) -> u32 {
        index << 16 | 0xABCD
    }

    #[test]
    fn d47_space2_repeated_membership_checks_share_one_layout_scan() {
        let layout = fake_layout(
            1024,
            [0, 3, 0, 2, 1],
            &[word(1), word(1), word(2), word(2), word(9), word(1023)],
        );
        let source = TableSource::Filled(layout);
        MEMBERSHIP_SCANS.set(0);
        for _ in 0..4 {
            assert!(declares(source, 1, SRV_RUN));
            assert!(!declares(source, 2, SRV_RUN));
            assert!(!declares(source, 2, UAV_RUN));
            assert!(!declares(source, 3, CBV_RUN));
            assert!(declares(source, 9, UAV_RUN));
            assert!(declares(source, 1023, CBV_RUN));
            assert!(!declares(source, 1024, CBV_RUN));
        }
        assert_eq!(MEMBERSHIP_SCANS.get(), 1);
    }

    #[test]
    fn d47_space2_batched_membership_matches_individual_checks_with_one_lookup() {
        let source = TableSource::Filled(fake_layout(
            1024,
            [0, 3, 0, 2, 1],
            &[word(1), word(1), word(2), word(2), word(9), word(1023)],
        ));
        for last in [
            (9, UAV_RUN),
            (2, SRV_RUN),
            (2, UAV_RUN),
            (3, CBV_RUN),
            (9, SRV_RUN),
            (1024, CBV_RUN),
            (1, CBV_RUN + 1),
        ] {
            let slots = [(1023, CBV_RUN), (1, SRV_RUN), last];
            let expected = slots.iter().all(|&(i, class)| declares(source, i, class));
            LAYOUT_LOOKUPS.set(0);
            assert_eq!(declares_all(source, slots), expected, "{last:?}");
            assert_eq!(LAYOUT_LOOKUPS.get(), 1);
        }
        assert!(!declares_all(TableSource::Unknown, [(0, SRV_RUN)]));
    }

    #[test]
    fn d47_space2_batched_membership_refreshes_a_reused_layout_address() {
        let mut layout = [0u32, 0, 3 | (1 << 24), 1 << 24, 0, 0, word(0), word(2)];
        let source = TableSource::Filled(layout.as_ptr() as u64);
        let slots = [(2, CBV_RUN), (0, SRV_RUN)];
        assert!(declares_all(source, slots));
        layout[3] = 1 << 8; // Move slot 2 from the CBV run to the UAV run.
        let same = TableSource::Filled(layout.as_ptr() as u64);
        assert_eq!(source, same);
        assert!(!declares_all(same, slots));
        assert!(declares_all(same, [(2, UAV_RUN), (0, SRV_RUN)]));
        assert!(!declares(same, 2, CBV_RUN));
    }

    #[test]
    fn d47_space2_rechecks_layout_header_at_the_same_address() {
        let mut layout = [0u32, 0, 1 | (1 << 24), 0, 0, 0, word(0)];
        let at = layout.as_ptr() as u64;
        assert!(declares(TableSource::Filled(at), 0, SRV_RUN));
        // Same slot, same extent, new run class. Even a baseline walk between
        // promoted binds must invalidate the old membership index.
        layout[2] = 1;
        layout[3] = 1 << 8;
        let source = TableSource::Filled(layout.as_ptr() as u64);
        assert_eq!(source, TableSource::Filled(at));
        let mut words = Vec::new();
        assert_eq!(entries(source, &mut words), Some(1));
        assert_eq!(words, [UAV_RUN << CLASS_SHIFT]);
        assert!(!declares(source, 0, SRV_RUN));
        assert!(declares(source, 0, UAV_RUN));
    }

    #[test]
    fn a_transient_layout_reads_runs_11_13_15() {
        // +10 and +12 are set but a transient fill reads only +11, +13, +15:
        // 2 shader views, 2 unordered views (one past the size), 1 constant.
        let layout = fake_layout(
            8,
            [1, 2, 1, 2, 1],
            &[word(0), word(2), word(5), word(9), word(1)],
        );
        let mut out = vec![0xDEAD];
        assert_eq!(entries(TableSource::Filled(layout), &mut out), Some(8));
        assert_eq!(out, vec![0xDEAD, 0, 2, 5 | 1 << 16, 1 | 2 << 16]);
        // Again, from the thread's cache: the same.
        let mut again = Vec::new();
        assert_eq!(entries(TableSource::Filled(layout), &mut again), Some(8));
        assert_eq!(again, vec![0, 2, 5 | 1 << 16, 1 | 2 << 16]);
        assert_eq!(layout_header(layout), 0x0100_0201_0201_0008);
        assert_eq!(entries(TableSource::Unknown, &mut again), None);
        assert_eq!(entries(TableSource::Filled(0), &mut again), None);
        assert_eq!(again.len(), 4);
        assert_eq!(
            (SRV_RUN, UAV_RUN, CBV_RUN, CLASS_SHIFT, INDEX),
            (0, 1, 2, 16, 0xFFFF)
        );
    }

    #[test]
    fn a_fill_leaves_a_note_its_bind_takes() {
        let layout = fake_layout(4, [0, 1, 0, 0, 0], &[word(3)]);
        filled(0x5000, layout);
        assert_eq!(noted(0x6000), None);
        assert_eq!(noted(0x5000), Some(layout));
        assert_eq!(noted(0x5000), None);
        filled(0x7000, 0);
        assert_eq!(noted(0x7000), None);
        filled(0x7000, layout);
        filled(0x8000, layout);
        assert_eq!(noted(0x7000), None);
        assert_eq!(noted(0x8000), Some(layout));
    }

    #[test]
    fn an_odd_layout_and_a_dropped_draw_are_always_counted() {
        static BEFORE: Mutex<[u64; COUNTS]> = Mutex::new([0; COUNTS]);
        let _ = since(&BEFORE, 1.0);
        filled(0x9000, fake_layout(2, [1, 0, 0, 0, 0], &[]));
        filled(0x9000, fake_layout(2, [0, 0, 1, 0, 0], &[]));
        filled(0x9000, fake_layout(2, [0, 3, 0, 3, 3], &[]));
        let _ = noted(0x9000);
        add(Tally::DroppedUndescribed, 3);
        let per = since(&BEFORE, 2.0);
        assert_eq!(per[Tally::OddFillLayouts as usize], 1.0);
        assert_eq!(per[Tally::DroppedUndescribed as usize], 1.5);
    }

    #[test]
    fn persistent_tables_by_address_and_their_writes() {
        // Objects: the layout pointer at +0 (low two bits the root index),
        // the table's address at +8.
        let a = fake_layout(4, [1, 1, 1, 0, 1], &[word(0), word(1), word(2), word(3)]);
        let b = fake_layout(2, [0, 1, 0, 0, 0], &[word(1)]);
        let object = |layout: u64, table: u64| -> usize {
            Box::leak(Box::new([layout, table])).as_ptr() as usize
        };
        let array: &'static [usize; 4] = Box::leak(Box::new([
            object(a | 2, 0x10_0400),
            0,
            object(b, 0x10_0000),
            object(0, 0x10_0800),
        ]));
        let made: &'static u8 = Box::leak(Box::new(1u8));
        persistent_tables(array.as_ptr() as usize, 4, made as *const u8 as usize, 0, 8);

        assert_eq!(unfilled(0x10_0400), TableSource::Global(0));
        assert_eq!(unfilled(0x10_0000), TableSource::Global(2));
        assert_eq!(unfilled(0x10_0020), TableSource::Unknown);
        assert_eq!(unfilled(0x10_0800), TableSource::Unknown);

        // Persistent runs: +10 and +11, +12 and +13, +15.
        let mut out = Vec::new();
        assert_eq!(entries(TableSource::Global(0), &mut out), Some(4));
        assert_eq!(out, vec![0, 1, 2 | 1 << 16, 3 | 2 << 16]);
        // The same layout has different runs when read as a transient fill.
        assert!(declares(TableSource::Global(0), 1, SRV_RUN));
        assert!(declares(TableSource::Filled(a), 1, CBV_RUN));
        assert!(!declares(TableSource::Filled(a), 1, SRV_RUN));
        assert!(declares(TableSource::Global(0), 1, SRV_RUN));
        out.clear();
        assert_eq!(entries(TableSource::Global(2), &mut out), Some(2));
        assert_eq!(out, vec![1]);
        assert_eq!(entries(TableSource::Global(1), &mut out), None);
        assert_eq!(entries(TableSource::Global(9), &mut out), None);

        // Table 2 is [0x10_0000, 0x10_0040), table 0 [0x10_0400, 0x10_0480).
        assert_eq!((writes(0), writes(1), writes(2), writes(7)), (0, 0, 0, 0));
        written(0x10_0020, 0x20);
        written(0x10_0040, 0x3C0);
        written(0x10_0000, 0x1000);
        written(0x10_047F, 1);
        written(0x10_0480, 0x100);
        written(0x0F_0000, 0x1_0000);
        assert_eq!((writes(0), writes(1), writes(2)), (2, 0, 2));
    }
}
