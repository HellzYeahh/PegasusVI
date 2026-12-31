//! The title's reservations of memory and the labels it gave them.
//!
//! A console reservation says who may touch its memory: the flags of
//! `XMemVirtualAlloc` name the processors that reach it (CPU, GPU or both),
//! and its protection carries, above the host's bits, the GPU's access,
//! write-combining and coherence. The host has no such bits and
//! `pegasus_hle` drops them when it reserves; this module keeps them by
//! address and answers from them:
//!
//! - which heap an address is in (the write-combined heap, the coherent
//!   heaps, the heaps committed for the run, the graphics heap, execute-read
//!   memory);
//! - which memory the GPU owns: the alias pool's reservation, and buffers
//!   taken from the write-combined heap for their lifetime. The host copies
//!   of such memory are the only holders of its bytes;
//! - in diagnostics builds, what this crate does with the memory of each
//!   reservation (refreshes of host copies, bytes read, compared and put
//!   back), logged with the copy statistics.
//!
//! The answers on hot paths take no lock: heap lists that only grow are
//! linked lists published link by link ([`kept`]), and the owned ranges and
//! the views of the table are summarized under sequence locks ([`seq`]).

// Only diagnostics builds call the counting and logging.
#![cfg_attr(
    not(feature = "diagnostics"),
    allow(
        dead_code,
        reason = "the counting and logging run in diagnostics builds"
    )
)]

#[cfg(test)]
mod checks;
mod kept;
mod notes;
mod owned;
mod report;
mod seq;
mod table;

pub(crate) use notes::FellBack;
pub(crate) use table::ReadReason;
use table::{Event, Labels, VIEWS, View};

use kept::KeptRanges;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::{panic::Location, sync::OnceLock};

/// Where the write-combined heap was reserved.
static WC_HEAPS: KeptRanges = KeptRanges::new();
/// Reservations labelled GPU coherent.
static COHERENT: KeptRanges = KeptRanges::new();
/// The heaps committed read-write as they were reserved
/// ([`Labels::is_committed_heap`]).
static COMMITTED: KeptRanges = KeptRanges::new();
/// Non-coherent CPU write-back reservations (`protect` is `PAGE_READWRITE` without
/// WC/nocache/coherent bits), where Xbox hardware requires explicit `clwb` flushes.
static WB_NON_COHERENT: KeptRanges = KeptRanges::new();

/// Reservations told since the start.
static TOLD: AtomicU64 = AtomicU64::new(0);

/// The title reserved `[origin, origin + size)`, passing `XMemVirtualAlloc`
/// the allocation type `alloc`, the XMem flags `xmem` and the protection
/// `guard`. `by_title`: the title chose the address (a part of a reservation
/// of its own); otherwise we did.
pub fn reserved(origin: usize, size: usize, alloc: u32, xmem: u64, guard: u32, by_title: bool) {
    if size == 0 {
        return;
    }
    TOLD.fetch_add(1, Relaxed);
    let labels = Labels {
        kind: alloc,
        flags: xmem,
        protect: guard,
    };
    owned::place(origin, size, labels, by_title);
    if labels.is_wc_heap() && WC_HEAPS.add(origin, size) {
        tracing::debug!(
            origin = format_args!("{origin:#x}"),
            size = format_args!("{size:#x}"),
            "write-combined heap reserved (the final ranges of its buffers)"
        );
    }
    for (list, belongs) in [
        (&COHERENT, labels.is_coherent()),
        (&COMMITTED, labels.is_committed_heap()),
        (&WB_NON_COHERENT, labels.is_wb_non_coherent()),
    ] {
        if belongs {
            list.add(origin, size);
        }
    }
    table::note(origin, size, labels);
}

/// How many reservations were told so far: what a list from [`with_flags`]
/// is as old as.
pub(crate) fn reservations_told() -> u64 {
    TOLD.load(Relaxed)
}

/// Every reservation made with XMem flags `xmem`, as (base, bytes).
pub(crate) fn with_flags(xmem: u64) -> Vec<(usize, usize)> {
    table::RES_SNAP.with_flags(xmem).unwrap_or_else(|| {
        table::table()
            .iter()
            .filter(|r| r.labels.flags == xmem)
            .map(|one| (one.base, one.len))
            .collect()
    })
}

/// Whether a call of `XMemVirtualAlloc` with these three arguments is the
/// one that reserves the write-combined heap ([`Labels::WC_HEAP`]).
pub(crate) fn is_wc_heap(alloc: u32, xmem: u64, guard: u32) -> bool {
    Labels {
        kind: alloc,
        flags: xmem,
        protect: guard,
    }
    .is_wc_heap()
}

/// Whether one reservation of the write-combined heap holds all of
/// `[addr, addr + size)`; a `size` of 0 asks about the byte at `addr`.
#[inline]
pub(crate) fn in_wc_heap(addr: usize, size: usize) -> bool {
    WC_HEAPS.holds(addr, size)
}

/// Whether any byte of `[addr, addr + size)` is in the write-combined heap.
#[inline]
pub(crate) fn meets_wc_heap(addr: usize, size: usize) -> bool {
    WC_HEAPS.meets(addr, size)
}

/// The pieces of `[first, stop)` in the write-combined heap, in order.
#[cfg(feature = "diagnostics")]
pub(crate) fn wc_heap_parts(first: usize, stop: usize) -> Vec<(usize, usize)> {
    WC_HEAPS.clip(first, stop)
}

/// Whether one reservation labelled GPU coherent holds all of
/// `[addr, addr + size)`; a `size` of 0 asks about the byte at `addr`.
#[inline]
pub(crate) fn in_coherent(addr: usize, size: usize) -> bool {
    COHERENT.holds(addr, size)
}

/// Whether one heap committed for the run holds all of `[addr, addr + size)`; a
/// `size` of 0 asks about the byte at `addr`.
#[inline]
pub(crate) fn in_committed_heap(addr: usize, size: usize) -> bool {
    COMMITTED.holds(addr, size)
}

/// Whether `[addr, addr + size)` lies wholly inside a non-coherent CPU
/// write-back reservation where console hardware requires explicit `clwb`
/// writebacks before GPU consumption.
#[inline]
pub(crate) fn in_wb_non_coherent(addr: usize, size: usize) -> bool {
    WB_NON_COHERENT.holds(addr, size)
}

/// Whether `[addr, addr + size)` lies in one reservation labelled GPU
/// execute-read that is the smallest reservation of each of its bytes (no
/// smaller reservation with labels of its own lies across the range).
#[inline]
pub(crate) fn in_execute_read(addr: usize, size: usize) -> bool {
    let end = addr.saturating_add(size.max(1));
    VIEWS
        .holds(View::ExecuteRead, addr, end)
        .or_else(|| table::RES_SNAP.execute_read(addr, end))
        .unwrap_or_else(|| table::execute_read_by_table(&table::table(), addr, end))
}

/// Whether `[addr, end)` lies in the graphics heap (its reservations that
/// touch counted as one run).
#[inline]
pub(crate) fn in_graphics_heap(addr: usize, end: usize) -> bool {
    if end <= addr {
        return true;
    }
    VIEWS
        .holds(View::GraphicsHeap, addr, end)
        .unwrap_or_else(|| {
            table::graphics_list()
                .iter()
                .any(|&(lo, hi)| lo <= addr && end <= hi)
        })
}

/// The graphics heap as runs `[start, end)` in order, reservations that
/// touch joined: its transient pool and frame heaps with the pools and
/// record regions beside them. The title hands its memory out anew every
/// frame; the reservations stand for the run.
pub(crate) fn graphics_heap_runs() -> Vec<(u64, u64)> {
    VIEWS.list(View::GraphicsHeap).unwrap_or_else(|| {
        table::graphics_list()
            .into_iter()
            .map(|(lo, hi)| (lo as u64, hi as u64))
            .collect()
    })
}

// The memory the GPU owns.
//
// The alias pool is the reservation `xmem_aliaspool_reserve_va` makes for
// the render targets and pass-lifetime buffers of the alias groups; the
// placer maps the same physical pages under resources whose passes do not
// overlap. The title's code neither writes nor reads a pool resource's bytes
// with the CPU, and gives none of them initial data. Mirrored like other
// title memory, each copy-back into one resource marked the pages of every
// resource sharing them as written, and the next refresh of each read them
// again (128 MB a frame, none of it written by the title). So a host copy of
// a range wholly in the pool is card memory with no CPU side: never
// refreshed from title memory, its shader writes not snapshotted, compared
// or put back, and the title's GPU copies to or from it made on the card
// between host copies (`crate::list`).
//
// Buffers of the write-combined heap taken by `crate::wcheap` are the GPU's
// in the same way from their creation to their release.

/// Whether memory the GPU owns holds all of `[addr, addr + size)`; a `size` of 0
/// asks about the byte at `addr`.
#[inline]
pub(crate) fn owned(addr: usize, size: usize) -> bool {
    owned::OWNED.owned(addr, size)
}

/// Whether any byte of `[addr, addr + size)` is memory the GPU owns.
#[inline]
pub(crate) fn touches_owned(addr: usize, size: usize) -> bool {
    owned::OWNED.touches_owned(addr, size)
}

/// Whether any byte of `[addr, addr + size)` is in a taken buffer: title memory
/// there no longer has the bytes the GPU keeps.
#[inline]
pub(crate) fn touches_taken(addr: usize, size: usize) -> bool {
    owned::OWNED.touches_taken(addr, size)
}

/// Whether one taken buffer holds all of `[addr, addr + size)`.
#[inline]
pub(crate) fn in_taken(addr: usize, size: usize) -> bool {
    owned::OWNED.in_taken(addr, size)
}

/// The starts of the taken buffers sharing a byte with `[addr, addr + size)`,
/// highest first.
pub(crate) fn taken_meeting(addr: usize, size: usize) -> Vec<usize> {
    owned::OWNED.taken_meeting(addr, size)
}

/// The taken GPU-owned byte spans `[lo, hi)` sharing a byte with `[addr, addr + size)`,
/// ascending.
pub(crate) fn taken_ranges_meeting(addr: usize, size: usize) -> Vec<(usize, usize)> {
    owned::OWNED.taken_ranges_meeting(addr, size)
}

/// All GPU-owned byte spans `[lo, hi)` (both alias pool and taken WC-heap buffers)
/// sharing a byte with `[addr, addr + size)`, ascending.
pub(crate) fn owned_ranges_meeting(addr: usize, size: usize) -> Vec<(usize, usize)> {
    owned::OWNED.owned_ranges_meeting(addr, size)
}

/// The write-combined heap's buffer `[origin, origin + size)` is the GPU's
/// from now on (`crate::wcheap`). False, with nothing changed, if any of it
/// is the GPU's already.
pub(crate) fn take(origin: usize, size: usize) -> bool {
    owned::take(origin, size)
}

/// The buffer taken at `origin` is no longer the GPU's (its release, or a
/// creation that failed). False if nothing was taken at `origin`.
pub(crate) fn untake(origin: usize) -> bool {
    owned::untake(origin)
}

/// How many buffers are taken at present, and how many bytes they span.
pub(crate) fn taken_totals() -> [u64; 2] {
    [
        owned::TAKEN_COUNT.load(Relaxed),
        owned::TAKEN_BYTES.load(Relaxed),
    ]
}

/// The alias pool's reservations now, as (start, end) in order.
pub(crate) fn alias_pool_ranges() -> Vec<(usize, usize)> {
    owned::OWNED.pool_ranges()
}

/// How many times the title reserved its alias pool: the first placement
/// and one at every frame reset. A reservation at an earlier one's
/// addresses is a new placement with other pages under it.
pub(crate) fn alias_pool_placements() -> u64 {
    owned::PLACEMENTS.load(Relaxed)
}

/// The alias pool's reservation that holds `addr`.
#[inline]
pub(crate) fn pool_range_of(addr: usize) -> Option<(usize, usize)> {
    owned::OWNED.pool_range_of(addr)
}

/// How `pegasus_hle`, which maps the title's physical pages
/// (`XMemMapPhysicalPages`), says what is mapped in `[lo, hi)` now: for each
/// 64 KiB page of title memory there that shows a physical page, its address
/// and a name of that page in two numbers (one physical page has the same
/// name at every address it shows at). `false`, with nothing listed, when it
/// cannot say without waiting.
pub type MappedPages = fn(lo: usize, hi: usize, found: &mut Vec<(usize, [usize; 2])>) -> bool;

/// [`MappedPages`] once `pegasus_hle` has given it.
static MAPPED_PAGES: OnceLock<MappedPages> = OnceLock::new();

/// `pegasus_hle` gives the way to ask what physical pages are mapped where:
/// for the alias pool's layout on the host ([`pool_pages`]) and its log line.
pub fn mapped_pages_from(ask: MappedPages) {
    // Given once; a second offer is the same function.
    let _ = MAPPED_PAGES.set(ask);
}

/// The pages of title memory in `[first, stop)` that show a physical page now,
/// in address order, each with the page's name ([`MappedPages`]). `None`
/// when `pegasus_hle` cannot say without waiting or gave no way to ask.
pub(crate) fn pool_pages(first: usize, stop: usize) -> Option<Vec<(usize, [usize; 2])>> {
    let ask = MAPPED_PAGES.get()?;
    let mut found = Vec::new();
    ask(first, stop, &mut found).then_some(found)
}

/// Logs what the alias pool holds on the card and in physical pages: the
/// host copies of buffers in it (`crate::shadow`) and of textures
/// (`texture_spans`: each one's title memory start and end and its host copy's
/// bytes, from `crate::resource::texture_census`), and the physical pages the title
/// mapped under it: how many distinct ones, how many of its addresses show
/// one, and which lie under a host copy. The title maps one physical page
/// under several resources whose passes do not overlap; a host copy is
/// memory of its own per resource.
///
/// With `PEGASUS_ALIAS_POOL_DUMP=1` also a line for each resource of the
/// pool the layer knows (`every`: every texture whose object lies in it with
/// its host copy's bytes or 0 and its kind; then the buffers' host copies)
/// with the physical pages under it numbered for the dump: which resources
/// share pages, to work out offline how the host could share memory.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_pool(
    texture_spans: &[(usize, usize, u64)],
    every: &[(usize, usize, u64, usize)],
) {
    report::log_pool(texture_spans, every);
}

// Counting, per reservation (diagnostics builds call these).

/// A refresh of a host copy asked about `[first, first + size)` and took `micros`;
/// the time counts where it begins.
pub(crate) fn refreshed(first: usize, size: usize, micros: u64) {
    table::event(first, first + size, Event::Refreshing);
    table::at_start(first, |t| {
        t.refresh_us.fetch_add(micros, Relaxed);
    });
}

/// Title memory `[first, stop)` was read into a buffer's host copy.
pub(crate) fn read(first: usize, stop: usize) {
    table::event(first, stop, Event::CopyRead);
}

/// Title memory `[first, stop)` is read into a buffer's host copy for reason
/// `reason` (beside [`read`]; reads no caller explains show as the gap).
pub(crate) fn why(first: usize, stop: usize, reason: ReadReason) {
    #[cfg(feature = "diagnostics")]
    {
        use crate::finals::TitleReader as R;
        crate::finals::announce_reader(match reason {
            ReadReason::RootViewBySize => R::RootViewBySize,
            ReadReason::FinalRange => R::SingleCopy,
            ReadReason::First | ReadReason::OurWrite | ReadReason::NotWatched => R::SubmitRefresh,
        });
    }
    table::spread(&table::table(), first, stop, |t, lo, hi| {
        t.why[reason as usize].fetch_add((hi - lo) as u64, Relaxed);
    });
}

/// A refresh that begins at `first` spent `micros` finding out which pages
/// had been written.
pub(crate) fn asked(first: usize, micros: u64) {
    table::at_start(first, |t| {
        t.ask_us.fetch_add(micros, Relaxed);
    });
}

/// `size` bytes at `first` were read by one of the two functions every read of
/// title memory goes through (`crate::host::copy_mapped`, `read_into`).
pub(crate) fn read_any(first: usize, size: usize) {
    table::event(first, first + size, Event::AnyRead);
    #[cfg(feature = "diagnostics")]
    crate::finals::read(first, size);
}

/// After a submission, title memory `[first, first + size)` was compared with
/// what shaders left in its host copy, and `put_back` bytes were put back.
pub(crate) fn compared(first: usize, size: usize, put_back: usize) {
    table::event(first, first + size, Event::Compare);
    table::at_start(first, |t| {
        t.written_back.fetch_add(put_back as u64, Relaxed);
    });
}

/// A refresh of a host copy of memory the GPU owns was asked for
/// `[first, first + size)` and not made.
pub(crate) fn kept(first: usize, size: usize) {
    table::event(first, first + size, Event::SkippedRefresh);
}

/// A list's shaders may write `[first, first + size)` of a host copy of memory
/// the GPU owns; nothing is snapshotted, compared or put back.
pub(crate) fn unbacked(first: usize, size: usize) {
    table::event(first, first + size, Event::NotCompared);
}

/// A title GPU copy of `size` bytes from `source` to `dest` was made on the card
/// between host copies; it counts on the side the GPU owns, the destination
/// when both are.
pub(crate) fn on_card(dest: usize, source: usize, size: usize) {
    let side = if owned(dest, size) { dest } else { source };
    table::event(side, side + size, Event::CardCopy);
}

/// A copy made in title memory writes `[dest, dest + size)`: counted where
/// the GPU owns it.
pub(crate) fn into(dest: usize, size: usize) {
    if !touches_owned(dest, size) {
        return;
    }
    table::spread(&table::table(), dest, dest + size, |t, lo, hi| {
        if owned(lo, 1) {
            t.into_owned.fetch_add((hi - lo) as u64, Relaxed);
        }
    });
}

/// Something of kind `what` at `[addr, addr + size)` went through title memory
/// the GPU owns. Counted in every build and said once per kind.
pub(crate) fn refused(what: FellBack, addr: usize, size: usize) {
    notes::refused(what, addr, size);
}

/// A window of title memory outside buffers, `[origin, origin + bytes)`, made
/// for an ask of `[addr, addr + size)` at `asker`, lies partly over a taken
/// buffer. It is mirrored like any window, so on the card it shows title
/// memory's bytes there, not what the GPU wrote into the buffer. Counted
/// with the refusals ([`FellBack::PartOverTaken`]) and said at the debug level:
/// no harm while no ask reads those bytes (an ask inside the buffer gets the
/// buffer's copy, a view through the window reads only its own range).
#[cold]
pub(crate) fn window_over_taken(
    addr: usize,
    size: usize,
    origin: usize,
    bytes: usize,
    asker: &'static Location<'static>,
) {
    notes::window_over_taken(addr, size, origin, bytes, asker);
}

/// How many asks through windows of title memory have read part of a taken
/// buffer since the start. Kept for the diagnostics report (`crate::copystat`);
/// nothing counts into it now that no path makes such an ask.
#[cfg(feature = "diagnostics")]
#[expect(dead_code)]
pub(crate) static WINDOW_READS_TAKEN: AtomicU64 = AtomicU64::new(0);

/// A read of title memory `[addr, addr + size)` made at `reader` met a taken
/// buffer ([`touches_taken`]): what was read is not what the GPU holds, and
/// whatever is made of it (a buffer's copy on the card, a compare) is wrong
/// from there on. Counted, and said as an error for a reader's first 16 and
/// then each that doubles its count, with the buffers met and the frame. (A
/// single warning per reader went unread at the upscaler's level change in
/// three runs.)
#[cold]
pub(crate) fn stale_read(addr: usize, size: usize, reader: &'static Location<'static>) {
    notes::stale_read(addr, size, reader);
}

/// The readers of stale bytes since the start, most bytes first: where,
/// reads, bytes.
pub(crate) fn stale_reader_list() -> Vec<(String, u64, u64)> {
    notes::stale_readers()
}

/// The base of the smallest reservation that holds `addr`, 0 if none.
#[cfg(feature = "diagnostics")]
pub(crate) fn base_of(addr: usize) -> usize {
    report::base_of(addr)
}

/// The reservation at `origin` (as [`base_of`] gives it) in words: its range
/// and what it is, by the heap the layer knows it as or else by its labels.
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(origin: usize) -> String {
    report::describe(origin)
}

/// Logs the counts per frame (the reservations with most bytes read
/// first), the whole table when it changed, and the memory the GPU owns.
pub(crate) fn log(frames: f64) {
    report::log(frames);
}
