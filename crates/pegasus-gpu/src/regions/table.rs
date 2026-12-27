//! The table of the title's reservations: their labels, what we count per
//! reservation, and two lock-free views derived from it (the execute-read
//! reservations and the graphics heap's runs).

use super::seq::Seq;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{RwLock, RwLockReadGuard};

/// The arguments of `XMemVirtualAlloc` a reservation was made with: the
/// allocation type, the XMem flags and the protection with the console's
/// bits above the host's.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) struct Labels {
    pub(crate) kind: u32,
    pub(crate) flags: u64,
    pub(crate) protect: u32,
}

impl Labels {
    /// The write-combined heap: `XMemVirtualAlloc(0, size, MEM_COMMIT |
    /// MEM_RESERVE | 2 MiB pages, 0x283, 0x2404)`, the title's only call
    /// with memtype 2 (at 0x141E1D4D6; `xmem_alloc_from_wc_heap` hands out
    /// its memory). No other of its 23 calls passes these three values: the
    /// coherent heaps pass 0x183 and 0x22004, the nocache arena 64 KiB pages
    /// and 0x42404, the depth targets' own allocations 0x2004, the alias pool
    /// 64 KiB pages and 0x23. The buffers with cpu_kind 0 or 1 come from it
    /// (`crate::wcheap`).
    pub(crate) const WC_HEAP: Labels = Labels {
        kind: 0x2000_3000,
        flags: 0x283,
        protect: 0x2404,
    };

    /// The alias pool: `XMemVirtualAlloc(0, size, MEM_RESERVE | 64 KiB
    /// pages, 0x23, 0x2404)`, made only by `xmem_aliaspool_reserve_va` (at
    /// 0x145EB1FA0). The pager's view of the pool passes 0x23 with 0x2004
    /// (not write-combined); the write-combined and graphics heaps commit,
    /// the latter with flags 0x27. Write-combined GPU read-write memory that
    /// only physical pages back.
    pub(crate) const POOL: Labels = Labels {
        kind: 0x2040_2000,
        flags: 0x23,
        protect: 0x2404,
    };

    /// "GPU coherent" in the protection: the coherent heaps (memtypes 0, 4
    /// and 5, the general heap; flags 0x183, protection 0x22004), where the
    /// buffers with cpu_kind 2 and 3 live.
    const COHERENT_BIT: u32 = 1 << 17;

    /// "GPU execute-read" in the protection. On the graphics heap only the
    /// transient pool carries it (the census line of reservation
    /// 0xce90000+0x1b00000 has protection 0x8404); the GPU never writes such
    /// memory.
    const EXECUTE_READ_BIT: u32 = 1 << 15;

    /// The XMem flags of every reservation that makes up the graphics heap.
    pub(crate) const GRAPHICS_HEAP_FLAGS: u64 = 0x27;

    pub(crate) fn is_wc_heap(self) -> bool {
        self == Self::WC_HEAP
    }

    pub(crate) fn is_pool(self) -> bool {
        self == Self::POOL
    }

    pub(crate) fn is_coherent(self) -> bool {
        self.protect & Self::COHERENT_BIT != 0
    }

    fn is_execute_read(self) -> bool {
        self.protect & Self::EXECUTE_READ_BIT != 0
    }

    fn in_graphics_heap(self) -> bool {
        self.flags == Self::GRAPHICS_HEAP_FLAGS
    }

    /// One of the heaps the title commits read-write as it reserves them
    /// (the write-combined heap, and memtypes 0, 4 and 5 "commit 2 MB").
    /// The runtime answers such a call with plain committed memory and no
    /// view, the title changes no protection, and it frees them only as it
    /// ends: their bytes are readable for the run (`crate::safecopy::read`).
    /// The write-combined heap committed as it is used (`crate::wcdemand`)
    /// is still one: a read outside a live allocation commits its page.
    /// Non-coherent CPU write-back read-write memory (`PAGE_READWRITE`, neither
    /// `PAGE_NOCACHE` `0x200` nor `PAGE_WRITECOMBINE` `0x400`, and without
    /// `COHERENT_BIT`). On Xbox Series X the GPU cannot observe CPU writes in
    /// these regions until the title executes `clwb`.
    pub(crate) fn is_wb_non_coherent(self) -> bool {
        const PAGE_NOCACHE: u32 = 0x200;
        const PAGE_WRITECOMBINE: u32 = 0x400;
        let read_write = (self.protect & 0xFF) == 0x04;
        let uncached_or_wc = (self.protect & (PAGE_NOCACHE | PAGE_WRITECOMBINE)) != 0;
        read_write
            && !uncached_or_wc
            && !self.is_coherent()
            && !self.is_wc_heap()
            && !self.is_pool()
    }

    pub(crate) fn is_committed_heap(self) -> bool {
        // MEM_COMMIT in the type; PAGE_READWRITE in the host's byte.
        let (commits, read_write) = (self.kind & 0x1000 != 0, self.protect & 0xff == 0x04);
        (self.is_wc_heap() || self.is_coherent()) && commits && read_write
    }
}

/// The reason a buffer's host copy read title memory: the bytes were never
/// copied (`First`); the write watch or the guards said they were written
/// since (`Written`); the memory is not watched and is copied whole at every
/// refresh (`Unwatched`); a root view is read whole by the engine's size
/// with nothing asked (`BySize`); a final range is copied once per
/// generation (`FinalRange`, `crate::finals`).
#[derive(Clone, Copy)]
pub(crate) enum ReadReason {
    First,
    OurWrite,
    NotWatched,
    RootViewBySize,
    FinalRange,
}

pub(super) const WHYS: usize = 5;

/// Events counted with their bytes: how many begin in a reservation, and
/// the bytes of each that lie in it.
#[derive(Clone, Copy)]
pub(super) enum Event {
    /// Refreshes of a buffer's host copy, and the bytes asked about.
    Refreshing,
    /// Reads of title memory into a buffer's host copy.
    CopyRead,
    /// Reads of title memory for any purpose (textures, compares and
    /// diagnostics too).
    AnyRead,
    /// Ranges compared after a submission.
    Compare,
    /// In memory the GPU owns: refreshes of host copies asked for and not
    /// made.
    SkippedRefresh,
    /// In memory the GPU owns: shader writes declared on host copies and not
    /// compared or put back.
    NotCompared,
    /// The title's GPU copies with a side in memory the GPU owns, done on
    /// the card between host copies instead of in title memory.
    CardCopy,
}

pub(super) const EVENTS: usize = 7;

/// What is counted for one reservation (or for memory in none).
pub(super) struct Tally {
    pub(super) events: [[AtomicU64; 2]; EVENTS],
    /// Microseconds of refreshes that start here.
    pub(super) refresh_us: AtomicU64,
    /// Microseconds those refreshes spent asking the write watch or the
    /// guards which pages were written.
    pub(super) ask_us: AtomicU64,
    /// Bytes of compared ranges that start here put back into title memory.
    pub(super) written_back: AtomicU64,
    /// Bytes written here by copies done in title memory
    /// (`crate::host::copy_mapped`), where the GPU owns it.
    pub(super) into_owned: AtomicU64,
    /// Bytes read into buffers' host copies, by [`ReadReason`].
    pub(super) why: [AtomicU64; WHYS],
}

impl Tally {
    pub(super) const fn new() -> Self {
        Self {
            events: [const { [const { AtomicU64::new(0) }; 2] }; EVENTS],
            refresh_us: AtomicU64::new(0),
            ask_us: AtomicU64::new(0),
            written_back: AtomicU64::new(0),
            into_owned: AtomicU64::new(0),
            why: [const { AtomicU64::new(0) }; WHYS],
        }
    }

    fn bump(&self, event: Event, began_here: bool, bytes: usize) {
        let [count, sum] = &self.events[event as usize];
        if began_here {
            count.fetch_add(1, Relaxed);
        }
        sum.fetch_add(bytes as u64, Relaxed);
    }
}

pub(super) struct Reservation {
    pub(super) base: usize,
    pub(super) len: usize,
    pub(super) labels: Labels,
    pub(super) tally: Tally,
}

impl Reservation {
    pub(super) fn end(&self) -> usize {
        self.base.saturating_add(self.len)
    }

    fn holds(&self, at: usize) -> bool {
        self.base <= at && at - self.base < self.len
    }
}

/// Every reservation told, in the order told. One inside another (the parts
/// of a placeholder the title split, each with its own labels) is kept
/// beside it: an address belongs to the smallest that holds it, the first
/// told of equals.
pub(super) static TABLE: RwLock<Vec<Reservation>> = RwLock::new(Vec::new());
/// The counts for memory in no reservation.
pub(super) static OUTSIDE: Tally = Tally::new();

pub(super) fn table() -> RwLockReadGuard<'static, Vec<Reservation>> {
    TABLE.read().unwrap_or_else(|e| e.into_inner())
}

/// The reservation `at` belongs to.
pub(super) fn holder(table: &[Reservation], at: usize) -> Option<&Reservation> {
    table.iter().filter(|r| r.holds(at)).min_by_key(|r| r.len)
}

/// Notes the reservation in the table (new labels for one told again with
/// the same range; its counts stay) and republishes the views.
pub(super) fn note(base: usize, len: usize, labels: Labels) {
    let mut table = TABLE.write().unwrap_or_else(|e| e.into_inner());
    match table.iter_mut().find(|r| (r.base, r.len) == (base, len)) {
        Some(known) => known.labels = labels,
        None => table.push(Reservation {
            base,
            len,
            labels,
            tally: Tally::new(),
        }),
    }
    VIEWS.post(
        execute_read_runs(&table).as_deref(),
        graphics_runs(&table).as_deref(),
    );
    RES_SNAP.post(&table);
}

// The views. Each is a short list of ranges, published with the table under
// its write lock. A list the view cannot hold exactly is published as
// unknown, and readers then ask the table.

/// Ranges per view.
pub(super) const RUNS: usize = 32;
const WORDS: usize = 2 * (1 + 2 * RUNS);
/// A list's count when it is unknown.
const UNKNOWN: usize = usize::MAX;

/// Capacity of the lock-free reservation metadata snapshot (`RES_SNAP`).
const RES_SNAP_CAP: usize = 128;
const RES_SNAP_WORDS: usize = 1 + 4 * RES_SNAP_CAP;

/// Sequence-locked snapshot of `(base, len, flags, protect)` for every
/// reservation in [`TABLE`] up to [`RES_SNAP_CAP`]. Answers `with_flags` and
/// overlapped `execute_read` queries without touching `TABLE.read()`.
pub(super) struct ResSnap {
    words: Seq<RES_SNAP_WORDS>,
}

impl ResSnap {
    pub(super) const fn new() -> Self {
        Self { words: Seq::new() }
    }

    pub(super) fn post(&self, table: &[Reservation]) {
        self.words.write(|w| {
            if table.len() > RES_SNAP_CAP {
                w[0].store(UNKNOWN, Relaxed);
                return;
            }
            w[0].store(table.len(), Relaxed);
            for (k, r) in table.iter().enumerate() {
                let at = 1 + 4 * k;
                w[at].store(r.base, Relaxed);
                w[at + 1].store(r.len, Relaxed);
                w[at + 2].store(r.labels.flags as usize, Relaxed);
                w[at + 3].store(r.labels.protect as usize, Relaxed);
            }
        });
    }

    pub(super) fn with_flags(&self, xmem: u64) -> Option<Vec<(usize, usize)>> {
        self.words
            .read(|w| {
                let count = w[0].load(Relaxed);
                if count > RES_SNAP_CAP {
                    return None;
                }
                let mut found = Vec::new();
                for k in 0..count {
                    let at = 1 + 4 * k;
                    if w[at + 2].load(Relaxed) as u64 == xmem {
                        found.push((w[at].load(Relaxed), w[at + 1].load(Relaxed)));
                    }
                }
                Some(found)
            })
            .flatten()
    }

    pub(super) fn execute_read(&self, at: usize, end: usize) -> Option<bool> {
        self.words
            .read(|w| {
                let count = w[0].load(Relaxed);
                if count > RES_SNAP_CAP {
                    return None;
                }
                let mut best: Option<(usize, usize, u32)> = None;
                for k in 0..count {
                    let off = 1 + 4 * k;
                    let base = w[off].load(Relaxed);
                    let len = w[off + 1].load(Relaxed);
                    if base <= at && at - base < len && best.is_none_or(|(_, blen, _)| len < blen) {
                        best = Some((base, len, w[off + 3].load(Relaxed) as u32));
                    }
                }
                let Some((home_base, home_len, home_protect)) = best else {
                    return Some(false);
                };
                if home_protect & Labels::EXECUTE_READ_BIT == 0
                    || end > home_base.saturating_add(home_len)
                {
                    return Some(false);
                }
                for k in 0..count {
                    let off = 1 + 4 * k;
                    let base = w[off].load(Relaxed);
                    let len = w[off + 1].load(Relaxed);
                    if at < base && base < end && len < home_len {
                        return Some(false);
                    }
                }
                Some(true)
            })
            .flatten()
    }
}

pub(super) static RES_SNAP: ResSnap = ResSnap::new();

/// The execute-read reservations, if each is the reservation of every
/// address in it: none of the same size or smaller overlaps it (bigger ones
/// around it do not matter, an address belongs to the smallest). With such
/// an overlap, or more than [`RUNS`] of them, `None`.
pub(super) fn execute_read_runs(table: &[Reservation]) -> Option<Vec<(usize, usize)>> {
    let mut runs = Vec::new();
    for (i, r) in table.iter().enumerate() {
        if !r.labels.is_execute_read() {
            continue;
        }
        let overlapped = table.iter().enumerate().any(|(j, other)| {
            j != i && other.len <= r.len && other.base < r.end() && r.base < other.end()
        });
        if overlapped {
            return None;
        }
        runs.push((r.base, r.end()));
    }
    (runs.len() <= RUNS).then_some(runs)
}

/// The graphics heap's reservations as runs of addresses in order, ranges
/// that touch or overlap joined; `None` past [`RUNS`] runs.
pub(super) fn graphics_runs(table: &[Reservation]) -> Option<Vec<(usize, usize)>> {
    let runs = join(
        table
            .iter()
            .filter(|r| r.labels.in_graphics_heap())
            .map(|r| (r.base, r.end()))
            .collect(),
    );
    (runs.len() <= RUNS).then_some(runs)
}

/// `ranges` sorted, those that touch or overlap joined.
fn join(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (lo, hi) in ranges {
        match runs.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => runs.push((lo, hi)),
        }
    }
    runs
}

/// The two views under one sequence lock: the execute-read list's count
/// and pairs, then the graphics heap's.
pub(super) struct Views {
    words: Seq<WORDS>,
}

#[derive(Clone, Copy)]
pub(super) enum View {
    ExecuteRead = 0,
    GraphicsHeap = 1,
}

impl Views {
    pub(super) const fn new() -> Self {
        Self { words: Seq::new() }
    }

    /// Publishes both lists; `None` is unknown. The caller serializes posts.
    pub(super) fn post(
        &self,
        execute_read: Option<&[(usize, usize)]>,
        graphics: Option<&[(usize, usize)]>,
    ) {
        self.words.write(|w| {
            for (view, list) in [execute_read, graphics].into_iter().enumerate() {
                let at = view * (1 + 2 * RUNS);
                match list {
                    Some(list) if list.len() <= RUNS => {
                        w[at].store(list.len(), Relaxed);
                        for (k, &(lo, hi)) in list.iter().enumerate() {
                            w[at + 1 + 2 * k].store(lo, Relaxed);
                            w[at + 2 + 2 * k].store(hi, Relaxed);
                        }
                    }
                    _ => w[at].store(UNKNOWN, Relaxed),
                }
            }
        });
    }

    /// The list of `view` as the closure `each` sees it, pair by pair;
    /// `None` if it is unknown or was being written.
    #[inline]
    fn scan<Found>(
        &self,
        view: View,
        mut each: impl FnMut(usize, usize) -> Option<Found>,
        none: Found,
    ) -> Option<Found> {
        let at = view as usize * (1 + 2 * RUNS);
        self.words
            .read(|w| {
                let count = w[at].load(Relaxed);
                if count > RUNS {
                    return None;
                }
                for k in 0..count {
                    if let Some(found) = each(
                        w[at + 1 + 2 * k].load(Relaxed),
                        w[at + 2 + 2 * k].load(Relaxed),
                    ) {
                        return Some(found);
                    }
                }
                Some(none)
            })
            .flatten()
    }

    /// Whether one range of `view` holds all of `[at, end)`.
    #[inline]
    pub(super) fn holds(&self, view: View, at: usize, end: usize) -> Option<bool> {
        self.scan(
            view,
            |lo, hi| (lo <= at && end <= hi && at < hi).then_some(true),
            false,
        )
    }

    /// The ranges of `view`.
    pub(super) fn list(&self, view: View) -> Option<Vec<(u64, u64)>> {
        let mut seen = [(0u64, 0u64); RUNS];
        let mut n = 0;
        self.scan(
            view,
            |lo, hi| {
                seen[n] = (lo as u64, hi as u64);
                n += 1;
                None::<()>
            },
            (),
        )?;
        Some(seen[..n].to_vec())
    }
}

pub(super) static VIEWS: Views = Views::new();

/// The table's own answer to "does `[at, end)` lie in one execute-read
/// reservation that is the reservation of each of its bytes".
pub(super) fn execute_read_by_table(table: &[Reservation], at: usize, end: usize) -> bool {
    let Some(home) = holder(table, at) else {
        return false;
    };
    home.labels.is_execute_read()
        && end <= home.end()
        && !table
            .iter()
            .any(|r| at < r.base && r.base < end && r.len < home.len)
}

/// The graphics heap's runs worked out afresh from the table (through
/// [`super::with_flags`], which takes the table's lock itself).
pub(super) fn graphics_list() -> Vec<(usize, usize)> {
    join(
        super::with_flags(Labels::GRAPHICS_HEAP_FLAGS)
            .into_iter()
            .map(|(base, len)| (base, base.saturating_add(len)))
            .collect(),
    )
}

/// Walks `[from, to)` in pieces cut at every border of a reservation and
/// hands `each` the counts of the reservation of each piece and the piece.
pub(super) fn spread(
    table: &[Reservation],
    from: usize,
    to: usize,
    mut each: impl FnMut(&Tally, usize, usize),
) {
    let mut at = from;
    while at < to {
        let border = table
            .iter()
            .flat_map(|r| [r.base, r.end()])
            .filter(|&edge| edge > at)
            .min()
            .unwrap_or(!0);
        let stop = border.min(to);
        each(holder(table, at).map_or(&OUTSIDE, |r| &r.tally), at, stop);
        at = stop;
    }
}

/// One `event` over `[from, to)`: counted where it begins, its bytes where
/// they lie.
pub(super) fn event(from: usize, to: usize, event: Event) {
    spread(&table(), from, to, |tally, lo, hi| {
        tally.bump(event, lo == from, hi - lo)
    });
}

/// The counts of the reservation `at` belongs to, for what is counted where
/// a range begins.
pub(super) fn at_start(at: usize, add: impl FnOnce(&Tally)) {
    let table = table();
    add(holder(&table, at).map_or(&OUTSIDE, |r| &r.tally));
}
