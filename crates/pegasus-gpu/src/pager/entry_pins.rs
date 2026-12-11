//! Pins of the allocator as the front end drives it, written against the code before its
//! rewrite: resource maps handed out and given back through `alloc_map` and `free_map` over a
//! real reserved arena, with the title's counters in test memory. Every step writes what it
//! saw (destinations as offsets from the arena, the title's counters, which arena pages the
//! system has committed, broken invariants, per-frame counts, lock calls) into one text whose
//! hash is pinned.

use super::tally::{Tally, take, take_breaches};
use super::*;
use core::fmt::Write;
use std::sync::atomic::{AtomicI64, AtomicUsize};
use std::sync::{Mutex, Once, OnceLock};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc, VirtualQuery,
};

/// Calls of the title's lock functions: taken, given.
static LOCK_CALLS: [AtomicI64; 2] = [const { AtomicI64::new(0) }; 2];

extern "system" fn take_lock(_: usize) {
    LOCK_CALLS[0].fetch_add(1, Relaxed);
}

extern "system" fn give_lock(_: usize) {
    LOCK_CALLS[1].fetch_add(1, Relaxed);
}

/// Ranges a pretend storage read still writes.
static BUSY: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
/// Every question the allocator asked about reads in flight, as offsets from the arena.
static ASKED_BUSY: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static ARENA_BASE: AtomicUsize = AtomicUsize::new(0);

fn busy(at: usize, len: usize) -> bool {
    let base = ARENA_BASE.load(Relaxed);
    ASKED_BUSY
        .lock()
        .unwrap()
        .push((at.wrapping_sub(base), len));
    BUSY.lock()
        .unwrap()
        .iter()
        .any(|&(from, n)| from < at + len && at < from + n)
}

/// The title's globals: used, budget, starved (a byte), peak, then ten category budgets.
fn counters() -> &'static mut [u64; 16] {
    static AT: OnceLock<usize> = OnceLock::new();
    let at = *AT.get_or_init(|| Box::leak(Box::new([0u64; 16])) as *mut [u64; 16] as usize);
    // SAFETY: leaked for the process; only the one test below touches it, and the allocator
    // reads it under the pretend lock inside the calls this test makes.
    unsafe { &mut *(at as *mut [u64; 16]) }
}

/// A fresh arena of `pages` pages (one page more is reserved past it, to see that nothing
/// strays there), opened as the allocator's, with the title's counters reset.
fn fresh(pages: usize, budget: u64) -> usize {
    static FIXTURE: Once = Once::new();
    FIXTURE.call_once(|| {
        let c = counters();
        let at = c.as_ptr() as usize;
        install(
            Title {
                lock_global: 0x1234,
                lock_call: take_lock as *const () as usize,
                unlock_call: give_lock as *const () as usize,
                bytes_used: at,
                byte_budget: at + 8,
                starved_count: at + 16,
                peak_bytes: at + 24,
                category_table: at + 32,
            },
            busy,
            None,
        );
    });
    // SAFETY: a fresh reservation of our own.
    let base = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            (pages + 1) * PAGE,
            MEM_RESERVE,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(base, 0);
    let c = counters();
    *c = [0; 16];
    c[1] = budget;
    for (i, b) in c[4..14].iter_mut().enumerate() {
        *b = (i as u64 + 1) << 20;
    }
    ARENA_BASE.store(base, Relaxed);
    BUSY.lock().unwrap().clear();
    open(base, pages * PAGE + 100);
    base
}

/// A resource map: header, then chunks `{source, destination, size}`, destinations marked.
struct TitleMap(Vec<u64>);

const UNSET: u64 = 0xDEAD;

impl TitleMap {
    fn new(virtuals: &[u64], physicals: &[u64], kept: u16) -> TitleMap {
        let n = virtuals.len() + physicals.len();
        let mut words = vec![0u64; 2 + 3 * n + 2];
        words[0] = virtuals.len() as u64 | (physicals.len() as u64) << 8 | u64::from(kept) << 16;
        words[1] = UNSET;
        for (i, &size) in virtuals.iter().chain(physicals).enumerate() {
            words[2 + 3 * i] = 0x5000 + i as u64;
            words[2 + 3 * i + 1] = UNSET;
            words[2 + 3 * i + 2] = size;
        }
        TitleMap(words)
    }

    fn ptr(&mut self) -> *mut u8 {
        self.0.as_mut_ptr().cast()
    }

    fn count(&self) -> usize {
        (self.0[0] & 0xFF) as usize + (self.0[0] >> 8 & 0xFF) as usize
    }
}

/// Writes an address as an offset from the arena, or as it is when it lies outside.
fn offset(text: &mut String, base: usize, at: u64) {
    match (at as usize).checked_sub(base) {
        Some(off) if off < 64 * PAGE => {
            let _ = write!(text, "+{off:x}");
        }
        _ => {
            let _ = write!(text, "{at:#x}");
        }
    }
}

/// What a step left: the map's destinations and base, the title's counters, the arena's
/// committed pages, broken invariants and lock calls since the last look, the per-frame counts
/// that are not times, and the questions about reads in flight.
fn look(text: &mut String, label: &str, base: usize, pages: usize, map: Option<&TitleMap>) {
    let _ = write!(text, "\n{label}:");
    if let Some(m) = map {
        let _ = write!(text, " base ");
        offset(text, base, m.0[1]);
        let _ = write!(text, " at");
        for i in 0..m.count() {
            let _ = write!(text, " ");
            offset(text, base, m.0[2 + 3 * i + 1]);
        }
    }
    let [used, budget, starved, peak, categories @ ..] = *counters();
    let _ = write!(
        text,
        " used {used:x} budget {budget:x} starved {} peak {peak:x} cats {:x?}",
        starved & 0xFF,
        &categories[..10]
    );
    let mut committed = String::new();
    for page in 0..=pages {
        // SAFETY: a plain struct of integers and pointers, all zero.
        let mut region: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let at = (base + page * PAGE) as *const _;
        // SAFETY: a query of our own reservation.
        let filled = unsafe { VirtualQuery(at, &mut region, size_of_val(&region)) };
        assert!(filled > 0);
        committed.push(if region.State == MEM_COMMIT { '#' } else { '.' });
    }
    let _ = write!(text, " pages {committed}");
    let _ = write!(
        text,
        " breaches {} locks {}/{}",
        take_breaches(),
        LOCK_CALLS[0].swap(0, Relaxed),
        LOCK_CALLS[1].swap(0, Relaxed)
    );
    // The tallies in the order the pin was written in, which numbered them with gaps; the
    // two counts of time are left out.
    use Tally::*;
    let order: [Option<Tally>; 25] = [
        Some(CpuBlocks),
        Some(GpuBlocks),
        Some(CpuSlots),
        Some(GpuSlots),
        None,
        Some(CpuBlocksBack),
        Some(GpuBlocksBack),
        Some(CpuSlotsBack),
        Some(GpuSlotsBack),
        None,
        Some(NewSmallPages),
        Some(EmptiedSmallPages),
        Some(BlocksMadeSmall),
        Some(Trims),
        Some(OverBudget),
        Some(MapsUndone),
        Some(NoRoom),
        None,
        None,
        None,
        None,
        Some(Rested),
        Some(Commits),
        Some(Decommits),
        Some(ReadQuestions),
    ];
    take(SystemNanos);
    take(ReadQuestionNanos);
    let counts: Vec<u64> = order.iter().map(|t| t.map_or(0, take)).collect();
    let _ = write!(text, " counts {counts:?}");
    let asked: Vec<(usize, usize)> = std::mem::take(&mut *ASKED_BUSY.lock().unwrap());
    let _ = write!(text, " reads asked {asked:x?}");
    let arena = super::arena::lock();
    if let Some(arena) = arena.as_ref() {
        let _ = write!(
            text,
            " own count {:x} resting {}",
            arena.handed_out(),
            arena.resting_count()
        );
    }
}

fn alloc(text: &mut String, label: &str, base: usize, pages: usize, map: &mut TitleMap) {
    // SAFETY: a map of our own, alive for the call.
    let done = unsafe { alloc_map(map.ptr()) };
    look(text, &format!("{label} -> {done}"), base, pages, Some(map));
}

fn free(text: &mut String, label: &str, base: usize, pages: usize, map: &mut TitleMap) {
    // SAFETY: as above.
    unsafe { free_map(map.ptr()) };
    look(text, label, base, pages, Some(map));
}

fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

#[test]
fn pin_maps_handed_out_and_given_back() {
    let mut text = String::new();
    let huge = 1u64 << 40;

    // Shapes: CPU and GPU small chunks in separate pages, a sixteen-slot chunk, the threshold
    // sizes either side of a block of its own, and blocks of several orders.
    let pages = 24;
    let base = fresh(pages, huge);
    let _ = write!(
        text,
        "in arena {} {} {} window {} {}",
        in_arena(base, 1),
        in_arena(base + pages * PAGE - 1, 1),
        in_arena(base + pages * PAGE, 1),
        meets_window(base as u64 + (pages * PAGE) as u64 + 99, 1),
        meets_window(base as u64 + (pages * PAGE) as u64 + 100, 1)
    );
    let mut a = TitleMap::new(&[0, 4096, 61441, 61442], &[4097, 65536, 200_000], 0);
    alloc(&mut text, "a", base, pages, &mut a);
    let mut b = TitleMap::new(&[8192 * 2, 1], &[100, 12_000], 0);
    alloc(&mut text, "b", base, pages, &mut b);
    let mut c = TitleMap::new(&[], &[300_000, 65536 * 4 + 1], 0);
    alloc(&mut text, "c", base, pages, &mut c);
    free(&mut text, "a back", base, pages, &mut a);
    let mut d = TitleMap::new(&[3000, 70_000], &[5000, 5000, 5000], 0);
    alloc(&mut text, "d", base, pages, &mut d);
    free(&mut text, "a back twice", base, pages, &mut a);
    free(&mut text, "b back", base, pages, &mut b);
    free(&mut text, "c back", base, pages, &mut c);
    free(&mut text, "d back", base, pages, &mut d);
    let mut empty = TitleMap::new(&[], &[], 0);
    alloc(&mut text, "empty", base, pages, &mut empty);
    free(&mut text, "empty back", base, pages, &mut empty);

    // A release that does not match: a CPU block given back as a GPU one, a block given back
    // for more than it holds, an address outside the arena.
    let mut e = TitleMap::new(&[65536 * 2], &[], 0);
    alloc(&mut text, "e", base, pages, &mut e);
    let mut wrong = TitleMap::new(&[], &[65536 * 2], 0);
    wrong.0[3] = e.0[3];
    free(&mut text, "e as gpu", base, pages, &mut wrong);
    let mut wrong = TitleMap::new(&[65536 * 3], &[], 0);
    wrong.0[3] = e.0[3];
    free(&mut text, "e too big", base, pages, &mut wrong);
    let mut wrong = TitleMap::new(&[100], &[], 0);
    wrong.0[3] = 0x10;
    free(&mut text, "outside", base, pages, &mut wrong);
    let mut wrong = TitleMap::new(&[100], &[], 0);
    wrong.0[3] = e.0[3] + 0x10;
    free(&mut text, "slot misaligned", base, pages, &mut wrong);
    free(&mut text, "e back", base, pages, &mut e);

    // The budget: a map whose estimate does not fit is refused and starves; a chunk of no
    // bytes estimates nothing but needs a slot, refused at the budget if no page has room.
    let pages = 8;
    let base = fresh(pages, 0x20000);
    let mut f = TitleMap::new(&[100], &[], 0);
    alloc(&mut text, "f", base, pages, &mut f);
    let mut g = TitleMap::new(&[], &[100], 0);
    alloc(&mut text, "g", base, pages, &mut g);
    let mut h = TitleMap::new(&[], &[100], 0);
    alloc(&mut text, "h over", base, pages, &mut h);
    let mut i = TitleMap::new(&[], &[0], 0);
    alloc(&mut text, "i fits a page", base, pages, &mut i);
    let mut full = TitleMap::new(&[61441], &[], 0);
    counters()[1] = u64::MAX;
    alloc(&mut text, "full page", base, pages, &mut full);
    counters()[1] = counters()[0];
    let mut j = TitleMap::new(&[0], &[], 0);
    alloc(&mut text, "j at the budget", base, pages, &mut j);
    let mut k = TitleMap::new(&[], &[61442], 0);
    alloc(&mut text, "k block over", base, pages, &mut k);
    for (label, m) in [
        ("f back", &mut f),
        ("g back", &mut g),
        ("i back", &mut i),
        ("full back", &mut full),
    ] {
        free(&mut text, label, base, pages, m);
    }

    // Room: a block that the arena cannot hold refuses its map, and what the map was given
    // before goes back, the last first.
    let pages = 3;
    let base = fresh(pages, huge);
    let mut l = TitleMap::new(&[200_000], &[], 0);
    alloc(&mut text, "l no room", base, pages, &mut l);
    let mut m = TitleMap::new(&[100, 65536 * 2], &[65536 * 2], 0);
    alloc(&mut text, "m undone", base, pages, &mut m);
    let mut n = TitleMap::new(&[100, 65536], &[70_000, 100], 0);
    alloc(&mut text, "n undone", base, pages, &mut n);
    let mut o = TitleMap::new(&[65536, 65536, 65536], &[], 0);
    alloc(&mut text, "o fills", base, pages, &mut o);
    let mut p = TitleMap::new(&[1], &[], 0);
    alloc(&mut text, "p no page", base, pages, &mut p);
    free(&mut text, "o back", base, pages, &mut o);

    // Trims: a one-page block keeping its first slots, kept slots a multiple of sixteen, a
    // small chunk, a larger block, physical chunks beside, and no virtual chunk at all.
    let pages = 16;
    let base = fresh(pages, huge);
    let mut q = TitleMap::new(&[65536], &[], 5);
    alloc(&mut text, "q", base, pages, &mut q);
    free(&mut text, "q trimmed to 5", base, pages, &mut q);
    let mut r = TitleMap::new(&[30_000], &[], 0);
    alloc(&mut text, "r in q's rest", base, pages, &mut r);
    let mut s = TitleMap::new(&[61442], &[], 16);
    alloc(&mut text, "s", base, pages, &mut s);
    free(&mut text, "s trimmed to 16", base, pages, &mut s);
    let mut t = TitleMap::new(&[20_000], &[], 2);
    alloc(&mut text, "t", base, pages, &mut t);
    free(&mut text, "t trimmed to 2", base, pages, &mut t);
    let mut u = TitleMap::new(&[200_000], &[], 3);
    alloc(&mut text, "u", base, pages, &mut u);
    free(&mut text, "u trimmed to 3", base, pages, &mut u);
    let mut v = TitleMap::new(&[65536], &[100], 4);
    alloc(&mut text, "v", base, pages, &mut v);
    free(&mut text, "v trimmed to 4", base, pages, &mut v);
    let mut w = TitleMap::new(&[], &[100], 1);
    alloc(&mut text, "w", base, pages, &mut w);
    free(&mut text, "w with a count", base, pages, &mut w);
    let mut x = TitleMap::new(&[100, 70_000, 65536], &[], 20);
    alloc(&mut text, "x", base, pages, &mut x);
    free(&mut text, "x trimmed to 20", base, pages, &mut x);
    free(&mut text, "r back", base, pages, &mut r);

    // Reads in flight: a block and an emptied small page given back while a read writes them
    // rest, committed, until a later hand-out finds the read done.
    let pages = 16;
    let base = fresh(pages, huge);
    let mut y = TitleMap::new(&[], &[200_000, 100], 0);
    alloc(&mut text, "y", base, pages, &mut y);
    BUSY.lock().unwrap().push((y.0[3] as usize + 0x1000, 1));
    BUSY.lock().unwrap().push((y.0[6] as usize, 1));
    free(&mut text, "y back under reads", base, pages, &mut y);
    let mut z = TitleMap::new(&[], &[200_000], 0);
    alloc(&mut text, "z beside", base, pages, &mut z);
    let mut zz = TitleMap::new(&[100], &[], 0);
    alloc(&mut text, "zz small page beside", base, pages, &mut zz);
    BUSY.lock().unwrap().clear();
    let mut z2 = TitleMap::new(&[], &[65536], 0);
    alloc(&mut text, "z2 after the reads", base, pages, &mut z2);
    for (label, m) in [
        ("z back", &mut z),
        ("zz back", &mut zz),
        ("z2 back", &mut z2),
    ] {
        free(&mut text, label, base, pages, m);
    }
    assert_eq!(fnv(&text), 3585955412137617272, "{text}");

    // The budget the launch asks for (no card here, so nothing is asked for by card size):
    // only lower, the categories in the same ratio, all on 64 KiB.
    let mut text = String::new();
    for (asked, own) in [
        (0u64, 1u64 << 30),
        (1 << 30, 1 << 30),
        (2 << 30, 1 << 30),
        ((300 << 20) + 0x1_2345, 1 << 30),
        (0xFFFF, 1 << 30),
        (100 << 20, 0),
        (u64::MAX, u64::MAX - 1),
        ((1 << 30) + 0xFFFF, (1 << 30) + 0x1_0000),
    ] {
        let c = counters();
        c[1] = own;
        for (i, b) in c[4..14].iter_mut().enumerate() {
            *b = (i as u64 * 7 + 3) * (37 << 20) + i as u64 * 0x1111;
        }
        super::budget::ask(asked);
        super::budget::lower();
        let c = counters();
        let _ = write!(text, "{asked:x}/{own:x} -> {:x} {:x?};", c[1], &c[4..14]);
    }
    super::budget::ask(0);
    assert_eq!(fnv(&text), 15764890848845121863, "{text}");
}
