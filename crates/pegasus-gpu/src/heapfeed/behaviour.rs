//! Tests of the parts of the feed that run without a card or the title.
//! Expected values were taken from the module as it was before its
//! rewrite.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::differ::{Runs, Said, Stated, outcome, runs_of};
use super::feed::{FeedState, QueuedCopy, feed};
use super::few::{Gaps, joined, outside};
use super::gate::{Gate, LANES};
use super::tally::{SPREAD, spread};
use super::*;

/// The pieces of `[from, to)` outside `holes`, worked out byte by byte:
/// the slow oracle the interval code is held against.
fn gaps_by_bytes(from: usize, to: usize, holes: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut found: Vec<(usize, usize)> = Vec::new();
    for byte in from..to {
        if holes.iter().any(|&(lo, hi)| (lo..hi).contains(&byte)) {
            continue;
        }
        match found.last_mut() {
            Some(last) if last.1 == byte => last.1 = byte + 1,
            _ => found.push((byte, byte + 1)),
        }
    }
    found
}

fn gaps(from: usize, to: usize, holes: &[(usize, usize)]) -> Vec<(usize, usize)> {
    outside(from, to, holes).into_values().collect()
}

/// A small xorshift generator, so the random cases are the same each run.
struct Xorshift(u64);

impl Xorshift {
    fn step(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: u64) -> usize {
        (self.step() % bound) as usize
    }
}

#[test]
fn outside_stays_inline_and_agrees_with_the_byte_oracle() {
    let holes = [(0x1000, 0x2000), (0x5000, 0x6000)];
    // Between two holes: one piece, and nothing allocated.
    let between: Gaps = outside(0x2000, 0x5000, &holes);
    assert_eq!(between.overflow.capacity(), 0);
    assert_eq!(
        between.into_values().collect::<Vec<_>>(),
        vec![(0x2000, 0x5000)]
    );
    // Wholly inside a hole, and empty.
    assert!(gaps(0x1200, 0x1800, &holes).is_empty());
    assert!(gaps(0x3000, 0x3000, &holes).is_empty());

    // Seven pieces: more than fit inline.
    let comb: Vec<(usize, usize)> = (0..6).map(|i| (100 + 20 * i, 110 + 20 * i)).collect();
    let pieces = gaps(90, 230, &comb);
    assert_eq!(pieces, gaps_by_bytes(90, 230, &comb));
    assert_eq!(pieces.len(), 7);

    // 500 random cases, borrowed and owned iteration alike.
    let mut rng = Xorshift(0xCAFE_BABE_1357_2468);
    for _ in 0..500 {
        let mut holes = Vec::new();
        let mut cursor = rng.below(40);
        let hole_count = rng.below(10);
        for _ in 0..hole_count {
            let width = 1 + rng.below(20);
            holes.push((cursor, cursor + width));
            cursor += width + 1 + rng.below(20);
        }
        let from = rng.below(250);
        let to = from + rng.below(200);
        let found = outside(from, to, &holes);
        let borrowed: Vec<(usize, usize)> = found.iter().copied().collect();
        let owned: Vec<(usize, usize)> = found.into_values().collect();
        let oracle = gaps_by_bytes(from, to, &holes);
        assert_eq!(borrowed, oracle, "from={from} to={to} holes={holes:?}");
        assert_eq!(owned, oracle);
    }
}

#[test]
fn gaps_around_skipped_ranges() {
    let holes = [(0, 5), (20, 30), (40, 50), (95, 120)];
    assert_eq!(gaps(10, 100, &holes), vec![(10, 20), (30, 40), (50, 95)]);
    assert_eq!(gaps(20, 30, &[(20, 30)]), vec![]);
    assert_eq!(gaps(15, 35, &[(20, 30)]), vec![(15, 20), (30, 35)]);
    assert_eq!(gaps(0, 10, &[(20, 30)]), vec![(0, 10)]);
    assert_eq!(gaps(40, 50, &[(20, 30)]), vec![(40, 50)]);
    assert_eq!(gaps(30, 40, &[(20, 30), (40, 50)]), vec![(30, 40)]);
    assert_eq!(gaps(25, 45, &[(20, 30), (40, 50)]), vec![(30, 40)]);
    assert_eq!(gaps(7, 3, &[]), vec![]);
    assert_eq!(gaps(3, 7, &[]), vec![(3, 7)]);
}

#[test]
fn joined_sorts_merges_and_drops_empty_ranges() {
    assert_eq!(
        joined(&[
            (50, 60),
            (10, 20),
            (20, 25),
            (30, 30),
            (15, 18),
            (70, 65),
            (58, 59)
        ]),
        vec![(10, 25), (50, 60)]
    );
    assert_eq!(joined(&[]), vec![]);
}

#[test]
fn cards_own_ranges_sorted_joined_and_empty_ones_dropped() {
    cards_own(&[
        (50, 60),
        (10, 20),
        (20, 25),
        (30, 30),
        (15, 18),
        (70, 65),
        (58, 59),
    ]);
    assert_eq!(feed().card_only, vec![(10, 25), (50, 60)]);
    cards_own(&[]);
    assert_eq!(feed().card_only, vec![]);
}

#[test]
fn event_slots_in_declaration_order() {
    use FeedEvent::*;
    let all = [
        HeapWriteBack,
        FrameFlip,
        TransientGivenBack,
        TransientKept,
        TransientHeld,
        MaterialConstants,
        Records,
        ViewInstances,
        LayerWrite,
    ];
    assert_eq!(all.len(), EVENTS);
    assert_eq!(all, ALL_EVENTS);
    for (i, e) in all.into_iter().enumerate() {
        assert_eq!(e as usize, i);
        assert_eq!(slot(e), i);
    }
}

#[test]
fn nothing_held_before_the_card_buffer_is_made() {
    assert!(!card_buffer_made());
    assert!(!holds(0x1000, 0x10));
    assert!(!holds(0, 0));
    assert!(copy_holding(0x1000, 0x10).is_none());
    assert!(holding(0x1000, 0x10).is_none());
    assert!(card_copy().is_none());
    layer_wrote(0x1000, 0x10);
    written(0x1000, 0x10, FeedEvent::LayerWrite);
}

#[test]
fn unhooked_heap_is_refused_once_and_stays_off() {
    assert!(!on());
    assert!(!feeding(0x10_0000, 0x1000));
    assert!(!on());
    assert!(!feeding(0x10_0000, 0x1000));
    assert!(TURNED_DOWN.load(Ordering::Acquire));
}

fn copy(at: u64, len: u64, arena: Option<usize>, offset: u64) -> QueuedCopy {
    QueuedCopy {
        own_buffer: None,
        offset,
        arena,
        title_at: at,
        bytes: len,
        pieces: 1,
    }
}

#[test]
fn copies_counted_by_where_they_lie() {
    let list = [
        copy(1000, 10, None, 0),
        copy(100, 50, Some(0), 100),
        copy(0, 100, Some(0), 0),
        copy(10005, 5, None, 5),
        copy(120, 10, Some(0), 500),
        copy(160, 10, Some(1), 0),
        copy(10000, 5, None, 0),
    ];
    for total in &SPREAD {
        total.store(0, Ordering::Relaxed);
    }
    spread(&list);
    let got: Vec<u64> = SPREAD
        .iter()
        .map(|total| total.swap(0, Ordering::Relaxed))
        .collect();
    assert_eq!(got, vec![1, 7, 1, 2, 2, 1, 10, 1, 830, 1]);
}

/// Whether a copy `next` would be taken into `prev`, and its length after.
fn try_absorb(
    prev: (Option<usize>, u64, u64, u64, u32),
    next: (Option<usize>, u64, u64, u64),
) -> Option<u64> {
    let (arena, offset, at, len, pieces) = prev;
    let mut q = QueuedCopy {
        own_buffer: None,
        offset,
        arena,
        title_at: at,
        bytes: len,
        pieces,
    };
    let before = q.pieces;
    if q.absorb(next.0, next.1, next.2, next.3) {
        assert_eq!(q.pieces, before + 1);
        Some(q.bytes)
    } else {
        assert_eq!((q.bytes, q.pieces), (len, before));
        None
    }
}

#[test]
fn only_copies_that_continue_in_one_arena_are_joined() {
    // Upload and card bytes both continue in the same arena.
    assert_eq!(
        try_absorb((Some(0), 0, 1024, 256, 1), (Some(0), 256, 1280, 512)),
        Some(768)
    );
    // A 20-byte cut leaves the next cut 16-aligned past a gap in upload
    // memory: not joined.
    assert_eq!(
        try_absorb((Some(0), 0, 1024, 20, 1), (Some(0), 32, 1044, 16)),
        None
    );
    // A gap in the card buffer: joining would write the gap.
    assert_eq!(
        try_absorb((Some(0), 0, 1024, 256, 1), (Some(0), 256, 1280 + 64, 256)),
        None
    );
    // Overlapping or out of order in the card buffer.
    assert_eq!(
        try_absorb((Some(0), 0, 1024, 256, 1), (Some(0), 256, 1024, 256)),
        None
    );
    // Another arena.
    assert_eq!(
        try_absorb((Some(0), 0, 1024, 256, 1), (Some(1), 256, 1280, 256)),
        None
    );
    // Buffers of their own each retire alone: never joined.
    assert_eq!(
        try_absorb((None, 0, 1024, 256, 1), (None, 256, 1280, 256)),
        None
    );
    // The piece count cannot overflow.
    assert_eq!(
        try_absorb((Some(0), 0, 1024, 256, u32::MAX), (Some(0), 256, 1280, 256)),
        None
    );

    // A stream of 200 cuts in one arena: most join, and the pieces still
    // add up to the cuts (staging is told about each).
    let mut f = FeedState::new();
    let mut upload_at = 0u64;
    for n in 0..200u64 {
        let len = if n % 11 == 0 { 20 } else { 256 };
        let at = match f.copies.last() {
            Some(last) if n % 25 != 0 => last.title_at + last.bytes,
            _ => n * 1024,
        };
        f.enqueue(None, upload_at, Some(0), at, len);
        upload_at += len.next_multiple_of(16);
    }
    assert!(
        f.copies.len() < 40,
        "200 cuts made {} copies",
        f.copies.len()
    );
    assert_eq!(f.copies.iter().map(|q| q.pieces).sum::<u32>(), 200);
}

#[test]
fn queued_copies_join_when_both_sides_touch() {
    let mut f = FeedState::new();
    f.enqueue(None, 0, Some(0), 0, 64);
    f.enqueue(None, 64, Some(0), 64, 32);
    f.enqueue(None, 96, Some(0), 200, 8);
    f.enqueue(None, 112, Some(0), 208, 8);
    f.enqueue(None, 120, Some(1), 216, 8);
    f.enqueue(None, 0, None, 224, 8);
    f.enqueue(None, 8, None, 232, 8);
    let got: Vec<_> = f
        .copies
        .iter()
        .map(|q| (q.arena, q.offset, q.title_at, q.bytes, q.pieces))
        .collect();
    assert_eq!(
        got,
        vec![
            (Some(0), 0, 0, 96, 2),
            (Some(0), 96, 200, 8, 1),
            (Some(0), 112, 208, 8, 1),
            (Some(1), 120, 216, 8, 1),
            (None, 0, 224, 8, 1),
            (None, 8, 232, 8, 1),
        ]
    );
}

#[test]
fn every_cut_is_handed_to_staging_once_after_joining() {
    // Staging counts a cut as waiting when it is made and as taken once per
    // piece at a send; joined copies must still give one take per cut.
    let mut pending = [0u32; 2];
    let mut cut_in = [0u32; 2];
    let mut own_cuts = 0u32;
    let mut next_offset = [0u64; 2];
    let mut f = FeedState::new();
    let mut cut = |f: &mut FeedState, arena: Option<usize>, at: u64, len: u64| {
        let upload_offset = match arena {
            Some(i) => {
                pending[i] += 1;
                cut_in[i] += 1;
                let here = next_offset[i];
                next_offset[i] += len.max(1).next_multiple_of(16);
                here
            }
            None => {
                own_cuts += 1;
                0
            }
        };
        f.enqueue(None, upload_offset, arena, at, len);
    };
    // Five touching cuts in arena 0 make one copy.
    for k in 0..5u64 {
        cut(&mut f, Some(0), 0x1000 + 256 * k, 256);
    }
    // A buffer of its own stays alone.
    cut(&mut f, None, 0x1500, 256);
    // Four touching cuts in arena 1, then a 20-byte one that still touches.
    for k in 0..4u64 {
        cut(&mut f, Some(1), 0x4000 + 512 * k, 512);
    }
    cut(&mut f, Some(1), 0x4800, 20);
    // The next starts 12 padding bytes later in upload memory: a new copy.
    cut(&mut f, Some(1), 0x4814, 64);

    let pieces: Vec<u32> = f.copies.iter().map(|q| q.pieces).collect();
    assert_eq!(pieces, vec![5, 1, 5, 1]);
    assert_eq!(pending, [5, 6]);

    let mut taken_in = [0u32; 2];
    let mut taken_own = 0u32;
    for q in &f.copies {
        for _ in 0..q.pieces {
            match q.arena {
                Some(i) => {
                    assert!(pending[i] > 0, "arena {i} taken more often than cut");
                    pending[i] -= 1;
                    taken_in[i] += 1;
                }
                None => taken_own += 1,
            }
        }
    }
    assert_eq!(pending, [0, 0]);
    assert_eq!(taken_in, cut_in);
    assert_eq!(taken_own, own_cuts);
}

#[test]
fn the_queued_flag_never_hides_waiting_copies() {
    // The protocol of the copy queue and its flag, with stand-ins: makers
    // add under the lock (joining onto the last entry or pushing, and only
    // the push onto an empty queue raises the flag); takers look at the
    // flag, then under the lock lower it and take everything.
    struct Shared {
        raised: AtomicBool,
        queue: Mutex<Vec<(u64, u64, u32)>>,
    }
    const MAKERS: usize = 4;
    const EACH: usize = 4_000;

    let shared = Arc::new(Shared {
        raised: AtomicBool::new(false),
        queue: Mutex::new(Vec::new()),
    });
    let finished = Arc::new(AtomicBool::new(false));
    let taken = Arc::new(AtomicUsize::new(0));
    let take_all = |shared: &Shared| -> Option<usize> {
        let got = {
            let mut queue = shared.queue.lock().unwrap();
            shared.raised.store(false, Ordering::Release);
            if queue.is_empty() {
                return None;
            }
            std::mem::take(&mut *queue)
        };
        Some(got.iter().map(|entry| entry.2 as usize).sum())
    };

    let takers: Vec<_> = (0..2)
        .map(|_| {
            let (shared, finished, taken) = (
                Arc::clone(&shared),
                Arc::clone(&finished),
                Arc::clone(&taken),
            );
            std::thread::spawn(move || {
                while !finished.load(Ordering::Acquire) {
                    if !shared.raised.load(Ordering::Acquire) {
                        std::thread::yield_now();
                        continue;
                    }
                    if let Some(pieces) = take_all(&shared) {
                        taken.fetch_add(pieces, Ordering::Relaxed);
                    }
                }
            })
        })
        .collect();
    let makers: Vec<_> = (0..MAKERS)
        .map(|maker| {
            let shared = Arc::clone(&shared);
            std::thread::spawn(move || {
                for i in 0..EACH {
                    let at = ((maker * EACH + i) as u64) * 256;
                    let mut queue = shared.queue.lock().unwrap();
                    match queue.last_mut() {
                        Some(last) if last.0 + last.1 == at => {
                            last.1 += 256;
                            last.2 += 1;
                        }
                        _ => {
                            let first = queue.is_empty();
                            queue.push((at, 256, 1));
                            if first {
                                shared.raised.store(true, Ordering::Release);
                            }
                        }
                    }
                }
            })
        })
        .collect();
    for maker in makers {
        maker.join().unwrap();
    }
    finished.store(true, Ordering::Release);
    for taker in takers {
        taker.join().unwrap();
    }
    // Whatever is left must be announced by the flag.
    if shared.raised.load(Ordering::Acquire)
        && let Some(pieces) = take_all(&shared)
    {
        taken.fetch_add(pieces, Ordering::Relaxed);
    }
    assert!(
        shared.queue.lock().unwrap().is_empty(),
        "copies waited behind a lowered flag"
    );
    assert!(!shared.raised.load(Ordering::Acquire));
    assert_eq!(taken.load(Ordering::Relaxed), MAKERS * EACH);
}

#[test]
fn a_shut_gate_has_nobody_inside() {
    static GATE: Gate = Gate::new();
    static INSIDE: AtomicUsize = AtomicUsize::new(0);
    static SHUTTERS: AtomicUsize = AtomicUsize::new(0);
    const WRITERS: usize = 8;
    const SHUTTING: usize = 2;
    const ENTRIES: usize = 20_000;
    const SHUTS: usize = 2_000;

    let mut threads = Vec::new();
    for _ in 0..WRITERS {
        threads.push(std::thread::spawn(|| {
            for _ in 0..ENTRIES {
                let _inside = GATE.enter();
                INSIDE.fetch_add(1, Ordering::SeqCst);
                assert_eq!(
                    SHUTTERS.load(Ordering::SeqCst),
                    0,
                    "a writer got in while the gate was shut"
                );
                INSIDE.fetch_sub(1, Ordering::SeqCst);
            }
        }));
    }
    for _ in 0..SHUTTING {
        threads.push(std::thread::spawn(|| {
            for _ in 0..SHUTS {
                let _shut = GATE.shut();
                let others = SHUTTERS.fetch_add(1, Ordering::SeqCst);
                assert_eq!(others, 0, "two shutters at once");
                assert_eq!(
                    INSIDE.load(Ordering::SeqCst),
                    0,
                    "the gate shut on a writer inside"
                );
                SHUTTERS.fetch_sub(1, Ordering::SeqCst);
            }
        }));
    }
    for thread in threads {
        thread.join().unwrap();
    }
    assert!(
        GATE.lanes
            .iter()
            .all(|lane| lane.0.load(Ordering::SeqCst) == 0)
    );
}

#[test]
fn gate_slots_handed_out_round_robin_per_thread() {
    static GATE: Gate = Gate::new();
    let got: Vec<(usize, usize)> = (0..34)
        .map(|_| {
            std::thread::spawn(|| (GATE.lane(), GATE.lane()))
                .join()
                .unwrap()
        })
        .collect();
    let want: Vec<(usize, usize)> = (0..34).map(|i| (i % LANES, i % LANES)).collect();
    assert_eq!(LANES, 32);
    assert_eq!(got, want);
}

#[test]
fn gate_reader_holds_its_own_slot_only() {
    static GATE: Gate = Gate::new();
    let worker = std::thread::spawn(|| {
        let inside = GATE.enter();
        let lane = GATE.lane();
        let counts: Vec<u32> = GATE
            .lanes
            .iter()
            .map(|l| l.0.load(Ordering::SeqCst))
            .collect();
        assert_eq!(counts.iter().sum::<u32>(), 1);
        assert_eq!(counts[lane], 1);
        drop(inside);
        assert!(GATE.lanes.iter().all(|l| l.0.load(Ordering::SeqCst) == 0));
        let shut = GATE.shut();
        assert!(GATE.closed.0.load(Ordering::SeqCst));
        drop(shut);
        assert!(!GATE.closed.0.load(Ordering::SeqCst));
    });
    worker.join().unwrap();
}

#[test]
fn differing_bytes_group_into_runs() {
    let went = vec![0u8; 400];
    let mut now = went.clone();
    for i in [
        3usize, 4, 10, 18, 19, 40, 41, 57, 80, 100, 120, 140, 160, 180, 200, 210, 230, 260, 262,
        399,
    ] {
        now[i] = 1;
    }
    assert_eq!(
        runs_of(&now, &went),
        Runs {
            kept: vec![
                (3, 20),
                (40, 58),
                (80, 81),
                (100, 101),
                (120, 121),
                (140, 141),
                (160, 161),
                (180, 181)
            ],
            more: 4,
            differing: 20,
        }
    );
    assert_eq!(runs_of(&went, &went), Runs::default());
    let mut ends = vec![0u8; 40];
    ends[0] = 9;
    ends[39] = 9;
    assert_eq!(
        runs_of(&ends, &[0u8; 40]),
        Runs {
            kept: vec![(0, 1), (39, 40)],
            more: 0,
            differing: 2
        }
    );
}

#[test]
fn settled_outcome_slots() {
    let stated = |landed, flips, identical| {
        Some(Stated {
            event: FeedEvent::FrameFlip,
            landed,
            flips,
            same: identical,
        })
    };
    let cases = [
        (false, 0, true),
        (false, 3, false),
        (true, 0, true),
        (true, 0, false),
        (true, 2, true),
        (true, 1, false),
    ];
    let got: Vec<usize> = cases
        .iter()
        .map(|&(l, f, s)| outcome(stated(l, f, s)))
        .collect();
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(outcome(None), 6);
    assert_eq!(
        stated(true, 0, true).map(|s| s.event),
        Some(FeedEvent::FrameFlip)
    );
}

#[test]
fn ranges_said_in_full_are_limited_per_part_and_in_all() {
    let mut said = Said::new();
    let mut got: Vec<bool> = (0..10)
        .map(|i| said.admit(100 * i, 100 * i + 10, "a"))
        .collect();
    got.push(said.admit(0, 10, "b"));
    got.push(said.admit(5000, 5010, "b"));
    got.push(said.admit(5000, 5010, "b"));
    got.push(said.admit(5000, 5020, "b"));
    assert_eq!(
        got,
        vec![
            true, true, true, true, true, true, true, true, false, false, false, true, false, true
        ]
    );
    assert_eq!(said.ranges.len(), 10);
    assert_eq!(said.per_part, vec![("a", 8), ("b", 2)]);

    said.per_part.clear();
    let mut admitted = 0;
    for i in 0..2000usize {
        let part = if i % 2 == 0 { "c" } else { "d" };
        if said.admit(10_000 + 10 * i, 10_000 + 10 * i + 1, part) {
            admitted += 1;
        }
        if i % 4 == 3 {
            said.per_part.clear();
        }
    }
    assert_eq!((admitted, said.ranges.len()), (1014, 1024));
}

#[test]
#[ignore = "a benchmark, run by hand in a release build"]
fn benchmark_cutting_announcements() {
    // Interval cutting against four card-owned ranges, as at every
    // announcement, two million times; the byte oracle is far too slow
    // here, so a plain filtering walk is the baseline.
    fn walk(from: usize, to: usize, holes: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut left = Vec::new();
        let mut cursor = from;
        for &(lo, hi) in holes.iter().filter(|&&(lo, hi)| lo < to && hi > from) {
            if lo > cursor {
                left.push((cursor, lo));
            }
            cursor = cursor.max(hi);
        }
        if cursor < to {
            left.push((cursor, to));
        }
        left
    }
    const ROUNDS: usize = 2_000_000;
    let holes = [
        (0x10_0000, 0x20_0000),
        (0x40_0000, 0x50_0000),
        (0x80_0000, 0x90_0000),
        (0xC0_0000, 0xD0_0000),
    ];
    let asks = [
        (0x25_0000, 0x25_1000),
        (0x35_0000, 0x45_0000),
        (0x01_0000, 0x02_0000),
        (0xE0_0000, 0xE1_0000),
    ];

    let started = std::time::Instant::now();
    let mut baseline_bytes = 0usize;
    for i in 0..ROUNDS {
        let (from, to) = asks[i % asks.len()];
        baseline_bytes += walk(
            std::hint::black_box(from),
            std::hint::black_box(to),
            std::hint::black_box(&holes),
        )
        .iter()
        .map(|p| p.1 - p.0)
        .sum::<usize>();
    }
    let baseline_ms = started.elapsed().as_secs_f64() * 1e3;

    let started = std::time::Instant::now();
    let mut cut_bytes = 0usize;
    for i in 0..ROUNDS {
        let (from, to) = asks[i % asks.len()];
        cut_bytes += outside(
            std::hint::black_box(from),
            std::hint::black_box(to),
            std::hint::black_box(&holes),
        )
        .into_values()
        .map(|p| p.1 - p.0)
        .sum::<usize>();
    }
    let ms = started.elapsed().as_secs_f64() * 1e3;
    assert_eq!(baseline_bytes, cut_bytes);
    println!(
        "outside(), {ROUNDS} announcements over 4 card-owned ranges: walk {baseline_ms:.2} ms, outside {ms:.2} ms ({:.2}x)",
        baseline_ms / ms
    );
}

/// `outside` gives the old code's answer for every generated case, raw
/// unsorted and inverted holes included (digest from running the old code).
#[test]
fn outside_answers_as_before_for_raw_holes_too() {
    let (digest, asks) = crate::shadow::outside_cases::feed_digest(|from, to, holes| {
        outside(from, to, holes).into_values().collect::<Vec<_>>()
    });
    assert_eq!(asks, 300_000);
    assert_eq!(digest, 0xd17e_2e0a_0430_326f);
}
