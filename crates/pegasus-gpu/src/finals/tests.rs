//! Tests of the index itself: its published spans must always equal what
//! the maps say, a lock-free probe must never miss a range, and removal by
//! origin must take exactly one buffer's run.

use super::index::{Extent, Index};
use super::*;
use std::sync::atomic::Ordering::{Acquire, Release};
use std::sync::atomic::{AtomicBool, AtomicUsize};

/// A range built by hand.
fn range(kind: FinalKind, lo: usize, hi: usize, base: usize, epoch: u64) -> Arc<FinalRange> {
    let made = FinalRange {
        class: kind,
        lo,
        hi,
        base,
        epoch,
        #[cfg(feature = "diagnostics")]
        event: "a test",
        #[cfg(feature = "diagnostics")]
        callers: [0; crate::writers::CHAIN_DEPTH],
        #[cfg(feature = "diagnostics")]
        audit: check::State::default(),
    };
    Arc::new(made)
}

/// A write-combined range built by hand.
fn wc(lo: usize, hi: usize, base: usize, epoch: u64) -> Arc<FinalRange> {
    range(FinalKind::WriteCombined, lo, hi, base, epoch)
}

/// A streamed range built by hand.
fn streamed(lo: usize, hi: usize, base: usize, epoch: u64) -> Arc<FinalRange> {
    range(FinalKind::StreamedChunk, lo, hi, base, epoch)
}

/// The plain lookup the index replaces, as an oracle.
fn oracle_meeting(
    map: &BTreeMap<usize, Arc<FinalRange>>,
    from: usize,
    to: usize,
) -> Vec<Arc<FinalRange>> {
    let mut hits: Vec<Arc<FinalRange>> = map
        .values()
        .filter(|r| r.lo < to && r.hi > from)
        .cloned()
        .collect();
    hits.sort_by_key(|r| r.lo);
    hits
}

/// Spans recomputed from scratch.
fn oracle_spans(map: &BTreeMap<usize, Arc<FinalRange>>) -> [Extent; 2] {
    let mut spans = [Extent::NONE; 2];
    for r in map.values() {
        let s = &mut spans[r.class as usize];
        s.live += 1;
        s.low = s.low.min(r.lo);
        s.high = s.high.max(r.hi);
    }
    spans
}

const BOTH: [FinalKind; 2] = [FinalKind::StreamedChunk, FinalKind::WriteCombined];

/// The published spans equal a full recount, and no probe of a live range
/// (or of a grid over the test's addresses) is wrongly turned away.
fn spans_are_exact(index: &Index, after: &str) {
    let published = index.published().expect("nobody writes during the check");
    let map = index.all();
    let truth = oracle_spans(&map);
    for class in BOTH {
        let (p, t) = (published[class as usize], truth[class as usize]);
        assert_eq!(
            (p.live, p.low, p.high),
            (t.live, t.low, t.high),
            "{class:?} after {after}: {p:?} vs {t:?}"
        );
    }
    for live in map.values() {
        let (lo, hi) = (live.lo, live.hi);
        assert!(
            index.may_meet(lo, hi),
            "may_meet missed {lo:#x}..{hi:#x} after {after}"
        );
        assert!(
            index.may_meet_class(live.class, lo, hi),
            "may_meet_class missed {lo:#x} after {after}"
        );
        assert!(index.may_meet(lo, lo + 1));
        assert!(index.may_meet(hi - 1, hi));
    }
    // A grid of probes 0x2800 long, every 0x4000, from two bases.
    for base in [0x0800usize, 0x1_0000] {
        for cell in 0..16usize {
            let lo = base + 0x4000 * cell;
            let hi = lo + 0x2800;
            let hits = oracle_meeting(&map, lo, hi);
            if hits.is_empty() {
                continue;
            }
            assert!(
                index.may_meet(lo, hi),
                "may_meet missed {lo:#x}..{hi:#x} after {after}"
            );
            assert!(
                hits.iter()
                    .all(|hit| index.may_meet_class(hit.class, lo, hi))
            );
        }
    }
}

/// xorshift64 (13, 7, 17).
fn shift64(x: u64) -> u64 {
    let x = x ^ (x << 13);
    let x = x ^ (x >> 7);
    x ^ (x << 17)
}

/// xorshift32 (13, 17, 5).
fn shift32(x: u32) -> u32 {
    let x = x ^ (x << 13);
    let x = x ^ (x >> 17);
    x ^ (x << 5)
}

#[test]
fn spans_stay_exact_through_inserts_and_removals() {
    let index = Index::new();
    let mut generations = 1u64..;
    let mut fresh = move || generations.next().unwrap_or(0);

    // A class's only range removed: back to nothing.
    index.insert_replacing(range(
        FinalKind::WriteCombined,
        0x2000,
        0x3000,
        0x2000,
        fresh(),
    ));
    spans_are_exact(&index, "one write-combined range");
    index.remove_overlapping(0x2000, 0x3000);
    spans_are_exact(&index, "removing it");
    assert_eq!(
        index.published().unwrap()[FinalKind::WriteCombined as usize].live,
        0
    );

    // First, then last, then the middle one of a class.
    for at in [0x1000, 0x3000, 0x5000] {
        index.insert_replacing(range(
            FinalKind::StreamedChunk,
            at,
            at + 0x1000,
            at,
            fresh(),
        ));
    }
    spans_are_exact(&index, "three streamed ranges");
    for (at, what) in [
        (0x1000, "the first"),
        (0x5000, "the last"),
        (0x3000, "the one left"),
    ] {
        index.remove_overlapping(at, at + 0x1000);
        spans_are_exact(&index, what);
    }

    // One removal over both classes, starting with one and ending with the
    // other, both ways round.
    let mixed = [
        (FinalKind::WriteCombined, 0x1000),
        (FinalKind::StreamedChunk, 0x2000),
        (FinalKind::WriteCombined, 0x3000),
        (FinalKind::StreamedChunk, 0x4000),
        (FinalKind::WriteCombined, 0x6000),
        (FinalKind::StreamedChunk, 0x7000),
    ];
    for (class, at) in mixed {
        index.insert_replacing(range(class, at, at + 0x1000, at, fresh()));
    }
    spans_are_exact(&index, "interleaved classes");
    assert_eq!(index.remove_overlapping(0x1000, 0x5000).len(), 4);
    spans_are_exact(&index, "a removal from write-combined to streamed");
    index.insert_replacing(range(
        FinalKind::StreamedChunk,
        0x5000,
        0x6000,
        0x5000,
        fresh(),
    ));
    assert_eq!(index.remove_overlapping(0x5000, 0x7000).len(), 2);
    spans_are_exact(&index, "a removal from streamed to write-combined");
    index.remove_overlapping(0x7000, 0x8000);
    spans_are_exact(&index, "emptying it");

    // A thousand random steps over both classes.
    let mut state = 0xA1B2_C3D4_E5F6_0718u64;
    let mut draw = move || {
        state = shift64(state);
        state
    };
    for turn in 0..1000usize {
        let kind = draw() % 10;
        let class = if draw() & 1 == 0 {
            FinalKind::StreamedChunk
        } else {
            FinalKind::WriteCombined
        };
        if kind < 5 {
            let slot = (draw() % 64) as usize;
            let pages = 1 + (draw() % 4) as usize;
            let start = 0x1_0000 + 0x1000 * slot;
            let end = start + 0x1000 * pages;
            let origin = 0x1_0000 + 0x1000 * (draw() % 8) as usize;
            // Mostly into free space; every fourth step may replace.
            if turn % 4 != 0 && index.read().any_meeting(start, end) {
                continue;
            }
            index.insert_replacing(range(class, start, end, origin, fresh()));
            spans_are_exact(
                &index,
                &format!("step {turn}: insert {class:?} {start:#x}..{end:#x}"),
            );
        } else if kind < 8 {
            let slot = (draw() % 64) as usize;
            let pages = 1 + (draw() % 12) as usize;
            let from = 0x1_0000 + 0x1000 * slot;
            let to = from + 0x1000 * pages;
            index.remove_overlapping(from, to);
            spans_are_exact(&index, &format!("step {turn}: remove {from:#x}..{to:#x}"));
        } else {
            let origin = 0x1_0000 + 0x1000 * (draw() % 8) as usize;
            index.remove_origin(class, origin);
            spans_are_exact(
                &index,
                &format!("step {turn}: remove origin {class:?} {origin:#x}"),
            );
        }
    }
}

#[test]
fn each_class_has_its_own_span_and_the_gap_between_is_free() {
    let index = Index::new();
    let mut mirror: BTreeMap<usize, Arc<FinalRange>> = BTreeMap::new();
    let compare = |index: &Index, mirror: &BTreeMap<usize, Arc<FinalRange>>| {
        // Probes as (start, length): half a page at 0x1000, then whole pages.
        let asks = [(0x1000, 0x800)].into_iter().chain(
            [
                0x2000, 0x2800, 0x3000, 0x5000, 0x8000, 0x8800, 0xA000, 0xC000,
            ]
            .map(|start| (start, 0x1000)),
        );
        for (from, len) in asks {
            let to = from + len;
            let oracle_meets = !oracle_meeting(mirror, from, to).is_empty();
            if oracle_meets {
                assert!(
                    index.may_meet(from, to),
                    "may_meet missed {from:#x}..{to:#x}"
                );
            }
            assert_eq!(index.read().any_meeting(from, to), oracle_meets);
            for class in BOTH {
                let first_byte_in = oracle_meeting(mirror, from, from + 1)
                    .iter()
                    .any(|hit| hit.class == class);
                assert_eq!(
                    index.in_class(class, from),
                    first_byte_in,
                    "in_class {class:?} {from:#x}"
                );
            }
        }
        let exact = index.read().spans();
        let truth = oracle_spans(mirror);
        for class in BOTH {
            let (e, t) = (exact[class as usize], truth[class as usize]);
            assert_eq!(
                (e.live, e.low, e.high),
                (t.live, t.low, t.high),
                "spans of {class:?}"
            );
        }
    };

    compare(&index, &mirror);
    assert!(!index.may_meet(0x2000, 0x3000));
    assert!(!index.may_meet(0x3000, 0x3000));

    // Write-combined at 0x2000..0x4000, streamed at 0x8000..0xB000: the
    // gap between is turned away without the lock.
    // Four one-page ranges, given as (class, start, origin).
    let mut epoch = 1;
    for (class, start, origin) in [
        (FinalKind::WriteCombined, 0x2000, 0x2000),
        (FinalKind::WriteCombined, 0x3000, 0x2000),
        (FinalKind::StreamedChunk, 0x8000, 0x8000),
        (FinalKind::StreamedChunk, 0xA000, 0xA000),
    ] {
        epoch += 1;
        let added = range(class, start, start + 0x1000, origin, epoch);
        assert!(index.insert_replacing(Arc::clone(&added)).is_empty());
        mirror.insert(start, added);
        compare(&index, &mirror);
    }
    assert!(!index.may_meet(0x4000, 0x8000));
    assert!(!index.may_meet_class(FinalKind::StreamedChunk, 0x2000, 0x4000));
    assert!(!index.may_meet_class(FinalKind::WriteCombined, 0x8000, 0xB000));

    // A wider streamed range replaces the two it covers.
    epoch += 1;
    let wide = streamed(0x8800, 0xA800, 0x8800, epoch);
    assert_eq!(index.insert_replacing(Arc::clone(&wide)).len(), 2);
    mirror.remove(&0x8000);
    mirror.remove(&0xA000);
    mirror.insert(0x8800, wide);
    compare(&index, &mirror);

    // Both write-combined ranges of origin 0x2000 go by origin.
    assert_eq!(
        index.remove_origin(FinalKind::WriteCombined, 0x2000).len(),
        2
    );
    mirror.remove(&0x2000);
    mirror.remove(&0x3000);
    compare(&index, &mirror);
    assert!(!index.may_meet_class(FinalKind::WriteCombined, 0x2000, 0x4000));

    // The streamed one goes by overlap, leaving nothing.
    assert_eq!(index.remove_overlapping(0x8000, 0xB000).len(), 1);
    mirror.remove(&0x8800);
    compare(&index, &mirror);
    assert!(!index.may_meet(0, usize::MAX));
}

#[test]
fn adding_parts_matches_sorting_and_joining() {
    // The slow way: append, sort, then join neighbours that touch.
    let joined_reference = |list: &mut Vec<(usize, usize)>, lo: usize, hi: usize| {
        list.push((lo, hi));
        list.sort_unstable();
        let mut joined: Vec<(usize, usize)> = Vec::new();
        for &(piece_lo, piece_hi) in list.iter() {
            match joined.last_mut() {
                Some(prev) if piece_lo <= prev.1 => prev.1 = prev.1.max(piece_hi),
                _ => joined.push((piece_lo, piece_hi)),
            }
        }
        *list = joined;
    };
    let mut state = 0x51a7_3c91u32;
    let mut draw = move || {
        state = shift32(state);
        state as usize
    };
    for trial in 0..100 {
        let (mut quick, mut reference) = (Vec::new(), Vec::new());
        for added in 0..40 {
            let lo = 16 * (draw() % 64);
            let hi = lo + 16 * (1 + draw() % 8);
            merge_piece(&mut quick, lo, hi);
            joined_reference(&mut reference, lo, hi);
            assert_eq!(quick, reference, "trial {trial}, piece {added}");
        }
    }
}

#[test]
fn probes_hold_up_while_a_writer_works() {
    const PROBERS: usize = 4;
    const STEPS: usize = 2_000;
    let index = Index::new();
    index.insert_replacing(wc(0x1000_0000, 0x1010_0000, 0x1000_0000, 1));
    index.insert_replacing(streamed(0x8000_0000, 0x8010_0000, 0x8000_0000, 2));
    let finished = AtomicBool::new(false);
    let grown = AtomicUsize::new(0);
    let go = std::sync::Barrier::new(PROBERS + 1);
    std::thread::scope(|threads| {
        for prober in 0..PROBERS {
            let (index, finished, grown, go) = (&index, &finished, &grown, &go);
            threads.spawn(move || {
                go.wait();
                let mut rounds = 0usize;
                while rounds < 64 || !finished.load(Acquire) {
                    // The two fixed ranges are always seen, and only in their class.
                    assert!(index.in_class(FinalKind::WriteCombined, 0x1000_1000));
                    assert!(index.in_class(FinalKind::StreamedChunk, 0x8000_1000));
                    assert!(!index.in_class(FinalKind::StreamedChunk, 0x1000_1000));
                    // The gap between the heaps stays empty.
                    assert!(!index.in_class(FinalKind::WriteCombined, 0x7000_0000));
                    assert!(!index.in_class(FinalKind::StreamedChunk, 0x7000_0000));
                    // A range that grew the span is never turned away.
                    let count = grown.load(Acquire);
                    if count > 0 {
                        let newest = 0x5000_0000 + 0x2000 * (count - 1);
                        assert!(
                            index.may_meet(newest, newest + 0x1000),
                            "may_meet missed the new range {newest:#x}"
                        );
                        assert!(
                            index.may_meet_class(FinalKind::WriteCombined, newest, newest + 0x1000),
                            "may_meet_class missed the new range {newest:#x}"
                        );
                    }
                    let lane = (rounds + prober) & 31;
                    std::hint::black_box(
                        index
                            .may_meet(0x2000_0000 + 0x1_0000 * lane, 0x2000_1000 + 0x1_0000 * lane),
                    );
                    rounds += 1;
                }
            });
        }
        let (index, finished, grown, go) = (&index, &finished, &grown, &go);
        threads.spawn(move || {
            go.wait();
            for turn in 0..STEPS {
                // Every fourth turn a range above the span so far, kept.
                if turn % 4 == 0 {
                    let count = turn / 4;
                    let at = 0x5000_0000 + 0x2000 * count;
                    index.insert_replacing(wc(at, at + 0x1000, at, 10_000 + count as u64));
                    grown.store(count + 1, Release);
                }
                let at = 0x2000_0000 + 0x1_0000 * (turn & 31);
                if index.remove_overlapping(at, at + 0x4000).is_empty() {
                    index.insert_replacing(wc(at, at + 0x4000, at, 10 + turn as u64));
                }
            }
            finished.store(true, Release);
        });
    });
}

#[test]
fn removal_by_origin_takes_one_buffers_run() {
    let index = Index::new();
    // Streamed 0x1000 | write-combined 0x2000..0x5000 (one origin, three
    // ranges) | write-combined 0x5000 | streamed 0x6000.
    let layout = [
        (FinalKind::StreamedChunk, 0x1000, 0x1000),
        (FinalKind::WriteCombined, 0x2000, 0x2000),
        (FinalKind::WriteCombined, 0x3000, 0x2000),
        (FinalKind::WriteCombined, 0x4000, 0x2000),
        (FinalKind::WriteCombined, 0x5000, 0x5000),
        (FinalKind::StreamedChunk, 0x6000, 0x6000),
    ];
    for (generation, (class, at, origin)) in (1u64..).zip(layout) {
        index.insert_replacing(range(class, at, at + 0x1000, origin, generation));
    }
    // The wrong class, or an origin with no range, takes nothing.
    assert!(
        index
            .remove_origin(FinalKind::StreamedChunk, 0x2000)
            .is_empty()
    );
    assert!(
        index
            .remove_origin(FinalKind::WriteCombined, 0x0800)
            .is_empty()
    );
    assert!(
        index
            .remove_origin(FinalKind::WriteCombined, 0x9000)
            .is_empty()
    );

    assert_eq!(
        index.remove_origin(FinalKind::WriteCombined, 0x2000).len(),
        3
    );
    let spans = index.published().unwrap();
    let pick = |s: Extent| (s.live, s.low, s.high);
    assert_eq!(
        pick(spans[FinalKind::WriteCombined as usize]),
        (1, 0x5000, 0x6000)
    );
    assert_eq!(
        pick(spans[FinalKind::StreamedChunk as usize]),
        (2, 0x1000, 0x7000)
    );
    assert!(!index.may_meet_class(FinalKind::WriteCombined, 0x2000, 0x5000));
    assert!(index.may_meet_class(FinalKind::WriteCombined, 0x5000, 0x6000));

    // The last write-combined origin gone: that class is empty, the other
    // untouched.
    assert_eq!(
        index.remove_origin(FinalKind::WriteCombined, 0x5000).len(),
        1
    );
    let spans = index.published().unwrap();
    assert_eq!(
        pick(spans[FinalKind::WriteCombined as usize]),
        (0, usize::MAX, 0)
    );
    assert_eq!(
        pick(spans[FinalKind::StreamedChunk as usize]),
        (2, 0x1000, 0x7000)
    );
}

#[test]
fn meeting_preserves_order_across_empty_single_and_dual_lanes() {
    let index = Index::new();
    // Both lanes empty.
    assert!(index.read().meeting(0x1000, 0x9000).is_empty());

    // Only lane B (WriteCombined) populated.
    index.insert_replacing(wc(0x2000, 0x3000, 0x2000, 1));
    index.insert_replacing(wc(0x6000, 0x7000, 0x6000, 2));
    let only_b: Vec<usize> = index
        .read()
        .meeting(0x1000, 0x8000)
        .into_iter()
        .map(|r| r.lo)
        .collect();
    assert_eq!(only_b, [0x2000, 0x6000]);

    // Interleave lane A (StreamedChunk) with lane B.
    index.insert_replacing(streamed(0x1000, 0x1800, 0x1000, 3));
    index.insert_replacing(streamed(0x4000, 0x5000, 0x4000, 4));
    index.insert_replacing(streamed(0x7000, 0x8000, 0x7000, 5));
    let both: Vec<usize> = index
        .read()
        .meeting(0x1000, 0x8000)
        .into_iter()
        .map(|r| r.lo)
        .collect();
    assert_eq!(both, [0x1000, 0x2000, 0x4000, 0x6000, 0x7000]);

    // Window hitting only lane A.
    let only_a: Vec<usize> = index
        .read()
        .meeting(0x3800, 0x5800)
        .into_iter()
        .map(|r| r.lo)
        .collect();
    assert_eq!(only_a, [0x4000]);
}

#[test]
#[ignore = "benchmark"]
fn benchmark_probes_between_the_heaps() {
    let index = Index::new();
    let single = std::sync::RwLock::new(BTreeMap::<usize, Arc<FinalRange>>::new());
    for n in 0..128usize {
        let (heap_at, arena_at) = (0x2_0000_0000 + n * 0x20_0000, 0x8_0000_0000 + n * 0x20_0000);
        let heap = wc(heap_at, heap_at + 0x10_0000, 0x2_0000_0000, n as u64 + 1);
        let arena = streamed(
            arena_at,
            arena_at + 0x10_0000,
            0x8_0000_0000,
            n as u64 + 200,
        );
        index.insert_replacing(Arc::clone(&heap));
        index.insert_replacing(Arc::clone(&arena));
        let mut map = single.write().unwrap();
        map.insert(heap.lo, heap);
        map.insert(arena.lo, arena);
    }
    // One span over both heaps sends every probe between them to the lock.
    let one_span = (0x2_0000_0000usize, 0x8_1000_0000usize);
    // Four 16 KiB probes in the gap between the heaps.
    let between = [
        0x3_1000_0000usize,
        0x4_2000_0000,
        0x5_3000_0000,
        0x6_4000_0000,
    ]
    .map(|start| (start, start + 0x4000));
    let (threads, rounds) = (8usize, 1_000_000usize);
    let time = |probe: &(dyn Fn(usize, usize) -> bool + Sync)| {
        let began = std::time::Instant::now();
        std::thread::scope(|pool| {
            for _ in 0..threads {
                pool.spawn(|| {
                    let found = (0..rounds).filter(|n| {
                        let (from, to) = between[n & 3];
                        probe(from, to)
                    });
                    std::hint::black_box(found.count());
                });
            }
        });
        began.elapsed().as_secs_f64() * 1e3
    };
    let before = time(&|from, to| {
        from < to
            && from < one_span.1
            && to > one_span.0
            && !oracle_meeting(&single.read().unwrap(), from, to).is_empty()
    });
    let after = time(&|from, to| index.may_meet(from, to) && index.read().any_meeting(from, to));
    eprintln!(
        "{threads} threads x {rounds} probes between the heaps: one span and a lock {before:.2} ms, per-class spans \
         {after:.2} ms ({:.2}x)",
        before / after
    );
}
