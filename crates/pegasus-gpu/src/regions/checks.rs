//! Tests of the regions: the structures on their own (with references and
//! under concurrent writers), then the module's crate functions, pinned
//! against the code this module replaced.

use super::kept::KeptRanges;
use super::owned::{Extent, Owned};
use super::table::{
    Labels, Reservation, Tally, View, Views, execute_read_by_table, execute_read_runs,
    graphics_runs,
};
use super::*;
use std::collections::BTreeMap;
use std::sync::atomic::{
    AtomicBool, AtomicUsize,
    Ordering::{Acquire, Release},
};
use std::sync::{Barrier, RwLock};

#[test]
fn kept_ranges_hold_and_meet() {
    let list = KeptRanges::new();
    assert!(!list.holds(0x1000, 0x100));
    assert!(!list.meets(0x1000, 0x100));

    assert!(list.add(0x1000, 0x1000));
    // A range already present is not added again.
    assert!(!list.add(0x1200, 0x400));
    assert_eq!(list.ranges_added(), 1);

    assert!(list.holds(0x1000, 0x1000));
    assert!(list.holds(0x1FFF, 0));
    assert!(!list.holds(0x2000, 0));
    assert!(!list.holds(0x1800, 0x1000));
    assert!(list.meets(0x1800, 0x1000));
    assert!(list.meets(0x0800, 0x0801));
    assert!(!list.meets(0x0800, 0x0800));

    // More ranges (the list has no inline part to overflow any more).
    assert!(list.add(0x4000, 0x1000));
    assert!(list.add(0x8000, 0x2000));
    assert_eq!(list.ranges_added(), 3);
    assert!(!list.add(0x8100, 0x100));

    assert!(list.holds(0x4000, 0x100));
    assert!(list.holds(0x8000, 0x2000));
    assert!(list.meets(0x9FFF, 0x100));
    assert!(!list.meets(0xA000, 0x100));

    // Next to the top of the address space ends saturate.
    assert!(list.add(usize::MAX - 0xFF, 0x100));
    assert!(list.holds(usize::MAX - 0xFF, 0xFF));
    assert!(!list.holds(usize::MAX - 0x100, 0x100));
}

#[test]
fn kept_ranges_grow_under_concurrent_readers() {
    const REPEATS: usize = 32;
    const WRITER_COUNT: usize = 2;
    const READER_COUNT: usize = 4;
    const TOTAL: usize = 24;
    const STEP: usize = 0x10_0000;
    const SIZE: usize = 0x1000;

    for _ in 0..REPEATS {
        let list = KeptRanges::new();
        let added: [AtomicBool; TOTAL] = [const { AtomicBool::new(false) }; TOTAL];
        let stop = AtomicBool::new(false);
        let writers_finished = AtomicUsize::new(0);
        let gate = Barrier::new(WRITER_COUNT + READER_COUNT);
        let (list, added, stop, writers_finished, gate) =
            (&list, &added, &stop, &writers_finished, &gate);

        std::thread::scope(|s| {
            for reader in 0..READER_COUNT {
                s.spawn(move || {
                    let mut visible = [false; TOTAL];
                    gate.wait();
                    let mut pass_no = 0usize;
                    loop {
                        let over = stop.load(Acquire);
                        // Below every range: a torn link would show here.
                        assert!(!list.holds(0x1000, 0x100));
                        assert!(!list.meets(0x1000, 0x100));
                        for slot in 0..TOTAL {
                            let lo = (slot + 1) * STEP;
                            let clear = lo + SIZE + 0x1000;
                            assert!(!list.holds(clear, 0x100));
                            assert!(!list.meets(clear, 0x100));
                            let was_added = added[slot].load(Acquire);
                            let present = list.holds(lo, SIZE);
                            let met = list.meets(lo + SIZE / 2, SIZE);
                            if was_added {
                                assert!(present, "published range {slot} not present");
                                assert!(met, "published range {slot} not met");
                            }
                            if visible[slot] {
                                assert!(present, "range {slot} seen before is gone");
                            }
                            if present {
                                visible[slot] = true;
                                assert!(list.holds(lo, 0));
                                assert!(list.holds(lo + SIZE - 1, 0));
                                assert!(!list.holds(lo + SIZE, 0));
                                assert!(!list.meets(lo - 0x100, 0x100));
                            }
                        }
                        pass_no += 1;
                        if over && pass_no > 2 {
                            break;
                        }
                        if (pass_no + reader).is_multiple_of(8) {
                            std::thread::yield_now();
                        }
                    }
                    assert!(visible.iter().all(|&fine| fine));
                });
            }
            for writer in 0..WRITER_COUNT {
                s.spawn(move || {
                    gate.wait();
                    for slot in (writer..TOTAL).step_by(WRITER_COUNT) {
                        let lo = (slot + 1) * STEP;
                        assert!(list.add(lo, SIZE));
                        // A range present already, added under contention.
                        assert!(!list.add(lo + 0x100, 0x200));
                        added[slot].store(true, Release);
                    }
                    if writers_finished.fetch_add(1, Release) + 1 == WRITER_COUNT {
                        stop.store(true, Release);
                    }
                });
            }
        });

        assert_eq!(list.ranges_added(), TOTAL);
        for slot in 0..TOTAL {
            let lo = (slot + 1) * STEP;
            assert!(list.holds(lo, SIZE));
            assert!(list.meets(lo + SIZE - 1, 0x100));
            assert!(!list.holds(lo + SIZE, 1));
        }
    }
}

#[test]
fn taken_buffer_released_is_gone() {
    let lo = 0x5555_0000_0000usize;
    assert!(take(lo, 0x1000));
    assert!(taken_totals()[0] >= 1);
    assert!(in_taken(lo, 0x1000));
    assert!(touches_taken(lo + 0x800, 0x1000));
    assert!(untake(lo));
    assert!(!in_taken(lo, 0x1000));
    assert!(!touches_taken(lo, 0x1000));
    // (Not that no buffer is taken: other tests of this binary take and
    // give back buffers of their own meanwhile.)
}

/// Who owns a range of the test's reference.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum Kind {
    PoolRange,
    TakenBuffer,
}

/// The model's ranges sharing a byte with `[addr, last)`, highest first.
fn crossing(
    model: &BTreeMap<usize, (usize, Kind)>,
    addr: usize,
    last: usize,
) -> Vec<(usize, usize, Kind)> {
    model
        .range(..last)
        .rev()
        .take_while(|(_, v)| v.0 > addr)
        .map(|(&s, &(e, kind))| (s, e, kind))
        .collect()
}

#[test]
fn owned_maps_answer_as_a_reference_model() {
    let index = Owned::new();
    let mut model: BTreeMap<usize, (usize, Kind)> = BTreeMap::new();

    let compare_all = |index: &Owned, model: &BTreeMap<usize, (usize, Kind)>| {
        #[rustfmt::skip]
        let questions: [(usize, usize); 21] = [
            (0x0000, 0x100), (0x0FFF, 1), (0x1000, 0), (0x1000, 0x1000), (0x1800, 0x1000),
            (0x2000, 0), (0x2000, 0x1000), (0x2800, 0x1000), (0x3000, 0x1000), (0x4000, 0x1000),
            (0x4FFF, 1), (0x5000, 0x1000), (0x5800, 0x0800), (0x5800, 0x0801), (0x6000, 0x1000),
            (0x7000, 0x1000), (0x8000, 0x1000), (usize::MAX - 0x10, 0x10), (usize::MAX - 1, 1),
            (usize::MAX, 0), (usize::MAX, 1),
        ];
        for &(addr, size) in &questions {
            let last = addr.saturating_add(size.max(1));
            let want_owned = model
                .range(..=addr)
                .next_back()
                .is_some_and(|(_, v)| last <= v.0);
            let want_touches_owned = !crossing(model, addr, last).is_empty();
            let want_touches_taken = crossing(model, addr, last)
                .iter()
                .any(|reader| reader.2 == Kind::TakenBuffer);
            let want_in_taken = model
                .range(..=addr)
                .next_back()
                .is_some_and(|(_, v)| last <= v.0 && v.1 == Kind::TakenBuffer);
            let want_taken_meeting: Vec<usize> = crossing(model, addr, last)
                .into_iter()
                .filter(|reader| reader.2 == Kind::TakenBuffer)
                .map(|reader| reader.0)
                .collect();
            let want_pool_of = model
                .range(..=addr)
                .next_back()
                .filter(|(_, v)| v.1 == Kind::PoolRange && addr < v.0)
                .map(|(&lo, v)| (lo, v.0));

            assert_eq!(
                index.owned(addr, size),
                want_owned,
                "owned({addr:#x}, {size:#x})"
            );
            assert_eq!(
                index.touches_owned(addr, size),
                want_touches_owned,
                "touches_owned({addr:#x}, {size:#x})"
            );
            assert_eq!(
                index.touches_taken(addr, size),
                want_touches_taken,
                "touches_taken({addr:#x}, {size:#x})"
            );
            assert_eq!(
                index.in_taken(addr, size),
                want_in_taken,
                "in_taken({addr:#x}, {size:#x})"
            );
            assert_eq!(
                index.taken_meeting(addr, size),
                want_taken_meeting,
                "taken_meeting({addr:#x}, {size:#x})"
            );
            assert_eq!(
                index.pool_range_of(addr),
                want_pool_of,
                "pool_range_of({addr:#x})"
            );
        }
        let want_pools: Vec<(usize, usize)> = model
            .iter()
            .filter(|(_, v)| v.1 == Kind::PoolRange)
            .map(|(&lo, v)| (lo, v.0))
            .collect();
        assert_eq!(index.pool_ranges(), want_pools);
    };

    // 1. Nothing owned.
    compare_all(&index, &model);

    // 2. One alias pool [0x5000, 0x8000).
    index.edit(|b| b.pool.insert(0x5000, 0x8000));
    model.insert(0x5000, (0x8000, Kind::PoolRange));
    compare_all(&index, &model);

    // 3. One taken buffer [0x2000, 0x3000); the gap up to the pool stays
    // answered from the spans.
    index.edit(|b| {
        assert!(b.take(0x2000, 0x3000, 0));
        // Overlapping: refused.
        assert!(!b.take(0x2800, 0x3800, 0));
    });
    model.insert(0x2000, (0x3000, Kind::TakenBuffer));
    compare_all(&index, &model);

    // 4. More taken buffers: one right before the pool, one at the top of
    // the address space.
    let more = [
        (0x1000, 0x2000),
        (0x4000, 0x5000),
        (usize::MAX - 0x10, usize::MAX),
    ];
    for (s, e) in more {
        index.edit(|b| assert!(b.take(s, e, 0)));
        model.insert(s, (e, Kind::TakenBuffer));
        compare_all(&index, &model);
    }

    // 5. The pool cut in the middle: two pool ranges.
    index.edit(|b| {
        b.pool.remove(&0x5000);
        b.pool.insert(0x5000, 0x6000);
        b.pool.insert(0x7000, 0x8000);
    });
    model.remove(&0x5000);
    model.insert(0x5000, (0x6000, Kind::PoolRange));
    model.insert(0x7000, (0x8000, Kind::PoolRange));
    compare_all(&index, &model);

    // 6. Taken buffers given back lowest, highest, middle, last, so the
    // spans are worked out again each way.
    for gate in [0x1000, usize::MAX - 0x10, 0x2000, 0x4000] {
        index.edit(|b| assert!(b.taken.remove(&gate).is_some()));
        model.remove(&gate);
        compare_all(&index, &model);
    }
    // A pool start is no taken buffer.
    index.edit(|b| assert!(b.taken.remove(&0x5000).is_none()));
    let [_, taken] = index.spans().unwrap();
    assert_eq!(
        taken,
        Extent {
            count: 0,
            lo: usize::MAX,
            hi: 0
        }
    );
    compare_all(&index, &model);
}

#[test]
fn owned_spans_stay_consistent_under_edits() {
    const READER_COUNT: usize = 4;
    const EDITS: usize = 2_000;
    const POOL_LO: usize = 0x5000_0000;
    const POOL_HI: usize = 0x6000_0000;
    const FREE_ADDR: usize = 0x3000_0000;

    let index = Owned::new();
    index.edit(|b| b.pool.insert(POOL_LO, POOL_HI));

    let stop = AtomicBool::new(false);
    let gate = Barrier::new(READER_COUNT + 1);
    let (index, stop, gate) = (&index, &stop, &gate);

    std::thread::scope(|s| {
        for reader in 0..READER_COUNT {
            s.spawn(move || {
                gate.wait();
                let mut step_no = 0usize;
                while !stop.load(Acquire) || step_no < 64 {
                    // The pool stays, and is never taken.
                    assert!(index.owned(POOL_LO + 0x1000, 0x1000));
                    assert!(index.touches_owned(POOL_HI - 0x10, 0x100));
                    assert_eq!(
                        index.pool_range_of(POOL_LO + 0x2000),
                        Some((POOL_LO, POOL_HI))
                    );
                    assert!(!index.touches_taken(POOL_LO, 0x1000));
                    assert!(!index.in_taken(POOL_LO, 0x1000));

                    // The gap between the taken buffers and the pool stays free.
                    assert!(!index.owned(FREE_ADDR, 0x1000));
                    assert!(!index.touches_owned(FREE_ADDR, 0x1000));
                    assert!(!index.touches_taken(FREE_ADDR, 0x1000));
                    assert!(index.pool_range_of(FREE_ADDR).is_none());

                    // Where buffers come and go: consistent answers.
                    let addr = 0x1000_0000 + ((step_no + reader) & 31) * 0x1_0000;
                    if index.in_taken(addr, 0x1000) {
                        assert!(index.pool_range_of(addr).is_none());
                    }
                    step_no += 1;
                }
            });
        }
        s.spawn(move || {
            gate.wait();
            for edit in 0..EDITS {
                let lo = 0x1000_0000 + (edit & 31) * 0x1_0000;
                index.edit(|b| {
                    if b.taken.contains_key(&lo) {
                        assert!(b.taken.remove(&lo).is_some());
                    } else {
                        assert!(b.take(lo, lo + 0x4000, 0));
                    }
                });
            }
            stop.store(true, Release);
        });
    });
}

fn reservation(lo: usize, size: usize, flags: u64, protect: u32) -> Reservation {
    Reservation {
        base: lo,
        len: size,
        labels: Labels {
            kind: 0,
            flags,
            protect,
        },
        tally: Tally::new(),
    }
}

/// The graphics heap's answer worked out by a sweep over the reservations.
fn graphics_swept(table: &[Reservation], addr: usize, last: usize) -> bool {
    let mut heap: Vec<(usize, usize)> = table
        .iter()
        .filter(|reader| reader.labels.flags == Labels::GRAPHICS_HEAP_FLAGS)
        .map(|reader| (reader.base, reader.len))
        .collect();
    heap.sort_unstable();
    let mut reached = addr;
    for (b, step_no) in heap {
        if b <= reached && b.saturating_add(step_no) > reached {
            reached = b.saturating_add(step_no);
        }
    }
    reached >= last
}

#[test]
fn views_answer_as_the_table() {
    const HEAP: u64 = Labels::GRAPHICS_HEAP_FLAGS;
    const EXECUTE_READ: u32 = 0x8000;
    let views = Views::new();
    let post = |table: &[Reservation]| {
        views.post(
            execute_read_runs(table).as_deref(),
            graphics_runs(table).as_deref(),
        )
    };

    // 1. An execute-read reservation inside a bigger graphics-heap
    // placeholder, nothing else over it.
    let table = vec![
        reservation(0x1000_0000, 0x1000_0000, HEAP, 0x2004),
        reservation(0x1200_0000, 0x0100_0000, HEAP, EXECUTE_READ | 0x404),
        reservation(0x2000_0000, 0x0400_0000, HEAP, 0x2004), // right after the first
        reservation(0x3000_0000, 0x0200_0000, HEAP, 0x2004), // a run of its own
        reservation(0x4000_0000, 0x0200_0000, 0x183, 0x22004), // not the graphics heap
    ];
    post(&table);
    assert_eq!(
        execute_read_runs(&table).map(|reader| reader.len()),
        Some(1)
    );
    assert_eq!(
        views.list(View::GraphicsHeap),
        Some(vec![(0x1000_0000, 0x2400_0000), (0x3000_0000, 0x3200_0000)])
    );

    #[rustfmt::skip]
    let asked: [(usize, usize); 13] = [
        (0x0FFF_FFFF, 1), (0x1000_0000, 0x100), (0x11FF_FFFF, 2), (0x1200_0000, 0),
        (0x1200_0000, 0x0100_0000), (0x1200_0000, 0x0100_0001), (0x12FF_FFFF, 0),
        (0x1300_0000, 0), (0x1FFF_F000, 0x2000), (0x23FF_F000, 0x2000),
        (0x3000_0000, 0x0200_0000), (0x4000_0000, 0x1000), (usize::MAX, 1),
    ];
    for &(addr, size) in &asked {
        let last = addr.saturating_add(size.max(1));
        assert_eq!(
            views.holds(View::ExecuteRead, addr, last),
            Some(execute_read_by_table(&table, addr, last)),
            "exec_read({addr:#x}, {size:#x})"
        );
        let fast = if addr >= last {
            true
        } else {
            views.holds(View::GraphicsHeap, addr, last).unwrap()
        };
        assert_eq!(
            fast,
            graphics_swept(&table, addr, last),
            "graphics_heap({addr:#x}..{last:#x})"
        );
    }

    // 2. A smaller reservation inside the execute-read one: the view is
    // unknown.
    let mut inner = table;
    inner.push(reservation(0x1210_0000, 0x0010_0000, HEAP, 0x2004));
    post(&inner);
    assert_eq!(execute_read_runs(&inner), None);
    assert_eq!(
        views.holds(View::ExecuteRead, 0x1200_0000, 0x1200_0100),
        None
    );

    // 3. One of the same length overlapping it: unknown too, known again
    // once it is gone.
    let mut same_size = vec![
        reservation(0x5000_0000, 0x1000, HEAP, EXECUTE_READ),
        reservation(0x5000_0800, 0x1000, HEAP, 0x2004),
    ];
    post(&same_size);
    assert_eq!(execute_read_runs(&same_size), None);
    same_size.pop();
    post(&same_size);
    assert_eq!(
        execute_read_runs(&same_size).map(|reader| reader.len()),
        Some(1)
    );
    assert_eq!(
        views.holds(View::ExecuteRead, 0x5000_0000, 0x5000_1000),
        Some(true)
    );

    // 4. More separate graphics-heap runs than the view holds: unknown.
    let too_many: Vec<Reservation> = (0..=super::table::RUNS)
        .map(|i| reservation((i + 1) * 0x1000_0000, 0x1000, HEAP, 0x2004))
        .collect();
    post(&too_many);
    assert_eq!(graphics_runs(&too_many), None);
    assert_eq!(
        views.holds(View::GraphicsHeap, 0x1000_0000, 0x1000_0100),
        None
    );
    assert_eq!(views.list(View::GraphicsHeap), None);
}

#[test]
fn views_never_tear() {
    const READER_COUNT: usize = 4;
    let views = Views::new();
    let first_set: [(usize, usize); 2] = [(0x1000, 0x2000), (0x3000, 0x4000)];
    let second_set: [(usize, usize); 3] = [(0x5000, 0x6000), (0x7000, 0x8000), (0x9000, 0xA000)];
    views.post(Some(&first_set), Some(&first_set));

    let stop = AtomicBool::new(false);
    let gate = Barrier::new(READER_COUNT + 1);
    let (views, stop, gate) = (&views, &stop, &gate);

    std::thread::scope(|s| {
        for _ in 0..READER_COUNT {
            s.spawn(move || {
                gate.wait();
                while !stop.load(Acquire) {
                    for view in [View::ExecuteRead, View::GraphicsHeap] {
                        if let Some(runs) = views.list(view) {
                            let as_first = runs.as_slice() == [(0x1000, 0x2000), (0x3000, 0x4000)];
                            let as_second = runs.as_slice()
                                == [(0x5000, 0x6000), (0x7000, 0x8000), (0x9000, 0xA000)];
                            assert!(as_first || as_second, "torn view seen: {runs:?}");
                        }
                        if let Some(inside_gap) = views.holds(view, 0x2400, 0x2500) {
                            assert!(!inside_gap, "a gap is never in a view");
                        }
                    }
                }
            });
        }
        s.spawn(move || {
            gate.wait();
            for i in 0..5000 {
                match i % 3usize {
                    0 => views.post(Some(&first_set), Some(&second_set)),
                    1 => views.post(Some(&second_set), Some(&first_set)),
                    _ => views.post(None, None),
                }
            }
            views.post(Some(&first_set), Some(&first_set));
            stop.store(true, Release);
        });
    });
    assert_eq!(
        views.list(View::GraphicsHeap),
        Some(vec![(0x1000, 0x2000), (0x3000, 0x4000)])
    );
    assert_eq!(
        views.list(View::ExecuteRead),
        Some(vec![(0x1000, 0x2000), (0x3000, 0x4000)])
    );
}

#[test]
#[ignore = "benchmark"]
fn bench_owned_spans_against_one_lock() {
    use std::time::Instant;

    let index = Owned::new();
    let one_lock: RwLock<BTreeMap<usize, (usize, Kind)>> = RwLock::new(BTreeMap::new());
    {
        let mut locked = one_lock.write().unwrap();
        index.edit(|b| {
            b.pool.insert(0x5_0000_0000, 0x5_4000_0000);
            locked.insert(0x5_0000_0000, (0x5_4000_0000, Kind::PoolRange));
            for i in 0..256 {
                let lo = 0x2_0000_0000 + i * 0x20_0000;
                assert!(b.take(lo, lo + 0x10_0000, 0));
                locked.insert(lo, (lo + 0x10_0000, Kind::TakenBuffer));
            }
        });
    }

    // Answered from the spans: heap misses and pool hits.
    let span_questions: [(usize, usize); 4] = [
        (0x1_2340_0000, 0x1000),
        (0x3_4560_0000, 0x1000),
        (0x5_1234_0000, 0x4000),
        (0x4_0000_1000, 0x2000),
    ];
    // Inside the span of 256 taken buffers: every one asks the maps.
    let map_questions: [(usize, usize); 4] = [
        (0x2_0000_0000, 0x1000),
        (0x2_0010_4000, 0x1000),
        (0x2_0020_8000, 0x2000),
        (0x2_1000_0000, 0x4000),
    ];
    let workers = 8usize;
    let rounds = 1_000_000usize;

    for (what, questions) in [
        (
            "from the spans (one pool, outside the taken span)",
            span_questions,
        ),
        ("asking the maps (inside 256 taken)", map_questions),
    ] {
        let began = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    let mut found = 0usize;
                    for i in 0..rounds {
                        let (addr, size) = questions[i & 3];
                        let last = addr.saturating_add(size.max(1));
                        found += usize::from(
                            one_lock
                                .read()
                                .unwrap()
                                .range(..=addr)
                                .next_back()
                                .is_some_and(|(_, v)| last <= v.0),
                        );
                    }
                    std::hint::black_box(found);
                });
            }
        });
        let locked = began.elapsed();

        let again = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    let mut found = 0usize;
                    for i in 0..rounds {
                        let (addr, size) = questions[i & 3];
                        found += usize::from(index.owned(addr, size));
                    }
                    std::hint::black_box(found);
                });
            }
        });
        let spans = again.elapsed();
        eprintln!(
            "{workers} threads x {rounds} owned() [{what}]: one lock and one map {:.2} ms, spans then maps {:.2} ms, {:.2}x",
            locked.as_secs_f64() * 1e3,
            spans.as_secs_f64() * 1e3,
            locked.as_secs_f64() / spans.as_secs_f64(),
        );
    }
}

#[test]
#[ignore = "benchmark"]
fn bench_kept_list_against_one_lock() {
    use std::time::Instant;

    let heaps: [(usize, usize); 4] = [
        (0x1_0000_0000, 0x4000_0000),
        (0x2_0000_0000, 0x4000_0000),
        (0x3_0000_0000, 0x4000_0000),
        (0x4_0000_0000, 0x4000_0000),
    ];
    let locked: RwLock<Vec<(usize, usize)>> = RwLock::new(heaps.to_vec());
    let list = KeptRanges::new();
    for &(b, step_no) in &heaps {
        list.add(b, step_no);
    }
    let questions: [(usize, usize); 4] = [
        (0x1_1234_0000, 0x1000),
        (0x4_2000_0000, 0x4000),
        (0x9_0000_0000, 0x1000),
        (0x3_3FFF_F000, 0x1000),
    ];
    let workers = 8usize;
    let rounds = 1_000_000usize;

    let began = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let mut found = 0usize;
                for i in 0..rounds {
                    let (addr, size) = questions[i & 3];
                    let last = addr.saturating_add(size.max(1));
                    found += usize::from(
                        locked
                            .read()
                            .unwrap()
                            .iter()
                            .any(|&(b, step_no)| b <= addr && last <= b + step_no),
                    );
                }
                std::hint::black_box(found);
            });
        }
    });
    let with_lock = began.elapsed();

    let again = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let mut found = 0usize;
                for i in 0..rounds {
                    let (addr, size) = questions[i & 3];
                    found += usize::from(list.holds(addr, size));
                }
                std::hint::black_box(found);
            });
        }
    });
    let linked = again.elapsed();
    eprintln!(
        "{workers} threads x {rounds} questions of 4 heaps: behind a lock {:.2} ms, linked list {:.2} ms, {:.2}x",
        with_lock.as_secs_f64() * 1e3,
        linked.as_secs_f64() * 1e3,
        with_lock.as_secs_f64() / linked.as_secs_f64(),
    );
}

// The module's crate functions, pinned before the rewrite. The tables are
// process-wide, so each test keeps to an address range of its own far above
// the host's heaps. Only the helpers reach inside the module.

/// One counter of the reservation told exactly as `[base, base + len)`,
/// by name; `why0`..`why4` are the bytes read for each `ReadReason`.
fn tally(base: usize, len: usize, name: &str) -> u64 {
    use super::table::Event as E;
    let table = super::table::table();
    let t = &table
        .iter()
        .find(|r| r.base == base && r.len == len)
        .unwrap()
        .tally;
    let pair = |e: E, i: usize| t.events[e as usize][i].load(Relaxed);
    match name {
        "refreshes" => pair(E::Refreshing, 0),
        "asked" => pair(E::Refreshing, 1),
        "refresh_us" => t.refresh_us.load(Relaxed),
        "reads" => pair(E::CopyRead, 0),
        "read" => pair(E::CopyRead, 1),
        "all_reads" => pair(E::AnyRead, 0),
        "all_read" => pair(E::AnyRead, 1),
        "compares" => pair(E::Compare, 0),
        "compared" => pair(E::Compare, 1),
        "written_back" => t.written_back.load(Relaxed),
        "ask_us" => t.ask_us.load(Relaxed),
        "kept" => pair(E::SkippedRefresh, 0),
        "kept_bytes" => pair(E::SkippedRefresh, 1),
        "unbacked" => pair(E::NotCompared, 0),
        "unbacked_bytes" => pair(E::NotCompared, 1),
        "on_card" => pair(E::CardCopy, 0),
        "on_card_bytes" => pair(E::CardCopy, 1),
        "into" => t.into_owned.load(Relaxed),
        why => t.why[why.strip_prefix("why").unwrap().parse::<usize>().unwrap()].load(Relaxed),
    }
}

/// How many of kind `kind` were refused since the start.
fn refused_so_far(kind: FellBack) -> u64 {
    super::notes::REFUSALS_SEEN[kind as usize].load(Relaxed)
}

/// Stale reads and their bytes since the start.
fn stale_so_far() -> (u64, u64) {
    (
        super::notes::STALE.reads.load(Relaxed),
        super::notes::STALE.bytes.load(Relaxed),
    )
}

#[test]
fn pin_heaps_known_by_their_labels() {
    const A: usize = 0x6100_0000_0000;
    const LEN: usize = 0x40_0000;
    let told_before = reservations_told();
    assert!(is_wc_heap(0x2000_3000, 0x283, 0x2404));
    assert!(!is_wc_heap(0x2000_3000, 0x283, 0x2004));
    assert!(!is_wc_heap(0x2000_2000, 0x283, 0x2404));
    assert!(!in_wc_heap(A, 1));
    reserved(A, LEN, 0x2000_3000, 0x283, 0x2404, true);
    assert!(reservations_told() > told_before);
    assert!(in_wc_heap(A, LEN));
    assert!(in_wc_heap(A + LEN - 1, 0));
    assert!(!in_wc_heap(A + LEN, 0));
    assert!(!in_wc_heap(A + LEN - 1, 2));
    assert!(meets_wc_heap(A + LEN - 1, 2));
    assert!(!meets_wc_heap(A - 0x10, 0x10));
    assert!(meets_wc_heap(A - 0x10, 0x11));
    assert!(in_committed_heap(A, LEN));
    assert!(!in_coherent(A, 1));
    // Told twice: still one heap.
    reserved(A, LEN, 0x2000_3000, 0x283, 0x2404, true);
    assert!(in_wc_heap(A + 0x10, 0x10));
    // A second heap right after it: a range across the two lies in
    // neither, though it meets both.
    reserved(A + LEN, LEN, 0x2000_3000, 0x283, 0x2404, true);
    assert!(in_wc_heap(A + LEN, LEN));
    assert!(!in_wc_heap(A + LEN - 1, 2));
    assert!(meets_wc_heap(A + LEN - 1, 2));
    assert!(!in_committed_heap(A + LEN - 1, 2));

    // Coherent and committed read-write.
    const B: usize = 0x6110_0000_0000;
    reserved(B, 0x20_0000, 0x2000_3000, 0x183, 0x22004, false);
    assert!(in_coherent(B, 0x20_0000));
    assert!(in_committed_heap(B, 0x20_0000));
    assert!(!in_coherent(B, 0x20_0001));
    assert!(!in_wc_heap(B, 1));
    reserved(B + 0x20_0000, 0x20_0000, 0x2000_3000, 0x183, 0x22004, false);
    assert!(!in_coherent(B + 0x1f_ffff, 2));
    assert!(!in_committed_heap(B + 0x1f_ffff, 2));
    assert!(in_coherent(B + 0x20_0000, 0x20_0000));
    // Coherent, reserved only: not committed.
    const C: usize = 0x6120_0000_0000;
    reserved(C, 0x20_0000, 0x2000, 0x183, 0x22004, false);
    assert!(in_coherent(C, 0x1000));
    assert!(!in_committed_heap(C, 0x1000));
    // Coherent, committed read-only: not one of them.
    const D: usize = 0x6130_0000_0000;
    reserved(D, 0x20_0000, 0x3000, 0x183, 0x22002, false);
    assert!(in_coherent(D, 0x1000));
    assert!(!in_committed_heap(D, 0x1000));
    // Write-combined labels, reserved only: the heap but not committed.
    const E: usize = 0x6140_0000_0000;
    reserved(E, 0x20_0000, 0x2000_2000, 0x283, 0x2404, false);
    assert!(!in_wc_heap(E, 1));
    assert!(!in_committed_heap(E, 1));
    // Nothing reserved for an empty length.
    const F: usize = 0x6150_0000_0000;
    reserved(F, 0, 0x2000_3000, 0x183, 0x22004, false);
    assert!(!in_coherent(F, 0));
    // No way to ask about physical pages in this binary.
    assert_eq!(pool_pages(A, A + LEN), None);
}

#[test]
fn pin_alias_pool_placed_cut_and_replaced() {
    const P1: usize = 0x6200_0000_0000;
    const LEN1: usize = 0x100_0000;
    const P2: usize = 0x6300_0000_0000;
    const LEN2: usize = 0x80_0000;
    // The alias pool's arguments of `XMemVirtualAlloc`.
    let (kind, flags, protect) = (0x2040_2000, 0x23, 0x2404);
    let placed = alias_pool_placements();
    reserved(P1, LEN1, kind, flags, protect, true);
    assert_eq!(alias_pool_placements(), placed + 1);
    assert!(owned(P1, LEN1));
    assert!(owned(P1 + LEN1 - 1, 0));
    assert!(!owned(P1 - 1, 2));
    assert!(!owned(P1 + LEN1, 0));
    assert!(touches_owned(P1 - 1, 2));
    assert!(!touches_owned(P1 - 1, 1));
    assert_eq!(pool_range_of(P1 + 5), Some((P1, P1 + LEN1)));
    assert_eq!(pool_range_of(P1 + LEN1), None);
    assert_eq!(alias_pool_ranges(), vec![(P1, P1 + LEN1)]);
    assert!(!touches_taken(P1, LEN1));
    assert!(!in_taken(P1, 1));
    assert!(taken_meeting(P1, LEN1).is_empty());

    // The same pool again, and a part of it: another placement, the
    // same range.
    reserved(P1, LEN1, kind, flags, protect, true);
    reserved(P1 + 0x1000, 0x1000, kind, flags, protect, true);
    assert_eq!(alias_pool_placements(), placed + 3);
    assert_eq!(alias_pool_ranges(), vec![(P1, P1 + LEN1)]);

    // A part the title placed itself with labels of its own: no change.
    reserved(P1 + 0x10_0000, 0x10_0000, 0x2000, 0x23, 0x2004, true);
    assert_eq!(alias_pool_ranges(), vec![(P1, P1 + LEN1)]);

    // A reservation we placed over its middle cuts it in two.
    reserved(P1 + 0x40_0000, 0x10_0000, 0x2000, 0x183, 0x2004, false);
    assert_eq!(
        alias_pool_ranges(),
        vec![(P1, P1 + 0x40_0000), (P1 + 0x50_0000, P1 + LEN1)]
    );
    assert!(!owned(P1 + 0x40_0000, 1));
    assert!(!owned(P1 + 0x3f_0000, 0x2_0000));
    assert!(touches_owned(P1 + 0x3f_0000, 0x2_0000));
    assert!(!touches_owned(P1 + 0x40_0000, 0x10_0000));
    assert!(touches_owned(P1 + 0x40_0000, 0x10_0001));
    assert_eq!(
        pool_range_of(P1 + 0x50_0000),
        Some((P1 + 0x50_0000, P1 + LEN1))
    );
    assert_eq!(pool_range_of(P1 + 0x4f_ffff), None);
    assert_eq!(pool_range_of(P1), Some((P1, P1 + 0x40_0000)));
    // One over its start trims it.
    reserved(P1 - 0x1000, 0x2000, 0x2000, 0x183, 0x2004, false);
    assert_eq!(
        alias_pool_ranges(),
        vec![(P1 + 0x1000, P1 + 0x40_0000), (P1 + 0x50_0000, P1 + LEN1)]
    );

    // No buffer is taken over the pool.
    assert!(!take(P1 + 0x2000, 0x1000));
    assert!(!take(P1 + 0x50_0000 - 0x800, 0x1000));

    // The next pool replaces every range of the earlier one.
    reserved(P2, LEN2, kind, flags, protect, true);
    assert_eq!(alias_pool_placements(), placed + 4);
    assert_eq!(alias_pool_ranges(), vec![(P2, P2 + LEN2)]);
    assert!(!owned(P1 + 0x2000, 1));
    assert!(!touches_owned(P1, LEN1));
    assert!(owned(P2, LEN2));
    assert_eq!(pool_range_of(P2 + LEN2 - 1), Some((P2, P2 + LEN2)));

    // Counted where the GPU owns the memory: a copy on the card goes to
    // its destination if that is owned, else to its source; a write
    // into title memory only where owned.
    const Q: usize = 0x6310_0000_0000;
    reserved(Q, 0x10_0000, 0x2000, 0x183, 0x2004, true);
    on_card(P2 + 0x100, Q + 0x100, 0x80);
    assert_eq!(tally(P2, LEN2, "on_card"), 1);
    assert_eq!(tally(P2, LEN2, "on_card_bytes"), 0x80);
    on_card(Q + 0x100, P2 + 0x100, 0x40);
    assert_eq!(tally(P2, LEN2, "on_card"), 2);
    assert_eq!(tally(P2, LEN2, "on_card_bytes"), 0xc0);
    assert_eq!(tally(Q, 0x10_0000, "on_card"), 0);
    into(P2 + LEN2 - 0x100, 0x300);
    assert_eq!(tally(P2, LEN2, "into"), 0x100);
    into(Q, 0x100);
    assert_eq!(tally(Q, 0x10_0000, "into"), 0);
    kept(P2, 0x200);
    unbacked(P2 + 0x10, 0x20);
    assert_eq!(
        (tally(P2, LEN2, "kept"), tally(P2, LEN2, "kept_bytes")),
        (1, 0x200)
    );
    assert_eq!(
        (
            tally(P2, LEN2, "unbacked"),
            tally(P2, LEN2, "unbacked_bytes")
        ),
        (1, 0x20)
    );
}

#[test]
fn pin_taken_buffers_come_and_go() {
    const T: usize = 0x6400_0000_0000;
    assert!(!take(T, 0));
    assert!(!take(usize::MAX - 1, 2));
    assert!(take(T, 0x1000));
    assert!(!take(T + 0x800, 0x1000));
    assert!(!take(T - 0x800, 0x1000));
    assert!(take(T + 0x1000, 0x1000));
    assert!(taken_totals()[0] >= 2);
    assert!(taken_totals()[1] >= 0x2000);
    assert!(in_taken(T, 0x1000));
    assert!(in_taken(T + 0xfff, 0));
    assert!(!in_taken(T + 0x800, 0x1000));
    assert!(touches_taken(T + 0x800, 0x1000));
    assert!(!touches_taken(T - 0x100, 0x100));
    assert!(touches_taken(T - 0x100, 0x101));
    assert_eq!(taken_meeting(T + 0x800, 0x1000), vec![T + 0x1000, T]);
    assert_eq!(taken_meeting(T + 0x1800, 0), vec![T + 0x1000]);
    assert!(taken_meeting(T - 0x100, 0x100).is_empty());
    assert!(owned(T, 0x1000));
    assert!(!owned(T, 0x2000));
    assert!(touches_owned(T + 0x1fff, 1));
    assert!(!touches_owned(T + 0x2000, 1));
    assert_eq!(pool_range_of(T), None);
    assert!(!untake(T + 0x10));
    assert!(untake(T));
    assert!(!untake(T));
    assert!(!in_taken(T, 1));
    assert!(!owned(T, 1));
    assert_eq!(taken_meeting(T, 0x2000), vec![T + 0x1000]);
    assert!(untake(T + 0x1000));
    assert!(!touches_taken(T, 0x2000));
    // Taken again after its release.
    assert!(take(T, 0x2000));
    assert!(in_taken(T + 0x1000, 0x1000));
    assert!(untake(T));
}

#[test]
fn pin_execute_read_and_graphics_heap_answers() {
    const G: usize = 0x6500_0000_0000;
    // The graphics heap's XMem flags.
    const HEAP: u64 = 0x27;
    reserved(G, 0x1000_0000, 0x2000, HEAP, 0x2004, true);
    reserved(G + 0x200_0000, 0x100_0000, 0x2000, HEAP, 0x8404, true);
    reserved(G + 0x1000_0000, 0x400_0000, 0x2000, HEAP, 0x2004, true);
    reserved(G + 0x2000_0000, 0x200_0000, 0x2000, HEAP, 0x2004, true);
    reserved(G + 0x3000_0000, 0x200_0000, 0x2000, 0x183, 0x22004, true);

    assert!(in_execute_read(G + 0x200_0000, 0x100_0000));
    assert!(in_execute_read(G + 0x2ff_ffff, 0));
    assert!(!in_execute_read(G + 0x200_0000, 0x100_0001));
    assert!(!in_execute_read(G + 0x1ff_ffff, 2));
    assert!(!in_execute_read(G, 0x100));
    assert!(!in_execute_read(G + 0x300_0000, 0));

    assert!(in_graphics_heap(5, 5));
    assert!(in_graphics_heap(G, G + 0x1400_0000));
    assert!(in_graphics_heap(G + 0xfff_f000, G + 0x1000_1000));
    assert!(!in_graphics_heap(G + 0x13ff_f000, G + 0x1400_1000));
    assert!(!in_graphics_heap(G - 1, G + 1));
    assert!(in_graphics_heap(G + 0x2000_0000, G + 0x2200_0000));
    assert!(!in_graphics_heap(G + 0x3000_0000, G + 0x3000_1000));
    let runs: Vec<(u64, u64)> = graphics_heap_runs()
        .into_iter()
        .filter(|r| r.0 >= G as u64 && r.0 < (G + 0x1_0000_0000) as u64)
        .collect();
    assert_eq!(
        runs,
        vec![
            (G as u64, (G + 0x1400_0000) as u64),
            ((G + 0x2000_0000) as u64, (G + 0x2200_0000) as u64)
        ]
    );
    // The table's own answer, used when the view is unknown, agrees.
    let from_table: Vec<(usize, usize)> = super::table::graphics_list()
        .into_iter()
        .filter(|r| r.0 >= G && r.0 < G + 0x1_0000_0000)
        .collect();
    assert_eq!(
        from_table,
        vec![(G, G + 0x1400_0000), (G + 0x2000_0000, G + 0x2200_0000)]
    );
    let mut mine: Vec<(usize, usize)> = with_flags(HEAP)
        .into_iter()
        .filter(|r| r.0 >= G && r.0 < G + 0x1_0000_0000)
        .collect();
    mine.sort_unstable();
    assert_eq!(
        mine,
        vec![
            (G, 0x1000_0000),
            (G + 0x200_0000, 0x100_0000),
            (G + 0x1000_0000, 0x400_0000),
            (G + 0x2000_0000, 0x200_0000)
        ]
    );

    // Told again with other labels: the labels change.
    reserved(G + 0x200_0000, 0x100_0000, 0x2000, HEAP, 0x2004, true);
    assert!(!in_execute_read(G + 0x200_0000, 0x1000));
    reserved(G + 0x200_0000, 0x100_0000, 0x2000, HEAP, 0x8404, true);
    assert!(in_execute_read(G + 0x200_0000, 0x1000));
    // A smaller reservation inside it with labels of its own.
    reserved(G + 0x210_0000, 0x10_0000, 0x2000, HEAP, 0x2004, true);
    assert!(in_execute_read(G + 0x200_0000, 0x10_0000));
    assert!(!in_execute_read(G + 0x200_0000, 0x10_0001));
    assert!(!in_execute_read(G + 0x200_0000, 0x20_0000));
    assert!(!in_execute_read(G + 0x210_0000, 0x100));
    assert!(in_execute_read(G + 0x220_0000, 0x100));
    assert!(in_graphics_heap(G, G + 0x1400_0000));

    // An execute-read reservation overlapped by one of the same length
    // that starts inside it: the other, not being smaller, does not cut
    // an asked range, and its bytes past the first one's end are its own.
    const X: usize = 0x6580_0000_0000;
    reserved(X, 0x1000, 0x2000, 0x3, 0x8404, true);
    reserved(X + 0x800, 0x1000, 0x2000, 0x3, 0x2004, true);
    assert!(in_execute_read(X, 0x800));
    assert!(in_execute_read(X, 0x1000));
    assert!(in_execute_read(X + 0x7ff, 0x10));
    // Bytes held by both belong to the one told first.
    assert!(in_execute_read(X + 0x800, 0x10));
    assert!(!in_execute_read(X, 0x1001));
    assert!(!in_execute_read(X + 0x1000, 0x10));
}

#[test]
fn pin_counts_split_at_reservation_borders() {
    const R1: usize = 0x6600_0000_0000;
    const R2: usize = R1 + 0x1000;
    const N: usize = R1 + 0x400;
    reserved(R1, 0x1000, 0x2000, 0x183, 0x2004, true);
    reserved(R2, 0x1000, 0x2000, 0x183, 0x2004, true);
    // Begins outside: no event in either, bytes split at the borders.
    read(R1 - 0x100, R1 + 0x1100);
    assert_eq!(
        (tally(R1, 0x1000, "reads"), tally(R1, 0x1000, "read")),
        (0, 0x1000)
    );
    assert_eq!(
        (tally(R2, 0x1000, "reads"), tally(R2, 0x1000, "read")),
        (0, 0x100)
    );
    read(R1 + 0x800, R1 + 0x1800);
    assert_eq!(
        (tally(R1, 0x1000, "reads"), tally(R1, 0x1000, "read")),
        (1, 0x1800)
    );
    assert_eq!(
        (tally(R2, 0x1000, "reads"), tally(R2, 0x1000, "read")),
        (0, 0x900)
    );
    // A smaller reservation inside takes its own bytes.
    reserved(N, 0x100, 0x2000, 0x183, 0x2004, true);
    read(R1, R1 + 0x1000);
    assert_eq!(
        (tally(R1, 0x1000, "reads"), tally(R1, 0x1000, "read")),
        (2, 0x2700)
    );
    assert_eq!(
        (tally(N, 0x100, "reads"), tally(N, 0x100, "read")),
        (0, 0x100)
    );
    read(N + 0x80, N + 0x80);
    assert_eq!(tally(N, 0x100, "read"), 0x100);
    // Told again with the same range: its counts stay.
    reserved(R1, 0x1000, 0x2000, 0x183, 0x2404, true);
    assert_eq!(tally(R1, 0x1000, "read"), 0x2700);

    refreshed(R1 + 0xf00, 0x200, 7);
    assert_eq!(
        (
            tally(R1, 0x1000, "refreshes"),
            tally(R1, 0x1000, "asked"),
            tally(R1, 0x1000, "refresh_us")
        ),
        (1, 0x100, 7)
    );
    assert_eq!(
        (
            tally(R2, 0x1000, "refreshes"),
            tally(R2, 0x1000, "asked"),
            tally(R2, 0x1000, "refresh_us")
        ),
        (0, 0x100, 0)
    );

    // `ReadReason::OurWrite` is the second reason, `ReadReason::First` the first.
    why(R1 + 0x300, R1 + 0x500, ReadReason::OurWrite);
    assert_eq!(tally(R1, 0x1000, "why1"), 0x100);
    assert_eq!(tally(N, 0x100, "why1"), 0x100);
    assert_eq!(tally(R1, 0x1000, "why0"), 0);
    why(R1 + 0xf00, R1 + 0x1100, ReadReason::FinalRange);
    assert_eq!(
        (tally(R1, 0x1000, "why4"), tally(R2, 0x1000, "why4")),
        (0x100, 0x100)
    );

    compared(R1 + 0xe00, 0x400, 0x30);
    assert_eq!(
        (
            tally(R1, 0x1000, "compares"),
            tally(R1, 0x1000, "compared"),
            tally(R1, 0x1000, "written_back")
        ),
        (1, 0x200, 0x30)
    );
    assert_eq!(
        (
            tally(R2, 0x1000, "compares"),
            tally(R2, 0x1000, "compared"),
            tally(R2, 0x1000, "written_back")
        ),
        (0, 0x200, 0)
    );

    read_any(R2 - 0x10, 0x20);
    assert_eq!(
        (
            tally(R1, 0x1000, "all_reads"),
            tally(R1, 0x1000, "all_read")
        ),
        (1, 0x10)
    );
    assert_eq!(
        (
            tally(R2, 0x1000, "all_reads"),
            tally(R2, 0x1000, "all_read")
        ),
        (0, 0x10)
    );
    asked(R2 + 0x10, 9);
    assert_eq!(
        (tally(R1, 0x1000, "ask_us"), tally(R2, 0x1000, "ask_us")),
        (0, 9)
    );
}

#[test]
fn pin_refused_and_stale_reads_are_counted() {
    let before = refused_so_far(FellBack::CopyStraddles);
    refused(FellBack::CopyStraddles, 0x6700_0000_0000, 0x10);
    refused(FellBack::CopyStraddles, 0x6700_0000_0000, 0x10);
    assert!(refused_so_far(FellBack::CopyStraddles) >= before + 2);
    let parts = refused_so_far(FellBack::PartOverTaken);
    let (at, window) = (0x6700_0000_0000, 0x1000);
    window_over_taken(at, 0x10, at, window, std::panic::Location::caller());
    assert!(refused_so_far(FellBack::PartOverTaken) > parts);

    let (reads, bytes) = stale_so_far();
    let here = std::panic::Location::caller();
    stale_read(0x6700_0000_0000, 0x40, here);
    stale_read(0x6700_0000_0000, 0x20, here);
    assert!(stale_so_far().0 >= reads + 2);
    assert!(stale_so_far().1 >= bytes + 0x60);
    let mine = stale_reader_list()
        .into_iter()
        .find(|r| r.0 == here.to_string())
        .unwrap();
    assert_eq!((mine.1, mine.2), (2, 0x60));
    let all = stale_reader_list();
    assert!(all.windows(2).all(|w| w[0].2 >= w[1].2));
}

#[cfg(feature = "diagnostics")]
#[test]
fn pin_reservations_described() {
    const W: usize = 0x6800_0000_0000;
    const V: usize = 0x6810_0000_0000;
    reserved(W, 0x10_0000, 0x2000_3000, 0x283, 0x2404, true);
    reserved(V, 0x10_0000, 0x2000, 0x27, 0x2004, true);
    reserved(V + 0x1000, 0x1000, 0x2000, 0x3, 0x8404, true);
    assert_eq!(base_of(V + 0x1000), V + 0x1000);
    assert_eq!(base_of(V + 0x2000), V);
    assert_eq!(base_of(0x6820_0000_0000), 0);
    assert_eq!(
        describe(W),
        format!("reservation {W:#x}+0x100000 (the write-combined heap)")
    );
    assert_eq!(
        describe(V),
        format!(
            "reservation {V:#x}+0x100000 (flags 0x27, protection 0x2004: reached by both, CPU read-write, GPU read-write)"
        )
    );
    assert_eq!(
        describe(V + 0x1000),
        format!(
            "reservation {:#x}+0x1000 (flags 0x3, protection 0x8404: reached by both, CPU read-write, write-combined, GPU execute-read)",
            V + 0x1000
        )
    );
    assert_eq!(describe(0x6820_0000_0000), "memory in no reservation");
    assert_eq!(wc_heap_parts(W - 0x10, W + 0x10), vec![(W, W + 0x10)]);
    assert!(wc_heap_parts(W + 0x10, W).is_empty());
}

#[test]
fn taken_ranges_meeting_returns_sorted_overlapping_subranges() {
    const BASE: usize = 0x6900_0000_0000;
    assert!(take(BASE + 0x2000, 0x1000));
    assert!(take(BASE + 0x5000, 0x2000));
    assert!(taken_ranges_meeting(BASE, 0x2000).is_empty());
    assert!(taken_ranges_meeting(BASE + 0x3000, 0x2000).is_empty());
    assert_eq!(
        taken_ranges_meeting(BASE + 0x1000, 0x7000),
        vec![
            (BASE + 0x2000, BASE + 0x3000),
            (BASE + 0x5000, BASE + 0x7000),
        ]
    );
    assert_eq!(
        taken_ranges_meeting(BASE + 0x2800, 0x3000),
        vec![
            (BASE + 0x2000, BASE + 0x3000),
            (BASE + 0x5000, BASE + 0x7000),
        ]
    );
    assert!(untake(BASE + 0x2000));
    assert!(untake(BASE + 0x5000));
    assert!(taken_ranges_meeting(BASE + 0x1000, 0x7000).is_empty());
}

#[test]
fn owned_seqlock_concurrent_many_ranges_and_overflow_fallback() {
    const READERS: usize = 4;
    const BASE: usize = 0x2000_0000;
    const STRIDE: usize = 0x2_0000;
    const SIZE: usize = 0x1_0000;

    let index = Owned::new();
    // Pre-populate 128 taken buffers (well above count==1 so every query exercises RangeSeq)
    // plus 4 alias pool ranges.
    index.edit(|b| {
        for p in 0..4 {
            let lo = 0x7000_0000 + p * 0x100_0000;
            b.pool.insert(lo, lo + 0x40_0000);
        }
        for i in 0..128 {
            let lo = BASE + i * STRIDE;
            assert!(b.take(lo, lo + SIZE, 1));
        }
    });

    // Verify exact multi-range seqlock answers before concurrent mutation.
    for i in 0..128 {
        let lo = BASE + i * STRIDE;
        assert!(index.owned(lo, SIZE));
        assert!(index.in_taken(lo + 0x100, 0x1000));
        assert!(!index.owned(lo + SIZE, 0x100));
        assert!(!index.touches_taken(lo + SIZE, 0x1000));
        assert_eq!(index.taken_meeting(lo, SIZE), vec![lo]);
        assert_eq!(index.taken_ranges_meeting(lo, SIZE), vec![(lo, lo + SIZE)]);
    }
    assert_eq!(
        index.taken_meeting(BASE, 3 * STRIDE),
        vec![BASE + 2 * STRIDE, BASE + STRIDE, BASE]
    );
    assert_eq!(
        index.taken_ranges_meeting(BASE, 3 * STRIDE),
        vec![
            (BASE, BASE + SIZE),
            (BASE + STRIDE, BASE + STRIDE + SIZE),
            (BASE + 2 * STRIDE, BASE + 2 * STRIDE + SIZE),
        ]
    );
    assert_eq!(index.pool_ranges().len(), 4);
    assert_eq!(
        index.pool_range_of(0x7200_0100),
        Some((0x7200_0000, 0x7240_0000))
    );
    assert_eq!(index.pool_range_of(0x7240_0000), None);

    // Concurrent read/write stress across RangeSeq (both stable buffers and churning buffers).
    let stop = AtomicBool::new(false);
    let gate = Barrier::new(READERS + 1);
    std::thread::scope(|s| {
        for reader in 0..READERS {
            let index = &index;
            let stop = &stop;
            let gate = &gate;
            s.spawn(move || {
                gate.wait();
                let mut iter = 0usize;
                while !stop.load(Acquire) || iter < 128 {
                    // Even indices 0..64 are never removed.
                    let stable = BASE + ((iter + reader) & 31) * 2 * STRIDE;
                    assert!(index.owned(stable + 0x100, 0x400));
                    assert!(index.in_taken(stable, SIZE));
                    assert!(index.touches_taken(stable + SIZE - 1, 0x200));
                    // Gaps between buffers are never owned.
                    assert!(!index.owned(stable + SIZE + 0x100, 0x400));
                    assert!(!index.touches_owned(stable + SIZE + 0x100, 0x400));
                    // Multi-pool lookups stay consistent.
                    let pool_idx = (iter + reader) & 3;
                    let plo = 0x7000_0000 + pool_idx * 0x100_0000;
                    assert_eq!(
                        index.pool_range_of(plo + 0x1000),
                        Some((plo, plo + 0x40_0000))
                    );
                    // Churning odd indices: taken_ranges_meeting must always be sorted & disjoint.
                    let probe = BASE + ((iter + reader) & 63) * STRIDE;
                    let met = index.taken_ranges_meeting(probe, 4 * STRIDE);
                    assert!(met.windows(2).all(|w| w[0].1 <= w[1].0));
                    iter += 1;
                }
            });
        }
        s.spawn(|| {
            gate.wait();
            for step in 0..1500 {
                // Toggle odd slots in 64..128.
                let slot = 64 + ((step % 32) * 2 + 1);
                let lo = BASE + slot * STRIDE;
                index.edit(|b| {
                    if b.taken.contains_key(&lo) {
                        assert!(b.taken.remove(&lo).is_some());
                    } else {
                        assert!(b.take(lo, lo + SIZE, step as u64));
                    }
                });
            }
            stop.store(true, Release);
        });
    });

    // Overflow past TAKEN_SNAP_CAP (1024): verify seamless fallback to RwLock<Book>.
    index.edit(|b| {
        for i in 128..1100 {
            let lo = BASE + i * STRIDE;
            assert!(b.take(lo, lo + SIZE, 2));
        }
    });
    let high = BASE + 1099 * STRIDE;
    assert!(index.owned(high, SIZE));
    assert!(index.in_taken(high, SIZE));
    assert!(!index.in_taken(high + SIZE, 0x100));
    assert_eq!(index.taken_meeting(high, SIZE), vec![high]);
    assert_eq!(
        index.taken_ranges_meeting(high, SIZE),
        vec![(high, high + SIZE)]
    );
}

#[test]
fn res_snap_answers_with_flags_and_overlapped_execute_read_lock_free() {
    let snap = super::table::ResSnap::new();
    let table = vec![
        reservation(0x1000_0000, 0x0400_0000, 0x27, 0x8404),
        reservation(0x1010_0000, 0x0010_0000, 0x27, 0x2004), // inner non-exec-read cuts hole
        reservation(0x2000_0000, 0x0200_0000, 0x183, 0x22004),
    ];
    snap.post(&table);
    assert_eq!(
        snap.with_flags(0x27),
        Some(vec![(0x1000_0000, 0x0400_0000), (0x1010_0000, 0x0010_0000)])
    );
    assert_eq!(
        snap.with_flags(0x183),
        Some(vec![(0x2000_0000, 0x0200_0000)])
    );
    assert_eq!(snap.execute_read(0x1000_0000, 0x1000_1000), Some(true));
    // Straddles inner non-execute-read reservation -> false.
    assert_eq!(snap.execute_read(0x1008_0000, 0x1018_0000), Some(false));
    // Inside inner non-execute-read reservation -> false.
    assert_eq!(snap.execute_read(0x1010_0000, 0x1010_1000), Some(false));
    // Past inner hole -> true again.
    assert_eq!(snap.execute_read(0x1020_0000, 0x1030_0000), Some(true));
}
