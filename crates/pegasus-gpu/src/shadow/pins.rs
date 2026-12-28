//! Behaviour pinned before the module was rewritten: the range arithmetic,
//! the merge of what the card wrote, the flight counts, the job cutting and
//! the table of title buffers, each through what runs without a GPU. The
//! expected values were taken from the code as it stood before the rewrite.

use super::*;

/// Tests that touch the process-wide tables run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// Drops every kept snapshot buffer.
fn empty_pool() {
    POOL.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

fn pool_len() -> usize {
    POOL.lock()
        .map_or_else(|e| e.into_inner().len(), |kept| kept.len())
}

pub(super) fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn joined_sorts_and_fuses_touching_and_overlapping_ranges() {
    assert_eq!(joined(vec![]), vec![]);
    assert_eq!(joined(vec![(10, 20), (0, 5)]), vec![(0, 5), (10, 20)]);
    assert_eq!(joined(vec![(10, 20), (20, 30)]), vec![(10, 30)]);
    assert_eq!(
        joined(vec![(10, 20), (15, 18), (5, 12), (40, 41)]),
        vec![(5, 20), (40, 41)]
    );
    assert_eq!(joined(vec![(3, 4), (3, 9), (3, 4)]), vec![(3, 9)]);
}

#[test]
fn outside_leaves_the_gaps_between_skipped_ranges() {
    assert_eq!(outside(0, 100, vec![]), vec![(0, 100)]);
    assert_eq!(
        outside(0, 100, vec![(20, 30), (10, 15)]),
        vec![(0, 10), (15, 20), (30, 100)]
    );
    assert_eq!(outside(10, 50, vec![(0, 12), (45, 80)]), vec![(12, 45)]);
    assert_eq!(outside(10, 50, vec![(0, 60)]), vec![]);
    assert_eq!(outside(10, 50, vec![(0, 5), (60, 70)]), vec![(10, 50)]);
    assert_eq!(
        outside(10, 50, vec![(20, 30), (25, 35)]),
        vec![(10, 20), (35, 50)]
    );
    assert_eq!(outside(10, 10, vec![]), vec![]);
}

#[test]
fn pieces_are_cut_on_title_memory_64k_lines() {
    const P: usize = 64 << 10;
    // A copy starting on a line.
    assert_eq!(pieces_of(0x10_0000, 0, 1), 0..1);
    assert_eq!(pieces_of(0x10_0000, 0, P), 0..1);
    assert_eq!(pieces_of(0x10_0000, 0, P + 1), 0..2);
    assert_eq!(pieces_of(0x10_0000, P, 3 * P), 1..3);
    // A copy starting 0x100 past a line: piece 0 holds offsets 0..P-0x100.
    assert_eq!(pieces_of(0x10_0100, 0, 1), 0..1);
    assert_eq!(pieces_of(0x10_0100, P - 0x100 - 1, P - 0x100), 0..1);
    assert_eq!(pieces_of(0x10_0100, P - 0x100, P - 0x100 + 1), 1..2);
    assert_eq!(pieces_of(0x10_0100, 10, 2 * P), 0..3);

    assert_eq!(piece_at(0x10_0000, 3 * P, 0), (0, P));
    assert_eq!(piece_at(0x10_0000, 3 * P, 2), (2 * P, 3 * P));
    assert_eq!(piece_at(0x10_0000, 2 * P + 5, 2), (2 * P, 2 * P + 5));
    assert_eq!(piece_at(0x10_0100, 3 * P, 0), (0, P - 0x100));
    assert_eq!(piece_at(0x10_0100, 3 * P, 1), (P - 0x100, 2 * P - 0x100));
    assert_eq!(piece_at(0x10_0100, 100, 0), (0, 100));
}

#[test]
fn card_spans_and_their_pieces() {
    const P: usize = 64 << 10;
    let span = card_span_of(0x10_0100, 0x50, 2 * P);
    assert_eq!(
        span,
        CardSpan {
            from: 0x50,
            to: 2 * P as u32,
            first: 0,
            pieces: 3,
            skew: 0x100
        }
    );
    assert_eq!(card_piece_of(0x10_0100, 4 * P, &span, 0), (0x50, P - 0x100));
    assert_eq!(
        card_piece_of(0x10_0100, 4 * P, &span, 1),
        (P - 0x100, 2 * P - 0x100)
    );
    assert_eq!(
        card_piece_of(0x10_0100, 4 * P, &span, 2),
        (2 * P - 0x100, 2 * P)
    );

    let span = card_span_of(0x20_0000, 3 * P + 4, 3 * P + 8);
    assert_eq!(
        span,
        CardSpan {
            from: 3 * P as u32 + 4,
            to: 3 * P as u32 + 8,
            first: 3,
            pieces: 1,
            skew: 0
        }
    );
    assert_eq!(
        card_piece_of(0x20_0000, 5 * P, &span, 0),
        (3 * P + 4, 3 * P + 8)
    );

    assert_eq!(card_hash_bytes(0), 32);
    assert_eq!(card_hash_bytes(P as u64), 48);
    assert_eq!(card_hash_bytes(10 * P as u64 + 1), 12 * 16);
}

#[test]
fn first_and_last_differences_cover_chunks_and_tails() {
    let a = vec![7u8; 100];
    assert_eq!(first_difference(&a, &a), None);
    assert_eq!(last_difference(&a, &a), None);
    for at in [0usize, 5, 31, 32, 33, 63, 64, 95, 96, 99] {
        let mut b = a.clone();
        b[at] = 8;
        assert_eq!(first_difference(&a, &b), Some(at), "first at {at}");
        assert_eq!(last_difference(&a, &b), Some(at), "last at {at}");
    }
    let mut b = a.clone();
    b[3] = 0;
    b[70] = 0;
    b[98] = 0;
    assert_eq!(first_difference(&a, &b), Some(3));
    assert_eq!(last_difference(&a, &b), Some(98));
    // Only the common length is looked at.
    let short = vec![7u8; 40];
    let mut long = vec![7u8; 90];
    long[60] = 1;
    assert_eq!(first_difference(&short, &long), None);
    assert_eq!(last_difference(&long, &short), None);
    long[39] = 1;
    assert_eq!(first_difference(&short, &long), Some(39));
    assert_eq!(last_difference(&long, &short), Some(39));
    assert_eq!(first_difference(&[], &[]), None);
}

#[test]
fn changed_runs_hold_every_differing_byte_and_no_equal_one() {
    let was = vec![0u8; 40];
    assert_eq!(changed_runs(&was, &was), vec![]);
    let mut now = was.clone();
    now[0] = 1;
    now[1] = 1;
    now[9] = 1;
    for b in &mut now[16..30] {
        *b = 2;
    }
    now[39] = 3;
    assert_eq!(
        changed_runs(&now, &was),
        vec![(0, 2), (9, 1), (16, 14), (39, 1)]
    );
    // Different lengths: the common length only.
    assert_eq!(
        changed_runs(&now[..20], &was),
        vec![(0, 2), (9, 1), (16, 4)]
    );
}

#[test]
fn changed_runs_simd_32_byte_skip_matches_bytewise_oracle() {
    fn oracle(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
        let shared = now.len().min(was.len());
        let mut out = Vec::new();
        let mut i = 0;
        while i < shared {
            while i < shared && now[i] == was[i] {
                i += 1;
            }
            if i == shared {
                break;
            }
            let start = i;
            while i < shared && now[i] != was[i] {
                i += 1;
            }
            out.push((start, i - start));
        }
        out
    }

    // Single-byte diffs across every offset 0..256 (aligned & unaligned around 8/32-byte seams).
    let base = vec![0x5Au8; 256];
    assert_eq!(changed_runs(&base, &base), Vec::<(usize, usize)>::new());
    for pos in 0..256 {
        let mut mutated = base.clone();
        mutated[pos] ^= 0xFF;
        assert_eq!(changed_runs(&mutated, &base), vec![(pos, 1)], "pos={pos}");
    }

    // Multi-block equal gaps (32, 64, 96 bytes) separated by runs of varying widths,
    // plus unaligned lengths 0..=260.
    let mut state = 0x1357_9BDF_2468_ACE0u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for len in [
        0usize, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 255, 256, 260,
    ] {
        let was: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(37) & 0xFF) as u8)
            .collect();
        let mut now = was.clone();
        if len > 0 {
            for _ in 0..6 {
                let start = (next() as usize) % len;
                let width = 1 + (next() as usize) % (len - start).min(17);
                for b in &mut now[start..start + width] {
                    *b = b.wrapping_add(1);
                }
            }
        }
        assert_eq!(changed_runs(&now, &was), oracle(&now, &was), "len={len}");
    }
}

#[test]
fn merge_piece_takes_only_card_changes_title_lacks() {
    let was = [0u8, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let now = [0u8, 5, 5, 0, 0, 9, 0, 0, 4, 4];
    // The title wrote byte 3 itself and already holds the card's byte 5.
    let mut title = [0u8, 0, 0, 7, 0, 9, 0, 0, 0, 1];
    let mut runs = vec![(1000, 1)];
    merge_piece(&now, &was, &mut title, 100, &mut runs);
    assert_eq!(title, [0, 5, 5, 7, 0, 9, 0, 0, 4, 4]);
    assert_eq!(runs, vec![(1000, 1), (101, 2), (108, 2)]);

    let mut title = now;
    let mut runs = Vec::new();
    merge_piece(&now, &was, &mut title, 0, &mut runs);
    assert_eq!(runs, vec![]);
}

#[test]
fn back_piece_reads_only_the_differing_stretch() {
    let old = vec![0u8; 64];
    let mut host = old.clone();
    host[10] = 1;
    host[20] = 2;
    let mut title = Vec::new();
    let mut runs = Vec::new();
    let mut asked = None;
    let at = back_piece(&mut host, &old, &mut title, &mut runs, |from, into| {
        asked = Some((from, into.len()));
        into.iter_mut().for_each(|b| *b = 0);
        into[0] = 1; // the title already holds the card's first byte
        into[5] = 9; // and wrote one of its own in between
        true
    });
    assert_eq!(asked, Some((10, 11)));
    assert_eq!(at, Some(10));
    assert_eq!(runs, vec![(10, 1)]);
    assert_eq!(title.len(), 11);
    assert_eq!(&host[10..21], &[1, 0, 0, 0, 0, 9, 0, 0, 0, 0, 2]);

    // Nothing differs: nothing is read.
    let mut same = old.clone();
    let at = back_piece(&mut same, &old, &mut title, &mut runs, |_, _| {
        panic!("read")
    });
    assert_eq!(at, None);

    // Title memory not there.
    let mut host = old.clone();
    host[3] = 4;
    let at = back_piece(&mut host, &old, &mut title, &mut runs, |_, _| false);
    assert_eq!(at, None);
    assert_eq!(host[3], 4);

    // The title already holds every byte the card changed.
    let mut host = old.clone();
    host[3] = 4;
    let at = back_piece(&mut host, &old, &mut title, &mut runs, |_, into| {
        into[0] = 4;
        true
    });
    assert_eq!(at, None);
}

#[test]
fn flights_count_each_submission_once_and_free_at_the_last() {
    let mut flights = Flights::default();
    flights.declare((0, 10), 1);
    flights.declare((0, 10), 1);
    flights.declare((0, 10), 2);
    flights.declare((20, 30), 2);
    // Submission 1 lands: (0, 10) is still held by 2; (40, 50) was never counted.
    assert_eq!(flights.done(&[(0, 10), (40, 50)]), vec![(40, 50)]);
    assert_eq!(flights.done(&[(0, 10), (20, 30)]), vec![(0, 10), (20, 30)]);
    // Counted afresh after it was freed.
    flights.declare((0, 10), 2);
    assert_eq!(flights.done(&[(0, 10)]), vec![(0, 10)]);
    // A declaration by the same number after another number counts again.
    flights.declare((5, 6), 3);
    flights.declare((5, 6), 4);
    flights.declare((5, 6), 3);
    assert_eq!(flights.done(&[(5, 6)]), vec![]);
    assert_eq!(flights.done(&[(5, 6)]), vec![]);
    assert_eq!(flights.done(&[(5, 6)]), vec![(5, 6)]);
}

#[test]
fn pending_keeps_declared_order_once_and_forgets_closed_on_removal() {
    let mut pending = Pending::default();
    pending.push((10, 20));
    pending.push((0, 5));
    pending.push((10, 20));
    assert_eq!(pending.ranges(), &[(10, 20), (0, 5)]);
    assert!(pending.contains(&(0, 5)));
    assert!(!pending.contains(&(0, 6)));
    assert!(!pending.closed(&(0, 5)));
    pending.closed_only.insert((0, 5));
    assert!(pending.closed(&(0, 5)));
    pending.retain(|r| r.0 != 0);
    assert_eq!(pending.ranges(), &[(10, 20)]);
    assert!(!pending.contains(&(0, 5)));
    assert!(!pending.closed(&(0, 5)));
    pending.push((0, 5));
    assert_eq!(pending.ranges(), &[(10, 20), (0, 5)]);
}

#[test]
fn copy_jobs_cut_long_copies_and_group_short_ones() {
    let src: Vec<u8> = (0..(3 * WIDE_JOB + 100))
        .map(|i| (i * 7 + i / 251) as u8)
        .collect();
    let mut dst = vec![0u8; src.len()];
    let s = src.as_ptr() as usize;
    let d = dst.as_mut_ptr() as usize;
    // One long copy of 2.5 MiB and many short ones.
    let mut copies = vec![(s, d, 2 * WIDE_JOB + WIDE_JOB / 2)];
    let mut at = 2 * WIDE_JOB + WIDE_JOB / 2;
    while at + 1000 <= src.len() {
        copies.push((s + at, d + at, 1000));
        at += 1000;
    }
    let jobs = copy_jobs(copies);
    assert_eq!(jobs.len(), 3);
    for job in jobs {
        job();
    }
    assert_eq!(&dst[..at], &src[..at]);
    assert!(dst[at..].iter().all(|&b| b == 0));
    assert_eq!(copy_jobs(Vec::new()).len(), 0);
    assert_eq!(copy_jobs(vec![(s, d, WIDE_JOB)]).len(), 1);
    assert_eq!(copy_jobs(vec![(s, d, WIDE_JOB + 1)]).len(), 2);
}

#[test]
fn find_pieces_reports_differing_pieces_per_scan_in_order() {
    const P: usize = 64 << 10;
    let len = 40 * P;
    let before = vec![1u8; len];
    let mut now = before.clone();
    // Copy 0 starts 0x100 past a line; copy 1 on a line.
    now[5] = 2; // piece 0 of copy 0
    now[P - 0x100] = 2; // first byte of piece 1 of copy 0
    now[20 * P + 3] = 2; // deep inside
    now[len - 1] = 2; // the last byte
    let data = now.as_ptr() as usize;
    let old = before.as_ptr() as usize;
    let scans = vec![
        (data, old, 0x10_0100, 0, len),
        (data, old, 0x40_0000, 4, P + 10),
        (0, 0, 0, 0, 0),
        (data, old, 0x40_0000, 6, 7),
    ];
    let found = find_pieces(scans);
    assert_eq!(found.len(), 4);
    assert_eq!(
        found[0],
        vec![
            (0, P - 0x100),
            (P - 0x100, P),
            (20 * P - 0x100, P),
            (len - 0x100, 0x100)
        ]
    );
    assert_eq!(found[1], vec![(4, P - 4)]);
    assert_eq!(found[2], vec![]);
    assert_eq!(found[3], vec![]);
}

#[test]
fn wide_runs_every_job_exactly_once() {
    let counts: Arc<Vec<AtomicU64>> = Arc::new((0..64).map(|_| AtomicU64::new(0)).collect());
    let jobs: Vec<Box<dyn FnOnce() + Send>> = (0..64)
        .map(|i| {
            let counts = counts.clone();
            Box::new(move || {
                counts[i].fetch_add(1, Ordering::Relaxed);
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    wide_run(jobs);
    assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == 1));
    wide_run(Vec::new());
    let one = Arc::new(AtomicU64::new(0));
    let o = one.clone();
    wide_run(vec![Box::new(move || {
        o.fetch_add(1, Ordering::Relaxed);
    })]);
    assert_eq!(one.load(Ordering::Relaxed), 1);
}

#[test]
fn windows_cover_and_null_page() {
    assert_eq!(cover(std::iter::empty()), 0);
    assert_eq!(cover([(0, 10), (5, 10), (30, 5)].into_iter()), 20);
    assert_eq!(cover([(0, 100), (10, 10), (50, 60)].into_iter()), 110);
    assert!(in_null_page(0));
    assert!(in_null_page(0xffff));
    assert!(!in_null_page(0x1_0000));
    assert_eq!(
        window_of(0x1234_5678, 0x1234_5679, 1 << 16),
        (0x1234_0000, 1 << 16)
    );
}

#[test]
fn view_extent_trims_padded_widths_to_the_registered_buffer() {
    let _one = serial();
    // Far from anything else the tests register.
    let base: u64 = 0x7f00_0000_0000;
    register(0x51, base, 100);
    // Width is count x stride rounded to 16 B; the view's elements end inside.
    assert_eq!(view_extent(base, 112, base + 100), 100);
    assert_eq!(view_extent(base, 112, base + 90), 100);
    // Elements end past the buffer: the width stands.
    assert_eq!(view_extent(base, 112, base + 101), 112);
    // Not a multiple of 16, or no padding of this buffer: the width stands.
    assert_eq!(view_extent(base, 100, base + 100), 100);
    assert_eq!(view_extent(base, 128, base + 100), 128);
    assert_eq!(view_extent(base, 0, base), 0);
    // A registered buffer holds the view: the width stands.
    assert_eq!(view_extent(base, 96, base + 96), 96);
    // Nothing at that base.
    assert_eq!(view_extent(base + 0x1000, 112, base + 0x1000 + 100), 112);
    assert!(meets_registered(base as usize + 50, 10));
    assert!(meets_registered(base as usize + 99, 10));
    assert!(!meets_registered(base as usize + 100, 10));
    unregister(0x51, base);
    assert_eq!(view_extent(base, 112, base + 100), 112);
    assert!(!meets_registered(base as usize + 50, 10));
}

#[test]
fn the_table_finds_the_innermost_holder_and_its_span() {
    let _one = serial();
    let base: u64 = 0x7e00_0000_0000;
    register(0x61, base, 0x1000);
    register(0x62, base + 0x100, 0x100);
    register(0x63, base + 0x2000, 0x100);
    {
        let map = &*buffers();
        assert_eq!(
            holding(map, base + 0x110, base + 0x120),
            Some((base + 0x100, 0x62))
        );
        assert_eq!(holding(map, base + 0x10, base + 0x20), Some((base, 0x61)));
        assert_eq!(holding(map, base + 0x1f0, base + 0x210), Some((base, 0x61)));
        assert_eq!(holding(map, base + 0x1000, base + 0x1001), None);
        assert_eq!(holding(map, base + 0x0ff0, base + 0x1001), None);

        assert_eq!(
            holding_span(map, base + 0x110, base + 0x120),
            Some(((base + 0x100, 0x62), base + 0x100, base + 0x2000))
        );
        // Passed over the inner buffer: the span starts at its end.
        assert_eq!(
            holding_span(map, base + 0x300, base + 0x310),
            Some(((base, 0x61), base + 0x200, base + 0x2000))
        );
        assert_eq!(
            holding_span(map, base + 0x10, base + 0x20),
            Some(((base, 0x61), base, base + 0x100))
        );
        assert_eq!(holding_span(map, base + 0x1800, base + 0x1810), None);
    }
    for (resource, start) in [(0x61, base), (0x62, base + 0x100), (0x63, base + 0x2000)] {
        unregister(resource, start);
    }
    assert_eq!(holding(&buffers(), base + 0x10, base + 0x20), None);
}

#[test]
fn snapshot_pool_reuses_the_smallest_fitting_buffer() {
    let _one = serial();
    empty_pool();
    give_back(Vec::with_capacity(0));
    assert_eq!(pool_len(), 0);
    give_back(Vec::with_capacity(8 << 20));
    give_back(Vec::with_capacity(2 << 20));
    give_back(Vec::with_capacity(3 << 20));
    // Fits 2 MiB and 3 MiB (up to 4x the ask): the smallest is taken.
    let v = pooled(1 << 20);
    assert!(v.capacity() >= 2 << 20 && v.capacity() < 3 << 20);
    assert!(v.is_empty());
    // 8 MiB is more than 4x of 1 KiB's floor of 1 MiB: a new buffer.
    let small = pooled(1024);
    assert!(small.capacity() >= 1024);
    assert_eq!(pool_len(), 2);
    // Nine buffers: eight at most are kept.
    empty_pool();
    for _ in 0..9 {
        give_back(Vec::with_capacity(1 << 20));
    }
    assert_eq!(pool_len(), 8);
    empty_pool();
}

#[test]
fn taken_buffers_push_out_what_they_cover_and_wait_for_their_copy() {
    let _one = serial();
    let base: u64 = 0x7d00_0000_0000;
    insert(0x70, base, 0x2000, RegisteredAs::TitleCopied);
    // A buffer of the GPU's heap over another resource's buffer: that one leaves the table.
    insert(0x71, base + 0x800, 0x100, RegisteredAs::GpuOwned(false));
    {
        let map = &*buffers();
        assert_eq!(holding(map, base + 0x10, base + 0x20), None);
        assert_eq!(
            holding(map, base + 0x810, base + 0x820),
            Some((base + 0x800, 0x71))
        );
    }
    assert!(meets_registered(base as usize + 0x8ff, 1));
    assert!(!meets_registered(base as usize + 0x900, 1));
    // No copy yet: a close waits for it; nothing taken at `base`.
    assert_eq!(taken_written(base + 0x800), Some(false));
    assert_eq!(taken_written(base), None);
    assert!(!readback_written(base + 0x800));
    assert!(!readback_written(base));
    // The same resource registered again at the same start replaces its entry.
    insert(0x71, base + 0x800, 0x200, RegisteredAs::GpuOwned(true));
    assert_eq!(
        holding(&buffers(), base + 0x900, base + 0x910),
        Some((base + 0x800, 0x71))
    );
    assert!(let_go_taken(base + 0x800));
    assert!(!let_go_taken(base + 0x800));
    assert_eq!(holding(&buffers(), base + 0x810, base + 0x820), None);
    // A mirrored buffer is no taken one.
    insert(0x72, base, 0x100, RegisteredAs::TitleCopied);
    assert!(!let_go_taken(base));
    unregister(0x72, base);
    assert!(!meets_registered(base as usize, 0x1000));
}

#[test]
fn asks_in_or_reaching_the_null_page_get_no_copy() {
    let _one = serial();
    let before = NULL_REFUSED.load(Ordering::Relaxed);
    assert!(find(0x10, 4).is_none());
    assert!(find(0, 0).is_none());
    // Above the page, but its window would begin at 0.
    assert!(find(0x1_0010, 4).is_none());
    assert_eq!(NULL_REFUSED.load(Ordering::Relaxed) - before, 3);
    assert!(near(0x1234).starts_with("; no title memory copy below it"));
}

/// `outside` gives the old code's answer for every generated case, holes
/// 10 % inverted included (digest from running the old code).
#[test]
fn outside_answers_as_before_for_inverted_holes_too() {
    let (digest, asks) = super::outside_cases::shadow_digest(outside);
    assert_eq!(asks, 200_000);
    assert_eq!(digest, 0x95fd_5c91_bb54_20c5);
}
