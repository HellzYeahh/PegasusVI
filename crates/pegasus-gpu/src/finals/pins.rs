//! Tests of final ranges through the functions other modules call. Each
//! test works in an address window of its own, far from any other test's.

use super::*;
use std::cell::RefCell;

const BASE: usize = 0x7A00_0000_0000;

fn window(n: usize) -> usize {
    BASE + n * 0x100_0000
}

#[test]
fn made_ranges_are_found_by_class_and_end_whole() {
    let a = window(1);
    let g1 = make(FinalKind::WriteCombined, a, a + 0x3000, a, "test");
    assert!(touches(a, a + 1));
    assert!(in_class(FinalKind::WriteCombined, a + 0x2FFF));
    assert!(!in_class(FinalKind::WriteCombined, a + 0x3000));
    assert!(!in_class(FinalKind::StreamedChunk, a + 1));
    // A newer range over part of it replaces it whole.
    let g2 = make(
        FinalKind::WriteCombined,
        a + 0x1000,
        a + 0x4000,
        a + 0x1000,
        "test",
    );
    assert!(g2 > g1);
    assert!(!in_class(FinalKind::WriteCombined, a));
    assert!(in_class(FinalKind::WriteCombined, a + 0x3FFF));
    // An end touching one byte ends all of it.
    end(a + 0x3FFF, a + 0x4000, EndReason::OurWrite);
    assert!(!in_class(FinalKind::WriteCombined, a + 0x1000));
    // Nothing to end: nothing happens.
    end(a, a + 0x10_0000, EndReason::OurWrite);
    // Our writes end what they touch; an empty one nothing.
    make(FinalKind::StreamedChunk, a, a + 0x1000, a, "test");
    written(a + 0x10, 0, false);
    assert!(in_class(FinalKind::StreamedChunk, a));
    written(a + 0x10, 1, true);
    assert!(!in_class(FinalKind::StreamedChunk, a));
}

#[test]
fn ends_by_origin_take_the_origins_ranges_only() {
    let a = window(2);
    make(FinalKind::WriteCombined, a, a + 0x1000, a, "test");
    make(FinalKind::WriteCombined, a + 0x1000, a + 0x2000, a, "test");
    make(
        FinalKind::WriteCombined,
        a + 0x2000,
        a + 0x3000,
        a + 0x2000,
        "test",
    );
    end_origin(FinalKind::StreamedChunk, a, EndReason::BufferFreed);
    assert!(in_class(FinalKind::WriteCombined, a));
    end_origin(FinalKind::WriteCombined, a, EndReason::BufferFreed);
    assert!(
        !in_class(FinalKind::WriteCombined, a) && !in_class(FinalKind::WriteCombined, a + 0x1000)
    );
    assert!(in_class(FinalKind::WriteCombined, a + 0x2000));
    end_origin(FinalKind::WriteCombined, a + 0x2000, EndReason::BufferFreed);
    assert!(!in_class(FinalKind::WriteCombined, a + 0x2000));
}

/// Runs a refresh, returning (plain parts, copied, the copies asked for).
fn refreshed(
    copy_state: &HostHolding,
    from: usize,
    to: usize,
) -> Option<(Vec<(usize, usize)>, usize, Vec<(usize, usize)>)> {
    let asked = RefCell::new(Vec::new());
    let out = refresh_finals(copy_state, from, to, RefreshPath::SubmitRefresh, |x, y| {
        asked.borrow_mut().push((x, y));
        (y - x) / 16
    });
    out.map(|(plain, copied)| (plain, copied, asked.into_inner()))
}

#[test]
fn refreshes_copy_each_generation_once() {
    let a = window(3);
    let held = HostHolding::default();
    assert!(refreshed(&held, a, a + 0x4000).is_none());
    make(
        FinalKind::WriteCombined,
        a + 0x1000,
        a + 0x3000,
        a + 0x1000,
        "test",
    );
    let (plain, copied, asked) = refreshed(&held, a, a + 0x4000).expect("a final range");
    assert_eq!(plain, [(a, a + 0x1000), (a + 0x3000, a + 0x4000)]);
    assert_eq!(asked, [(a + 0x1000, a + 0x3000)]);
    assert_eq!(copied, 0x200);
    // Held now: nothing copied, the plain parts as before.
    let (plain, copied, asked) = refreshed(&held, a, a + 0x4000).unwrap();
    assert_eq!(plain, [(a, a + 0x1000), (a + 0x3000, a + 0x4000)]);
    assert_eq!((copied, asked.len()), (0, 0));
    // A new generation is copied again: a part first, then what is missing.
    make(
        FinalKind::WriteCombined,
        a + 0x1000,
        a + 0x3000,
        a + 0x1000,
        "test",
    );
    let (plain, _, asked) = refreshed(&held, a + 0x1800, a + 0x2000).unwrap();
    assert!(plain.is_empty());
    assert_eq!(asked, [(a + 0x1800, a + 0x2000)]);
    let (_, _, asked) = refreshed(&held, a + 0x1000, a + 0x3000).unwrap();
    assert_eq!(asked, [(a + 0x1000, a + 0x1800), (a + 0x2000, a + 0x3000)]);
    // Two ranges, one asked in part.
    make(
        FinalKind::StreamedChunk,
        a + 0x3000,
        a + 0x3800,
        a + 0x3000,
        "test",
    );
    let (plain, _, asked) = refreshed(&held, a + 0x2800, a + 0x3400).unwrap();
    assert!(plain.is_empty());
    assert_eq!(asked, [(a + 0x3000, a + 0x3400)]);
    end(a, a + 0x4000, EndReason::OurWrite);
    assert!(refreshed(&held, a, a + 0x4000).is_none());
}

#[test]
fn missing_parts() {
    let parts = [(10, 20), (30, 40)];
    assert_eq!(gaps(&parts, 0, 50), [(0, 10), (20, 30), (40, 50)]);
    assert_eq!(gaps(&parts, 12, 18), []);
    assert_eq!(gaps(&parts, 15, 35), [(20, 30)]);
    assert_eq!(gaps(&parts, 40, 45), [(40, 45)]);
    assert_eq!(gaps(&[], 5, 6), [(5, 6)]);
    let mut p = Vec::new();
    merge_piece(&mut p, 30, 40);
    merge_piece(&mut p, 10, 20);
    merge_piece(&mut p, 20, 25);
    merge_piece(&mut p, 50, 60);
    merge_piece(&mut p, 24, 52);
    assert_eq!(p, [(10, 60)]);
}
