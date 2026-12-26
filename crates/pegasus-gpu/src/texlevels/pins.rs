//! Tests of the texture-level counts through the functions other modules
//! call. Texture events' own tests may count here at the same time, so the
//! per-frame rates are checked against a large frame count, where a few
//! stray counts do not move them, and the named textures and lists are
//! ones no other test uses.

use std::cell::Cell;

use super::*;
use crate::streamed::heard::{heard, numbers, rates};

/// Submission numbers far above any a test finishes.
const SUBMISSION: u64 = 1 << 40;

#[test]
fn table_binds_stamp_the_last_two_submissions() {
    let list = 0x5EED_0000_0001_usize;
    let (h1, h2, h3) = (0xDEAD_0000_0001_u64, 0xDEAD_0000_0002, 0xDEAD_0000_0003);
    let n = SUBMISSION + 100;
    // Nothing bound yet: nothing in flight, and a submit with no binds stamps nothing.
    assert!(!in_flight(h1, u64::MAX));
    submitted(list, n);
    assert!(!in_flight(h1, u64::MAX));
    reset(0x5EED_0000_00FF);

    bind(list, h1);
    bind(list, h1);
    bind(list, h2);
    submitted(list, n);
    // In flight before `before` only, strictly.
    assert!(in_flight(h1, n + 1));
    assert!(in_flight(h2, n + 1));
    assert!(!in_flight(h1, n));
    assert!(!in_flight(h3, u64::MAX));
    // The same submission again changes nothing; newer ones push the oldest out.
    submitted(list, n);
    submitted(list, n + 1);
    assert!(in_flight(h1, n + 1));
    submitted(list, n + 2);
    assert!(
        !in_flight(h1, n + 1),
        "only the last two submissions are kept"
    );
    assert!(in_flight(h1, n + 2));
    // A reset list's binds are forgotten: its next submission stamps nothing.
    reset(list);
    submitted(list, n + 3);
    assert!(in_flight(h1, n + 2));
    // Bound again after the reset: stamped again.
    bind(list, h3);
    submitted(list, n + 4);
    assert!(in_flight(h3, n + 5));
    assert!(!in_flight(h3, n + 4));
    assert!(
        in_flight(h1, n + 2),
        "a slot not bound again keeps its stamps"
    );
}

#[allow(clippy::too_many_arguments)]
fn tex(
    addr: u64,
    size: u64,
    wide: u64,
    high: u32,
    slices: u32,
    levels: u32,
    dxgi: u32,
    in_registry: bool,
) -> TexKey {
    TexKey {
        addr,
        size,
        wide,
        high,
        layers: slices,
        levels,
        dxgi,
        in_registry,
    }
}

fn times(n: u32, mut run: impl FnMut()) {
    (0..n).for_each(|_| run());
}

/// The value at `at` is `want`, give or take what other tests may have added.
fn about(got: &[f64], at: usize, want: f64) {
    let v = got[at];
    assert!(
        v + 1e-9 >= want && v < want + 0.05,
        "value {at}: {v}, expected {want} ({got:?})"
    );
}

/// The numbers that follow the texture at `address` in `line`.
fn row(line: &str, address: u64, n: usize) -> Vec<String> {
    let words = numbers(line);
    let at = words
        .iter()
        .position(|w| *w == format!("{address:#x}"))
        .unwrap_or_else(|| panic!("{address:#x} in {line}"));
    words[at..at + n].to_vec()
}

#[test]
fn binds_and_makings_reach_the_frame_lines() {
    const FRAMES: f64 = 1000.0;
    let made = Cell::new(0u32);
    let made = &made;
    let count = |t: TexKey| {
        move || {
            made.set(made.get() + 1);
            t
        }
    };
    let t1 = tex(0x7C00_0000_1000, 0x4000, 256, 128, 1, 9, 77, true);
    let t2 = tex(0x7C00_0000_9000, 0x800, 64, 64, 6, 7, 28, false);
    let t3 = tex(0x7C00_0000_5000, 0x100, 16, 16, 1, 5, 71, true);

    // Binds that lack nothing name no texture.
    times(1000, || bound(FULL, false, count(t1), (0, 9), 0, 0));
    times(2000, || {
        bound(NOT_DRAINED, false, count(t1), (0, 9), 0, NEVER_READ)
    });
    times(6000, || bound(OBJ_FED, false, count(t2), (0, 7), 0, 0));
    // A kind past the last counts as "viewed finer than held".
    times(10, || bound(9, false, count(t1), (0, 9), 0, 0));
    assert_eq!(made.get(), 0);
    // Binds that lack bytes, or are clamped, name it.
    times(3000, || {
        bound(NEVER, false, count(t1), (0, 9), 0, NEVER_READ)
    });
    times(4000, || bound(MISSING, true, count(t1), (1, 9), 2, 4));
    times(500, || bound(OBJ_MISSING, false, count(t2), (0, 7), 0, 0));
    times(100, || bound(FULL, true, count(t2), (3, 7), 5, 0));
    times(200, || {
        bound(MISSING, false, count(t3), (0, 5), 0, NONE_THERE)
    });
    assert_eq!(made.get(), 3000 + 4000 + 500 + 100 + 200);

    // Makings at once and holds while exposed; only the first 16 made at
    // once and bound in flight are named.
    let named = Cell::new(0u32);
    let naming = || {
        named.set(named.get() + 1);
        String::from("test texture")
    };
    times(1000, || exposed(0, false, None, 0, false, naming));
    // (The name is asked for only when the warning is logged.)
    let warned = heard(|| {
        times(20, || exposed(3, false, Some(true), 0, true, naming));
    });
    assert_eq!(warned.len(), 16);
    assert_eq!(named.get(), 16);
    times(300, || exposed(3, false, Some(false), 0, false, naming));
    times(400, || {
        exposed(1, false, None, BEFORE_COPIED, false, naming)
    });
    times(100, || exposed(1, false, None, 7, true, naming));
    times(50, || exposed(1, false, None, BEFORE_OWN, false, naming));
    times(70, || exposed(9, false, None, 0, false, naming));
    times(600, || exposed(2, true, None, 0, true, naming));
    times(800, || exposed(2, true, Some(false), 0, false, naming));
    assert_eq!(named.get(), 16);

    let lines = heard(|| report(FRAMES));
    assert_eq!(lines.len(), 2, "{lines:?}");

    // Binds by kind: all there, not drained, never, missing, clamped, fed, fed missing.
    let r = rates(&lines[0]);
    for (at, want) in [1.1, 2.0, 3.0, 4.2, 4.11, 6.0, 0.5].into_iter().enumerate() {
        about(&r, at, want);
    }
    // By texture, most bound first; the last bind's levels, the first held,
    // the first there; then the lacking kinds and the clamped ones.
    assert_eq!(
        row(&lines[0], t1.addr, 12),
        [
            "0x7c0000001000",
            "0x4000",
            "256x128x1",
            "77",
            "9",
            "1",
            "8",
            "2",
            "4",
            "3.0",
            "4.0",
            "4.0"
        ]
    );
    assert_eq!(
        row(&lines[0], t2.addr, 11),
        [
            "0x7c0000009000",
            "0x800",
            "64x64x6",
            "28",
            "7",
            "3",
            "6",
            "5",
            "0",
            "0.5",
            "0.1"
        ]
    );
    // No level there: no number for it.
    assert_eq!(
        row(&lines[0], t3.addr, 9),
        [
            "0x7c0000005000",
            "0x100",
            "16x16x1",
            "71",
            "5",
            "0",
            "4",
            "0",
            "0.2"
        ]
    );
    let at = |a: u64| lines[0].find(&format!("{a:#x}")).unwrap();
    assert!(at(t1.addr) < at(t2.addr) && at(t2.addr) < at(t3.addr));

    // Made at once by class (and bound in flight), then of "another texture"
    // the slot's old view moved and of those still alive, of "nothing" by
    // whose record, the holds and of them the same view moved.
    let r = rates(&lines[1]);
    assert_eq!(r.len(), 24, "{}", lines[1]);
    let want = [
        1.0, 0.0, 0.55, 0.1, 0.0, 0.0, 0.32, 0.02, 0.0, 0.0, 0.07, 0.0, // classes
        0.32, 0.02, 0.02, 0.02, // moved, alive
        0.05, 0.0, 0.5, 0.1, // nothing: own record, copied record
        1.4, 0.6, // holds
        0.8, 0.0, // holds of the old view moved
    ];
    for (at, want) in want.into_iter().enumerate() {
        about(&r, at, want);
    }

    // The report took everything: a second one finds nothing of ours.
    let again = heard(|| report(FRAMES));
    assert!(!again[0].contains(&format!("{:#x}", t1.addr)));
}
