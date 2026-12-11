//! Tests of the declared-writes index a submission keeps per copy, of a
//! flight's lazily built summary ([`LazyTouch`]), and of the card order's
//! step lookup.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::{FastMap, LazyTouch, PreludeTally, QueueReach, clone_step_shadow, push_declared_range};

/// Declared writes as (copy key, its ranges in first-seen order).
type ByCopy = Vec<(usize, Vec<(usize, usize)>)>;

/// The plain way to add `span` to `copy`'s declared ranges: look the copy
/// up by walking the list, add the range unless it is there.
fn add_by_search(list: &mut ByCopy, copy: usize, span: (usize, usize)) {
    let Some(entry) = list.iter_mut().find(|entry| entry.0 == copy) else {
        list.push((copy, vec![span]));
        return;
    };
    if !entry.1.contains(&span) {
        entry.1.push(span);
    }
}

/// Feeds `writes` both to `push_declared_range` (with its key index) and
/// to the plain way; the two lists that result.
fn both_ways(writes: impl IntoIterator<Item = (usize, (usize, usize))>) -> (ByCopy, ByCopy) {
    let mut indexed = ByCopy::new();
    let mut index: FastMap<usize, usize> = FastMap::default();
    let mut plain = ByCopy::new();
    for (copy, span) in writes {
        push_declared_range(&mut indexed, &mut index, copy, || copy, span);
        add_by_search(&mut plain, copy, span);
    }
    (indexed, plain)
}

#[test]
fn the_declared_writes_index_agrees_with_a_plain_search() {
    let listed = [
        (0x100, (0, 64)),
        (0x200, (128, 256)),
        (0x100, (0, 64)),
        (0x100, (0, 128)),
        (0x300, (64, 96)),
        (0x200, (128, 256)),
        (0x200, (512, 640)),
        (0x100, (256, 512)),
    ];
    let (indexed, plain) = both_ways(listed);
    assert_eq!(indexed, plain);

    // A fixed pseudo-random run: copies interleaved, ranges often repeated.
    let mut state: u64 = 0x5EED_CAFE_BABE_1234;
    let mut draw = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as usize
    };
    let mut drawn = Vec::with_capacity(300);
    while drawn.len() < 300 {
        let copy = 0x1000 + 8 * (draw() % 17);
        let start = 64 * (draw() % 12);
        let bytes = 64 * (1 + draw() % 4);
        drawn.push((copy, (start, start + bytes)));
    }
    let (indexed, plain) = both_ways(drawn);
    assert_eq!(indexed, plain);
}

#[test]
fn a_later_summary_is_built_on_first_use_and_kept() {
    let notes = PreludeTally {
        moves: vec![11, 22],
        read: vec![33, 44],
    };
    let lazy = LazyTouch::later(notes, 42);
    let LazyTouch::Later { cell, .. } = &lazy else {
        panic!("a summary made later starts unbuilt");
    };
    let unbuilt = cell.get().is_none();
    assert!(unbuilt);

    let builds = AtomicUsize::new(0);
    let built = lazy.get_or_build(|seen, start| {
        builds.fetch_add(1, Relaxed);
        QueueReach::of(&[], None, seen, start)
    });
    assert_eq!(builds.load(Relaxed), 1);
    assert_eq!(built.from, 42);
    for moved in [11, 22] {
        let usage = built.textures.get(&moved);
        assert!(usage.is_some_and(|texture| texture.bracket && !texture.write));
    }
    for filled in [33, 44] {
        assert!(built.copies.get(&filled).is_some_and(|copy| copy.filled));
    }

    let again = lazy.get_or_build(|_, _| panic!("the summary is built once"));
    assert_eq!(builds.load(Relaxed), 1);
    assert!(std::ptr::eq(built, again));
}

#[test]
fn a_built_summary_is_returned_as_it_is() {
    let ready = LazyTouch::Built(Box::new(QueueReach {
        from: 99,
        ..QueueReach::default()
    }));
    let summary = ready.get_or_build(|_, _| panic!("a built summary is not built again"));
    assert_eq!(summary.from, 99);
}

#[test]
fn no_step_copy_is_found_past_the_end() {
    let nothing = clone_step_shadow(&[], 0, 0);
    assert!(nothing.is_none());
}
