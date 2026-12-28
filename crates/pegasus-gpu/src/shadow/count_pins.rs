//! Pins taken from the module before its counters, card hand-off and race
//! notes were rewritten: what a copy gives back to each counter when it is
//! dropped, how changed card offsets are handed up and noted, and how races
//! are counted. The copies here hold a stand-in COM object whose reference
//! methods do nothing, so they can be dropped without a GPU.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::Ordering::Relaxed;

use windows::core::Interface;

use super::*;

#[repr(C)]
struct StubMethods {
    query: unsafe extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32,
    add: unsafe extern "system" fn(*mut c_void) -> u32,
    let_go: unsafe extern "system" fn(*mut c_void) -> u32,
}

#[repr(C)]
struct Stub {
    methods: &'static StubMethods,
}

unsafe extern "system" fn stub_query(_: *mut c_void, _: *const c_void, _: *mut *mut c_void) -> i32 {
    // E_NOINTERFACE; never asked in these tests.
    0x8000_4002_u32 as i32
}

unsafe extern "system" fn stub_count(_: *mut c_void) -> u32 {
    1
}

static STUB_METHODS: StubMethods = StubMethods {
    query: stub_query,
    add: stub_count,
    let_go: stub_count,
};
static STUB: Stub = Stub {
    methods: &STUB_METHODS,
};

/// A resource handle whose AddRef and Release do nothing.
fn stub() -> ID3D12Resource {
    // SAFETY: `STUB` is laid out as a COM object whose first three methods
    // are IUnknown's; only AddRef and Release are ever called on it.
    unsafe { ID3D12Resource::from_raw((&raw const STUB).cast_mut().cast()) }
}

/// A plain title buffer's copy over the stand-in, mapped nowhere.
fn plain(start: u64, len: u64) -> Shadow {
    Shadow::new(stub(), std::ptr::null_mut(), 0, start, len)
}

fn card_side(size: u64, dirty: Vec<(usize, usize)>, sent: Vec<(usize, usize, u64)>) -> Card {
    let cpu_side = OnceLock::new();
    let _ = cpu_side.set((stub(), 0));
    let has_dirty = !dirty.is_empty();
    let has_notes = !sent.is_empty();
    Card {
        cpu_side,
        before: Mutex::new(None),
        dirty: Mutex::new(dirty),
        noted: Mutex::new(sent),
        has_dirty: AtomicBool::new(has_dirty),
        has_notes: AtomicBool::new(has_notes),
        last_pruned_settled: AtomicU64::new(0),
        size,
    }
}

/// The counters a dropped copy gives back to, other than the live count
/// every test's copies move.
fn counters() -> [u64; 11] {
    let all = [
        &OWNED_LIVE[0],
        &OWNED_LIVE[1],
        &OWNED_LIVE[2],
        &TAKEN_LIVE[0],
        &TAKEN_LIVE[1],
        &UPLOADED_LIVE[0],
        &UPLOADED_LIVE[1],
        &SMALL[0],
        &MAPPED[0],
        &CARD_BYTES[0],
        &CARD_BYTES[1],
    ];
    all.map(|c| c.load(Relaxed))
}

/// Drops `copy` and returns how far each of [`counters`] went down; the
/// counters are put back afterwards.
fn given_back(copy: Shadow) -> [u64; 11] {
    let before = counters();
    std::mem::drop(copy);
    let after = counters();
    let fell: [u64; 11] = std::array::from_fn(|i| before[i].wrapping_sub(after[i]));
    let all = [
        &OWNED_LIVE[0],
        &OWNED_LIVE[1],
        &OWNED_LIVE[2],
        &TAKEN_LIVE[0],
        &TAKEN_LIVE[1],
        &UPLOADED_LIVE[0],
        &UPLOADED_LIVE[1],
        &SMALL[0],
        &MAPPED[0],
        &CARD_BYTES[0],
        &CARD_BYTES[1],
    ];
    for (c, by) in all.iter().zip(fell) {
        c.fetch_add(by, Relaxed);
    }
    fell
}

#[test]
fn dropped_copies_give_back_what_their_kind_counted() {
    let _one = super::pins::serial();
    const K: u64 = 1 << 16;

    // A pieces buffer was never counted: nothing moves, whatever else it is.
    let mut pieces = plain(0x10_0000, 3 * K);
    pieces.pieces_slots = true;
    pieces.gpu_only = true;
    pieces.bar_mapped = true;
    pieces.card = Some(card_side(4 * K, Vec::new(), Vec::new()));
    assert_eq!(given_back(pieces), [0; 11]);

    // A buffer object's copy, counted in whole lines, not with the GPU's.
    let mut object = plain(0x20_0000, K + 1);
    object.gpu_only = true;
    object.buffer_object = Some(crate::bufobj::BufferObject::track(
        0x20_0000,
        K as usize + 1,
        0,
        0,
        crate::bufobj::ObjectHeap::Coherent,
        false,
        false,
    ));
    assert_eq!(given_back(object), [0, 0, 0, 0, 0, 1, 2 * K, 0, 0, 0, 0]);

    // The fed heap is in no kind counter.
    let mut fed = plain(0x30_0000, 5 * K);
    fed.gpu_only = true;
    fed.heap_fed = true;
    assert_eq!(given_back(fed), [0; 11]);

    // Memory the GPU owns, a window.
    let mut owned_window = plain(0x40_0000, 2 * K + 7);
    owned_window.gpu_only = true;
    owned_window.window = true;
    assert_eq!(
        given_back(owned_window),
        [1, 3 * K, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    );

    // Memory the GPU owns, a taken buffer of the write-combined heap.
    let mut taken = plain(0x50_0000, K);
    taken.gpu_only = true;
    taken.wc_taken = true;
    assert_eq!(given_back(taken), [1, K, 0, 1, K, 0, 0, 0, 0, 0, 0]);

    // A small title buffer's copy in the PC's memory.
    assert_eq!(
        given_back(plain(0x60_0000, 0x8000)),
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
    );

    // One whose lines reach a MiB is not small.
    assert_eq!(given_back(plain(0x70_0000, 0xf_0001)), [0; 11]);

    // A window in the PC's memory is not a small copy either.
    let mut window = plain(0x80_0000, 0x8000);
    window.window = true;
    assert_eq!(given_back(window), [0; 11]);

    // A mapped window gives back its title bytes to the mapped total.
    let mut mapped = plain(0x90_0000, 0x1_2345);
    mapped.window = true;
    mapped.bar_mapped = true;
    assert_eq!(given_back(mapped), [0, 0, 0, 0, 0, 0, 0, 0, 0x1_2345, 0, 0]);

    // A mapped copy that is no window is not small (mapped), but gives back.
    let mut mapped_buffer = plain(0xa0_0000, 0x100);
    mapped_buffer.bar_mapped = true;
    assert_eq!(
        given_back(mapped_buffer),
        [0, 0, 0, 0, 0, 0, 0, 0, 0x100, 0, 0]
    );

    // A copy in the card's memory: its side, and its twin once made.
    let mut carded = plain(0xb0_0000, 0x10_0000);
    carded.card = Some(card_side(0x10_0000, Vec::new(), Vec::new()));
    assert_eq!(
        given_back(carded),
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0x10_0000, 0]
    );
    let mut twinned = plain(0xc0_0000, 0x4000);
    let side = card_side(0x2_0000, Vec::new(), Vec::new());
    *side.before.lock().unwrap() = Some(stub());
    twinned.card = Some(side);
    let twin = card_hash_bytes(0x2_0000);
    assert_eq!(
        given_back(twinned),
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0x2_0000, twin]
    );
}

#[test]
fn changed_card_offsets_are_handed_up_and_noted_by_send() {
    let _one = super::pins::serial();
    let others = std::mem::take(&mut *CARDED.lock().unwrap());

    let mut first = plain(0x100_0000, 0x10_0000);
    first.card = Some(card_side(
        0x10_0000,
        vec![(0x30, 0x40), (0x10, 0x20), (0x20, 0x28)],
        vec![(1, 2, 3), (5, 6, 7)],
    ));
    let first = Arc::new(first);
    let mut later = plain(0x200_0000, 0x10_0000);
    later.card = Some(card_side(
        0x10_0000,
        Vec::new(),
        vec![(8, 9, 4), (10, 11, 6)],
    ));
    let later = Arc::new(later);
    let bare = Arc::new(plain(0x300_0000, 0x100));
    let gone = {
        let mut window = plain(0x400_0000, 0x100);
        window.window = true;
        Arc::downgrade(&Arc::new(window))
    };
    CARDED.lock().unwrap().extend([
        Arc::downgrade(&first),
        Arc::downgrade(&later),
        Arc::downgrade(&bare),
        gone,
    ]);

    let stats = card_stats();
    assert_eq!(stats[7], 3);
    assert_eq!(stats[8], CARD_BYTES[0].load(Relaxed));
    assert_eq!(stats[9], CARD_BYTES[1].load(Relaxed));

    relay_fetched(5);
    let up = card_dirty(11);
    assert_eq!(up.len(), 1);
    assert!(Arc::ptr_eq(&up[0].0, &first));
    assert_eq!(up[0].1, vec![(0x10, 0x28), (0x30, 0x40)]);
    let first_card = first.card.as_ref().unwrap();
    assert!(first_card.dirty.lock().unwrap().is_empty());
    assert_eq!(
        *first_card.noted.lock().unwrap(),
        vec![
            (5, 6, 7),
            (0x30, 0x40, 11),
            (0x10, 0x20, 11),
            (0x20, 0x28, 11)
        ]
    );
    assert_eq!(
        *later.card.as_ref().unwrap().noted.lock().unwrap(),
        vec![(10, 11, 6)]
    );
    assert_eq!(CARDED.lock().unwrap().len(), 3);

    // A later send with nothing new only forgets what every fetch follows.
    relay_fetched(7);
    assert!(card_dirty(12).is_empty());
    assert_eq!(
        *first_card.noted.lock().unwrap(),
        vec![(0x30, 0x40, 11), (0x10, 0x20, 11), (0x20, 0x28, 11)]
    );
    assert!(
        later
            .card
            .as_ref()
            .unwrap()
            .noted
            .lock()
            .unwrap()
            .is_empty()
    );

    *CARDED.lock().unwrap() = others;
    // The card copies keep their booked bytes out of the counters: never dropped.
    std::mem::forget((first, later));
    given_back(Arc::into_inner(bare).unwrap());
}

#[test]
fn card_atomic_fast_skip_avoids_locks_when_clean_and_prunes_on_settled_advance() {
    let mut copy = plain(0x7000_0000, 1 << 20);
    copy.card = Some(card_side(1 << 20, Vec::new(), Vec::new()));
    let card = copy.card.as_ref().unwrap();

    // Clean with no notes: holding `dirty` lock on the same thread proves `hand_up`
    // fast-skips strictly via atomics without trying to acquire `card.dirty`.
    {
        let _locked_dirty = card.dirty.lock().unwrap();
        assert!(card.hand_up(10, 0).is_empty());
        assert!(card.hand_up(10, 5).is_empty());
    }

    // Dirtying sets `has_dirty` and hands up ranges + notes them under send 11.
    copy.card_changed(0x40, 0x80);
    assert!(card.has_dirty.load(Ordering::Acquire));
    let up = card.hand_up(11, 5);
    assert_eq!(up, vec![(0x40, 0x80)]);
    assert!(!card.has_dirty.load(Ordering::Acquire));
    assert!(card.has_notes.load(Ordering::Acquire));

    // Notes exist, but `settled` has not advanced past `last_pruned_settled` (5): fast-skips!
    {
        let _locked_dirty = card.dirty.lock().unwrap();
        assert!(card.hand_up(12, 5).is_empty());
    }

    // Advance `settled` to 11: triggers prune and clears `has_notes`.
    assert!(card.hand_up(13, 11).is_empty());
    assert!(card.noted.lock().unwrap().is_empty());
    assert!(!card.has_notes.load(Ordering::Acquire));

    // Advance `settled` again while `has_notes == false`: still fast-skips!
    {
        let _locked_dirty = card.dirty.lock().unwrap();
        assert!(card.hand_up(14, 12).is_empty());
    }

    std::mem::forget(copy);
}

/// A subscriber that takes every event and keeps none, so that the
/// arguments of a warning are built.
struct Listening;

impl tracing::Subscriber for Listening {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

#[test]
fn races_are_counted_and_said_the_first_eight_times() {
    let _one = super::pins::serial();
    tracing::subscriber::with_default(Listening, || {
        let said = Cell::new(0);
        let before = RACE[3].load(Relaxed);
        for _ in 0..11 {
            race(3, || {
                said.set(said.get() + 1);
                String::from("pinned")
            });
        }
        assert_eq!(RACE[3].load(Relaxed) - before, 11);
        assert_eq!(said.get(), 8);

        // Kind 6 is only a scale: counted, never said.
        let scale = RACE[6].load(Relaxed);
        race(6, || unreachable!("kind 6 is never said"));
        assert_eq!(RACE[6].load(Relaxed) - scale, 1);
    });
}

#[test]
fn card_copies_need_the_size_range_and_room_under_the_cap() {
    let _one = super::pins::serial();
    // Out of range, nothing is asked of the host and nothing is booked.
    let booked = CARD_BYTES[0].load(Relaxed);
    assert!(card_for(0).is_none());
    assert!(card_for((1 << 20) - 1).is_none());
    assert!(card_for(1 << 30).is_none());
    assert!(card_for(u64::MAX).is_none());
    assert_eq!(CARD_BYTES[0].load(Relaxed), booked);

    // At the cap, a booking that would pass it is undone (with or without a
    // host in the test process).
    CARD_BYTES[0].store(CARD_MOST, Relaxed);
    assert!(card_for(1 << 20).is_none());
    assert_eq!(CARD_BYTES[0].load(Relaxed), CARD_MOST);
    CARD_BYTES[0].store(booked, Relaxed);

    // Mapped windows: at the cap nothing stays booked or made; a refusal
    // for room is counted once when there is a host to ask.
    let mapped = MAPPED.each_ref().map(|c| c.load(Relaxed));
    MAPPED[0].store(WINDOW_MAPPED_MOST, Relaxed);
    assert!(window_mapped_for(1 << 22).is_none());
    assert_eq!(MAPPED[0].load(Relaxed), WINDOW_MAPPED_MOST);
    assert_eq!(MAPPED[1].load(Relaxed), mapped[1]);
    assert!(MAPPED[2].load(Relaxed) - mapped[2] <= 1);
    MAPPED[0].store(mapped[0], Relaxed);
}

#[test]
fn a_compare_without_a_snapshot_is_a_race_and_finds_nothing() {
    let _one = super::pins::serial();
    let mut copy = plain(0x500_0000, 0x1000);
    copy.bar_mapped = true;
    let work = vec![
        (Arc::new(copy), 0x500_0100, 0x500_0300),
        (Arc::new(plain(0x600_0000, 0x1000)), 0x600_0200, 0x600_0200),
    ];
    let races = RACE[4].load(Relaxed);
    let read = MAPPED_READ[1].load(Relaxed);
    let found = find_all(&work);
    assert_eq!(found, vec![Vec::<(usize, usize)>::new(), Vec::new()]);
    assert_eq!(RACE[4].load(Relaxed) - races, 1);
    assert_eq!(MAPPED_READ[1].load(Relaxed) - read, 0x200);
    for (copy, ..) in work {
        given_back(Arc::into_inner(copy).unwrap());
    }
}

#[test]
fn windows_held_or_owned_or_lately_asked_are_kept() {
    let _one = super::pins::serial();
    let keys = [
        (0x7ff0_0000_0000, 1),
        (0x7ff0_0000_0000, 2),
        (0x7ff0_0000_0000, 3),
    ];
    let mut owned = plain(0x7ff0_0000_0000, 0x1000);
    owned.gpu_only = true;
    owned.window = true;
    let mut fresh = plain(0x7ff0_0001_0000, 0x1000);
    fresh.window = true;
    let mut held = plain(0x7ff0_0002_0000, 0x1000);
    held.window = true;
    let held = Arc::new(held);
    let other_holder = Arc::clone(&held);
    let copies = [Arc::new(owned), Arc::new(fresh), held];
    LOOSE.lock().unwrap().extend(keys.into_iter().zip(copies));
    let_go_idle();
    let mut loose = LOOSE.lock().unwrap();
    let back: Vec<Arc<Shadow>> = keys.iter().filter_map(|k| loose.remove(k)).collect();
    drop(loose);
    assert_eq!(back.len(), 3);
    drop(other_holder);
    let mut back = back.into_iter();
    let owned = Arc::into_inner(back.next().unwrap()).unwrap();
    // Never counted with the GPU's copies here: kept out of the counters.
    std::mem::forget(owned);
    for copy in back {
        given_back(Arc::into_inner(copy).unwrap());
    }
}
