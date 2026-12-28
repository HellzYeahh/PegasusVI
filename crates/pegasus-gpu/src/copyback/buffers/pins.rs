//! Pins for the texture readback buffers' bookkeeping that runs without a
//! card: refusals, lookups of unknown blocks, and the per-case counts.

use super::*;

static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn hold() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

fn asked(case: ReadbackCase) -> u64 {
    TALLY.get(ASKS + case as usize)
}

fn refused() -> u64 {
    TALLY.get(REFUSALS)
}

/// An object whose first word is not the layer's resource table.
fn not_ours() -> Box<[usize; 8]> {
    Box::new([0; 8])
}

#[test]
fn a_texture_that_is_not_ours_is_refused_and_counted() {
    let _g = hold();
    let fake = not_ours();
    for (resource, case) in [
        (0usize, ReadbackCase::RegionMap),
        (0, ReadbackCase::QueryTarget),
        (fake.as_ptr() as usize, ReadbackCase::WaterTarget),
        (fake.as_ptr() as usize, ReadbackCase::ReadMap),
    ] {
        let (a, r) = (asked(case), refused());
        assert_eq!(
            texture_buffer(resource, case),
            Err("the texture's resource object is not one of the layer's")
        );
        assert_eq!(asked(case), a + 1);
        assert_eq!(refused(), r + 1);
    }
}

#[test]
fn case_numbers_are_stable() {
    assert_eq!(ReadbackCase::RegionMap as usize, 0);
    assert_eq!(ReadbackCase::QueryTarget as usize, 1);
    assert_eq!(ReadbackCase::WaterTarget as usize, 2);
    assert_eq!(ReadbackCase::Item as usize, 3);
    assert_eq!(ReadbackCase::ReadMap as usize, 4);
    assert_eq!(CASE_COUNT, 5);
}

#[test]
fn unknown_textures_and_blocks_are_not_ours() {
    let _g = hold();
    let fake = not_ours();
    assert!(!card_written(0));
    assert!(!card_written(fake.as_ptr() as usize));
    // Addresses that no block was made at.
    assert!(!item_free(0x7654_3210));
    assert!(!item_copy(0, 0x7654_3210));
    assert!(!item_free(0));
    // Forgetting a texture with no buffer changes nothing.
    forget(0x7654_3210);
    forget(fake.as_ptr() as usize);
    assert!(!books().by_texture.contains_key(&0x7654_3210));
}

#[test]
fn nothing_to_copy_when_no_texture_has_a_buffer() {
    let _g = hold();
    if books().by_texture.is_empty() && books().owed.is_empty() {
        assert!(written(&[]).is_empty());
    }
}

#[test]
fn not_recorded_with_nothing_counts_nothing() {
    let _g = hold();
    let before = TALLY.get(COPIES_UNRECORDED);
    not_recorded(&[]);
    sent(&[], 3);
    assert_eq!(TALLY.get(COPIES_UNRECORDED), before);
}

// ----- With the card (hand-made buffers under keys no texture has) -----

/// A texture's buffer of `bytes` made by hand and filed under `key`.
fn file_kept(key: usize, case: ReadbackCase, bytes: u64) -> Arc<Mirror> {
    let opened = Shelf::open(bytes).expect("a readback buffer");
    let mirror = Arc::new(Mirror {
        reader: case,
        shelf: opened,
        layout: D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(),
        flying: Mutex::default(),
        ran_after: AtomicU64::new(0),
        #[cfg(feature = "diagnostics")]
        judged_in: AtomicU64::new(0),
    });
    let mut book = books_mut();
    book.by_texture.insert(key, mirror.clone());
    #[cfg(feature = "diagnostics")]
    book.by_address.insert(mirror.shelf.cpu, mirror.clone());
    MIRROR_COUNT.store(book.by_texture.len(), Release);
    mirror
}

fn address_of(k: &Mirror) -> usize {
    k.shelf.cpu
}

fn note_in_air(k: &Mirror, frame: u64) {
    k.flying.lock().unwrap().push_back(frame);
}

fn in_air(k: &Mirror) -> Vec<u64> {
    k.flying.lock().unwrap().iter().copied().collect()
}

fn last_ran(k: &Mirror) -> u64 {
    k.ran_after.load(Relaxed)
}

fn is_filed(key: usize) -> bool {
    books().by_texture.contains_key(&key)
}

/// An item's pad made by hand: its address.
fn file_item(bytes: u64) -> usize {
    let opened = Shelf::open(bytes).expect("a readback buffer");
    let at = opened.cpu;
    let item = ItemShelf {
        shelf: opened,
        source_texture: 0,
        subresource: 0,
        layout: D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(),
        row_count: 1,
    };
    let mut book = books_mut();
    book.items.insert(at, item);
    ITEM_COUNT.store(book.items.len(), Release);
    at
}

fn count(slot: usize) -> u64 {
    TALLY.get(slot)
}

#[test]
fn atomic_fast_exits_skip_books_lock_when_empty() {
    let _g = hold();
    assert_eq!(MIRROR_COUNT.load(Acquire), 0);
    assert_eq!(ITEM_COUNT.load(Acquire), 0);
    // Holding the write lock on this thread proves each empty fast-exit returns
    // strictly via the atomic load without ever attempting to lock `BOOKS`.
    let _write_lock = books_mut();
    forget(0x1234_5678);
    assert!(written(&[]).is_empty());
    assert!(!item_copy(0, 0x1234_5678));
    assert!(!item_free(0x1234_5678));
    let fake = not_ours();
    assert_eq!(
        texture_buffer(fake.as_ptr() as usize, ReadbackCase::ReadMap),
        Err("the texture's resource object is not one of the layer's")
    );
}

#[test]
#[ignore = "requires a hardware D3D12 adapter"]
fn a_buffer_is_zeroed_found_again_counted_as_run_and_released_with_its_texture() {
    let _g = hold();
    crate::host::host().expect("D3D12 host");
    const KEY: usize = 0x5eed_0000;
    let (made, made_bytes) = (count(SHELVES_MADE), count(SHELF_BYTES));
    let k = file_kept(KEY, ReadbackCase::QueryTarget, 1000);
    assert_eq!(count(SHELVES_MADE), made + 1);
    assert_eq!(count(SHELF_BYTES), made_bytes + 1000);
    let at = address_of(&k);
    // SAFETY: the buffer is mapped for its life and has 1000 bytes.
    assert!(
        unsafe { std::slice::from_raw_parts(at as *const u8, 1000) }
            .iter()
            .all(|&b| b == 0)
    );

    // Asked again: the same address, no new buffer.
    let (asked_before, again, refused_before) = (
        asked(ReadbackCase::WaterTarget),
        count(ASKED_AGAIN),
        refused(),
    );
    assert_eq!(texture_buffer(KEY, ReadbackCase::WaterTarget), Ok(at));
    assert_eq!(asked(ReadbackCase::WaterTarget), asked_before + 1);
    assert_eq!(count(ASKED_AGAIN), again + 1);
    assert_eq!(refused(), refused_before);
    assert_eq!(count(SHELVES_MADE), made + 1);

    // Copies in the air land oldest first.
    note_in_air(&k, 3);
    note_in_air(&k, 4);
    let (ran_before, latency) = (count(COPIES_RAN), count(RUN_WAIT_FRAMES));
    ran(&k, 3);
    assert_eq!(in_air(&k), [4]);
    assert_eq!(last_ran(&k), 4);
    ran(&k, 4);
    assert!(in_air(&k).is_empty());
    assert_eq!(last_ran(&k), 5);
    assert_eq!(count(COPIES_RAN), ran_before + 2);
    let this_frame = crate::frame::frame_index();
    assert_eq!(
        count(RUN_WAIT_FRAMES),
        latency + this_frame.saturating_sub(3) + this_frame.saturating_sub(4)
    );
    assert!(count(RUN_WAIT_MOST) >= this_frame.saturating_sub(3));

    // Released with its texture, once.
    let (released_n, released_bytes) = (count(SHELVES_RETIRED), count(SHELF_BYTES_RETIRED));
    forget(KEY);
    assert!(!is_filed(KEY));
    assert_eq!(count(SHELVES_RETIRED), released_n + 1);
    assert_eq!(count(SHELF_BYTES_RETIRED), released_bytes + 1000);
    forget(KEY);
    assert_eq!(count(SHELVES_RETIRED), released_n + 1);
}

#[test]
#[ignore = "requires a hardware D3D12 adapter"]
fn an_item_block_is_freed_once() {
    let _g = hold();
    crate::host::host().expect("D3D12 host");
    let at = file_item(512);
    let (freed, released_n, released_bytes) = (
        count(ITEM_SHELVES_FREED),
        count(SHELVES_RETIRED),
        count(SHELF_BYTES_RETIRED),
    );
    assert!(item_free(at));
    assert_eq!(count(ITEM_SHELVES_FREED), freed + 1);
    assert_eq!(count(SHELVES_RETIRED), released_n + 1);
    assert_eq!(count(SHELF_BYTES_RETIRED), released_bytes + 512);
    assert!(!item_free(at));
    assert_eq!(count(ITEM_SHELVES_FREED), freed + 1);
}

#[test]
#[ignore = "requires a hardware D3D12 adapter"]
fn a_zero_sized_buffer_is_one_byte_on_the_card_and_zero_in_the_books() {
    let _g = hold();
    crate::host::host().expect("D3D12 host");
    let made_bytes = count(SHELF_BYTES);
    let empty = Shelf::open(0).expect("a readback buffer");
    assert_eq!(count(SHELF_BYTES), made_bytes);
    // SAFETY: plain query of a live buffer.
    assert_eq!(unsafe { empty.gpu.GetDesc() }.Width, 1);
    empty.retire();
}
