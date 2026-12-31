//! Behaviour of one copy's own book-keeping and merges, run on copies whose
//! buffer is never touched: "title memory" is a vector of this process, and
//! the copy's mapping another. No GPU is needed for any of it.

use std::mem::ManuallyDrop;

use super::*;

/// A copy of `len` bytes of title memory at `start`, mapped at `data`. Its
/// buffer is a placeholder no test touches, so it is never dropped.
fn fake(start: usize, bytes: usize, data: *mut u8) -> ManuallyDrop<Shadow> {
    // SAFETY: the placeholder is never called through and never released
    // (the copy is never dropped).
    let buffer: ID3D12Resource =
        unsafe { std::mem::transmute(std::ptr::NonNull::<std::ffi::c_void>::dangling()) };
    ManuallyDrop::new(Shadow::new(
        buffer,
        data,
        0x7_0000_0000,
        start as u64,
        bytes as u64,
    ))
}

/// A fake card side for a copy in the card's memory.
fn fake_card(size: u64) -> Card {
    // SAFETY: as in `fake`.
    let staging: ID3D12Resource =
        unsafe { std::mem::transmute(std::ptr::NonNull::<std::ffi::c_void>::dangling()) };
    let cpu_side = OnceLock::new();
    let _ = cpu_side.set((staging, 0));
    Card {
        cpu_side,
        before: Mutex::new(None),
        dirty: Mutex::new(Vec::new()),
        noted: Mutex::new(Vec::new()),
        has_dirty: AtomicBool::new(false),
        has_notes: AtomicBool::new(false),
        last_pruned_settled: AtomicU64::new(0),
        size,
    }
}

/// Title memory of `pages` 64 KiB pages and a bit, filled with a pattern:
/// the vector and the first page-aligned address in it.
fn title(pages: usize) -> (Vec<u8>, usize) {
    let mut bytes: Vec<u8> = (0..(pages + 1) * PAGE)
        .map(|i| (i % 251) as u8 + 1)
        .collect();
    let aligned = (bytes.as_mut_ptr() as usize).next_multiple_of(PAGE);
    (bytes, aligned)
}

fn read_at(address: usize, n: usize) -> Vec<u8> {
    // SAFETY: test memory of ours, alive.
    unsafe { std::slice::from_raw_parts(address as *const u8, n) }.to_vec()
}

#[test]
fn offsets_and_room_are_cut_to_the_copy() {
    let mut data = vec![0u8; 0x3000];
    let mut copy = fake(0x10_0000, 0x3000, data.as_mut_ptr());
    assert_eq!(copy.inside(0x10_0100, 0x100), (0x100, 0x200));
    assert_eq!(copy.inside(0x0f_ff00, 0x200), (0, 0x100));
    assert_eq!(copy.inside(0x10_2f00, 0x400), (0x2f00, 0x3000));
    assert_eq!(copy.inside(0x10_4000, 0x10), (0x3000, 0x3000));
    assert_eq!(copy.inside(0x0f_0000, 0x10), (0, 0));
    assert_eq!(copy.gpu(0x10_0040), 0x7_0000_0040);
    assert_eq!(copy.span(), (0x10_0000, 0x3000));
    assert_eq!(copy.offset(0x10_0123), 0x123);
    assert_eq!(copy.offset_in(0x10_2fff), Some(0x2fff));
    assert_eq!(copy.offset_in(0x10_3000), None);
    assert_eq!(copy.offset_in(0x0f_ffff), None);
    assert_eq!(copy.left(0x10_2000), 0x1000);
    assert_eq!(copy.left(0x10_4000), 0);
    assert_eq!(copy.room(0x10_2000), 0x1000);
    copy.gpu_only = true;
    assert_eq!(copy.room(0x10_2000), 0xe000);
    assert!(copy.only_held());
    assert!(!copy.unwatched());
}

#[test]
fn a_frame_claims_the_whole_refresh_once() {
    let mut data = vec![0u8; 16];
    let copy = fake(0x20_0000, 16, data.as_mut_ptr());
    assert!(copy.claim_whole_refresh(5));
    assert!(!copy.claim_whole_refresh(5));
    assert!(!copy.claim_whole_refresh(4));
    assert!(copy.claim_whole_refresh(6));
    assert!(copy.claim_whole_refresh(0x7fff_ffff));
}

#[test]
fn stale_pages_are_copied_and_whole_ones_noted() {
    let (keep, base) = title(5);
    let start = base + 0x100;
    let len = 3 * PAGE;
    let mut data = vec![0u8; len];
    let copy = fake(start, len, data.as_mut_ptr());
    let first = base / PAGE;
    assert_eq!(copy.copied.lock().unwrap().len(), 4);

    // Never copied: all of it is taken; only page 1 lies whole in the range.
    let got = copy.take_stale(
        &[(start + 0x200, start + 2 * PAGE)],
        (start + 0x200, start + 2 * PAGE),
        7,
        &[],
    );
    assert_eq!(got, 2 * PAGE - 0x200);
    assert_eq!(*copy.copied.lock().unwrap(), vec![0, 7, 0, 0]);
    assert!(data[..0x200].iter().all(|&b| b == 0));
    assert_eq!(
        &data[0x200..2 * PAGE],
        &read_at(start + 0x200, 2 * PAGE - 0x200)[..]
    );
    assert!(data[2 * PAGE..].iter().all(|&b| b == 0));

    // Copied at 5; page 1 written at 9: that page alone.
    data.fill(0);
    *copy.copied.lock().unwrap() = vec![5; 4];
    let got = copy.take_stale(
        &[(start, start + len)],
        (start, start + len),
        10,
        &[(first + 1, 9)],
    );
    assert_eq!(got, PAGE);
    assert_eq!(*copy.copied.lock().unwrap(), vec![5, 10, 5, 5]);
    let page1 = PAGE - 0x100;
    assert!(data[..page1].iter().all(|&b| b == 0));
    assert_eq!(
        &data[page1..page1 + PAGE],
        &read_at(start + page1, PAGE)[..]
    );
    assert!(data[page1 + PAGE..].iter().all(|&b| b == 0));

    // A write no later than the copy: nothing.
    data.fill(0);
    let got = copy.take_stale(
        &[(start, start + len)],
        (start, start + len),
        11,
        &[(first + 1, 10), (first + 2, 3)],
    );
    assert_eq!(got, 0);
    assert_eq!(*copy.copied.lock().unwrap(), vec![5, 10, 5, 5]);
    assert!(data.iter().all(|&b| b == 0));

    // The last page is partly past the copy's end: noted when the range
    // reaches the copy's end.
    *copy.copied.lock().unwrap() = vec![5, 5, 5, 0];
    let got = copy.take_stale(
        &[(start + 3 * PAGE - 0x200, start + len)],
        (start + 3 * PAGE - 0x200, start + len),
        12,
        &[],
    );
    assert_eq!(got, 0x100);
    assert_eq!(*copy.copied.lock().unwrap(), vec![5, 5, 5, 12]);
    drop(keep);
}

#[test]
fn pieces_of_one_asking_copy_their_stale_pages_only() {
    let (keep, base) = title(5);
    let start = base + 0x100;
    let len = 3 * PAGE;
    let mut data = vec![0u8; len];
    let copy = fake(start, len, data.as_mut_ptr());
    let first = base / PAGE;
    *copy.copied.lock().unwrap() = vec![0, 5, 5, 5];
    let pieces = [
        (start + 0x10, start + 0x20),
        (start + 0x40, start + PAGE + 0x40),
        (start + 2 * PAGE, start + 2 * PAGE + 0x10),
        (start + 3 * PAGE - 0x80, start + 3 * PAGE - 0x10),
    ];
    let span = (start, start + len);
    let got = copy.take_stale(&pieces, span, 20, &[(first + 1, 6), (first + 3, 9)]);
    assert_eq!(got, 0x10 + PAGE + 0x70);
    assert_eq!(*copy.copied.lock().unwrap(), vec![20, 20, 5, 20]);
    let mut want = vec![0u8; len];
    for &(a, b) in &[pieces[0], pieces[1], pieces[3]] {
        want[a - start..b - start].copy_from_slice(&read_at(a, b - a));
    }
    assert_eq!(data, want);

    // A span narrower than the page: copied, not noted.
    data.fill(0);
    *copy.copied.lock().unwrap() = vec![0; 4];
    let narrow = [(start + 0x10, start + 0x20)];
    let got = copy.take_stale(&narrow, narrow[0], 21, &[]);
    assert_eq!(got, 0x10);
    assert_eq!(*copy.copied.lock().unwrap(), vec![0; 4]);
    assert_eq!(&data[0x10..0x20], &read_at(start + 0x10, 0x10)[..]);
    drop(keep);
}

#[test]
fn declared_ranges_snapshot_each_byte_once() {
    let _one = super::pins::serial();
    let start = 0x40_0000usize;
    let mut data = vec![0u8; 0x4000];
    let at = data.as_mut_ptr() as usize;
    let copy = fake(start, 0x4000, data.as_mut_ptr());
    let _drain = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    preparing(1);
    copy.writing(start + 0x100, 0x200);
    copy.writing(start + 0x200, 0x200);
    copy.closing(start + 0x1000, 0x100);
    copy.writing(start + 0x1080, 0x100);
    copy.writing(start + 0x1000, 0x100);
    copy.writing(start + 0x1000, 0x100);
    // Reaching past the copy's end: cut to it.
    copy.writing(start + 0x3f00, 0x400);
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    let snapshot = copy
        .before
        .lock()
        .unwrap()
        .as_ref()
        .map(|b| b.as_ptr() as usize)
        .unwrap();
    let parts: Vec<(usize, usize, usize)> = snaps
        .iter()
        .map(|&(from, to, n)| (from - at, to - snapshot, n))
        .collect();
    assert_eq!(
        parts,
        vec![
            (0x100, 0x100, 0x200),
            (0x300, 0x300, 0x100),
            (0x1080, 0x1080, 0x100),
            (0x1000, 0x1000, 0x80),
            (0x3f00, 0x3f00, 0x100)
        ]
    );
    assert!(copy.writes_pending());
    assert_eq!(copy.stale_why(start + 0x2000, 0x100), None);

    // A second submission declares one of them: it stays until both are done.
    preparing(2);
    copy.writing(start + 0x100, 0x200);
    assert!(SNAPS.lock().unwrap().is_empty());
    let all = [
        (start + 0x100, start + 0x300),
        (start + 0x200, start + 0x400),
        (start + 0x1000, start + 0x1100),
        (start + 0x1080, start + 0x1180),
        (start + 0x3f00, start + 0x4300),
    ];
    copy.copy_back_done(&all);
    assert!(copy.writes_pending());
    assert!(copy.before.lock().unwrap().is_some());
    copy.copy_back_done(&all[..1]);
    assert!(!copy.writes_pending());
    assert!(copy.before.lock().unwrap().is_none());
}

#[test]
fn stale_why_and_merges_without_a_journal() {
    let _one = super::pins::serial();
    let start = 0x80_0000usize;
    let mut data = vec![0u8; 0x2000];
    let copy = fake(start, 0x2000, data.as_mut_ptr());
    preparing(3);
    copy.closing(start + 0x100, 0x100);
    copy.writing(start + 0x400, 0x100);
    let _drain = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    let mut runs = 64;
    // Closed only: no merge is due.
    assert!(!copy.merge_under_writes(start, 0x300, &mut runs));
    assert_eq!(copy.stale_why(start + 0x80, 0x100), Some(1));
    assert_eq!(copy.stale_why(start + 0x1000, 0x100), None);
    copy.watched.store(NOT_WATCHED, Ordering::Relaxed);
    assert_eq!(copy.stale_why(start + 0x80, 0x100), Some(0));
    assert!(!copy.merge_under_writes(start + 0x80, 0x100, &mut runs));
    assert!(copy.merge_under_writes(start + 0x380, 0x100, &mut runs));
    assert!(!copy.merge_under_writes(start + 0x1000, 0x100, &mut runs));
    assert_eq!(runs, 64);
    copy.copy_back_done(&[
        (start + 0x100, start + 0x200),
        (start + 0x400, start + 0x500),
    ]);
    assert!(!copy.writes_pending());
}

#[test]
fn unwatched_refresh_and_exact_takes_leave_declared_bytes() {
    let _one = super::pins::serial();
    let (keep, base) = title(2);
    let start = base + 0x40;
    let len = 0x1000;
    let mut data = vec![0u8; len];
    let copy = fake(start, len, data.as_mut_ptr());
    copy.watched.store(NOT_WATCHED, Ordering::Relaxed);
    preparing(4);
    copy.closing(start + 0x40, 0x10);
    copy.closing(start + 0x80, 0x20);
    assert_eq!(copy.update(start + 0x10, 0x100), 0x100 - 0x30);
    let mut want = vec![0u8; len];
    for (a, b) in [(0x10, 0x40), (0x50, 0x80), (0xa0, 0x110)] {
        want[a..b].copy_from_slice(&read_at(start + a, b - a));
    }
    assert_eq!(data, want);
    assert_eq!(copy.update(start + len, 0x10), 0);

    data.fill(0);
    let asked = [
        (start + 0x200, start + 0x220),
        (start + 0x210, start + 0x250),
        (start + len - 0x10, start + len + 0x100),
        (start - 0x100, start),
    ];
    assert_eq!(copy.take_exact(&asked), (2, 0x60, 0));
    let asked = [(start + 0x30, start + 0x60)];
    assert_eq!(copy.take_exact(&asked), (1, 0x20, 0x10));
    assert!(data[0x40..0x50].iter().all(|&b| b == 0));
    assert_eq!(&data[0x30..0x40], &read_at(start + 0x30, 0x10)[..]);
    copy.copy_back_done(&[(start + 0x40, start + 0x50), (start + 0x80, start + 0xa0)]);
    drop(keep);
}

/// Title memory, the copy's mapping and its snapshot for a merge: the
/// snapshot is `0x11`, the card wrote `0xaa` at `[10, 20)` and `0xbb` at
/// `[40, 45)`, the title holds `0xaa` at `[12, 14)` already and wrote `0xcc`
/// at `[60, 62)` itself.
fn merge_scene() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let snapshot = vec![0x11u8; 256];
    let mut card = snapshot.clone();
    card[10..20].fill(0xaa);
    card[40..45].fill(0xbb);
    let mut title = snapshot.clone();
    title[12..14].fill(0xaa);
    title[60..62].fill(0xcc);
    (title, card, snapshot)
}

/// What title memory holds after a merge of [`merge_scene`].
fn merged_title() -> Vec<u8> {
    let mut want = vec![0x11u8; 256];
    want[10..20].fill(0xaa);
    want[40..45].fill(0xbb);
    want[60..62].fill(0xcc);
    want
}

#[test]
fn the_relay_merge_stores_only_what_the_card_changed() {
    let (mut title, mut card, snapshot) = merge_scene();
    let copy = fake(title.as_mut_ptr() as usize, 256, card.as_mut_ptr());
    let mut held = Vec::with_capacity(256);
    held.extend_from_slice(&snapshot);
    *copy.before.lock().unwrap() = Some(held);
    let (mut now, mut scratch) = (Vec::new(), Vec::new());
    assert_eq!(copy.relay_merge(0, 256, &mut now, &mut scratch), 15);
    assert_eq!(title, merged_title());
    // The snapshot took the card's bytes from its first change to its last.
    let mut want = snapshot.clone();
    want[10..45].copy_from_slice(&card[10..45]);
    assert_eq!(copy.before.lock().unwrap().as_deref(), Some(&want[..]));
    // The copy is never written.
    assert_eq!(card[60], 0x11);
    // Again: nothing differs any more.
    assert_eq!(copy.relay_merge(0, 256, &mut now, &mut scratch), 0);
    // Past the copy's end, or with no snapshot: nothing.
    assert_eq!(copy.relay_merge(200, 100, &mut now, &mut scratch), 0);
}

#[test]
fn the_copy_back_stores_only_what_the_card_changed() {
    let (mut title, mut card, snapshot) = merge_scene();
    let copy = fake(title.as_mut_ptr() as usize, 256, card.as_mut_ptr());
    let mut held = Vec::with_capacity(256);
    held.extend_from_slice(&snapshot);
    *copy.before.lock().unwrap() = Some(held);
    let start = title.as_ptr() as usize;
    assert_eq!(copy.copy_back_with(start, 256, vec![(0, 256)]), 15);
    assert_eq!(title, merged_title());
    // The copy takes the merged bytes over the stretch it read.
    let mut want = card.clone();
    want[10..45].copy_from_slice(&merged_title()[10..45]);
    assert_eq!(card, want);
    assert_eq!(copy.copy_back_with(start, 256, Vec::new()), 0);
}

#[test]
fn a_card_merge_takes_the_title_bytes_into_the_cpu_side() {
    let (mut title, mut side, _) = merge_scene();
    // The CPU side is what the card started from; `gpu` what it holds now.
    side.fill(0x11);
    side[60..62].fill(0x22);
    let (_, gpu, _) = merge_scene();
    let mut copy = fake(title.as_mut_ptr() as usize, 256, side.as_mut_ptr());
    copy.card = Some(fake_card(1 << 16));
    let mut scratch = Vec::new();
    // The card's bytes at [60, 62) are 0x11 and the CPU side's 0x22: taken
    // as a card write too.
    assert_eq!(copy.card_merge(0, &gpu, &mut scratch), 17);
    let mut want = merged_title();
    want[60..62].fill(0x11);
    assert_eq!(title, want);
    assert_eq!(&side[10..62], &want[10..62]);
    assert_eq!(
        *copy.card.as_ref().unwrap().dirty.lock().unwrap(),
        vec![(10, 62)]
    );
    assert_eq!(copy.card_merge(250, &gpu[..10], &mut scratch), 0);
}

#[test]
fn the_card_relay_merge_skips_bytes_the_card_had_not_received() {
    let (mut title, mut side, _) = merge_scene();
    side.fill(0x11);
    let (_, gpu, _) = merge_scene();
    let mut copy = fake(title.as_mut_ptr() as usize, 256, side.as_mut_ptr());
    let card = fake_card(1 << 16);
    // [40, 42) still to go up; [16, 18) went up with send 9, after the fetch
    // (sent after 7); [30, 32) went up with send 5, before it.
    *card.dirty.lock().unwrap() = vec![(40, 42)];
    *card.noted.lock().unwrap() = vec![(16, 18, 9), (30, 32, 5)];
    copy.card = Some(card);
    let mut scratch = Vec::new();
    assert_eq!(copy.card_merge_relay(0, &gpu, 7, &mut scratch), 11);
    let mut want = vec![0x11u8; 256];
    want[10..16].fill(0xaa);
    want[18..20].fill(0xaa);
    want[12..14].fill(0xaa);
    want[42..45].fill(0xbb);
    want[60..62].fill(0xcc);
    assert_eq!(title, want);
    let mut side_want = vec![0x11u8; 256];
    side_want[10..16].fill(0xaa);
    side_want[18..20].fill(0xaa);
    side_want[42..45].fill(0xbb);
    assert_eq!(side, side_want);
    assert_eq!(copy.card_merge_relay(250, &gpu[..10], 7, &mut scratch), 0);
}

#[test]
fn card_changes_join_with_the_last_range() {
    let mut data = vec![0u8; 0x100];
    let mut copy = fake(0x90_0000, 0x100, data.as_mut_ptr());
    copy.card = Some(fake_card(1 << 16));
    copy.card_changed(0x10, 0x20);
    copy.card_changed(0x20, 0x30);
    copy.card_changed(0x08, 0x12);
    copy.card_changed(0x40, 0x40);
    copy.card_changed(0x50, 0x60);
    copy.card_changed(0x00, 0x04);
    assert_eq!(
        *copy.card.as_ref().unwrap().dirty.lock().unwrap(),
        vec![(0x08, 0x30), (0x50, 0x60), (0x00, 0x04)]
    );
    assert!(copy.carded());
    let span = copy.card_span(0x90_0010, 0x90_0200).unwrap();
    assert_eq!((span.from, span.to), (0x10, 0x100));
    assert_eq!(copy.card_span(0x90_0200, 0x90_0300), None);
    let run = copy.card_run(0x80, 0x400);
    assert_eq!((run.from, run.to), (0x80, 0x100));
    assert_eq!(copy.card_piece(&span, 0), (0x10, 0x100));
    let made = copy.card_make_before(|_| None);
    assert!(!made);
}

/// Title memory the kernel watches for writes: `pages` 64 KiB pages, never
/// freed (the journal keeps its pages' stamps), filled with a pattern.
fn watched_title(pages: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    // The kernel's write watch on the allocation (`MEM_WRITE_WATCH`).
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    // SAFETY: a new reservation that only this test uses.
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            pages * PAGE,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        )
    };
    assert!(!at.is_null());
    let at = at as usize;
    for i in 0..pages * PAGE {
        // SAFETY: inside the allocation.
        unsafe { *((at + i) as *mut u8) = (i % 241) as u8 + 3 };
    }
    at
}

fn poke(address: usize, bytes: &[u8]) {
    // SAFETY: test memory of ours.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), address as *mut u8, bytes.len()) };
}

#[test]
fn d47_watch_unstamped_subpage_copies_every_write_without_arming() {
    let _one = super::pins::serial();
    let base = watched_title(1);
    let mut data = vec![0u8; PAGE];
    let copy = fake(base, PAGE, data.as_mut_ptr());
    let enabled = crate::direct_native::watch_diet_active();
    assert_eq!(copy.skip_partial_prefetch(base + 7, base + 23), enabled);
    assert!(!copy.skip_partial_prefetch(base, base + PAGE));
    assert_eq!(copy.update(base + 7, 16), 16);
    poke(base + 8, &[0x93]);
    assert_eq!(copy.update(base + 7, 16), 16);
    assert_eq!(&data[7..23], read_at(base + 7, 16));
    assert_eq!((data[6], data[23]), (0, 0));
    assert_eq!(copy.copied.lock().unwrap()[0], 0);
    assert_eq!(copy.watched.load(Ordering::Relaxed), u8::from(!enabled));

    // A whole page must establish a stamp, then a partial ask needs the watch.
    assert_eq!(copy.update(base, PAGE), PAGE);
    assert!(!copy.skip_partial_prefetch(base + 7, base + 23));
    assert_eq!(copy.update(base + 7, 16), 0);
    poke(base + 8, &[0x54]);
    assert_eq!(copy.update(base + 7, 16), 16);
    assert_eq!(data[8], 0x54);

    // The entire clipped first/last page of a short mirror is stampable too.
    let short = fake(base + 7, 16, data.as_mut_ptr());
    assert_eq!(short.update(base + 7, 16), 16);
    assert_eq!(short.update(base + 7, 16), 0);
}

#[test]
fn watched_refreshes_copy_only_written_pages() {
    let _one = super::pins::serial();
    let base = watched_title(4);
    let start = base + 0x100;
    let len = 2 * PAGE + 0x100;
    let mut data = vec![0u8; len];
    let copy = fake(start, len, data.as_mut_ptr());
    assert_eq!(copy.update(start, len), len);
    assert!(!copy.unwatched());
    assert_eq!(data, read_at(start, len));
    let noted = copy.copied.lock().unwrap().clone();
    assert!(noted.iter().all(|&at| at != 0 && at == noted[0]));
    assert_eq!(copy.update(start, len), 0);
    // One byte of the middle page: that page, cut to the copy.
    poke(base + PAGE + 5, &[0x77]);
    data.fill(0);
    assert_eq!(copy.update(start + 0x10, len - 0x10), PAGE);
    let page1 = PAGE - 0x100;
    assert_eq!(data[page1 + 5], 0x77);
    assert!(data[..page1].iter().all(|&b| b == 0));
    assert!(data[page1 + PAGE..].iter().all(|&b| b == 0));
    assert_eq!(copy.update(start, len), 0);
}

#[test]
fn merges_under_writes_put_in_only_what_the_title_changed() {
    let _one = super::pins::serial();
    let base = watched_title(4);
    let start = base + 0x100;
    let len = 3 * PAGE - 0x200;
    let mut data = vec![0u8; len];
    let copy = fake(start, len, data.as_mut_ptr());
    assert_eq!(copy.update(start, len), len);
    preparing(5);
    let range = (start + PAGE, start + PAGE + 0x100);
    copy.writing(range.0, 0x100);
    take_snapshots();
    // The card writes inside the range; the title writes inside and beside it.
    data[PAGE + 0x40] = 0x99;
    poke(start + PAGE + 0x10, &[0x55; 4]);
    poke(start + PAGE + 0x200, &[0x66]);
    let mut runs = 8;
    assert!(!copy.merge_under_writes(start, len, &mut runs));
    assert_eq!(runs, 8);
    assert_eq!(&data[PAGE + 0x10..PAGE + 0x14], &[0x55; 4]);
    assert_eq!(data[PAGE + 0x40], 0x99);
    assert_ne!(data[PAGE + 0x200], 0x66);
    // The snapshot took them too: the compare finds the card's byte alone.
    let snapshot = copy
        .before
        .lock()
        .unwrap()
        .as_ref()
        .map(|b| b.as_ptr() as usize)
        .unwrap();
    assert_eq!(read_at(snapshot + PAGE + 0x10, 4), vec![0x55; 4]);
    assert_ne!(read_at(snapshot + PAGE + 0x40, 1)[0], 0x99);
    // The page is not all in the range: not noted, looked at again.
    let before = copy.copied.lock().unwrap().clone();
    assert!(!copy.merge_under_writes(start, len, &mut runs));
    assert_eq!(*copy.copied.lock().unwrap(), before);
    copy.copy_back_done(&[range]);

    // A range holding all of a page: noted.
    let whole = (base + 2 * PAGE, base + 3 * PAGE);
    preparing(6);
    copy.writing(whole.0, PAGE);
    take_snapshots();
    poke(whole.0 + 8, &[0x44; 2]);
    let was = copy.copied.lock().unwrap()[2];
    assert!(!copy.merge_under_writes(whole.0, PAGE, &mut runs));
    assert!(copy.copied.lock().unwrap()[2] > was);
    assert_eq!(&data[whole.0 - start + 8..whole.0 - start + 10], &[0x44; 2]);
    copy.copy_back_done(&[whole]);
}

#[test]
fn card_merges_under_writes_count_their_runs() {
    let _one = super::pins::serial();
    let base = watched_title(2);
    let start = base;
    let len = PAGE;
    let mut data = vec![0u8; len];
    let mut copy = fake(start, len, data.as_mut_ptr());
    copy.card = Some(fake_card(1 << 16));
    assert_eq!(copy.update(start, len), len);
    let card = copy.card.as_ref().unwrap();
    card.dirty.lock().unwrap().clear();
    card.has_dirty.store(false, Ordering::Release);
    preparing(7);
    copy.writing(start + 0x100, 0x100);
    poke(start + 0x110, &[1, 2]);
    poke(start + 0x120, &[3]);
    poke(start + 0x130, &[4]);
    let mut none = 2;
    assert!(copy.merge_under_writes(start, len, &mut none));
    assert_eq!(none, 2);
    assert_ne!(data[0x110], 1);
    let mut room = 5;
    assert!(!copy.merge_under_writes(start, len, &mut room));
    assert_eq!(room, 2);
    assert_eq!(&data[0x110..0x112], &[1, 2]);
    assert_eq!((data[0x120], data[0x130]), (3, 4));
    assert_eq!(
        *copy.card.as_ref().unwrap().dirty.lock().unwrap(),
        vec![(0x110, 0x112), (0x120, 0x121), (0x130, 0x131)]
    );
    copy.copy_back_done(&[(start + 0x100, start + 0x200)]);
}

#[test]
fn snapshots_taken_for_a_submission_feed_the_copy_back() {
    let _one = super::pins::serial();
    let (mut title, _, _) = merge_scene();
    title[12..14].fill(0x11);
    title[60..62].fill(0x11);
    let start = title.as_mut_ptr() as usize;
    let mut card = vec![0x11u8; 256];
    let copy = fake(start, 256, card.as_mut_ptr());
    let work = ManuallyDrop::new(vec![(
        Arc::new(ManuallyDrop::into_inner(copy)),
        start,
        start + 256,
    )]);
    let copy = &work[0].0;
    preparing(8);
    copy.writing(start, 256);
    take_snapshots();
    card[10..20].fill(0xaa);
    card[40..45].fill(0xbb);
    title[12..14].fill(0xaa);
    title[60..62].fill(0xcc);
    let found = find_all(&work);
    assert_eq!(found, vec![vec![(0, 256)]]);
    copy.relay_compared(start, 256);
    assert_eq!(copy.copy_back_with(start, 256, found[0].clone()), 15);
    assert_eq!(title, merged_title());
    copy.copy_back_done(&[(start, start + 256)]);
    assert!(copy.before.lock().unwrap().is_none());

    // The relay's merge from a pooled snapshot.
    title.copy_from_slice(&[0x11; 256]);
    card.copy_from_slice(&[0x11; 256]);
    preparing(9);
    copy.writing(start, 256);
    take_snapshots();
    card[10..20].fill(0xaa);
    card[40..45].fill(0xbb);
    title[12..14].fill(0xaa);
    title[60..62].fill(0xcc);
    let (mut now, mut scratch) = (Vec::new(), Vec::new());
    assert_eq!(copy.relay_merge(0, 256, &mut now, &mut scratch), 15);
    assert_eq!(title, merged_title());
    assert_eq!(copy.relay_merge(0, 256, &mut now, &mut scratch), 0);
    copy.copy_back_done(&[(start, start + 256)]);
}
