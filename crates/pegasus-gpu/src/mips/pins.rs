//! Tests of the mip handles that run with no device: handle values, the
//! landing of reads in transient buffers, the order in which a handle's
//! changes complete and what they queue for the drain, loaded handles'
//! lifetime, and the store's bookkeeping.

use super::detile::{host_sub, layout_from, rebased, span_of};
use super::handle::{Table, compose, split};
use super::landing::Coverage;
use super::report::{Doubt, doubted};
use super::stock::{Name, Stock, ceiling, parse_cap};
use super::*;
use std::cell::Cell;
use std::sync::MutexGuard;

const UNKNOWN: Doubt = Doubt::Unknown;
const STALE: Doubt = Doubt::Stale;
const OTHER_DESC: Doubt = Doubt::OtherDesc;
const OUTSIDE: Doubt = Doubt::OffBuffer;
const UNLANDED: Doubt = Doubt::Unlanded;
const PLACE: Doubt = Doubt::Misplaced;
const NO_CHANGE: Doubt = Doubt::NoChange;
const OTHER_KIND: Doubt = Doubt::OtherKind;

thread_local! {
    /// On: a change not found in the store gets a described host texture
    /// with no device (`changes::fresh_texture`).
    pub(super) static UNHOSTED: Cell<bool> = const { Cell::new(false) };
}

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// The handles, buffers and queued ops are process-wide: one test at a time,
/// starting with nothing queued.
pub(super) fn serial() -> MutexGuard<'static, ()> {
    let guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let _ = take_queued();
    guard
}

/// Changes on this thread get textures for the length of the guard.
struct Textures;
impl Textures {
    fn on() -> Textures {
        UNHOSTED.with(|on| on.set(true));
        Textures
    }
}
impl Drop for Textures {
    fn drop(&mut self) {
        UNHOSTED.with(|on| on.set(false));
    }
}

fn wrong(kind: Doubt) -> u64 {
    doubted(kind)
}

/// A title description of a 2D texture (as `crate::texevents`' tests make it).
fn tex2d(width: u32, height: u32, slices: u16, mips: u16, format: u32) -> [u32; 14] {
    let mut d = [0u32; 14];
    d[0] = 3;
    d[2] = 0x1_0000;
    d[4] = width;
    d[6] = height;
    d[7] = u32::from(slices) | u32::from(mips) << 16;
    d[8] = format;
    d[9] = 1;
    d
}

const RGBA8: u32 = 28;

fn range(kind: RangeKind, desc: [u32; 14], first: u32, size: u64) -> RangeAsk {
    RangeAsk {
        kind,
        texinfo_label: 0x5000,
        class_key: 0,
        console_desc: desc,
        first_level: first,
        size,
        cpu_reads_level0: false,
        starts_at_first: false,
        content_name: None,
        name_hash: 0,
    }
}

/// The queued ops, as text: `shows`, `copy [(from, to)..]`, `upload n`.
fn queued() -> Vec<String> {
    take_queued()
        .into_iter()
        .map(|op| match op {
            DrainStep::Upload {
                footprints: copies, ..
            } => format!("upload {}", copies.len()),
            DrainStep::Copy { subresources, .. } => format!("copy {subresources:?}"),
            DrainStep::Swap { .. } => "shows".to_owned(),
        })
        .collect()
}

/// Lands `[from, from + len)` of the buffer at `at`.
fn land(at: *mut u8, from: usize, len: usize, ok: bool) {
    let d = destination(at as usize + from, len);
    assert!(matches!(d, ReadTarget::Buffer(_)));
    landed(d, ok);
}

// ------------------------------------------------------------------ handles

#[test]
#[allow(clippy::unusual_byte_groupings)]
fn handle_values_and_view_records() {
    assert!(is_handle(HANDLE));
    assert!(!is_handle(0x7FF0_0000_0000));
    let h = compose(0x12_3456, 0xBEEF);
    assert_eq!(h, HANDLE | 0xBEEF << 24 | 0x12_3456);
    assert_eq!(split(h), Some((0x12_3456, 0xBEEF)));
    assert_eq!(to_record(h), 0xBEEF_12_3456);
    assert_eq!(from_record(to_record(h)), h);
    // Not a handle's shape: generation 0, which no handle has.
    assert_eq!(split(h | 1 << 41), None);
    assert_eq!(to_record(h | 1 << 41), 0x12_3456);
    assert_eq!(to_record(0x1234_5678_9ABC), 0x78_9ABC);
    assert_eq!(from_record(0x78_9ABC), HANDLE | 0x78_9ABC);
    assert_eq!(RECORD_BITS, 40);
}

#[test]
fn unknown_and_released_handles() {
    let _one = serial();
    let (unknown, stale) = (wrong(UNKNOWN), wrong(STALE));
    // Generation 0 and a value of another shape name no record.
    assert!(!reads_pending(HANDLE | 3));
    assert!(!reads_pending(0x1000));
    assert_eq!(wrong(UNKNOWN), unknown + 2);
    let h = hand_out(&range(RangeKind::Whole, [0; 14], 0, 64));
    assert!(is_handle(h) && h != HANDLE);
    assert!(split(h).is_some_and(|(_, g)| g != 0));
    release(h);
    assert!(!reads_pending(h));
    assert_eq!(wrong(STALE), stale + 1);
    assert_eq!(wrong(UNKNOWN), unknown + 2);
}

#[test]
fn freed_indices_go_to_the_back_and_generations_skip_zero() {
    let mut m: Table<u32> = Table::default();
    let a = m.admit(0).unwrap();
    let b = m.admit(0).unwrap();
    assert_eq!((split(a), split(b)), (Some((0, 1)), Some((1, 1))));
    m.evict(a);
    m.evict(b);
    let c = m.admit(0).unwrap();
    let d = m.admit(0).unwrap();
    let e = m.admit(0).unwrap();
    assert_eq!(
        (split(c), split(d), split(e)),
        (Some((0, 2)), Some((1, 2)), Some((2, 1)))
    );
    assert_eq!(m.get(a).err(), Some(STALE));
    assert!(m.get(c).is_ok());
    *m.age_mut(2) = u16::MAX;
    m.evict(compose(2, u16::MAX));
    assert_eq!(*m.age_mut(2), 1);
    assert_eq!(m.get(compose(9, 1)).err(), Some(UNKNOWN));
    assert_eq!(m.get(compose(0, 0)).err(), Some(UNKNOWN));
}

// ------------------------------------------------------------------ landing

#[test]
fn landed_pieces_join() {
    let mut l = Coverage::default();
    assert_eq!(l.add(10, 20), (10, false));
    assert_eq!(l.add(30, 40), (10, false));
    // Touching joins, adds its own bytes.
    assert_eq!(l.add(20, 25), (5, false));
    assert_eq!(
        l.covered_runs
            .iter()
            .map(|(&a, &b)| (a, b))
            .collect::<Vec<_>>(),
        [(10, 25), (30, 40)]
    );
    // Overlapping: only the new bytes, said twice.
    assert_eq!(l.add(24, 32), (5, true));
    assert_eq!(
        l.covered_runs
            .iter()
            .map(|(&a, &b)| (a, b))
            .collect::<Vec<_>>(),
        [(10, 40)]
    );
    // Contained: nothing new.
    assert_eq!(l.add(12, 18), (0, true));
    // Spanning all, and touching at the start.
    assert_eq!(l.add(0, 50), (20, true));
    assert_eq!(l.add(50, 60), (10, false));
    assert_eq!(
        l.covered_runs
            .iter()
            .map(|(&a, &b)| (a, b))
            .collect::<Vec<_>>(),
        [(0, 60)]
    );
    assert_eq!(l.bytes, 60);
    // Apart, before.
    let mut l = Coverage::default();
    l.add(100, 200);
    assert_eq!(l.add(0, 50), (50, false));
    assert_eq!(l.covered_runs.len(), 2);
}

#[test]
fn destinations() {
    let _one = serial();
    let outside = wrong(OUTSIDE);
    assert!(matches!(
        destination(HANDLE as usize | 0x40, 16),
        ReadTarget::Declined
    ));
    assert_eq!(wrong(OUTSIDE), outside + 1);
    let h = hand_out(&range(RangeKind::Whole, [0; 14], 0, 64));
    assert_eq!(
        read_into(h, 0, 0),
        std::ptr::NonNull::<u8>::dangling().as_ptr()
    );
    let at = read_into(h, 0, 64);
    assert!(!at.is_null());
    match destination(at as usize + 16, 32) {
        ReadTarget::Buffer(hold) => assert_eq!((hold.offset, hold.len), (16, 32)),
        _ => panic!("inside the buffer"),
    }
    // Past its end, or starting before it and running in.
    assert!(matches!(
        destination(at as usize + 48, 32),
        ReadTarget::Declined
    ));
    assert!(matches!(
        destination(at as usize - 8, 16),
        ReadTarget::Declined
    ));
    assert_eq!(wrong(OUTSIDE), outside + 3);
    // Apart from it.
    assert!(matches!(
        destination(at as usize + 4096, 16),
        ReadTarget::TitleMemory
    ));
    // A refused destination lands nothing.
    landed(ReadTarget::Declined, true);
    issued(h);
    assert!(reads_pending(h));
    land(at, 0, 64, true);
    assert!(!reads_pending(h));
    assert!(matches!(
        destination(at as usize, 64),
        ReadTarget::TitleMemory
    ));
    release(h);
}

#[test]
fn bytes_count_once_and_a_late_request_is_said() {
    let _one = serial();
    let outside = wrong(OUTSIDE);
    let h = hand_out(&range(RangeKind::Whole, [0; 14], 0, 64));
    let at = read_into(h, 0, 64);
    issued(h);
    land(at, 0, 32, true);
    land(at, 0, 32, true);
    assert_eq!(wrong(OUTSIDE), outside + 1);
    assert!(reads_pending(h));
    // Two requests hold the rest; the first completes the buffer.
    let first = destination(at as usize + 32, 32);
    let second = destination(at as usize + 32, 32);
    landed(first, true);
    assert!(!reads_pending(h));
    landed(second, true);
    assert_eq!(wrong(OUTSIDE), outside + 2);
    release(h);
}

#[test]
fn a_failed_read_still_completes_its_change() {
    let _one = serial();
    let _t = Textures::on();
    let unlanded = wrong(UNLANDED);
    let key = tex2d(64, 64, 1, 7, RGBA8);
    let h = hand_out(&range(RangeKind::Whole, key, 0, 0x8000));
    let at = read_into(h, 0, 0x100);
    issued(h);
    land(at, 0, 0x100, false);
    assert_eq!(wrong(UNLANDED), unlanded + 1);
    assert_eq!(queued(), ["shows"]);
    release(h);
}

#[test]
fn a_read_past_its_range_is_said() {
    let _one = serial();
    let place = wrong(PLACE);
    let h = hand_out(&range(RangeKind::Whole, [0; 14], 0, 64));
    // (The description is known to no layout: said once more.)
    assert_eq!(wrong(PLACE), place + 1);
    let at = read_into(h, 32, 64);
    assert_eq!(wrong(PLACE), place + 2);
    issued(h);
    land(at, 0, 64, true);
    release(h);
}

// ------------------------------------------------------------------ changes

#[test]
fn a_change_with_no_reads_shows_at_its_issue() {
    let _one = serial();
    let _t = Textures::on();
    let key = tex2d(64, 64, 1, 7, RGBA8);
    let h = hand_out(&range(RangeKind::Whole, key, 0, 0x8000));
    assert!(queued().is_empty());
    assert!(wants_reads(h));
    issued(h);
    assert_eq!(queued(), ["shows"]);
    assert!(!reads_pending(h));
    release(h);
    assert!(queued().is_empty());
}

#[test]
fn changes_complete_oldest_first() {
    let _one = serial();
    let _t = Textures::on();
    let key = tex2d(64, 64, 1, 7, RGBA8);
    let h = hand_out(&range(RangeKind::InPlace, key, 4, 0x8000));
    let a = read_into(h, 0, 0x40);
    issued(h);
    // A growth to level 2, whose read lands first.
    set_levels(h, 2);
    let b = read_into(h, 0x40, 0x40);
    issued(h);
    land(b, 0, 0x40, true);
    assert!(queued().is_empty());
    assert!(reads_pending(h));
    land(a, 0, 0x40, true);
    assert!(!reads_pending(h));
    // The first shows its levels 4..7; the second keeps those (host levels
    // 0..3 of the first, 2..5 of its own) and shows from 2.
    let ops = take_queued();
    assert_eq!(ops.len(), 3);
    let (first, second) = match (&ops[0], &ops[1], &ops[2]) {
        (
            DrainStep::Swap {
                handle: h0,
                hosted: x,
            },
            DrainStep::Copy {
                from,
                into: copied_to,
                subresources,
            },
            DrainStep::Swap {
                handle: h1,
                hosted: y,
            },
        ) => {
            assert_eq!((*h0, *h1), (h, h));
            assert_eq!(subresources, &[(0, 2), (1, 3), (2, 4)]);
            assert!(Arc::ptr_eq(from, x) && Arc::ptr_eq(copied_to, y));
            (x.clone(), y.clone())
        }
        _ => panic!("shows, copy, shows"),
    };
    assert!(!Arc::ptr_eq(&first, &second));
    release(h);
}

#[test]
fn the_newest_change_not_issued_is_the_one_issued() {
    let _one = serial();
    let _t = Textures::on();
    let no_change = wrong(NO_CHANGE);
    let key = tex2d(64, 64, 1, 7, RGBA8);
    let h = hand_out(&range(RangeKind::InPlace, key, 3, 0x8000));
    set_levels(h, 1);
    issued(h);
    // The hand-out's change is not issued: neither completes.
    assert!(queued().is_empty());
    issued(h);
    assert_eq!(
        queued(),
        ["shows", "copy [(0, 2), (1, 3), (2, 4), (3, 5)]", "shows"]
    );
    issued(h);
    assert_eq!(wrong(NO_CHANGE), no_change + 1);
    // A read with no change open: its bytes are dropped.
    let at = read_into(h, 0, 16);
    assert_eq!(wrong(NO_CHANGE), no_change + 2);
    land(at, 0, 16, true);
    assert!(queued().is_empty());
    release(h);
}

#[test]
fn drops_copy_the_levels_kept_and_the_same_levels_change_nothing() {
    let _one = serial();
    let _t = Textures::on();
    let key = tex2d(64, 64, 1, 7, RGBA8);
    let h = hand_out(&range(RangeKind::InPlace, key, 2, 0x8000));
    issued(h);
    assert_eq!(queued(), ["shows"]);
    set_levels(h, 2);
    issued(h);
    assert!(queued().is_empty());
    set_levels(h, 4);
    assert!(!reads_pending(h));
    issued(h);
    assert_eq!(queued(), ["copy [(2, 0), (3, 1), (4, 2)]", "shows"]);
    release(h);
}

#[test]
fn a_release_with_reads_to_land_drops_them() {
    let _one = serial();
    let _t = Textures::on();
    let unlanded = wrong(UNLANDED);
    let key = tex2d(64, 64, 1, 7, RGBA8);
    let h = hand_out(&range(RangeKind::Whole, key, 0, 0x8000));
    let at = read_into(h, 0, 0x80);
    issued(h);
    release(h);
    assert_eq!(wrong(UNLANDED), unlanded + 1);
    land(at, 0, 0x80, true);
    assert!(queued().is_empty());
    assert!(matches!(
        destination(at as usize, 0x80),
        ReadTarget::TitleMemory
    ));
}

#[test]
fn views_of_a_handle() {
    let _one = serial();
    let _t = Textures::on();
    let (other, unlanded) = (wrong(OTHER_DESC), wrong(UNLANDED));
    let key = tex2d(64, 64, 1, 7, RGBA8);
    let h = hand_out(&range(RangeKind::InPlace, key, 3, 0x8000));
    issued(h);
    let mut view = [0u32; 16];
    view[1] = 4;
    view[4] = 1;
    view[5] = u32::MAX;
    view[10] = h as u32;
    view[11] = (h >> 32) as u32;
    view_of(&key, &view, 0, false);
    assert_eq!((wrong(OTHER_DESC), wrong(UNLANDED)), (other, unlanded));
    // A view of levels a change on its way brings.
    set_levels(h, 1);
    view_of(&key, &view, 0, false);
    assert_eq!(wrong(UNLANDED), unlanded + 1);
    view_of(&tex2d(32, 32, 1, 6, RGBA8), &view, 0, true);
    assert_eq!(wrong(OTHER_DESC), other + 1);
    release(h);
}

// ------------------------------------------------------------------ loaded

fn loaded(memory: &[u8], prefix: usize) -> LoadedPlacement {
    LoadedPlacement {
        texture_object: 0x9000,
        console_desc: [0u32; 14],
        bytes_at: memory.as_ptr() as usize,
        size: memory.len() as u64,
        cpu_row_reach: prefix,
    }
}

#[test]
fn loaded_handles_live_while_named() {
    let _one = serial();
    let kind = wrong(OTHER_KIND);
    let bytes = vec![7u8; 256];
    let h = hand_out_loaded(&loaded(&bytes, 100));
    assert!(is_loaded(h));
    // Before the field is first said, an object's end does not release it.
    object_gone(h);
    assert!(is_loaded(h));
    assert_eq!(
        placed_row_prefix(h, 64).as_deref().map(<[u8]>::len),
        Some(100)
    );
    assert!(placed_row_prefix(h, 128).is_none());
    // A mip handle's call refuses it.
    set_levels(h, 1);
    issued(h);
    assert_eq!(wrong(OTHER_KIND), kind + 2);
    field_names(h, true);
    field_names(h, true);
    assert!(is_loaded(h));
    // No texture: an object is refused, and does not name it.
    assert!(matches!(
        object_asked(h, &[0; 14], 0),
        HandleObject::Declined
    ));
    field_names(h, false);
    assert!(!is_loaded(h));
    assert!(placed_row_prefix(h, 1).is_none());
    // Named by nothing when first said: released there.
    let h = hand_out_loaded(&loaded(&bytes, 0));
    assert!(placed_row_prefix(h, 1).is_none());
    field_names(h, false);
    assert!(!is_loaded(h));
    // The place's notes go at its end (no arena in tests: none taken).
    assert!(placed_pages(&[(bytes.as_ptr() as usize, bytes.len())]).is_empty());
    assert!(placed_pages(&[]).is_empty());
}

#[test]
fn objects_at_mip_and_unknown_handles() {
    let _one = serial();
    let h = hand_out(&range(RangeKind::Whole, [0; 14], 0, 64));
    assert!(matches!(
        object_asked(h, &[0; 14], 0),
        HandleObject::NoObject
    ));
    assert!(!is_loaded(h));
    field_names(h, false);
    assert!(!reads_pending(h) && wants_reads(h));
    release(h);
    assert!(matches!(
        object_asked(h, &[0; 14], 0),
        HandleObject::NoObject
    ));
    assert!(wants_reads(h));
}

// ------------------------------------------------------------------ store

#[test]
fn the_store_finds_shown_textures_by_name_and_description() {
    let key = tex2d(64, 64, 1, 7, RGBA8);
    let shape = crate::texevents::handle_shape(&key, 0).expect("a shape");
    let a = RegistryTexture::unhosted(&shape);
    let b = RegistryTexture::unhosted(&shape);
    let name = Name {
        path: 1,
        index: 2,
        first: 0,
    };
    let mut s = Stock::default();
    assert!(s.take_user(name, &key, 0).is_none());
    assert!(s.index(name, key, &a, None));
    // A second texture of the name while the first has users: not indexed.
    assert!(!s.index(name, key, &b, None));
    let (found, _) = s.take_user(name, &key, 0).expect("shown");
    assert!(Arc::ptr_eq(&found, &a));
    assert_eq!(s.named[&name].users(), 2);
    // Another description is not it.
    assert!(s.take_user(name, &tex2d(32, 32, 1, 6, RGBA8), 0).is_none());
    // A release of another texture of the name does nothing.
    s.drop_user(name, &b);
    assert_eq!(s.named[&name].users(), 2);
    s.drop_user(name, &a);
    assert_eq!(s.named[&name].users(), 1);
    // The last user gone, a texture the host never made leaves.
    s.drop_user(name, &a);
    assert!(s.named.is_empty() && s.idle.is_empty());
    assert_eq!(s.idle_bytes, 0);
}

// ------------------------------------------------------------------ layout

#[test]
fn places_shifts_and_subresources() {
    let key = tex2d(64, 64, 4, 7, RGBA8);
    let layout = crate::resource::placed_layout(&key).expect("a layout");
    for level in 0..7 {
        let (a, b) = span_of(&layout, level, 2);
        assert_eq!(
            a,
            2 * layout.slice_size + layout.mips[level as usize].offset
        );
        assert!(b > a);
    }
    // Shifted by two: a quarter the size, two levels fewer.
    let shifted = layout_from(&key, 2).expect("a shifted layout");
    assert_eq!(
        (shifted.desc.width, shifted.desc.height, shifted.desc.mips),
        (16, 16, 5)
    );
    let shape = crate::texevents::handle_shape(&key, 3).expect("a shape");
    let hosted = RegistryTexture::unhosted(&shape);
    assert_eq!(host_sub(&shape, &hosted, 2, 0), None);
    assert_eq!(host_sub(&shape, &hosted, 3, 0), Some(0));
    assert_eq!(host_sub(&shape, &hosted, 6, 0), Some(3));
    assert_eq!(host_sub(&shape, &hosted, 4, 3), Some(13));
    assert_eq!(host_sub(&shape, &hosted, 4, 4), None);
    assert_eq!(host_sub(&shape, &hosted, 7, 0), None);
    // Relocated: one slice of the buffer's size, the pieces at their
    // offsets from the buffer's start, the others at 0.
    let (a, _) = span_of(&layout, 1, 2);
    let r = rebased(&layout, 2, a - 16, 0x1000, &[(1, 2)], 0);
    assert_eq!((r.slices, r.slice_size, r.size), (1, 0x1000, 0x1000));
    assert_eq!(r.mips[1].offset, 16);
    assert_eq!(r.mips[0].offset, 0);
}

// ------------------------------------------------------------------ ceiling

#[test]
fn kept_ceiling_follows_the_target_unless_capped() {
    assert_eq!(ceiling(0, None), 128 << 20);
    assert_eq!(ceiling(7680 << 20, None), 320 << 20);
    assert_eq!(ceiling(u64::MAX, None), 512 << 20);
    assert_eq!(ceiling(7680 << 20, Some(0)), 0);
    assert_eq!(ceiling(7680 << 20, Some(1024 << 20)), 1024 << 20);
}

#[test]
fn kept_cap_reads_megabytes_and_anything_else_is_none() {
    assert_eq!(parse_cap(None), None);
    assert_eq!(parse_cap(Some("")), None);
    assert_eq!(parse_cap(Some("lots")), None);
    assert_eq!(parse_cap(Some("-1")), None);
    assert_eq!(parse_cap(Some(" 512 ")), Some(512 << 20));
    assert_eq!(parse_cap(Some("0")), Some(0));
    // Clamped, so no overflow.
    assert_eq!(parse_cap(Some("18446744073709551615")), Some(1 << 40));
}
