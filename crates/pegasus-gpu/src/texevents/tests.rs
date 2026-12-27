//! Behaviour of the texture events that runs with no host device: the
//! view-word arithmetic, the texture comparisons, the run helpers, and the
//! registry, slot-hold, linger and freed-slot bookkeeping driven through the
//! functions the rest of the crate calls.
//!
//! The registry and the hold tables are process-wide, so every test that
//! touches them takes [`serial`] and works at addresses and slot handles
//! no other test uses.

use super::hosted::size_class;
use super::objects::OpenMaps;
use super::registry::from_level;
use super::shape::{hash_pieces, join_pieces, level_pieces, shape};
use super::slots::{Showed, same_but_place, same_texture};
use super::*;
use std::sync::MutexGuard;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

/// A title resource description (words) of a 2D texture, 64 KiB aligned,
/// standard 4 KiB swizzle, one sample.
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

/// A title resource description (words) of a 3D texture.
fn tex3d(width: u32, height: u32, depth: u16, mips: u16, format: u32) -> [u32; 14] {
    let mut d = tex2d(width, height, depth, mips, format);
    d[0] = 4;
    d
}

/// Placed shader view words: `dimension` (4 = 2D, 5 = 2D array, 8 = 3D,
/// 9 = cube, 10 = cube array), first level and level count, at `address`.
fn view_at(format: u32, dimension: u32, first: u32, count: u32, address: u64) -> [u32; 16] {
    let mut w = [0u32; 16];
    w[0] = format;
    w[1] = dimension;
    w[4] = first;
    w[5] = count;
    w[10] = address as u32;
    w[11] = (address >> 32) as u32;
    w
}

fn pv(resource: [u32; 14], view: [u32; 16]) -> View {
    View::Placed(false, resource, view)
}

fn words10(w: &[u32; 16]) -> [u32; 10] {
    w[..10].try_into().unwrap()
}

const RGBA8: u32 = 28;

// ---------------------------------------------------------------- view words

fn level_case(
    dimension: u32,
    first: u32,
    count: u32,
    clamp: f32,
    top_level: u32,
    held: u32,
    levels: u32,
) -> (bool, [u32; 10]) {
    let mut w = [0u32; 10];
    w[0] = RGBA8;
    w[1] = dimension;
    w[4] = first;
    w[5] = count;
    for at in 6..10 {
        w[at] = clamp.to_bits();
    }
    let ok = from_level(&mut w, top_level, held, levels);
    (ok, w)
}

#[test]
fn view_levels_move_to_the_host_texture() {
    // All levels from 2 of a texture whose host level 0 is title level 1.
    let (ok, w) = level_case(4, 2, u32::MAX, 3.0, 1, 2, 5);
    assert!(ok);
    assert_eq!((w[4], w[5]), (1, u32::MAX));
    assert_eq!(f32::from_bits(w[7]), 2.0);
    // A view of levels before the ones held starts at the first held.
    let (_, w) = level_case(4, 0, 3, 0.0, 2, 2, 4);
    assert_eq!((w[4], w[5]), (0, 1));
    // Past the last level: the last, one level.
    let (_, w) = level_case(4, 9, 1, 0.0, 0, 0, 4);
    assert_eq!((w[4], w[5]), (3, 1));
    // A count over the levels held is cut to them.
    let (_, w) = level_case(4, 1, 10, 0.0, 1, 1, 3);
    assert_eq!((w[4], w[5]), (0, 3));
    // A clamp below the base becomes 0.
    let (_, w) = level_case(4, 3, 1, 0.5, 2, 3, 4);
    assert_eq!(f32::from_bits(w[7]), 0.0);
    assert_eq!((w[4], w[5]), (1, 1));
    // No levels at all counts as one.
    let (_, w) = level_case(4, 0, u32::MAX, 0.0, 0, 0, 0);
    assert_eq!((w[4], w[5]), (0, u32::MAX));
}

#[test]
fn view_levels_clamp_word_by_dimension() {
    for (dimension, at) in [(2, 6), (8, 6), (9, 6), (3, 8), (10, 8), (4, 7), (5, 9)] {
        let (ok, w) = level_case(dimension, 0, 1, 5.0, 2, 2, 4);
        assert!(ok, "dimension {dimension}");
        for i in 6..10 {
            let want = if i == at { 3.0 } else { 5.0 };
            assert_eq!(f32::from_bits(w[i]), want, "dimension {dimension} word {i}");
        }
    }
    for dimension in [0, 1, 6, 7, 11] {
        let (ok, w) = level_case(dimension, 1, 1, 5.0, 2, 2, 4);
        assert!(!ok, "dimension {dimension}");
        assert_eq!((w[4], w[5]), (1, 1), "unchanged for dimension {dimension}");
    }
}

// ------------------------------------------------------- texture comparisons

#[test]
fn one_texture_at_two_residencies() {
    let key = tex2d(1024, 512, 1, 11, RGBA8);
    let old = words10(&view_at(RGBA8, 4, 0, u32::MAX, 0x1000));
    // The same description, another first level.
    assert!(same_texture(
        &key,
        &old,
        &key,
        &view_at(RGBA8, 4, 2, u32::MAX, 0x2000)
    ));
    // The same first level: not another residency.
    assert!(!same_texture(
        &key,
        &old,
        &key,
        &view_at(RGBA8, 4, 0, u32::MAX, 0x2000)
    ));
    // Another view format or dimension.
    assert!(!same_texture(
        &key,
        &old,
        &key,
        &view_at(29, 4, 2, u32::MAX, 0x2000)
    ));
    assert!(!same_texture(
        &key,
        &old,
        &key,
        &view_at(RGBA8, 5, 2, u32::MAX, 0x2000)
    ));
    // 1D views are never compared.
    let old1d = words10(&view_at(RGBA8, 2, 0, 1, 0));
    assert!(!same_texture(
        &key,
        &old1d,
        &key,
        &view_at(RGBA8, 2, 1, 1, 0)
    ));
    // A description shifted right by two levels.
    let small = tex2d(256, 128, 1, 9, RGBA8);
    assert!(same_texture(
        &key,
        &old,
        &small,
        &view_at(RGBA8, 4, 0, u32::MAX, 0x2000)
    ));
    assert!(same_texture(
        &small,
        &old,
        &key,
        &view_at(RGBA8, 4, 0, u32::MAX, 0x2000)
    ));
    // Shifted sizes that do not follow the levels.
    let odd = tex2d(300, 128, 1, 9, RGBA8);
    assert!(!same_texture(
        &key,
        &old,
        &odd,
        &view_at(RGBA8, 4, 0, u32::MAX, 0x2000)
    ));
    // Other slices or format in the description.
    let slices = tex2d(1024, 512, 2, 11, RGBA8);
    assert!(!same_texture(
        &key,
        &old,
        &slices,
        &view_at(RGBA8, 4, 2, u32::MAX, 0x2000)
    ));
    let format = tex2d(1024, 512, 1, 11, 29);
    assert!(!same_texture(
        &key,
        &old,
        &format,
        &view_at(RGBA8, 4, 2, u32::MAX, 0x2000)
    ));
    // Arrays compare their first slice and count.
    let mut arr_old = view_at(RGBA8, 5, 0, u32::MAX, 0x1000);
    arr_old[6] = 1;
    arr_old[7] = 4;
    let mut arr_new = view_at(RGBA8, 5, 1, u32::MAX, 0x1000);
    arr_new[6] = 1;
    arr_new[7] = 4;
    assert!(same_texture(&key, &words10(&arr_old), &key, &arr_new));
    arr_new[7] = 3;
    assert!(!same_texture(&key, &words10(&arr_old), &key, &arr_new));
    // A shift of 16 levels or more is no shift.
    let mut huge = tex2d(1 << 20, 1 << 20, 1, 21, RGBA8);
    huge[5] = 0;
    let tiny = tex2d(1 << 4, 1 << 4, 1, 5, RGBA8);
    assert!(!same_texture(
        &huge,
        &old,
        &tiny,
        &view_at(RGBA8, 4, 0, u32::MAX, 0)
    ));
}

#[test]
fn one_view_at_another_place() {
    let key = tex2d(512, 512, 1, 10, RGBA8);
    let old = words10(&view_at(RGBA8, 4, 1, u32::MAX, 0x1000));
    assert!(same_but_place(
        &key,
        &old,
        &key,
        &view_at(RGBA8, 4, 1, u32::MAX, 0x9000)
    ));
    assert!(same_but_place(
        &key,
        &old,
        &key,
        &view_at(RGBA8, 4, 1, 3, 0x9000)
    ));
    assert!(!same_but_place(
        &key,
        &old,
        &key,
        &view_at(RGBA8, 4, 2, u32::MAX, 0x9000)
    ));
    assert!(!same_but_place(
        &key,
        &old,
        &tex2d(512, 512, 1, 9, RGBA8),
        &view_at(RGBA8, 4, 1, u32::MAX, 0x9000)
    ));
    assert!(!same_but_place(
        &key,
        &old,
        &key,
        &view_at(29, 4, 1, u32::MAX, 0x9000)
    ));
    let old1d = words10(&view_at(RGBA8, 2, 0, 1, 0x1000));
    assert!(!same_but_place(
        &key,
        &old1d,
        &key,
        &view_at(RGBA8, 2, 0, 1, 0x9000)
    ));
    let mut a = view_at(RGBA8, 10, 0, u32::MAX, 0x1000);
    a[6] = 2;
    a[7] = 6;
    let mut b = view_at(RGBA8, 10, 0, u32::MAX, 0x9000);
    b[6] = 2;
    b[7] = 6;
    assert!(same_but_place(&key, &words10(&a), &key, &b));
    b[6] = 0;
    assert!(!same_but_place(&key, &words10(&a), &key, &b));
}

// -------------------------------------------------------------- run helpers

#[test]
fn runs_join_where_they_meet() {
    assert_eq!(
        join_pieces(vec![(10, 5), (0, 4), (4, 2), (20, 1)]),
        vec![(0, 6), (10, 5), (20, 1)]
    );
    assert_eq!(join_pieces(vec![(0, 4), (4, 4)]), vec![(0, 8)]);
    assert_eq!(join_pieces(vec![(0, 100), (10, 5)]), vec![(0, 100)]);
    assert_eq!(join_pieces(vec![(5, 1), (0, 2)]), vec![(0, 2), (5, 1)]);
    assert_eq!(join_pieces(Vec::new()), Vec::<(u64, u64)>::new());
}

#[test]
fn size_classes() {
    assert_eq!(size_class(0), 0);
    assert_eq!(size_class(16 << 10), 0);
    assert_eq!(size_class((16 << 10) + 1), 1);
    assert_eq!(size_class(64 << 10), 2);
    assert_eq!(size_class(1 << 20), 5);
    assert_eq!(size_class(4 << 20), 6);
    assert_eq!(size_class((4 << 20) + 1), 7);
}

#[test]
fn hash_of_runs() {
    let bytes: Vec<u8> = (0..64u8).collect();
    assert_eq!(hash_pieces(&bytes, &[(0, 16)]), blake3::hash(&bytes[..16]));
    let mut joined = bytes[4..8].to_vec();
    joined.extend_from_slice(&bytes[32..40]);
    assert_eq!(
        hash_pieces(&bytes, &[(4, 4), (32, 8)]),
        blake3::hash(&joined)
    );
    assert_ne!(
        hash_pieces(&bytes, &[(0, 16)]),
        hash_pieces(&bytes, &[(0, 15)])
    );
}

#[test]
fn level_runs_of_a_layout() {
    let one = crate::resource::placed_layout(&tex2d(256, 256, 1, 9, RGBA8)).expect("a 2D layout");
    assert_eq!(level_pieces(&one, 0), Some(vec![(0, one.size)]));
    assert_eq!(level_pieces(&one, 9), Some(vec![(0, one.size)]));
    assert_eq!(level_pieces(&one, 3), Some(vec![(0, one.bytes_from(3))]));
    assert!(one.bytes_from(3) < one.size);

    let arr =
        crate::resource::placed_layout(&tex2d(256, 256, 3, 9, RGBA8)).expect("a 2D array layout");
    let r = level_pieces(&arr, 2).expect("an array's runs");
    assert_eq!(r.len(), 3);
    for (s, &(at, len)) in r.iter().enumerate() {
        assert_eq!(at, s as u64 * arr.slice_size);
        assert!(len > 0 && len <= arr.slice_size);
        assert_eq!(len, r[0].1);
    }
    assert_eq!(level_pieces(&arr, 0), Some(vec![(0, arr.size)]));

    let vol = crate::resource::placed_layout(&tex3d(64, 64, 8, 7, RGBA8)).expect("a 3D layout");
    if vol.slices > 1 {
        assert_eq!(level_pieces(&vol, 1), None);
    }
    assert_eq!(level_pieces(&vol, 0), Some(vec![(0, vol.size)]));
}

#[test]
fn shapes_of_handles_and_placements() {
    let key = tex2d(256, 256, 1, 9, RGBA8);
    let whole = handle_shape(&key, 0).expect("a shape");
    assert_eq!(whole.top_and_first_read(), (0, 0));
    assert_eq!(whole.host_levels(), 9);
    assert_eq!(whole.read_span() as u64, whole.layout().size);
    assert_eq!(whole.pieces(), [(0, whole.read_span() as u64)]);
    // A handle's texture holds the levels from the first shown, always.
    let from3 = handle_shape(&key, 3).expect("a shape");
    assert_eq!(from3.top_and_first_read(), (3, 3));
    assert_eq!(from3.host_levels(), 6);
    assert_eq!(from3.read_span() as u64, from3.layout().bytes_from(3));
    assert_eq!(
        *from3.host_title(),
        crate::resource::placed_desc_from(&key, 3, 9)
    );
    // The same key and first level: the same shape.
    assert!(Arc::ptr_eq(&from3, &handle_shape(&key, 3).unwrap()));
    // A first level past the last shows all.
    let past = handle_shape(&key, 20).expect("a shape");
    assert_eq!(past.top_and_first_read(), (0, 0));
    // A buffer has none.
    let mut buffer = key;
    buffer[0] = 1;
    assert!(handle_shape(&buffer, 0).is_none());
    // A placed texture holds the shown levels only where the layout puts
    // them at the start; else all levels.
    let placed = shape(&key, 3, false).expect("a shape");
    let at_start = placed.layout().bytes_from(3) < placed.layout().size;
    assert_eq!(
        placed.top_and_first_read(),
        if at_start { (3, 3) } else { (0, 0) }
    );
    // The shape's range covers the shown levels at least.
    assert!(whole.shown_bytes() >= whole.read_span() as u64 || whole.shown_bytes() > 0);
}

#[test]
fn a_range_meets_the_shown_levels() {
    let key = tex2d(256, 256, 1, 9, RGBA8);
    let s = handle_shape(&key, 0).unwrap();
    let len = s.shown_bytes().max(1);
    assert!(s.meets(0x1000, 0x1000, 0x1001));
    assert!(s.meets(0x1000, 0x1000 + len - 1, 0x1000 + len + 10));
    assert!(!s.meets(0x1000, 0x1000 + len, 0x1000 + len + 10));
    assert!(!s.meets(0x1000, 0, 0x1000));
    assert!(s.meets(0x1000, 0, 0x1001));
}

// ------------------------------------------------------------------ registry

/// An entry at `at` (any start: a handle's or an address), shown from
/// `first`, with a texture of its own; the texture.
fn enter(at: u64, key: [u32; 14], first: u32) -> Arc<RegistryTexture> {
    let shape = handle_shape(&key, first).expect("a shape");
    let hosted = RegistryTexture::unhosted(&shape);
    handle_shows(at, key, first, shape, hosted.clone());
    hosted
}

fn found(view: &View) -> Result<(Arc<RegistryTexture>, [u32; 10]), NoTexture> {
    lookup(view)
}

#[test]
fn lookups_that_find_no_texture() {
    let _one = serial();
    let key = tex2d(128, 128, 1, 8, RGBA8);
    assert_eq!(
        found(&pv(key, view_at(RGBA8, 4, 0, u32::MAX, 0))).err(),
        Some(NoTexture::AddressZero)
    );
    assert_eq!(
        found(&pv(key, view_at(RGBA8, 4, 0, u32::MAX, 0x7100_0000))).err(),
        Some(NoTexture::NothingThere)
    );
    let handle = crate::mips::HANDLE | 0x7100;
    assert_eq!(
        found(&pv(key, view_at(RGBA8, 4, 0, u32::MAX, handle))).err(),
        Some(NoTexture::HandleUnfilled)
    );
    assert_eq!(found(&View::Shader(0, None)).err(), Some(NoTexture::Other));
    assert_eq!(
        found(&View::Placed(
            true,
            key,
            view_at(RGBA8, 4, 0, u32::MAX, 0x7100_0000)
        ))
        .err(),
        Some(NoTexture::Other)
    );

    let at = 0x7100_1000;
    let hosted = enter(at, key, 0);
    let (got, words) = found(&pv(key, view_at(RGBA8, 4, 0, u32::MAX, at))).expect("the entry");
    assert!(Arc::ptr_eq(&got, &hosted));
    assert_eq!(words, words10(&view_at(RGBA8, 4, 0, u32::MAX, at)));
    // Another description at the address.
    let other = tex2d(64, 64, 1, 7, RGBA8);
    assert_eq!(
        found(&pv(other, view_at(RGBA8, 4, 0, u32::MAX, at))).err(),
        Some(NoTexture::Other)
    );
    // Words 1 and 13 are not the description's.
    let mut same = key;
    same[1] = 7;
    same[13] = 9;
    assert!(found(&pv(same, view_at(RGBA8, 4, 0, u32::MAX, at))).is_ok());
    // A view of the whole texture is no move: words as written, even
    // of a dimension that is no texture's levels.
    assert!(found(&pv(key, view_at(RGBA8, 1, 0, u32::MAX, at))).is_ok());
    handle_released(at);
    assert_eq!(
        found(&pv(key, view_at(RGBA8, 4, 0, u32::MAX, at))).err(),
        Some(NoTexture::NothingThere)
    );
}

#[test]
fn lookups_move_levels_to_the_host_texture() {
    let _one = serial();
    let key = tex2d(256, 256, 1, 9, RGBA8);
    let at = 0x7200_0000;
    enter(at, key, 3);
    let mut view = view_at(RGBA8, 4, 3, u32::MAX, at);
    view[7] = 4.0f32.to_bits();
    let (_, words) = found(&pv(key, view)).expect("the entry");
    assert_eq!((words[4], words[5]), (0, u32::MAX));
    assert_eq!(f32::from_bits(words[7]), 1.0);
    // A view of a later first level than the entry's (clamped, counted).
    let (_, words) = found(&pv(key, view_at(RGBA8, 4, 5, 2, at))).expect("the entry");
    assert_eq!((words[4], words[5]), (2, 2));
    // A view of an earlier level starts at the first held.
    let (_, words) = found(&pv(key, view_at(RGBA8, 4, 1, 4, at))).expect("the entry");
    assert_eq!((words[4], words[5]), (0, 2));
    // Of a 1D view (not a texture's levels for the move): another.
    assert_eq!(
        found(&pv(key, view_at(RGBA8, 1, 3, 1, at))).err(),
        Some(NoTexture::Other)
    );
    handle_released(at);
}

#[test]
fn a_handle_texture_waits_for_its_drain() {
    let _one = serial();
    let key = tex2d(128, 128, 1, 8, RGBA8);
    let handle = crate::mips::HANDLE | 0x7300;
    let view = pv(key, view_at(RGBA8, 4, 0, u32::MAX, handle));
    // The first texture of a handle is its entry at once.
    let first = enter(handle, key, 0);
    assert!(Arc::ptr_eq(&found(&view).unwrap().0, &first));
    // One not sent waits behind it.
    let second = enter(handle, key, 0);
    let third = enter(handle, key, 0);
    assert!(Arc::ptr_eq(&found(&view).unwrap().0, &first));
    // The drain that sends the third makes it the entry, passing the second.
    third.set_sent(5);
    handle_sent(handle, &third);
    assert!(Arc::ptr_eq(&found(&view).unwrap().0, &third));
    assert!(first.unheld.load(Relaxed));
    assert!(second.unheld.load(Relaxed));
    assert!(!third.unheld.load(Relaxed));
    // Sent again: nothing waits for it.
    handle_sent(handle, &third);
    assert!(Arc::ptr_eq(&found(&view).unwrap().0, &third));
    // A texture already sent replaces the entry at once.
    let fourth = enter(handle, key, 0);
    let fifth = {
        let shape = handle_shape(&key, 0).unwrap();
        let h = RegistryTexture::unhosted(&shape);
        h.set_sent(6);
        handle_shows(handle, key, 0, shape, h.clone());
        h
    };
    assert!(Arc::ptr_eq(&found(&view).unwrap().0, &fifth));
    assert!(fourth.unheld.load(Relaxed));
    assert!(third.unheld.load(Relaxed));
    // The release takes the entry and those waiting.
    let sixth = enter(handle, key, 0);
    handle_released(handle);
    assert!(fifth.unheld.load(Relaxed));
    assert!(sixth.unheld.load(Relaxed));
    assert_eq!(found(&view).err(), Some(NoTexture::HandleUnfilled));
}

#[test]
fn one_texture_held_by_two_handles() {
    let _one = serial();
    let key = tex2d(64, 64, 1, 7, RGBA8);
    let (a, b) = (crate::mips::HANDLE | 0x7400, crate::mips::HANDLE | 0x7401);
    let shape = handle_shape(&key, 0).unwrap();
    let hosted = RegistryTexture::unhosted(&shape);
    hosted.set_sent(1);
    handle_shows(a, key, 0, shape.clone(), hosted.clone());
    handle_shows(b, key, 0, shape.clone(), hosted.clone());
    handle_released(a);
    assert!(!hosted.unheld.load(Relaxed));
    handle_released(b);
    assert!(hosted.unheld.load(Relaxed));
    // Back under a handle: in the registry again.
    handle_shows(a, key, 0, shape, hosted.clone());
    assert!(!hosted.unheld.load(Relaxed));
    handle_released(a);
    assert!(hosted.unheld.load(Relaxed));
}

#[test]
fn textures_placed_in_a_range() {
    let _one = serial();
    let key = tex2d(64, 64, 1, 1, RGBA8);
    let size = handle_shape(&key, 0).unwrap().read_span() as u64;
    assert!(size > 0);
    let base = 0x7500_0000u64;
    assert_eq!(placed_in(base, 0x10_0000), (0, 0, 0));
    // Three textures: two that touch, one apart.
    enter(base, key, 0);
    enter(base + size, key, 0);
    enter(base + 0x8_0000, key, 0);
    let pages = |start: u64, end: u64| (end & !0xFFF).saturating_sub((start + 0xFFF) & !0xFFF);
    let (n, bytes, whole_pages) = placed_in(base, 0x10_0000);
    assert_eq!((n, bytes), (3, 3 * size));
    assert_eq!(
        whole_pages,
        pages(base, base + 2 * size) + pages(base + 0x8_0000, base + 0x8_0000 + size)
    );
    // The range's end is open.
    assert_eq!(placed_in(base, size).0, 1);
    assert_eq!(placed_in(base + 1, size).0, 1);
    released(base as usize, 0x10_0000);
    assert_eq!(placed_in(base, 0x10_0000), (0, 0, 0));
}

// ---------------------------------------------------------------- slot holds

#[test]
fn a_slot_that_showed_nothing_waits_for_the_copy() {
    let _one = serial();
    let key = tex2d(128, 128, 1, 8, RGBA8);
    let at = 0x7600_0000;
    let slot = 0x7600_0001;
    let record = 0xAA01;
    let hosted = enter(at, key, 0);
    let view = pv(key, view_at(RGBA8, 4, 0, u32::MAX, at));
    // No copy sent: the slot is held as it is.
    assert!(matches!(hold(slot, record, &view, false), Hold::Stay));
    assert!(!linger_over(slot));
    assert!(slots_showing(at).is_empty());
    // A bind finds it held as long as nothing is due.
    assert!(matches!(hold(slot, record, &view, true), Hold::Stay));
    assert!(held_slots_due().is_empty() || !held_slots_due().contains(&slot));
    // Copied ahead of every reader: due, then made of it.
    hosted.set_sent(1);
    assert!(held_slots_due().contains(&slot));
    match hold(slot, record, &view, false) {
        Hold::MakeNow(Some(m), f) => {
            assert_eq!(m.class, Showed::Nothing);
            assert_eq!(m.early, None);
            assert!(Arc::ptr_eq(&f.take().unwrap().0, &hosted));
        }
        _ => panic!("made"),
    }
    assert_eq!(slots_showing(at), vec![slot]);
    assert!(!linger_over(slot));
    // Made again from the same record: the same texture.
    match hold(slot, record, &view, false) {
        Hold::MakeNow(Some(m), _) => assert_eq!(m.class, Showed::SameTexture),
        _ => panic!("made"),
    }
    not_shown(slot);
    assert!(slots_showing(at).is_empty());
    assert!(linger_over(slot));
    handle_released(at);
}

#[test]
fn a_slot_is_made_at_once_when_the_copy_ran() {
    let _one = serial();
    let key = tex2d(128, 128, 1, 8, RGBA8);
    let at = 0x7700_0000;
    let slot = 0x7700_0001;
    let hosted = enter(at, key, 0);
    hosted.set_sent(1);
    let view = pv(key, view_at(RGBA8, 4, 0, u32::MAX, at));
    match hold(slot, 1, &view, false) {
        Hold::MakeNow(Some(m), f) => {
            assert_eq!((m.class, m.early), (Showed::Nothing, None));
            assert!(f.take().is_ok());
        }
        _ => panic!("made"),
    }
    // A record of no texture: made null, noted as showing nothing.
    let none = pv(key, view_at(RGBA8, 4, 0, u32::MAX, 0x7700_8000));
    match hold(slot, 2, &none, false) {
        Hold::MakeNow(None, f) => assert_eq!(f.take().err(), Some(NoTexture::NothingThere)),
        _ => panic!("made null"),
    }
    assert!(slots_showing(at).is_empty());
    // A view that is not placed.
    assert!(matches!(
        hold(slot, 3, &View::Shader(0, None), false),
        Hold::MakeNow(None, _)
    ));
    handle_released(at);
}

#[test]
fn a_slot_keeps_its_texture_across_a_level_swap() {
    let _one = serial();
    let key = tex2d(256, 256, 1, 9, RGBA8);
    let at = 0x7800_0000;
    let slot = 0x7800_0001;
    let old = enter(at, key, 2);
    old.set_sent(1);
    let old_view = pv(key, view_at(RGBA8, 4, 2, u32::MAX, at));
    slot_writing(slot, 10);
    assert!(matches!(
        hold(slot, 10, &old_view, false),
        Hold::MakeNow(Some(_), _)
    ));
    // A texture of the handle not sent yet waits: makings show the old.
    let waiting = enter(at, key, 0);
    let new_view = pv(key, view_at(RGBA8, 4, 0, u32::MAX, at));
    assert!(Arc::ptr_eq(&found(&new_view).unwrap().0, &old));
    slot_writing(slot, 11);
    match hold(slot, 11, &new_view, false) {
        Hold::MakeNow(Some(m), f) => {
            assert_eq!(m.class, Showed::SameTexture);
            assert!(Arc::ptr_eq(&f.take().unwrap().0, &old));
        }
        _ => panic!("made of the old texture"),
    }
    // Released and placed again at other levels: the slot lingers on the
    // old texture, and the new one is held until its copy runs first.
    released(at as usize, 0x1000);
    assert!(waiting.unheld.load(Relaxed));
    let new = enter(at, key, 0);
    assert!(Arc::ptr_eq(&found(&new_view).unwrap().0, &new));
    assert!(matches!(hold(slot, 11, &new_view, false), Hold::Stay));
    assert!(!held_slots_due().contains(&slot));
    new.set_sent(1);
    assert!(held_slots_due().contains(&slot));
    match hold(slot, 11, &new_view, false) {
        Hold::MakeNow(Some(m), _) => assert_eq!(m.class, Showed::SameAddress),
        _ => panic!("flipped"),
    }
    assert_eq!(slots_showing(at), vec![slot]);
    // At another address, the same texture at other levels: moved.
    let elsewhere = at + 0x10_0000;
    let moved = enter(elsewhere, key, 3);
    released(at as usize, 0x1000);
    slot_writing(slot, 12);
    let moved_view = pv(key, view_at(RGBA8, 4, 3, u32::MAX, elsewhere));
    assert!(matches!(hold(slot, 12, &moved_view, false), Hold::Stay));
    moved.set_sent(1);
    // Until the drain marks it due the hold stands, copy or not.
    assert!(matches!(hold(slot, 12, &moved_view, true), Hold::Stay));
    assert!(held_slots_due().contains(&slot));
    match hold(slot, 12, &moved_view, false) {
        Hold::MakeNow(Some(m), _) => assert_eq!(m.class, Showed::Moved),
        _ => panic!("flipped"),
    }
    handle_released(elsewhere);
    not_shown(slot);
    let _ = take_for_submission();
}

#[test]
fn a_placed_level_swap_is_held_until_its_copy() {
    let _one = serial();
    if crate::host::host().is_none() {
        return;
    }
    let _ = take_for_submission();
    let key = tex2d(256, 256, 1, 9, RGBA8);
    let size = crate::resource::placed_layout(&key).unwrap().size as usize;
    let at = title_memory(size);
    let slot = 0x7810_0001;
    let v2 = pv(key, view_at(RGBA8, 4, 2, u32::MAX, at));
    placed(&v2);
    let old = found(&v2).unwrap().0;
    let d = take_for_submission().expect("its upload");
    for u in &d.copies {
        u.target.set_sent(1);
    }
    slot_writing(slot, 70);
    assert!(matches!(
        hold(slot, 70, &v2, false),
        Hold::MakeNow(Some(_), _)
    ));
    // The title rewrites its own slot to more levels.
    let v0 = pv(key, view_at(RGBA8, 4, 0, u32::MAX, at));
    placed(&v0);
    let new = found(&v0).unwrap().0;
    assert!(!Arc::ptr_eq(&new, &old));
    slot_writing(slot, 71);
    assert!(matches!(hold(slot, 71, &v0, false), Hold::Stay));
    assert!(held_slots_due().iter().all(|&h| h != slot) || old.unheld.load(Relaxed));
    let d = take_for_submission().expect("the new upload");
    assert_eq!(d.copies.len(), 1);
    assert!(Arc::ptr_eq(&d.copies[0].target, &new));
    new.set_sent(1);
    assert!(held_slots_due().contains(&slot));
    match hold(slot, 71, &v0, false) {
        Hold::MakeNow(Some(m), f) => {
            assert_eq!(m.class, Showed::SameAddress);
            assert!(Arc::ptr_eq(&f.take().unwrap().0, &new));
        }
        _ => panic!("flipped"),
    }
    released(at as usize, size);
    not_shown(slot);
    let _ = take_for_submission();
}

#[test]
fn a_copied_record_is_made_at_once() {
    let _one = serial();
    let key = tex2d(256, 256, 1, 9, RGBA8);
    let (a, b) = (0x7900_0000u64, 0x7900_4000_0000u64);
    let slot = 0x7900_0001;
    let first = enter(a, key, 1);
    first.set_sent(1);
    slot_writing(slot, 20);
    assert!(matches!(
        hold(slot, 20, &pv(key, view_at(RGBA8, 4, 1, u32::MAX, a)), false),
        Hold::MakeNow(Some(_), _)
    ));
    // A record copied into the slot (not its own), of the same texture at
    // other levels elsewhere: made at once.
    let _second = enter(b, key, 2);
    match hold(slot, 21, &pv(key, view_at(RGBA8, 4, 2, u32::MAX, b)), false) {
        Hold::MakeNow(Some(m), _) => assert_eq!(m.class, Showed::CopiedRecord),
        _ => panic!("made"),
    }
    assert_eq!(slots_showing(b), vec![slot]);
    assert!(slots_showing(a).is_empty());
    handle_released(a);
    handle_released(b);
    not_shown(slot);
}

#[test]
fn a_released_texture_lingers_in_its_slots() {
    let _one = serial();
    let key = tex2d(128, 128, 1, 8, RGBA8);
    let at = 0x7A00_0000;
    let slot = 0x7A00_0001;
    let hosted = enter(at, key, 0);
    hosted.set_sent(1);
    let view = pv(key, view_at(RGBA8, 4, 0, u32::MAX, at));
    assert!(matches!(
        hold(slot, 30, &view, false),
        Hold::MakeNow(Some(_), _)
    ));
    released(at as usize, 0x1000);
    assert!(slots_showing(at).is_empty());
    assert!(hosted.unheld.load(Relaxed));
    // Its slot goes to the drain to be made null, then lingers.
    let drained = take_for_submission().expect("the release's unbind");
    assert!(
        drained
            .slots_to_null
            .iter()
            .any(|(h, t)| *h == slot && Arc::ptr_eq(t, &hosted))
    );
    // A record with no texture yet keeps the released one.
    assert!(matches!(hold(slot, 30, &view, false), Hold::Stay));
    // Lingering until the lists and two frames are over.
    linger(slot, hosted.clone(), u64::MAX);
    assert!(lingers_expired(0).is_empty());
    assert!(linger_over(slot));
    // A record with a texture of another description: made at once.
    let other_key = tex2d(64, 64, 1, 7, RGBA8);
    let other = enter(at, other_key, 0);
    other.set_sent(1);
    let other_view = pv(other_key, view_at(RGBA8, 4, 0, u32::MAX, at));
    // A record that is not the slot's own (copied into it): made at once.
    match hold(slot, 31, &other_view, false) {
        Hold::MakeNow(Some(m), _) => assert_eq!(m.class, Showed::CopiedRecord),
        _ => panic!("made"),
    }
    // The slot's own record of another texture: made at once.
    slot_writing(slot, 32);
    match hold(slot, 32, &other_view, false) {
        Hold::MakeNow(Some(m), _) => assert_eq!(m.class, Showed::SameTexture),
        _ => panic!("made"),
    }
    assert!(!linger_over(slot));
    handle_released(at);
    not_shown(slot);
    let _ = take_for_submission();
}

#[test]
fn holds_end_when_given_up() {
    let _one = serial();
    let key = tex2d(128, 128, 1, 8, RGBA8);
    let at = 0x7B00_0000;
    let (s1, s2, s3) = (0x7B00_0001, 0x7B00_0002, 0x7B00_0003);
    let hosted = enter(at, key, 0);
    let view = pv(key, view_at(RGBA8, 4, 0, u32::MAX, at));
    for s in [s1, s2, s3] {
        assert!(matches!(hold(s, 40, &view, false), Hold::Stay));
    }
    // The record written back to the view shown.
    record_as_made(s1);
    assert!(linger_over(s1));
    // A record of a view not the registry's.
    not_held(s2);
    assert!(linger_over(s2));
    // The drain could not make a due slot.
    tried(s3);
    assert!(!linger_over(s3), "not due yet: still held");
    hosted.set_sent(1);
    assert!(held_slots_due().contains(&s3));
    tried(s3);
    assert!(linger_over(s3));
    // A texture that left the registry makes its held slots due.
    let s4 = 0x7B00_0004;
    let other = enter(at + 0x1_0000, key, 0);
    assert!(matches!(
        hold(
            s4,
            41,
            &pv(key, view_at(RGBA8, 4, 0, u32::MAX, at + 0x1_0000)),
            false
        ),
        Hold::Stay
    ));
    assert!(!held_slots_due().contains(&s4));
    handle_released(at + 0x1_0000);
    assert!(other.unheld.load(Relaxed));
    assert!(held_slots_due().contains(&s4));
    // Then made from a record with no texture: null, hold given up.
    assert!(matches!(
        hold(
            s4,
            41,
            &pv(key, view_at(RGBA8, 4, 0, u32::MAX, at + 0x1_0000)),
            false
        ),
        Hold::MakeNow(None, _)
    ));
    assert!(linger_over(s4));
    handle_released(at);
}

#[test]
fn a_freed_slot_keeps_what_it_showed_until_returned() {
    let _one = serial();
    let key = tex2d(128, 128, 1, 8, RGBA8);
    let at = 0x7C00_0000;
    let slot = 0x7C00_0001;
    let hosted = enter(at, key, 0);
    hosted.set_sent(1);
    let view = pv(key, view_at(RGBA8, 4, 0, u32::MAX, at));
    assert!(!freed_held(slot, None, false));
    assert!(matches!(
        hold(slot, 50, &view, false),
        Hold::MakeNow(Some(_), _)
    ));
    slot_freed(slot);
    assert!(slots_showing(at).is_empty());
    assert!(freed_held(slot, None, false));
    assert!(freed_held(slot, None, true));
    assert!(!linger_over(slot));
    // The pool gives it back: the hold ends.
    slot_returning(slot);
    assert!(!freed_held(slot, None, false));
    assert!(linger_over(slot));
    // A view written while held ends the hold too.
    assert!(matches!(
        hold(slot, 51, &view, false),
        Hold::MakeNow(Some(_), _)
    ));
    slot_freed(slot);
    assert!(freed_held(slot, None, false));
    assert!(!freed_held(slot, Some(&view), false));
    assert!(!freed_held(slot, None, false));
    // A slot that showed nothing is not held at its free.
    let empty = 0x7C00_0002;
    slot_freed(empty);
    assert!(!freed_held(empty, None, false));
    slot_returning(empty);
    // The drain is told to unbind what freed slots showed.
    let drained = take_for_submission().expect("unbinds");
    assert!(
        drained
            .slots_to_null
            .iter()
            .filter(|(h, _)| *h == slot)
            .count()
            >= 1
    );
    handle_released(at);
    let _ = take_for_submission();
}

#[test]
fn a_freed_slot_stops_being_held_for_its_record() {
    let _one = serial();
    let key = tex2d(128, 128, 1, 8, RGBA8);
    let at = 0x7D00_0000;
    let slot = 0x7D00_0001;
    let _hosted = enter(at, key, 0);
    let view = pv(key, view_at(RGBA8, 4, 0, u32::MAX, at));
    slot_writing(slot, 60);
    assert!(matches!(hold(slot, 60, &view, false), Hold::Stay));
    slot_freed(slot);
    // The hold for the record is over (the slot showed nothing: no freed hold).
    assert!(!freed_held(slot, None, false));
    assert!(linger_over(slot));
    handle_released(at);
    let _ = take_for_submission();
}

// --------------------------------------------------------------- the drain

#[test]
fn a_drain_takes_what_waits() {
    let _one = serial();
    let _ = take_for_submission();
    assert!(take_for_submission().is_none());
    slot_written(0x7E00_0001);
    slot_written(0x7E00_0002);
    let d = take_for_submission().expect("the slots written");
    assert_eq!(d.slots_to_make, vec![0x7E00_0001, 0x7E00_0002]);
    assert!(d.copies.is_empty() && d.slots_to_null.is_empty());
    assert!(take_for_submission().is_none());
    assert!(object_uploads_waiting().is_empty());
    assert_eq!(resting_shader_read(), SHADER_READ);
}

#[test]
fn a_hosted_texture_bookkeeping() {
    let key = tex2d(64, 64, 1, 7, RGBA8);
    let shape = handle_shape(&key, 0).unwrap();
    let h = RegistryTexture::unhosted(&shape);
    assert!(!h.has_drained());
    assert!(h.created_texture().is_none() && h.bytes().is_none() && !h.refused_memory());
    assert_eq!(h.resting_state(), SHADER_READ);
    assert_eq!(h.host_description().MipLevels, 7);
    assert!(!h.copied_before_any_reader());
    h.mark_drained();
    assert!(h.has_drained());
    assert!(!h.copied_before_any_reader());
    h.set_sent(3);
    h.set_sent(9);
    assert_eq!(h.sent_in.load(Relaxed), 3);
    // Entered twice, left twice.
    h.enter();
    h.enter();
    h.leave();
    assert!(!h.unheld.load(Relaxed));
    h.leave();
    assert!(h.unheld.load(Relaxed));
    h.leave();
    assert!(h.unheld.load(Relaxed));
    h.enter();
    assert!(!h.unheld.load(Relaxed));
}

#[test]
fn takes_placed_texture_views_only() {
    let key = tex2d(64, 64, 1, 7, RGBA8);
    assert!(takes(&pv(key, view_at(RGBA8, 4, 0, 1, 0x7F00_0000))));
    assert!(takes(&pv(
        key,
        view_at(RGBA8, 4, 0, 1, crate::mips::HANDLE | 5)
    )));
    let mut buffer = key;
    buffer[0] = 1;
    assert!(!takes(&pv(buffer, view_at(RGBA8, 4, 0, 1, 0x7F00_0000))));
    assert!(!takes(&View::Placed(
        true,
        key,
        view_at(RGBA8, 4, 0, 1, 0x7F00_0000)
    )));
    assert!(!takes(&View::Shader(0, None)));
}

#[test]
fn an_open_map_is_recent_for_two_frames() {
    let mut o = OpenMaps::default();
    assert!(!o.recent(10));
    o.frames.push(10);
    assert!(o.recent(10));
    assert!(o.recent(12));
    assert!(!o.recent(13));
    o.frames.push(5);
    assert!(!o.recent(8));
}

// ------------------------------------------- events with the host's device

/// Title memory for a placed texture: zeroed, never freed.
fn title_memory(len: usize) -> u64 {
    let v = vec![0x5Au8; len].leak();
    v.as_ptr() as u64
}

#[test]
fn placed_views_upload_in_event_order() {
    let _one = serial();
    if crate::host::host().is_none() {
        return;
    }
    let _ = take_for_submission();
    let key = tex2d(128, 128, 1, 8, RGBA8);
    let size = crate::resource::placed_layout(&key).unwrap().size as usize;
    let (a, b) = (title_memory(size), title_memory(size));
    let va = pv(key, view_at(RGBA8, 4, 0, u32::MAX, a));
    let vb = pv(key, view_at(RGBA8, 4, 0, u32::MAX, b));
    placed(&vb);
    placed(&va);
    // The same view again: the entry's own texture filled again.
    let first_b = found(&vb).unwrap().0;
    placed(&vb);
    assert!(Arc::ptr_eq(&found(&vb).unwrap().0, &first_b));
    let d = take_for_submission().expect("three uploads");
    let order: Vec<*const RegistryTexture> =
        d.copies.iter().map(|u| Arc::as_ptr(&u.target)).collect();
    let (ta, tb) = (Arc::as_ptr(&found(&va).unwrap().0), Arc::as_ptr(&first_b));
    assert_eq!(order, vec![tb, ta, tb]);
    for u in &d.copies {
        let (_, copies) = u.copies().expect("bytes read and detiled");
        assert_eq!(copies.len(), 8);
        assert!(u.upload_buffer().is_some());
        // Subresources in order, offsets rising.
        for (i, (sub, f)) in copies.iter().enumerate() {
            assert_eq!(*sub, i as u32);
            if let Some(before) = i.checked_sub(1) {
                assert!(f.Offset > copies[before].1.Offset);
            }
        }
    }
    // Another first level at the same address: another texture.
    placed(&pv(key, view_at(RGBA8, 4, 2, u32::MAX, b)));
    let levels = found(&pv(key, view_at(RGBA8, 4, 2, u32::MAX, b)))
        .unwrap()
        .0;
    assert!(!Arc::ptr_eq(&levels, &first_b));
    assert!(first_b.unheld.load(Relaxed));
    // A release before the drain drops the upload: no copy, only the move.
    released(b as usize, size);
    let d = take_for_submission().expect("the dropped upload");
    assert_eq!(d.copies.len(), 1);
    assert!(d.copies[0].copies().is_none());
    assert!(Arc::ptr_eq(&d.copies[0].target, &levels));
    assert_eq!(found(&vb).err(), Some(NoTexture::NothingThere));
    // A view of address 0 or of a handle makes no entry.
    placed(&pv(key, view_at(RGBA8, 4, 0, u32::MAX, 0)));
    placed(&pv(
        key,
        view_at(RGBA8, 4, 0, u32::MAX, crate::mips::HANDLE | 0x7F10),
    ));
    assert!(take_for_submission().is_none());
    released(a as usize, size);
    let _ = take_for_submission();
}

#[test]
fn our_writes_upload_again() {
    let _one = serial();
    if crate::host::host().is_none() {
        return;
    }
    let _ = take_for_submission();
    let key = tex2d(64, 64, 1, 7, RGBA8);
    let size = crate::resource::placed_layout(&key).unwrap().size as usize;
    let a = title_memory(size);
    let v = pv(key, view_at(RGBA8, 4, 0, u32::MAX, a));
    placed(&v);
    let _ = take_for_submission().expect("its upload");
    ours(a as usize + 16, 4);
    let d = take_for_submission().expect("uploaded again");
    assert_eq!(d.copies.len(), 1);
    assert!(Arc::ptr_eq(&d.copies[0].target, &found(&v).unwrap().0));
    ours(a as usize + size + 0x10_0000, 4);
    assert!(take_for_submission().is_none());
    released(a as usize, size);
    let _ = take_for_submission();
}

// ------------------------------------------- mip streaming counts (diagnostics)

/// Fake title memory for the mip counts: every global and record they read.
#[cfg(feature = "diagnostics")]
#[repr(C, align(16))]
struct MipTitle {
    slots_ptr: u64,
    slots: [[u8; 16]; 8],
    classes: [[u8; 56]; 4],
    limits: [u32; 3],
    starved: u8,
    pressure: u8,
    reserve: u64,
    used: u64,
    budget: u64,
    step: u32,
    view: [u32; 3],
    scales: [f32; 4],
    mip_bias: f32,
    motion: [u8; 0x40],
    texinfo: [u8; 16],
    texture: [u8; 0x50],
    job: [u8; 0xA0],
}

#[cfg(feature = "diagnostics")]
#[test]
fn mip_streaming_counts() {
    use super::mips::{self, tally};
    let t: &'static mut MipTitle = Box::leak(Box::new(unsafe { std::mem::zeroed::<MipTitle>() }));
    t.slots_ptr = t.slots.as_ptr() as u64;
    let index = 3u16;
    t.texinfo[6..8].copy_from_slice(&index.to_le_bytes());
    let texture = t.texture.as_ptr() as u64;
    t.slots[3][..8].copy_from_slice(&texture.to_le_bytes());
    t.slots[3][12] = 0; // requested
    t.slots[3][13] = 2; // last queued
    t.texture[0x38..0x3A].copy_from_slice(&512u16.to_le_bytes());
    t.texture[0x3A..0x3C].copy_from_slice(&256u16.to_le_bytes());
    t.texture[0x3F] = 77;
    t.texture[0x42] = 10;
    // Class 1: (word +4 >> 24) & 7 = 3 levels already.
    t.classes[1][4..8].copy_from_slice(&(3u32 << 24).to_le_bytes());
    t.limits = [4, 8, 100];
    t.starved = 1;
    t.step = 16;
    t.motion[0x10..0x14].copy_from_slice(&2.5f32.to_le_bytes());
    t.motion[0x1D] = 1;
    t.motion[0x30..0x34].copy_from_slice(&2.0f32.to_le_bytes());
    let base = std::ptr::from_ref::<MipTitle>(t) as usize;
    let at = |field: *const u8| field as usize;
    mips::hooked(mips::StreamGlobals {
        mip_slots: at(std::ptr::from_ref(&t.slots_ptr).cast()),
        class_table: at(t.classes.as_ptr().cast()),
        job_limits: at(t.limits.as_ptr().cast()),
        starved_flag: at(std::ptr::from_ref(&t.starved)),
        pressure_flag: at(std::ptr::from_ref(&t.pressure)),
        pressure_reserve: at(std::ptr::from_ref(&t.reserve).cast()),
        pool_used: at(std::ptr::from_ref(&t.used).cast()),
        pool_budget: at(std::ptr::from_ref(&t.budget).cast()),
        frame_step: at(std::ptr::from_ref(&t.step).cast()),
        viewport: at(t.view.as_ptr().cast()),
        view_scales: at(t.scales.as_ptr().cast()),
        sampler_bias: at(std::ptr::from_ref(&t.mip_bias).cast()),
        motion_state: at(t.motion.as_ptr()),
    });
    let _ = base;
    let texinfo = t.texinfo.as_ptr() as usize;
    let job = t.job.as_ptr() as usize;
    let set_job = |t: &mut MipTitle, fresh: u32, entries: u32, pages: u32| {
        t.job[0x90..0x94].copy_from_slice(&fresh.to_le_bytes());
        t.job[0x70..0x74].copy_from_slice(&entries.to_le_bytes());
        t.job[0x74..0x78].copy_from_slice(&pages.to_le_bytes());
    };

    // Asks.
    assert_eq!(mips::queued(texinfo), 2);
    mips::asked(texinfo, 5, mips::queued(texinfo), 0);
    mips::asked(texinfo, 1, 2, 1);
    mips::asked(texinfo, 2, 2, 7);
    let asks = [
        "asked",
        "added",
        "ask_pages",
        "ask_ring",
        "ask_more",
        "ask_fewer",
    ]
    .map(tally);
    assert_eq!(asks, [3, 1, 1, 1, 1, 1]);

    // Eligibility refusals, by the first limit that holds.
    mips::eligible(1, index, job, 4, false, true);
    mips::eligible(1, index, job, 4, true, false);
    set_job(t, 4, 0, 0);
    mips::eligible(1, index, job, 4, false, false); // nothing requested: fresh
    t.slots[3][12] = 2;
    mips::eligible(1, index, job, 2, false, false); // 3 levels >= target 2: fresh
    mips::eligible(1, index, job, 4, false, false); // fewer than asked: past fresh
    set_job(t, 0, 8, 0);
    mips::eligible(1, index, job, 4, false, false); // entries at the limit
    set_job(t, 0, 0, 100);
    mips::eligible(1, index, job, 4, false, false); // pages at the limit: not over
    set_job(t, 0, 0, 101);
    mips::eligible(1, index, job, 4, false, false); // pages over the limit
    let refusals = [
        "eligible",
        "refused_fresh",
        "refused_entries",
        "refused_pages",
        "refused_one_job",
        "refused_forced",
    ]
    .map(tally);
    assert_eq!(refusals, [8, 2, 1, 1, 2, 1]);

    // Swap-ins: the first is no change; a load then a drop within the
    // window is a reversal.
    mips::swapped(texinfo, 4);
    mips::swapped(texinfo, 6);
    mips::swapped(texinfo, 3);
    mips::swapped(texinfo, 3);
    mips::swapped(texinfo, 5);
    let swaps = ["loads", "drops", "same", "reversals"].map(tally);
    assert_eq!(swaps, [2, 1, 2, 2]);

    // Budget lowering.
    mips::lowered(0, 5);
    mips::lowered(-10, 4);
    mips::lowered(6, -3);
    assert_eq!(
        ["lower_calls", "lower_shortfall", "lower_saved"].map(tally),
        [2, 16, 7]
    );

    // Handle releases inside and outside the expiry.
    mips::expiring(true);
    mips::expiring(true);
    mips::handle_released_seen();
    mips::expiring(false);
    mips::handle_released_seen();
    mips::expiring(false);
    mips::expiring(false);
    mips::handle_released_seen();
    mips::stream_record_made();
    assert_eq!(
        ["expired", "released_elsewhere", "records_made"].map(tally),
        [2, 1, 1]
    );

    // Band changes: 4 is none, the coarsest.
    mips::band_set(4, 0);
    mips::band_set(3, 1);
    mips::band_set(2, 2);
    mips::band_set(5, 4);
    mips::band_set(1, 7);
    assert_eq!(["band_finer", "band_coarser"].map(tally), [1, 2]);

    // A frame sampled.
    mips::sample_frame();
    t.starved = 0;
    t.pressure = 1;
    mips::sample_frame();
    assert_eq!(
        ["frames", "starved_frames", "pressure_frames"].map(tally),
        [2, 1, 1]
    );

    // The report takes the counts.
    mips::report(1.0);
    for name in [
        "asked",
        "refused_fresh",
        "loads",
        "reversals",
        "lower_saved",
        "expired",
        "band_finer",
        "frames",
    ] {
        assert_eq!(tally(name), 0, "{name} after the report");
    }
}

#[test]
fn views_clamp_to_first_populated_mip_level_until_top_mips_arrive() {
    let _one = serial();
    let key = tex2d(512, 512, 1, 10, RGBA8);
    let at = 0x7A40_0000u64;
    let hosted = enter(at, key, 0);

    // Before any populated mip mask is recorded, view starts cleanly at requested level 0.
    let (_, words0) = found(&pv(key, view_at(RGBA8, 4, 0, u32::MAX, at))).expect("entry");
    assert_eq!((words0[4], words0[5]), (0, u32::MAX));

    // Only lower mips 3..10 have landed so far: views clamp MostDetailedMip to 3
    // instead of sampling uninitialized black top mips 0..2!
    hosted.record_filled_range(3, 7);
    assert_eq!(hosted.first_populated_level(0), 3);
    let (_, words_partial) = found(&pv(key, view_at(RGBA8, 4, 0, u32::MAX, at))).expect("entry");
    assert_eq!((words_partial[4], words_partial[5]), (3, u32::MAX));
    let (_, words_bounded) = found(&pv(key, view_at(RGBA8, 4, 0, 5, at))).expect("entry");
    assert_eq!((words_bounded[4], words_bounded[5]), (3, 2));

    // Once top mips 0..3 arrive, views automatically unlock mip 0 again.
    hosted.record_filled_range(0, 3);
    assert_eq!(hosted.first_populated_level(0), 0);
    let (_, words_full) = found(&pv(key, view_at(RGBA8, 4, 0, u32::MAX, at))).expect("entry");
    assert_eq!((words_full[4], words_full[5]), (0, u32::MAX));

    handle_released(at);
}
