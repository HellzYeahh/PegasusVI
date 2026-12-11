//! Behaviour of the descriptor heaps' bookkeeping that runs without a GPU,
//! written against the code before its rewrite and kept with the same
//! expected values after it: record layouts and their words, the table of
//! views and its generations, the shapes of placed views, the copies of
//! descriptors, and the heaps' handle arithmetic.
//!
//! The table of views and the shapes are shared with every other test of
//! the crate, so these use resource numbers and addresses no other test
//! uses and assert only what holds whatever else runs meanwhile.

use super::heap_registry::{SAMPLERS, SHADER_VISIBLE};
use super::records::{STRIPE_DONE, STRIPES, stripe};
use super::table::{
    CONSTANT, CONSTANT_ADDRESS_BITS, ENDED_LOG, PLACED_ADDRESS_BITS, SHAPE_NUMBERS_KEPT,
    SHAPE_PAGE, SHAPES, Shape, constant_of, constant_words, kind_words, normalize_placed_desc,
    payload, shape_hash, words_for, words_for_placed_normalized,
};
use super::targets::{DSV_TAG, RTV_TAG};
use super::*;

/// Stand-in for a title descriptor slot, with the title's 32-byte
/// alignment.
#[repr(align(32))]
struct FakeSlot([u32; 32]);

impl FakeSlot {
    fn new(fill: u32) -> Box<Self> {
        Box::new(FakeSlot([fill; 32]))
    }
    fn handle(&self) -> u64 {
        self.0.as_ptr() as u64
    }
}

#[test]
fn record_constants_are_as_before() {
    assert_eq!(VIEW_TAG.to_le_bytes(), *b"vVIE");
    assert_eq!(RTV_TAG.to_le_bytes(), *b"vRTV");
    assert_eq!(DSV_TAG.to_le_bytes(), *b"vDSV");
    assert_eq!((KIND_SHIFT, GENERATIONS), (30, (1 << 30) - 1));
    assert_eq!((CONSTANT, PLACED, MIP), (1, 2, 3));
    assert_eq!((CONSTANT_ADDRESS_BITS, PLACED_ADDRESS_BITS), (47, 40));
    assert_eq!(
        (SHAPES, SHAPE_PAGE, SHAPE_NUMBERS_KEPT),
        (1 << 22, 1 << 10, 1 << 9)
    );
    assert_eq!((STRIPES, STRIPE_DONE, READ_SPINS), (512, 1 << 16, 256));
    assert_eq!(ENDED_LOG, 1 << 14);
    assert_eq!((VIEWS_KIND, SAMPLERS, SHADER_VISIBLE), (0, 1, 1));
}

#[test]
fn descriptor_sizes_by_heap_type() {
    assert_eq!(
        [
            increment(0),
            increment(1),
            increment(2),
            increment(3),
            increment(4)
        ],
        [Some(32), Some(16), Some(128), Some(128), None]
    );
    let none = std::ptr::null_mut();
    assert_eq!(
        [0, 1, 2, 3, 4, 99].map(|k| increment_size(none, k)),
        [32, 16, 128, 128, 0, 0]
    );
}

#[test]
fn a_heaps_handles_and_indices() {
    let heap = small_view_heap_for_tests();
    assert_eq!(heap.handle(0), Some(0));
    assert_eq!(heap.handle(3), Some(96));
    assert_eq!(heap.handle(31), Some(992));
    assert_eq!(heap.handle(32), None);
    assert_eq!(heap.index(0), Some(0));
    assert_eq!(heap.index(96), Some(3));
    assert_eq!(heap.index(127), Some(3));
    assert_eq!(heap.index(1023), Some(31));
    assert_eq!(heap.index(1024), None);
    assert_eq!(heap.past_end(), 1024);
    assert!(!heap.samplers());
}

#[test]
fn constant_views_are_named_whole_when_they_fit() {
    assert_eq!(
        constant_words(0x1000, 256),
        Some([0x1000, 1 << 30 | 256 << 15])
    );
    assert_eq!(
        constant_words(0x1234_5678_9abc, 16),
        Some([0x5678_9abc, 1 << 30 | 16 << 15 | 0x1234])
    );
    for (address, size) in [
        (0, 0),
        (0x7fff_ffff_ffff, 1),
        (0x10, 16_383),
        (0x20, 16_384),
        (0x40, 4_194_048),
    ] {
        let [i, generation] = constant_words(address, size).expect("fits");
        assert_eq!(generation >> KIND_SHIFT, CONSTANT);
        assert_eq!(
            constant_of(i, generation),
            View::Constant(address, size),
            "{address:#x} {size}"
        );
    }
    assert_eq!(constant_words(1 << 47, 16), None, "an address past 47 bits");
    assert_eq!(constant_words(0, 16_385), None, "past 16 KiB and off 256");
    assert_eq!(constant_words(0, 4_194_304), None, "4 MiB");
    // In the words: the payload beside its kind.
    assert_eq!(
        kind_words(PLACED, 0x3_1234_5678_9abc),
        [0x5678_9abc, 2 << 30 | 0x3_1234]
    );
    assert_eq!(payload(0x5678_9abc, 2 << 30 | 0x3_1234), 0x3_1234_5678_9abc);
    assert_eq!(
        placed_address(0x5678_9abc, 2 << 30 | 0x3_1234),
        Some(0x34_5678_9abc)
    );
    assert_eq!(placed_address(0x5678_9abc, 1 << 30 | 0x3_1234), None);
    assert_eq!(placed_address(1, 0), None);
}

#[test]
fn placed_descriptions_keep_only_the_words_their_dimension_uses() {
    let all = [0xffff_ffffu32; 16];
    let kept = |unordered: bool, dimension: u32| {
        let mut desc = all;
        desc[1] = dimension;
        let out = normalize_placed_desc(unordered, &desc);
        assert_eq!(
            (out[10], out[11]),
            (0xffff_ffff, 0xffff_ffff),
            "the address stays"
        );
        assert_eq!(&out[12..], &[0; 4], "console words go");
        out[..10]
            .iter()
            .map(|&w| u32::from(w != 0))
            .fold(0u32, |bits, w| bits << 1 | w)
    };
    // Bits from word 0 (high) to word 9 (low); word 1 is the dimension.
    let srv: Vec<u32> = (0..13).map(|d| kept(false, d)).collect();
    assert_eq!(
        srv,
        [
            0b1010111111,
            0b1110111110,
            0b1110111000,
            0b1110111110,
            0b1110111100,
            0b1110111111,
            0b1110000000,
            0b1110110000,
            0b1110111000,
            0b1110111000,
            0b1110111110,
            0b1110110000,
            0b1110111111,
        ]
    );
    let uav: Vec<u32> = (0..10).map(|d| kept(true, d)).collect();
    assert_eq!(
        uav,
        [
            0b1011111111,
            0b1111111110,
            0b1110000000,
            0b1111100000,
            0b1111000000,
            0b1111110000,
            0b1111111111,
            0b1111111111,
            0b1111100000,
            0b1111111111,
        ]
    );
}

#[test]
fn shape_hashes_are_fixed() {
    let mut shape_words = [0u32; 14];
    shape_words[0] = 3;
    shape_words[4] = 256;
    let shape: Shape = (false, shape_words, [7; 14]);
    let other: Shape = (true, shape_words, [7; 14]);
    assert_eq!(
        shape_hash(&(false, [0; 14], [0; 14])),
        0x2e88_250d_12d9_5a7f
    );
    assert_eq!(shape_hash(&shape), 0x638a_981a_94a7_5c3c);
    assert_eq!(shape_hash(&other), 0xa8aa_f5af_66b5_8326);
}

/// A placed view of a unique shape (its width), at `address`.
fn placed_view(unordered: bool, width: u32, address: u64) -> View {
    let mut shape_words = [0u32; 14];
    shape_words[0] = 1;
    shape_words[4] = width;
    let mut desc = [0u32; 16];
    desc[0] = 39;
    desc[1] = 1;
    desc[6] = width / 4;
    desc[8] = 1;
    desc[10] = address as u32;
    desc[11] = (address >> 32) as u32;
    View::Placed(unordered, shape_words, desc)
}

#[test]
fn placed_views_are_named_by_shape_and_address() {
    let at = 0x77_1234_5670;
    let view = placed_view(false, 0x7e1_0000, at);
    let [i, generation] = words_for(view.clone());
    assert_eq!(generation >> KIND_SHIFT, PLACED);
    assert_eq!(placed_address(i, generation), Some(at));
    let normalized = match &view {
        View::Placed(u, r, d) => View::Placed(
            *u,
            crate::resource::placed_desc_key(r),
            normalize_placed_desc(*u, d),
        ),
        _ => unreachable!(),
    };
    assert_eq!(view_at(i, generation), Some(normalized.clone()));
    // The same shape elsewhere: the same number.
    let [i2, generation2] = words_for(placed_view(false, 0x7e1_0000, at + 0x100));
    assert_eq!(
        generation2, generation,
        "same shape, same high address bits"
    );
    assert_eq!(i2, i + 0x100);
    assert_eq!(words_for_placed_normalized(&normalized), [i, generation]);
    // Unordered is another shape.
    let [_, unordered] = words_for(placed_view(true, 0x7e1_0000, at));
    assert_ne!(unordered & !(0xff), generation & !(0xff));
    // An address past 40 bits is a table entry.
    let far = placed_view(false, 0x7e1_0000, 1 << 41);
    let [fi, fg] = words_for(far.clone());
    assert_eq!(fg >> KIND_SHIFT, 0);
    assert!(view_at(fi, fg).is_some());
    assert_eq!(words_for(far), [fi, fg], "found again");
}

/// A private, empty table of views, apart from the shared one.
fn empty_views() -> Views {
    Views {
        list: Vec::new(),
        index: Default::default(),
        by_resource: Default::default(),
        free: Vec::new(),
        ownerless: Default::default(),
        shapes_numbered: 0,
    }
}

#[test]
fn table_entries_are_reused_under_a_new_generation() {
    // A local table: the first ownerless view goes when a third comes.
    let mut views = empty_views();
    let big = |n: u64| View::Constant(1 << 50 | n, 256);
    assert_eq!(views.entry_kept(big(1), 2), [0, 1]);
    assert_eq!(views.entry_kept(big(2), 2), [1, 1]);
    assert_eq!(views.entry_kept(big(1), 2), [0, 1], "found again");
    assert_eq!(views.entry_kept(big(3), 2), [2, 1]);
    // The first was let go: its entry is taken again, a generation on.
    assert_eq!(views.entry_kept(big(4), 2), [0, 2]);
    assert_eq!(views.entry_kept(big(5), 2), [1, 2]);
    assert_eq!(
        views.entry_kept(big(1), 0),
        [2, 2],
        "a view let go is made anew"
    );
    // Views of a resource are not ownerless.
    let mut owned = empty_views();
    for n in 1..5 {
        assert_eq!(
            owned.entry_kept(View::Shader(n, None), 1),
            [n as u32 - 1, 1]
        );
    }
    assert_eq!(owned.by_resource.len(), 4);
    assert!(owned.free.is_empty());
}

#[test]
fn a_released_resource_ends_its_views() {
    let resource = 0x7ab0_0001usize;
    let counter = 0x7ab0_0002usize;
    let view = View::Unordered(resource, counter, None);
    let [i, generation] = words_for(view.clone());
    assert_eq!(generation >> KIND_SHIFT, 0);
    assert_eq!(view_at(i, generation), Some(view.clone()));
    assert_eq!(words_for(view.clone()), [i, generation]);
    let before = views_ended();
    forget(resource);
    let after = views_ended();
    assert!(after > before);
    assert_eq!(view_at(i, generation), None, "ended");
    let ended = ended_in(before, after).expect("in the log");
    assert!(ended.contains(&i));
    assert_eq!(ended_in(after, after), Some(Vec::new()));
    assert_eq!(ended_in(after, before), Some(Vec::new()));
    // The counter's release finds nothing more to end there.
    forget(counter);
    let [_, again] = words_for(view.clone());
    assert_ne!(again, 0);
}

#[test]
fn records_are_written_and_read_back() {
    let slot = FakeSlot::new(0xaaaa_aaaa);
    let handle = slot.handle();
    assert!(write_record(handle, View::Constant(0x1000, 256)));
    let head = read_record::<3>(handle);
    assert_eq!(head, [VIEW_TAG, 0x1000, 1 << 30 | 256 << 15]);
    assert_eq!(
        read_record::<8>(handle)[3..],
        [0; 5],
        "a view's slot: five zeros after the record"
    );
    assert_eq!(slot.0[8], 0xaaaa_aaaa, "nothing past 32 bytes");
    assert_eq!(view(handle), Some(View::Constant(0x1000, 256)));
    assert_eq!(entry_at(handle), None, "named whole");
    assert!(
        staged_record(handle).is_none(),
        "constant views are not staged"
    );
    assert_eq!(
        view_from_words(read_record::<8>(handle)),
        Some(View::Constant(0x1000, 256))
    );
    // A sampler: three words.
    let sampler = FakeSlot::new(0xbbbb_bbbb);
    assert!(write_record(sampler.handle(), View::Sampler([5; 13])));
    assert_eq!(
        sampler.0[3], 0xbbbb_bbbb,
        "a sampler's record is three words"
    );
    let [_, si, sg] = read_record::<3>(sampler.handle());
    assert_eq!(sg >> KIND_SHIFT, 0);
    assert_eq!(entry_at(sampler.handle()), Some(si));
    assert_eq!(view(sampler.handle()), Some(View::Sampler([5; 13])));
    // A placed view's record is staged and carries its words.
    let placed = FakeSlot::new(0);
    write_words(placed.handle(), 0x1234, 2 << 30 | 5, Some([1, 2, 3, 4, 5]));
    let record = staged_record(placed.handle()).expect("staged");
    assert_eq!(
        (
            record.view_index,
            record.generation_word,
            record.carried_words
        ),
        (0x1234, 2 << 30 | 5, [1, 2, 3, 4, 5])
    );
    assert!(record_from_words([VIEW_TAG, 1, 1 << 30, 0, 0, 0, 0, 0]).is_none());
    assert!(record_from_words([0, 1, 1, 0, 0, 0, 0, 0]).is_none());
    assert!(record_from_words([VIEW_TAG, 1, 3 << 30, 0, 0, 0, 0, 0]).is_some());
    assert_eq!(
        view_from_words([0, 0x1000, 1 << 30 | 256 << 15, 0, 0, 0, 0, 0]),
        None
    );
    // No slot.
    assert!(!write_record(0, View::Constant(0, 0)));
    assert_eq!(view(0), None);
    assert_eq!(entry_at(0), None);
    // Not a record of ours.
    let foreign = FakeSlot::new(0x1234);
    assert_eq!(view(foreign.handle()), None);
    assert_eq!(entry_at(foreign.handle()), None);
}

#[test]
fn stripes_follow_the_slot_and_mix_upper_bits() {
    let same = |a: u64, b: u64| std::ptr::eq(stripe(a), stripe(b));
    assert!(same(0, 31), "one 32-byte slot");
    assert!(!same(0, 32));
    assert!(same(32, 16_384), "bit 14 mixed into the slot number");
    assert!(!same(0, 32 * 512));
    // A write counts under way, then done.
    let slot = FakeSlot::new(0);
    let word = stripe(slot.handle());
    let guard = writing(slot.handle());
    assert_ne!(
        word.load(std::sync::atomic::Ordering::Relaxed) % STRIPE_DONE,
        0
    );
    drop(guard);
}

#[test]
fn copies_move_whole_descriptors_in_order() {
    // Samplers, 16 bytes each: gather two source ranges into three
    // destination ranges.
    let src = FakeSlot::new(0);
    let dst = FakeSlot::new(0);
    let src_words = src.0.as_ptr() as *mut u32;
    for k in 0..32 {
        // SAFETY: inside the slot.
        unsafe { src_words.add(k).write(k as u32 + 1) };
    }
    let s = src.handle();
    let d = dst.handle();
    let src_starts = [s, s + 64];
    let src_sizes = [2u32, 2];
    let dst_starts = [d + 16, d + 64, d + 96];
    let dst_sizes = [1u32, 2, 4];
    copy(
        std::ptr::null_mut(),
        3,
        dst_starts.as_ptr(),
        dst_sizes.as_ptr(),
        2,
        src_starts.as_ptr(),
        src_sizes.as_ptr(),
        1,
    );
    let sampler = |at: usize| dst.0[at * 4];
    assert_eq!(
        [
            sampler(0),
            sampler(1),
            sampler(2),
            sampler(3),
            sampler(4),
            sampler(5),
            sampler(6)
        ],
        [0, 1, 0, 0, 5, 17, 21]
    );
    // Null sizes: one descriptor per range.
    let dst2 = FakeSlot::new(0);
    let starts = [dst2.handle() + 32];
    copy(
        std::ptr::null_mut(),
        1,
        starts.as_ptr(),
        std::ptr::null(),
        1,
        [s + 16].as_ptr(),
        std::ptr::null(),
        1,
    );
    assert_eq!(dst2.0[8], 5);
    assert_eq!(dst2.0[12], 0);
    // An unknown kind or no starts: nothing.
    copy(
        std::ptr::null_mut(),
        1,
        starts.as_ptr(),
        std::ptr::null(),
        1,
        [s].as_ptr(),
        std::ptr::null(),
        9,
    );
    copy(
        std::ptr::null_mut(),
        1,
        std::ptr::null(),
        std::ptr::null(),
        1,
        [s].as_ptr(),
        std::ptr::null(),
        1,
    );
    assert_eq!(dst2.0[8], 5);
    // Overlapping ranges copy as a whole range would.
    let ring = FakeSlot::new(0);
    let words = ring.0.as_ptr() as *mut u32;
    for k in 0..32 {
        // SAFETY: inside the slot.
        unsafe { words.add(k).write(k as u32) };
    }
    copy_simple(
        std::ptr::null_mut(),
        3,
        ring.handle() + 16,
        ring.handle(),
        1,
    );
    assert_eq!(
        [ring.0[4], ring.0[8], ring.0[12], ring.0[16]],
        [0, 4, 8, 16],
        "forward overlap"
    );
    copy_simple(
        std::ptr::null_mut(),
        3,
        ring.handle(),
        ring.handle() + 16,
        1,
    );
    assert_eq!(
        [ring.0[0], ring.0[4], ring.0[8]],
        [0, 4, 8],
        "backward overlap"
    );
    copy_simple(std::ptr::null_mut(), 1, 0, ring.handle(), 1);
}

#[test]
fn render_target_records() {
    let slot = FakeSlot::new(0);
    let desc = [28u32, 4, 0, 0, 0, 0];
    create_rtv(std::ptr::null_mut(), 0x5000 as This, &desc, slot.handle());
    let record = rtv_record(slot.handle()).expect("a target view");
    assert_eq!(record.resource as usize, 0x5000);
    assert!(dsv_record(slot.handle()).is_none());
    let host = record.desc().expect("described");
    assert_eq!((host.Format.0, host.ViewDimension.0), (28, 4));
    create_dsv(std::ptr::null_mut(), 0x6000 as This, &desc, slot.handle());
    assert!(rtv_record(slot.handle()).is_none());
    let depth = dsv_record(slot.handle()).expect("a depth view");
    assert_eq!(depth.resource as usize, 0x6000);
    assert_eq!(depth.depth_desc().expect("described").Format.0, 28);
    assert_eq!(slot.0[0], u32::from_le_bytes(*b"vDSV"));
    assert_eq!(slot.0[1], 1);
    assert_eq!(&slot.0[4..10], &desc);
    create_rtv(std::ptr::null_mut(), 0x5000 as This, &desc, 0);
    assert!(rtv_record(0).is_none());
}

#[test]
fn structure_views_and_buffer_views() {
    let mut dwords = [0u32; 10];
    dwords[1] = 11;
    dwords[4] = 0x1000;
    dwords[5] = 0x2;
    assert_eq!(
        structure_address(&View::Shader(0, Some(dwords))),
        Some(0x2_0000_1000)
    );
    dwords[1] = 4;
    assert_eq!(structure_address(&View::Shader(0, Some(dwords))), None);
    assert_eq!(
        structure_address(&View::Unordered(0, 0, Some(dwords))),
        None
    );
    assert!(View::Constant(0, 0).views_buffer());
    assert!(placed_view(false, 64, 0x1000).views_buffer());
    assert!(placed_view(true, 64, 0x1000).views_buffer());
    let mut texture = placed_view(false, 64, 0x1000);
    if let View::Placed(_, resource, _) = &mut texture {
        resource[0] = 3;
    }
    assert!(!texture.views_buffer());
    if let View::Placed(unordered, ..) = &mut texture {
        *unordered = true;
    }
    assert!(
        texture.views_buffer(),
        "unordered placed textures count as buffers"
    );
    assert!(!View::Sampler([0; 13]).views_buffer());
    assert!(!View::Shader(0, None).views_buffer());
}
