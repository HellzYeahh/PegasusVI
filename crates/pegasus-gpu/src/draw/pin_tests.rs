//! Behaviour of the GPU-free bookkeeping in `draw`, written against the code
//! before its rewrite and kept unchanged after it: root arguments as the
//! title sets them, vertex and index slots, upload blocks, what a list reset
//! forgets, and the small helpers the per-draw paths lean on.

#[cfg(feature = "diagnostics")]
use super::probe::{Host, follow_spec, pieces, shift};
#[cfg(feature = "diagnostics")]
use super::report::describe;
#[cfg(feature = "diagnostics")]
use super::views::{Reach, UavLog};
use super::*;
use crate::tablefill::TableSource;
#[cfg(feature = "diagnostics")]
use crate::{barriers::IndirectOrder, descriptor::View};

/// A list's st as a new list has it.
fn fresh() -> Box<State> {
    Box::default()
}

fn word(st: &State, compute: bool, slot: u8, dword: u32) -> u32 {
    st.user_value(compute, slot, pegasus_shader::RootType::Constants, dword)
}

#[test]
fn constants_written_at_an_offset_grow_the_block_and_keep_other_words() {
    let mut st = fresh();
    st.set_constants(false, 2, &[7, 8], 1);
    assert_eq!([0, 1, 2, 3].map(|d| word(&st, false, 2, d)), [0, 7, 8, 0]);
    st.set_constants(false, 2, &[5], 0);
    assert_eq!([0, 1, 2].map(|d| word(&st, false, 2, d)), [5, 7, 8]);
    st.set_constants(false, 2, &[9, 9, 9], 3);
    assert_eq!(
        [0, 1, 2, 3, 4, 5, 6].map(|d| word(&st, false, 2, d)),
        [5, 7, 8, 9, 9, 9, 0]
    );
    // The other bind point and other slots are untouched.
    assert_eq!(word(&st, true, 2, 1), 0);
    assert_eq!(word(&st, false, 1, 0), 0);
    assert_eq!(word(&st, false, 3, 0), 0);
}

#[test]
fn another_kind_of_argument_replaces_a_constant_block() {
    let mut st = fresh();
    st.set_constants(true, 0, &[1, 2, 3], 0);
    st.set_view(true, 0, 0x1000, 64);
    assert_eq!(word(&st, true, 0, 1), 0, "a view is not a constant");
    st.set_constants(true, 0, &[4], 0);
    assert_eq!(
        [0, 1, 2].map(|d| word(&st, true, 0, d)),
        [4, 0, 0],
        "a new block starts empty"
    );
    assert_eq!(
        st.user_value(true, 0, pegasus_shader::RootType::Other(3), 0),
        0,
        "the host's own words read 0 here"
    );
}

#[test]
fn compute_tables_are_found_by_slot_and_only_on_the_compute_side() {
    let mut st = fresh();
    assert_eq!(st.compute_table(3), None);
    st.set_table(true, 3, 0xabc0);
    st.set_table(false, 1, 0xdef0);
    assert_eq!(st.compute_table(3), Some(0xabc0));
    assert_eq!(
        st.compute_table(1),
        None,
        "graphics tables are not compute tables"
    );
    assert_eq!(st.compute_table(0), None);
    assert_eq!(st.compute_table(100), None);
    st.set_table(true, 3, 0xabd0);
    assert_eq!(st.compute_table(3), Some(0xabd0));
    st.set_constants(true, 3, &[1], 0);
    assert_eq!(st.compute_table(3), None, "constants replace the table");
    st.set_table(true, 3, 0xabe0);
    st.set_view(true, 3, 0x2000, 0);
    assert_eq!(st.compute_table(3), None, "a view replaces the table");
}

#[test]
fn vertex_slots_past_the_last_are_ignored_and_cleared_slots_are_empty() {
    let mut st = fresh();
    let view = |a: u64| VertexView {
        address: a,
        size: 16,
        stride: 4,
    };
    st.set_vertex_buffers(30, &[view(1), view(2), view(3)]);
    assert_eq!(st.vertex[30].address, 1);
    assert_eq!(st.vertex[31].address, 2);
    assert_eq!((st.vertex[31].size, st.vertex[31].stride), (16, 4));
    assert_eq!(st.vertex[29].address, 0);
    st.vertex_key = Some(((1, 2), 3, 4, 5));
    st.clear_vertex_buffers(31, 5);
    assert!(st.vertex_key.is_none(), "a clear forgets the recording");
    assert_eq!(st.vertex[30].address, 1);
    assert_eq!(
        (
            st.vertex[31].address,
            st.vertex[31].size,
            st.vertex[31].stride
        ),
        (0, 0, 0)
    );
    st.vertex_key = Some(((1, 2), 3, 4, 5));
    st.set_vertex_buffers(40, &[view(9)]);
    assert!(st.vertex_key.is_none(), "any set forgets the recording");
}

#[test]
fn an_index_buffer_set_to_none_is_empty() {
    let mut st = fresh();
    st.index_key = Some(((1, 2), 3, 4, 0));
    st.set_index_buffer(Some(&IndexView {
        address: 0x40,
        size: 12,
        format: 42,
    }));
    assert!(st.index_key.is_none());
    assert_eq!(
        (st.index.address, st.index.size, st.index.format),
        (0x40, 12, 42)
    );
    st.index_key = Some(((1, 2), 3, 4, 0));
    st.set_index_buffer(None);
    assert!(st.index_key.is_none());
    assert_eq!(
        (st.index.address, st.index.size, st.index.format),
        (0, 0, 0)
    );
}

#[test]
fn views_keep_the_title_layout() {
    // `list.rs` fills these from the title's own records.
    assert_eq!(std::mem::size_of::<VertexView>(), 16);
    assert_eq!(std::mem::size_of::<IndexView>(), 16);
    let v = VertexView {
        address: 0x1122_3344_5566_7788,
        size: 0x99aa_bbcc,
        stride: 0xddee_ff00,
    };
    // SAFETY: plain old data of 16 bytes.
    let words: [u32; 4] = unsafe { std::mem::transmute(v) };
    assert_eq!(words, [0x5566_7788, 0x1122_3344, 0x99aa_bbcc, 0xddee_ff00]);
    let i = IndexView {
        address: 0x10,
        size: 0x20,
        format: 0x30,
    };
    // SAFETY: as above.
    let words: [u32; 4] = unsafe { std::mem::transmute(i) };
    assert_eq!(words, [0x10, 0, 0x20, 0x30]);
}

#[test]
fn upload_blocks_hold_their_half_open_range_and_empty_ones_are_dropped() {
    let mut st = fresh();
    st.upload_block(0x1000, 0);
    assert!(!st.in_upload_block(0x1000));
    st.upload_block(0x1000, 0x100);
    st.upload_block(0x4000, 8);
    assert!(st.in_upload_block(0x1000));
    assert!(st.in_upload_block(0x10ff));
    assert!(!st.in_upload_block(0x1100));
    assert!(!st.in_upload_block(0xfff));
    assert!(st.in_upload_block(0x4007));
    assert!(!st.in_upload_block(0x4008));
    st.reset(std::ptr::null());
    assert!(!st.in_upload_block(0x1000), "a reset forgets the blocks");
}

#[test]
fn a_reset_forgets_what_the_title_set_and_takes_the_new_pipeline() {
    let mut st = fresh();
    st.set_pipeline(0x1234 as This);
    st.set_constants(false, 0, &[3], 0);
    st.set_table(true, 1, 0x500);
    st.set_vertex_buffers(
        0,
        &[VertexView {
            address: 8,
            size: 8,
            stride: 8,
        }],
    );
    st.set_index_buffer(Some(&IndexView {
        address: 4,
        size: 4,
        format: 4,
    }));
    st.set_quad_mask(0x1);
    st.host_pipeline = 7;
    st.host_roots = [1, 2];
    st.reset(0x5678 as This);
    assert_eq!(st.pipeline, 0x5678);
    assert_eq!(word(&st, false, 0, 0), 0);
    assert_eq!(st.compute_table(1), None);
    assert_eq!(st.vertex[0].address, 0);
    assert_eq!(st.index.address, 0);
    assert!(st.quad.mask.is_none());
    assert_eq!((st.host_pipeline, st.host_roots), (0, [0, 0]));
    st.reset(std::ptr::null());
    assert_eq!(st.pipeline, 0);
}

#[test]
fn a_pipeline_set_puts_the_quad_mask_back() {
    let mut st = fresh();
    st.set_quad_mask(0x0000_ffff_0000_ffff);
    assert_eq!(st.quad.mask, Some(0x0000_ffff_0000_ffff));
    st.set_quad_mask(u64::MAX);
    assert_eq!(st.quad.mask, Some(u64::MAX));
    st.set_pipeline(0x40 as This);
    assert!(st.quad.mask.is_none());
    assert!(!st.quad_masked_out(), "no mask: nothing is left out");
}

#[test]
fn a_lost_compute_signature_forgets_only_the_compute_side() {
    let mut st = fresh();
    st.host_pipeline = 9;
    st.host_roots = [3, 4];
    st.compute_state_taken();
    assert_eq!((st.host_pipeline, st.host_roots), (0, [3, 0]));
}

#[test]
fn texture_casts_note_reads_after_writes() {
    CAST_USE.with_borrow_mut(|cast| {
        cast.restart();
        assert!(!cast.cast_read(5));
        cast.to_unordered(5);
        assert!(cast.cast_read(5));
        assert!(!cast.cast_read(6));
        #[cfg(feature = "diagnostics")]
        assert!(cast.read_and_written);
        cast.restart();
        assert!(!cast.cast_read(5));
    });
}

#[test]
fn joined_ranges_meet_only_what_they_overlap() {
    let ranges = joined(vec![(10, 20), (30, 40), (15, 25)]);
    assert_eq!(ranges, vec![(10, 25), (30, 40)]);
    assert!(meets(&ranges, (24, 26)));
    assert!(meets(&ranges, (0, 11)));
    assert!(!meets(&ranges, (25, 30)));
    assert!(!meets(&ranges, (0, 10)));
    assert!(meets(&ranges, (39, 100)));
    assert!(!meets(&ranges, (40, 100)));
    assert!(!meets(&[], (0, 100)));
}

#[cfg(feature = "diagnostics")]
#[test]
fn unordered_views_meet_by_memory_or_texture() {
    assert!(key((0, 0, 10)).overlaps(key((0, 9, 12))));
    assert!(!key((0, 0, 10)).overlaps(key((0, 10, 12))));
    assert!(key((1, 4, 0)).overlaps(key((1, 4, 0))));
    assert!(!key((1, 4, 0)).overlaps(key((1, 5, 0))));
    assert!(!key((1, 4, 0)).overlaps(key((0, 0, 100))));
}

// ---- Table lists (part 1 of the rewrite): the packed entry words, the
// bit sets, the list bookkeeping and what a run of the list gives back.

use super::tables::{
    Bits, Epochs, Home, Keeps, Ready, RootTable, StageReads, TableList, Walk, WordKind, entries_in,
    lasts_of, mark, walked,
};

/// An entry as `tablefill::entries` writes it: slot `k` of the table, of
/// layout class `class`.
fn laid(k: u32, class: u32) -> u32 {
    k | class << crate::tablefill::CLASS_SHIFT
}

#[test]
fn entry_words_keep_the_layout_bits_and_replace_the_walk_bits() {
    let e = laid(0x1234, crate::tablefill::UAV_RUN) | 0xfc00_0000;
    let found = Walk {
        slot_word: 0,
        owed: false,
        keeps: Keeps::UntilOpen,
        kind: WordKind::BytePlace,
    };
    let w = walked(e, &found, false);
    assert_eq!(w & 0x03ff_ffff, laid(0x1234, crate::tablefill::UAV_RUN));
    assert_eq!(mark::kind(w) as u32, WordKind::BytePlace as u32);
    assert_eq!(mark::keeps(w) as u32, Keeps::UntilOpen as u32);
    assert_eq!(w & mark::OWED, 0);
    assert_eq!(w & mark::RECORDED, 0);
    let found = Walk {
        slot_word: 0,
        owed: true,
        keeps: Keeps::WithList,
        kind: WordKind::NullOwn,
    };
    let w = walked(laid(7, crate::tablefill::SRV_RUN), &found, true);
    assert_eq!(w, 7 | 2 << 30 | 1 << 29 | 2 << 27 | 1 << 26);
    assert_eq!(mark::kind(w) as u32, 2);
    assert_eq!(mark::keeps(w) as u32, 2);
    // Every two-bit value decodes; the unused fourth one as `Counts`.
    assert_eq!(mark::keeps(3 << 27) as u32, Keeps::Epochs as u32);
    assert_eq!(mark::keeps(1 << 27) as u32, Keeps::UntilOpen as u32);
    assert_eq!(mark::kind(0) as u32, WordKind::Shared as u32);
    assert_eq!(mark::kind(1 << 30) as u32, WordKind::OwnView as u32);
    assert_eq!(mark::kind(3 << 30) as u32, WordKind::BytePlace as u32);
}

#[test]
fn entry_kinds_follow_the_layout_class() {
    assert_eq!(
        mark::class(laid(3, crate::tablefill::SRV_RUN)),
        ResourceType::Srv
    );
    assert_eq!(
        mark::class(laid(3, crate::tablefill::UAV_RUN)),
        ResourceType::Uav
    );
    assert_eq!(
        mark::class(laid(3, crate::tablefill::CBV_RUN)),
        ResourceType::Cbv
    );
    assert_eq!(mark::class(laid(3, 3)), ResourceType::Cbv);
    assert_eq!(
        mark::class(laid(3, 1) | 0xfc00_0000),
        ResourceType::Uav,
        "the walk bits do not reach the class"
    );
}

#[test]
fn owed_entries_are_counted_and_set_as_bits_by_slot() {
    let mut b = TableList {
        words: vec![0; 130],
        entries: vec![
            laid(0, 0) | mark::OWED,
            laid(5, 1),
            laid(64, 2) | mark::OWED,
            laid(129, 0) | mark::OWED,
        ],
        ..Default::default()
    };
    b.owe();
    assert_eq!(b.owed, 3);
    assert_eq!(b.owing, vec![1, 1, 2]);
    assert!(b.owes(0) && b.owes(64) && b.owes(129));
    assert!(!b.owes(5) && !b.owes(1) && !b.owes(500));
    // Nothing owed: the bits go.
    b.entries.iter_mut().for_each(|e| *e &= !mark::OWED);
    b.owe();
    assert_eq!(b.owed, 0);
    assert!(b.owing.is_empty());
    assert!(!b.owes(0));
}

#[test]
fn a_reused_list_forgets_its_words_but_not_where_it_stood() {
    let mut b = TableList {
        made: true,
        prior: true,
        layout: 0x55,
        layout_hdr: 9,
        home: Home {
            part: 2,
            list: 3,
            live: 4,
            heap: 5,
            writes: 6,
        },
        count: 7,
        chunk: 8,
        offset: 9,
        epochs: Epochs {
            moved: 1,
            buffers: 2,
            textures: 3,
            objects: 4,
        },
        owed: 2,
        entries: vec![1; 16],
        words: Vec::with_capacity(2048),
        at: vec![1; 4],
        records: vec![[0; 8]; 2],
        ..Default::default()
    };
    b.words.push(1);
    b.drop_words();
    assert!(!b.made && !b.prior);
    assert_eq!((b.layout_hdr, b.owed), (0, 0));
    assert!(b.entries.is_empty() && b.words.is_empty() && b.at.is_empty() && b.records.is_empty());
    assert!(b.entries.capacity() >= 16, "small room is kept");
    assert_eq!(b.words.capacity(), 0, "more than 4 KiB of room is let go");
    assert_eq!(
        (
            b.layout,
            b.home.part,
            b.home.list,
            b.home.live,
            b.home.heap,
            b.home.writes,
            b.count,
            b.chunk,
            b.offset
        ),
        (0x55, 2, 3, 4, 5, 6, 7, 8, 9)
    );
    assert!(
        b.epochs
            == Epochs {
                moved: 1,
                buffers: 2,
                textures: 3,
                objects: 4
            }
    );
}

#[test]
fn a_forgotten_root_table_has_no_address_and_no_list() {
    let mut s = RootTable {
        table: 0x40,
        described: TableSource::Global(3),
        ..Default::default()
    };
    s.list.made = true;
    s.list.words.push(1);
    s.forget();
    assert_eq!(s.table, 0);
    assert!(s.described == TableSource::Unknown);
    assert!(!s.list.made && s.list.words.is_empty());
}

#[test]
fn bit_sets_grow_as_set_and_empty_only_what_was_set() {
    let mut bits = Bits::default();
    assert!(!bits.test(0) && !bits.test(10_000));
    bits.set(3);
    bits.set(200);
    bits.set(3);
    assert!(bits.test(3) && bits.test(200));
    assert!(!bits.test(4) && !bits.test(199) && !bits.test(10_000));
    assert_eq!(bits.words.len(), 4);
    assert_eq!(bits.set, vec![0, 3]);
    bits.clear();
    assert!(!bits.test(3) && !bits.test(200));
    assert_eq!(bits.words.len(), 4, "the room stays");
    assert!(bits.set.is_empty());
}

#[test]
fn a_stage_reads_what_it_names_and_what_it_picks() {
    let named = [Some(ResourceType::Srv), None, Some(ResourceType::Uav)];
    let picks = [1, 9, 40];
    let reads = StageReads {
        named: &named,
        bits: &[0b101],
        extra: &picks,
    };
    assert!(reads.names(0) && reads.names(2));
    assert!(!reads.names(1) && !reads.names(9) && !reads.names(3));
    assert!(reads.has(0) && reads.has(1) && reads.has(9) && reads.has(40));
    assert!(!reads.has(3) && !reads.has(10));
}

#[test]
fn readable_answers_last_as_long_as_their_kind() {
    assert_eq!(Ready::UntilRefresh.keeps() as u32, Keeps::Epochs as u32);
    assert_eq!(Ready::AnyUntilRefresh.keeps() as u32, Keeps::Epochs as u32);
    assert_eq!(
        Ready::UntilTextureWrite.keeps() as u32,
        Keeps::Epochs as u32
    );
    assert_eq!(
        Ready::Kept { for_writes: true }.keeps() as u32,
        Keeps::WithList as u32
    );
    assert_eq!(
        Ready::Kept { for_writes: false }.keeps() as u32,
        Keeps::WithList as u32
    );
    assert_eq!(Ready::Object.keeps() as u32, Keeps::UntilOpen as u32);
    assert_eq!(lasts_of(None) as u32, Keeps::Epochs as u32);
    assert_eq!(
        lasts_of(Some(Ready::Object)) as u32,
        Keeps::UntilOpen as u32
    );
}

#[test]
fn table_entries_in_a_heap_stop_at_its_end() {
    let heap = crate::descriptor::small_view_heap_for_tests();
    assert_eq!(entries_in(&heap, 0), 32);
    assert_eq!(entries_in(&heap, 512), 16);
    assert_eq!(entries_in(&heap, 1000), 1);
    assert_eq!(entries_in(&heap, 1024), 0);
    assert_eq!(entries_in(&heap, 5000), 0);
}

#[test]
fn a_list_that_ran_gives_its_lists_back_once() {
    let mut st = fresh();
    st.tables.roots[1].resize_with(2, RootTable::default);
    st.tables.roots[1][1].table = 0x80;
    st.tables.roots[1][1].described = TableSource::Global(1);
    st.tables.roots[1][1].list.made = true;
    st.tables.persistent.insert(4, Box::default());
    st.tables.spare_slots = (7, vec![1, 2]);
    st.tables.chunk_views.insert((7, 1), 3);
    st.tables_done();
    assert!(st.tables_gone);
    assert_eq!(
        st.tables.roots[1][1].table, 0x80,
        "the table stays described"
    );
    assert!(!st.tables.roots[1][1].list.made);
    assert!(st.tables.persistent.is_empty());
    assert_eq!(st.tables.spare.len(), 1);
    assert_eq!(st.tables.spare_slots.0, 7);
    assert!(st.tables.spare_slots.1.is_empty() && st.tables.chunk_views.is_empty());
    st.tables_done();
    assert!(st.tables_gone);
    assert_eq!(st.tables.spare.len(), 1);
    st.wipe();
    assert!(!st.tables_gone);
    assert!(st.tables.roots[1][1].table == 0 && st.tables.spare_slots.0 == 0);
    assert_eq!(st.tables.spare.len(), 1, "a reset keeps the pooled lists");
}

// ---- Bind and heap picks: the range joins the heap pass names slots by,
// the pass's per-slot bookkeeping, and the view bias of a root view.

/// What the heap pass keeps of a slot whose memory has no host copy.
fn uncopied(watch: (u64, u64), entry: Option<u32>) -> Picked {
    Picked {
        copy: None,
        watched: watch,
        entry,
    }
}

/// The (entry, slot) pairs the picks name slots by, in order.
fn entry_pairs(picks: &HeapPicks) -> Vec<(u32, u32)> {
    picks.slot_names.by_entry.iter().copied().collect()
}

/// The slots one watched range names, in order; empty if none.
fn watching(picks: &HeapPicks, watch: (u64, u64)) -> Vec<u32> {
    picks
        .slot_names
        .by_watch
        .get(&watch)
        .map(|at| at.iter().copied().collect())
        .unwrap_or_default()
}

/// How many watched ranges the picks hold.
fn watch_count(picks: &HeapPicks) -> usize {
    picks.slot_names.by_watch.len()
}

/// The views counted as reading a copy, and whether the copy batch must be
/// made again.
fn copy_state(picks: &HeapPicks) -> (u32, bool) {
    (picks.copies.views, picks.copies.stale)
}

fn upload(start: u64, len: u64) -> UploadBlock {
    UploadBlock {
        start,
        len,
        copy: None,
    }
}

#[test]
fn joined_ranges_merge_touching_nested_and_repeated_ones() {
    assert_eq!(
        joined(vec![(10, 20), (20, 30)]),
        vec![(10, 30)],
        "touching ranges join"
    );
    assert_eq!(joined(vec![(0, 100), (10, 20), (50, 60)]), vec![(0, 100)]);
    assert_eq!(joined(vec![(5, 6), (5, 6), (5, 6)]), vec![(5, 6)]);
    assert_eq!(
        joined(vec![(30, 40), (0, 5), (6, 7)]),
        vec![(0, 5), (6, 7), (30, 40)]
    );
    assert_eq!(joined(vec![(7, 7)]), vec![(7, 7)], "an empty range is kept");
    let mut few = Vec::with_capacity(8);
    few.extend([(3u64, 9u64), (1, 4)]);
    let capacity = few.capacity();
    let out = joined(few);
    assert_eq!(out, vec![(1, 9)]);
    assert_eq!(out.capacity(), capacity, "joined in place");
    let ranges = joined(vec![(100, 200)]);
    assert!(meets(&ranges, (199, 199 + 1)));
    assert!(
        !meets(&ranges, (200, 300)),
        "half-open: the end is not in it"
    );
    assert!(
        !meets(&ranges, (50, 100)),
        "half-open: the asked end is not in it"
    );
    assert!(meets(&ranges, (50, 101)));
    assert!(meets(&ranges, (0, u64::MAX)));
}

#[test]
fn heap_picks_name_slots_by_entry_and_by_watched_memory() {
    let mut picks = HeapPicks::default();
    assert!(picks.take(3).is_none(), "a slot never put is not there");
    picks.put(5, uncopied((0x100, 0x200), Some(9)));
    picks.put(6, uncopied((0x100, 0x200), None));
    picks.put(7, uncopied((0x300, 0x380), Some(2)));
    assert_eq!(entry_pairs(&picks), vec![(2, 7), (9, 5)]);
    assert_eq!(watching(&picks, (0x100, 0x200)), vec![5, 6]);
    assert_eq!(watch_count(&picks), 2);
    assert_eq!(copy_state(&picks), (0, false), "no copy, nothing counted");

    let five = picks.take(5).expect("slot 5 was put");
    assert_eq!((five.watched, five.entry), ((0x100, 0x200), Some(9)));
    assert_eq!(entry_pairs(&picks), vec![(2, 7)]);
    assert_eq!(watching(&picks, (0x100, 0x200)), vec![6]);
    assert!(picks.take(5).is_none(), "taken once");

    picks.take(6).expect("slot 6 was put");
    assert_eq!(watching(&picks, (0x100, 0x200)), Vec::<u32>::new());
    assert_eq!(watch_count(&picks), 1, "an emptied watch is dropped");

    // Put again under another entry: the old pair is gone with the take.
    let seven = picks.take(7).expect("slot 7 was put");
    picks.put(
        7,
        Picked {
            entry: Some(4),
            ..seven
        },
    );
    assert_eq!(entry_pairs(&picks), vec![(4, 7)]);
    assert_eq!(watching(&picks, (0x300, 0x380)), vec![7]);
    assert_eq!(copy_state(&picks), (0, false));
}

#[test]
fn a_root_views_bias_is_its_offset_past_16_bytes_in_an_upload_block() {
    let blocks = [upload(0x1000, 0x100), upload(0x8000, 0x10)];
    let roots = [
        Root::None,
        Root::Address(0x1013, 0),
        Root::Table(0x1013),
        Root::Address(0x8010, 4),
        Root::Address(0x100f, 8),
    ];
    assert_eq!(view_bias(&roots, &blocks, 1, None), 3);
    assert_eq!(view_bias(&roots, &blocks, 4, None), 15);
    assert_eq!(view_bias(&roots, &blocks, 0, None), 0, "no view");
    assert_eq!(view_bias(&roots, &blocks, 2, None), 0, "a table is no view");
    assert_eq!(view_bias(&roots, &blocks, 9, None), 0, "past the roots");
    // Past the second block's end, and in no host copy: no bias.
    assert_eq!(view_bias(&roots, &blocks, 3, None), 0);
    assert_eq!(view_bias(&roots, &[], 1, None), 0);
}

#[cfg(feature = "diagnostics")]
#[test]
fn the_sweep_calls_a_slot_whose_view_ended_unheard() {
    let was = uncopied((0, 16), Some(1));
    assert_eq!(HeapPicks::unheard(Some(&was), false, None), Some(0));
    assert_eq!(HeapPicks::unheard(Some(&was), true, None), None);
    assert_eq!(HeapPicks::unheard(None, false, None), None);
    let now = uncopied((0, 32), None);
    assert_eq!(
        HeapPicks::unheard(Some(&was), true, Some(&now)),
        None,
        "no copy before or now"
    );
}

// Draws, dispatches and indirect executions: the arithmetic and choices the
// recording paths make, pinned through small seams cut out of the code
// before its rewrite (the paths themselves need a host GPU).

#[test]
fn threads_become_groups_rounded_up_and_unusable_sizes_give_none() {
    assert_eq!(groups_for([64, 1, 1], Some([64, 1, 1])), Some([1, 1, 1]));
    assert_eq!(groups_for([65, 9, 3], Some([64, 8, 2])), Some([2, 2, 2]));
    assert_eq!(groups_for([0, 0, 0], Some([8, 8, 1])), Some([0, 0, 0]));
    assert_eq!(
        groups_for([u32::MAX, 1, 1], Some([256, 1, 1])),
        Some([16_777_216, 1, 1])
    );
    assert_eq!(groups_for([64, 1, 1], Some([64, 0, 1])), None);
    assert_eq!(groups_for([64, 1, 1], None), None);
}

#[test]
fn direct_dispatches_are_sliced_only_past_a_part_and_past_the_widest_row() {
    let never = || -> u32 { panic!("the widest row is asked only for a wide single row") };
    assert!(!sliced([65_535, 1, 1], never));
    assert!(!sliced([1, 70_000, 1], never));
    assert!(sliced([65_536, 2, 1], never));
    assert!(sliced([65_536, 1, 2], never));
    assert!(!sliced([65_536, 1, 1], || 65_536));
    assert!(sliced([65_537, 1, 1], || 65_536));
    assert!(!sliced([1 << 20, 1, 1], || u32::MAX));
}

#[test]
fn slices_cover_the_row_in_parts_of_65535() {
    assert_eq!(slices(0).collect::<Vec<_>>(), vec![]);
    assert_eq!(slices(10).collect::<Vec<_>>(), vec![(0, 10)]);
    assert_eq!(slices(65_535).collect::<Vec<_>>(), vec![(0, 65_535)]);
    assert_eq!(
        slices(65_536).collect::<Vec<_>>(),
        vec![(0, 65_535), (65_535, 1)]
    );
    assert_eq!(
        slices(200_000).collect::<Vec<_>>(),
        vec![
            (0, 65_535),
            (65_535, 65_535),
            (131_070, 65_535),
            (196_605, 3_395)
        ]
    );
}

#[test]
fn expanded_rectangles_draw_six_vertices_each_from_the_start() {
    assert_eq!(drawn_span(9, 30, false), (9, 30));
    assert_eq!(drawn_span(9, 30, true), (18, 0));
    assert_eq!(
        drawn_span(8, 30, true),
        (12, 0),
        "a partial rectangle is dropped"
    );
    assert_eq!(drawn_span(2, 5, true), (0, 0));
}

#[test]
fn indirect_kinds_are_the_pc_numbers_the_host_runs() {
    assert_eq!(Indirect::of(0), Some(Indirect::Plain));
    assert_eq!(Indirect::of(1), Some(Indirect::Indexed));
    assert_eq!(Indirect::of(2), Some(Indirect::Dispatch));
    assert_eq!(Indirect::of(10), Some(Indirect::Mesh));
    for other in [3, 4, 9, 11, u32::MAX] {
        assert_eq!(Indirect::of(other), None);
    }
}

#[test]
fn indirect_records_run_only_on_a_pipeline_of_their_kind() {
    let graphics = Shape::default();
    let compute = Shape {
        compute: true,
        ..Shape::default()
    };
    let mesh = Shape {
        mesh: true,
        ..Shape::default()
    };
    let fed = Shape {
        per_vertex: true,
        ..Shape::default()
    };
    let staged = Shape {
        rect_stage: true,
        per_vertex: true,
        ..Shape::default()
    };
    let [draw, indexed, dispatch, mesh_kind] = [0, 1, 2, 10].map(Indirect::of);
    // Without rectangles.
    for (kind, shape, runs) in [
        (draw, graphics, true),
        (indexed, fed, true),
        (draw, compute, false),
        (draw, mesh, false),
        (mesh_kind, mesh, true),
        (mesh_kind, graphics, false),
        (mesh_kind, compute, false),
        (dispatch, compute, true),
        (dispatch, graphics, false),
        (None, graphics, false),
        (None, compute, false),
    ] {
        assert_eq!(runs_kind(kind, false, shape), runs, "{kind:?} {shape:?}");
        assert!(!first_triangle_only(kind, false, shape));
    }
    // Rectangles: completed by the stage, drawn as a first triangle without
    // vertex inputs, else refused.
    assert!(runs_kind(draw, true, staged) && !first_triangle_only(draw, true, staged));
    assert!(runs_kind(draw, true, graphics) && first_triangle_only(draw, true, graphics));
    assert!(!runs_kind(draw, true, fed) && !first_triangle_only(draw, true, fed));
    assert!(!runs_kind(indexed, true, graphics) && !first_triangle_only(indexed, true, graphics));
    assert!(runs_kind(indexed, true, staged));
    assert!(runs_kind(dispatch, true, compute));
    assert!(runs_kind(mesh_kind, true, mesh));
}

// Upload blocks, the memo of host copies and the askers: pinned before
// their rewrite (the memo's slot through a seam cut from the old code).

#[test]
fn the_memo_spreads_answers_over_its_64_slots_by_address_and_length() {
    assert_eq!(memo_slot(0, 0), 0);
    assert_eq!(memo_slot(0x1000, 16), 29);
    assert_eq!(memo_slot(0x7ff0_1234_5600, 256), 40);
    assert_eq!(memo_slot(u64::MAX, 1), 60);
    assert_eq!(memo_slot(0x2_0000_0000, 4), 13);
    assert_eq!(memo_slot(0x2_0000_0004, 4), 44);
}

#[test]
fn an_empty_memo_stays_empty_when_cleared() {
    let mut memo = FindAnswers::default();
    memo.empty();
    assert_eq!(memo.taken, 0);
    assert!(memo.slots.is_empty());
}

#[test]
fn an_upload_block_ending_at_the_top_of_memory_holds_its_last_byte() {
    let mut st = fresh();
    st.upload_block(u64::MAX - 0xf, 0x10);
    assert!(st.in_upload_block(u64::MAX));
    assert!(st.in_upload_block(u64::MAX - 0xf));
    assert!(!st.in_upload_block(u64::MAX - 0x10));
}

#[cfg(feature = "diagnostics")]
#[test]
fn askers_name_themselves_in_the_counts() {
    let words = [
        Seeker::Vertex,
        Seeker::IndexBuffer,
        Seeker::RootConstantView,
        Seeker::RootBias,
        Seeker::Constants,
        Seeker::Indirect,
        Seeker::TableBuffer,
        Seeker::RootShaderView,
    ]
    .map(Seeker::words);
    assert_eq!(
        words,
        [
            "a vertex buffer",
            "an index buffer",
            "a root constant view",
            "a root view's bias",
            "a table's constant view",
            "indirect arguments or count",
            "a table's buffer view",
            "a root shader resource view",
        ]
    );
    assert_eq!(
        [Seeker::Vertex, Seeker::Indirect, Seeker::RootShaderView].map(|a| a as usize),
        [0, 5, 7]
    );
}

// ---- Diagnostics texts and the tracking of unordered access views, pinned
// before they moved out of `mod.rs`. Keys are written as (0, start, end)
// for title memory and (1, resource, 0) for a texture.

/// The texts a list's state gives with no host pipeline bound.
#[cfg(not(feature = "diagnostics"))]
#[test]
fn a_command_without_a_host_pipeline_is_named_by_its_kind() {
    let st = fresh();
    assert_eq!(st.program_text("dispatch"), "dispatch");
    assert_eq!(st.program_text("indirect"), "indirect");
}

#[cfg(feature = "diagnostics")]
fn key(k: (u8, u64, u64)) -> Reach {
    match k {
        (0, from, to) => Reach::Bytes { from, to },
        (_, resource, _) => Reach::Texture {
            resource: resource as usize,
        },
    }
}

#[cfg(feature = "diagnostics")]
fn key_parts(k: Reach) -> (u8, u64, u64) {
    match k {
        Reach::Bytes { from, to } => (0, from, to),
        Reach::Texture { resource } => (1, resource as u64, 0),
    }
}

/// One command noted in `views`: its list, the barrier calls and the
/// ordering barriers of that list so far, its keys, whether it may store,
/// and an indirect execution's record. The outcome of an indirect
/// execution (with whether it is the list's first) and whether a view
/// stored to since the last barrier call is bound again.
#[cfg(feature = "diagnostics")]
fn noted(
    views: &mut UavLog,
    host_list: u64,
    (calls, ordering): (u64, u64),
    keys: &[(u8, u64, u64)],
    stores: bool,
    indirect: Option<Option<(u64, u64)>>,
) -> (Option<(&'static str, bool)>, bool) {
    views.begin(host_list);
    views.current.extend(keys.iter().map(|&k| key(k)));
    let verdict = views.judge(calls, ordering, stores, indirect);
    let unordered = verdict.unordered;
    let execution = verdict.execution.map(|(e, first)| {
        let word = match e {
            IndirectOrder::ReadByClamp => "clamped",
            IndirectOrder::BoundNowhere => "elsewhere",
            IndirectOrder::BoundEarlier(true) => "ordered",
            IndirectOrder::BoundEarlier(false) => "open",
        };
        (word, first)
    });
    (execution, unordered)
}

#[cfg(feature = "diagnostics")]
fn bound_count(views: &UavLog) -> usize {
    views.bound()
}

#[cfg(feature = "diagnostics")]
#[test]
fn a_view_stored_to_and_bound_again_with_no_barrier_call_between_is_unordered() {
    let mut views = UavLog::default();
    assert_eq!(
        noted(&mut views, 1, (5, 3), &[(0, 0, 100)], true, None),
        (None, false)
    );
    // Same calls: nothing ordered the store before this read of a part.
    assert_eq!(
        noted(&mut views, 1, (5, 3), &[(0, 50, 60)], false, None),
        (None, true)
    );
    // A barrier call since: ordered.
    assert_eq!(
        noted(&mut views, 1, (6, 3), &[(0, 0, 10)], false, None),
        (None, false)
    );
    // The update matches keys by equality, not by meeting: three entries.
    assert_eq!(bound_count(&views), 3);
    // Two keys of one command do not see each other.
    let mut views = UavLog::default();
    assert_eq!(
        noted(&mut views, 1, (1, 1), &[(0, 0, 10), (0, 0, 10)], true, None),
        (None, false)
    );
    assert_eq!(bound_count(&views), 1);
    assert_eq!(
        noted(&mut views, 1, (1, 1), &[(1, 4, 0), (1, 4, 0)], true, None),
        (None, false)
    );
    assert_eq!(bound_count(&views), 2);
    assert_eq!(
        noted(&mut views, 1, (1, 1), &[(1, 4, 0)], false, None),
        (None, true)
    );
    assert_eq!(
        noted(&mut views, 1, (1, 1), &[(1, 5, 0)], false, None),
        (None, false)
    );
}

#[cfg(feature = "diagnostics")]
#[test]
fn a_command_that_cannot_store_keeps_an_earlier_store_standing() {
    let mut views = UavLog::default();
    assert_eq!(
        noted(&mut views, 3, (1, 0), &[(0, 0, 10)], true, None),
        (None, false)
    );
    assert_eq!(
        noted(&mut views, 3, (1, 0), &[(0, 0, 10)], false, None),
        (None, true)
    );
    assert_eq!(
        noted(&mut views, 3, (1, 0), &[(0, 5, 6)], false, None),
        (None, true)
    );
    // A store at a later count replaces the earlier one.
    assert_eq!(
        noted(&mut views, 3, (2, 0), &[(0, 0, 10)], true, None),
        (None, false)
    );
    assert_eq!(
        noted(&mut views, 3, (2, 0), &[(0, 9, 12)], false, None),
        (None, true)
    );
}

#[cfg(feature = "diagnostics")]
#[test]
fn indirect_records_are_judged_by_the_views_bound_before_them() {
    let mut views = UavLog::default();
    // Clamped: the first of its list, then not.
    assert_eq!(
        noted(&mut views, 1, (0, 0), &[], false, Some(None)),
        (Some(("clamped", true)), false)
    );
    assert_eq!(
        noted(&mut views, 1, (0, 0), &[], false, Some(None)),
        (Some(("clamped", false)), false)
    );
    // A record no view bound earlier holds, even one this command binds.
    assert_eq!(
        noted(
            &mut views,
            1,
            (0, 0),
            &[(0, 0, 100)],
            true,
            Some(Some((0, 4)))
        ),
        (Some(("elsewhere", false)), false)
    );
    // Bound at ordering 0; a title barrier ordering execute-indirect since.
    assert_eq!(
        noted(&mut views, 1, (1, 1), &[], false, Some(Some((80, 10)))),
        (Some(("ordered", false)), false)
    );
    // None since.
    assert_eq!(
        noted(&mut views, 1, (1, 0), &[], false, Some(Some((80, 10)))),
        (Some(("open", false)), false)
    );
    // The latest bind of all views the record meets counts.
    assert_eq!(
        noted(&mut views, 1, (1, 7), &[(0, 90, 95)], false, None),
        (None, false)
    );
    assert_eq!(
        noted(&mut views, 1, (1, 7), &[], false, Some(Some((80, 12)))),
        (Some(("open", false)), false)
    );
    assert_eq!(
        noted(&mut views, 1, (1, 8), &[], false, Some(Some((80, 12)))),
        (Some(("ordered", false)), false)
    );
    // A rebind of the same key moves its ordering on.
    assert_eq!(
        noted(&mut views, 1, (1, 9), &[(0, 0, 100)], false, None),
        (None, false)
    );
    assert_eq!(
        noted(&mut views, 1, (1, 9), &[], false, Some(Some((0, 4)))),
        (Some(("open", false)), false)
    );
    // Past what any view holds.
    assert_eq!(
        noted(&mut views, 1, (1, 9), &[], false, Some(Some((100, 0)))),
        (Some(("elsewhere", false)), false)
    );
}

#[cfg(feature = "diagnostics")]
#[test]
fn an_empty_record_is_one_byte_and_stops_at_the_top_of_memory() {
    let mut views = UavLog::default();
    assert_eq!(
        noted(
            &mut views,
            1,
            (0, 0),
            &[(0, u64::MAX - 1, u64::MAX)],
            false,
            None
        ),
        (None, false)
    );
    assert_eq!(
        noted(
            &mut views,
            1,
            (0, 1),
            &[],
            false,
            Some(Some((u64::MAX - 1, 0)))
        ),
        (Some(("ordered", true)), false)
    );
    assert_eq!(
        noted(&mut views, 1, (0, 1), &[], false, Some(Some((u64::MAX, 5)))),
        (Some(("elsewhere", false)), false)
    );
    assert_eq!(
        noted(&mut views, 1, (0, 1), &[], false, Some(Some((99, 0)))),
        (Some(("elsewhere", false)), false)
    );
}

#[cfg(feature = "diagnostics")]
#[test]
fn a_new_host_list_forgets_its_views_and_its_first_indirect_execution() {
    let mut views = UavLog::default();
    assert_eq!(
        noted(&mut views, 1, (4, 2), &[(0, 0, 100)], true, Some(None)),
        (Some(("clamped", true)), false)
    );
    assert_eq!(
        noted(
            &mut views,
            2,
            (4, 2),
            &[(0, 0, 100)],
            true,
            Some(Some((0, 8)))
        ),
        (Some(("elsewhere", true)), false)
    );
    assert_eq!(bound_count(&views), 1);
    // Back to list 1: a list number seen again is a new list too.
    assert_eq!(
        noted(&mut views, 1, (4, 2), &[(0, 0, 4)], false, Some(None)),
        (Some(("clamped", true)), false)
    );
}

#[cfg(feature = "diagnostics")]
#[test]
fn view_keys_cover_root_views_from_four_bytes_and_table_views_by_memory_or_texture() {
    assert_eq!(key_parts(Reach::of_root(0x1000, 0)), (0, 0x1000, 0x1004));
    assert_eq!(key_parts(Reach::of_root(0x1000, 2)), (0, 0x1000, 0x1004));
    assert_eq!(key_parts(Reach::of_root(0x1000, 0x40)), (0, 0x1000, 0x1040));
    assert_eq!(
        key_parts(Reach::of_root(u64::MAX - 1, 0x40)),
        (0, u64::MAX - 1, u64::MAX)
    );
    let mut desc = [0u32; 16];
    desc[10] = 0x5000;
    desc[11] = 1;
    // A placed texture's unordered view: by its memory's address.
    assert_eq!(
        Reach::of_table_view(&View::Placed(true, [0; 14], desc)).map(key_parts),
        Some((1, 0x1_0000_5000, 0))
    );
    // A placed shader view of a texture is not unordered access.
    assert_eq!(
        Reach::of_table_view(&View::Placed(false, [0; 14], desc)).map(key_parts),
        None
    );
    // A placed buffer's unordered view: the bytes it views.
    let mut buffer = [0u32; 14];
    buffer[0] = 1;
    let mut words = desc;
    words[1] = 1; // a buffer view
    words[2] = 2; // from element 2
    words[4] = 10; // 10 elements
    words[5] = 16; // of 16 bytes
    assert_eq!(
        Reach::of_table_view(&View::Placed(true, buffer, words)).map(key_parts),
        Some((0, 0x1_0000_5020, 0x1_0000_50c0))
    );
    // A resource with no buffer behind it: by the resource.
    assert_eq!(
        Reach::of_table_view(&View::Unordered(0, 0, None)).map(key_parts),
        Some((1, 0, 0))
    );
    assert_eq!(
        Reach::of_table_view(&View::Unordered(0, 0, Some([0; 10]))).map(key_parts),
        Some((1, 0, 0))
    );
    assert_eq!(
        Reach::of_table_view(&View::Constant(0x1000, 256)).map(key_parts),
        None
    );
    assert_eq!(
        Reach::of_table_view(&View::Shader(0, None)).map(key_parts),
        None
    );
}

#[cfg(feature = "diagnostics")]
#[test]
fn views_are_described_in_a_few_words() {
    assert_eq!(describe(None), "no view");
    let mut d = [0u32; 10];
    d[1] = 11;
    d[4] = 0x89ab;
    d[5] = 0x12;
    assert_eq!(
        describe(Some(&View::Shader(0, Some(d)))),
        "structure at 0x12000089ab"
    );
    assert_eq!(describe(Some(&View::Shader(0, None))), "buffer None");
    assert_eq!(
        describe(Some(&View::Unordered(0, 0, None))),
        "uav resource 0x0 buffer None"
    );
    let mut r = [0u32; 14];
    r[0] = 3;
    r[4] = 0x800;
    r[5] = 0;
    r[6] = 0x400;
    r[8] = 28;
    r[11] = 0x2a;
    let mut p = [0u32; 16];
    p[10] = 0xbeef0000;
    p[11] = 0x7;
    assert_eq!(
        describe(Some(&View::Placed(true, r, p))),
        "placed uav=true dim 3 2048x1024 f28 layout 0x2a at 0x7beef0000"
    );
    // Constants too short to show four floats, or not in memory: as Debug.
    assert_eq!(
        describe(Some(&View::Constant(0x1000, 8))),
        "Constant(4096, 8)"
    );
    assert_eq!(
        describe(Some(&View::Constant(0x1000, 32))),
        "Constant(4096, 32)"
    );
    let floats = Box::new([1.0f32, 2.5, -3.0, 4.0]);
    let at = floats.as_ptr() as u64;
    assert_eq!(
        describe(Some(&View::Constant(at, 16))),
        format!("Constant({at:#x}, 16) [1.0, 2.5, -3.0, 4.0]")
    );
    // Long Debug texts are cut at 60 characters.
    assert_eq!(
        describe(Some(&View::ConsoleSampler([123456; 27]))),
        "ConsoleSampler([123456, 123456, 123456, 123456, 123456, 1234"
    );
}

#[cfg(feature = "diagnostics")]
#[test]
fn a_command_without_a_host_pipeline_reports_only_its_kind() {
    let mut st = fresh();
    assert_eq!(st.op_text("draw 3".to_owned(), false), "draw 3");
    assert_eq!(st.op_text("dispatch".to_owned(), true), "dispatch");
    assert_eq!(st.where_text("indexed", false), "indexed: no host pipeline");
    assert_eq!(st.reads(true), vec!["no host pipeline".to_owned()]);
    assert!(st.placements("draw", false).is_empty());
    assert_eq!(st.strides_heap(), None);
    let mut keys = Vec::new();
    assert!(!st.uav_reaches(false, &mut keys));
    assert!(keys.is_empty());
    st.set_vertex_buffers(
        0,
        &[VertexView {
            address: 0x4000,
            size: 96,
            stride: 12,
        }],
    );
    assert_eq!(
        st.trace_line("draw", 3, 7),
        "draw 3 from 7 topology 0 pipeline 0x0 targets [] vb 0x4000+96 stride 12 reads [\"no host pipeline\"]"
    );
    assert_eq!(
        st.trace_line("indexed", 0, 0),
        "indexed 0 from 0 topology 0 pipeline 0x0 targets [] vb 0x4000+96 stride 12 reads [\"no host pipeline\"]"
    );
}

#[cfg(feature = "diagnostics")]
fn follow(to: &str, from: &str, word: u64) -> crate::capture::Follow {
    crate::capture::Follow {
        target: to.to_owned(),
        source: from.to_owned(),
        word,
        shift: 0,
        mask: u64::from(u32::MAX),
        scale: 1,
        len: 64,
        count: 1,
        stride: 0,
        pick: None,
    }
}

#[cfg(feature = "diagnostics")]
#[test]
fn follows_are_named_as_they_were_written() {
    assert_eq!(follow_spec(&follow("s1+8", "root3", 2)), "s1+8@root3.2*1");
    let mut f = follow("slot", "u4", 0);
    f.shift = 4;
    f.mask = 0xff;
    f.scale = 16;
    f.count = 3;
    f.stride = 32;
    assert_eq!(follow_spec(&f), "slot@u4.0>>4&255*16^3/32");
    f.shift = 0;
    f.count = 1;
    assert_eq!(follow_spec(&f), "slot@u4.0&255*16");
}

#[cfg(feature = "diagnostics")]
#[test]
fn bytes_past_a_view_are_read_in_labelled_pieces_of_128() {
    let why: Host = Err("no host copy".to_owned());
    assert_eq!(shift(&why, 9).err().as_deref(), Some("no host copy"));
    let mut views = Vec::new();
    pieces(
        &mut views,
        "s1+8@root3.2",
        "the note".to_owned(),
        0x1000,
        &why,
        0x10,
        300,
    );
    let got: Vec<(String, u64, u64, String, Option<String>)> = views
        .iter()
        .map(|v| {
            (
                v.label.clone(),
                v.address,
                v.len,
                v.note.clone(),
                v.host.as_ref().err().cloned(),
            )
        })
        .collect();
    let no = || Some("no host copy".to_owned());
    assert_eq!(
        got,
        vec![
            (
                "s1+8@root3.2".to_owned(),
                0x1010,
                128,
                "the note".to_owned(),
                no()
            ),
            (
                "s1+8@root3.2 +0x80".to_owned(),
                0x1090,
                128,
                String::new(),
                no()
            ),
            (
                "s1+8@root3.2 +0x100".to_owned(),
                0x1110,
                44,
                String::new(),
                no()
            ),
        ]
    );
    let mut views = Vec::new();
    pieces(&mut views, "x", String::new(), u64::MAX, &why, 1, 1);
    assert_eq!(
        views.iter().map(|v| (v.address, v.len)).collect::<Vec<_>>(),
        vec![(0, 1)]
    );
    let mut views = Vec::new();
    pieces(&mut views, "x", String::new(), 0, &why, 0, 0);
    assert!(views.is_empty());
}
