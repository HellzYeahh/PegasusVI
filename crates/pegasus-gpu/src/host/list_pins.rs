//! Pins of what a host list keeps between its recording and its
//! submission, through the methods the rest of the layer calls: the
//! submission's marks, what counts as work, the deferred steps and the
//! refresh key, the readback ranges, the holds. All run on the fake list
//! of `pix_test_support`. Written against the code before its rewrite;
//! the expected values stay as they are.

use std::sync::Arc;

use super::fake_resource::{key_copy, stand_in};
use super::pix_test_support::{FakePixCall, mock_host_list};
use super::*;
use crate::askwhy::{Ask, Who};
use crate::queue::Written;

fn steps(list: &HostList) -> usize {
    list.deferred().copies.len()
}

#[test]
fn every_repeat_mark_reads_back_as_it_was_given() {
    let (list, _log) = mock_host_list();
    for bits in 0u8..8 {
        let given = ResubmitMarks {
            waits_first: bits & 1 != 0,
            resubmitted: bits & 2 != 0,
            did_work: bits & 4 != 0,
        };
        list.mark(given);
        let read = list.repeat();
        assert_eq!(
            (read.waits_first, read.resubmitted, read.did_work),
            (given.waits_first, given.resubmitted, given.did_work),
            "bits {bits:03b}"
        );
    }
}

#[test]
fn the_hudless_copy_is_read_then_taken_once() {
    let (list, _log) = mock_host_list();
    assert_eq!(list.hudless_copy(), 0);
    list.mark_hudless(41);
    assert_eq!(list.hudless_copy(), 41);
    assert_eq!(list.hudless_copy(), 41);
    assert_eq!(list.hudless_taken(), 41);
    assert_eq!(list.hudless_taken(), 0);
    assert_eq!(list.hudless_copy(), 0);
}

#[test]
fn a_list_is_the_titles_only_once_marked() {
    let (mut list, _log) = mock_host_list();
    assert!(!list.records_for_title());
    list.mark_for_title();
    assert!(list.records_for_title());
}

#[test]
fn a_fresh_list_is_untouched_and_skippable() {
    let (list, journal) = mock_host_list();
    assert!(list.untouched());
    assert!(list.skippable_after_steps());
    assert_eq!(list.scratch_kept(), 0);
    assert!(list.wrote().is_empty());
    assert!(list.readback_writes().is_empty());
    assert!(list.take_open_uses().is_empty());
    assert!(!list.closes_at_write());
    journal.assert_clean();
}

#[test]
fn a_barrier_leaves_the_list_untouched_but_not_skippable() {
    let (list, _log) = mock_host_list();
    list.barrier_recorded();
    assert!(list.untouched());
    assert!(!list.skippable_after_steps());
}

#[test]
fn each_kind_of_deferred_work_makes_the_list_touched() {
    let mut cases: Vec<(&str, Box<dyn Fn(&HostList)>)> = Vec::new();
    cases.push((
        "copy",
        Box::new(|l| l.defer_copy(8 as *mut u8, 16 as *const u8, 4, StepSource::RegionCopy)),
    ));
    cases.push(("run", Box::new(|l| l.defer(|| {}))));
    cases.push(("host", Box::new(|l| l.defer_host(|| {}))));
    cases.push((
        "host read",
        Box::new(|l| l.defer_host_read(16 as *const u8, 4, || {})),
    ));
    cases.push((
        "write",
        Box::new(|l| l.defer_write(8 as *mut u8, Written::Value(1), 4)),
    ));
    cases.push(("hold", Box::new(|l| l.hold(Box::new(5u32)))));
    cases.push(("texture", Box::new(|l| assert!(l.first_use(77)))));
    cases.push((
        "read back",
        Box::new(|l| l.defer_read_back(stand_in(0x9000), 8 as *mut u8, [4, 2, 16])),
    ));
    cases.push((
        "refresh",
        Box::new(|l| {
            l.defer_refresh(
                &key_copy(0x1000, 0x100),
                0x1000,
                0x10,
                Ask::sized(Who::Fill, 0x10),
            )
        }),
    ));
    cases.push((
        "gpu write",
        Box::new(|l| l.defer_gpu_write(&key_copy(0x1000, 0x100), 0x1000, 0x10)),
    ));
    cases.push((
        "held copy",
        Box::new(|l| assert!(l.hold_copy(&key_copy(0x1000, 0x100)))),
    ));
    for (name, case) in &cases {
        let (list, _log) = mock_host_list();
        case(&list);
        assert!(!list.untouched(), "{name}");
    }
}

#[test]
fn a_named_pipeline_is_noted_once_by_name_and_by_arc() {
    let (list, _log) = mock_host_list();
    assert!(list.untouched());
    list.used_pipeline("blit");
    list.used_pipeline("blit");
    list.used_pipeline("clear");
    assert_eq!(list.pipelines.lock().unwrap().len(), 2);
    let named: Arc<str> = Arc::from("blit");
    list.used_pipeline_arc(&named);
    list.used_pipeline_arc(&named);
    // Equal text in another allocation is another note.
    assert_eq!(list.pipelines.lock().unwrap().len(), 3);
    list.used_pipeline("blit");
    assert_eq!(list.pipelines.lock().unwrap().len(), 3);
}

#[test]
fn copies_and_runs_move_the_refresh_key_and_forget_the_refreshes() {
    let (list, _log) = mock_host_list();
    let copy = key_copy(0x2000, 0x100);
    let (id, epoch) = list.refresh_epoch_key();
    assert_eq!(id, list.id());
    list.defer_refresh(&copy, 0x2000, 0x20, Ask::sized(Who::Fill, 0x20));
    list.defer_refresh(&copy, 0x2000, 0x20, Ask::sized(Who::Fill, 0x20));
    assert_eq!(steps(&list), 1);
    // An exact refresh of the same range is apart from the plain one.
    list.defer_exact(&copy, 0x2000, 0x20, Ask::sized(Who::Fill, 0x20));
    list.defer_exact(&copy, 0x2000, 0x20, Ask::sized(Who::Fill, 0x20));
    assert_eq!(steps(&list), 2);
    list.defer_host(|| {});
    list.defer_host_read(8 as *const u8, 4, || {});
    list.defer_gpu_write(&copy, 0x2000, 0x20);
    assert_eq!(list.refresh_epoch_key(), (id, epoch));
    list.defer_refresh(&copy, 0x2000, 0x20, Ask::sized(Who::Fill, 0x20));
    assert_eq!(steps(&list), 5);
    list.defer_copy(8 as *mut u8, 16 as *const u8, 4, StepSource::RegionCopy);
    assert_eq!(list.refresh_epoch_key(), (id, epoch + 1));
    list.defer_refresh(&copy, 0x2000, 0x20, Ask::sized(Who::Fill, 0x20));
    list.defer_exact(&copy, 0x2000, 0x20, Ask::sized(Who::Fill, 0x20));
    assert_eq!(steps(&list), 8);
    list.defer(|| {});
    assert_eq!(list.refresh_epoch_key(), (id, epoch + 2));
    list.defer_refresh(&copy, 0x2000, 0x20, Ask::sized(Who::Fill, 0x20));
    assert_eq!(steps(&list), 10);
    // Another length is another range.
    list.defer_refresh(&copy, 0x2000, 0x21, Ask::sized(Who::Fill, 0x21));
    assert_eq!(steps(&list), 11);
}

#[test]
fn readback_ranges_merge_per_copy_and_empty_ones_are_dropped() {
    let (list, _log) = mock_host_list();
    let a = key_copy(0x3000, 0x1000);
    let b = key_copy(0x5000, 0x1000);
    list.note_readback(&a, 0x3100, 0);
    assert!(list.readback_writes().is_empty());
    list.note_readback(&a, 0x3100, 0x10);
    list.note_readback(&a, 0x3200, 0x10);
    list.note_readback(&b, 0x5000, 0x40);
    // Touching ranges join; one inside another changes nothing.
    list.note_readback(&a, 0x3110, 0xf0);
    list.note_readback(&b, 0x5010, 0x8);
    let writes = list.readback_writes();
    assert_eq!(writes.len(), 2);
    assert!(Arc::ptr_eq(&writes[0].shadow, &a));
    assert_eq!(writes[0].spans, vec![(0x3100, 0x3210)]);
    assert!(Arc::ptr_eq(&writes[1].shadow, &b));
    assert_eq!(writes[1].spans, vec![(0x5000, 0x5040)]);
    // Ranges apart stay apart, in order.
    list.note_readback(&a, 0x3800, 0x10);
    list.note_readback(&a, 0x3000, 0x10);
    assert_eq!(
        list.readback_writes()[0].spans,
        vec![(0x3000, 0x3010), (0x3100, 0x3210), (0x3800, 0x3810)]
    );
}

#[test]
fn a_write_end_is_noted_until_the_list_is_cleared() {
    let (list, _log) = mock_host_list();
    list.close_at_write();
    assert!(list.closes_at_write());
    list.close_at_write();
    assert!(list.closes_at_write());
}

#[test]
fn a_copy_is_held_once_however_often_it_is_asked() {
    let (list, _log) = mock_host_list();
    let a = key_copy(0x1000, 0x100);
    let b = key_copy(0x2000, 0x100);
    assert!(list.hold_copy(&a));
    assert!(!list.hold_copy(&a));
    assert!(list.hold_copy(&b));
    assert!(!list.hold_copy(&a));
    assert!(!list.hold_copy(&b));
    assert_eq!(list.deferred().copies_held.len(), 2);
    // The copy is held by the list as well as here.
    assert_eq!(Arc::strong_count(&a), 2);
}

#[test]
fn a_held_batch_is_kept_once_and_an_empty_one_not_at_all() {
    let (list, _log) = mock_host_list();
    let batch = |keys: &[usize]| {
        Arc::new(crate::shadow::HeldBatch {
            spans: Box::new([]),
            bytes: 0,
            held_keys: keys.iter().copied().collect(),
            active_indices: Box::new([]),
        })
    };
    list.hold_copy_batch(&batch(&[]));
    assert!(list.untouched());
    let one = batch(&[1, 2]);
    list.hold_copy_batch(&one);
    list.hold_copy_batch(&one);
    list.hold_copy_batch(&batch(&[1, 2]));
    assert_eq!(list.deferred().held_batches.len(), 2);
    assert!(!list.untouched());
}

#[test]
fn an_id_is_first_seen_once() {
    let (list, _log) = mock_host_list();
    assert!(list.first(0x1234));
    assert!(!list.first(0x1234));
    assert!(list.first(0x1238));
    assert!(list.untouched(), "ids seen are not work");
}

#[test]
fn a_texture_key_is_first_used_once() {
    let (list, _log) = mock_host_list();
    assert!(list.first_use(5));
    assert!(!list.first_use(5));
    assert!(list.first_use(6));
}

#[test]
fn a_prelude_with_no_fills_records_nothing() {
    let (list, journal) = mock_host_list();
    let mut tally = PreludeTally::default();
    assert!(list.prelude(&mut tally).is_none());
    assert!(tally.read.is_empty());
    assert!(tally.moves.is_empty());
    assert!(journal.ops.lock().unwrap().is_empty());
    journal.assert_clean();
}

#[cfg(not(feature = "diagnostics"))]
#[test]
fn a_program_note_records_no_marker_without_device_removed_data() {
    let (list, journal) = mock_host_list();
    if dred_on() {
        return;
    }
    list.note_program(|| "draw: a pipeline".to_owned());
    assert!(journal.ops.lock().unwrap().is_empty());
    assert!(list.notes.lock().unwrap().is_empty());
}

#[test]
fn a_marker_is_recorded_and_its_text_kept_in_order() {
    let (list, journal) = mock_host_list();
    list.marker("first".to_owned(), None);
    list.marker("second".to_owned(), Some((0x10, 0x20)));
    assert_eq!(
        *journal.ops.lock().unwrap(),
        vec![
            FakePixCall::Marker("first".into()),
            FakePixCall::Marker("second".into())
        ]
    );
    assert_eq!(
        *list.notes.lock().unwrap(),
        vec![
            ("first".to_owned(), None),
            ("second".to_owned(), Some((0x10, 0x20)))
        ]
    );
    journal.assert_clean();
}

#[test]
fn card_constant_slot_materializes_cmd_stream_before_copy_and_uses_global_uav() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_BARRIER_TYPE_UAV,
    };

    let (list, journal) = mock_host_list();
    // Simulate Coalesce 2.0 stream capture active on this list with a prior compute dispatch.
    list.coalesce.mark_opened(true);
    assert!(list.coalesce.is_stream_capturing());
    assert!(list.coalesce.push_dispatch(&list, 8, 1, 1));
    assert!(journal.ops.lock().unwrap().is_empty());

    // Pre-seed the card-constants backing buffer so the test exercises `card_constant_slot`
    // deterministically without requiring a live D3D12 device.
    *list.card_constants.lock().unwrap() = Some((stand_in(0x5000_0000), 0, false));
    let copy = key_copy(0x10_0000, 0x1000);

    let first = list
        .card_constant_slot(&copy, 0x10_0100, 256)
        .expect("card_constant_slot allocates first 256-byte slot");
    assert_eq!(first.1, 0);
    assert!(
        !list.coalesce.is_stream_capturing(),
        "card_constant_slot MUST materialize CmdStream so submit-time merging cannot drop or reorder it"
    );
    assert!(list.coalesce.is_non_pure_barrier());

    // Second allocation transitions `read_as -> COPY_DEST` first and advances offset by 256 bytes.
    let second = list
        .card_constant_slot(&copy, 0x10_0200, 128)
        .expect("card_constant_slot allocates second 256-byte aligned slot");
    assert_eq!(second.1, 256);

    let ops = journal.ops.lock().unwrap().clone();
    assert_eq!(
        ops,
        vec![
            // Prior buffered CmdStream command materialized strictly BEFORE CBV copy.
            FakePixCall::Dispatch(8, 1, 1),
            // First slot: global UAV barrier -> CopyBufferRegion -> transition to read state.
            FakePixCall::ResourceBarrier {
                count: 1,
                first_type: D3D12_RESOURCE_BARRIER_TYPE_UAV.0,
                uav_is_global: true,
            },
            FakePixCall::CopyBufferRegion {
                dst_offset: 0,
                src_offset: 0x100,
                bytes: 256,
            },
            FakePixCall::ResourceBarrier {
                count: 1,
                first_type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION.0,
                uav_is_global: false,
            },
            // Second slot: transition read->COPY_DEST -> global UAV -> CopyBufferRegion -> read.
            FakePixCall::ResourceBarrier {
                count: 1,
                first_type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION.0,
                uav_is_global: false,
            },
            FakePixCall::ResourceBarrier {
                count: 1,
                first_type: D3D12_RESOURCE_BARRIER_TYPE_UAV.0,
                uav_is_global: true,
            },
            FakePixCall::CopyBufferRegion {
                dst_offset: 256,
                src_offset: 0x200,
                bytes: 128,
            },
            FakePixCall::ResourceBarrier {
                count: 1,
                first_type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION.0,
                uav_is_global: false,
            },
        ]
    );
    journal.assert_clean();
}

#[test]
fn end_pix_event_materializes_cmd_stream_before_ending_event() {
    let (list, journal) = mock_host_list();
    list.coalesce.mark_opened(true);
    list.open_events
        .store(1, std::sync::atomic::Ordering::Relaxed);
    assert!(list.coalesce.push_dispatch(&list, 2, 1, 1));

    list.end_pix_event();
    assert!(!list.coalesce.is_stream_capturing());
    assert_eq!(
        *journal.ops.lock().unwrap(),
        vec![FakePixCall::Dispatch(2, 1, 1), FakePixCall::End]
    );
    journal.assert_clean();
}
