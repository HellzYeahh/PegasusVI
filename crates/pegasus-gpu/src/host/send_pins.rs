//! Pins of how the host makes its lists, keeps and reuses the short lists
//! it sends ahead of a submission, counts the copy queue's work and tracks
//! the PIX scopes of its queues. Written against the code as it was before
//! these methods left `host.rs`; the expected values are that code's and
//! must not change.
//!
//! Every test here needs the card (there is no stand-in command list), so
//! each is ignored by default. They share global pools and counters: run
//! them by name with `--test-threads=1`.

use std::sync::Mutex;
use std::sync::atomic::Ordering::Relaxed;

use super::*;

/// One test at a time touches the pools and counters.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn card() -> &'static Host {
    host().expect("a D3D12 device")
}

/// Whether a list is closed: closing it once more fails.
fn is_closed(list: &ID3D12GraphicsCommandList) -> bool {
    // SAFETY: a live list; closing a closed one only returns an error.
    unsafe { list.Close() }.is_err()
}

fn kind_of(list: &ID3D12GraphicsCommandList) -> D3D12_COMMAND_LIST_TYPE {
    // SAFETY: a plain query of a live list.
    unsafe { list.GetType() }
}

fn copy_counts() -> Vec<u64> {
    COPY_COUNTS.iter().map(|c| c.load(Relaxed)).collect()
}

fn small_pool_len(bucket: usize) -> usize {
    SMALL_LISTS.lock().unwrap()[bucket].len()
}

fn copy_pool_len() -> usize {
    COPY_LISTS.lock().unwrap().len()
}

/// Waits until everything sent so far to `queue` has run.
fn settle(host: &Host, queue: &ID3D12CommandQueue) {
    // SAFETY: a fence of our own, signalled and waited for here; a null
    // event makes the wait block.
    unsafe {
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, HANDLE::default()).unwrap();
    }
}

#[test]
#[ignore = "needs a D3D12 device"]
fn lists_are_open_or_closed_on_the_allocator_kind_asked_for() {
    let _one = serial();
    let host = card();
    let made = LISTS[0].load(Relaxed);
    let preludes = LISTS[1].load(Relaxed);

    let direct = host.new_list().unwrap();
    assert_eq!(kind_of(&direct.list), D3D12_COMMAND_LIST_TYPE_DIRECT);
    assert!(!is_closed(&direct.list), "a new list is open");

    let compute_kind =
        kind_of(&crate::allocators::closed_list(crate::allocators::COMPUTE, &host.device).unwrap());
    let compute = host.new_list_for(true).unwrap();
    assert_eq!(kind_of(&compute.list), compute_kind);
    assert!(!is_closed(&compute.list));

    let closed = host.new_closed_list_for(false).unwrap();
    assert_eq!(kind_of(&closed.list), D3D12_COMMAND_LIST_TYPE_DIRECT);
    assert!(is_closed(&closed.list), "a list made closed is closed");
    assert_eq!(
        LISTS[0].load(Relaxed),
        made + 3,
        "each host list made is counted"
    );
    assert_eq!(
        LISTS[1].load(Relaxed),
        preludes,
        "host lists are not preludes"
    );

    let prelude = host.prelude_list_for(false).unwrap();
    assert_eq!(kind_of(&prelude), D3D12_COMMAND_LIST_TYPE_DIRECT);
    assert!(is_closed(&prelude));
    let prelude = host.prelude_list_for(true).unwrap();
    assert_eq!(kind_of(&prelude), compute_kind);
    assert!(is_closed(&prelude));
    assert_eq!(
        LISTS[1].load(Relaxed),
        preludes + 2,
        "each prelude is counted"
    );

    let copy = host.closed_list(crate::allocators::COPY).unwrap();
    assert_eq!(kind_of(&copy), D3D12_COMMAND_LIST_TYPE_COPY);
    assert!(is_closed(&copy));
    assert_eq!(
        LISTS[0].load(Relaxed),
        made + 3,
        "a bare closed list is not counted"
    );
    assert_eq!(LISTS[1].load(Relaxed), preludes + 2);

    let (_allocator, own) = host.own_pair().unwrap();
    assert_eq!(kind_of(&own), D3D12_COMMAND_LIST_TYPE_DIRECT);
    assert!(is_closed(&own), "an own pair's list is closed");
    let (_allocator, own) = host.own_pair_for(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
    assert_eq!(kind_of(&own), D3D12_COMMAND_LIST_TYPE_COMPUTE);
    assert!(is_closed(&own));

    let clock = host.card_clock().expect("the card's clock");
    assert!(
        std::ptr::eq(clock, host.card_clock().unwrap()),
        "one clock, made once"
    );
}

/// Closes a small list, as a send does, and keeps it for `number`; it
/// must have been handed out open.
fn put_back(compute: bool, number: u64, (lease, list): Small) {
    assert!(!is_closed(&list), "a small list is handed out open");
    keep_small_for(compute, number, (lease, list), Vec::new());
}

/// Closes a copy list, as a send does, and keeps it for `number`; it must
/// have been handed out open.
fn put_back_copy(number: u64, (held, copy): Small) {
    assert!(!is_closed(&copy), "a copy list is handed out open");
    keep_copy(number, (held, copy));
}

#[test]
#[ignore = "needs a D3D12 device"]
fn a_small_list_comes_back_once_its_submission_has_finished() {
    let _one = serial();
    let host = card();
    for compute in [false, true] {
        let bucket = usize::from(compute);
        SMALL_LISTS.lock().unwrap()[bucket].clear();
        let allocator = if compute {
            crate::allocators::COMPUTE
        } else {
            crate::allocators::DIRECT
        };
        let kind = kind_of(&crate::allocators::closed_list(allocator, &host.device).unwrap());

        let small = host.small_list_for(compute).unwrap();
        assert_eq!(kind_of(&small.1), kind);
        let first = small.1.as_raw();
        put_back(compute, 0, small);
        assert_eq!(small_pool_len(bucket), 1, "kept in the bucket of its kind");
        assert_eq!(small_pool_len(1 - bucket), 0);

        // Finished (number 0): the same list again, out of the pool.
        let small = host.small_list_for(compute).unwrap();
        assert_eq!(small.1.as_raw(), first, "a finished list is used again");
        assert_eq!(small_pool_len(bucket), 0);
        put_back(compute, u64::MAX, small);

        // Not finished: new lists; the kept one stays with its allocator.
        let second = host.small_list_for(compute).unwrap();
        let third = host.small_list_for(compute).unwrap();
        let (second_raw, third_raw) = (second.1.as_raw(), third.1.as_raw());
        assert!(second_raw != first && third_raw != first && second_raw != third_raw);
        put_back(compute, 0, second);
        put_back(compute, 0, third);
        assert!(
            SMALL_LISTS.lock().unwrap()[bucket]
                .iter()
                .all(|(_, lease, ..)| lease.is_some())
        );

        // Two finished: the first kept is taken; every finished one left
        // gives its allocator back and stays.
        let small = host.small_list_for(compute).unwrap();
        assert_eq!(small.1.as_raw(), second_raw);
        {
            let pool = &SMALL_LISTS.lock().unwrap()[bucket];
            let left: Vec<_> = pool
                .iter()
                .map(|(n, lease, list, _)| (*n, lease.is_some(), list.as_raw()))
                .collect();
            assert_eq!(left, vec![(u64::MAX, true, first), (0, false, third_raw)]);
        }
        put_back(compute, 0, small);
        // The last finished one, then the first: in pool order.
        let small = host.small_list_for(compute).unwrap();
        assert_eq!(small.1.as_raw(), third_raw);
        put_back(compute, 0, small);
        SMALL_LISTS.lock().unwrap()[bucket].clear();
    }
    // `small_list` is the graphics bucket's.
    let small = host.small_list().unwrap();
    assert_eq!(kind_of(&small.1), D3D12_COMMAND_LIST_TYPE_DIRECT);
    put_back(false, 0, small);
    assert_eq!(small_pool_len(0), 1);
    assert_eq!(small_pool_len(1), 0);
    SMALL_LISTS.lock().unwrap()[0].clear();
}

#[test]
#[ignore = "needs a D3D12 device"]
fn a_copy_list_comes_back_once_its_submission_has_finished() {
    let _one = serial();
    let host = card();
    COPY_LISTS.lock().unwrap().clear();

    let copy = host.copy_list().unwrap();
    assert_eq!(kind_of(&copy.1), D3D12_COMMAND_LIST_TYPE_COPY);
    let first = copy.1.as_raw();
    put_back_copy(0, copy);
    assert_eq!(copy_pool_len(), 1);

    let copy = host.copy_list().unwrap();
    assert_eq!(copy.1.as_raw(), first, "a finished list is used again");
    assert_eq!(copy_pool_len(), 0);
    put_back_copy(u64::MAX, copy);

    let second = host.copy_list().unwrap();
    let third = host.copy_list().unwrap();
    let (second_raw, third_raw) = (second.1.as_raw(), third.1.as_raw());
    assert!(second_raw != first && third_raw != first && second_raw != third_raw);
    put_back_copy(0, second);
    put_back_copy(0, third);
    let copy = host.copy_list().unwrap();
    assert_eq!(copy.1.as_raw(), second_raw);
    {
        let pool = COPY_LISTS.lock().unwrap();
        let left: Vec<_> = pool
            .iter()
            .map(|(n, lease, list)| (*n, lease.is_some(), list.as_raw()))
            .collect();
        assert_eq!(left, vec![(u64::MAX, true, first), (0, false, third_raw)]);
    }
    put_back_copy(0, copy);
    COPY_LISTS.lock().unwrap().clear();
}

#[test]
#[ignore = "needs a D3D12 device"]
fn a_sync_list_is_kept_for_its_submission_whatever_it_recorded() {
    let _one = serial();
    let host = card();
    for compute in [false, true] {
        let bucket = usize::from(compute);
        SMALL_LISTS.lock().unwrap()[bucket].clear();
        let made = LISTS[0].load(Relaxed);
        let sync = host.sync_list(u64::MAX - 1, compute);
        assert!(sync.is_some(), "the wait is recorded and the list closed");
        let pool = &SMALL_LISTS.lock().unwrap()[bucket];
        assert_eq!(pool.len(), 1);
        assert_eq!(
            pool[0].0,
            u64::MAX - 1,
            "kept until its submission has finished"
        );
        assert!(pool[0].1.is_some());
        assert!(pool[0].3.is_empty(), "it names no copies");
        let (sync_list, sync_alloc) = sync.unwrap();
        assert_ne!(sync_alloc, 0, "sync list must report its backing allocator");
        assert_eq!(
            sync_alloc,
            pool[0].1.as_ref().unwrap().allocator_raw(),
            "reported allocator matches the kept lease"
        );
        assert_eq!(
            sync_list.as_raw(),
            pool[0].2.as_raw(),
            "the list handed out is the one kept"
        );
        assert_eq!(
            LISTS[0].load(Relaxed),
            made,
            "a small list is not a counted host list"
        );
    }
    SMALL_LISTS.lock().unwrap()[0].clear();
    SMALL_LISTS.lock().unwrap()[1].clear();
}

#[test]
#[ignore = "needs a D3D12 device"]
fn sends_with_nothing_waiting_send_nothing() {
    let _one = serial();
    let host = card();
    let counts = copy_counts();
    let unsignalled = COPIES_UNSIGNALLED.load(Relaxed);
    let pools = (small_pool_len(0), small_pool_len(1), copy_pool_len());

    host.copy_send(5, &[]);
    host.copy_send_refs(5, &[]);
    host.pieces_send(5);
    host.small_send(5);
    let mut ahead = super::send_lists::AheadLists::default();
    host.small_and_heap_send(5, Some(&mut ahead));
    host.small_and_heap_send(5, None);
    host.texture_send(5, Some(&mut ahead));
    host.texture_send(5, None);
    host.object_send(5, Some(&mut ahead));
    host.object_send(5, None);

    assert!(ahead.is_empty(), "no list is handed to the submission");
    assert_eq!(copy_counts(), counts, "nothing reaches the copy queue");
    assert_eq!(COPIES_UNSIGNALLED.load(Relaxed), unsignalled);
    assert_eq!(
        (small_pool_len(0), small_pool_len(1), copy_pool_len()),
        pools,
        "no list is kept"
    );
}

#[test]
#[ignore = "needs a D3D12 device"]
fn copy_sends_count_copies_bytes_and_lists_by_class() {
    let _one = serial();
    let host = card();
    let pool = crate::hostmem::HostPool::Upload;
    let (from, _data) = host.upload_buffer(pool, 4096).unwrap();
    let to = host.uav_buffer(pool, 4096).unwrap();
    let batched = crate::perf_flags::opt_copy_batch();
    COPY_LISTS.lock().unwrap().clear();

    // Two copies writing apart: one run, one list.
    let before = copy_counts();
    COPIES_UNSIGNALLED.store(false, Relaxed);
    let apart = [
        UploadCopy {
            class: SendKind::TakenBuffer,
            dest: to.clone(),
            source: from.clone(),
            offset: 0,
            dest_at: 64,
            bytes: 256,
        },
        UploadCopy {
            class: SendKind::TakenBuffer,
            dest: to.clone(),
            source: from.clone(),
            offset: 512,
            dest_at: 1024,
            bytes: 128,
        },
    ];
    host.copy_send(u64::MAX, &apart);
    let after = copy_counts();
    let taken = 2 * SendKind::TakenBuffer as usize;
    assert_eq!(after[taken] - before[taken], 2, "copies of the class");
    assert_eq!(
        after[taken + 1] - before[taken + 1],
        384,
        "bytes of the class"
    );
    assert_eq!(after[COPY_LIST_COUNT] - before[COPY_LIST_COUNT], 1, "lists");
    assert_eq!(
        after[COPY_SIGNAL_COUNT], before[COPY_SIGNAL_COUNT],
        "no signal here"
    );
    for class in [SendKind::HeapFeed, SendKind::Object, SendKind::Pieces] {
        let at = 2 * class as usize;
        assert_eq!(after[at], before[at]);
        assert_eq!(after[at + 1], before[at + 1]);
    }
    assert!(
        COPIES_UNSIGNALLED.load(Relaxed),
        "the copy queue's fence is owed a signal"
    );
    {
        let pool = COPY_LISTS.lock().unwrap();
        assert_eq!(pool.len(), 1);
        assert_eq!(pool[0].0, u64::MAX);
    }

    // Two copies writing the same bytes in part: two runs; one list with a
    // barrier between them when batched, a list each otherwise.
    let before = copy_counts();
    let refs = [
        UploadCopyRef {
            class: SendKind::Object,
            dest: &to,
            source: &from,
            offset: 0,
            dest_at: 32,
            bytes: 256,
        },
        UploadCopyRef {
            class: SendKind::Object,
            dest: &to,
            source: &from,
            offset: 1024,
            dest_at: 160,
            bytes: 256,
        },
    ];
    host.copy_send_refs(u64::MAX, &refs);
    let after = copy_counts();
    let object = 2 * SendKind::Object as usize;
    assert_eq!(after[object] - before[object], 2);
    assert_eq!(after[object + 1] - before[object + 1], 512);
    let lists = if batched { 1 } else { 2 };
    assert_eq!(after[COPY_LIST_COUNT] - before[COPY_LIST_COUNT], lists);
    assert_eq!(copy_pool_len(), 1 + lists as usize);

    settle(host, &host.copy_queue);
    COPY_LISTS.lock().unwrap().clear();
}

#[test]
#[ignore = "needs a D3D12 device"]
fn queue_clocks_read_both_host_queues() {
    let _one = serial();
    let host = card();
    let both = [crate::queues::MAIN, crate::queues::COMPUTE];
    for queue in both {
        let (now, hz) = host.queue_clock(queue).expect("a clock");
        assert!(now > 0);
        assert!(hz > 0);
    }
}

#[test]
#[ignore = "needs a D3D12 device"]
fn pix_scopes_are_tracked_on_the_queue_of_their_kind() {
    let _one = serial();
    let host = card();
    let graphics_kind = 1;
    let queue = crate::queues::for_kind(graphics_kind);
    let depth = |q: usize| host.pix_queue_events[q].lock().unwrap().open_depth();
    let other = 1 - queue;
    let other_depth = depth(other);
    assert_eq!(depth(queue), 0);

    host.queue_pix_set_marker(graphics_kind, "marker");
    assert_eq!(depth(queue), 0, "a marker opens no scope");

    use crate::pix::BeginOutcome::Pushed;
    assert_eq!(
        host.begin_queue_pix_event(graphics_kind, 11, "outer"),
        Pushed
    );
    assert_eq!(
        host.begin_queue_pix_event(graphics_kind, 12, "inner"),
        Pushed
    );
    assert_eq!(depth(queue), 2);
    assert_eq!(
        host.pix_queue_events[queue].lock().unwrap().innermost(),
        Some((12, "inner"))
    );

    // The outer owner's end closes its scope; the other's is opened again.
    host.queue_pix_end_event(graphics_kind, 11);
    assert_eq!(depth(queue), 1);
    assert_eq!(
        host.pix_queue_events[queue].lock().unwrap().innermost(),
        Some((12, "inner"))
    );

    assert_eq!(
        host.begin_queue_pix_event(graphics_kind, 13, "third"),
        Pushed
    );
    host.queue_pix_drop_owner(graphics_kind, 12);
    assert_eq!(depth(queue), 1);
    assert_eq!(
        host.pix_queue_events[queue].lock().unwrap().innermost(),
        Some((13, "third"))
    );
    host.queue_pix_end_event(graphics_kind, 13);
    assert_eq!(depth(queue), 0);
    assert_eq!(
        depth(other),
        other_depth,
        "the other queue's scopes are untouched"
    );
}
