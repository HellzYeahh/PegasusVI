//! Checks of the queue's tables, its PIX tags and the order a line keeps.

use std::cell::RefCell;

use super::*;
use crate::pix::{BeginOutcome, DecodedMarker, EventKind, MAX_QUEUE_EVENT_DEPTH, QueueEventStack};

/// A queue object built in place, not handed out through COM.
fn bare_queue(open: bool) -> Queue {
    let desc = QueueDesc {
        list_type: 0,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let pix = PixTag::new();
    pix.open.store(open, Ordering::Relaxed);
    Queue {
        object: Object::new(&OLDER_TABLE),
        kind: desc.list_type,
        desc,
        line: Mutex::new(VecDeque::new()),
        pix,
    }
}

/// Two bare queues of kind 0 with distinct tags, on the same host queue.
fn twin_queues() -> (Queue, Queue) {
    let (first, second) = (bare_queue(false), bare_queue(false));
    for q in [&first, &second] {
        assert_eq!(q.kind, 0);
    }
    let host_queues = [&first, &second].map(|q| crate::queues::for_kind(q.kind));
    assert_eq!(host_queues[0], host_queues[1]);
    assert_ne!(first.pix.id, second.pix.id);
    (first, second)
}

/// Suspend and resume sit where newer titles call them (0xb8, 0xc0) and
/// succeed.
#[test]
fn newer_layout_has_suspend_and_resume_at_the_title_offsets() {
    let newer = method_table(true);
    let at = |offset: usize| newer[offset / size_of::<usize>()];
    assert_eq!(at(0xb8), suspend_x as *const ());
    assert_eq!(at(0xc0), resume_x as *const ());
    assert_eq!(resume_x(std::ptr::null_mut()), S_OK);
}

#[test]
fn marker_signal_and_wait_slots_in_both_layouts() {
    let shared: [*const (); 3] = [pix_marker as _, pix_begin as _, pix_end as _];
    let fences: [*const (); 2] = [signal as _, wait as _];
    let older = method_table(false);
    let newer = method_table(true);
    assert_eq!(older[11..14], shared);
    assert_eq!(newer[11..14], shared);
    assert_eq!(older[14..16], fences);
    assert_eq!(
        newer[14..16],
        [pix_gpu_marker as *const (), pix_timing_marker as *const ()]
    );
    assert_eq!(newer[16..18], fences);
}

#[test]
fn interleaved_events_of_two_queues_on_one_host_queue() {
    let (mut frame_q, mut compute_q) = twin_queues();
    let mut events = QueueEventStack::default();
    let seen = RefCell::new(Vec::<String>::new());
    let opened = |name: &str| {
        assert!(matches!(name, "Frame" | "Compute" | "Shadows"));
        seen.borrow_mut().push(format!("B:{name}"));
    };
    let closed = || seen.borrow_mut().push("E".to_string());

    frame_q
        .pix
        .begin(|id| events.open_scope(id, "Frame", opened));
    compute_q
        .pix
        .begin(|id| events.open_scope(id, "Compute", opened));
    frame_q
        .pix
        .begin(|id| events.open_scope(id, "Shadows", opened));
    assert!(frame_q.pix.open.load(Ordering::Acquire));
    assert!(compute_q.pix.open.load(Ordering::Acquire));

    // Ending the compute queue's event, which is under the frame queue's
    // "Shadows", closes both and opens "Shadows" again.
    compute_q
        .pix
        .end(|id| assert!(events.close_scope(id, opened, closed)));
    assert_eq!(
        *seen.borrow(),
        ["B:Frame", "B:Compute", "B:Shadows", "E", "E", "B:Shadows"]
    );
    assert_eq!(events.open_depth(), 2);

    compute_q
        .pix
        .begin(|id| events.open_scope(id, "Compute", opened));
    assert_eq!(events.open_depth(), 3);

    let mut frame_closed = 0;
    frame_q
        .pix
        .forget(|id| frame_closed = events.forget_owner(id, opened, closed));
    assert_eq!((frame_closed, events.open_depth()), (2, 1));

    let mut compute_closed = 0;
    compute_q.pix.forget(|id| {
        let reopen = |_: &str| unreachable!("nothing is left to reopen once both queues are gone");
        compute_closed = events.forget_owner(id, reopen, closed);
    });
    assert_eq!((compute_closed, events.open_depth()), (1, 0));

    let log = seen.borrow();
    let opens = log.iter().filter(|e| e.starts_with("B:")).count();
    let closes = log.iter().filter(|e| e.as_str() == "E").count();
    assert_eq!(opens, closes);
}

#[test]
fn a_full_stack_absorbs_both_queues_overflow_without_touching_the_other() {
    let (mut filler, mut late) = twin_queues();
    let mut events = QueueEventStack::default();
    let host_opens = std::cell::Cell::new(0usize);
    let host_closes = std::cell::Cell::new(0usize);
    let opened = |_: &str| host_opens.set(host_opens.get() + 1);
    let closed = || host_closes.set(host_closes.get() + 1);
    let depth = MAX_QUEUE_EVENT_DEPTH;
    let top_name = format!("q1-{}", depth - 1);

    // The first queue takes every slot of the shared events.
    for n in 0..depth {
        let name = format!("q1-{n}");
        filler.pix.begin(|id| {
            let got = events.open_scope(id, &name, opened);
            assert_eq!(got, BeginOutcome::Pushed);
            got
        });
    }
    assert!(filler.pix.open.load(Ordering::Acquire));
    assert!(!late.pix.open.load(Ordering::Acquire));
    assert_eq!(events.open_depth(), depth);
    assert_eq!(events.innermost(), Some((filler.pix.id, top_name.as_str())));
    assert_eq!((host_opens.get(), host_closes.get()), (depth, 0));

    let untouched = |events: &QueueEventStack, id: u64| {
        assert_eq!(events.open_depth(), depth);
        assert_eq!(events.innermost(), Some((id, top_name.as_str())));
    };

    // One more begin from the same queue is absorbed, and its end takes
    // back only the absorbed one.
    filler.pix.begin(|id| {
        let got = events.open_scope(id, "q1-overflow", opened);
        assert_eq!(got, BeginOutcome::Overflowed);
        got
    });
    assert_eq!(events.overflow_count(filler.pix.id), 1);
    assert_eq!(host_opens.get(), depth);
    filler
        .pix
        .end(|id| assert!(events.close_scope(id, opened, closed)));
    assert_eq!(events.overflow_count(filler.pix.id), 0);
    untouched(&events, filler.pix.id);
    assert_eq!(host_closes.get(), 0);

    // A begin from the other queue, which tracks nothing yet, is absorbed
    // too; its tag opens, so its end takes back its own overflow and closes
    // no host event.
    late.pix.begin(|id| {
        let got = events.open_scope(id, "q2-overflow-1", opened);
        assert_eq!(got, BeginOutcome::Overflowed);
        got
    });
    assert!(late.pix.open.load(Ordering::Acquire));
    assert_eq!(events.overflow_count(late.pix.id), 1);
    assert_eq!(host_opens.get(), depth);
    late.pix
        .end(|id| assert!(events.close_scope(id, opened, closed)));
    assert_eq!(events.overflow_count(late.pix.id), 0);
    assert_eq!(events.overflowing_owners(), 0);
    untouched(&events, filler.pix.id);
    assert_eq!(host_closes.get(), 0);

    // Two more absorbed begins, then the queue goes away without ending
    // them: its overflow is cleared and nothing else moves.
    for _ in 0..2 {
        late.pix.begin(|id| {
            let got = events.open_scope(id, "q2-overflow-leaked", opened);
            assert_eq!(got, BeginOutcome::Overflowed);
            got
        });
    }
    assert_eq!(events.overflow_count(late.pix.id), 2);
    let mut late_closed = usize::MAX;
    late.pix
        .forget(|id| late_closed = events.forget_owner(id, opened, closed));
    assert_eq!(late_closed, 0);
    assert!(!late.pix.open.load(Ordering::Acquire));
    assert_eq!(events.overflow_count(late.pix.id), 0);
    assert_eq!(events.overflowing_owners(), 0);
    untouched(&events, filler.pix.id);
    assert_eq!(host_closes.get(), 0);

    // The first queue going away closes all its scopes: opens and closes
    // on the host match.
    let mut filler_closed = 0;
    filler
        .pix
        .forget(|id| filler_closed = events.forget_owner(id, opened, closed));
    assert_eq!(filler_closed, depth);
    assert_eq!(events.open_depth(), 0);
    assert_eq!((host_opens.get(), host_closes.get()), (depth, depth));
}

#[test]
fn closing_an_open_tag_with_no_host_leaves_d3d12_alone() {
    let no_host = std::sync::OnceLock::<Option<host::Host>>::new();
    let mut q = bare_queue(true);
    q.close_pix(&no_host);
    assert!(no_host.get().is_none());
    assert!(!q.pix.open.load(Ordering::Relaxed));
}

#[test]
fn markers_keep_their_place_between_waits_and_signals() {
    let _serial = super::pins::adapter::serial();

    let progress_at = |fence: This| crate::fence::value(fence);
    let fence_at = |start: u64| {
        let mut made: This = std::ptr::null();
        let iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(std::ptr::null(), start, 0, iid, &mut made),
            S_OK
        );
        made
    };
    let let_go = |object: This| {
        // SAFETY: slot 2 of every object's table is its release.
        let free: extern "system" fn(This) -> u32 =
            unsafe { std::mem::transmute(*(*object).table().add(2)) };
        free(object);
    };
    let named = |kind: EventKind, name: &str| DecodedMarker {
        kind,
        name: name.to_string(),
        ..DecodedMarker::closing()
    };
    let must_wait = |why: &'static str| move |_: &Queue, _: Mark| panic!("{why}");

    let desc = QueueDesc {
        list_type: 0,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let mut made: This = std::ptr::null();
    assert_eq!(
        create(std::ptr::null(), &desc, &QUEUE_IIDS[0], &mut made),
        S_OK
    );
    let (first_gate, second_gate, progress) = (fence_at(0), fence_at(0), fence_at(0));

    // The queue stands at the first gate (1); markers and signals line up.
    assert_eq!(wait(made, first_gate, 1), S_OK);
    let open = named(EventKind::BeginEvent, "Frame");
    mark_with(made, open, true, must_wait("held behind the first gate"));
    assert_eq!(signal(made, progress, 10), S_OK);
    let point = named(EventKind::SetMarker, "AfterTen");
    mark_with(made, point, true, must_wait("held behind the first gate"));
    assert_eq!(wait(made, second_gate, 2), S_OK);
    let close = DecodedMarker::closing();
    mark_with(made, close, true, must_wait("held behind the second gate"));
    assert_eq!(signal(made, progress, 20), S_OK);

    let sent = RefCell::new(Vec::<(Mark, u64)>::new());
    let pass = || {
        line::run_lines_with(|_, mark| {
            sent.borrow_mut()
                .push((mark, crate::fence::value(progress)));
        });
    };
    {
        let _held = line::take_pass(PassReleaser::Fence);

        // The first gate is still at 0: nothing goes.
        pass();
        assert!(sent.borrow().is_empty());
        assert_eq!(progress_at(progress), 0);

        // At the first gate: the begin (progress 0), the signal of 10, the
        // marker (progress 10); then the second gate stops the line.
        crate::fence::set(first_gate, 1);
        pass();
        assert_eq!(
            *sent.borrow(),
            [
                (Mark::Open("Frame".into()), 0),
                (Mark::Point("AfterTen".into()), 10)
            ]
        );
        assert_eq!(progress_at(progress), 10);

        // At the second gate: the end (progress 10), the signal of 20; the
        // line is empty and the queue leaves the standing list.
        crate::fence::set(second_gate, 2);
        pass();
    }
    assert_eq!(
        *sent.borrow(),
        [
            (Mark::Open("Frame".into()), 0),
            (Mark::Point("AfterTen".into()), 10),
            (Mark::Close, 10),
        ]
    );
    assert_eq!(progress_at(progress), 20);
    assert!(!line::standing().contains(&(made as usize)));

    for object in [made, first_gate, second_gate, progress] {
        let_go(object);
    }
}

#[test]
fn standing_count_and_vecdeque_fifo_track_stand_drain_overflow_and_release() {
    let _serial = super::pins::adapter::serial();

    let make_queue = || {
        let desc = QueueDesc {
            list_type: 0,
            priority: 0,
            flags: 0,
            node_mask: 0,
        };
        let mut made: This = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), &desc, &QUEUE_IIDS[0], &mut made),
            S_OK
        );
        made
    };
    let make_fence = |start: u64| {
        let mut made: This = std::ptr::null();
        let iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(std::ptr::null(), start, 0, iid, &mut made),
            S_OK
        );
        made
    };
    let let_go = |object: This| {
        // SAFETY: slot 2 of every object's table is its release.
        let free: extern "system" fn(This) -> u32 =
            unsafe { std::mem::transmute(*(*object).table().add(2)) };
        free(object);
    };

    assert_eq!(line::standing_count(), 0);
    assert!(line::standing().is_empty());

    // Spawn 10 queues (> INLINE_STANDING == 8) to cover both stack-inline and heap-fallback snapshots.
    let queues: Vec<This> = (0..10).map(|_| make_queue()).collect();
    let gate_a = make_fence(0);
    let gate_b = make_fence(0);
    let progress = make_fence(0);

    // Put queues 0..9 behind gate_a, and queue 9 behind gate_b (which will be released while standing).
    for (idx, &q) in queues.iter().enumerate() {
        let gate = if idx < 9 { gate_a } else { gate_b };
        assert_eq!(wait(q, gate, 1), S_OK);
        // Duplicate stand must not double-count.
        line::stand(q);
        assert_eq!(line::standing_count(), idx + 1);
        assert_eq!(line::standing().len(), idx + 1);
    }

    // Queue 0 gets multiple markers and signals to verify strict VecDeque FIFO pop order.
    let named = |label: &str| DecodedMarker {
        kind: EventKind::SetMarker,
        name: label.to_string(),
        ..DecodedMarker::closing()
    };
    let order = RefCell::new(Vec::<String>::new());
    for i in 0..5 {
        mark_with(queues[0], named(&format!("m{i}")), true, |_, _| {
            panic!("must remain queued behind gate_a");
        });
    }
    assert_eq!(signal(queues[0], progress, 77), S_OK);

    // Releasing standing queue 9 drops it from STANDING and decrements STANDING_COUNT immediately.
    let_go(queues[9]);
    assert_eq!(line::standing_count(), 9);
    assert_eq!(line::standing().len(), 9);

    // Satisfy gate_a: run_lines exercises the >8 heap snapshot path and drains all 9 remaining queues.
    crate::fence::set(gate_a, 1);
    {
        let _pass = line::take_pass(PassReleaser::Fence);
        line::run_lines_with(|_, mark| {
            if let Mark::Point(name) = mark {
                order.borrow_mut().push(name);
            }
        });
    }
    assert_eq!(*order.borrow(), ["m0", "m1", "m2", "m3", "m4"]);
    assert_eq!(crate::fence::value(progress), 77);
    assert_eq!(line::standing_count(), 0);
    assert!(line::standing().is_empty());

    // Now test the inline <= 8 path with 2 queues and verify exact count back to 0.
    let gate_c = make_fence(0);
    assert_eq!(wait(queues[0], gate_c, 2), S_OK);
    assert_eq!(wait(queues[1], gate_c, 2), S_OK);
    assert_eq!(line::standing_count(), 2);
    crate::fence::set(gate_c, 2);
    release_held(PassReleaser::Fence);
    assert_eq!(line::standing_count(), 0);
    assert!(line::standing().is_empty());

    for &q in &queues[..9] {
        let_go(q);
    }
    for f in [gate_a, gate_b, gate_c, progress] {
        let_go(f);
    }
}
