//! Pins for what is said when the host device is lost: where a faulting
//! address lies against a command's source, which commands of a stopped
//! list may have been running, the trail of recent host work and what the
//! submitting thread was doing.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_AUTO_BREADCRUMB_OP, D3D12_AUTO_BREADCRUMB_OP_DISPATCH,
    D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED, D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER,
    D3D12_AUTO_BREADCRUMB_OP_SETMARKER,
};

use super::*;

/// The trail and the submitting thread's phase are process-wide.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

const BAR: D3D12_AUTO_BREADCRUMB_OP = D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
const MARK: D3D12_AUTO_BREADCRUMB_OP = D3D12_AUTO_BREADCRUMB_OP_SETMARKER;
const DRAW: D3D12_AUTO_BREADCRUMB_OP = D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED;
const DISP: D3D12_AUTO_BREADCRUMB_OP = D3D12_AUTO_BREADCRUMB_OP_DISPATCH;

#[test]
fn a_fault_is_placed_below_inside_or_past_the_source() {
    assert_eq!(
        fault_in(0x1000, (0x1800, 0x100)),
        " (fault 0x800 below its source)"
    );
    assert_eq!(fault_in(0x1800, (0x1800, 0x100)), " (fault at source +0x0)");
    assert_eq!(
        fault_in(0x18ff, (0x1800, 0x100)),
        " (fault at source +0xff)"
    );
    assert_eq!(
        fault_in(0x1900, (0x1800, 0x100)),
        " (fault 0x0 past its source's end)"
    );
    assert_eq!(
        fault_in(0x2000, (0x1800, 0x100)),
        " (fault 0x700 past its source's end)"
    );
}

#[test]
fn in_flight_spans_the_barriers_around_the_stop() {
    // 0 bar, 1 mark, 2 draw, 3 mark, 4 draw, 5 draw, 6 bar, 7 disp
    let history = [BAR, MARK, DRAW, MARK, DRAW, DRAW, BAR, DISP];
    let markers = vec![(1, "first".to_owned()), (3, "second".to_owned())];
    assert_eq!(
        in_flight(&history, &markers, 4),
        ", commands 1..6 between its barriers:; command 2 (op 3): first; command 4 (op 3): second; \
         command 5 (op 3): no marker"
    );
    // Stopped at the barrier itself: the span still holds it.
    assert_eq!(
        in_flight(&history, &markers, 6),
        ", commands 1..7 between its barriers:; command 2 (op 3): first; command 4 (op 3): second; \
         command 5 (op 3): no marker; command 6 (op 15): no marker"
    );
    // After the last barrier, to the end.
    assert_eq!(
        in_flight(&history, &[], 7),
        ", commands 7..8 between its barriers:; command 7 (op 6): no marker"
    );
}

#[test]
fn in_flight_starts_four_before_the_stop_and_shows_twelve() {
    let mut history = vec![BAR];
    history.extend(std::iter::repeat_n(DRAW, 40));
    let text = in_flight(&history, &[], 20);
    assert!(
        text.starts_with(", commands 1..41 between its barriers:; command 16 (op 3): no marker; ")
    );
    assert_eq!(text.matches("; command ").count(), 12);
    assert!(text.ends_with("; command 27 (op 3): no marker"));
    // Without a barrier before, the span starts at the list's start.
    let history = [DRAW, DRAW, DISP, DRAW];
    assert_eq!(
        in_flight(&history, &[], 1),
        ", commands 0..4 between its barriers:; command 0 (op 3): no marker; command 1 (op 3): no marker; \
         command 2 (op 6): no marker; command 3 (op 3): no marker"
    );
}

#[test]
fn the_trail_keeps_the_newest_ninety_six() {
    let _s = serial();
    for i in 0..200 {
        trail(|| format!("pin trail entry {i}"));
    }
    let text = removal_context();
    assert!(
        text.contains("; the last 96 things done, newest last:"),
        "{text}"
    );
    assert!(!text.contains("pin trail entry 103\n") && !text.ends_with("pin trail entry 103"));
    let thread = thread_id();
    assert!(
        text.contains(&format!(
            " ms before, thread {thread}: pin trail entry 104\n"
        )),
        "{text}"
    );
    assert!(
        text.ends_with(&format!(" ms before, thread {thread}: pin trail entry 199")),
        "{text}"
    );
    let lines: Vec<&str> = text.lines().skip(1).collect();
    assert_eq!(lines.len(), 96);
    assert!(
        lines
            .iter()
            .all(|l| l.starts_with("  ") && l.contains(" ms before, thread "))
    );
}

#[test]
fn the_submitting_thread_says_its_phase() {
    let _s = serial();
    // The report reads the submission numbers, which the retirement tests
    // set from their own threads; their lock keeps the numbers still.
    let _numbers = retirement::NUMBERS_IN_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (phase, words) in [
        (0, "between submissions"),
        (1, "preparing a submission"),
        (2, "waiting for the card to run a submission"),
        (3, "copying back what a submission wrote"),
        (9, "copying back what a submission wrote"),
    ] {
        note_submit_phase(phase, 7);
        let now = submit_phase_now();
        assert!(
            now.starts_with(&format!(
                "the submitting thread is {words} (of 7 lists) for "
            )),
            "{now}"
        );
        assert!(now.ends_with(" ms"));
        let context = removal_context();
        assert!(
            context.starts_with(&format!("the submitting thread was {words}")),
            "{context}"
        );
        let tail = if phase == 2 {
            ", of 7 lists, for ".to_owned()
        } else {
            let open = STARTED
                .load(Ordering::Relaxed)
                .saturating_sub(FINISHED.load(Ordering::Relaxed));
            if open == 0 {
                " (nothing of ours was running on the card), of 7 lists".to_owned()
            } else {
                format!(" ({open} submissions started and not finished), of 7 lists")
            }
        };
        assert!(
            context[format!("the submitting thread was {words}").len()..].starts_with(&tail),
            "{context}"
        );
        assert!(context.contains("; objects let go at once "));
        assert!(context.contains(" and after a running submission "));
        assert!(context.contains("; submissions started "));
    }
    note_submit_phase(0, 0);
}
