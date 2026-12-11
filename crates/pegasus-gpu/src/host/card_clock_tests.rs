//! Pins for the card's clock and the presents-ahead counters: what the
//! frame-rate line reads and resets, and when the "both queues busy"
//! stretch starts and ends. The counters are process-wide, so every test
//! here takes [`SERIAL`] first.

use std::sync::Mutex;
use std::time::Duration;

use super::*;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

use super::card_clock::submitter_worked_us;
use super::card_clock::test_access::{
    both_after, clock_counter, clock_counter_set, landed_most_us, presents_forget, presents_view,
};

fn pause_ms(ms: u64) {
    std::thread::sleep(Duration::from_millis(ms));
}

fn clock_counters_clear() {
    for i in 0..6 {
        clock_counter_set(i, 0);
    }
}

#[test]
fn nothing_is_counted_before_the_first_present() {
    let _s = serial();
    presents_forget();
    note_presents_landed(10);
    say_presents_ahead();
    assert_eq!(presents_view(), None);
}

#[test]
fn presents_sum_their_air_and_calls_and_keep_the_most() {
    let _s = serial();
    presents_forget();
    note_present_sent(5, 2, Duration::from_micros(1500));
    note_present_sent(6, 4, Duration::from_micros(700));
    note_present_sent(9, 1, Duration::from_micros(2100));
    assert_eq!(presents_view(), Some((3, (7, 4), (4300, 2100), 0, 3)));
}

#[test]
fn landing_stops_at_the_first_present_flown_later() {
    let _s = serial();
    presents_forget();
    note_present_sent(5, 0, Duration::ZERO);
    note_present_sent(6, 0, Duration::ZERO);
    note_present_sent(9, 0, Duration::ZERO);
    std::thread::sleep(Duration::from_millis(2));
    note_presents_landed(4);
    assert_eq!(presents_view().unwrap().3, 0);
    note_presents_landed(6);
    let v = presents_view().unwrap();
    assert_eq!((v.3, v.4), (2, 1));
    let (sum, most) = landed_most_us();
    assert!(most >= 2000 && sum >= 2 * 2000 && most <= sum);
    note_presents_landed(9);
    let v = presents_view().unwrap();
    assert_eq!((v.3, v.4), (3, 0));
}

#[test]
fn the_line_resets_all_but_the_presents_still_flying() {
    let _s = serial();
    presents_forget();
    note_present_sent(1, 3, Duration::from_micros(400));
    note_present_sent(2, 1, Duration::from_micros(900));
    note_presents_landed(1);
    say_presents_ahead();
    assert_eq!(presents_view(), Some((0, (0, 0), (0, 0), 0, 1)));
    assert_eq!(landed_most_us(), (0, 0));
    // A line with no present since the last one changes nothing.
    say_presents_ahead();
    assert_eq!(presents_view(), Some((0, (0, 0), (0, 0), 0, 1)));
    note_presents_landed(2);
    assert_eq!(presents_view().unwrap().3, 1);
}

#[test]
fn the_clock_line_gives_the_busy_share_and_starts_over() {
    let _s = serial();
    clock_counters_clear();
    // 4 ms idle over 2 frames: 2 ms of an 8 ms frame idle.
    clock_counter_set(0, 4000);
    for i in 1..6 {
        clock_counter_set(i, 1000 * i as u64);
    }
    assert!((say_card_clock(2.0, 8.0) - 75.0).abs() < 1e-9);
    for i in 0..6 {
        assert_eq!(clock_counter(i), 0, "counter {i} not reset");
    }
    // Nothing idle: all busy.
    assert_eq!(say_card_clock(1.0, 16.0), 100.0);
    // More idle than the frame: clamped to none.
    clock_counter_set(0, 50_000);
    assert_eq!(say_card_clock(1.0, 16.0), 0.0);
    // No frame time: 0, and the counters still start over.
    clock_counter_set(0, 1000);
    clock_counter_set(3, 1000);
    assert_eq!(say_card_clock(1.0, 0.0), 0.0);
    assert_eq!((clock_counter(0), clock_counter(3)), (0, 0));
    clock_counter_set(0, 1000);
    assert_eq!(say_card_clock(1.0, -1.0), 0.0);
}

#[test]
fn the_submitting_thread_counts_only_its_working_time() {
    let _s = serial();
    // Leave any stretch an earlier test began, then count from here.
    submitter_working(false);
    let start = submitter_worked_us();
    assert!(!submitter_working(true), "it was not working");
    pause_ms(3);
    let mid = submitter_worked_us();
    assert!(mid >= start + 3000);
    assert!(submitter_working(true), "it was working");
    assert!(submitter_working(false));
    let stopped = submitter_worked_us();
    pause_ms(3);
    assert_eq!(submitter_worked_us(), stopped);
    assert!(!submitter_working(false));
}

#[test]
fn standing_for_the_card_adds_to_its_own_counter() {
    let _s = serial();
    clock_counters_clear();
    submitter_stood(std::time::Instant::now() - Duration::from_millis(5));
    assert!(clock_counter(2) >= 5000);
    for i in [0, 1, 3, 4, 5] {
        assert_eq!(clock_counter(i), 0);
    }
}

#[test]
fn both_queues_run_only_when_neither_is_idle_or_held() {
    let _s = serial();
    clock_counters_clear();
    // Starts when both run.
    assert!(both_after([false; 2], [false; 2], false));
    // A running stretch keeps on.
    assert!(both_after([false; 2], [false; 2], true));
    assert_eq!(clock_counter(3), 0);
    // Any idle or held queue ends it, and the stretch is counted.
    for (idle, held) in [
        ([true, false], [false; 2]),
        ([false, true], [false; 2]),
        ([false; 2], [true, false]),
        ([false; 2], [false, true]),
    ] {
        clock_counters_clear();
        assert!(!both_after(idle, held, true));
        assert!(clock_counter(3) >= 3000);
        // And does not start one.
        clock_counters_clear();
        assert!(!both_after(idle, held, false));
        assert_eq!(clock_counter(3), 0);
    }
}
