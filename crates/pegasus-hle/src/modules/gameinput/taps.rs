//! Short-press digital input latch for keyboard/mouse-to-gamepad emulation.
//!
//! Because keyboard polling runs faster than the title's frame read cadence,
//! a brief press-and-release edge can complete between two `GameInput` polls.
//! Each pad slot retains freshly asserted digital button and trigger edges for
//! one title read (up to [`LATCH_WINDOW_US`]) while keeping analog stick axes
//! unlatched and discarding latched edges whenever capture deactivates.

use super::PadState;

/// Digital button mask occupying bits `0..14` of `PadState::buttons`.
const DIGITAL_BUTTON_MASK: u32 = 0x3FFF;
/// Analog trigger threshold above which a digital trigger edge is detected.
const TRIGGER_DIGITAL_THRESHOLD: f32 = 0.5;
/// Maximum lifetime of an unconsumed digital tap, in microseconds (100 ms).
const LATCH_WINDOW_US: u64 = 100_000;

const TOTAL_CHANNELS: usize = 16;
const LEFT_TRIGGER_CH: usize = 14;
const RIGHT_TRIGGER_CH: usize = 15;

/// Per-slot digital edge latch preserving transient presses across polls.
#[derive(Default)]
pub(super) struct Taps {
    last_sampled: u16,
    deadlines_us: [Option<u64>; TOTAL_CHANNELS],
}

fn encode_digital_channels(pad: PadState) -> u16 {
    let mut mask = (pad.buttons & DIGITAL_BUTTON_MASK) as u16;
    if pad.left_trigger > TRIGGER_DIGITAL_THRESHOLD {
        mask |= 1u16 << LEFT_TRIGGER_CH;
    }
    if pad.right_trigger > TRIGGER_DIGITAL_THRESHOLD {
        mask |= 1u16 << RIGHT_TRIGGER_CH;
    }
    mask
}

impl Taps {
    /// Updates rising-edge latches for `sampled` at microsecond timestamp `now_us`
    /// and returns `sampled` merged with any still-valid unconsumed taps.
    pub(super) fn poll(&mut self, sampled: PadState, active: bool, now_us: u64) -> PadState {
        if !active {
            self.clear();
            return sampled;
        }

        let current_mask = encode_digital_channels(sampled);
        let rising_mask = current_mask & !self.last_sampled;
        self.last_sampled = current_mask;

        let next_deadline = now_us.saturating_add(LATCH_WINDOW_US);
        let mut latched_buttons = 0u32;

        for (ch, slot_deadline) in self.deadlines_us.iter_mut().enumerate() {
            let bit = 1u16 << ch;
            if (rising_mask & bit) != 0 {
                *slot_deadline = Some(next_deadline);
            } else if slot_deadline.is_some_and(|exp| now_us >= exp) {
                *slot_deadline = None;
            }
            if ch < LEFT_TRIGGER_CH && slot_deadline.is_some() {
                latched_buttons |= 1u32 << ch;
            }
        }

        let mut merged = sampled;
        merged.buttons |= latched_buttons;
        if self.deadlines_us[LEFT_TRIGGER_CH].is_some() {
            merged.left_trigger = 1.0;
        }
        if self.deadlines_us[RIGHT_TRIGGER_CH].is_some() {
            merged.right_trigger = 1.0;
        }
        merged
    }

    /// Acknowledges that `delivered` has been observed by the title, clearing
    /// the corresponding latched channels so a tap is reported at most once.
    pub(super) fn read(&mut self, delivered: PadState) {
        let ack_mask = encode_digital_channels(delivered);
        for (ch, slot_deadline) in self.deadlines_us.iter_mut().enumerate() {
            if (ack_mask & (1u16 << ch)) != 0 {
                *slot_deadline = None;
            }
        }
    }

    fn clear(&mut self) {
        self.last_sampled = 0;
        self.deadlines_us = [None; TOTAL_CHANNELS];
    }
}

#[cfg(test)]
mod tap_tests {
    use super::Taps;
    use crate::modules::gameinput::{A, B, PadState};

    #[test]
    fn brief_tap_survives_until_consumed_independently_per_slot() {
        let idle = PadState::default();
        let tap = PadState {
            buttons: A,
            right_trigger: 1.0,
            ..idle
        };

        let mut per_device = [Taps::default(), Taps::default()];
        for latch in &mut per_device {
            let _ = latch.poll(tap, true, 10_000);
            assert_eq!(latch.poll(idle, true, 26_000), tap);
        }

        // Consuming on slot 1 must not disturb slot 0.
        per_device[1].read(tap);
        assert_eq!(per_device[1].poll(idle, true, 34_000), idle);

        let seen_on_zero = per_device[0].poll(idle, true, 34_000);
        assert_eq!(seen_on_zero, tap);
        per_device[0].read(seen_on_zero);
        assert_eq!(per_device[0].poll(idle, true, 42_000), idle);
    }

    #[test]
    fn channels_expire_separately_and_inactive_clears_pending_taps() {
        let mut latch = Taps::default();
        let idle = PadState::default();

        // First press includes analog right_x, which must never be latched.
        let first = PadState {
            left_trigger: 1.0,
            right_x: 0.75,
            ..idle
        };
        let _ = latch.poll(first, true, 1_000);

        // Second press occurs 80 ms later on a different button.
        let second = PadState { buttons: B, ..idle };
        let _ = latch.poll(second, true, 81_000);

        // At 101 ms, the first press expires while the second remains latched.
        let after_first_expiry = latch.poll(idle, true, 101_000);
        assert_eq!(after_first_expiry, second);

        // Losing capture immediately flushes remaining latches and does not replay on return.
        assert_eq!(latch.poll(idle, false, 106_000), idle);
        assert_eq!(latch.poll(idle, true, 112_000), idle);
    }
}
