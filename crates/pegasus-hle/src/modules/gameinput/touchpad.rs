//! Clean-room capacitive touchpad decoder and gesture state machine for Sony
//! DualSense, DualSense Edge, and DualShock 4 HID input reports.
//!
//! Supported report payloads (12-bit X/Y packed 4-byte contact descriptors):
//! - DualSense USB (`0x01`, `1920x1080`): 1 pair of contacts at `33..41`.
//! - DualSense Bluetooth (`0x31`, `1920x1080`): 1 pair of contacts at `34..42`.
//! - DualShock 4 USB (`0x01`, `1920x943`): packet count at byte `33` (max 3),
//!   followed by 9-byte timestamped contact packets starting at byte `34`.
//! - DualShock 4 Bluetooth (`0x11`, `1920x943`): packet count at byte `35` (max 4),
//!   followed by 9-byte timestamped contact packets starting at byte `36`.
//!
//! Controlled via `PEGASUS_DS_TOUCHPAD`:
//! - `0` / `off` / `false` / `no`: disable capacitive gestures (click stays `VIEW`).
//! - `map`: enable world-map 1-finger pan and 2-finger pinch-zoom only.
//! - `split`: full map navigation + gameplay 4-way swipes + right-half click = `MENU`.
//! - unset / `1` / `on` / `auto` (default): map navigation + gameplay 4-way swipes.

use std::sync::LazyLock;
use std::time::{Duration, Instant};

use super::{DOWN, LEFT, RIGHT, UP, playstation::Sony};

/// Surface resolution in raw capacitive sensor counts `(width, height)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SurfaceExtent {
    pub width_counts: u16,
    pub height_counts: u16,
}

impl SurfaceExtent {
    fn norm_x(self) -> f32 {
        f32::from(self.width_counts.saturating_sub(1).max(1))
    }

    fn norm_y(self) -> f32 {
        f32::from(self.height_counts.saturating_sub(1).max(1))
    }
}

pub(super) const DUALSENSE_EXTENT: SurfaceExtent = SurfaceExtent {
    width_counts: 1920,
    height_counts: 1080,
};

pub(super) const DUALSHOCK4_EXTENT: SurfaceExtent = SurfaceExtent {
    width_counts: 1920,
    height_counts: 943,
};

/// Duration a virtual D-pad swipe pulse stays active so 30 Hz title polls catch it.
pub(super) const SWIPE_PULSE_TTL: Duration = Duration::from_millis(80);

/// Tuning thresholds for world-map navigation and gameplay swipe recognition.
const DRAG_DEADZONE_NORM: f32 = 0.012;
const DRAG_GAIN: f32 = 1.0;
const PINCH_DEADZONE_NORM: f32 = 0.025;
const PINCH_NOTCHES_SCALE: f32 = 1100.0;
const PINCH_DISPATCH_MIN: i32 = 15;
const SWIPE_THRESHOLD_X: f32 = 0.28;
const SWIPE_THRESHOLD_Y: f32 = 0.32;
const SWIPE_DOMINANCE_RATIO: f32 = 1.6;
const SWIPE_WINDOW_LIMIT: Duration = Duration::from_millis(450);
const SWIPE_REFRACTORY: Duration = Duration::from_millis(150);

/// Operating policy selected by `PEGASUS_DS_TOUCHPAD`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TouchpadPolicy {
    Inactive,
    WorldMapOnly,
    Standard,
    SplitClick,
}

impl TouchpadPolicy {
    pub(super) fn allows_map_nav(self) -> bool {
        !matches!(self, Self::Inactive)
    }

    pub(super) fn allows_swipes(self) -> bool {
        matches!(self, Self::Standard | Self::SplitClick)
    }

    pub(super) fn allows_split_click(self) -> bool {
        matches!(self, Self::SplitClick)
    }
}

pub(super) fn parse_policy(raw: Option<&str>) -> TouchpadPolicy {
    let trimmed = match raw {
        Some(text) => text.trim(),
        None => return TouchpadPolicy::Standard,
    };
    if trimmed == "0"
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("no")
    {
        return TouchpadPolicy::Inactive;
    }
    if trimmed.eq_ignore_ascii_case("map") {
        return TouchpadPolicy::WorldMapOnly;
    }
    if trimmed.eq_ignore_ascii_case("split") {
        return TouchpadPolicy::SplitClick;
    }
    TouchpadPolicy::Standard
}

pub(super) fn active_policy() -> TouchpadPolicy {
    static POLICY: LazyLock<TouchpadPolicy> = LazyLock::new(|| {
        parse_policy(
            pegasus_core::env::var("PEGASUS_DS_TOUCHPAD")
                .ok()
                .as_deref(),
        )
    });
    *POLICY
}

/// Decoded single capacitive finger contact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FingerContact {
    pub tracking_id: u8,
    pub pos_x: u16,
    pub pos_y: u16,
}

/// Active finger occupancy classification for one touch sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContactSet {
    Empty,
    Single(FingerContact),
    Dual(FingerContact, FingerContact),
}

/// One time-instant sample containing up to two simultaneous contacts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TouchSample {
    pub extent: SurfaceExtent,
    pub slots: [Option<FingerContact>; 2],
}

impl TouchSample {
    fn primary_contact(self) -> Option<FingerContact> {
        self.slots[0].or(self.slots[1])
    }

    fn classify(self) -> ContactSet {
        match self.slots {
            [Some(a), Some(b)] => ContactSet::Dual(a, b),
            [Some(a), None] | [None, Some(a)] => ContactSet::Single(a),
            [None, None] => ContactSet::Empty,
        }
    }
}

/// Inline ring of touch samples decoded from a single HID report (at most 4 on DS4 BT).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SampleBatch {
    entries: [TouchSample; 4],
    sample_count: usize,
}

impl SampleBatch {
    pub(super) fn samples(&self) -> &[TouchSample] {
        &self.entries[..self.sample_count]
    }

    fn append(&mut self, sample: TouchSample) {
        if self.sample_count < self.entries.len() {
            self.entries[self.sample_count] = sample;
            self.sample_count += 1;
        }
    }
}

/// Unpacks one 4-byte Sony capacitive slot (`[flags_id, x_lo, y_lo|x_hi, y_hi]`).
fn unpack_contact(slot: &[u8], extent: SurfaceExtent) -> Option<FingerContact> {
    if slot.len() < 4 || (slot[0] & 0x80) != 0 {
        return None;
    }
    let tracking_id = slot[0] & 0x7F;
    let raw_x = u16::from(slot[1]) | (u16::from(slot[2] & 0x0F) << 8);
    let raw_y = u16::from(slot[2] >> 4) | (u16::from(slot[3]) << 4);
    Some(FingerContact {
        tracking_id,
        pos_x: raw_x.min(extent.width_counts.saturating_sub(1)),
        pos_y: raw_y.min(extent.height_counts.saturating_sub(1)),
    })
}

fn unpack_sample(bytes: &[u8], extent: SurfaceExtent) -> TouchSample {
    TouchSample {
        extent,
        slots: [
            unpack_contact(&bytes[0..4], extent),
            unpack_contact(&bytes[4..8], extent),
        ],
    }
}

/// Extracts timestamped 9-byte DualShock 4 touch packets, emitting one explicit
/// empty sample when a full DS4 report carries `count == 0` so cached contact
/// coordinates clear promptly.
fn decode_ds4_packets(
    report: &[u8],
    count_offset: usize,
    first_packet: usize,
    max_packets: usize,
    out: &mut SampleBatch,
) {
    let packet_count = usize::from(report[count_offset]).min(max_packets);
    if packet_count == 0 {
        out.append(TouchSample {
            extent: DUALSHOCK4_EXTENT,
            slots: [None, None],
        });
        return;
    }
    for idx in 0..packet_count {
        let base = first_packet + idx * 9;
        if base + 9 <= report.len() {
            // Byte at `base` is the 8-bit packet timestamp; contact pair sits at `+1..+9`.
            out.append(unpack_sample(
                &report[base + 1..base + 9],
                DUALSHOCK4_EXTENT,
            ));
        }
    }
}

/// Parses capacitive touch samples from a DualSense or DualShock 4 HID input report.
pub(super) fn decode_hid_report(device: Sony, report: &[u8], over_bt: bool) -> SampleBatch {
    let mut out = SampleBatch::default();
    let Some(id) = report.first().copied() else {
        return out;
    };

    match device {
        Sony::DualSense => match (id, over_bt) {
            (0x01, false) if report.len() >= 41 => {
                out.append(unpack_sample(&report[33..41], DUALSENSE_EXTENT));
            }
            (0x31, true) if report.len() >= 42 => {
                out.append(unpack_sample(&report[34..42], DUALSENSE_EXTENT));
            }
            _ => {}
        },
        Sony::DualShock4 => match id {
            0x01 if report.len() >= 43 => decode_ds4_packets(report, 33, 34, 3, &mut out),
            0x11 if report.len() >= 45 => decode_ds4_packets(report, 35, 36, 4, &mut out),
            _ => {}
        },
    }

    out
}

/// Per-report context passed into [`GestureEngine::process`].
#[derive(Clone, Copy, Debug)]
pub(super) struct TouchContext {
    pub policy: TouchpadPolicy,
    pub click_pressed: bool,
    pub map_active: bool,
    pub menu_open: bool,
    pub timestamp: Instant,
}

/// Emitted navigation deltas and virtual button overrides from one report step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct TouchActions {
    /// World-map pan vector in normalized viewport units (`[dx, dy]`).
    pub pan_delta: [f32; 2],
    /// World-map zoom delta in Win32 mouse-wheel units (`120` = one detent).
    pub zoom_wheel: i32,
    /// Virtual D-pad mask triggered by a directional gameplay swipe.
    pub swipe_dpad: u32,
    /// Set when a modal transition (map toggle or settings menu) cancels pending pulses.
    pub cancel_pulse: bool,
    /// Set under `SplitClick` when the current physical click latched on the right half.
    pub click_to_menu: bool,
}

/// Explicit mutually exclusive gesture phase to prevent cross-gesture state drift.
#[derive(Clone, Copy, Debug, Default)]
enum GesturePhase {
    #[default]
    Ready,
    /// Ignoring contacts until every finger lifts off the surface.
    AwaitingLift,
    /// Single-finger world-map drag.
    MapDrag {
        finger_id: u8,
        origin_x: u16,
        origin_y: u16,
        prev_x: u16,
        prev_y: u16,
        active: bool,
    },
    /// Two-finger world-map pinch/spread zoom.
    MapPinch {
        ids: [u8; 2],
        origin_span: f32,
        prev_span: f32,
        wheel_residual: f32,
        active: bool,
    },
    /// Single-finger gameplay directional swipe candidate.
    GameplaySwipe {
        finger_id: u8,
        origin_x: u16,
        origin_y: u16,
        began_at: Instant,
        triggered: bool,
    },
}

/// Per-controller capacitive touchpad recognizer.
#[derive(Debug, Default)]
pub(super) struct GestureEngine {
    phase: GesturePhase,
    prev_map_active: bool,
    prev_click_pressed: bool,
    latched_right_click: bool,
    latest_sample: Option<TouchSample>,
    swipe_refractory_until: Option<Instant>,
}

impl GestureEngine {
    pub(super) fn create() -> Self {
        Self {
            phase: GesturePhase::Ready,
            prev_map_active: false,
            prev_click_pressed: false,
            latched_right_click: false,
            latest_sample: None,
            swipe_refractory_until: None,
        }
    }

    pub(super) fn clear_state(&mut self) {
        self.phase = GesturePhase::Ready;
        self.prev_map_active = false;
        self.prev_click_pressed = false;
        self.latched_right_click = false;
        self.latest_sample = None;
        self.swipe_refractory_until = None;
    }

    pub(super) fn process(&mut self, ctx: TouchContext, batch: &SampleBatch) -> TouchActions {
        let mut actions = TouchActions::default();
        if ctx.policy == TouchpadPolicy::Inactive {
            return actions;
        }

        if ctx.menu_open {
            self.phase = GesturePhase::AwaitingLift;
            self.latched_right_click = false;
            self.prev_click_pressed = ctx.click_pressed;
            self.prev_map_active = ctx.map_active;
            actions.cancel_pulse = true;
            return actions;
        }

        if ctx.map_active != self.prev_map_active {
            self.prev_map_active = ctx.map_active;
            self.phase = GesturePhase::AwaitingLift;
            actions.cancel_pulse = true;
        }

        if let Some(&newest) = batch.samples().last() {
            self.latest_sample = Some(newest);
        }

        actions.click_to_menu = self.evaluate_split_click(ctx.policy, ctx.click_pressed);
        self.prev_click_pressed = ctx.click_pressed;

        if ctx.click_pressed {
            self.phase = GesturePhase::AwaitingLift;
            return actions;
        }

        for &sample in batch.samples() {
            match sample.classify() {
                ContactSet::Empty => {
                    self.phase = GesturePhase::Ready;
                }
                ContactSet::Single(finger) => {
                    if matches!(self.phase, GesturePhase::AwaitingLift) {
                        continue;
                    }
                    if ctx.map_active && ctx.policy.allows_map_nav() {
                        self.step_map_drag(sample.extent, finger, &mut actions);
                    } else if !ctx.map_active && ctx.policy.allows_swipes() {
                        self.step_gameplay_swipe(
                            sample.extent,
                            finger,
                            ctx.timestamp,
                            &mut actions,
                        );
                    } else {
                        self.phase = GesturePhase::Ready;
                    }
                }
                ContactSet::Dual(first, second) => {
                    if matches!(self.phase, GesturePhase::AwaitingLift) {
                        continue;
                    }
                    if ctx.map_active && ctx.policy.allows_map_nav() {
                        self.step_map_pinch(sample.extent, first, second, &mut actions);
                    } else if !ctx.map_active && ctx.policy.allows_swipes() {
                        // Reject any single-finger swipe after lifting one finger from a 2-finger touch.
                        self.phase = GesturePhase::AwaitingLift;
                    } else {
                        self.phase = GesturePhase::Ready;
                    }
                }
            }
        }

        actions
    }

    /// Latches left vs right half on the physical click rising edge so sliding or
    /// lifting a finger before releasing the mechanical dome cannot flip VIEW <-> MENU.
    fn evaluate_split_click(&mut self, policy: TouchpadPolicy, click_pressed: bool) -> bool {
        if !policy.allows_split_click() {
            self.latched_right_click = false;
            return false;
        }
        if click_pressed && !self.prev_click_pressed {
            self.latched_right_click = self.latest_sample.is_some_and(|sample| {
                sample
                    .primary_contact()
                    .is_some_and(|contact| contact.pos_x >= sample.extent.width_counts / 2)
            });
        } else if !click_pressed {
            self.latched_right_click = false;
        }
        click_pressed && self.latched_right_click
    }

    fn step_map_drag(
        &mut self,
        extent: SurfaceExtent,
        finger: FingerContact,
        actions: &mut TouchActions,
    ) {
        let inv_w = extent.norm_x();
        let inv_h = extent.norm_y();

        if let GesturePhase::MapDrag {
            finger_id,
            origin_x,
            origin_y,
            ref mut prev_x,
            ref mut prev_y,
            ref mut active,
        } = self.phase
            && finger_id == finger.tracking_id
        {
            if !*active {
                let dx = (f32::from(finger.pos_x) - f32::from(origin_x)) / inv_w;
                let dy = (f32::from(finger.pos_y) - f32::from(origin_y)) / inv_h;
                if dx.hypot(dy) >= DRAG_DEADZONE_NORM {
                    *active = true;
                    *prev_x = finger.pos_x;
                    *prev_y = finger.pos_y;
                    actions.pan_delta[0] += dx * DRAG_GAIN;
                    actions.pan_delta[1] += dy * DRAG_GAIN;
                }
            } else {
                let dx = (f32::from(finger.pos_x) - f32::from(*prev_x)) / inv_w;
                let dy = (f32::from(finger.pos_y) - f32::from(*prev_y)) / inv_h;
                *prev_x = finger.pos_x;
                *prev_y = finger.pos_y;
                actions.pan_delta[0] += dx * DRAG_GAIN;
                actions.pan_delta[1] += dy * DRAG_GAIN;
            }
            return;
        }

        self.phase = GesturePhase::MapDrag {
            finger_id: finger.tracking_id,
            origin_x: finger.pos_x,
            origin_y: finger.pos_y,
            prev_x: finger.pos_x,
            prev_y: finger.pos_y,
            active: false,
        };
    }

    fn step_map_pinch(
        &mut self,
        extent: SurfaceExtent,
        first: FingerContact,
        second: FingerContact,
        actions: &mut TouchActions,
    ) {
        let scale = extent.norm_x();
        let span_x = (f32::from(second.pos_x) - f32::from(first.pos_x)) / scale;
        let span_y = (f32::from(second.pos_y) - f32::from(first.pos_y)) / scale;
        let span = span_x.hypot(span_y);

        if let GesturePhase::MapPinch {
            ids,
            origin_span,
            ref mut prev_span,
            ref mut wheel_residual,
            ref mut active,
        } = self.phase
            && ((ids[0] == first.tracking_id && ids[1] == second.tracking_id)
                || (ids[0] == second.tracking_id && ids[1] == first.tracking_id))
        {
            if !*active {
                let delta = span - origin_span;
                if delta.abs() >= PINCH_DEADZONE_NORM {
                    *active = true;
                    *prev_span = span;
                    *wheel_residual += delta * PINCH_NOTCHES_SCALE;
                }
            } else {
                let delta = span - *prev_span;
                *prev_span = span;
                *wheel_residual += delta * PINCH_NOTCHES_SCALE;
            }

            let whole_units = wheel_residual.trunc() as i32;
            if whole_units.abs() >= PINCH_DISPATCH_MIN {
                actions.zoom_wheel = actions.zoom_wheel.saturating_add(whole_units);
                *wheel_residual -= whole_units as f32;
            }
            return;
        }

        self.phase = GesturePhase::MapPinch {
            ids: [first.tracking_id, second.tracking_id],
            origin_span: span,
            prev_span: span,
            wheel_residual: 0.0,
            active: false,
        };
    }

    fn step_gameplay_swipe(
        &mut self,
        extent: SurfaceExtent,
        finger: FingerContact,
        timestamp: Instant,
        actions: &mut TouchActions,
    ) {
        if let GesturePhase::GameplaySwipe {
            finger_id,
            origin_x,
            origin_y,
            began_at,
            ref mut triggered,
        } = self.phase
            && finger_id == finger.tracking_id
        {
            if *triggered {
                return;
            }
            if timestamp.saturating_duration_since(began_at) > SWIPE_WINDOW_LIMIT {
                *triggered = true;
                return;
            }
            if self
                .swipe_refractory_until
                .is_some_and(|until| timestamp < until)
            {
                return;
            }

            let dx = (f32::from(finger.pos_x) - f32::from(origin_x)) / extent.norm_x();
            let dy = (f32::from(finger.pos_y) - f32::from(origin_y)) / extent.norm_y();
            let ax = dx.abs();
            let ay = dy.abs();

            let direction = if ax >= SWIPE_THRESHOLD_X && ax >= ay * SWIPE_DOMINANCE_RATIO {
                if dx.is_sign_positive() { RIGHT } else { LEFT }
            } else if ay >= SWIPE_THRESHOLD_Y && ay >= ax * SWIPE_DOMINANCE_RATIO {
                if dy.is_sign_negative() { UP } else { DOWN }
            } else {
                0
            };

            if direction != 0 {
                actions.swipe_dpad |= direction;
                *triggered = true;
                self.swipe_refractory_until = Some(timestamp + SWIPE_REFRACTORY);
            }
            return;
        }

        self.phase = GesturePhase::GameplaySwipe {
            finger_id: finger.tracking_id,
            origin_x: finger.pos_x,
            origin_y: finger.pos_y,
            began_at: timestamp,
            triggered: false,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at_ms(origin: Instant, ms: u64) -> Instant {
        origin + Duration::from_millis(ms)
    }

    fn pack_slot(contact: Option<(u8, u16, u16)>) -> [u8; 4] {
        match contact {
            Some((id, x, y)) => {
                let x_lo = x as u8;
                let x_hi = ((x >> 8) & 0x0F) as u8;
                let y_lo = ((y & 0x0F) as u8) << 4;
                let y_hi = (y >> 4) as u8;
                [id & 0x7F, x_lo, x_hi | y_lo, y_hi]
            }
            None => [0x80, 0, 0, 0],
        }
    }

    fn ds_usb_batch(slot0: Option<(u8, u16, u16)>, slot1: Option<(u8, u16, u16)>) -> SampleBatch {
        let mut raw = [0u8; 64];
        raw[0] = 0x01;
        raw[33..37].copy_from_slice(&pack_slot(slot0));
        raw[37..41].copy_from_slice(&pack_slot(slot1));
        decode_hid_report(Sony::DualSense, &raw, false)
    }

    fn build_dualsense_bt(
        slot0: Option<(u8, u16, u16)>,
        slot1: Option<(u8, u16, u16)>,
    ) -> [u8; 78] {
        let mut raw = [0u8; 78];
        raw[0] = 0x31;
        raw[34..38].copy_from_slice(&pack_slot(slot0));
        raw[38..42].copy_from_slice(&pack_slot(slot1));
        raw
    }

    type Ds4TouchPair = (Option<(u8, u16, u16)>, Option<(u8, u16, u16)>);

    fn build_ds4_report(over_bt: bool, frames: &[Ds4TouchPair]) -> Vec<u8> {
        let (mut buf, id, count_off, data_off) = if over_bt {
            (vec![0u8; 78], 0x11, 35, 36)
        } else {
            (vec![0u8; 64], 0x01, 33, 34)
        };
        buf[0] = id;
        buf[count_off] = frames.len() as u8;
        for (idx, &(s0, s1)) in frames.iter().enumerate() {
            let off = data_off + idx * 9;
            buf[off] = idx as u8;
            buf[off + 1..off + 5].copy_from_slice(&pack_slot(s0));
            buf[off + 5..off + 9].copy_from_slice(&pack_slot(s1));
        }
        buf
    }

    fn ctx(
        policy: TouchpadPolicy,
        click_pressed: bool,
        map_active: bool,
        menu_open: bool,
        timestamp: Instant,
    ) -> TouchContext {
        TouchContext {
            policy,
            click_pressed,
            map_active,
            menu_open,
            timestamp,
        }
    }

    #[test]
    fn policy_parser_handles_whitespace_case_and_defaults() {
        assert_eq!(parse_policy(None), TouchpadPolicy::Standard);
        assert_eq!(parse_policy(Some("")), TouchpadPolicy::Standard);
        assert_eq!(parse_policy(Some("auto")), TouchpadPolicy::Standard);
        assert_eq!(parse_policy(Some("1")), TouchpadPolicy::Standard);
        assert_eq!(parse_policy(Some(" 0 ")), TouchpadPolicy::Inactive);
        assert_eq!(parse_policy(Some("OFF")), TouchpadPolicy::Inactive);
        assert_eq!(parse_policy(Some("false")), TouchpadPolicy::Inactive);
        assert_eq!(parse_policy(Some("NO")), TouchpadPolicy::Inactive);
        assert_eq!(parse_policy(Some(" map ")), TouchpadPolicy::WorldMapOnly);
        assert_eq!(parse_policy(Some("SPLIT")), TouchpadPolicy::SplitClick);
    }

    #[test]
    fn dualsense_usb_and_bt_reports_decode_and_clamp_coordinates() {
        let batch = ds_usb_batch(Some((7, 1234, 567)), Some((8, 4095, 4095)));
        assert_eq!(batch.samples().len(), 1);
        let s = batch.samples()[0];
        assert_eq!(s.extent, DUALSENSE_EXTENT);
        assert_eq!(
            s.slots,
            [
                Some(FingerContact {
                    tracking_id: 7,
                    pos_x: 1234,
                    pos_y: 567,
                }),
                Some(FingerContact {
                    tracking_id: 8,
                    pos_x: 1919,
                    pos_y: 1079,
                }),
            ]
        );

        let bt = build_dualsense_bt(Some((3, 500, 200)), None);
        let batch_bt = decode_hid_report(Sony::DualSense, &bt, true);
        assert_eq!(batch_bt.samples().len(), 1);
        assert_eq!(
            batch_bt.samples()[0].slots,
            [
                Some(FingerContact {
                    tracking_id: 3,
                    pos_x: 500,
                    pos_y: 200,
                }),
                None,
            ]
        );

        // Short 10-byte DualSense Bluetooth 0x01 report carries no capacitive section.
        assert!(
            decode_hid_report(Sony::DualSense, &[0x01; 10], true)
                .samples()
                .is_empty()
        );
    }

    #[test]
    fn dualshock4_multi_packet_and_zero_count_reports_decode() {
        let usb = build_ds4_report(
            false,
            &[
                (Some((1, 100, 200)), None),
                (Some((1, 400, 300)), Some((2, 1600, 942))),
            ],
        );
        let batch_usb = decode_hid_report(Sony::DualShock4, &usb, false);
        assert_eq!(batch_usb.samples().len(), 2);
        assert_eq!(
            batch_usb.samples()[0].slots[0],
            Some(FingerContact {
                tracking_id: 1,
                pos_x: 100,
                pos_y: 200,
            })
        );
        let second = &batch_usb.samples()[1];
        let first_finger = FingerContact {
            tracking_id: 1,
            pos_x: 400,
            pos_y: 300,
        };
        assert_eq!(second.slots[0], Some(first_finger));
        assert_eq!(
            batch_usb.samples()[1].slots[1],
            Some(FingerContact {
                tracking_id: 2,
                pos_x: 1600,
                pos_y: 942,
            })
        );

        let bt = build_ds4_report(true, &[(Some((5, 1919, 942)), None)]);
        let batch_bt = decode_hid_report(Sony::DualShock4, &bt, true);
        assert_eq!(batch_bt.samples().len(), 1);
        assert_eq!(
            batch_bt.samples()[0].slots[0],
            Some(FingerContact {
                tracking_id: 5,
                pos_x: 1919,
                pos_y: 942,
            })
        );

        // Zero-count full DS4 reports emit one explicit empty frame to flush cached state.
        for over_bt in [false, true] {
            let empty_pkt = build_ds4_report(over_bt, &[]);
            assert_eq!(
                decode_hid_report(Sony::DualShock4, &empty_pkt, over_bt).samples(),
                &[TouchSample {
                    extent: DUALSHOCK4_EXTENT,
                    slots: [None, None],
                }]
            );
        }
        // A zero count wins over finger bytes still left in the report.
        for (mut stale, over_bt, count_at) in [(usb.clone(), false, 33), (bt.clone(), true, 35)] {
            stale[count_at] = 0;
            let flushed = decode_hid_report(Sony::DualShock4, &stale, over_bt);
            let empty = TouchSample {
                extent: DUALSHOCK4_EXTENT,
                slots: [None, None],
            };
            assert_eq!(flushed.samples(), &[empty], "over_bt={over_bt}");
        }
        // Short 10-byte DS4 Bluetooth report still produces an empty batch.
        assert!(
            decode_hid_report(Sony::DualShock4, &[0x01; 10], true)
                .samples()
                .is_empty()
        );
    }

    #[test]
    fn ds4_zero_count_flushes_cached_right_half_before_split_click() {
        let base = Instant::now();
        for over_bt in [false, true] {
            let mut engine = GestureEngine::create();
            let right_pkt = build_ds4_report(over_bt, &[(Some((1, 1500, 450)), None)]);
            let empty_pkt = build_ds4_report(over_bt, &[]);

            let right_batch = decode_hid_report(Sony::DualShock4, &right_pkt, over_bt);
            let empty_batch = decode_hid_report(Sony::DualShock4, &empty_pkt, over_bt);

            assert!(
                !engine
                    .process(
                        ctx(TouchpadPolicy::SplitClick, false, false, false, base),
                        &right_batch
                    )
                    .click_to_menu
            );
            assert!(
                !engine
                    .process(
                        ctx(
                            TouchpadPolicy::SplitClick,
                            false,
                            false,
                            false,
                            at_ms(base, 20)
                        ),
                        &empty_batch,
                    )
                    .click_to_menu
            );
            // Clicking with no active touch after zero-count lift stays VIEW.
            assert!(
                !engine
                    .process(
                        ctx(
                            TouchpadPolicy::SplitClick,
                            true,
                            false,
                            false,
                            at_ms(base, 40)
                        ),
                        &empty_batch,
                    )
                    .click_to_menu
            );
            // Release, then click with an active right-half finger -> MENU.
            engine.process(
                ctx(
                    TouchpadPolicy::SplitClick,
                    false,
                    false,
                    false,
                    at_ms(base, 60),
                ),
                &empty_batch,
            );
            let right_pkt2 = build_ds4_report(over_bt, &[(Some((2, 1500, 450)), None)]);
            let right_batch2 = decode_hid_report(Sony::DualShock4, &right_pkt2, over_bt);
            assert!(
                engine
                    .process(
                        ctx(
                            TouchpadPolicy::SplitClick,
                            true,
                            false,
                            false,
                            at_ms(base, 80)
                        ),
                        &right_batch2,
                    )
                    .click_to_menu
            );
        }
    }

    #[test]
    fn gameplay_swipes_trigger_all_four_directions_and_filter_noise() {
        let mut engine = GestureEngine::create();
        let base = Instant::now();

        let feed = |eng: &mut GestureEngine, pt: Option<(u8, u16, u16)>, ms: u64| {
            let batch = ds_usb_batch(pt, None);
            eng.process(
                ctx(
                    TouchpadPolicy::Standard,
                    false,
                    false,
                    false,
                    at_ms(base, ms),
                ),
                &batch,
            )
        };

        // Short thumb brush rejected.
        assert_eq!(feed(&mut engine, Some((1, 200, 500)), 0).swipe_dpad, 0);
        assert_eq!(feed(&mut engine, Some((1, 390, 510)), 50).swipe_dpad, 0);
        assert_eq!(feed(&mut engine, None, 60).swipe_dpad, 0);

        // Diagonal drag fails dominance ratio and stays rejected.
        assert_eq!(feed(&mut engine, Some((9, 200, 200)), 80).swipe_dpad, 0);
        assert_eq!(feed(&mut engine, Some((9, 900, 700)), 130).swipe_dpad, 0);
        assert_eq!(feed(&mut engine, None, 150).swipe_dpad, 0);

        // Crisp swipe right fires once and consumes until lift.
        assert_eq!(feed(&mut engine, Some((2, 300, 500)), 200).swipe_dpad, 0);
        let crossed = feed(&mut engine, Some((2, 950, 520)), 260);
        assert_eq!(crossed.swipe_dpad, RIGHT);
        assert_eq!(feed(&mut engine, Some((2, 1600, 520)), 300).swipe_dpad, 0);
        assert_eq!(feed(&mut engine, None, 310).swipe_dpad, 0);

        // Immediate second swipe inside 150ms refractory window is suppressed.
        assert_eq!(feed(&mut engine, Some((5, 1400, 500)), 330).swipe_dpad, 0);
        assert_eq!(feed(&mut engine, Some((5, 600, 500)), 360).swipe_dpad, 0);
        assert_eq!(feed(&mut engine, None, 370).swipe_dpad, 0);

        // Crisp swipe left, up, down after refractory windows.
        assert_eq!(feed(&mut engine, Some((6, 1500, 500)), 550).swipe_dpad, 0);
        assert_eq!(feed(&mut engine, Some((6, 700, 510)), 610).swipe_dpad, LEFT);
        assert_eq!(feed(&mut engine, None, 620).swipe_dpad, 0);

        assert_eq!(feed(&mut engine, Some((3, 960, 800)), 850).swipe_dpad, 0);
        assert_eq!(feed(&mut engine, Some((3, 970, 350)), 920).swipe_dpad, UP);
        assert_eq!(feed(&mut engine, None, 930).swipe_dpad, 0);

        assert_eq!(feed(&mut engine, Some((7, 960, 200)), 1150).swipe_dpad, 0);
        assert_eq!(
            feed(&mut engine, Some((7, 960, 700)), 1220).swipe_dpad,
            DOWN
        );
        assert_eq!(feed(&mut engine, None, 1230).swipe_dpad, 0);

        // Slow drag exceeding 450 ms window is ignored.
        assert_eq!(feed(&mut engine, Some((4, 1500, 500)), 1450).swipe_dpad, 0);
        assert_eq!(feed(&mut engine, Some((4, 400, 500)), 2050).swipe_dpad, 0);
    }

    #[test]
    fn world_map_pan_pinch_and_close_suppression_work() {
        let mut engine = GestureEngine::create();
        let base = Instant::now();

        let empty = ds_usb_batch(None, None);
        engine.process(
            ctx(TouchpadPolicy::WorldMapOnly, false, true, false, base),
            &empty,
        );

        // Single-finger pan engages past deadzone.
        let p0 = ds_usb_batch(Some((1, 500, 500)), None);
        assert_eq!(
            engine
                .process(
                    ctx(TouchpadPolicy::WorldMapOnly, false, true, false, base),
                    &p0
                )
                .pan_delta,
            [0.0, 0.0]
        );

        let p1 = ds_usb_batch(Some((1, 884, 608)), None);
        let pan = engine.process(
            ctx(TouchpadPolicy::WorldMapOnly, false, true, false, base),
            &p1,
        );
        assert!(pan.pan_delta[0] > 0.19 && pan.pan_delta[0] < 0.21);
        assert!(pan.pan_delta[1] > 0.09 && pan.pan_delta[1] < 0.11);
        assert_eq!(pan.swipe_dpad, 0);

        // Two-finger spread zooms in; pinch zooms out even if finger slots swap order.
        let pinch_start = ds_usb_batch(Some((1, 800, 540)), Some((2, 1120, 540)));
        assert_eq!(
            engine
                .process(
                    ctx(TouchpadPolicy::WorldMapOnly, false, true, false, base),
                    &pinch_start
                )
                .zoom_wheel,
            0
        );

        let spread = ds_usb_batch(Some((2, 1520, 540)), Some((1, 400, 540)));
        let zoom_in = engine.process(
            ctx(TouchpadPolicy::WorldMapOnly, false, true, false, base),
            &spread,
        );
        assert!(zoom_in.zoom_wheel > 300);

        let close = ds_usb_batch(Some((1, 700, 540)), Some((2, 1220, 540)));
        let zoom_out = engine.process(
            ctx(TouchpadPolicy::WorldMapOnly, false, true, false, base),
            &close,
        );
        assert!(zoom_out.zoom_wheel < -200);

        // Closing the map while fingers stay down cancels pulses and suppresses swipe until lift.
        let after_close = ds_usb_batch(Some((1, 1600, 540)), None);
        let closed = engine.process(
            ctx(TouchpadPolicy::Standard, false, false, false, base),
            &after_close,
        );
        assert!(closed.cancel_pulse);
        assert_eq!(closed.swipe_dpad, 0);
    }

    #[test]
    fn split_click_latches_half_and_multitouch_or_menu_suppresses_swipes() {
        let mut engine = GestureEngine::create();
        let base = Instant::now();

        let right = ds_usb_batch(Some((1, 1400, 500)), None);
        assert!(
            engine
                .process(
                    ctx(TouchpadPolicy::SplitClick, true, false, false, base),
                    &right
                )
                .click_to_menu
        );

        let slid_left = ds_usb_batch(Some((1, 200, 500)), None);
        assert!(
            engine
                .process(
                    ctx(TouchpadPolicy::SplitClick, true, false, false, base),
                    &slid_left
                )
                .click_to_menu
        );
        assert!(
            !engine
                .process(
                    ctx(TouchpadPolicy::SplitClick, false, false, false, base),
                    &slid_left
                )
                .click_to_menu
        );
        assert!(
            !engine
                .process(
                    ctx(TouchpadPolicy::SplitClick, true, false, false, base),
                    &slid_left
                )
                .click_to_menu
        );
        assert!(
            !engine
                .process(
                    ctx(TouchpadPolicy::Standard, true, false, false, base),
                    &right
                )
                .click_to_menu
        );

        // Lift completely to return to Ready, then test multitouch lift suppression.
        let empty = ds_usb_batch(None, None);
        engine.process(
            ctx(TouchpadPolicy::Standard, false, false, false, base),
            &empty,
        );

        let two = ds_usb_batch(Some((1, 400, 500)), Some((2, 1200, 500)));
        assert_eq!(
            engine
                .process(
                    ctx(TouchpadPolicy::Standard, false, false, false, base),
                    &two
                )
                .swipe_dpad,
            0
        );
        let one_moved = ds_usb_batch(Some((1, 1500, 500)), None);
        assert_eq!(
            engine
                .process(
                    ctx(
                        TouchpadPolicy::Standard,
                        false,
                        false,
                        false,
                        at_ms(base, 40)
                    ),
                    &one_moved,
                )
                .swipe_dpad,
            0
        );

        // Settings menu open suppresses swipes, map deltas, and split-click remap.
        let menu_out = engine.process(
            ctx(
                TouchpadPolicy::SplitClick,
                true,
                false,
                true,
                at_ms(base, 60),
            ),
            &one_moved,
        );
        assert!(menu_out.cancel_pulse);
        assert!(!menu_out.click_to_menu);
        assert_eq!(menu_out.swipe_dpad, 0);
        assert_eq!(menu_out.pan_delta, [0.0, 0.0]);
        assert_eq!(menu_out.zoom_wheel, 0);
    }

    /// The same multitouch and settings-menu sequence on an engine that has seen
    /// nothing before: the first report is the two-finger touch.
    #[test]
    fn multitouch_lift_and_menu_suppress_swipes_from_a_fresh_engine() {
        let mut fresh = GestureEngine::create();
        let start = Instant::now();
        let mut feed = |policy, click, menu, ms, batch: &SampleBatch| {
            fresh.process(ctx(policy, click, false, menu, at_ms(start, ms)), batch)
        };

        let pair = ds_usb_batch(Some((1, 400, 500)), Some((2, 1200, 500)));
        assert_eq!(
            feed(TouchpadPolicy::Standard, false, false, 0, &pair).swipe_dpad,
            0
        );
        let survivor = ds_usb_batch(Some((1, 1500, 500)), None);
        let lifted = feed(TouchpadPolicy::Standard, false, false, 40, &survivor);
        assert_eq!(
            lifted.swipe_dpad, 0,
            "one finger left after a pair must not swipe"
        );

        let in_menu = feed(TouchpadPolicy::SplitClick, true, true, 60, &survivor);
        assert!(in_menu.cancel_pulse);
        assert!(!in_menu.click_to_menu);
        assert_eq!(in_menu.swipe_dpad, 0);
        assert_eq!(in_menu.pan_delta, [0.0, 0.0]);
        assert_eq!(in_menu.zoom_wheel, 0);
    }
}
