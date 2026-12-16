//! Xbox `gameinput.dll` HLE implementation for PegasusVI.
//!
//! Aggregates host input across four gamepad slots plus keyboard and mouse:
//! - SDL3 runtime backend (`sdl`) when `SDL3.dll` is present, falling back to
//!   XInput + native PlayStation HID (`host`, `playstation`).
//! - Mouse & keyboard mapping (`mouse`) and legacy keyboard stand-in fallback
//!   (`FALLBACK_BUTTONS`) whenever no physical pad is actively driven.
//! - Optional deterministic script overlay on slot 0 (`script`) and diagnostic
//!   pipeline telemetry (`stats`).
//! - Dedicated poll and rumble worker threads isolating blocking host calls
//!   from title-thread `IGameInput` queries.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

pub(self) mod haptics;
pub mod mouse;
mod playstation;
pub(self) mod ps5_trigger;
pub(crate) mod raw_mouse;
pub(self) mod script;
pub(self) mod sdl;
pub(self) mod stats;
mod taps;
#[cfg(any(test, windows))]
pub(self) mod touchpad;

/// Whether a PlayStation pad (DualSense, DualSense Edge, or DualShock 4) is connected over HID.
pub fn playstation_pad_present() -> bool {
    playstation::present()
}

mod pad_lifecycle {
    /// Reports whether capacitive touchpad map navigation requires keeping
    /// `mapmouse` hooks active even in pure gamepad controls mode.
    pub(crate) fn touchpad_map_hooks_needed() -> bool {
        super::playstation::touchpad_drives_map()
    }

    /// Silences rumble and resets DualSense adaptive-trigger tension on all open Sony pads.
    pub fn halt_sony_rumble() -> bool {
        #[cfg(windows)]
        {
            super::playstation::stop_rumble()
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    /// Installs DualSense adaptive-trigger, lightbar, and USB PadHaptics hooks
    /// along with a Win32 console exit handler so triggers release on Ctrl+C/close.
    pub fn activate_dualsense_hooks() {
        #[cfg(windows)]
        {
            register_console_exit_hook();
            super::playstation::install_hook();
            super::haptics::arm_bridge();
        }
    }

    /// Halts haptics streaming, resets Sony adaptive triggers/rumble, and zeroes
    /// all active XInput motor speeds prior to process termination.
    pub fn release_all_outputs() {
        #[cfg(windows)]
        {
            super::raw_mouse::shutdown();
            let _ = super::playstation::stop_rumble();
            super::haptics::stop();
            super::host::silence_xinput_motors();
        }
    }

    #[cfg(windows)]
    fn register_console_exit_hook() {
        use std::sync::Once;
        const CTRL_CLOSE_EVENT: u32 = 2;
        type CtrlCallback = unsafe extern "system" fn(u32) -> i32;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn SetConsoleCtrlHandler(routine: Option<CtrlCallback>, add_flag: i32) -> i32;
        }

        unsafe extern "system" fn handle_console_signal(signal_kind: u32) -> i32 {
            if signal_kind <= CTRL_CLOSE_EVENT {
                release_all_outputs();
            }
            // Return FALSE so standard process termination proceeds after motor release.
            0
        }

        static CONSOLE_HOOK: Once = Once::new();
        CONSOLE_HOOK.call_once(|| {
            // SAFETY: `handle_console_signal` has static lifetime and matches `PHANDLER_ROUTINE`.
            let _ = unsafe { SetConsoleCtrlHandler(Some(handle_console_signal), 1) };
        });
    }
}

pub use pad_lifecycle::activate_dualsense_hooks as install_dualsense_triggers;
pub use pad_lifecycle::halt_sony_rumble as stop_playstation_rumble;
pub use pad_lifecycle::release_all_outputs as shutdown;
pub(crate) use pad_lifecycle::touchpad_map_hooks_needed as playstation_touchpad_map_enabled;

/// Whether an XInput pad (an Xbox pad, or one a remapper shows as one) is in
/// any of the four slots right now. Asked once at start for the prompt style:
/// an empty slot can take up to ~67 ms to answer.
#[cfg(windows)]
pub fn xinput_pad_present() -> bool {
    use windows_sys::Win32::UI::Input::XboxController::{XINPUT_STATE, XInputGetState};
    (0..4u32).any(|slot| {
        let mut state = XINPUT_STATE::default();
        // SAFETY: room for the state.
        unsafe { XInputGetState(slot, &mut state) == 0 }
    })
}

#[cfg(not(windows))]
pub fn xinput_pad_present() -> bool {
    false
}

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const DEVICES: usize = PADS + 2;

/// Bounded reading ring capacity per logical device and poll worker cadence.
/// 256 readings at 4 ms (`250 Hz`) retains >1.0 s of predecessor history.
const READING_RING_CAP: usize = 256;
const POLL_CADENCE: Duration = Duration::from_millis(4);

/// Legacy keyboard stand-in bindings when KB+M mode is disabled (`PEGASUS_CONTROLS=pad`).
const LEGACY_KB_BUTTONS: [(u8, u32); 14] = [
    (0x1B, MENU), // Esc
    (0x09, VIEW), // Tab
    (0x0D, A),    // Return
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'Q', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

const ACTIVE_ANALOG_THRESHOLD: f32 = 0.25;

/// Returns `true` when any digital button is held or any analog axis leaves deadzone rest.
fn pad_has_input(pad: &PadState) -> bool {
    pad.buttons != 0
        || pad.left_trigger.abs() > ACTIVE_ANALOG_THRESHOLD
        || pad.right_trigger.abs() > ACTIVE_ANALOG_THRESHOLD
        || pad.left_x.abs() > ACTIVE_ANALOG_THRESHOLD
        || pad.left_y.abs() > ACTIVE_ANALOG_THRESHOLD
        || pad.right_x.abs() > ACTIVE_ANALOG_THRESHOLD
        || pad.right_y.abs() > ACTIVE_ANALOG_THRESHOLD
}

/// Latches `true` once any physical host gamepad reports active input.
static HOST_PAD_SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct PadActivity([AtomicU64; PADS]);

impl PadActivity {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; PADS])
    }

    fn observe(&self, slot: usize, pad: &PadState, now: u64) {
        if pad_has_input(pad) {
            self.0[slot].store(now.saturating_add(300_000), Ordering::Relaxed);
        }
    }

    fn gone(&self, slot: usize) {
        self.0[slot].store(0, Ordering::Relaxed);
    }

    fn maps_keys(&self, mode: mouse::ControlsMode, ever_used: bool, now: u64) -> bool {
        match mode {
            mouse::ControlsMode::Auto => !self
                .0
                .iter()
                .any(|until| now < until.load(Ordering::Relaxed)),
            mouse::ControlsMode::Mnk => true,
            // Preserve the legacy keyboard stand-in in pad mode.
            mouse::ControlsMode::Pad => !ever_used,
        }
    }
}

static ACTIVITY: PadActivity = PadActivity::new();

fn maps_keys() -> bool {
    ACTIVITY.maps_keys(
        mouse::controls_mode(),
        HOST_PAD_SEEN.load(Ordering::Relaxed),
        now(),
    )
}

/// Per-slot atomic packet counters drained periodically by `stats::emit_report`.
static PACKET_CHANGE_COUNTS: [AtomicU64; PADS] = [const { AtomicU64::new(0) }; PADS];
static PACKET_STEP_SUMS: [AtomicU64; PADS] = [const { AtomicU64::new(0) }; PADS];

pub(super) fn take_host_packet_telemetry() -> ([u64; PADS], [u64; PADS], bool) {
    let changes = std::array::from_fn(|i| PACKET_CHANGE_COUNTS[i].swap(0, Ordering::Relaxed));
    let steps = std::array::from_fn(|i| PACKET_STEP_SUMS[i].swap(0, Ordering::Relaxed));
    let seen = HOST_PAD_SEEN.load(Ordering::Relaxed);
    (changes, steps, seen)
}

/// Tracks per-slot packet numbers, digital edge transitions, and activity
/// signals for both SDL3 and XInput physical gamepad sources.
#[derive(Default)]
pub(super) struct HostPacketTracker {
    last_packet: [Option<u32>; PADS],
    last_edges: [u32; PADS],
}

impl HostPacketTracker {
    fn record_sample(&mut self, slot: usize, packet_num: u32, edge_bits: u32, pad: &PadState) {
        let delta = match self.last_packet[slot] {
            Some(prev) => packet_num.wrapping_sub(prev),
            None => 0,
        };
        if self.last_packet[slot] != Some(packet_num) {
            self.last_packet[slot] = Some(packet_num);
            PACKET_CHANGE_COUNTS[slot].fetch_add(1, Ordering::Relaxed);
            PACKET_STEP_SUMS[slot].fetch_add(u64::from(delta), Ordering::Relaxed);
        }

        let prev_edges = self.last_edges[slot];
        if edge_bits != prev_edges {
            tracing::debug!(
                slot,
                prev_buttons = format_args!("{:#06x}", prev_edges & 0xFFFF),
                next_buttons = format_args!("{:#06x}", edge_bits & 0xFFFF),
                prev_lt = (prev_edges >> 16) & 1,
                prev_rt = (prev_edges >> 17) & 1,
                next_lt = (edge_bits >> 16) & 1,
                next_rt = (edge_bits >> 17) & 1,
                packet_delta = delta,
                "gamepad digital edge"
            );
            self.last_edges[slot] = edge_bits;
        }

        ACTIVITY.observe(slot, pad, now());
        if pad_has_input(pad) {
            if mouse::controls_mode() != mouse::ControlsMode::Mnk {
                pegasus_game::prompts::hook::set_active_input(true, playstation_pad_present());
            }
            if !HOST_PAD_SEEN.swap(true, Ordering::Relaxed) {
                tracing::debug!(slot, "input: first activity on a host pad");
            }
        }
    }

    pub(super) fn mark_disconnected(&mut self, slot: usize) {
        if self.last_packet[slot].take().is_some() {
            ACTIVITY.gone(slot);
        }
    }
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// Host device provider abstraction implemented by SDL3, XInput, and scripted wrappers.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// Produces a standalone callback invoked by the asynchronous rumble worker thread.
    fn create_rumble_sink(&self) -> RumbleSink;
}

type RumbleSink = Box<dyn FnMut(usize, u16, u16) + Send>;

fn synthesize_keyboard_pad(keys: &[KeyState]) -> PadState {
    if mouse::mnk_enabled() {
        return mouse::mnk_pad(keys);
    }
    let key_axis = |vk: u8| -> f32 {
        if keys.iter().any(|k| k.virtual_key == vk) {
            1.0
        } else {
            0.0
        }
    };
    let buttons = LEGACY_KB_BUTTONS
        .iter()
        .filter(|&&(vk, _)| key_axis(vk) != 0.0)
        .fold(0u32, |mask, &(_, bit)| mask | bit);
    PadState {
        buttons,
        left_trigger: key_axis(b'Z'),
        right_trigger: key_axis(b'C'),
        left_x: key_axis(b'D') - key_axis(b'A'),
        left_y: key_axis(b'W') - key_axis(b'S'),
        right_x: key_axis(b'L') - key_axis(b'J'),
        right_y: key_axis(b'I') - key_axis(b'K'),
    }
}

/// Overlays synthesized KB+M pad inputs onto a physical pad state: buttons are
/// ORed and any non-zero synthesized stick or trigger takes priority while held.
fn merge_keyboard_overlay(physical: PadState, overlay: &PadState) -> PadState {
    let pick_axis = |base: f32, kbm: f32| if kbm != 0.0 { kbm } else { base };
    PadState {
        buttons: physical.buttons | overlay.buttons,
        left_trigger: pick_axis(physical.left_trigger, overlay.left_trigger),
        right_trigger: pick_axis(physical.right_trigger, overlay.right_trigger),
        left_x: pick_axis(physical.left_x, overlay.left_x),
        left_y: pick_axis(physical.left_y, overlay.left_y),
        right_x: pick_axis(physical.right_x, overlay.right_x),
        right_y: pick_axis(physical.right_y, overlay.right_y),
    }
}

fn auto_a_active_at(auto_a_secs: u64, elapsed: Duration) -> bool {
    auto_a_secs > 0
        && elapsed >= Duration::from_secs(2)
        && elapsed.as_secs() < auto_a_secs
        && elapsed.as_millis() % 3000 < 250
}

fn auto_a_down() -> bool {
    static AUTO_A: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
        pegasus_core::env::var("PEGASUS_AUTO_A")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    });
    let secs = *AUTO_A;
    if secs == 0 {
        return false;
    }
    static START: Mutex<Option<Instant>> = Mutex::new(None);
    let mut start = lock(&START);
    let prewarming = pegasus_gpu::pipeline::input_held();
    if prewarming {
        *start = None;
        return false;
    }
    let began = *start.get_or_insert_with(Instant::now);
    auto_a_active_at(secs, began.elapsed())
}

/// Virtual-key codes for PegasusVI overlays (`F1` Settings Menu, `F2` Performance HUD,
/// `F10` 1-Key Black-Box Forensic Snapshot).
pub(crate) const SETTINGS_HOTKEY_VK: u8 = 0x70; // VK_F1
pub(crate) const PERF_HUD_HOTKEY_VK: u8 = 0x71; // VK_F2
pub(crate) const DIAG_SNAPSHOT_HOTKEY_VK: u8 = 0x79; // VK_F10

/// Pure rising-edge filter for `F10` forensic snapshot capture:
/// - When `capturing_rebind` is true, passes all keys through untouched so `F1 -> Controls`
///   keybind capture stays unobstructed.
/// - Otherwise triggers `on_trigger` once per rising edge of `VK_F10` and strips `VK_F10`
///   from the key vector delivered to the title.
fn filter_snapshot_hotkey_with(
    mut held_keys: Vec<KeyState>,
    prev_down: &std::sync::atomic::AtomicBool,
    capturing_rebind: bool,
    on_trigger: impl FnOnce(),
) -> Vec<KeyState> {
    if capturing_rebind {
        prev_down.store(false, Ordering::Relaxed);
        return held_keys;
    }
    let is_down = held_keys
        .iter()
        .any(|k| k.virtual_key == DIAG_SNAPSHOT_HOTKEY_VK);
    let was_down = prev_down.swap(is_down, Ordering::Relaxed);
    if is_down && !was_down {
        on_trigger();
    }
    held_keys.retain(|k| k.virtual_key != DIAG_SNAPSHOT_HOTKEY_VK);
    held_keys
}

/// Intercepts `F10` (1-Key Black-Box Forensic Snapshot) unconditionally in release &
/// diagnostic builds, swallowing the key from title visibility unless `F1 -> Controls`
/// is actively capturing a keybind.
fn filter_snapshot_hotkey(held_keys: Vec<KeyState>) -> Vec<KeyState> {
    use std::sync::atomic::AtomicBool;
    static F10_DOWN: AtomicBool = AtomicBool::new(false);
    filter_snapshot_hotkey_with(held_keys, &F10_DOWN, mouse::is_capturing_rebind(), || {
        let _ = pegasus_gpu::diag_snapshot::on_key();
    })
}

/// Intercepts `F2` (toggle Perf HUD) and `Shift+F2` (cycle HUD detail level)
/// on rising edge and strips `F2` from keys delivered to the title.
fn filter_perf_hotkey(mut held_keys: Vec<KeyState>) -> Vec<KeyState> {
    use pegasus_gpu::overlay::perf;
    use std::sync::atomic::AtomicBool;
    const VK_SHIFT: u8 = 0x10;
    const VK_LSHIFT: u8 = 0xA0;
    const VK_RSHIFT: u8 = 0xA1;
    static F2_DOWN: AtomicBool = AtomicBool::new(false);

    let is_down = held_keys
        .iter()
        .any(|k| k.virtual_key == PERF_HUD_HOTKEY_VK);
    let was_down = F2_DOWN.swap(is_down, Ordering::Relaxed);
    if is_down && !was_down {
        let shift_held = held_keys
            .iter()
            .any(|k| matches!(k.virtual_key, VK_SHIFT | VK_LSHIFT | VK_RSHIFT));
        if shift_held {
            perf::cycle_style();
        } else {
            perf::toggle_hud();
        }
    }
    held_keys.retain(|k| k.virtual_key != PERF_HUD_HOTKEY_VK);
    held_keys
}

/// Intercepts diagnostic hotkeys (`F7` frame capture, `F8` pass recorder toggle
/// when enabled) and strips captured keys from title visibility.
#[cfg(feature = "diagnostics")]
fn filter_diagnostic_hotkeys(mut held_keys: Vec<KeyState>) -> Vec<KeyState> {
    use pegasus_gpu::{capture, passrec};
    use std::sync::atomic::AtomicBool;
    const VK_F7: u8 = 0x76;
    const VK_F8: u8 = 0x77;
    static F7_DOWN: AtomicBool = AtomicBool::new(false);
    static F8_DOWN: AtomicBool = AtomicBool::new(false);

    let f7_now = held_keys.iter().any(|k| k.virtual_key == VK_F7);
    if f7_now && !F7_DOWN.swap(true, Ordering::Relaxed) {
        capture::on_key();
    } else if !f7_now {
        F7_DOWN.store(false, Ordering::Relaxed);
    }

    let passrec_active = passrec::is_recording();
    if passrec_active {
        let f8_now = held_keys.iter().any(|k| k.virtual_key == VK_F8);
        if f8_now && !F8_DOWN.swap(true, Ordering::Relaxed) {
            passrec::on_key();
        } else if !f8_now {
            F8_DOWN.store(false, Ordering::Relaxed);
        }
    }

    held_keys.retain(|k| k.virtual_key != VK_F7 && !(passrec_active && k.virtual_key == VK_F8));
    held_keys
}

/// Snapshot of settings-menu actions, digital gamepad buttons (ignoring analog
/// stick/trigger drift), and active virtual keys for a single poll step.
struct MenuPollSnapshot {
    menu_mask: u32,
    digital_buttons: u32,
    held_vks: Vec<u8>,
}

fn vk_to_menu_action(vk: u8) -> u32 {
    match vk {
        SETTINGS_HOTKEY_VK => crate::settings::TOGGLE,
        0x74 => crate::settings::RESTART, // VK_F5
        0x26 => crate::settings::UP,
        0x28 => crate::settings::DOWN,
        0x25 => crate::settings::LEFT,
        0x27 => crate::settings::RIGHT,
        0x0D => crate::settings::CONFIRM,
        0x1B => crate::settings::BACK,
        0x09 | 0x22 => crate::settings::NEXT_PAGE, // Tab, PageDown
        0x21 => crate::settings::PREV_PAGE,        // PageUp
        _ => 0,
    }
}

fn pad_to_menu_actions(pad: &PadState) -> u32 {
    const CHORD_VIEW_MENU: u32 = VIEW | MENU;
    const CHORD_BUMPERS_VIEW: u32 = LEFT_SHOULDER | RIGHT_SHOULDER | VIEW;
    const STICK_NAV_THRESHOLD: f32 = 0.5;

    let mut mask = 0u32;
    if (pad.buttons & CHORD_VIEW_MENU) == CHORD_VIEW_MENU
        || (pad.buttons & CHORD_BUMPERS_VIEW) == CHORD_BUMPERS_VIEW
    {
        mask |= crate::settings::TOGGLE;
    }
    if pad.buttons & UP != 0 || pad.left_y > STICK_NAV_THRESHOLD {
        mask |= crate::settings::UP;
    }
    if pad.buttons & DOWN != 0 || pad.left_y < -STICK_NAV_THRESHOLD {
        mask |= crate::settings::DOWN;
    }
    if pad.buttons & LEFT != 0 || pad.left_x < -STICK_NAV_THRESHOLD {
        mask |= crate::settings::LEFT;
    }
    if pad.buttons & RIGHT != 0 || pad.left_x > STICK_NAV_THRESHOLD {
        mask |= crate::settings::RIGHT;
    }
    if pad.buttons & A != 0 {
        mask |= crate::settings::CONFIRM;
    }
    if pad.buttons & B != 0 {
        mask |= crate::settings::BACK;
    }
    if pad.buttons & Y != 0 {
        mask |= crate::settings::RESTART;
    }
    if pad.buttons & LEFT_SHOULDER != 0 {
        mask |= crate::settings::PREV_PAGE;
    }
    if pad.buttons & RIGHT_SHOULDER != 0 {
        mask |= crate::settings::NEXT_PAGE;
    }
    mask
}

fn extract_menu_poll(pads: &[Option<PadState>; PADS], keys: &[KeyState]) -> MenuPollSnapshot {
    let mut menu_mask = 0u32;
    let mut held_vks = Vec::with_capacity(keys.len());
    for ks in keys {
        held_vks.push(ks.virtual_key);
        menu_mask |= vk_to_menu_action(ks.virtual_key);
    }
    let mut digital_buttons = 0u32;
    for state in pads.iter().flatten() {
        digital_buttons |= state.buttons;
        menu_mask |= pad_to_menu_actions(state);
    }
    MenuPollSnapshot {
        menu_mask,
        digital_buttons,
        held_vks,
    }
}

/// Forwards poll inputs to the settings overlay; returns `true` while the overlay
/// owns input so title pads, keys, and mapped mouse buttons stay neutral.
fn poll_settings_menu(pads: &[Option<PadState>; PADS], keys: &[KeyState]) -> bool {
    let snap = extract_menu_poll(pads, keys);
    crate::settings::input_with_state(snap.menu_mask, snap.digital_buttons, &snap.held_vks)
}

#[cfg(test)]
#[test]
fn menu_poll_separates_analog_drift_from_digital_button_swallow() {
    // 0.35 with the chord drifting on one axis was the pre-rewrite input; 0.40
    // on every axis is the rewrite's. Both sit above the 0.25 analog threshold.
    for (drift, chord_on_one_axis) in [(0.35f32, true), (0.40, false)] {
        let base = Instant::now();
        let shortly = base + Duration::from_millis(20);
        let make_drifting = |btn_mask: u32| PadState {
            buttons: btn_mask,
            left_x: drift,
            right_y: -drift,
            left_trigger: drift,
            ..PadState::default()
        };

        let close_with_drift = make_drifting(B);
        assert!(pad_has_input(&close_with_drift));
        let snap_close = extract_menu_poll(&[Some(close_with_drift), None, None, None], &[]);
        assert_eq!(snap_close.menu_mask, crate::settings::BACK);
        assert_eq!(snap_close.digital_buttons, B);

        let swallow = crate::settings::CloseHold::start(
            snap_close.menu_mask,
            snap_close.digital_buttons,
            &snap_close.held_vks,
            base,
        );
        assert!(swallow.active(
            snap_close.menu_mask,
            snap_close.digital_buttons,
            &snap_close.held_vks,
            shortly,
        ));

        // Releasing B while analog stick drift remains must immediately end the swallow.
        let drift_only = make_drifting(0);
        assert!(pad_has_input(&drift_only));
        let snap_drift = extract_menu_poll(&[Some(drift_only), None, None, None], &[]);
        assert_eq!((snap_drift.menu_mask, snap_drift.digital_buttons), (0, 0));
        assert!(!swallow.active(
            snap_drift.menu_mask,
            snap_drift.digital_buttons,
            &snap_drift.held_vks,
            shortly,
        ));

        // Holding a controller toggle chord respects SWALLOW_MAX bound.
        let chord_pad = if chord_on_one_axis {
            PadState {
                buttons: MENU | VIEW,
                left_x: drift,
                ..PadState::default()
            }
        } else {
            make_drifting(VIEW | MENU)
        };
        let snap_chord = extract_menu_poll(&[Some(chord_pad), None, None, None], &[]);
        assert_eq!(snap_chord.menu_mask, crate::settings::TOGGLE);
        assert_eq!(snap_chord.digital_buttons, VIEW | MENU);
        let chord_swallow = crate::settings::CloseHold::start(
            snap_chord.menu_mask,
            snap_chord.digital_buttons,
            &snap_chord.held_vks,
            base,
        );
        assert!(chord_swallow.active(
            snap_chord.menu_mask,
            snap_chord.digital_buttons,
            &snap_chord.held_vks,
            base + Duration::from_secs(1),
        ));
        assert!(!chord_swallow.active(
            snap_chord.menu_mask,
            snap_chord.digital_buttons,
            &snap_chord.held_vks,
            base + crate::settings::SWALLOW_MAX,
        ));
    }
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

fn device_rumble_mask(index: usize) -> u32 {
    if index >= PADS {
        return 0;
    }
    // Expose low/high motors, plus impulse trigger bits whenever DualSense hooks
    // remain enabled so hot-plugged Sony pads still receive trigger rumble data.
    if playstation::trigger_hooks_wanted() {
        0x0F
    } else {
        0x03
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..4].copy_from_slice(b"pgvi");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            rumble_motors: device_rumble_mask(index),
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct State {
    mapped: bool,
    taps: [taps::Taps; FALLBACK + 1],
    slots: [Slot; DEVICES],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
}

/// Lock-free mailbox holding the latest pending motor command per pad slot.
struct RumbleMailbox([AtomicU64; PADS]);

impl RumbleMailbox {
    const PENDING_FLAG: u64 = 1 << 32;

    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; PADS])
    }

    fn quantize(level: f32) -> u16 {
        (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16
    }

    fn enqueue(&self, slot: usize, low: f32, high: f32) {
        let low_u16 = Self::quantize(low);
        let high_u16 = Self::quantize(high);
        let packed = Self::PENDING_FLAG | (u64::from(low_u16) << 16) | u64::from(high_u16);
        self.0[slot].store(packed, Ordering::Relaxed);
    }

    fn flush_into(&self, sink: &mut RumbleSink) {
        for (slot, cell) in self.0.iter().enumerate() {
            let word = cell.swap(0, Ordering::Relaxed);
            if word & Self::PENDING_FLAG != 0 {
                let low = ((word >> 16) & 0xFFFF) as u16;
                let high = (word & 0xFFFF) as u16;
                sink(slot, low, high);
            }
        }
    }
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    /// Dedicated motor output sink owned exclusively by the rumble worker thread.
    rumble_sink: Mutex<RumbleSink>,
    /// Latest queued motor levels per slot waiting to be flushed asynchronously.
    rumble_queue: RumbleMailbox,
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            rumble_sink: Mutex::new(source.create_rumble_sink()),
            rumble_queue: RumbleMailbox::new(),
            source: Mutex::new(source),
            state: Mutex::new(State {
                mapped: true,
                taps: Default::default(),
                slots: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source);
        pegasus_gpu::on_every_report(stats::emit_report);
        pegasus_gpu::queue::on_present(stats::on_present);
        hub.poll();
        std::thread::spawn(move || {
            pegasus_tracy::thread_name("pegasus-gameinput-poll");
            crate::modules::placement::pin_title_thread();
            loop {
                std::thread::sleep(POLL_CADENCE);
                hub.poll();
            }
        });
        std::thread::spawn(move || {
            pegasus_tracy::thread_name("pegasus-gameinput-rumble");
            loop {
                std::thread::sleep(POLL_CADENCE);
                hub.flush_rumble();
            }
        });
        hub
    }

    fn flush_rumble(&self) {
        let mut sink = lock(&self.rumble_sink);
        self.rumble_queue.flush_into(&mut sink);
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        stats::record_poll_start();
        let (pads, raw_keys) = {
            let lock_start = Instant::now();
            let mut source = lock(&self.source);
            let lock_wait = lock_start.elapsed();
            let mut pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            if auto_a_down() {
                let mut any = false;
                for p in pads.iter_mut().flatten() {
                    p.buttons |= A;
                    any = true;
                }
                if !any {
                    pads[0] = Some(PadState {
                        buttons: A,
                        ..Default::default()
                    });
                }
            }
            // `PEGASUS_TRAINER=1`: publish host gamepad state to the shared trainer IPC page and
            // mask menu-navigation buttons from the title while an external mod menu holds focus.
            let all_buttons = pads.iter().flatten().fold(0u32, |b, p| b | p.buttons);
            let held_by_trainer = trainer_bridge::sync_buttons(all_buttons);
            if held_by_trainer != 0 {
                for pad in pads.iter_mut().flatten() {
                    pad.buttons &= !held_by_trainer;
                }
            }
            let kb_start = Instant::now();
            let sampled_keys = source.keys();
            stats::record_host_poll(lock_wait, kb_start.elapsed());
            (pads, sampled_keys)
        };
        if mod_bridge::is_registered() {
            let raw_buttons = pads.iter().flatten().fold(0u32, |b, p| b | p.buttons);
            mod_bridge::publish_poll_input(raw_buttons, &raw_keys);
        }
        #[cfg(feature = "diagnostics")]
        let raw_keys = filter_diagnostic_hotkeys(raw_keys);
        let raw_keys = filter_snapshot_hotkey(raw_keys);
        let mut keys = filter_perf_hotkey(raw_keys);
        // Neutralise mapped mouse buttons as well as host keys/pads while
        // the settings overlay, an active mod menu, or pipeline prewarm owns input.
        let settings_blocked = poll_settings_menu(&pads, &keys);
        let mod_blocked = mod_bridge::is_input_captured();
        let blocked = settings_blocked || mod_blocked || pegasus_gpu::pipeline::input_held();
        keys.retain(|k| k.virtual_key != SETTINGS_HOTKEY_VK);
        let events = self.state().poll(&self.devices, pads, keys, blocked);
        stats::mark_poll_complete();
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        mut pads: [Option<PadState>; PADS],
        mut keys: Vec<KeyState>,
        blocked: bool,
    ) -> Vec<Event> {
        let now = now();
        let mut events = std::mem::take(&mut self.pending);
        if blocked {
            pads = pads.map(|p| p.map(|_| PadState::default()));
            keys.clear();
        }
        let any_pad = pads.iter().any(Option::is_some);
        let mapped = !blocked && maps_keys();
        if std::mem::replace(&mut self.mapped, mapped) != mapped {
            // Relative mouse packets received during the other device's turn
            // must not all become one turn of the camera on hand-off.
            mouse::discard_motion();
        }
        let typed = if mapped {
            synthesize_keyboard_pad(&keys)
        } else {
            PadState::default()
        };
        if mapped
            && mouse::controls_mode() != mouse::ControlsMode::Pad
            && (!keys.is_empty() || pad_has_input(&typed))
        {
            pegasus_game::prompts::hook::set_active_input(false, false);
        }
        let capture = mapped && mouse::mouse_captured();
        let fallback_pad = (!any_pad).then(PadState::default);
        for (slot, pad) in pads.into_iter().chain([fallback_pad]).enumerate() {
            // Merge KB+M input across every active pad slot so virtual/phantom
            // HID controllers (e.g. analog keyboards) never lock out keyboard play.
            let mapped_keys = self.taps[slot].poll(typed, capture && pad.is_some(), now);
            let pad = pad.map(|p| merge_keyboard_overlay(p, &mapped_keys));
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        events
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if let Value::Pad(ref pad_state) = value {
                stats::record_pad_transition(index, slot.sequence, now, pad_state);
            }
            if slot.history.len() >= READING_RING_CAP {
                let _ = slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            tracing::debug!(
                slot = index,
                connected = slot.connected,
                "gameinput: device status transition"
            );
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

/// Selects the host gamepad backend: SDL3 when loadable, otherwise XInput + native Sony HID.
fn select_host_source() -> Box<dyn Source> {
    match sdl::try_start() {
        Ok(source) => source,
        Err(reason) => {
            tracing::warn!(%reason, "host gamepads: SDL3 unavailable, falling back to XInput + native HID");
            Box::new(host::XInputHost::default())
        }
    }
}

static HUB: LazyLock<&'static Hub> =
    LazyLock::new(|| Hub::start(script::attach(select_host_source())));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::debug!("gameinput: GameInputCreate invoked");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("gameinput: QueryInterface unsupported");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    stats::record_timestamp_query();
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let dev_idx = hub.index(device);
    stats::record_query(stats::QueryOp::Current, dev_idx);
    let mut state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match dev_idx {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?dev_idx,
        sequence = found.map(|r| r.sequence),
        "gameinput: current reading served"
    );
    record_reading_telemetry(&state, dev_idx, found, true);
    let seen = found.and_then(|r| match r.value {
        Value::Pad(p) => Some((hub.index(r.device)?, p)),
        _ => None,
    });
    let result = hand(out, found);
    if result == S_OK
        && let Some((slot, pad)) = seen
    {
        state.taps[slot].read(pad);
    }
    result
}

fn record_reading_telemetry(
    state: &State,
    requested_device: Option<usize>,
    delivered: Option<&Ref>,
    is_current: bool,
) {
    let Some(reading) = delivered else {
        stats::record_query_miss(requested_device, false);
        return;
    };
    if matches!(reading.value, Value::Pad(_)) {
        // SAFETY: Every Reading created by this hub points to a static Device inside `Hub::devices`.
        let slot_idx = unsafe { (*reading.device).index };
        let head_seq = state.slots[slot_idx].sequence;
        stats::record_pad_delivery(
            slot_idx,
            reading.sequence,
            reading.timestamp,
            head_seq,
            is_current,
        );
    }
}

/// The reading after (`forward`) or before `reference` on its device.
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    let op = if forward {
        stats::QueryOp::Next
    } else {
        stats::QueryOp::Previous
    };
    stats::record_query(op, hub.index(reference.device));
    // shortcut: with no device given only the reference's device is walked,
    // not every device's readings in time order; the title walks
    // only keyboard readings (one device) and the current pad's previous one.
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    let history = &state.slots[index].history;
    let is_evicted = match history.front() {
        Some(oldest) => reference.sequence < oldest.sequence,
        None => true,
    };
    if is_evicted {
        stats::record_query_miss(Some(index), true);
        return fail(out, REFERENCE_TOO_OLD);
    }
    let wanted = |r: &&Ref| r.kind() & kind != 0;
    let found = if forward {
        history
            .iter()
            .filter(|r| r.sequence > reference.sequence)
            .find(wanted)
    } else {
        history
            .iter()
            .rev()
            .filter(|r| r.sequence < reference.sequence)
            .find(wanted)
    };
    record_reading_telemetry(&state, Some(index), found, false);
    hand(out, found)
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let dev_idx = hub.index(device);
    stats::record_query(stats::QueryOp::Temporal, dev_idx);
    let Some(index) = dev_idx else {
        return fail(out, E_INVALIDARG);
    };
    let state = hub.state();
    let history = &state.slots[index].history;
    let matched = history.iter().rev().find(|entry| entry.timestamp <= time);
    record_reading_telemetry(&state, Some(index), matched, false);
    hand(out, matched)
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("gameinput: RegisterReadingCallback stubbed (title polls)");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::debug!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "gameinput: registered device callback"
        );
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub
                .returned
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("gameinput: CreateDispatcher unsupported");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("gameinput: CreateAggregateDevice unsupported");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
/// `IGameInputDevice::SetRumbleState` (vtable offset 0x50).
/// Forwards impulse trigger intensities to DualSense adaptive-trigger hooks when
/// active and posts low/high motor speeds into the non-blocking rumble mailbox.
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.index >= PADS {
        return;
    }
    let [low, high, left_trigger, right_trigger] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    if playstation::enabled() {
        playstation::set_levels(left_trigger, right_trigger);
    }
    let submit_start = Instant::now();
    device.hub().rumble_queue.enqueue(device.index, low, high);
    stats::record_rumble_submit(submit_start.elapsed());
}

extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "gameinput: unsupported device vtable slot invoked"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    nothing as *const (),           // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// Host input: XInput pads, the keyboard while our process has focus.
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };

    use super::*;

    use std::sync::Once;
    use std::sync::atomic::AtomicU8;

    /// Background probe cadence for vacant XInput slots (avoids ~67 ms empty-slot stalls on the 4 ms poll thread).
    const VACANT_PROBE_INTERVAL: Duration = Duration::from_secs(1);
    const TRIGGER_HALFWAY: u8 = 128;

    /// Compact atomic bitmask tracking which of the four XInput slots are currently populated.
    struct XInputSlotMask(AtomicU8);

    impl XInputSlotMask {
        const fn new() -> Self {
            Self(AtomicU8::new(0))
        }

        fn is_attached(&self, slot: usize) -> bool {
            (self.0.load(Ordering::Relaxed) & (1u8 << slot)) != 0
        }

        fn attach(&self, slot_idx: usize) {
            self.0.fetch_or(1u8 << slot_idx, Ordering::Relaxed);
        }

        fn detach(&self, slot_idx: usize) {
            self.0.fetch_and(!(1u8 << slot_idx), Ordering::Relaxed);
        }

        fn take_all(&self) -> u8 {
            self.0.swap(0, Ordering::AcqRel)
        }
    }

    static XINPUT_SLOTS: XInputSlotMask = XInputSlotMask::new();

    fn probe_vacant_xinput_slots() {
        for slot_idx in 0..PADS {
            if XINPUT_SLOTS.is_attached(slot_idx) {
                continue;
            }
            let mut state = XINPUT_STATE::default();
            let probe_start = Instant::now();
            // SAFETY: `state` is a valid mutable XINPUT_STATE out buffer.
            let present = unsafe { XInputGetState(slot_idx as u32, &mut state) == 0 };
            stats::record_xinput_poll(probe_start.elapsed(), false);
            if present {
                XINPUT_SLOTS.attach(slot_idx);
            }
        }
    }

    fn ensure_vacant_probe_worker() {
        static PROBE_STARTED: Once = Once::new();
        PROBE_STARTED.call_once(|| {
            probe_vacant_xinput_slots();
            let _ = std::thread::Builder::new()
                .name("pegasus-xinput-probe".to_owned())
                .spawn(|| {
                    pegasus_tracy::thread_name("pegasus-gameinput-xinput-probe");
                    loop {
                        std::thread::sleep(VACANT_PROBE_INTERVAL);
                        probe_vacant_xinput_slots();
                    }
                });
        });
    }

    const BUTTONS: [(u16, u32); 14] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    /// Converts PegasusVI GameInput button bits into an XInput `wButtons` mask.
    pub(super) fn to_xinput_buttons(pad_buttons: u32) -> u16 {
        let mut mask = 0u16;
        for &(xinput_bit, gi_bit) in &BUTTONS {
            if pad_buttons & gi_bit != 0 {
                mask |= xinput_bit;
            }
        }
        mask
    }

    /// Native PlayStation HID pad IDs currently assigned to each slot.
    static PS_SLOT_IDS: [AtomicU64; PADS] = [const { AtomicU64::new(u64::MAX) }; PADS];

    fn ps_slot(slot: usize, id: u64) {
        if PS_SLOT_IDS[slot].load(Ordering::Relaxed) != id {
            ACTIVITY.gone(slot);
            PS_SLOT_IDS[slot].store(id, Ordering::Relaxed);
        }
    }

    #[derive(Default)]
    pub(super) struct XInputHost {
        tracker: HostPacketTracker,
        ps_cache: Vec<(u64, PadState)>,
    }

    impl XInputHost {
        fn refresh_sony_cache(&mut self) {
            if matches!(super::playstation::mode(), super::playstation::Mode::Off) {
                self.ps_cache.truncate(0);
            } else {
                let cache = &mut self.ps_cache;
                super::playstation::pads_into(cache);
            }
        }
    }

    impl Source for XInputHost {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            ensure_vacant_probe_worker();
            if slot == 0 {
                self.refresh_sony_cache();
            }
            if XINPUT_SLOTS.is_attached(slot) {
                let mut state = XINPUT_STATE::default();
                let query_start = Instant::now();
                // SAFETY: `state` is a valid mutable XINPUT_STATE buffer.
                let ok = unsafe { XInputGetState(slot as u32, &mut state) == 0 };
                stats::record_xinput_poll(query_start.elapsed(), ok);
                if ok {
                    ps_slot(slot, u64::MAX);
                    let mut edge_bits = u32::from(state.Gamepad.wButtons);
                    if state.Gamepad.bLeftTrigger >= TRIGGER_HALFWAY {
                        edge_bits |= 1 << 16;
                    }
                    if state.Gamepad.bRightTrigger >= TRIGGER_HALFWAY {
                        edge_bits |= 1 << 17;
                    }
                    let converted = convert(&state.Gamepad);
                    self.tracker
                        .record_sample(slot, state.dwPacketNumber, edge_bits, &converted);
                    return Some(converted);
                }
                XINPUT_SLOTS.detach(slot);
                self.tracker.mark_disconnected(slot);
            }
            // Fall back to native PlayStation HID pads (DualSense / DualShock 4) in empty slots.
            let empty_before = (0..slot).filter(|&i| !XINPUT_SLOTS.is_attached(i)).count();
            if let Some(&(ps_id, ps_pad)) = self.ps_cache.get(empty_before) {
                ps_slot(slot, ps_id);
                ACTIVITY.observe(slot, &ps_pad, now());
                if pad_has_input(&ps_pad) {
                    pegasus_game::prompts::hook::set_active_input(true, true);
                    HOST_PAD_SEEN.store(true, Ordering::Relaxed);
                }
                return Some(ps_pad);
            }
            ps_slot(slot, u64::MAX);
            None
        }

        fn keys(&mut self) -> Vec<KeyState> {
            poll_focused_keys()
        }

        fn create_rumble_sink(&self) -> RumbleSink {
            Box::new(move |slot_idx, left_motor, right_motor| {
                let ps_id = PS_SLOT_IDS[slot_idx].load(Ordering::Relaxed);
                if ps_id != u64::MAX {
                    super::playstation::rumble(ps_id, left_motor, right_motor);
                    return;
                }
                let speeds = XINPUT_VIBRATION {
                    wLeftMotorSpeed: left_motor,
                    wRightMotorSpeed: right_motor,
                };
                let write_start = Instant::now();
                // SAFETY: `speeds` is a valid vibration payload; vacant slots safely return ERROR_DEVICE_NOT_CONNECTED.
                unsafe { XInputSetState(slot_idx as u32, &speeds) };
                stats::record_xinput_rumble(write_start.elapsed());
            })
        }
    }

    /// Zeroes rumble motors across all XInput slots previously observed connected.
    pub(super) fn silence_xinput_motors() {
        let active_mask = XINPUT_SLOTS.take_all();
        if active_mask == 0 {
            return;
        }
        let silent = XINPUT_VIBRATION {
            wLeftMotorSpeed: 0,
            wRightMotorSpeed: 0,
        };
        for slot_idx in 0..PADS {
            if (active_mask & (1u8 << slot_idx)) != 0 {
                // SAFETY: Zeroed XINPUT_VIBRATION buffer for valid slot index 0..4.
                let _ = unsafe { XInputSetState(slot_idx as u32, &silent) };
            }
        }
    }

    /// Polls held keyboard virtual keys whenever our process owns the foreground window.
    pub(super) fn poll_focused_keys() -> Vec<KeyState> {
        if !focused() {
            return Vec::new();
        }
        let mut active_vks = Vec::with_capacity(8);
        for vk in 0x08u8..=0xFEu8 {
            // Skip generic Shift/Ctrl/Alt aliases (0x10..=0x12); report distinct L/R modifiers.
            if (0x10..=0x12).contains(&vk) {
                continue;
            }
            // SAFETY: Win32 async key state query for valid VK code.
            let state = unsafe { GetAsyncKeyState(i32::from(vk)) };
            if state < 0 {
                active_vks.push(vk);
            }
        }
        encode_key_states(&active_vks)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn encode_key_states_retains_vk_sequence_and_zero_chars() {
            let encoded = encode_key_states(&[b'A', b'B', b'Z']);
            let vks: Vec<u8> = encoded.iter().map(|entry| entry.virtual_key).collect();
            assert_eq!(vks, vec![b'A', b'B', b'Z']);
            assert!(
                encoded
                    .iter()
                    .all(|entry| entry.code_point == 0 && !entry.dead_key)
            );
        }

        #[test]
        fn xinput_slot_mask_tracks_individual_slots_and_clears_atomically() {
            let mask = XInputSlotMask::new();
            assert!(!mask.is_attached(0));
            mask.attach(0);
            mask.attach(2);
            assert!(mask.is_attached(0) && !mask.is_attached(1) && mask.is_attached(2));
            mask.detach(0);
            assert!(!mask.is_attached(0) && mask.is_attached(2));
            assert_eq!(mask.take_all(), 1 << 2);
            assert_eq!(mask.take_all(), 0);
        }
    }

    fn encode_key_states(vks: &[u8]) -> Vec<KeyState> {
        vks.iter()
            .map(|&vk| {
                // SAFETY: Pure Win32 VK-to-extended-scancode mapping.
                let scan_code = unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) };
                KeyState {
                    scan_code,
                    code_point: 0,
                    virtual_key: vk,
                    dead_key: false,
                }
            })
            .collect()
    }

    /// The foreground window is one of ours (the title's or our fallback).
    fn focused() -> bool {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
            process == GetCurrentProcessId()
        }
    }
}

/// Opt-in shared-memory IPC bridge (`PEGASUS_TRAINER=1`, off by default) for
/// in-process mod menus and trainers.
///
/// Maps a single 4 KiB read/write page at the well-known 64 KiB-aligned virtual
/// address `0x5A52_4F58_0000`. Each GameInput poll publishes the combined host
/// gamepad button bitmask to the page; when the external mod menu marks itself
/// active and maintains its liveness counter (at least one increment per second),
/// menu-navigation buttons (D-pad, A, B, LB, RB) are masked out from the title
/// so menu traversal does not trigger gameplay actions.
mod trainer_bridge {
    use super::{A, B, DOWN, LEFT, LEFT_SHOULDER, RIGHT, RIGHT_SHOULDER, UP};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::{Duration, Instant};

    /// Fixed 64 KiB-aligned virtual address expected by external in-process mod menus.
    pub(crate) const IPC_PAGE_ADDR: usize = 0x5A52_4F58_0000;
    /// Wire-protocol magic signature stored in `TrainerIpcPage::signature`.
    pub(crate) const IPC_SIGNATURE: u32 = 0x5A52_4F58;
    /// Wire-protocol schema version.
    pub(crate) const IPC_VERSION: u32 = 1;
    /// Maximum time allowed without a liveness counter increment before releasing input.
    pub(crate) const WATCHDOG_TIMEOUT: Duration = Duration::from_secs(1);
    /// Gamepad buttons suppressed from the title while an external mod menu is open.
    pub(crate) const NAV_SUPPRESS_MASK: u32 =
        UP | DOWN | LEFT | RIGHT | A | B | LEFT_SHOULDER | RIGHT_SHOULDER;

    /// Wire-compatible IPC control block mapped at [`IPC_PAGE_ADDR`].
    #[repr(C)]
    pub(crate) struct TrainerIpcPage {
        pub(crate) signature: AtomicU32,
        pub(crate) version: AtomicU32,
        pub(crate) host_buttons: AtomicU32,
        pub(crate) capture_active: AtomicU32,
        pub(crate) liveness_counter: AtomicU32,
    }

    impl TrainerIpcPage {
        #[cfg(test)]
        pub(crate) const fn zeroed() -> Self {
            Self {
                signature: AtomicU32::new(IPC_SIGNATURE),
                version: AtomicU32::new(IPC_VERSION),
                host_buttons: AtomicU32::new(0),
                capture_active: AtomicU32::new(0),
                liveness_counter: AtomicU32::new(0),
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum WatchdogState {
        Idle,
        Tracking {
            last_counter: u32,
            last_change: Instant,
        },
    }

    /// Pure liveness-tracking state machine separated from Win32 mapping for unit testing.
    pub(crate) struct Watchdog {
        state: Mutex<WatchdogState>,
    }

    impl Watchdog {
        pub(crate) const fn new() -> Self {
            Self {
                state: Mutex::new(WatchdogState::Idle),
            }
        }

        pub(crate) fn poll_page(&self, page: &TrainerIpcPage, buttons: u32, now: Instant) -> u32 {
            page.host_buttons.store(buttons, Ordering::Release);
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if page.capture_active.load(Ordering::Acquire) != 1 {
                *guard = WatchdogState::Idle;
                return 0;
            }
            let counter = page.liveness_counter.load(Ordering::Acquire);
            match *guard {
                WatchdogState::Tracking {
                    last_counter,
                    last_change,
                } if last_counter == counter => {
                    if now.saturating_duration_since(last_change) > WATCHDOG_TIMEOUT {
                        return 0;
                    }
                }
                _ => {
                    *guard = WatchdogState::Tracking {
                        last_counter: counter,
                        last_change: now,
                    };
                }
            }
            NAV_SUPPRESS_MASK
        }
    }

    static PAGE_PTR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static PAGE_INIT: Mutex<bool> = Mutex::new(false);
    static CAPTURING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static WATCHDOG: Watchdog = Watchdog::new();

    #[cfg(windows)]
    fn allocate_ipc_page() -> Option<&'static TrainerIpcPage> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        const PAGE_BYTES: usize = 4096;
        // SAFETY: Requests a fresh zero-initialized read/write page at a fixed virtual address.
        let ptr = unsafe {
            VirtualAlloc(
                IPC_PAGE_ADDR as *const _,
                PAGE_BYTES,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if ptr as usize != IPC_PAGE_ADDR {
            tracing::warn!(
                requested = format_args!("{IPC_PAGE_ADDR:#x}"),
                "trainer IPC page unavailable (address already reserved)"
            );
            return None;
        }
        // SAFETY: `VirtualAlloc` returned a zeroed 4 KiB page valid for process lifetime;
        // `TrainerIpcPage` is `#[repr(C)]` composed solely of 32-bit atomics (`20` bytes <= 4096).
        let page = unsafe { &*(ptr as *const TrainerIpcPage) };
        page.version.store(IPC_VERSION, Ordering::Relaxed);
        page.signature.store(IPC_SIGNATURE, Ordering::Release);
        tracing::info!(
            address = format_args!("{IPC_PAGE_ADDR:#x}"),
            "trainer IPC page mapped"
        );
        Some(page)
    }

    #[cfg(not(windows))]
    fn allocate_ipc_page() -> Option<&'static TrainerIpcPage> {
        None
    }

    /// Ensures the shared trainer IPC page at `0x5A52_4F58_0000` is mapped, returning its address (`0` on failure).
    pub(crate) fn ensure_page() -> usize {
        let existing = PAGE_PTR.load(Ordering::Acquire);
        if existing != 0 {
            return existing;
        }
        let mut init = PAGE_INIT.lock().unwrap_or_else(|p| p.into_inner());
        let again = PAGE_PTR.load(Ordering::Acquire);
        if again != 0 {
            return again;
        }
        if *init {
            return 0;
        }
        *init = true;
        if let Some(page) = allocate_ipc_page() {
            let addr = page as *const TrainerIpcPage as usize;
            PAGE_PTR.store(addr, Ordering::Release);
            addr
        } else {
            0
        }
    }

    fn current_page() -> Option<&'static TrainerIpcPage> {
        let ptr = PAGE_PTR.load(Ordering::Acquire);
        if ptr != 0 {
            // SAFETY: Allocated once for process lifetime via `allocate_ipc_page`.
            return Some(unsafe { &*(ptr as *const TrainerIpcPage) });
        }
        if super::super::trainer() {
            let mapped = ensure_page();
            if mapped != 0 {
                // SAFETY: Allocated once for process lifetime via `allocate_ipc_page`.
                return Some(unsafe { &*(mapped as *const TrainerIpcPage) });
            }
        }
        None
    }

    /// Returns `true` while an external mod menu actively holds capture via the IPC watchdog.
    pub(crate) fn is_capturing() -> bool {
        CAPTURING.load(Ordering::Acquire)
    }

    /// Publishes combined host pad `buttons` to the shared IPC page (when enabled)
    /// and returns the bitmask of navigation buttons to hold back from the title.
    pub(crate) fn sync_buttons(buttons: u32) -> u32 {
        let Some(page) = current_page() else {
            return 0;
        };
        let mask = WATCHDOG.poll_page(page, buttons, Instant::now());
        let active = mask != 0;
        let prev = CAPTURING.swap(active, Ordering::AcqRel);
        if prev != active && !super::mod_bridge::explicit_capture() {
            super::mouse::notify_menu_state_changed(active);
        }
        mask
    }
}

/// Generic, zero-cost input & cursor capture bridge for loaded native mod DLLs.
pub mod mod_bridge {
    use super::{KeyState, mouse, trainer_bridge};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};

    /// C-ABI input snapshot delivered to loaded native mods on demand.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct ModInputSnapshot {
        pub key_count: u32,
        pub keys: [u8; 32],
        pub pad_buttons: u32,
        pub mouse_x: i32,
        pub mouse_y: i32,
        pub client_w: u32,
        pub client_h: u32,
        pub mouse_buttons: u32,
        pub mouse_lclick_seq: u32,
        pub mouse_rclick_seq: u32,
        pub mouse_wheel_accum: i32,
        pub flags: u32,
    }

    static REGISTERED: AtomicBool = AtomicBool::new(false);
    static EXPLICIT_CAPTURE: AtomicBool = AtomicBool::new(false);
    static CURSOR_HAND: AtomicBool = AtomicBool::new(false);

    static PAD_BUTTONS: AtomicU32 = AtomicU32::new(0);
    static KEY_STATE: Mutex<(u32, [u8; 32])> = Mutex::new((0, [0u8; 32]));
    static MOUSE_X: AtomicI32 = AtomicI32::new(-1);
    static MOUSE_Y: AtomicI32 = AtomicI32::new(-1);
    static CLIENT_W: AtomicU32 = AtomicU32::new(0);
    static CLIENT_H: AtomicU32 = AtomicU32::new(0);
    static MOUSE_BUTTONS: AtomicU32 = AtomicU32::new(0);
    static MOUSE_LCLICK_SEQ: AtomicU32 = AtomicU32::new(0);
    static MOUSE_RCLICK_SEQ: AtomicU32 = AtomicU32::new(0);
    static MOUSE_WHEEL_ACCUM: AtomicI32 = AtomicI32::new(0);

    /// Marks that a host-aware native mod initialized and may poll input snapshots.
    pub fn register_mod() {
        REGISTERED.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn is_registered() -> bool {
        REGISTERED.load(Ordering::Relaxed)
    }

    /// Ensures the fixed `0x5A52_4F58_0000` trainer IPC page is mapped and returns its address.
    pub fn ensure_ipc_page() -> usize {
        register_mod();
        trainer_bridge::ensure_page()
    }

    #[inline]
    pub(crate) fn explicit_capture() -> bool {
        EXPLICIT_CAPTURE.load(Ordering::Acquire)
    }

    /// Engages or releases input & mouse cursor capture for an open mod menu.
    pub fn set_input_capture(active: bool) {
        register_mod();
        let prev = EXPLICIT_CAPTURE.swap(active, Ordering::AcqRel);
        if !active {
            CURSOR_HAND.store(false, Ordering::Relaxed);
        }
        if prev != active {
            mouse::notify_menu_state_changed(active);
        }
    }

    /// Returns `true` while a loaded mod menu owns gameplay input & cursor focus.
    #[inline]
    pub fn is_input_captured() -> bool {
        EXPLICIT_CAPTURE.load(Ordering::Acquire) || trainer_bridge::is_capturing()
    }

    /// Updates hover cursor shape hint (`IDC_HAND` vs `IDC_ARROW`) while mod menu is open.
    pub fn set_cursor_hand(hand: bool) {
        CURSOR_HAND.store(hand, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn cursor_is_hand() -> bool {
        CURSOR_HAND.load(Ordering::Relaxed)
    }

    pub(super) fn publish_poll_input(pad_buttons: u32, keys: &[KeyState]) {
        PAD_BUTTONS.store(pad_buttons, Ordering::Release);
        let mut buf = [0u8; 32];
        let mut n = 0usize;
        for k in keys {
            if n < buf.len() && !buf[..n].contains(&k.virtual_key) {
                buf[n] = k.virtual_key;
                n += 1;
            }
        }
        if let Ok(mut guard) = KEY_STATE.try_lock() {
            *guard = (n as u32, buf);
        }
    }

    pub(crate) fn on_mouse_move(x: i32, y: i32, cw: u32, ch: u32) {
        MOUSE_X.store(x, Ordering::Relaxed);
        MOUSE_Y.store(y, Ordering::Relaxed);
        CLIENT_W.store(cw, Ordering::Relaxed);
        CLIENT_H.store(ch, Ordering::Relaxed);
    }

    pub(crate) fn on_mouse_button(button_bit: u32, down: bool) {
        if down {
            let prev = MOUSE_BUTTONS.fetch_or(button_bit, Ordering::AcqRel);
            if prev & button_bit == 0 {
                if button_bit == 1 {
                    MOUSE_LCLICK_SEQ.fetch_add(1, Ordering::Relaxed);
                } else if button_bit == 2 {
                    MOUSE_RCLICK_SEQ.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            MOUSE_BUTTONS.fetch_and(!button_bit, Ordering::AcqRel);
        }
    }

    pub(crate) fn on_mouse_wheel(delta: i16) {
        MOUSE_WHEEL_ACCUM.fetch_add(i32::from(delta), Ordering::Relaxed);
    }

    /// Forwards swapchain output size query to `pegasus_gpu::overlay`.
    pub fn output_size() -> Option<(u32, u32)> {
        pegasus_gpu::overlay::output_size()
    }

    /// Forwards live mod overlay placement query to `pegasus_gpu::overlay`.
    pub fn mod_overlay_rect() -> Option<(i32, i32, u32, u32, u32, u32)> {
        pegasus_gpu::overlay::mod_overlay_rect()
    }

    /// Forwards mod RGB overlay upload to `pegasus_gpu::overlay`.
    pub fn show_mod_bitmap(
        width: u32,
        height: u32,
        rgb: &[u8],
        pos_mode: u32,
        offset_x: i32,
        offset_y: i32,
    ) {
        pegasus_gpu::overlay::show_mod_bitmap(width, height, rgb, pos_mode, offset_x, offset_y);
    }

    /// Forwards mod overlay hide to `pegasus_gpu::overlay`.
    pub fn hide_mod_bitmap() {
        pegasus_gpu::overlay::hide_mod_bitmap();
    }

    /// Captures a consistent input snapshot for a loaded mod DLL.
    pub fn poll_snapshot() -> ModInputSnapshot {
        let (key_count, keys) = *KEY_STATE.lock().unwrap_or_else(|p| p.into_inner());
        let mut flags = 0u32;
        if crate::settings::is_open() {
            flags |= 1 << 0;
        }
        if pegasus_core::env::var_os("PEGASUS_HIDDEN_WINDOW").is_some_and(|v| v == "1") {
            flags |= 1 << 2;
        }
        ModInputSnapshot {
            key_count,
            keys,
            pad_buttons: PAD_BUTTONS.load(Ordering::Acquire),
            mouse_x: MOUSE_X.load(Ordering::Relaxed),
            mouse_y: MOUSE_Y.load(Ordering::Relaxed),
            client_w: CLIENT_W.load(Ordering::Relaxed),
            client_h: CLIENT_H.load(Ordering::Relaxed),
            mouse_buttons: MOUSE_BUTTONS.load(Ordering::Acquire),
            mouse_lclick_seq: MOUSE_LCLICK_SEQ.load(Ordering::Relaxed),
            mouse_rclick_seq: MOUSE_RCLICK_SEQ.load(Ordering::Relaxed),
            mouse_wheel_accum: MOUSE_WHEEL_ACCUM.load(Ordering::Relaxed),
            flags,
        }
    }
}

#[cfg(test)]
mod auto_a_tests {
    use super::auto_a_active_at;
    use std::time::Duration;

    #[test]
    fn auto_a_pulses_after_two_seconds_and_stops_at_limit() {
        assert!(!auto_a_active_at(0, Duration::from_millis(3100)));
        assert!(!auto_a_active_at(30, Duration::from_millis(100)));
        assert!(auto_a_active_at(30, Duration::from_millis(3100)));
        assert!(!auto_a_active_at(30, Duration::from_millis(3500)));
        assert!(!auto_a_active_at(30, Duration::from_secs(30)));
    }

    #[test]
    fn perf_key_handles_f2_toggle_and_shift_f2_cycle() {
        use pegasus_gpu::overlay::perf::{self, OverlayStyle};
        let key = |vk: u8| super::KeyState {
            virtual_key: vk,
            ..Default::default()
        };
        assert_eq!(super::SETTINGS_HOTKEY_VK, 0x70);
        assert_eq!(super::PERF_HUD_HOTKEY_VK, 0x71);
        assert!(
            super::LEGACY_KB_BUTTONS
                .iter()
                .all(|&(vk, _)| vk != super::SETTINGS_HOTKEY_VK && vk != super::PERF_HUD_HOTKEY_VK),
            "F1/F2 hotkeys must not conflict with fallback keyboard binds"
        );

        perf::set_shown(false);
        perf::set_style(OverlayStyle::Extended);
        let _ = super::filter_perf_hotkey(Vec::new());

        // Shift+F2 shows HUD if hidden and cycles Extended -> Simple.
        let out =
            super::filter_perf_hotkey(vec![key(0xA0), key(super::PERF_HUD_HOTKEY_VK), key(b'W')]);
        assert!(
            out.iter()
                .all(|k| k.virtual_key != super::PERF_HUD_HOTKEY_VK)
        );
        assert!(out.iter().any(|k| k.virtual_key == b'W'));
        assert!(perf::is_shown());
        assert_eq!(perf::style(), OverlayStyle::Simple);

        // Release and Shift+F2 again -> Medium -> Extended.
        let _ = super::filter_perf_hotkey(Vec::new());
        let _ = super::filter_perf_hotkey(vec![key(0x10), key(super::PERF_HUD_HOTKEY_VK)]);
        assert_eq!(perf::style(), OverlayStyle::Medium);
        let _ = super::filter_perf_hotkey(Vec::new());
        let _ = super::filter_perf_hotkey(vec![key(0xA1), key(super::PERF_HUD_HOTKEY_VK)]);
        assert_eq!(perf::style(), OverlayStyle::Extended);

        // Plain F2 hides HUD cleanly.
        let _ = super::filter_perf_hotkey(Vec::new());
        let _ = super::filter_perf_hotkey(vec![key(super::PERF_HUD_HOTKEY_VK)]);
        assert!(!perf::is_shown());
        let _ = super::filter_perf_hotkey(Vec::new());
    }

    #[test]
    fn rumble_mailbox_packs_latest_command_and_clears_on_flush() {
        let mailbox = super::RumbleMailbox::new();
        mailbox.enqueue(1, 0.5, 1.0);
        mailbox.enqueue(1, 0.0, 0.25);
        mailbox.enqueue(3, 1.5, -0.5);

        let received = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let rec_clone = std::sync::Arc::clone(&received);
        let mut sink: super::RumbleSink = Box::new(move |slot, low, high| {
            rec_clone.lock().unwrap().push((slot, low, high));
        });
        mailbox.flush_into(&mut sink);
        drop(sink);
        let snap = received.lock().unwrap();
        assert_eq!(snap.len(), 2);
        assert_eq!(snap[0].0, 1);
        assert_eq!(snap[0].1, 0);
        assert!(snap[0].2 > 16_000 && snap[0].2 < 17_000);
        assert_eq!(snap[1], (3, u16::MAX, 0));

        // Second flush without new writes must be a no-op.
        let called = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let called_clone = std::sync::Arc::clone(&called);
        let mut empty_sink: super::RumbleSink = Box::new(move |_, _, _| {
            called_clone.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        mailbox.flush_into(&mut empty_sink);
        drop(empty_sink);
        assert!(!called.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn merge_keyboard_overlay_preserves_physical_axes_when_kbm_rests() {
        let physical = super::PadState {
            buttons: super::B,
            left_x: 0.6,
            left_y: -0.2,
            right_trigger: 0.4,
            ..Default::default()
        };
        let overlay = super::PadState {
            buttons: super::A,
            left_x: -0.9,
            ..Default::default()
        };
        let merged = super::merge_keyboard_overlay(physical, &overlay);
        assert_eq!(merged.buttons, super::A | super::B);
        assert_eq!(merged.left_x, -0.9);
        assert_eq!(merged.left_y, -0.2);
        assert_eq!(merged.right_trigger, 0.4);
    }

    #[test]
    fn idle_or_disconnected_pads_hand_mapped_input_back_without_stealing_it_from_another_pad() {
        use super::{
            A, PadActivity, PadState,
            mouse::ControlsMode::{Auto, Mnk, Pad},
        };
        let activity = PadActivity::new();
        let pressed = PadState {
            buttons: A,
            ..Default::default()
        };
        activity.observe(
            0,
            &PadState {
                left_x: 0.1,
                ..Default::default()
            },
            10,
        );
        assert!(activity.maps_keys(Auto, false, 10));
        activity.observe(0, &pressed, 100);
        assert!(!activity.maps_keys(Auto, true, 101));
        assert!(activity.maps_keys(Mnk, true, 101));
        // Polling a held, unchanged packet renews its priority.
        activity.observe(0, &pressed, 290_100);
        activity.observe(1, &pressed, 300_000);
        activity.gone(0);
        assert!(!activity.maps_keys(Auto, true, 599_999));
        assert!(activity.maps_keys(Auto, true, 600_000));
        activity.observe(1, &pressed, 610_000);
        activity.gone(1);
        assert!(activity.maps_keys(Auto, true, 610_001));
        assert!(!activity.maps_keys(Pad, true, 610_001));
    }

    #[test]
    fn reading_ring_retains_250hz_one_second_history_and_evicts_fifo() {
        assert_eq!(super::POLL_CADENCE, Duration::from_millis(4));
        assert_eq!(super::READING_RING_CAP, 256);
        assert!(
            super::READING_RING_CAP * super::POLL_CADENCE.as_millis() as usize >= 1_000,
            "250 Hz ring must retain at least 1.0 s of predecessor history"
        );

        let devices: [super::Device; super::DEVICES] = std::array::from_fn(super::Device::new);
        let mut state = super::State {
            mapped: true,
            taps: Default::default(),
            slots: Default::default(),
            callbacks: Vec::new(),
            pending: Vec::new(),
            running: Vec::new(),
        };
        let mut events = Vec::new();
        let total_updates = super::READING_RING_CAP + 40;
        for step in 0..total_updates {
            let pad = super::PadState {
                left_x: (step as f32) / (total_updates as f32),
                ..Default::default()
            };
            state.update(
                &devices,
                0,
                Some(super::Value::Pad(pad)),
                (step as u64) * 4_000,
                &mut events,
            );
        }

        // Unchanged consecutive poll must not advance sequence or evict history.
        let last_pad = super::PadState {
            left_x: ((total_updates - 1) as f32) / (total_updates as f32),
            ..Default::default()
        };
        state.update(
            &devices,
            0,
            Some(super::Value::Pad(last_pad)),
            (total_updates as u64) * 4_000,
            &mut events,
        );

        let slot = &state.slots[0];
        assert_eq!(slot.sequence, total_updates as u64);
        assert_eq!(slot.history.len(), super::READING_RING_CAP);
        assert_eq!(
            slot.history.front().map(|r| r.sequence),
            Some((total_updates - super::READING_RING_CAP + 1) as u64)
        );
        assert_eq!(
            slot.history.back().map(|r| r.sequence),
            Some(total_updates as u64)
        );
    }

    #[test]
    fn trainer_ipc_page_preserves_wire_abi_offsets_and_constants() {
        use super::trainer_bridge::{
            IPC_PAGE_ADDR, IPC_SIGNATURE, IPC_VERSION, NAV_SUPPRESS_MASK, TrainerIpcPage,
        };
        assert_eq!(
            IPC_PAGE_ADDR % 0x10000,
            0,
            "IPC page must be 64 KiB aligned"
        );
        assert_eq!(IPC_PAGE_ADDR, 0x5A52_4F58_0000);
        assert_eq!(IPC_SIGNATURE, 0x5A52_4F58);
        assert_eq!(IPC_VERSION, 1);
        assert_eq!(std::mem::size_of::<TrainerIpcPage>(), 20);
        assert_eq!(std::mem::offset_of!(TrainerIpcPage, signature), 0x00);
        assert_eq!(std::mem::offset_of!(TrainerIpcPage, version), 0x04);
        assert_eq!(std::mem::offset_of!(TrainerIpcPage, host_buttons), 0x08);
        assert_eq!(std::mem::offset_of!(TrainerIpcPage, capture_active), 0x0C);
        assert_eq!(std::mem::offset_of!(TrainerIpcPage, liveness_counter), 0x10);
        assert_eq!(
            NAV_SUPPRESS_MASK,
            super::UP
                | super::DOWN
                | super::LEFT
                | super::RIGHT
                | super::A
                | super::B
                | super::LEFT_SHOULDER
                | super::RIGHT_SHOULDER
        );
    }

    #[test]
    fn trainer_bridge_publishes_buttons_and_suppresses_only_while_active() {
        use super::trainer_bridge::{NAV_SUPPRESS_MASK, TrainerIpcPage, Watchdog};
        use std::sync::atomic::Ordering;
        use std::time::Instant;

        let page = TrainerIpcPage::zeroed();
        let dog = Watchdog::new();
        let t0 = Instant::now();

        // Menu closed: buttons are published, nothing suppressed.
        let held = dog.poll_page(&page, super::A | super::X, t0);
        assert_eq!(held, 0);
        assert_eq!(
            page.host_buttons.load(Ordering::Acquire),
            super::A | super::X
        );

        // Menu opens: navigation buttons are held back from the title.
        page.capture_active.store(1, Ordering::Release);
        let held_open = dog.poll_page(&page, super::UP | super::B, t0);
        assert_eq!(held_open, NAV_SUPPRESS_MASK);
        assert_eq!(
            page.host_buttons.load(Ordering::Acquire),
            super::UP | super::B
        );
    }

    #[test]
    fn trainer_bridge_releases_after_watchdog_timeout_and_recovers_on_tick() {
        use super::trainer_bridge::{NAV_SUPPRESS_MASK, TrainerIpcPage, Watchdog};
        use std::sync::atomic::Ordering;
        use std::time::Instant;

        let page = TrainerIpcPage::zeroed();
        let dog = Watchdog::new();
        let t0 = Instant::now();

        page.capture_active.store(1, Ordering::Release);
        page.liveness_counter.store(u32::MAX, Ordering::Release);

        assert_eq!(dog.poll_page(&page, super::A, t0), NAV_SUPPRESS_MASK);
        assert_eq!(
            dog.poll_page(&page, super::A, t0 + Duration::from_millis(950)),
            NAV_SUPPRESS_MASK
        );

        // Stale heartbeat beyond 1s drops suppression so controller never locks out.
        assert_eq!(
            dog.poll_page(&page, super::A, t0 + Duration::from_millis(1050)),
            0
        );

        // Heartbeat wrap-around (u32::MAX -> 0) immediately restores suppression.
        page.liveness_counter.store(0, Ordering::Release);
        assert_eq!(
            dog.poll_page(&page, super::A, t0 + Duration::from_millis(1100)),
            NAV_SUPPRESS_MASK
        );
    }

    #[test]
    fn trainer_bridge_resets_watchdog_across_close_and_reopen() {
        use super::trainer_bridge::{NAV_SUPPRESS_MASK, TrainerIpcPage, Watchdog};
        use std::sync::atomic::Ordering;
        use std::time::Instant;

        let page = TrainerIpcPage::zeroed();
        let dog = Watchdog::new();
        let t0 = Instant::now();

        page.capture_active.store(1, Ordering::Release);
        page.liveness_counter.store(7, Ordering::Release);
        assert_eq!(dog.poll_page(&page, super::DOWN, t0), NAV_SUPPRESS_MASK);

        // Menu closes.
        page.capture_active.store(0, Ordering::Release);
        assert_eq!(
            dog.poll_page(&page, super::DOWN, t0 + Duration::from_secs(2)),
            0
        );

        // Menu reopens 5 seconds later with the same counter value: must engage cleanly.
        page.capture_active.store(1, Ordering::Release);
        assert_eq!(
            dog.poll_page(&page, super::DOWN, t0 + Duration::from_secs(5)),
            NAV_SUPPRESS_MASK
        );
    }

    #[test]
    fn f10_snapshot_hotkey_edge_triggers_swallows_and_yields_to_rebind_capture() {
        use std::sync::atomic::AtomicBool;
        let state = AtomicBool::new(false);
        let key = |vk: u8| super::KeyState {
            scan_code: 0,
            code_point: 0,
            virtual_key: vk,
            dead_key: false,
        };

        // Rising edge triggers once and swallows VK_F10 while preserving other keys.
        let mut triggers = 0u32;
        let out = super::filter_snapshot_hotkey_with(
            vec![key(b'W'), key(super::DIAG_SNAPSHOT_HOTKEY_VK)],
            &state,
            false,
            || triggers += 1,
        );
        assert_eq!(triggers, 1);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].virtual_key, b'W');

        // Sustained hold must not re-trigger, still swallowed.
        let out = super::filter_snapshot_hotkey_with(
            vec![key(super::DIAG_SNAPSHOT_HOTKEY_VK)],
            &state,
            false,
            || triggers += 1,
        );
        assert_eq!(triggers, 1);
        assert!(out.is_empty());

        // Release resets latch; next press triggers again.
        let _ = super::filter_snapshot_hotkey_with(vec![], &state, false, || triggers += 1);
        let _ = super::filter_snapshot_hotkey_with(
            vec![key(super::DIAG_SNAPSHOT_HOTKEY_VK)],
            &state,
            false,
            || triggers += 1,
        );
        assert_eq!(triggers, 2);

        // During F1 -> Controls rebind capture, VK_F10 passes through untouched without triggering.
        let out = super::filter_snapshot_hotkey_with(
            vec![key(super::DIAG_SNAPSHOT_HOTKEY_VK)],
            &state,
            true,
            || triggers += 1,
        );
        assert_eq!(triggers, 2);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].virtual_key, super::DIAG_SNAPSHOT_HOTKEY_VK);
    }
}
