//! Xbox `gameinput.dll` HLE implementation for PegasusVI.
//!
//! Aggregates host input across four gamepad slots plus keyboard and mouse:
//! - SDL3 runtime backend (`sdl`) when `SDL3.dll` is present, falling back to
//!   XInput + native PlayStation HID (`host`, `playstation`).
//! - Mouse & keyboard mapping (`mouse`) and legacy keyboard stand-in fallback
//!   (`LEGACY_KB_BUTTONS`) whenever no physical pad is actively driven.
//! - Optional deterministic script overlay on slot 0 (`script`) and diagnostic
//!   pipeline telemetry (`stats`).
//! - Dedicated 250 Hz (`4 ms`) poll worker and asynchronous rumble worker
//!   isolating blocking host calls from title-thread `IGameInput` queries.
#![allow(clippy::not_unsafe_ptr_arg_deref, non_snake_case)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::{
    Condvar, LazyLock, Mutex, MutexGuard, PoisonError,
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use crate::{HleExport, HleModule};

use super::xasync as xasync_err;
use super::xgameruntime as xgr_abi;
use xasync_err::{E_INVALIDARG, E_NOTIMPL};
use xgr_abi::{HRESULT, S_OK};

// Input backend & feature submodules
mod haptics;
pub mod mouse;
mod playstation;
mod ps5_trigger;
pub(crate) mod raw_mouse;
pub(crate) mod script;
mod sdl;
mod stats;
mod taps;
#[cfg(any(test, windows))]
mod touchpad;

/// Reports whether any native Sony HID controller (DualSense / DualShock 4) is attached.
pub fn playstation_pad_present() -> bool {
    playstation::present()
}

/// Probes all four XInput slots once at startup for initial prompt icon selection.
#[cfg(windows)]
pub fn xinput_pad_present() -> bool {
    use windows_sys::Win32::UI::Input::XboxController as xinput;
    (0..PADS as u32).any(|slot| {
        let mut raw = xinput::XINPUT_STATE::default();
        // SAFETY: `raw` is an initialized stack `XINPUT_STATE`.
        unsafe { xinput::XInputGetState(slot, &mut raw) == 0 }
    })
}

/// Probes all four XInput slots once at startup for initial prompt icon selection.
#[cfg(not(windows))]
pub fn xinput_pad_present() -> bool {
    // XInput is Windows-only; non-Windows targets rely on HID/SDL backends.
    const HAS_XINPUT: bool = false;
    HAS_XINPUT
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
        #[cfg(unix)]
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

        #[link(name = "kernel32", kind = "dylib")]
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

// GameInput ABI status codes (`FACILITY_GAMEINPUT = 0x38A`).
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as HRESULT;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as HRESULT;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as HRESULT;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as HRESULT;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as HRESULT;

// `GameInputKind` and `GameInputDeviceStatus` masks.
const KEYBOARD_KIND: u32 = 1 << 4;
const GAMEPAD_KIND: u32 = 1 << 18;
const STATUS_CONNECTED: u32 = 0x0000_0003;
const ASYNC_ENUMERATION: u32 = 1;

// `GameInputGamepadButtons` bit flags consumed by title input decoders.
const MENU: u32 = 1 << 0;
const VIEW: u32 = 1 << 1;
const A: u32 = 1 << 2;
const B: u32 = 1 << 3;
const X: u32 = 1 << 4;
const Y: u32 = 1 << 5;
const UP: u32 = 1 << 6;
const DOWN: u32 = 1 << 7;
const LEFT: u32 = 1 << 8;
const RIGHT: u32 = 1 << 9;
const LEFT_SHOULDER: u32 = 1 << 10;
const RIGHT_SHOULDER: u32 = 1 << 11;
const LEFT_STICK: u32 = 1 << 12;
const RIGHT_STICK: u32 = 1 << 13;

// Logical slot layout: 4 host gamepads, 1 keyboard stand-in pad, 1 keyboard device.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const DEVICES: usize = PADS + 2;

/// Bounded reading ring capacity per logical device and poll worker cadence.
/// 256 readings at 4 ms (`250 Hz`) retains >1.0 s of predecessor history.
const READING_RING_CAP: usize = 256;
const POLL_CADENCE: Duration = Duration::from_millis(4);

struct LegacyKeyBind {
    vk: u8,
    bit: u32,
}

const fn kb_bind(vk: u8, bit: u32) -> LegacyKeyBind {
    LegacyKeyBind { vk, bit }
}

/// Legacy keyboard stand-in bindings used when KB+M mode is disabled (`PEGASUS_CONTROLS=pad`).
const LEGACY_KB_BUTTONS: [LegacyKeyBind; 14] = [
    kb_bind(0x0D, A),
    kb_bind(0x08, B),
    kb_bind(b'X', X),
    kb_bind(b'Y', Y),
    kb_bind(0x1B, MENU),
    kb_bind(0x09, VIEW),
    kb_bind(0x26, UP),
    kb_bind(0x28, DOWN),
    kb_bind(0x25, LEFT),
    kb_bind(0x27, RIGHT),
    kb_bind(b'Q', LEFT_SHOULDER),
    kb_bind(b'E', RIGHT_SHOULDER),
    kb_bind(b'F', LEFT_STICK),
    kb_bind(b'H', RIGHT_STICK),
];

/// C-ABI `GameInputGamepadState` payload (`28` bytes): triggers `[0, 1]`, sticks `[-1, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
struct PadState {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

/// C-ABI `GameInputKeyState` payload (`12` bytes) for one held key.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
struct KeyState {
    pub scan_code: u32,
    pub code_point: u32,
    pub virtual_key: u8,
    pub dead_key: bool,
}

const _: () = {
    assert!(std::mem::size_of::<PadState>() == 28);
    assert!(std::mem::size_of::<KeyState>() == 12);
};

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
static HOST_PAD_SEEN: AtomicBool = AtomicBool::new(false);

const PAD_HOLD_WINDOW_US: u64 = 300_000;

struct SlotActivityLease {
    expires_us: [AtomicU64; PADS],
}

impl SlotActivityLease {
    const fn empty() -> Self {
        Self {
            expires_us: [const { AtomicU64::new(0) }; PADS],
        }
    }

    fn record(&self, slot_idx: usize, pad: &PadState, stamp_us: u64) {
        if pad_has_input(pad) {
            let deadline = stamp_us.saturating_add(PAD_HOLD_WINDOW_US);
            self.expires_us[slot_idx].store(deadline, Ordering::Relaxed);
        }
    }

    fn clear_slot(&self, slot_idx: usize) {
        self.expires_us[slot_idx].store(0, Ordering::Relaxed);
    }

    fn allows_kbm(&self, mode: mouse::ControlsMode, host_used_before: bool, stamp_us: u64) -> bool {
        use mouse::ControlsMode as Mode;
        match mode {
            Mode::Mnk => true,
            Mode::Pad => !host_used_before,
            Mode::Auto => self
                .expires_us
                .iter()
                .all(|slot_until| stamp_us >= slot_until.load(Ordering::Relaxed)),
        }
    }
}

static PAD_LEASE: SlotActivityLease = SlotActivityLease::empty();

fn maps_keys() -> bool {
    let mode = mouse::controls_mode();
    let seen = HOST_PAD_SEEN.load(Ordering::Relaxed);
    PAD_LEASE.allows_kbm(mode, seen, now())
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

        PAD_LEASE.record(slot, pad, now());
        if pad_has_input(pad) {
            if mouse::controls_mode() != mouse::ControlsMode::Mnk {
                pegasus_game::prompts::hook::set_active_input(true, playstation_pad_present());
            }
            if !HOST_PAD_SEEN.swap(true, Ordering::Relaxed) {
                tracing::debug!(slot, "physical gamepad activity detected");
            }
        }
    }

    pub(super) fn mark_disconnected(&mut self, slot: usize) {
        if self.last_packet[slot].take().is_some() {
            PAD_LEASE.clear_slot(slot);
        }
    }
}

/// Callback invoked on the dedicated rumble thread with `(slot, low_u16, high_u16)`.
type RumbleSink = Box<dyn FnMut(usize, u16, u16) + Send>;

/// Host device provider abstraction implemented by SDL3, XInput, and scripted wrappers.
trait Source: Send {
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    fn keys(&mut self) -> Vec<KeyState>;
    fn create_rumble_sink(&self) -> RumbleSink;
}

fn synthesize_keyboard_pad(keys: &[KeyState]) -> PadState {
    if mouse::mnk_enabled() {
        return mouse::mnk_pad(keys);
    }
    let key_axis = |vk: u8| -> f32 {
        if keys.iter().any(|entry| entry.virtual_key == vk) {
            1.0
        } else {
            0.0
        }
    };
    let buttons = LEGACY_KB_BUTTONS
        .iter()
        .filter(|bind| key_axis(bind.vk) != 0.0)
        .fold(0u32, |mask, bind| mask | bind.bit);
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
    static AUTO_A: LazyLock<u64> = LazyLock::new(|| {
        pegasus_core::env::var("PEGASUS_AUTO_A")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(0)
    });
    let secs = *AUTO_A;
    if secs == 0 {
        return false;
    }
    static START: Mutex<Option<Instant>> = Mutex::new(None);
    let mut start = lock(&START);
    if pegasus_gpu::pipeline::input_held() {
        *start = None;
        return false;
    }
    let began = *start.get_or_insert_with(Instant::now);
    auto_a_active_at(secs, began.elapsed())
}

/// Virtual-key codes for PegasusVI overlays (`F1` Settings Menu, `F2` Performance HUD,
/// `F3` Settings Menu Relaunch, `F10` 1-Key Black-Box Forensic Snapshot).
/// Note: `VK_F5` (`0x74`) is reserved for the built-in F5 Cheat & Director Menu,
/// `VK_F6` (`0x75`) toggles mouse capture, `VK_F7`/`VK_F8` are diag/vehicle keys,
/// and `VK_F9` (`0x78`) toggles force on-foot mode.
pub(crate) const SETTINGS_HOTKEY_VK: u8 = 0x70; // VK_F1
pub(crate) const PERF_HUD_HOTKEY_VK: u8 = 0x71; // VK_F2
pub(crate) const SETTINGS_RESTART_HOTKEY_VK: u8 = 0x72; // VK_F3
pub(crate) const DIAG_SNAPSHOT_HOTKEY_VK: u8 = 0x79; // VK_F10

/// Pure rising-edge filter for `F10` forensic snapshot capture and `Shift+F10`
/// (`MARK ANOMALY`):
/// - When `capturing_rebind` is true, passes all keys through untouched so `F1 -> Controls`
///   keybind capture stays unobstructed.
/// - Otherwise triggers `on_trigger(shift_held)` once per rising edge of `VK_F10` and strips
///   `VK_F10` from the key vector delivered to the title.
fn filter_snapshot_hotkey_with(
    mut held_keys: Vec<KeyState>,
    prev_down: &AtomicBool,
    capturing_rebind: bool,
    on_trigger: impl FnOnce(bool),
) -> Vec<KeyState> {
    const VK_SHIFT: u8 = 0x10;
    const VK_LSHIFT: u8 = 0xA0;
    const VK_RSHIFT: u8 = 0xA1;
    if capturing_rebind {
        prev_down.store(false, Ordering::Relaxed);
        return held_keys;
    }
    let is_down = held_keys
        .iter()
        .any(|k| k.virtual_key == DIAG_SNAPSHOT_HOTKEY_VK);
    let was_down = prev_down.swap(is_down, Ordering::Relaxed);
    if is_down && !was_down {
        let shift_held = held_keys
            .iter()
            .any(|k| matches!(k.virtual_key, VK_SHIFT | VK_LSHIFT | VK_RSHIFT));
        on_trigger(shift_held);
    }
    held_keys.retain(|k| k.virtual_key != DIAG_SNAPSHOT_HOTKEY_VK);
    held_keys
}

/// Intercepts `F10` (1-Key Black-Box Forensic Snapshot) and `Shift+F10` (`MARK ANOMALY`)
/// unconditionally in release & diagnostic builds, swallowing `VK_F10` from title
/// visibility unless `F1 -> Controls` is actively capturing a keybind.
fn filter_snapshot_hotkey(held_keys: Vec<KeyState>) -> Vec<KeyState> {
    static F10_DOWN: AtomicBool = AtomicBool::new(false);
    filter_snapshot_hotkey_with(
        held_keys,
        &F10_DOWN,
        mouse::is_capturing_rebind(),
        |shift_held| {
            if shift_held {
                let _ = pegasus_gpu::diag_snapshot::on_mark_anomaly_key();
            } else {
                let _ = pegasus_gpu::diag_snapshot::on_key();
            }
        },
    )
}

/// Intercepts `F2` (toggle Perf HUD) and `Shift+F2` (cycle HUD detail level)
/// on rising edge and strips `F2` from keys delivered to the title.
fn filter_perf_hotkey(mut held_keys: Vec<KeyState>) -> Vec<KeyState> {
    use pegasus_gpu::overlay::perf;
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
    held_vks: [u8; 32],
    held_vks_len: usize,
}

impl MenuPollSnapshot {
    #[inline]
    fn held_vks(&self) -> &[u8] {
        &self.held_vks[..self.held_vks_len]
    }
}

fn vk_to_menu_action(vk: u8) -> u32 {
    match vk {
        SETTINGS_HOTKEY_VK => crate::settings::TOGGLE,
        SETTINGS_RESTART_HOTKEY_VK => crate::settings::RESTART, // VK_F3 (keeps VK_F5 dedicated to Trainer)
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
    const MENU_CHORDS: [u32; 2] = [VIEW | MENU, LEFT_SHOULDER | RIGHT_SHOULDER | VIEW];
    const STICK_NAV_THRESHOLD: f32 = 0.5;

    let mut mask = 0u32;
    #[allow(clippy::manual_contains)]
    if MENU_CHORDS
        .iter()
        .any(|&chord| (pad.buttons & chord) == chord)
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
    let mut held_vks = [0u8; 32];
    let mut held_vks_len = 0usize;
    for ks in keys {
        if held_vks_len < held_vks.len() {
            held_vks[held_vks_len] = ks.virtual_key;
            held_vks_len += 1;
        }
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
        held_vks_len,
    }
}

/// Forwards poll inputs to the settings overlay; returns `true` while the overlay
/// owns input so title pads, keys, and mapped mouse buttons stay neutral.
fn poll_settings_menu(pads: &[Option<PadState>; PADS], keys: &[KeyState]) -> bool {
    let snap = extract_menu_poll(pads, keys);
    crate::settings::input_with_state(snap.menu_mask, snap.digital_buttons, snap.held_vks())
}

#[cfg(test)]
#[test]
fn menu_poll_separates_analog_drift_from_digital_button_swallow() {
    for (drift, chord_on_one_axis) in [(0.35f32, true), (0.40, false)] {
        let base = Instant::now();
        let shortly = base + Duration::from_millis(20);
        let make_drifting = |btn_mask: u32| PadState {
            buttons: btn_mask,
            left_x: drift,
            right_y: -drift,
            left_trigger: drift,
            ..Default::default()
        };

        let close_with_drift = make_drifting(B);
        assert!(pad_has_input(&close_with_drift));
        let snap_close = extract_menu_poll(&[Some(close_with_drift), None, None, None], &[]);
        assert_eq!(snap_close.menu_mask, crate::settings::BACK);
        assert_eq!(snap_close.digital_buttons, B);

        let swallow = crate::settings::CloseHold::start(
            snap_close.menu_mask,
            snap_close.digital_buttons,
            snap_close.held_vks(),
            base,
        );
        assert!(swallow.active(
            snap_close.menu_mask,
            snap_close.digital_buttons,
            snap_close.held_vks(),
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
            snap_drift.held_vks(),
            shortly,
        ));

        // Holding a controller toggle chord respects SWALLOW_MAX bound.
        let chord_pad = if chord_on_one_axis {
            PadState {
                buttons: MENU | VIEW,
                left_x: drift,
                ..Default::default()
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
            snap_chord.held_vks(),
            base,
        );
        assert!(chord_swallow.active(
            snap_chord.menu_mask,
            snap_chord.digital_buttons,
            snap_chord.held_vks(),
            base + Duration::from_secs(1),
        ));
        assert!(!chord_swallow.active(
            snap_chord.menu_mask,
            snap_chord.digital_buttons,
            snap_chord.held_vks(),
            base + crate::settings::SWALLOW_MAX,
        ));
    }

    // Stack-backed held_vks caps cleanly at 32 entries while still evaluating menu actions for all keys.
    let mut keys = Vec::new();
    for i in 0..40u8 {
        keys.push(KeyState {
            scan_code: 0,
            code_point: 0,
            virtual_key: if i == 35 { 0x1B } else { 0x41 },
            dead_key: false,
        });
    }
    let snap = extract_menu_poll(&[None, None, None, None], &keys);
    assert_eq!(snap.held_vks().len(), 32);
    assert_eq!(snap.menu_mask, crate::settings::BACK);
}

// ============================================================================
// Clean-room COM vtables, device descriptors, reading ring, and polling hub
// ============================================================================

#[repr(C)]
struct VTable<const SLOTS: usize>([*const (); SLOTS]);

// SAFETY: Immutable table of static extern "system" function pointers.
unsafe impl<const SLOTS: usize> Sync for VTable<SLOTS> {}

/// Static `IGameInput` COM root object returned by `GameInputCreate`.
#[repr(C)]
pub struct Object {
    vtbl: &'static VTable<22>,
    engine: *const Hub,
}

/// Static `IGameInputDevice` COM object representing one logical slot (`0..DEVICES`).
#[repr(C)]
pub struct Device {
    vtbl: &'static VTable<21>,
    engine: *const Hub,
    slot_id: usize,
    descriptor: DeviceDescriptor,
}

/// C-ABI `GameInputDeviceInfo` header (`device_id` at `+0x20`).
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // Fields read by title code across COM ABI boundary
struct DeviceDescriptor {
    info_size: u32,
    vendor_id: u16,
    product_id: u16,
    revision_num: u16,
    interface_num: u8,
    collection_num: u8,
    usage_pair: [u16; 2],
    fw_versions: [u16; 8],
    device_id: [u8; 32],
    root_device_id: [u8; 32],
    device_family: i32,
    capability_flags: u32,
    supported_kinds: u32,
    rumble_motor_mask: u32,
    trailing_fields: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceDescriptor, device_id) == 0x20);

const fn slot_input_kind(slot_id: usize) -> u32 {
    if slot_id == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

fn slot_rumble_mask(slot_id: usize) -> u32 {
    if slot_id >= PADS {
        return 0;
    }
    // Advertise low/high motors plus impulse-trigger bits when DualSense trigger
    // hooks are active so hot-plugged Sony controllers receive trigger levels.
    if playstation::trigger_hooks_wanted() {
        0x0F
    } else {
        0x03
    }
}

impl Device {
    fn build_unlinked(slot_id: usize) -> Self {
        let mut device_id = [0u8; 32];
        device_id[..4].copy_from_slice(b"pgvi");
        device_id[31] = (slot_id as u8) + 1;
        let descriptor = DeviceDescriptor {
            info_size: std::mem::size_of::<DeviceDescriptor>() as u32,
            device_id,
            root_device_id: device_id,
            supported_kinds: slot_input_kind(slot_id),
            rumble_motor_mask: slot_rumble_mask(slot_id),
            ..Default::default()
        };
        Self {
            vtbl: &com_api::DEVICE_VTBL,
            engine: std::ptr::null(),
            slot_id,
            descriptor,
        }
    }

    #[inline]
    fn owner_hub(&self) -> &'static Hub {
        // SAFETY: Populated during `Hub::allocate_static` prior to sharing; hubs live `'static`.
        unsafe { &*self.engine }
    }
}

#[derive(PartialEq)]
enum ReadingPayload {
    Gamepad(PadState),
    Keyboard(Vec<KeyState>),
}

/// Heap-allocated, COM-reference-counted `IGameInputReading`.
#[repr(C)]
pub struct Reading {
    vtbl: &'static VTable<25>,
    ref_count: AtomicU32,
    owner_device: *const Device,
    seq_num: u64,
    stamp_us: u64,
    payload: ReadingPayload,
}

impl Reading {
    #[inline]
    fn kind_bits(&self) -> u32 {
        match self.payload {
            ReadingPayload::Gamepad(_) => GAMEPAD_KIND,
            ReadingPayload::Keyboard(_) => KEYBOARD_KIND,
        }
    }

    #[inline]
    fn retain_ref(&self) -> u32 {
        self.ref_count.fetch_add(1, Ordering::Relaxed) + 1
    }
}

/// Owning smart handle for one reference to a heap-boxed [`Reading`].
struct ReadingHandle(NonNull<Reading>);

impl ReadingHandle {
    fn allocate(
        owner_device: *const Device,
        seq_num: u64,
        stamp_us: u64,
        payload: ReadingPayload,
    ) -> Self {
        let boxed = Box::new(Reading {
            vtbl: &com_api::READING_VTBL,
            ref_count: AtomicU32::new(1),
            owner_device,
            seq_num,
            stamp_us,
            payload,
        });
        Self(NonNull::from(Box::leak(boxed)))
    }

    fn export_com_ref(&self) -> *const Reading {
        self.retain_ref();
        self.0.as_ptr()
    }
}

impl Deref for ReadingHandle {
    type Target = Reading;

    fn deref(&self) -> &Self::Target {
        // SAFETY: Live reference count >= 1 guarantees valid backing allocation.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for ReadingHandle {
    fn drop(&mut self) {
        com_api::release_reading_raw(self.0.as_ptr());
    }
}

type DeviceStatusFn = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct DeviceWatcher {
    token: u64,
    target_device_addr: usize,
    kind_mask: u32,
    status_mask: u32,
    user_ctx: usize,
    handler: DeviceStatusFn,
}

impl DeviceWatcher {
    fn matches_channel(&self, nodes: &[Device; DEVICES], slot_id: usize) -> bool {
        if (slot_input_kind(slot_id) & self.kind_mask) == 0 {
            return false;
        }
        self.target_device_addr == 0
            || self.target_device_addr == (&raw const nodes[slot_id] as usize)
    }

    fn notice(
        &self,
        slot_id: usize,
        stamp_us: u64,
        new_status: u32,
        old_status: u32,
    ) -> DeviceNotice {
        DeviceNotice {
            watcher: *self,
            slot_id,
            stamp_us,
            new_status,
            old_status,
        }
    }
}

struct DeviceNotice {
    watcher: DeviceWatcher,
    slot_id: usize,
    stamp_us: u64,
    new_status: u32,
    old_status: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct InFlightDispatch {
    token: u64,
    thread_id: ThreadId,
}

#[derive(Default)]
struct DeviceChannel {
    attached: bool,
    head_seq: u64,
    ring: VecDeque<ReadingHandle>,
}

impl DeviceChannel {
    fn latest_for_kind(&self, kind_mask: u32) -> Option<&ReadingHandle> {
        self.ring
            .back()
            .filter(|entry| (entry.kind_bits() & kind_mask) != 0)
    }

    fn contains_sequence(&self, seq_num: u64) -> bool {
        self.ring
            .front()
            .is_some_and(|oldest| seq_num >= oldest.seq_num)
    }

    fn find_relative(
        &self,
        ref_seq: u64,
        kind_mask: u32,
        search_forward: bool,
    ) -> Option<&ReadingHandle> {
        let matches = |entry: &&ReadingHandle| (entry.kind_bits() & kind_mask) != 0;
        if search_forward {
            self.ring
                .iter()
                .filter(|entry| entry.seq_num > ref_seq)
                .find(matches)
        } else {
            self.ring
                .iter()
                .rev()
                .filter(|entry| entry.seq_num < ref_seq)
                .find(matches)
        }
    }

    fn find_at_or_before(&self, timestamp_us: u64) -> Option<&ReadingHandle> {
        self.ring
            .iter()
            .rev()
            .find(|entry| entry.stamp_us <= timestamp_us)
    }

    fn push_reading(
        &mut self,
        device_ptr: *const Device,
        slot_id: usize,
        stamp_us: u64,
        payload: ReadingPayload,
    ) {
        self.head_seq += 1;
        if let ReadingPayload::Gamepad(ref pad) = payload {
            stats::record_pad_transition(slot_id, self.head_seq, stamp_us, pad);
        }
        if self.ring.len() >= READING_RING_CAP {
            let _ = self.ring.pop_front();
        }
        self.ring.push_back(ReadingHandle::allocate(
            device_ptr,
            self.head_seq,
            stamp_us,
            payload,
        ));
    }
}

struct InputRegistry {
    kbm_mapped: bool,
    tap_holds: [taps::Taps; FALLBACK + 1],
    channels: [DeviceChannel; DEVICES],
    watchers: Vec<DeviceWatcher>,
    queued_notices: Vec<DeviceNotice>,
    active_dispatches: Vec<InFlightDispatch>,
}

impl InputRegistry {
    fn new() -> Self {
        Self {
            kbm_mapped: true,
            tap_holds: std::array::from_fn(|_| taps::Taps::default()),
            channels: std::array::from_fn(|_| DeviceChannel::default()),
            watchers: Vec::new(),
            queued_notices: Vec::new(),
            active_dispatches: Vec::new(),
        }
    }

    fn remove_watcher(&mut self, token: u64) {
        self.watchers.retain(|w| w.token != token);
        self.queued_notices.retain(|n| n.watcher.token != token);
    }

    fn ingest_poll(
        &mut self,
        nodes: &[Device; DEVICES],
        host_pads: [Option<PadState>; PADS],
        host_keys: Vec<KeyState>,
        input_blocked: bool,
    ) -> Vec<DeviceNotice> {
        let stamp_us = now();
        let mut notices = std::mem::take(&mut self.queued_notices);
        let (pads, keys) = if input_blocked {
            (
                host_pads.map(|slot| slot.map(|_| PadState::default())),
                Vec::new(),
            )
        } else {
            (host_pads, host_keys)
        };
        let has_host_pad = pads.iter().any(Option::is_some);
        let map_active = !input_blocked && maps_keys();
        if self.kbm_mapped != map_active {
            self.kbm_mapped = map_active;
            mouse::flush_pending_motion();
        }
        let synth = if map_active {
            synthesize_keyboard_pad(&keys)
        } else {
            PadState::default()
        };
        if map_active
            && mouse::controls_mode() != mouse::ControlsMode::Pad
            && (!keys.is_empty() || pad_has_input(&synth))
        {
            pegasus_game::prompts::hook::set_active_input(false, false);
        }
        let captured_kbm = map_active && mouse::mouse_captured();
        let stand_in = (!has_host_pad).then(PadState::default);
        for (slot_id, slot_pad) in pads.into_iter().chain([stand_in]).enumerate() {
            let overlay =
                self.tap_holds[slot_id].poll(synth, captured_kbm && slot_pad.is_some(), stamp_us);
            let merged = slot_pad.map(|base| merge_keyboard_overlay(base, &overlay));
            self.commit_channel(
                nodes,
                slot_id,
                merged.map(ReadingPayload::Gamepad),
                stamp_us,
                &mut notices,
            );
        }
        self.commit_channel(
            nodes,
            KEYBOARD,
            Some(ReadingPayload::Keyboard(keys)),
            stamp_us,
            &mut notices,
        );
        notices
    }

    fn commit_channel(
        &mut self,
        nodes: &[Device; DEVICES],
        slot_id: usize,
        incoming: Option<ReadingPayload>,
        stamp_us: u64,
        notices: &mut Vec<DeviceNotice>,
    ) {
        let chan = &mut self.channels[slot_id];
        let prev_attached = chan.attached;
        chan.attached = incoming.is_some();

        if let Some(payload) = incoming {
            let changed = !prev_attached
                || chan
                    .ring
                    .back()
                    .is_none_or(|latest| latest.payload != payload);
            if changed {
                chan.push_reading(&raw const nodes[slot_id], slot_id, stamp_us, payload);
            }
        }

        if prev_attached != chan.attached {
            tracing::debug!(
                slot = slot_id,
                connected = chan.attached,
                "gameinput: device status transition"
            );
            let (new_status, old_status) = if prev_attached {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            for watcher in &self.watchers {
                if (watcher.status_mask & STATUS_CONNECTED) != 0
                    && watcher.matches_channel(nodes, slot_id)
                {
                    notices.push(watcher.notice(slot_id, stamp_us, new_status, old_status));
                }
            }
        }
    }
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

/// Process-lifetime GameInput hub owning the COM root, device descriptors,
/// host input backend, asynchronous rumble queue, and reading rings.
pub struct Hub {
    com_root: Object,
    device_nodes: [Device; DEVICES],
    backend: Mutex<Box<dyn Source>>,
    rumble_sink: Mutex<RumbleSink>,
    rumble_queue: RumbleMailbox,
    registry: Mutex<InputRegistry>,
    dispatch_done: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: Back-pointers are written once during `Hub::allocate_static` before publication;
// all mutable fields live inside `Mutex`es or atomic storage.
unsafe impl Send for Hub {}
// SAFETY: Same synchronization invariant as `Send`.
unsafe impl Sync for Hub {}

static CLOCK_ORIGIN: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Monotonic microsecond clock backing all GameInput timestamps.
fn now() -> u64 {
    CLOCK_ORIGIN.elapsed().as_micros() as u64
}

impl Hub {
    fn allocate_static(source: Box<dyn Source>) -> &'static Self {
        let sink = source.create_rumble_sink();
        let raw_ptr = Box::into_raw(Box::new(Self {
            com_root: Object {
                vtbl: &com_api::INPUT_VTBL,
                engine: std::ptr::null(),
            },
            device_nodes: std::array::from_fn(Device::build_unlinked),
            backend: Mutex::new(source),
            rumble_sink: Mutex::new(sink),
            rumble_queue: RumbleMailbox::new(),
            registry: Mutex::new(InputRegistry::new()),
            dispatch_done: Condvar::new(),
        }));
        // SAFETY: Exclusive raw pointer initialized before leaking to `'static`.
        unsafe {
            (*raw_ptr).com_root.engine = raw_ptr;
            for node in &mut (*raw_ptr).device_nodes {
                node.engine = raw_ptr;
            }
            &*raw_ptr
        }
    }

    fn spawn_workers(source: Box<dyn Source>) -> &'static Self {
        let hub = Self::allocate_static(source);
        pegasus_gpu::on_every_report(stats::emit_report);
        pegasus_gpu::queue::on_present(stats::on_present);
        hub.poll_cycle();
        std::thread::spawn(move || {
            pegasus_tracy::thread_name("pegasus-gameinput-poll");
            crate::modules::placement::pin_title_thread();
            loop {
                std::thread::sleep(POLL_CADENCE);
                hub.poll_cycle();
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

    #[inline]
    fn registry(&self) -> MutexGuard<'_, InputRegistry> {
        lock(&self.registry)
    }

    fn flush_rumble(&self) {
        let mut sink = lock(&self.rumble_sink);
        self.rumble_queue.flush_into(&mut sink);
    }

    fn slot_of(&self, device_ptr: *const Device) -> Option<usize> {
        self.device_nodes
            .iter()
            .position(|node| std::ptr::eq(node, device_ptr))
    }

    fn poll_cycle(&self) {
        stats::record_poll_start();
        let (mut pads, raw_keys) = self.sample_backend();
        let raw_buttons = pads.iter().flatten().fold(0u32, |b, p| b | p.buttons);
        if mod_bridge::is_registered() {
            mod_bridge::publish_poll_input(raw_buttons, &raw_keys);
        }
        let suppressed_bits = trainer_bridge::sync_buttons(raw_buttons);
        #[cfg(feature = "diagnostics")]
        let raw_keys = filter_diagnostic_hotkeys(raw_keys);
        let raw_keys = filter_snapshot_hotkey(raw_keys);
        let mut keys = filter_perf_hotkey(raw_keys);
        // Evaluate F1 Settings Menu BEFORE applying trainer button masking so controller
        // chords (`LB + RB + View`, `View + Menu`) can always preempt F5 cleanly.
        let settings_blocked = poll_settings_menu(&pads, &keys);
        let mod_blocked =
            mod_bridge::is_title_input_suppressed(raw_buttons, &keys, settings_blocked);
        if suppressed_bits != 0 {
            let keep_mask = !suppressed_bits;
            for state in pads.iter_mut().flatten() {
                state.buttons &= keep_mask;
            }
        }
        let blocked = settings_blocked || mod_blocked || pegasus_gpu::pipeline::input_held();
        keys.retain(|k| k.virtual_key != SETTINGS_HOTKEY_VK);
        let pending_notices = self
            .registry()
            .ingest_poll(&self.device_nodes, pads, keys, blocked);
        stats::mark_poll_complete();
        self.dispatch_notices(pending_notices);
    }

    fn sample_backend(&self) -> ([Option<PadState>; PADS], Vec<KeyState>) {
        let lock_start = Instant::now();
        let mut source = lock(&self.backend);
        let lock_wait = lock_start.elapsed();
        let mut pads: [Option<PadState>; PADS] = std::array::from_fn(|idx| source.pad(idx));
        if auto_a_down() {
            let mut any_pad = false;
            for pad in pads.iter_mut().flatten() {
                pad.buttons |= A;
                any_pad = true;
            }
            if !any_pad {
                pads[0] = Some(PadState {
                    buttons: A,
                    ..Default::default()
                });
            }
        }
        let kb_start = Instant::now();
        let sampled_keys = source.keys();
        stats::record_host_poll(lock_wait, kb_start.elapsed());
        (pads, sampled_keys)
    }

    /// Invokes device status callbacks outside the registry lock so re-entrant
    /// queries and `UnregisterCallback` waits never deadlock.
    fn dispatch_notices(&self, notices: Vec<DeviceNotice>) {
        let caller_tid = std::thread::current().id();
        for item in notices {
            let reg = item.watcher;
            let ticket = InFlightDispatch {
                token: reg.token,
                thread_id: caller_tid,
            };
            {
                let mut guard = self.registry();
                if !guard.watchers.iter().any(|w| w.token == reg.token) {
                    continue;
                }
                guard.active_dispatches.push(ticket);
            }
            (reg.handler)(
                reg.token,
                reg.user_ctx as *mut c_void,
                &raw const self.device_nodes[item.slot_id],
                item.stamp_us,
                item.new_status,
                item.old_status,
            );
            let mut guard = self.registry();
            if let Some(pos) = guard.active_dispatches.iter().position(|x| *x == ticket) {
                guard.active_dispatches.swap_remove(pos);
            }
            self.dispatch_done.notify_all();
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

static GLOBAL_HUB: LazyLock<&'static Hub> =
    LazyLock::new(|| Hub::spawn_workers(script::attach(select_host_source())));

/// Export `#1` of `gameinput.dll`: hands out the process-singleton `IGameInput` pointer.
pub extern "system" fn GameInputCreate(out_root: *mut *const Object) -> HRESULT {
    tracing::debug!("gameinput: GameInputCreate invoked");
    if out_root.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Caller passed a non-null out pointer for `*const Object`.
    unsafe { out_root.write(&raw const GLOBAL_HUB.com_root) };
    S_OK
}

mod com_api {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use super::{
        ASYNC_ENUMERATION, DEVICE_DISCONNECTED, DEVICE_NOT_FOUND, DEVICES, Device,
        DeviceDescriptor, DeviceStatusFn, DeviceWatcher, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL,
        HRESULT, Hub, InputRegistry, KeyState, Object, PADS, PadState, READING_NOT_FOUND,
        REFERENCE_TOO_OLD, Reading, ReadingHandle, ReadingPayload, S_OK, STATUS_CONNECTED, VTable,
        now, playstation, stats,
    };

    type RootPtr = *const Object;
    type ComOut = *mut *const c_void;

    static NEXT_CALLBACK_TOKEN: AtomicU64 = AtomicU64::new(1);

    #[inline]
    fn root_hub(this: RootPtr) -> &'static Hub {
        // SAFETY: `this` points to `Hub::com_root`, which lives for `'static`.
        unsafe { &*(*this).engine }
    }

    #[inline]
    fn reading_ref<'a>(this: *const Reading) -> &'a Reading {
        // SAFETY: Caller passes a valid COM `IGameInputReading` pointer we allocated.
        unsafe { &*this }
    }

    fn write_null_and_fail(out: ComOut, hr: HRESULT) -> HRESULT {
        if !out.is_null() {
            // SAFETY: Non-null COM out pointer cleared on error per COM contract.
            unsafe { out.write(std::ptr::null()) };
        }
        hr
    }

    fn write_reading_out(out: ComOut, entry: Option<&ReadingHandle>) -> HRESULT {
        if out.is_null() {
            return E_INVALIDARG;
        }
        match entry {
            Some(handle) => {
                // SAFETY: Non-null COM out pointer receives AddRef'd `Reading` pointer.
                unsafe { out.write(handle.export_com_ref().cast()) };
                S_OK
            }
            None => write_null_and_fail(out, READING_NOT_FOUND),
        }
    }

    fn emit_next_token(out_token: *mut u64) -> HRESULT {
        if !out_token.is_null() {
            let tok = NEXT_CALLBACK_TOKEN.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null token out pointer.
            unsafe { out_token.write(tok) };
        }
        S_OK
    }

    fn log_reading_delivery(
        reg: &InputRegistry,
        req_slot: Option<usize>,
        delivered: Option<&ReadingHandle>,
        is_current: bool,
    ) {
        let Some(entry) = delivered else {
            stats::record_query_miss(req_slot, false);
            return;
        };
        if matches!(entry.payload, ReadingPayload::Gamepad(_)) {
            // SAFETY: `owner_device` points to a static element of `Hub::device_nodes`.
            let slot_id = unsafe { (*entry.owner_device).slot_id };
            let head_seq = reg.channels[slot_id].head_seq;
            stats::record_pad_delivery(
                slot_id,
                entry.seq_num,
                entry.stamp_us,
                head_seq,
                is_current,
            );
        }
    }

    // ---- Shared IUnknown handlers ----

    extern "system" fn com_query_interface(
        _this: *const c_void,
        _iid: *const c_void,
        out: ComOut,
    ) -> HRESULT {
        tracing::warn!("gameinput: QueryInterface unsupported");
        write_null_and_fail(out, E_NOINTERFACE)
    }

    extern "system" fn com_static_ref(_this: *const c_void) -> u32 {
        1
    }

    // ---- IGameInput vtable methods ----

    extern "system" fn gi_get_current_timestamp(_this: RootPtr) -> u64 {
        stats::record_timestamp_query();
        now()
    }

    extern "system" fn gi_get_current_reading(
        this: RootPtr,
        kind_mask: u32,
        device_ptr: *const Device,
        out_reading: ComOut,
    ) -> HRESULT {
        let hub = root_hub(this);
        let dev_slot = hub.slot_of(device_ptr);
        stats::record_query(stats::QueryOp::Current, dev_slot);

        let mut reg = hub.registry();
        let chosen = if device_ptr.is_null() {
            (0..DEVICES)
                .filter(|&idx| reg.channels[idx].attached)
                .filter_map(|idx| reg.channels[idx].latest_for_kind(kind_mask))
                .max_by_key(|entry| entry.stamp_us)
        } else {
            let Some(idx) = dev_slot else {
                return write_null_and_fail(out_reading, E_INVALIDARG);
            };
            if !reg.channels[idx].attached {
                return write_null_and_fail(out_reading, DEVICE_DISCONNECTED);
            }
            reg.channels[idx].latest_for_kind(kind_mask)
        };

        tracing::trace!(
            kind = format_args!("{kind_mask:#x}"),
            device = ?dev_slot,
            sequence = chosen.map(|r| r.seq_num),
            "gameinput: current reading served"
        );
        log_reading_delivery(&reg, dev_slot, chosen, true);

        let pad_info = chosen.and_then(|entry| match entry.payload {
            ReadingPayload::Gamepad(pad) => hub.slot_of(entry.owner_device).map(|idx| (idx, pad)),
            ReadingPayload::Keyboard(_) => None,
        });
        let hr = write_reading_out(out_reading, chosen);
        if hr == S_OK
            && let Some((slot_idx, pad)) = pad_info
        {
            reg.tap_holds[slot_idx].read(pad);
        }
        hr
    }

    fn query_adjacent_reading(
        this: RootPtr,
        reference_ptr: *const Reading,
        kind_mask: u32,
        device_ptr: *const Device,
        out_reading: ComOut,
        forward: bool,
    ) -> HRESULT {
        if reference_ptr.is_null() {
            return write_null_and_fail(out_reading, E_INVALIDARG);
        }
        let hub = root_hub(this);
        let ref_entry = reading_ref(reference_ptr);
        let op = if forward {
            stats::QueryOp::Next
        } else {
            stats::QueryOp::Previous
        };
        let ref_slot = hub.slot_of(ref_entry.owner_device);
        stats::record_query(op, ref_slot);

        let Some(slot_idx) = ref_slot else {
            return write_null_and_fail(out_reading, E_INVALIDARG);
        };
        if !device_ptr.is_null() && !std::ptr::eq(device_ptr, ref_entry.owner_device) {
            return write_null_and_fail(out_reading, E_INVALIDARG);
        }

        let reg = hub.registry();
        let chan = &reg.channels[slot_idx];
        if !chan.contains_sequence(ref_entry.seq_num) {
            stats::record_query_miss(Some(slot_idx), true);
            return write_null_and_fail(out_reading, REFERENCE_TOO_OLD);
        }
        let found = chan.find_relative(ref_entry.seq_num, kind_mask, forward);
        log_reading_delivery(&reg, Some(slot_idx), found, false);
        write_reading_out(out_reading, found)
    }

    extern "system" fn gi_get_next_reading(
        this: RootPtr,
        reference: *const Reading,
        kind_mask: u32,
        device: *const Device,
        out_reading: ComOut,
    ) -> HRESULT {
        query_adjacent_reading(this, reference, kind_mask, device, out_reading, true)
    }

    extern "system" fn gi_get_previous_reading(
        this: RootPtr,
        reference: *const Reading,
        kind_mask: u32,
        device: *const Device,
        out_reading: ComOut,
    ) -> HRESULT {
        query_adjacent_reading(this, reference, kind_mask, device, out_reading, false)
    }

    extern "system" fn gi_get_temporal_reading(
        this: RootPtr,
        timestamp_us: u64,
        device_ptr: *const Device,
        out_reading: ComOut,
    ) -> HRESULT {
        let hub = root_hub(this);
        let dev_slot = hub.slot_of(device_ptr);
        stats::record_query(stats::QueryOp::Temporal, dev_slot);
        let Some(slot_idx) = dev_slot else {
            return write_null_and_fail(out_reading, E_INVALIDARG);
        };
        let reg = hub.registry();
        let matched = reg.channels[slot_idx].find_at_or_before(timestamp_us);
        log_reading_delivery(&reg, Some(slot_idx), matched, false);
        write_reading_out(out_reading, matched)
    }

    extern "system" fn gi_register_reading_cb(
        _this: RootPtr,
        _device: *const c_void,
        _kind: u32,
        _threshold: f32,
        _ctx: *mut c_void,
        _cb: *const c_void,
        out_token: *mut u64,
    ) -> HRESULT {
        tracing::warn!("gameinput: RegisterReadingCallback stubbed (title polls)");
        emit_next_token(out_token)
    }

    extern "system" fn gi_register_device_cb(
        this: RootPtr,
        device_ptr: *const Device,
        kind_mask: u32,
        status_mask: u32,
        enum_kind: u32,
        user_ctx: *mut c_void,
        handler: Option<DeviceStatusFn>,
        out_token: *mut u64,
    ) -> HRESULT {
        let Some(handler) = handler else {
            return E_INVALIDARG;
        };
        let hub = root_hub(this);
        let token = NEXT_CALLBACK_TOKEN.fetch_add(1, Ordering::Relaxed);
        let watcher = DeviceWatcher {
            token,
            target_device_addr: device_ptr as usize,
            kind_mask,
            status_mask,
            user_ctx: user_ctx as usize,
            handler,
        };

        let mut immediate_notices = Vec::new();
        {
            let mut reg = hub.registry();
            if enum_kind != 0 && (status_mask & STATUS_CONNECTED) != 0 {
                let stamp = now();
                for slot_id in 0..DEVICES {
                    if reg.channels[slot_id].attached
                        && watcher.matches_channel(&hub.device_nodes, slot_id)
                    {
                        immediate_notices.push(watcher.notice(slot_id, stamp, STATUS_CONNECTED, 0));
                    }
                }
            }
            tracing::debug!(
                kind = format_args!("{kind_mask:#x}"),
                enumeration = enum_kind,
                devices = immediate_notices.len(),
                "gameinput: registered device callback"
            );
            reg.watchers.push(watcher);
            if enum_kind == ASYNC_ENUMERATION {
                reg.queued_notices.append(&mut immediate_notices);
            }
        }
        if !out_token.is_null() {
            // SAFETY: Validated non-null token out pointer.
            unsafe { out_token.write(token) };
        }
        hub.dispatch_notices(immediate_notices);
        S_OK
    }

    extern "system" fn gi_register_noop_cb(
        _this: RootPtr,
        _device: *const c_void,
        _ctx: *mut c_void,
        _cb: *const c_void,
        out_token: *mut u64,
    ) -> HRESULT {
        emit_next_token(out_token)
    }

    extern "system" fn gi_stop_callback(this: RootPtr, token: u64) {
        root_hub(this).registry().remove_watcher(token);
    }

    extern "system" fn gi_unregister_callback(this: RootPtr, token: u64, timeout_us: u64) -> bool {
        let hub = root_hub(this);
        let caller_tid = std::thread::current().id();
        let deadline = Instant::now().checked_add(Duration::from_micros(timeout_us));
        let mut reg = hub.registry();
        reg.remove_watcher(token);

        loop {
            let mut other_running = false;
            for active in &reg.active_dispatches {
                if active.token != token {
                    continue;
                }
                if active.thread_id == caller_tid {
                    return false;
                }
                other_running = true;
            }
            if !other_running {
                return true;
            }
            reg = match deadline {
                None => hub
                    .dispatch_done
                    .wait(reg)
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
                Some(limit) => {
                    let Some(remaining) = limit.checked_duration_since(Instant::now()) else {
                        return false;
                    };
                    hub.dispatch_done
                        .wait_timeout(reg, remaining)
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .0
                }
            };
        }
    }

    extern "system" fn gi_create_dispatcher(_this: RootPtr, out: ComOut) -> HRESULT {
        tracing::warn!("gameinput: CreateDispatcher unsupported");
        write_null_and_fail(out, E_NOTIMPL)
    }

    extern "system" fn gi_create_aggregate(_this: RootPtr, _kind: u32, out: ComOut) -> HRESULT {
        tracing::warn!("gameinput: CreateAggregateDevice unsupported");
        write_null_and_fail(out, E_NOTIMPL)
    }

    extern "system" fn gi_find_device_by_id(
        this: RootPtr,
        id_ptr: *const [u8; 32],
        out_device: ComOut,
    ) -> HRESULT {
        if id_ptr.is_null() || out_device.is_null() {
            return write_null_and_fail(out_device, E_INVALIDARG);
        }
        // SAFETY: Validated non-null 32-byte device identifier pointer.
        let target_id = unsafe { *id_ptr };
        let hub = root_hub(this);
        match hub
            .device_nodes
            .iter()
            .find(|node| node.descriptor.device_id == target_id)
        {
            Some(node) => {
                // SAFETY: Validated non-null out pointer receives static `Device` pointer.
                unsafe { out_device.write((&raw const *node).cast()) };
                S_OK
            }
            None => write_null_and_fail(out_device, DEVICE_NOT_FOUND),
        }
    }

    extern "system" fn gi_find_device_unsupported(
        _this: RootPtr,
        _value: *const c_void,
        out_device: ComOut,
    ) -> HRESULT {
        write_null_and_fail(out_device, DEVICE_NOT_FOUND)
    }

    extern "system" fn gi_enable_oem_device(
        _this: RootPtr,
        _vendor: u16,
        _product: u16,
        _iface: u8,
        _collection: u8,
    ) -> HRESULT {
        S_OK
    }

    extern "system" fn gi_set_focus_policy(_this: RootPtr, _policy: u32) {}

    pub(super) static INPUT_VTBL: VTable<22> = VTable([
        com_query_interface as *const (),        // 0x00 QueryInterface
        com_static_ref as *const (),             // 0x08 AddRef
        com_static_ref as *const (),             // 0x10 Release
        gi_get_current_timestamp as *const (),   // 0x18 GetCurrentTimestamp
        gi_get_current_reading as *const (),     // 0x20 GetCurrentReading
        gi_get_next_reading as *const (),        // 0x28 GetNextReading
        gi_get_previous_reading as *const (),    // 0x30 GetPreviousReading
        gi_get_temporal_reading as *const (),    // 0x38 GetTemporalReading
        gi_register_reading_cb as *const (),     // 0x40 RegisterReadingCallback
        gi_register_device_cb as *const (),      // 0x48 RegisterDeviceCallback
        gi_register_noop_cb as *const (),        // 0x50 RegisterSystemButtonCallback
        gi_register_noop_cb as *const (),        // 0x58 RegisterKeyboardLayoutCallback
        gi_stop_callback as *const (),           // 0x60 StopCallback
        gi_unregister_callback as *const (),     // 0x68 UnregisterCallback
        gi_create_dispatcher as *const (),       // 0x70 CreateDispatcher
        gi_create_aggregate as *const (),        // 0x78 CreateAggregateDevice
        gi_find_device_by_id as *const (),       // 0x80 FindDeviceFromId
        gi_find_device_unsupported as *const (), // 0x88 FindDeviceFromObject
        gi_find_device_unsupported as *const (), // 0x90 FindDeviceFromPlatformHandle
        gi_find_device_unsupported as *const (), // 0x98 FindDeviceFromPlatformString
        gi_enable_oem_device as *const (),       // 0xA0 EnableOemDeviceSupport
        gi_set_focus_policy as *const (),        // 0xA8 SetFocusPolicy
    ]);

    // ---- IGameInputDevice vtable methods ----

    extern "system" fn dev_get_device_info(this: *const Device) -> *const DeviceDescriptor {
        // SAFETY: `this` points to a static element of `Hub::device_nodes`.
        unsafe { &raw const (*this).descriptor }
    }

    extern "system" fn dev_get_device_status(this: *const Device) -> u32 {
        // SAFETY: `this` points to a static element of `Hub::device_nodes`.
        let dev = unsafe { &*this };
        if dev.owner_hub().registry().channels[dev.slot_id].attached {
            STATUS_CONNECTED
        } else {
            0
        }
    }

    /// `IGameInputDevice::SetRumbleState` (vtable offset `0x50`).
    extern "system" fn dev_set_rumble_state(this: *const Device, params: *const [f32; 4]) {
        // SAFETY: Caller passes one of our static `Device` objects.
        let dev = unsafe { &*this };
        if dev.slot_id >= PADS {
            return;
        }
        let motors = if params.is_null() {
            [0.0_f32; 4]
        } else {
            // SAFETY: Validated non-null `[low, high, left_trigger, right_trigger]`.
            unsafe { params.read() }
        };
        if playstation::enabled() {
            playstation::set_levels(motors[2], motors[3]);
        }
        let submit_start = Instant::now();
        dev.owner_hub()
            .rumble_queue
            .enqueue(dev.slot_id, motors[0], motors[1]);
        stats::record_rumble_submit(submit_start.elapsed());
    }

    extern "system" fn dev_unimplemented<const SLOT_OFF: usize>(_this: *const c_void) -> HRESULT {
        tracing::warn!(
            slot = format_args!("{SLOT_OFF:#x}"),
            "gameinput: unsupported device vtable slot invoked"
        );
        E_NOTIMPL
    }

    pub(super) static DEVICE_VTBL: VTable<21> = VTable([
        com_query_interface as *const (),       // 0x00 QueryInterface
        com_static_ref as *const (),            // 0x08 AddRef
        com_static_ref as *const (),            // 0x10 Release
        dev_get_device_info as *const (),       // 0x18 GetDeviceInfo
        dev_get_device_status as *const (),     // 0x20 GetDeviceStatus
        dev_unimplemented::<0x28> as *const (), // 0x28 GetBatteryState
        dev_unimplemented::<0x30> as *const (), // 0x30 CreateForceFeedbackEffect
        dev_unimplemented::<0x38> as *const (), // 0x38 IsForceFeedbackMotorPoweredOn
        dev_unimplemented::<0x40> as *const (), // 0x40 SetForceFeedbackMotorGain
        dev_unimplemented::<0x48> as *const (), // 0x48 SetHapticMotorState
        dev_set_rumble_state as *const (),      // 0x50 SetRumbleState
        dev_unimplemented::<0x58> as *const (), // 0x58 SetInputSynchronizationState
        dev_unimplemented::<0x60> as *const (), // 0x60 SendInputSynchronizationHint
        dev_unimplemented::<0x68> as *const (), // 0x68 PowerOff
        dev_unimplemented::<0x70> as *const (), // 0x70 CreateRawDeviceReport
        dev_unimplemented::<0x78> as *const (), // 0x78 GetRawDeviceFeature
        dev_unimplemented::<0x80> as *const (), // 0x80 SetRawDeviceFeature
        dev_unimplemented::<0x88> as *const (), // 0x88 SendRawDeviceOutput
        dev_unimplemented::<0x90> as *const (), // 0x90 SendRawDeviceOutputWithResponse
        dev_unimplemented::<0x98> as *const (), // 0x98 ExecuteRawDeviceIoControl
        dev_unimplemented::<0xA0> as *const (), // 0xA0 AcquireExclusiveRawDeviceAccess
    ]);

    // ---- IGameInputReading vtable methods ----

    extern "system" fn rd_add_ref(this: *const Reading) -> u32 {
        reading_ref(this).retain_ref()
    }

    pub(super) extern "system" fn release_reading_raw(this: *const Reading) -> u32 {
        let prev = reading_ref(this).ref_count.fetch_sub(1, Ordering::AcqRel);
        let remaining = prev - 1;
        if remaining == 0 {
            // SAFETY: Final reference released; allocated via `Box::leak` in `ReadingHandle::allocate`.
            drop(unsafe { Box::from_raw(this.cast_mut()) });
        }
        remaining
    }

    extern "system" fn rd_get_input_kind(this: *const Reading) -> u32 {
        reading_ref(this).kind_bits()
    }

    extern "system" fn rd_get_sequence_number(this: *const Reading, kind_mask: u32) -> u64 {
        let entry = reading_ref(this);
        if (entry.kind_bits() & kind_mask) != 0 {
            entry.seq_num
        } else {
            0
        }
    }

    extern "system" fn rd_get_timestamp(this: *const Reading) -> u64 {
        reading_ref(this).stamp_us
    }

    extern "system" fn rd_get_device(this: *const Reading, out_device: *mut *const Device) {
        if !out_device.is_null() {
            // SAFETY: Validated non-null out pointer receives static `Device` pointer.
            unsafe { out_device.write(reading_ref(this).owner_device) };
        }
    }

    extern "system" fn rd_get_key_count(this: *const Reading) -> u32 {
        match &reading_ref(this).payload {
            ReadingPayload::Keyboard(keys) => keys.len() as u32,
            ReadingPayload::Gamepad(_) => 0,
        }
    }

    extern "system" fn rd_get_key_state(
        this: *const Reading,
        capacity: u32,
        out_keys: *mut KeyState,
    ) -> u32 {
        let ReadingPayload::Keyboard(keys) = &reading_ref(this).payload else {
            return 0;
        };
        if out_keys.is_null() || capacity == 0 {
            return 0;
        }
        let to_copy = keys.len().min(capacity as usize);
        // SAFETY: Title allocates at least `capacity` contiguous `KeyState` slots.
        unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out_keys, to_copy) };
        to_copy as u32
    }

    extern "system" fn rd_get_gamepad_state(
        this: *const Reading,
        out_state: *mut PadState,
    ) -> bool {
        if out_state.is_null() {
            return false;
        }
        match &reading_ref(this).payload {
            ReadingPayload::Gamepad(pad) => {
                // SAFETY: Validated non-null `PadState` out pointer.
                unsafe { out_state.write(*pad) };
                true
            }
            ReadingPayload::Keyboard(_) => false,
        }
    }

    extern "system" fn rd_zero_stub(_this: *const c_void) -> usize {
        0
    }

    pub(super) static READING_VTBL: VTable<25> = VTable([
        com_query_interface as *const (),    // 0x00 QueryInterface
        rd_add_ref as *const (),             // 0x08 AddRef
        release_reading_raw as *const (),    // 0x10 Release
        rd_get_input_kind as *const (),      // 0x18 GetInputKind
        rd_get_sequence_number as *const (), // 0x20 GetSequenceNumber
        rd_get_timestamp as *const (),       // 0x28 GetTimestamp
        rd_get_device as *const (),          // 0x30 GetDevice
        rd_zero_stub as *const (),           // 0x38 GetRawReport
        rd_zero_stub as *const (),           // 0x40 GetControllerAxisCount
        rd_zero_stub as *const (),           // 0x48 GetControllerAxisState
        rd_zero_stub as *const (),           // 0x50 GetControllerButtonCount
        rd_zero_stub as *const (),           // 0x58 GetControllerButtonState
        rd_zero_stub as *const (),           // 0x60 GetControllerSwitchCount
        rd_zero_stub as *const (),           // 0x68 GetControllerSwitchState
        rd_get_key_count as *const (),       // 0x70 GetKeyCount
        rd_get_key_state as *const (),       // 0x78 GetKeyState
        rd_zero_stub as *const (),           // 0x80 GetMouseState
        rd_zero_stub as *const (),           // 0x88 GetTouchCount
        rd_zero_stub as *const (),           // 0x90 GetTouchState
        rd_zero_stub as *const (),           // 0x98 GetMotionState
        rd_zero_stub as *const (),           // 0xA0 GetArcadeStickState
        rd_zero_stub as *const (),           // 0xA8 GetFlightStickState
        rd_get_gamepad_state as *const (),   // 0xB0 GetGamepadState
        rd_zero_stub as *const (),           // 0xB8 GetRacingWheelState
        rd_zero_stub as *const (),           // 0xC0 GetUiNavigationState
    ]);
}

pub(crate) fn module() -> HleModule {
    const GAMEINPUT_DLLS: &[&str] = &["gameinput.dll"];
    let ordinal_one = HleExport {
        name: "#1",
        address: GameInputCreate as *const () as usize,
    };
    HleModule {
        name: "gameinput",
        dlls: GAMEINPUT_DLLS,
        exports: vec![ordinal_one],
    }
}

/// Host XInput + native Sony HID gamepad backend and focused-window keyboard scanner.
mod host {
    use std::sync::Once;
    use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::Threading as win_proc;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse as win_kb;
    use windows_sys::Win32::UI::Input::XboxController as win_xi;
    use windows_sys::Win32::UI::WindowsAndMessaging as win_wm;

    use super::{
        A, B, DOWN, HOST_PAD_SEEN, HostPacketTracker, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK,
        MENU, PAD_LEASE, PADS, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK, RumbleSink, Source,
        UP, VIEW, X, Y, now, pad_has_input, playstation, stats,
    };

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
            let mut state = win_xi::XINPUT_STATE::default();
            let probe_start = Instant::now();
            // SAFETY: `state` is a valid mutable XINPUT_STATE out buffer.
            let present = unsafe { win_xi::XInputGetState(slot_idx as u32, &mut state) == 0 };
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
                .name(String::from("pegasus-xinput-probe"))
                .spawn(|| {
                    pegasus_tracy::thread_name("pegasus-gameinput-xinput-probe");
                    loop {
                        std::thread::sleep(VACANT_PROBE_INTERVAL);
                        probe_vacant_xinput_slots();
                    }
                });
        });
    }

    struct XInputButtonPair {
        xi_bit: u16,
        gi_bit: u32,
    }

    const fn map_xi(xi_bit: u16, gi_bit: u32) -> XInputButtonPair {
        XInputButtonPair { xi_bit, gi_bit }
    }

    const XINPUT_BUTTON_TABLE: [XInputButtonPair; 14] = [
        map_xi(win_xi::XINPUT_GAMEPAD_A, A),
        map_xi(win_xi::XINPUT_GAMEPAD_B, B),
        map_xi(win_xi::XINPUT_GAMEPAD_X, X),
        map_xi(win_xi::XINPUT_GAMEPAD_Y, Y),
        map_xi(win_xi::XINPUT_GAMEPAD_DPAD_UP, UP),
        map_xi(win_xi::XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        map_xi(win_xi::XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        map_xi(win_xi::XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        map_xi(win_xi::XINPUT_GAMEPAD_START, MENU),
        map_xi(win_xi::XINPUT_GAMEPAD_BACK, VIEW),
        map_xi(win_xi::XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        map_xi(win_xi::XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        map_xi(win_xi::XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        map_xi(win_xi::XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    #[inline]
    fn normalize_thumbstick(raw: i16) -> f32 {
        (f32::from(raw) / 32767.0).clamp(-1.0, 1.0)
    }

    #[inline]
    fn normalize_trigger_u8(raw: u8) -> f32 {
        f32::from(raw) / 255.0
    }

    /// Translates an `XINPUT_GAMEPAD` sample into raw `PadState` without deadzones.
    pub(super) fn convert(raw: &win_xi::XINPUT_GAMEPAD) -> PadState {
        let mut gi_buttons = 0u32;
        for pair in &XINPUT_BUTTON_TABLE {
            if (raw.wButtons & pair.xi_bit) != 0 {
                gi_buttons |= pair.gi_bit;
            }
        }
        PadState {
            buttons: gi_buttons,
            left_trigger: normalize_trigger_u8(raw.bLeftTrigger),
            right_trigger: normalize_trigger_u8(raw.bRightTrigger),
            left_x: normalize_thumbstick(raw.sThumbLX),
            left_y: normalize_thumbstick(raw.sThumbLY),
            right_x: normalize_thumbstick(raw.sThumbRX),
            right_y: normalize_thumbstick(raw.sThumbRY),
        }
    }

    /// Converts PegasusVI GameInput button bits into an XInput `wButtons` mask.
    pub(super) fn to_xinput_buttons(pad_buttons: u32) -> u16 {
        let mut xi_mask = 0u16;
        for pair in &XINPUT_BUTTON_TABLE {
            if (pad_buttons & pair.gi_bit) != 0 {
                xi_mask |= pair.xi_bit;
            }
        }
        xi_mask
    }

    const NO_SONY_PAD: u64 = u64::MAX;

    /// Active Sony HID connection IDs bound to each pad slot (`NO_SONY_PAD` = none).
    static SONY_SLOT_IDS: [AtomicU64; PADS] = [const { AtomicU64::new(NO_SONY_PAD) }; PADS];

    fn assign_sony_slot(slot_idx: usize, conn_id: u64) {
        let prev = SONY_SLOT_IDS[slot_idx].swap(conn_id, Ordering::Relaxed);
        if prev != conn_id {
            PAD_LEASE.clear_slot(slot_idx);
        }
    }

    #[derive(Default)]
    pub(super) struct XInputHost {
        tracker: HostPacketTracker,
        sony_pads: Vec<(u64, PadState)>,
    }

    impl XInputHost {
        fn refresh_sony_cache(&mut self) {
            if matches!(playstation::mode(), playstation::Mode::Off) {
                self.sony_pads.clear();
            } else {
                playstation::pads_into(&mut self.sony_pads);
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
                let mut xi_state = win_xi::XINPUT_STATE::default();
                let query_start = Instant::now();
                // SAFETY: `xi_state` is a valid mutable XINPUT_STATE buffer.
                let ok = unsafe { win_xi::XInputGetState(slot as u32, &mut xi_state) == 0 };
                stats::record_xinput_poll(query_start.elapsed(), ok);
                if ok {
                    assign_sony_slot(slot, NO_SONY_PAD);
                    let mut edge_bits = u32::from(xi_state.Gamepad.wButtons);
                    if xi_state.Gamepad.bLeftTrigger >= TRIGGER_HALFWAY {
                        edge_bits |= 1 << 16;
                    }
                    if xi_state.Gamepad.bRightTrigger >= TRIGGER_HALFWAY {
                        edge_bits |= 1 << 17;
                    }
                    let converted = convert(&xi_state.Gamepad);
                    self.tracker.record_sample(
                        slot,
                        xi_state.dwPacketNumber,
                        edge_bits,
                        &converted,
                    );
                    return Some(converted);
                }
                XINPUT_SLOTS.detach(slot);
                self.tracker.mark_disconnected(slot);
            }
            // Route native Sony HID controllers into unoccupied XInput slots.
            let vacant_preceding = (0..slot)
                .filter(|&idx| !XINPUT_SLOTS.is_attached(idx))
                .count();
            match self.sony_pads.get(vacant_preceding).copied() {
                Some((conn_id, sony_state)) => {
                    assign_sony_slot(slot, conn_id);
                    PAD_LEASE.record(slot, &sony_state, now());
                    if pad_has_input(&sony_state) {
                        pegasus_game::prompts::hook::set_active_input(true, true);
                        HOST_PAD_SEEN.store(true, Ordering::Relaxed);
                    }
                    Some(sony_state)
                }
                None => {
                    assign_sony_slot(slot, NO_SONY_PAD);
                    None
                }
            }
        }

        fn keys(&mut self) -> Vec<KeyState> {
            poll_focused_keys()
        }

        fn create_rumble_sink(&self) -> RumbleSink {
            Box::new(move |slot_idx, left_motor, right_motor| {
                let conn_id = SONY_SLOT_IDS[slot_idx].load(Ordering::Relaxed);
                if conn_id != NO_SONY_PAD {
                    playstation::rumble(conn_id, left_motor, right_motor);
                    return;
                }
                let speeds = win_xi::XINPUT_VIBRATION {
                    wLeftMotorSpeed: left_motor,
                    wRightMotorSpeed: right_motor,
                };
                let write_start = Instant::now();
                // SAFETY: `speeds` is a valid vibration payload; vacant slots safely return ERROR_DEVICE_NOT_CONNECTED.
                unsafe { win_xi::XInputSetState(slot_idx as u32, &speeds) };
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
        let silent = win_xi::XINPUT_VIBRATION {
            wLeftMotorSpeed: 0,
            wRightMotorSpeed: 0,
        };
        for slot_idx in 0..PADS {
            if (active_mask & (1u8 << slot_idx)) != 0 {
                // SAFETY: Zeroed XINPUT_VIBRATION buffer for valid slot index 0..4.
                let _ = unsafe { win_xi::XInputSetState(slot_idx as u32, &silent) };
            }
        }
    }

    /// Polls held keyboard virtual keys whenever our process owns the foreground window.
    pub(super) fn poll_focused_keys() -> Vec<KeyState> {
        if !foreground_owned_by_us() {
            return Vec::new();
        }
        let mut active_vks = Vec::with_capacity(8);
        for vk in 0x08u8..=0xFEu8 {
            // Skip generic Shift/Ctrl/Alt aliases (0x10..=0x12); report distinct L/R modifiers.
            if (0x10..=0x12).contains(&vk) {
                continue;
            }
            // SAFETY: Win32 async key state query for valid VK code.
            let state = unsafe { win_kb::GetAsyncKeyState(i32::from(vk)) };
            if state < 0 {
                active_vks.push(vk);
            }
        }
        encode_key_states(&active_vks)
    }

    fn encode_key_states(vks: &[u8]) -> Vec<KeyState> {
        vks.iter()
            .map(|&vk| {
                // SAFETY: Pure Win32 VK-to-extended-scancode mapping.
                let scan_code =
                    unsafe { win_kb::MapVirtualKeyW(u32::from(vk), win_kb::MAPVK_VK_TO_VSC_EX) };
                KeyState {
                    scan_code,
                    code_point: 0,
                    virtual_key: vk,
                    dead_key: false,
                }
            })
            .collect()
    }

    fn foreground_owned_by_us() -> bool {
        let mut owner_pid = 0u32;
        // SAFETY: Querying current foreground HWND and process ID has no memory preconditions.
        unsafe {
            let fg_hwnd = win_wm::GetForegroundWindow();
            win_wm::GetWindowThreadProcessId(fg_hwnd, &mut owner_pid);
            owner_pid != 0 && owner_pid == win_proc::GetCurrentProcessId()
        }
    }

    #[cfg(test)]
    mod host_unit_tests {
        use super::{XInputSlotMask, encode_key_states};

        #[test]
        fn encode_key_states_retains_vk_sequence_and_zero_chars() {
            let encoded = encode_key_states(b"ABZ");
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
}

/// Opt-in shared-memory IPC bridge (`PEGASUS_TRAINER=1`, off by default) for
/// in-process mod menus and trainers.
/// Maps a 4 KiB read/write control block at `0x5A52_4F58_0000`. Each poll
/// publishes combined host gamepad buttons; while an external menu is active
/// and increments its liveness counter at least once per second, navigation
/// buttons (D-pad, A, B, LB, RB) are masked out from the title.
mod trainer_bridge {
    use super::{A as BTN_A, B as BTN_B, DOWN, LEFT, LEFT_SHOULDER, RIGHT, RIGHT_SHOULDER, UP};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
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
        UP | DOWN | LEFT | RIGHT | BTN_A | BTN_B | LEFT_SHOULDER | RIGHT_SHOULDER;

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

    static PAGE_PTR: AtomicUsize = AtomicUsize::new(0);
    static PAGE_INIT: Mutex<bool> = Mutex::new(false);
    static CAPTURING: AtomicBool = AtomicBool::new(false);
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

    #[cfg(unix)]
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
            return 0u32;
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

    static MOD_REGISTERED: AtomicBool = AtomicBool::new(false);
    static EXPLICIT_CAPTURE: AtomicBool = AtomicBool::new(false);
    static CURSOR_HAND: AtomicBool = AtomicBool::new(false);

    static PAD_BUTTONS: AtomicU32 = AtomicU32::new(0);
    static KEY_STATE: Mutex<(u32, [u8; 32])> = Mutex::new((0, [0u8; 32]));
    static MOUSE_X: AtomicI32 = AtomicI32::new(-1);
    static MOUSE_Y: AtomicI32 = AtomicI32::new(-1);
    static CLIENT_W: AtomicU32 = AtomicU32::new(0);
    static CLIENT_H: AtomicU32 = AtomicU32::new(0);
    static BRIDGE_MOUSE_BTNS: AtomicU32 = AtomicU32::new(0);
    static MOUSE_LCLICK_SEQ: AtomicU32 = AtomicU32::new(0);
    static MOUSE_RCLICK_SEQ: AtomicU32 = AtomicU32::new(0);
    static MOUSE_WHEEL_ACCUM: AtomicI32 = AtomicI32::new(0);
    static CLOSE_HOLD: Mutex<Option<crate::settings::CloseHold>> = Mutex::new(None);

    /// Marks that a host-aware native mod initialized and may poll input snapshots.
    pub fn register_mod() {
        MOD_REGISTERED.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn is_registered() -> bool {
        MOD_REGISTERED.load(Ordering::Relaxed)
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
        if active {
            *CLOSE_HOLD.lock().unwrap_or_else(|p| p.into_inner()) = None;
        } else {
            CURSOR_HAND.store(false, Ordering::Relaxed);
            if prev {
                if crate::settings::is_open() {
                    *CLOSE_HOLD.lock().unwrap_or_else(|p| p.into_inner()) = None;
                } else {
                    let pad_mask = PAD_BUTTONS.load(Ordering::Acquire);
                    let (key_count, keys) = *KEY_STATE.lock().unwrap_or_else(|p| p.into_inner());
                    let down_vks = &keys[..(key_count as usize).min(keys.len())];
                    let hold = (pad_mask != 0 || !down_vks.is_empty()).then(|| {
                        crate::settings::CloseHold::start(
                            0,
                            pad_mask,
                            down_vks,
                            std::time::Instant::now(),
                        )
                    });
                    *CLOSE_HOLD.lock().unwrap_or_else(|p| p.into_inner()) = hold;
                }
            }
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

    /// Pure post-close suppression evaluator preventing close keys (`Esc`, `Pad B`, `F5`)
    /// from leaking into title gameplay after a mod menu closes.
    pub(super) fn step_close_hold(
        guard: &mut Option<crate::settings::CloseHold>,
        pad_buttons: u32,
        down_vks: &[u8],
        settings_active: bool,
        now: std::time::Instant,
    ) -> bool {
        if settings_active {
            *guard = None;
            return false;
        }
        let Some(hold) = guard.as_ref() else {
            return false;
        };
        if hold.active(0, pad_buttons, down_vks, now) {
            true
        } else {
            *guard = None;
            false
        }
    }

    /// Returns `true` while a mod menu actively captures input or its close-time keys/buttons
    /// have not yet been released.
    pub(super) fn is_title_input_suppressed(
        pad_buttons: u32,
        keys: &[KeyState],
        settings_active: bool,
    ) -> bool {
        if is_input_captured() {
            return true;
        }
        let mut hold = CLOSE_HOLD.lock().unwrap_or_else(|p| p.into_inner());
        if hold.is_none() {
            return false;
        }
        let mut vks = [0u8; 32];
        let mut count = 0usize;
        for k in keys {
            if count < vks.len() {
                vks[count] = k.virtual_key;
                count += 1;
            }
        }
        step_close_hold(
            &mut hold,
            pad_buttons,
            &vks[..count],
            settings_active,
            std::time::Instant::now(),
        )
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
        let mut count = 0usize;
        for k in keys {
            if count < buf.len() && !buf[..count].contains(&k.virtual_key) {
                buf[count] = k.virtual_key;
                count += 1;
            }
        }
        if let Ok(mut guard) = KEY_STATE.try_lock() {
            *guard = (count as u32, buf);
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
            let prev = BRIDGE_MOUSE_BTNS.fetch_or(button_bit, Ordering::AcqRel);
            if prev & button_bit == 0 {
                if button_bit == 1 {
                    MOUSE_LCLICK_SEQ.fetch_add(1, Ordering::Relaxed);
                } else if button_bit == 2 {
                    MOUSE_RCLICK_SEQ.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            BRIDGE_MOUSE_BTNS.fetch_and(!button_bit, Ordering::AcqRel);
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
            mouse_buttons: BRIDGE_MOUSE_BTNS.load(Ordering::Acquire),
            mouse_lclick_seq: MOUSE_LCLICK_SEQ.load(Ordering::Relaxed),
            mouse_rclick_seq: MOUSE_RCLICK_SEQ.load(Ordering::Relaxed),
            mouse_wheel_accum: MOUSE_WHEEL_ACCUM.load(Ordering::Relaxed),
            flags,
        }
    }
}

// Unit tests covering GameInput COM ABI, hotkeys, ring history, and bridges.
#[cfg(test)]
mod gameinput_unit_tests {
    use super::auto_a_active_at;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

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
                .all(|bind| bind.vk != super::SETTINGS_HOTKEY_VK
                    && bind.vk != super::PERF_HUD_HOTKEY_VK),
            "F1/F2 hotkeys must not conflict with fallback keyboard binds"
        );

        perf::set_shown(false);
        perf::set_style(OverlayStyle::Extended);
        let _ = super::filter_perf_hotkey(Vec::new());

        // Shift+F2 shows HUD if hidden and cycles Extended -> Mini -> Simple -> Medium -> Extended.
        let out =
            super::filter_perf_hotkey(vec![key(0xA0), key(super::PERF_HUD_HOTKEY_VK), key(b'W')]);
        assert!(
            out.iter()
                .all(|k| k.virtual_key != super::PERF_HUD_HOTKEY_VK)
        );
        assert!(out.iter().any(|k| k.virtual_key == b'W'));
        assert!(perf::is_shown());
        assert_eq!(perf::style(), OverlayStyle::Mini);

        // Release and Shift+F2 again -> Simple -> Medium -> Extended.
        let _ = super::filter_perf_hotkey(Vec::new());
        let _ = super::filter_perf_hotkey(vec![key(0x10), key(super::PERF_HUD_HOTKEY_VK)]);
        assert_eq!(perf::style(), OverlayStyle::Simple);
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
        let called = std::sync::Arc::new(AtomicBool::new(false));
        let called_clone = std::sync::Arc::clone(&called);
        let mut empty_sink: super::RumbleSink = Box::new(move |_, _, _| {
            called_clone.store(true, Ordering::Relaxed);
        });
        mailbox.flush_into(&mut empty_sink);
        drop(empty_sink);
        assert!(!called.load(Ordering::Relaxed));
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
    fn slot_activity_lease_hands_kbm_back_after_idle_or_disconnect() {
        use super::mouse::ControlsMode;
        let lease = super::SlotActivityLease::empty();
        let active_a = super::PadState {
            buttons: super::A,
            ..Default::default()
        };
        let slight_drift = super::PadState {
            left_x: 0.1,
            ..Default::default()
        };
        lease.record(0, &slight_drift, 10);
        assert!(lease.allows_kbm(ControlsMode::Auto, false, 10));

        lease.record(0, &active_a, 100);
        assert!(!lease.allows_kbm(ControlsMode::Auto, true, 101));
        assert!(lease.allows_kbm(ControlsMode::Mnk, true, 101));

        // Sustained hold extends slot lease; unplugging slot 0 keeps slot 1 active.
        lease.record(0, &active_a, 290_100);
        lease.record(1, &active_a, 300_000);
        lease.clear_slot(0);
        assert!(!lease.allows_kbm(ControlsMode::Auto, true, 599_999));
        assert!(lease.allows_kbm(ControlsMode::Auto, true, 600_000));

        lease.record(1, &active_a, 610_000);
        lease.clear_slot(1);
        assert!(lease.allows_kbm(ControlsMode::Auto, true, 610_001));
        assert!(!lease.allows_kbm(ControlsMode::Pad, true, 610_001));
    }

    #[test]
    fn reading_ring_retains_250hz_one_second_history_and_evicts_fifo() {
        assert_eq!(super::POLL_CADENCE, Duration::from_millis(4));
        assert_eq!(super::READING_RING_CAP, 256);
        assert!(
            super::READING_RING_CAP * super::POLL_CADENCE.as_millis() as usize >= 1_000,
            "250 Hz ring must retain at least 1.0 s of predecessor history"
        );

        let devices: [super::Device; super::DEVICES] =
            std::array::from_fn(super::Device::build_unlinked);
        let mut reg = super::InputRegistry::new();
        let mut notices = Vec::new();
        let total_updates = super::READING_RING_CAP + 40;
        for step in 0..total_updates {
            let pad = super::PadState {
                left_x: (step as f32) / (total_updates as f32),
                ..Default::default()
            };
            reg.commit_channel(
                &devices,
                0,
                Some(super::ReadingPayload::Gamepad(pad)),
                (step as u64) * 4_000,
                &mut notices,
            );
        }

        // Unchanged consecutive poll must not advance sequence or evict history.
        let last_pad = super::PadState {
            left_x: ((total_updates - 1) as f32) / (total_updates as f32),
            ..Default::default()
        };
        reg.commit_channel(
            &devices,
            0,
            Some(super::ReadingPayload::Gamepad(last_pad)),
            (total_updates as u64) * 4_000,
            &mut notices,
        );

        let chan = &reg.channels[0];
        assert_eq!(chan.head_seq, total_updates as u64);
        assert_eq!(chan.ring.len(), super::READING_RING_CAP);
        assert_eq!(
            chan.ring.front().map(|r| r.seq_num),
            Some((total_updates - super::READING_RING_CAP + 1) as u64)
        );
        assert_eq!(
            chan.ring.back().map(|r| r.seq_num),
            Some(total_updates as u64)
        );
    }

    #[test]
    fn com_device_descriptor_and_xinput_conversion_preserve_abi_contract() {
        use windows_sys::Win32::UI::Input::XboxController::{
            XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_START,
        };

        assert_eq!(
            std::mem::offset_of!(super::DeviceDescriptor, device_id),
            0x20
        );
        let dev = super::Device::build_unlinked(2);
        assert_eq!(&dev.descriptor.device_id[..4], b"pgvi");
        assert_eq!(dev.descriptor.device_id[31], 3);
        assert_eq!(dev.descriptor.supported_kinds, super::GAMEPAD_KIND);

        let kb = super::Device::build_unlinked(super::KEYBOARD);
        assert_eq!(kb.descriptor.supported_kinds, super::KEYBOARD_KIND);
        assert_eq!(kb.descriptor.rumble_motor_mask, 0);

        let xi = XINPUT_GAMEPAD {
            wButtons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START,
            bLeftTrigger: 255,
            bRightTrigger: 0,
            sThumbLX: 32767,
            sThumbLY: -32768,
            sThumbRX: 0,
            sThumbRY: 0,
        };
        let converted = super::host::convert(&xi);
        assert_eq!(converted.buttons, super::A | super::MENU);
        assert_eq!(converted.left_trigger, 1.0);
        assert_eq!(converted.left_x, 1.0);
        assert_eq!(converted.left_y, -1.0);
        assert_eq!(
            super::host::to_xinput_buttons(converted.buttons),
            XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START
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

        let page = TrainerIpcPage::zeroed();
        let dog = Watchdog::new();
        let epoch = Instant::now();

        // Menu closed: buttons are published, nothing suppressed.
        let held = dog.poll_page(&page, super::A | super::X, epoch);
        assert_eq!(held, 0);
        assert_eq!(
            page.host_buttons.load(Ordering::Acquire),
            super::A | super::X
        );

        // Menu opens: navigation buttons are held back from the title.
        page.capture_active.store(1, Ordering::Release);
        let held_open = dog.poll_page(&page, super::UP | super::B, epoch);
        assert_eq!(held_open, NAV_SUPPRESS_MASK);
        assert_eq!(
            page.host_buttons.load(Ordering::Acquire),
            super::UP | super::B
        );
    }

    #[test]
    fn trainer_bridge_releases_after_watchdog_timeout_and_recovers_on_tick() {
        use super::trainer_bridge::{NAV_SUPPRESS_MASK, TrainerIpcPage, Watchdog};

        let page = TrainerIpcPage::zeroed();
        let dog = Watchdog::new();
        let epoch = Instant::now();

        page.capture_active.store(1, Ordering::Release);
        page.liveness_counter.store(u32::MAX, Ordering::Release);

        assert_eq!(dog.poll_page(&page, super::A, epoch), NAV_SUPPRESS_MASK);
        assert_eq!(
            dog.poll_page(&page, super::A, epoch + Duration::from_millis(950)),
            NAV_SUPPRESS_MASK
        );

        // Stale heartbeat beyond 1s drops suppression so controller never locks out.
        assert_eq!(
            dog.poll_page(&page, super::A, epoch + Duration::from_millis(1050)),
            0
        );

        // Heartbeat wrap-around (u32::MAX -> 0) immediately restores suppression.
        page.liveness_counter.store(0, Ordering::Release);
        assert_eq!(
            dog.poll_page(&page, super::A, epoch + Duration::from_millis(1100)),
            NAV_SUPPRESS_MASK
        );
    }

    #[test]
    fn trainer_bridge_resets_watchdog_across_close_and_reopen() {
        use super::trainer_bridge::{NAV_SUPPRESS_MASK, TrainerIpcPage, Watchdog};

        let page = TrainerIpcPage::zeroed();
        let dog = Watchdog::new();
        let epoch = Instant::now();

        page.capture_active.store(1, Ordering::Release);
        page.liveness_counter.store(7, Ordering::Release);
        assert_eq!(dog.poll_page(&page, super::DOWN, epoch), NAV_SUPPRESS_MASK);

        // Menu closes.
        page.capture_active.store(0, Ordering::Release);
        assert_eq!(
            dog.poll_page(&page, super::DOWN, epoch + Duration::from_secs(2)),
            0
        );

        // Menu reopens 5 seconds later with the same counter value: must engage cleanly.
        page.capture_active.store(1, Ordering::Release);
        assert_eq!(
            dog.poll_page(&page, super::DOWN, epoch + Duration::from_secs(5)),
            NAV_SUPPRESS_MASK
        );
    }

    #[test]
    fn f10_snapshot_hotkey_edge_triggers_swallows_and_yields_to_rebind_capture() {
        let state = AtomicBool::new(false);
        let key = |vk: u8| super::KeyState {
            scan_code: 0,
            code_point: 0,
            virtual_key: vk,
            dead_key: false,
        };

        // Rising edge triggers once and swallows VK_F10 while preserving other keys.
        let mut triggers = 0u32;
        let mut marked = 0u32;
        let out = super::filter_snapshot_hotkey_with(
            vec![key(b'W'), key(super::DIAG_SNAPSHOT_HOTKEY_VK)],
            &state,
            false,
            |shift| {
                triggers += 1;
                if shift {
                    marked += 1;
                }
            },
        );
        assert_eq!(triggers, 1);
        assert_eq!(marked, 0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].virtual_key, b'W');

        // Sustained hold must not re-trigger, still swallowed.
        let out = super::filter_snapshot_hotkey_with(
            vec![key(super::DIAG_SNAPSHOT_HOTKEY_VK)],
            &state,
            false,
            |_| triggers += 1,
        );
        assert_eq!(triggers, 1);
        assert!(out.is_empty());

        // Release resets latch; Shift+F10 triggers with shift=true (MARK ANOMALY) while keeping Shift for title.
        let _ = super::filter_snapshot_hotkey_with(vec![], &state, false, |_| triggers += 1);
        let out = super::filter_snapshot_hotkey_with(
            vec![key(0xA0), key(super::DIAG_SNAPSHOT_HOTKEY_VK)],
            &state,
            false,
            |shift| {
                triggers += 1;
                if shift {
                    marked += 1;
                }
            },
        );
        assert_eq!(triggers, 2);
        assert_eq!(marked, 1);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].virtual_key, 0xA0);

        // During F1 -> Controls rebind capture, VK_F10 passes through untouched without triggering.
        let out = super::filter_snapshot_hotkey_with(
            vec![key(super::DIAG_SNAPSHOT_HOTKEY_VK)],
            &state,
            true,
            |_| triggers += 1,
        );
        assert_eq!(triggers, 2);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].virtual_key, super::DIAG_SNAPSHOT_HOTKEY_VK);
    }

    #[test]
    fn f1_relaunch_hotkey_is_f3_and_never_collides_with_f5_trainer_or_other_hotkeys() {
        const VK_F5_TRAINER: u8 = 0x74;
        const VK_F6_MOUSE_CAPTURE: u8 = 0x75;
        const VK_F7_DIAG_CAPTURE: u8 = 0x76;
        const VK_F8_AUTOCENTER_PASSREC: u8 = 0x77;
        const VK_F9_FORCE_ON_FOOT: u8 = 0x78;

        assert_eq!(super::SETTINGS_RESTART_HOTKEY_VK, 0x72, "VK_F3");
        assert_eq!(
            super::vk_to_menu_action(super::SETTINGS_RESTART_HOTKEY_VK),
            crate::settings::RESTART
        );
        assert_eq!(
            super::vk_to_menu_action(VK_F5_TRAINER),
            0,
            "VK_F5 must remain 100% dedicated to the F5 Trainer with zero F1 relaunch collision"
        );
        assert_eq!(
            super::vk_to_menu_action(VK_F6_MOUSE_CAPTURE),
            0,
            "VK_F6 is used by mouse capture toggle and must not collide with F1 relaunch"
        );

        let all_hotkeys = [
            super::SETTINGS_HOTKEY_VK,
            super::PERF_HUD_HOTKEY_VK,
            super::SETTINGS_RESTART_HOTKEY_VK,
            VK_F5_TRAINER,
            VK_F6_MOUSE_CAPTURE,
            VK_F7_DIAG_CAPTURE,
            VK_F8_AUTOCENTER_PASSREC,
            VK_F9_FORCE_ON_FOOT,
            super::DIAG_SNAPSHOT_HOTKEY_VK,
        ];
        for (i, &a) in all_hotkeys.iter().enumerate() {
            for &b in &all_hotkeys[i + 1..] {
                assert_ne!(a, b, "duplicate function-key binding {a:#x}");
            }
        }
    }

    #[test]
    fn mod_bridge_close_hold_prevents_esc_and_pad_b_leakage_and_yields_to_f1() {
        use super::mod_bridge::{ModInputSnapshot, step_close_hold};

        assert_eq!(std::mem::size_of::<ModInputSnapshot>(), 76);
        assert_eq!(std::mem::offset_of!(ModInputSnapshot, flags), 72);

        let t0 = Instant::now();
        let mut hold = Some(crate::settings::CloseHold::start(0, super::B, &[0x1B], t0));

        // While Esc or Pad B stays held after F5 closes, title gameplay input remains suppressed.
        assert!(step_close_hold(
            &mut hold,
            0,
            &[0x1B],
            false,
            t0 + Duration::from_millis(40),
        ));
        assert!(step_close_hold(
            &mut hold,
            super::B,
            &[],
            false,
            t0 + Duration::from_millis(80),
        ));

        // Once both release, unrelated keys/buttons pass straight to the title immediately.
        assert!(!step_close_hold(
            &mut hold,
            super::A,
            b"W",
            false,
            t0 + Duration::from_millis(120),
        ));
        assert!(hold.is_none());

        // Opening F1 immediately clears any mod close-hold so F1 owns input cleanly.
        let mut hold_f1 = Some(crate::settings::CloseHold::start(0, super::B, &[0x1B], t0));
        assert!(!step_close_hold(
            &mut hold_f1,
            super::B,
            &[0x1B],
            true,
            t0 + Duration::from_millis(10),
        ));
        assert!(hold_f1.is_none());

        // Stuck key expires at SWALLOW_MAX.
        let mut jammed = Some(crate::settings::CloseHold::start(0, 0, &[0x1B], t0));
        assert!(!step_close_hold(
            &mut jammed,
            0,
            &[0x1B],
            false,
            t0 + crate::settings::SWALLOW_MAX,
        ));
        assert!(jammed.is_none());
    }

    #[test]
    fn f1_controller_chords_remain_recognized_alongside_trainer_nav_mask() {
        use super::trainer_bridge::NAV_SUPPRESS_MASK;

        let chord_pad = super::PadState {
            buttons: super::LEFT_SHOULDER | super::RIGHT_SHOULDER | super::VIEW,
            ..Default::default()
        };
        // Unmasked pad (evaluated before trainer nav masking in poll_cycle) triggers F1 TOGGLE.
        let unmasked = super::extract_menu_poll(&[Some(chord_pad), None, None, None], &[]);
        assert_ne!(unmasked.menu_mask & crate::settings::TOGGLE, 0);

        // Demonstrate why unmasked evaluation matters: NAV_SUPPRESS_MASK strips LB/RB.
        let masked_pad = super::PadState {
            buttons: chord_pad.buttons & !NAV_SUPPRESS_MASK,
            ..Default::default()
        };
        let masked = super::extract_menu_poll(&[Some(masked_pad), None, None, None], &[]);
        assert_eq!(masked.menu_mask & crate::settings::TOGGLE, 0);
    }
}
