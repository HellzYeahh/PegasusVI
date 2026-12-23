//! Native HID backend for Sony PlayStation controllers (DualShock 4 and DualSense / Edge).
//!
//! Reads USB and Bluetooth HID reports directly on Windows so PlayStation pads work
//! without external XInput remappers, while preserving automatic XInput priority when
//! a remapper is active (`PEGASUS_DUALSENSE=auto|0|1`).
//!
//! When a DualSense or DualShock 4 is attached (unless `PEGASUS_DS_TRIGGERS=0`),
//! this module forwards title adaptive-trigger payloads, dynamic lightbar RGB commands,
//! R2 vehicle-notch behavior, PS5 rumble curves, and capacitive touchpad map/swipe
//! actions.

use std::sync::LazyLock;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use super as gi;

// === Sony USB / Bluetooth hardware identifiers ===

const SONY_VID: u16 = 0x054C;
const PID_DS4_REV1: u16 = 0x05C4;
const PID_DS4_REV2: u16 = 0x09CC;
const PID_DS4_WIRELESS_ADAPTER: u16 = 0x0BA0;
const PID_DUALSENSE: u16 = 0x0CE6;
const PID_DUALSENSE_EDGE: u16 = 0x0DF2;

/// Supported Sony PlayStation controller families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sony {
    /// PS4 DualShock 4 (rev1, rev2, and official USB wireless adapter).
    DualShock4,
    /// PS5 DualSense and DualSense Edge controllers.
    DualSense,
}

impl Sony {
    /// Classifies a HID `(vendor_id, product_id)` pair into a supported Sony family.
    pub(crate) const fn identify(vendor_id: u16, product_id: u16) -> Option<Self> {
        if vendor_id != SONY_VID {
            return None;
        }
        match product_id {
            PID_DS4_REV1 | PID_DS4_REV2 | PID_DS4_WIRELESS_ADAPTER => Some(Self::DualShock4),
            PID_DUALSENSE | PID_DUALSENSE_EDGE => Some(Self::DualSense),
            _ => None,
        }
    }

    #[cfg(windows)]
    const fn calibration_report_id(self) -> u8 {
        match self {
            Self::DualShock4 => 0x02,
            Self::DualSense => 0x05,
        }
    }

    #[cfg(windows)]
    const fn bt_address_report_id(self) -> u8 {
        match self {
            Self::DualShock4 => 0x12,
            Self::DualSense => 0x09,
        }
    }

    #[cfg(windows)]
    const fn label(self) -> &'static str {
        match self {
            Self::DualShock4 => "DualShock 4",
            Self::DualSense => "DualSense",
        }
    }
}

/// Physical transport over which a Sony HID collection is connected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BusKind {
    Usb,
    Bluetooth,
}

/// Extracts a supported Sony device family from a Windows HID device interface path.
///
/// Recognizes both USB (`vid_054c&pid_0ce6`) and Bluetooth (`vid&0002054c_pid&0ce6`)
/// path formats case-insensitively.
pub(crate) fn identify_hid_path(raw_path: &str) -> Option<Sony> {
    let lower = raw_path.to_ascii_lowercase();
    let parse_u16_after = |tag: &str| -> Option<u16> {
        let idx = lower.find(tag)? + tag.len();
        let hex_digits = lower.get(idx..idx + 4)?;
        u16::from_str_radix(hex_digits, 16).ok()
    };
    let vid = parse_u16_after("vid_").or_else(|| parse_u16_after("vid&0002"))?;
    let pid = parse_u16_after("pid_").or_else(|| parse_u16_after("pid&"))?;
    Sony::identify(vid, pid)
}

// === Adaptive trigger wire payloads & presets ===

/// Raw 11-byte DualSense adaptive-trigger descriptor (`[mode, p0..p9]`).
type TriggerBytes = [u8; 11];

const ZERO_TRIGGER: TriggerBytes = [0u8; 11];
const ACTUATOR_MODE_RELEASE: u8 = 0x05;
const ACTUATOR_MODE_FEEDBACK: u8 = 0x21;
const ACTUATOR_MODE_VIBRATE: u8 = 0x26;

/// Paired adaptive-trigger descriptors for L2 and R2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TriggerPair {
    l2_bytes: TriggerBytes,
    r2_bytes: TriggerBytes,
}

impl TriggerPair {
    const fn from_sides(l2_bytes: TriggerBytes, r2_bytes: TriggerBytes) -> Self {
        Self { l2_bytes, r2_bytes }
    }

    const fn empty() -> Self {
        Self::from_sides(ZERO_TRIGGER, ZERO_TRIGGER)
    }

    const fn release_both() -> Self {
        Self::from_sides(release_trigger(), release_trigger())
    }
}

/// Explicit DualSense actuator release command (mode `0x05`).
const fn release_trigger() -> TriggerBytes {
    [ACTUATOR_MODE_RELEASE, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

/// Encodes a 10-zone resistance/vibration profile (`0` = disabled, `1..=8` = force)
/// into DualSense's 11-byte multi-position actuator format.
fn pack_ten_zone_profile(mode: u8, zone_levels: [u8; 10], freq_hz: u8) -> TriggerBytes {
    let mut active_mask: u16 = 0;
    let mut force_bits: u32 = 0;

    for (idx, &level) in zone_levels.iter().enumerate() {
        if level == 0 {
            continue;
        }
        active_mask |= 1u16 << idx;
        let quantized = u32::from(level.min(8) - 1);
        force_bits |= quantized << (idx * 3);
    }

    if active_mask == 0 {
        return release_trigger();
    }

    let mut packet = ZERO_TRIGGER;
    packet[0] = mode;
    let mask_bytes = active_mask.to_le_bytes();
    packet[1] = mask_bytes[0];
    packet[2] = mask_bytes[1] & 0x03;
    packet[3..7].copy_from_slice(&force_bits.to_le_bytes());
    packet[9] = freq_hz;
    packet
}

/// Packs a uniform resistance or vibration across all 10 trigger zones (`strength` in `0..=7`).
fn pack_uniform_zones(mode: u8, strength: u8, freq_hz: u8) -> TriggerBytes {
    let clamped = u32::from(strength.min(7));
    let mut packed_forces: u32 = 0;
    let mut zone = 0u32;
    while zone < 10 {
        packed_forces |= clamped << (zone * 3);
        zone += 1;
    }

    let mut packet = ZERO_TRIGGER;
    packet[0] = mode;
    packet[1] = 0xFF;
    packet[2] = 0x03;
    packet[3..7].copy_from_slice(&packed_forces.to_le_bytes());
    packet[9] = freq_hz;
    packet
}

/// Title-derived PlayStation adaptive trigger curves and lightbar palette entries.
mod presets {
    use super::{ACTUATOR_MODE_FEEDBACK, TriggerBytes, pack_ten_zone_profile};

    pub const RIFLE_CURVE: [u8; 10] = [1, 1, 1, 1, 1, 1, 1, 2, 2, 1];
    pub const HEAVY_BRAKE_CURVE: [u8; 10] = [0, 0, 0, 2, 3, 5, 5, 3, 2, 2];

    pub const RGB_MAGENTA: [u8; 3] = [0xF3, 0x30, 0xD9];
    pub const RGB_RED: [u8; 3] = [0xFF, 0x00, 0x00];
    pub const RGB_AMBER: [u8; 3] = [0x94, 0x4F, 0x00];
    pub const RGB_WHITE: [u8; 3] = [0xFF, 0xFF, 0xFF];
    pub const RGB_DEFAULT_BLUE: [u8; 3] = [0x00, 0x00, 0x40];

    pub fn feedback_curve(levels: [u8; 10]) -> TriggerBytes {
        pack_ten_zone_profile(ACTUATOR_MODE_FEEDBACK, levels, 0)
    }
}

// === Environment configuration & policies ===

/// Controls coexistence between native PlayStation HID polling and XInput pads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Native PlayStation HID backend disabled.
    Off,
    /// Active only while no XInput controller is present.
    Auto,
    /// Active alongside XInput controllers.
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TriggerSetting {
    Disabled,
    OnAttach,
    AlwaysOn,
    DiagnosticWall,
    PresetPreview,
}

const FALSE_TOKENS: &[&str] = &["0", "off", "false", "no"];
const TRUE_TOKENS: &[&str] = &["1", "on", "true", "yes"];

fn token_means_false(tok: &str) -> bool {
    FALSE_TOKENS.iter().any(|&w| tok.eq_ignore_ascii_case(w))
}

fn token_means_true(tok: &str) -> bool {
    TRUE_TOKENS.iter().any(|&w| tok.eq_ignore_ascii_case(w))
}

fn decode_hid_mode(raw: Option<&str>) -> Mode {
    let Some(token) = raw.map(str::trim) else {
        return Mode::Auto;
    };
    if token_means_false(token) {
        Mode::Off
    } else if token == "1" {
        Mode::Both
    } else {
        Mode::Auto
    }
}

fn decode_trigger_setting(raw: Option<&str>) -> TriggerSetting {
    let Some(token) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return TriggerSetting::OnAttach;
    };
    if token_means_false(token) {
        return TriggerSetting::Disabled;
    }
    if token_means_true(token) {
        return TriggerSetting::AlwaysOn;
    }
    match token {
        "2" => TriggerSetting::DiagnosticWall,
        "3" => TriggerSetting::PresetPreview,
        _ => TriggerSetting::OnAttach,
    }
}

fn decode_bool_option(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(token_means_true)
}

fn decode_wall_rumble_flag(raw: Option<&str>) -> bool {
    raw.map(str::trim)
        .is_some_and(|tok| tok.eq_ignore_ascii_case("wall"))
}

fn decode_rgb_override(raw: &str) -> Option<[u8; 3]> {
    let token = raw.trim();
    match token.to_ascii_lowercase().as_str() {
        "off" => return Some([0, 0, 0]),
        "red" => return Some(presets::RGB_RED),
        "amber" | "orange" => return Some(presets::RGB_AMBER),
        "magenta" | "pink" => return Some(presets::RGB_MAGENTA),
        "white" => return Some(presets::RGB_WHITE),
        _ => {}
    }
    let hex_body = token.strip_prefix('#').unwrap_or(token);
    if hex_body.len() != 6 || !hex_body.is_ascii() {
        return None;
    }
    let packed_rgb = u32::from_str_radix(hex_body, 16).ok()?;
    Some([
        ((packed_rgb >> 16) & 0xFF) as u8,
        ((packed_rgb >> 8) & 0xFF) as u8,
        (packed_rgb & 0xFF) as u8,
    ])
}

/// Parses an environment variable as a boolean flag (`1`, `on`, `true`, `yes`).
pub(crate) fn env_flag(var_name: &str) -> bool {
    decode_bool_option(pegasus_core::env::var(var_name).ok().as_deref())
}

fn trigger_setting() -> TriggerSetting {
    static SETTING: LazyLock<TriggerSetting> = LazyLock::new(|| {
        decode_trigger_setting(
            pegasus_core::env::var("PEGASUS_DS_TRIGGERS")
                .ok()
                .as_deref(),
        )
    });
    *SETTING
}

fn use_wall_rumble() -> bool {
    static WALL: LazyLock<bool> = LazyLock::new(|| {
        decode_wall_rumble_flag(
            pegasus_core::env::var("PEGASUS_DS_TRIGGER_RUMBLE")
                .ok()
                .as_deref(),
        )
    });
    *WALL
}

fn env_lightbar_rgb() -> Option<[u8; 3]> {
    static OVERRIDE: LazyLock<Option<[u8; 3]>> = LazyLock::new(|| {
        let raw = pegasus_core::env::var("PEGASUS_DS_LIGHTBAR").ok()?;
        decode_rgb_override(&raw)
    });
    *OVERRIDE
}

/// Configured PlayStation HID polling mode from `PEGASUS_DUALSENSE`.
#[cfg(windows)]
pub(crate) fn mode() -> Mode {
    static HID_MODE: LazyLock<Mode> = LazyLock::new(|| {
        decode_hid_mode(pegasus_core::env::var("PEGASUS_DUALSENSE").ok().as_deref())
    });
    *HID_MODE
}

#[cfg(windows)]
fn hid_backend_allowed() -> bool {
    mode() != Mode::Off
}

#[cfg(not(windows))]
const fn hid_backend_allowed() -> bool {
    false
}

/// Returns `true` when capacitive touchpad map navigation hooks should stay armed.
#[inline]
pub(crate) fn touchpad_drives_map() -> bool {
    hid_backend_allowed() && gi::touchpad::active_policy().allows_map_nav()
}

// === Shared lifecycle & effect snapshot state ===

struct ControllerGate {
    attached: AtomicBool,
    exiting: AtomicBool,
}

impl ControllerGate {
    const fn new() -> Self {
        Self {
            attached: AtomicBool::new(false),
            exiting: AtomicBool::new(false),
        }
    }

    fn attached(&self) -> bool {
        self.attached.load(Ordering::Acquire)
    }

    fn set_attached(&self, value: bool) {
        self.attached.store(value, Ordering::Release);
    }

    fn swap_attached(&self, value: bool) -> bool {
        self.attached.swap(value, Ordering::AcqRel)
    }

    fn exiting(&self) -> bool {
        self.exiting.load(Ordering::Acquire)
    }

    fn set_exiting(&self, value: bool) {
        self.exiting.store(value, Ordering::Release);
    }
}

static GATE: ControllerGate = ControllerGate::new();

#[derive(Clone, Copy, Default)]
struct EffectSnapshot {
    title_triggers: TriggerPair,
    rumble_triggers: TriggerPair,
    title_rgb: Option<[u8; 3]>,
}

static EFFECT_STATE: Mutex<EffectSnapshot> = Mutex::new(EffectSnapshot {
    title_triggers: TriggerPair::empty(),
    rumble_triggers: TriggerPair::empty(),
    title_rgb: None,
});

fn lock_effects() -> std::sync::MutexGuard<'static, EffectSnapshot> {
    EFFECT_STATE
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
}

fn clear_all_effects() {
    *lock_effects() = EffectSnapshot::default();
}

/// Returns `true` when adaptive trigger, vehicle-notch, and PS5 rumble hooks
/// should be installed at startup (active immediately or armed for hotplug).
#[inline]
pub(crate) fn trigger_hooks_wanted() -> bool {
    match trigger_setting() {
        TriggerSetting::Disabled => false,
        TriggerSetting::AlwaysOn
        | TriggerSetting::DiagnosticWall
        | TriggerSetting::PresetPreview => true,
        TriggerSetting::OnAttach => hid_backend_allowed(),
    }
}

/// Returns `true` when PlayStation adaptive triggers and lightbar forwarding are live.
pub(crate) fn enabled() -> bool {
    match trigger_setting() {
        TriggerSetting::Disabled => false,
        TriggerSetting::AlwaysOn
        | TriggerSetting::DiagnosticWall
        | TriggerSetting::PresetPreview => true,
        TriggerSetting::OnAttach => hid_backend_allowed() && GATE.attached(),
    }
}

#[cfg(windows)]
fn sync_loader_hooks() {
    let live = enabled();
    pegasus_loader::vehicle_notch::set_active(live);
    pegasus_loader::ps5_rumble::set_active(live);
}

/// Combines per-side title trigger effects with scalar fallback rumble effects.
fn merge_trigger_sources(primary: TriggerPair, fallback: TriggerPair) -> TriggerPair {
    let pick = |p: TriggerBytes, f: TriggerBytes| if p[0] != 0 { p } else { f };
    TriggerPair::from_sides(
        pick(primary.l2_bytes, fallback.l2_bytes),
        pick(primary.r2_bytes, fallback.r2_bytes),
    )
}

/// Computes the outgoing trigger descriptors needed to move from `sent` to `desired`.
///
/// Whenever an active non-release trigger drops to zero, emits explicit mode `0x05`
/// so DualSense firmware disengages actuator resistance immediately.
fn compute_trigger_delta(sent: TriggerPair, desired: TriggerPair) -> TriggerPair {
    let step = |prev: TriggerBytes, next: TriggerBytes| -> TriggerBytes {
        match (prev[0], next[0]) {
            (_, mode) if mode != 0 => next,
            (prev_mode, 0) if prev_mode != 0 && prev_mode != ACTUATOR_MODE_RELEASE => {
                release_trigger()
            }
            _ => ZERO_TRIGGER,
        }
    };
    TriggerPair::from_sides(
        step(sent.l2_bytes, desired.l2_bytes),
        step(sent.r2_bytes, desired.r2_bytes),
    )
}

/// Converts a scalar GameInput trigger rumble intensity (`0.0..=1.0`) into a
/// DualSense actuator payload (28..=80 Hz vibration or rigid wall when configured).
fn encode_scalar_rumble(intensity: f32, rigid_wall: bool) -> TriggerBytes {
    if intensity <= 0.0 {
        return ZERO_TRIGGER;
    }
    let level = intensity.clamp(0.0, 1.0);
    let force = (level * 7.0).round() as u8;
    // Avoid zero-force active zones, which DualSense firmware latches as light resistance.
    if force == 0 {
        return ZERO_TRIGGER;
    }
    if rigid_wall {
        return pack_uniform_zones(ACTUATOR_MODE_FEEDBACK, force, 0);
    }
    let hz = (28.0 + level * 52.0).round() as u8;
    pack_uniform_zones(ACTUATOR_MODE_VIBRATE, force, hz)
}

/// Updates fallback trigger rumble levels reported by `GameInput::SetRumble`.
pub(crate) fn set_levels(lt_level: f32, rt_level: f32) {
    if GATE.exiting() {
        return;
    }
    let wall = use_wall_rumble();
    let pair = TriggerPair::from_sides(
        encode_scalar_rumble(lt_level, wall),
        encode_scalar_rumble(rt_level, wall),
    );
    lock_effects().rumble_triggers = pair;
}

/// Computes the currently requested adaptive-trigger pair across policies and sources.
fn desired_triggers() -> TriggerPair {
    if GATE.exiting() || !enabled() {
        return TriggerPair::empty();
    }
    match trigger_setting() {
        TriggerSetting::DiagnosticWall => {
            let wall = pack_uniform_zones(ACTUATOR_MODE_FEEDBACK, 7, 0);
            return TriggerPair::from_sides(wall, wall);
        }
        TriggerSetting::PresetPreview => {
            let left_curve = presets::feedback_curve(presets::HEAVY_BRAKE_CURVE);
            let right_curve = presets::feedback_curve(presets::RIFLE_CURVE);
            return TriggerPair::from_sides(left_curve, right_curve);
        }
        _ => {}
    }
    let snap = *lock_effects();
    merge_trigger_sources(snap.title_triggers, snap.rumble_triggers)
}

fn current_lightbar_rgb() -> Option<[u8; 3]> {
    env_lightbar_rgb().or_else(|| lock_effects().title_rgb)
}

// === HID input report decoding & Bluetooth MAC helpers ===

/// Standard 4-bit HID hat switch mapping (`0` = North, clockwise in 45° steps; `>= 8` = neutral).
const DPAD_HAT_TABLE: [u32; 16] = [
    gi::UP,
    gi::UP | gi::RIGHT,
    gi::RIGHT,
    gi::RIGHT | gi::DOWN,
    gi::DOWN,
    gi::DOWN | gi::LEFT,
    gi::LEFT,
    gi::LEFT | gi::UP,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
];

#[derive(Clone, Copy)]
struct PacketOffsets {
    stick_off: usize,
    trigger_off: usize,
    button_off: usize,
}

fn input_packet_offsets(device: Sony, report_id: u8, bus: BusKind) -> Option<PacketOffsets> {
    let (stick_off, trigger_off, button_off) = match (device, bus, report_id) {
        (Sony::DualSense, BusKind::Usb, 0x01) => (1, 5, 8),
        (Sony::DualSense, BusKind::Bluetooth, 0x31) => (2, 6, 9),
        (Sony::DualSense, BusKind::Bluetooth, 0x01) => (1, 8, 5),
        (Sony::DualShock4, _, 0x01) => (1, 8, 5),
        (Sony::DualShock4, _, 0x11) => (3, 10, 7),
        _ => return None,
    };
    Some(PacketOffsets {
        stick_off,
        trigger_off,
        button_off,
    })
}

fn translate_buttons(raw: [u8; 3]) -> u32 {
    let mut out = DPAD_HAT_TABLE[usize::from(raw[0] & 0x0F)];
    let (b0, b1, b2) = (raw[0], raw[1], raw[2]);

    if (b0 & 0x10) != 0 {
        out |= gi::X; // Square
    }
    if (b0 & 0x20) != 0 {
        out |= gi::A; // Cross
    }
    if (b0 & 0x40) != 0 {
        out |= gi::B; // Circle
    }
    if (b0 & 0x80) != 0 {
        out |= gi::Y; // Triangle
    }
    if (b1 & 0x01) != 0 {
        out |= gi::LEFT_SHOULDER;
    }
    if (b1 & 0x02) != 0 {
        out |= gi::RIGHT_SHOULDER;
    }
    if (b1 & 0x10) != 0 {
        out |= gi::VIEW; // Share / Create
    }
    if (b1 & 0x20) != 0 {
        out |= gi::MENU; // Options
    }
    if (b1 & 0x40) != 0 {
        out |= gi::LEFT_STICK;
    }
    if (b1 & 0x80) != 0 {
        out |= gi::RIGHT_STICK;
    }
    if (b2 & 0x02) != 0 {
        out |= gi::VIEW; // Touchpad mechanical click
    }
    out
}

#[inline]
fn decode_axis(raw: u8) -> f32 {
    ((f32::from(raw) - 127.5) / 127.5).clamp(-1.0, 1.0)
}

/// Decodes one DualSense or DualShock 4 HID input report into normalized [`gi::PadState`].
fn decode_input_report(device: Sony, packet: &[u8], bus: BusKind) -> Option<gi::PadState> {
    let report_id = *packet.first()?;
    let off = input_packet_offsets(device, report_id, bus)?;
    let min_bytes = (off.stick_off + 4)
        .max(off.trigger_off + 2)
        .max(off.button_off + 3);
    if packet.len() < min_bytes {
        return None;
    }

    let btns = [
        packet[off.button_off],
        packet[off.button_off + 1],
        packet[off.button_off + 2],
    ];
    let lx = decode_axis(packet[off.stick_off]);
    let ly = -decode_axis(packet[off.stick_off + 1]);
    let rx = decode_axis(packet[off.stick_off + 2]);
    let ry = -decode_axis(packet[off.stick_off + 3]);

    Some(gi::PadState {
        buttons: translate_buttons(btns),
        left_trigger: f32::from(packet[off.trigger_off]) / 255.0,
        right_trigger: f32::from(packet[off.trigger_off + 1]) / 255.0,
        left_x: lx,
        left_y: ly,
        right_x: rx,
        right_y: ry,
    })
}

/// Raw Share/Create and mechanical touchpad click states extracted from an input packet.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Copy, Default)]
struct TouchClickFlags {
    share_create_down: bool,
    touchpad_clicked: bool,
}

#[cfg_attr(not(windows), allow(dead_code))]
fn extract_touch_flags(device: Sony, packet: &[u8], bus: BusKind) -> TouchClickFlags {
    let Some(&report_id) = packet.first() else {
        return TouchClickFlags::default();
    };
    let Some(off) = input_packet_offsets(device, report_id, bus) else {
        return TouchClickFlags::default();
    };
    let Some(bytes) = packet.get(off.button_off..off.button_off + 3) else {
        return TouchClickFlags::default();
    };
    TouchClickFlags {
        share_create_down: (bytes[1] & 0x10) != 0,
        touchpad_clicked: (bytes[2] & 0x02) != 0,
    }
}

/// Routes a right-side touchpad click to `MENU`, preserving `VIEW` if Create/Share is held.
#[cfg_attr(not(windows), allow(dead_code))]
fn remap_right_click_to_menu(state: &mut gi::PadState, create_held: bool) {
    if !create_held {
        state.buttons &= !gi::VIEW;
    }
    state.buttons |= gi::MENU;
}

/// Detects the unpaired-pad flag in a 64-byte DualShock 4 USB wireless adapter report.
fn is_ds4_dongle_unpaired(packet: &[u8]) -> bool {
    packet.len() >= 64 && packet[0] == 0x01 && (packet[31] & 0x04) != 0
}

/// Extracts the 6-byte Bluetooth MAC address stored at bytes `1..7` of a pairing feature report.
fn extract_pairing_mac(feature_packet: &[u8]) -> Option<[u8; 6]> {
    let raw = feature_packet.get(1..7)?;
    let addr: [u8; 6] = raw.try_into().ok()?;
    (addr != [0u8; 6]).then_some(addr)
}

/// Parses a Windows Bluetooth HID serial string (12 hex digits, optional `:` / `-`)
/// into the reversed byte order matching Sony's pairing feature report.
fn parse_bt_serial_mac(serial: &str) -> Option<[u8; 6]> {
    let mut nibbles = [0u8; 12];
    let mut count = 0usize;
    for byte in serial.bytes() {
        if byte == b':' || byte == b'-' {
            continue;
        }
        if count >= 12 {
            return None;
        }
        let digit = char::from(byte).to_digit(16)? as u8;
        nibbles[count] = digit;
        count += 1;
    }
    if count != 12 {
        return None;
    }
    let mut addr = [0u8; 6];
    for idx in 0..6 {
        addr[5 - idx] = (nibbles[idx * 2] << 4) | nibbles[idx * 2 + 1];
    }
    (addr != [0u8; 6]).then_some(addr)
}

// === Table-driven IEEE 802.3 CRC-32 & HID output report builder ===

const fn build_ieee_crc32_table() -> [u32; 256] {
    let mut lut = [0u32; 256];
    let mut entry = 0usize;
    while entry < 256 {
        let mut crc = entry as u32;
        let mut bit = 0u32;
        while bit < 8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        lut[entry] = crc;
        entry += 1;
    }
    lut
}

const IEEE_CRC32_LUT: [u32; 256] = build_ieee_crc32_table();

/// Computes IEEE 802.3 CRC-32 over a sequence of byte slices.
fn compute_crc32(chunks: &[&[u8]]) -> u32 {
    let mut state = 0xFFFF_FFFFu32;
    for chunk in chunks {
        for &byte in *chunk {
            let idx = ((state ^ u32::from(byte)) & 0xFF) as usize;
            state = (state >> 8) ^ IEEE_CRC32_LUT[idx];
        }
    }
    !state
}

#[derive(Clone, Copy)]
struct OutputCommand {
    low_motor: u16,
    high_motor: u16,
    trigger_pair: TriggerPair,
    led_rgb: Option<[u8; 3]>,
}

/// Serializes a DualSense or DualShock 4 USB/Bluetooth HID output report.
fn build_output_packet(
    device: Sony,
    bus: BusKind,
    report_bytes: usize,
    cmd: OutputCommand,
) -> Vec<u8> {
    const BT_FRAME_LEN: usize = 78;
    const BT_CRC_OFFSET: usize = 74;
    const HID_OUTPUT_SEED: [u8; 1] = [0xA2];

    let heavy = (cmd.low_motor >> 8) as u8;
    let light = (cmd.high_motor >> 8) as u8;

    let alloc_len = match bus {
        BusKind::Bluetooth => BT_FRAME_LEN,
        BusKind::Usb => {
            let usb_floor = match (device, cmd.led_rgb) {
                (Sony::DualSense, Some(_)) => 48,
                _ => 32,
            };
            report_bytes.max(usb_floor)
        }
    };

    let mut packet = vec![0u8; alloc_len];
    let payload_off = match (device, bus) {
        (Sony::DualSense, BusKind::Usb) => {
            packet[0] = 0x02;
            1
        }
        (Sony::DualSense, BusKind::Bluetooth) => {
            packet[0] = 0x31;
            packet[1] = 0x00;
            packet[2] = 0x10;
            3
        }
        (Sony::DualShock4, BusKind::Usb) => {
            packet[0] = 0x05;
            1
        }
        (Sony::DualShock4, BusKind::Bluetooth) => {
            packet[0] = 0x11;
            packet[1] = 0xC0;
            3
        }
    };

    match device {
        Sony::DualSense => {
            // Enable legacy rumble emulation + haptics flags.
            packet[payload_off] = 0x03;
            packet[payload_off + 2] = light;
            packet[payload_off + 3] = heavy;

            if cmd.trigger_pair.r2_bytes[0] != 0 {
                packet[payload_off] |= 0x04;
                packet[payload_off + 10..payload_off + 21]
                    .copy_from_slice(&cmd.trigger_pair.r2_bytes);
            }
            if cmd.trigger_pair.l2_bytes[0] != 0 {
                packet[payload_off] |= 0x08;
                packet[payload_off + 21..payload_off + 32]
                    .copy_from_slice(&cmd.trigger_pair.l2_bytes);
            }
            if let Some(rgb) = cmd.led_rgb
                && packet.len() > payload_off + 46
            {
                packet[payload_off + 1] |= 0x04;
                packet[payload_off + 38] |= 0x02;
                packet[payload_off + 41] = 0x02;
                packet[payload_off + 44..payload_off + 47].copy_from_slice(&rgb);
            }
        }
        Sony::DualShock4 => {
            packet[payload_off] = 0x01;
            packet[payload_off + 3] = light;
            packet[payload_off + 4] = heavy;

            if let Some(rgb) = cmd.led_rgb
                && packet.len() > payload_off + 7
            {
                packet[payload_off] |= 0x02;
                packet[payload_off + 5..payload_off + 8].copy_from_slice(&rgb);
            }
        }
    }

    if bus == BusKind::Bluetooth {
        let checksum = compute_crc32(&[&HID_OUTPUT_SEED, &packet[..BT_CRC_OFFSET]]);
        packet[BT_CRC_OFFSET..BT_FRAME_LEN].copy_from_slice(&checksum.to_le_bytes());
        if report_bytes > BT_FRAME_LEN {
            packet.resize(report_bytes, 0);
        }
    }
    packet
}

/// Builds the teardown output packet: stops rumble motors, releases DualSense triggers
/// with explicit mode `0x05`, and optionally restores default PlayStation blue lightbar.
fn build_teardown_packet(
    device: Sony,
    bus: BusKind,
    report_bytes: usize,
    restore_lightbar: bool,
) -> Vec<u8> {
    build_output_packet(
        device,
        bus,
        report_bytes,
        OutputCommand {
            low_motor: 0,
            high_motor: 0,
            trigger_pair: TriggerPair::release_both(),
            led_rgb: restore_lightbar.then_some(presets::RGB_DEFAULT_BLUE),
        },
    )
}

// === Title pad-effect vtable bridge (Windows) ===

#[cfg(windows)]
mod title_bridge {
    use std::ffi::c_void;
    use std::mem::{size_of, transmute};
    use std::ptr::{read_unaligned, read_volatile, write_volatile};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use windows_sys::Win32::System::Memory as win_mem;

    use super::{
        ACTUATOR_MODE_RELEASE, GATE, ZERO_TRIGGER, enabled, env_flag, gi, lock_effects, presets,
        trigger_hooks_wanted,
    };

    // Verified 1.0.2.1 title image RVAs for the pad effect apply method and vtable slot.
    const PAD_APPLY_FUNC_RVA: usize = 0x00C1_6250;
    const PAD_APPLY_SLOT_RVA: usize = 0x065F_1CF0;
    const TITLE_IMAGE_SPAN: usize = 0x0B06_C200;

    static ORIG_APPLY_ADDR: AtomicUsize = AtomicUsize::new(0);

    pub(super) fn install() {
        static HOOK_ARMED: AtomicBool = AtomicBool::new(false);
        if HOOK_ARMED.swap(true, Ordering::AcqRel) {
            return;
        }

        GATE.set_attached(super::present());
        if !trigger_hooks_wanted() {
            tracing::debug!("dualsense hooks: disabled via PEGASUS_DS_TRIGGERS");
            return;
        }

        let live_now = enabled();
        let Some(image_base) = crate::runtime::main_image() else {
            return;
        };
        let mapped_len = crate::runtime::image_size(image_base);
        if PAD_APPLY_SLOT_RVA + size_of::<usize>() > mapped_len {
            return;
        }

        let vtable_slot = (image_base + PAD_APPLY_SLOT_RVA) as *mut usize;
        let expected_orig = image_base + PAD_APPLY_FUNC_RVA;
        // SAFETY: `vtable_slot` is bounds-checked within the mapped title image.
        if unsafe { read_volatile(vtable_slot) } != expected_orig {
            tracing::debug!("dualsense hooks: pad apply vtable slot does not match expected build");
            return;
        }

        let mut prev_prot = 0u32;
        // SAFETY: Unprotecting a single pointer slot inside the mapped title image.
        let unprotected = unsafe {
            win_mem::VirtualProtect(
                vtable_slot.cast(),
                size_of::<usize>(),
                win_mem::PAGE_READWRITE,
                &mut prev_prot,
            )
        };
        if unprotected == 0 {
            tracing::warn!("dualsense hooks: VirtualProtect failed on pad apply slot");
            return;
        }

        ORIG_APPLY_ADDR.store(expected_orig, Ordering::Release);
        // SAFETY: Slot page is temporarily writable; original address is already published.
        unsafe {
            write_volatile(vtable_slot, pad_apply_detour as *const () as usize);
            win_mem::VirtualProtect(
                vtable_slot.cast(),
                size_of::<usize>(),
                prev_prot,
                &mut prev_prot,
            );
        }

        if live_now {
            tracing::info!("dualsense hooks: active adaptive trigger & lightbar forwarding");
        } else {
            tracing::info!("dualsense hooks: armed in standby awaiting PlayStation controller");
        }

        let log_effects = env_flag("PEGASUS_PAD_EFFECTS_LOG");
        // SAFETY: Title image is mapped and loader hooks run once during initialization.
        unsafe {
            pegasus_loader::vehicle_notch::install(image_base, mapped_len, log_effects, live_now);
            pegasus_loader::ps5_rumble::install(image_base, mapped_len, live_now);
        }
    }

    unsafe extern "system" fn pad_apply_detour(pad: *mut c_void, effect_list: *const c_void) -> u8 {
        pegasus_loader::vehicle_notch::set_pad(pad.addr());
        let orig_ptr = ORIG_APPLY_ADDR.load(Ordering::Acquire);
        if orig_ptr == 0 {
            return 0;
        }
        // SAFETY: `orig_ptr` holds the title's original pad apply entry saved during `install`.
        let orig_fn: unsafe extern "system" fn(*mut c_void, *const c_void) -> u8 =
            unsafe { transmute(orig_ptr) };
        // SAFETY: Forwarding title arguments verbatim.
        let ret = unsafe { orig_fn(pad, effect_list) };

        if !GATE.exiting()
            && enabled()
            && let Some(img_base) = crate::runtime::main_image()
        {
            // SAFETY: Every title pointer read inside `ingest_effect_list` is bounds-checked.
            unsafe { ingest_effect_list(img_base, effect_list) };
        }
        ret
    }

    fn log_effect_signature_once(kind: i32, target: u32) {
        static SEEN: Mutex<Vec<(i32, u32)>> = Mutex::new(Vec::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() < 64 && !seen.contains(&(kind, target)) {
            seen.push((kind, target));
            tracing::info!(
                kind,
                target,
                "dualsense hooks: observed title effect pair (0/1 motors, 2 L2, 3 R2, 4 lightbar)"
            );
        }
    }

    unsafe fn ingest_effect_list(image_base: usize, list_ptr: *const c_void) {
        if list_ptr.is_null() {
            return;
        }
        // SAFETY: Title effect list layout is `{ objects: *const *const c_void, count: u32 }`.
        let array_ptr = unsafe { read_unaligned(list_ptr.cast::<*const *const c_void>()) };
        let count = unsafe { read_unaligned(list_ptr.cast::<u8>().add(8).cast::<u32>()) };
        if array_ptr.is_null() || count == 0 || count > 64 {
            return;
        }

        let image_end = image_base.saturating_add(TITLE_IMAGE_SPAN);
        let addr_in_image =
            |addr: usize, len: usize| addr >= image_base && addr.saturating_add(len) <= image_end;

        let mut updated_triggers = lock_effects().title_triggers;
        let mut updated_rgb: Option<[u8; 3]> = None;

        for idx in 0..count as usize {
            // SAFETY: `idx < count` within validated array pointer.
            let elem = unsafe { read_unaligned(array_ptr.add(idx)) };
            if elem.is_null() {
                continue;
            }
            // SAFETY: Effect object begins with its C++ vtable pointer.
            let vtbl = unsafe { read_unaligned(elem.cast::<usize>()) };
            if !addr_in_image(vtbl, 2 * size_of::<usize>()) {
                continue;
            }
            // SAFETY: Type getter sits at vtable slot 1.
            let get_kind_addr = unsafe { read_unaligned((vtbl as *const usize).add(1)) };
            if !addr_in_image(get_kind_addr, 1) {
                continue;
            }
            // SAFETY: Verified vtable function pointer inside title image.
            let get_kind: unsafe extern "system" fn(*const c_void) -> i32 =
                unsafe { transmute(get_kind_addr) };
            let kind = unsafe { get_kind(elem) };

            let raw_bytes = elem.cast::<u8>();
            // SAFETY: Title descriptor holds target channel at +0x08 and 16-byte params at +0x10.
            let target_channel = unsafe { read_unaligned(raw_bytes.add(8).cast::<u32>()) };
            let params = unsafe { read_unaligned(raw_bytes.add(0x10).cast::<[u8; 16]>()) };

            log_effect_signature_once(kind, target_channel);

            if target_channel == 4 {
                match kind {
                    1 => updated_rgb = Some([params[0], params[1], params[2]]),
                    2 => updated_rgb = Some(presets::RGB_DEFAULT_BLUE),
                    _ => {}
                }
                continue;
            }

            let side_slot = match target_channel {
                2 => &mut updated_triggers.l2_bytes,
                3 => &mut updated_triggers.r2_bytes,
                _ => continue,
            };

            let Some(decoded) = gi::ps5_trigger::decode_title_effect(kind, &params) else {
                continue;
            };
            let wire = gi::ps5_trigger::synthesize_packet(decoded);
            // Store hardware release (0x05) as zeroed so the HID writer emits the off delta once.
            *side_slot = if wire[0] == ACTUATOR_MODE_RELEASE {
                ZERO_TRIGGER
            } else {
                wire
            };
        }

        let mut effects = lock_effects();
        effects.title_triggers = updated_triggers;
        effects.title_rgb = updated_rgb.or(effects.title_rgb);
    }
}

/// Installs the title pad-effect vtable detour and PS5 vehicle-notch/rumble loader hooks.
#[cfg(windows)]
pub(crate) fn install_hook() {
    title_bridge::install();
}

// === Slot-assignment helper (unit-tested for XInput / HID coexistence semantics) ===

type SlotArray = [Option<gi::PadState>; gi::PADS];

/// Assigns up to [`gi::PADS`] logical slots across XInput and PlayStation HID devices.
#[cfg_attr(not(test), allow(dead_code))]
fn assign_slots(
    hid_mode: Mode,
    mut slots: SlotArray,
    owners: &mut [Option<u64>; gi::PADS],
    fetch_hid: impl FnOnce() -> Vec<(u64, gi::PadState)>,
) -> SlotArray {
    if hid_mode == Mode::Off || (hid_mode == Mode::Auto && slots.iter().any(Option::is_some)) {
        owners.fill(None);
        return slots;
    }

    let hid_pads = fetch_hid();

    // First pass: preserve existing slot affinity for still-connected HID pads.
    for idx in 0..gi::PADS {
        if slots[idx].is_some() {
            owners[idx] = None;
            continue;
        }
        let retained = owners[idx]
            .and_then(|conn_id| hid_pads.iter().find(|&&(id, _)| id == conn_id))
            .map(|&(_, state)| state);
        if let Some(state) = retained {
            slots[idx] = Some(state);
        } else {
            owners[idx] = None;
        }
    }

    // Second pass: place newly attached HID pads into remaining free slots.
    for (conn_id, state) in hid_pads {
        if owners.contains(&Some(conn_id)) {
            continue;
        }
        let Some(free_idx) = slots.iter().position(Option::is_none) else {
            break;
        };
        slots[free_idx] = Some(state);
        owners[free_idx] = Some(conn_id);
    }

    slots
}

// === Windows HID host enumeration, scanner & reader threads ===

#[cfg(windows)]
pub(crate) use win_hid::{pads_into, present, rumble, stop_rumble};

#[cfg(windows)]
mod win_hid {
    use std::mem::{offset_of, size_of, size_of_val, zeroed};
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Condvar, LazyLock, Mutex, MutexGuard};
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Devices::DeviceAndDriverInstallation as setupdi;
    use windows_sys::Win32::Devices::HumanInterfaceDevice as hid;
    use windows_sys::Win32::Foundation as win_base;
    use windows_sys::Win32::Storage::FileSystem as win_fs;
    use windows_sys::Win32::System::IO as win_io;
    use windows_sys::Win32::System::Threading as win_thr;

    use super::{
        BusKind, GATE, Mode, OutputCommand, PID_DS4_WIRELESS_ADAPTER, SONY_VID, Sony, TriggerPair,
        build_output_packet, build_teardown_packet, clear_all_effects, compute_trigger_delta,
        current_lightbar_rgb, decode_input_report, desired_triggers, enabled, extract_pairing_mac,
        extract_touch_flags, gi, identify_hid_path, is_ds4_dongle_unpaired, mode,
        parse_bt_serial_mac, remap_right_click_to_menu, sync_loader_hooks,
    };

    const RESCAN_INTERVAL: Duration = Duration::from_secs(2);
    const SILENCE_PROBE_MS: u32 = 500;
    const OUTPUT_TIMEOUT_MS: u32 = 100;
    const TEARDOWN_WAIT_BUDGET: Duration = Duration::from_millis(250);
    const TEARDOWN_POLL_SLICE: Duration = Duration::from_millis(50);

    /// RAII wrapper ensuring Win32 `HANDLE`s are closed on every exit path.
    struct SafeHandle(win_base::HANDLE);

    impl SafeHandle {
        fn new(raw: win_base::HANDLE) -> Option<Self> {
            if raw.is_null() || raw == win_base::INVALID_HANDLE_VALUE {
                None
            } else {
                Some(Self(raw))
            }
        }

        fn raw(&self) -> win_base::HANDLE {
            self.0
        }

        fn into_raw(self) -> win_base::HANDLE {
            let h = self.0;
            std::mem::forget(self);
            h
        }
    }

    impl Drop for SafeHandle {
        fn drop(&mut self) {
            // SAFETY: `SafeHandle` exclusively owns a valid Win32 handle.
            unsafe {
                win_base::CloseHandle(self.0);
            }
        }
    }

    struct HidBuffers {
        in_buf: Vec<u8>,
        feat_buf: Vec<u8>,
        out_report_bytes: usize,
    }

    impl HidBuffers {
        fn query(handle: win_base::HANDLE) -> Option<Self> {
            let mut preparsed = 0isize;
            // SAFETY: `handle` is an open HID device handle.
            if !unsafe { hid::HidD_GetPreparsedData(handle, &mut preparsed) } {
                return None;
            }
            let mut dev_caps = hid::HIDP_CAPS::default();
            // SAFETY: `preparsed` was returned by `HidD_GetPreparsedData` and freed right after.
            let status = unsafe { hid::HidP_GetCaps(preparsed, &mut dev_caps) };
            unsafe { hid::HidD_FreePreparsedData(preparsed) };

            let in_len = usize::from(dev_caps.InputReportByteLength);
            let feat_len = usize::from(dev_caps.FeatureReportByteLength);
            if status != hid::HIDP_STATUS_SUCCESS || in_len == 0 || feat_len == 0 {
                return None;
            }

            Some(Self {
                in_buf: vec![0u8; in_len],
                feat_buf: vec![0u8; feat_len],
                out_report_bytes: usize::from(dev_caps.OutputReportByteLength),
            })
        }
    }

    #[derive(Clone, Copy)]
    struct DeviceDescriptor {
        family: Sony,
        bus: BusKind,
        is_dongle: bool,
    }

    struct PadSession {
        conn_id: u64,
        handle_addr: usize,
        dev_path: Vec<u16>,
        bt_mac: Option<[u8; 6]>,
        latest: Option<gi::PadState>,
        swipe_pulse: Option<(u32, Instant)>,
        motor_cmd: (u16, u16),
        sending_teardown: bool,
    }

    impl PadSession {
        fn create(
            conn_id: u64,
            handle_addr: usize,
            dev_path: Vec<u16>,
            bt_mac: Option<[u8; 6]>,
        ) -> Self {
            Self {
                conn_id,
                handle_addr,
                dev_path,
                bt_mac,
                latest: None,
                swipe_pulse: None,
                motor_cmd: (0, 0),
                sending_teardown: false,
            }
        }
    }

    struct Registry {
        sessions: Vec<PadSession>,
        ignored_twins: Vec<(Vec<u16>, [u8; 6])>,
    }

    impl Registry {
        const fn new() -> Self {
            Self {
                sessions: Vec::new(),
                ignored_twins: Vec::new(),
            }
        }
    }

    static REGISTRY: Mutex<Registry> = Mutex::new(Registry::new());
    static SESSION_CLOSED_CV: Condvar = Condvar::new();

    fn lock_registry() -> MutexGuard<'static, Registry> {
        REGISTRY.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn collect_live_states(
        sessions: &[PadSession],
        now: Instant,
        out: &mut Vec<(u64, gi::PadState)>,
    ) {
        out.clear();
        for sess in sessions {
            let Some(mut state) = sess.latest else {
                continue;
            };
            if let Some((dpad_bits, expires_at)) = sess.swipe_pulse
                && now < expires_at
            {
                state.buttons |= dpad_bits;
            }
            out.push((sess.conn_id, state));
        }
    }

    /// Returns `true` if any supported Sony PlayStation HID path is currently enumerated.
    pub(crate) fn present() -> bool {
        if mode() == Mode::Off {
            return false;
        }
        enumerate_hid_paths()
            .iter()
            .any(|wide| identify_hid_path(&String::from_utf16_lossy(wide)).is_some())
    }

    /// Populates `out` with active PlayStation controller snapshots, spawning the
    /// background HID discovery thread on first invocation.
    pub(crate) fn pads_into(out: &mut Vec<(u64, gi::PadState)>) {
        static SCANNER_STARTED: LazyLock<()> = LazyLock::new(|| {
            let _ = std::thread::Builder::new()
                .name(String::from("pegasus-ps-scan"))
                .spawn(|| {
                    while !GATE.exiting() {
                        discover_devices();
                        std::thread::sleep(RESCAN_INTERVAL);
                    }
                });
        });
        LazyLock::force(&SCANNER_STARTED);

        let guard = lock_registry();
        collect_live_states(&guard.sessions, Instant::now(), out);
    }

    /// Queues motor speeds `(low_heavy, high_light)` for connection `conn_id`.
    pub(crate) fn rumble(conn_id: u64, low: u16, high: u16) {
        let mut guard = lock_registry();
        if let Some(sess) = guard.sessions.iter_mut().find(|s| s.conn_id == conn_id) {
            sess.motor_cmd = (low, high);
        }
    }

    /// Cancels reader waits, halts rumble/triggers across all connected Sony pads,
    /// and waits briefly for reader threads to flush final release reports.
    pub(crate) fn stop_rumble() -> bool {
        GATE.set_exiting(true);
        GATE.set_attached(false);
        sync_loader_hooks();
        clear_all_effects();

        let deadline = Instant::now() + TEARDOWN_WAIT_BUDGET;
        let mut guard = lock_registry();
        if guard.sessions.is_empty() {
            return false;
        }

        let wake_readers = |sessions: &mut [PadSession]| {
            for sess in sessions {
                sess.motor_cmd = (0, 0);
                if !sess.sending_teardown {
                    // SAFETY: Handle remains open until the reader removes its session entry.
                    let _ =
                        unsafe { win_io::CancelIoEx(sess.handle_addr as win_base::HANDLE, null()) };
                }
            }
        };

        wake_readers(&mut guard.sessions);
        while !guard.sessions.is_empty() {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let wait_for = remaining.min(TEARDOWN_POLL_SLICE);
            let (next_guard, wait_res) = SESSION_CLOSED_CV
                .wait_timeout(guard, wait_for)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
            if wait_res.timed_out() && !guard.sessions.is_empty() {
                wake_readers(&mut guard.sessions);
            }
        }
        true
    }

    pub(super) fn unregister_session(conn_id: u64) {
        let still_any = {
            let mut guard = lock_registry();
            guard.sessions.retain(|s| s.conn_id != conn_id);
            let has_pads = !guard.sessions.is_empty();
            GATE.set_attached(has_pads);
            SESSION_CLOSED_CV.notify_all();
            has_pads
        };
        if still_any {
            return;
        }
        sync_loader_hooks();
        if !enabled() {
            clear_all_effects();
        }
    }

    #[cfg(test)]
    pub(super) fn insert_mock_session(conn_id: u64, sending_teardown: bool) {
        let mut sess = PadSession::create(conn_id, 0, Vec::new(), None);
        sess.motor_cmd = (0x8000, 0x4000);
        sess.sending_teardown = sending_teardown;
        lock_registry().sessions.push(sess);
        GATE.set_attached(true);
        sync_loader_hooks();
    }

    fn fetch_feature_report(handle: win_base::HANDLE, report_id: u8, buf: &mut [u8]) -> bool {
        buf.fill(0);
        buf[0] = report_id;
        // SAFETY: `buf` is a writable slice of length `buf.len()`.
        unsafe { hid::HidD_GetFeature(handle, buf.as_mut_ptr().cast(), buf.len() as u32) }
    }

    fn request_full_reports(
        handle: win_base::HANDLE,
        family: Sony,
        feature_buf: &mut [u8],
    ) -> bool {
        fetch_feature_report(handle, family.calibration_report_id(), feature_buf)
    }

    fn read_controller_mac(
        handle: win_base::HANDLE,
        family: Sony,
        bus: BusKind,
        feature_buf: &mut [u8],
    ) -> Option<[u8; 6]> {
        if family == Sony::DualShock4 && bus == BusKind::Bluetooth {
            let mut serial_utf16 = [0u16; 128];
            let byte_cap = size_of_val(&serial_utf16) as u32;
            // SAFETY: Output buffer spans `byte_cap` bytes.
            let serial_ok = unsafe {
                hid::HidD_GetSerialNumberString(handle, serial_utf16.as_mut_ptr().cast(), byte_cap)
            };
            if !serial_ok {
                return None;
            }
            let nul_pos = serial_utf16
                .iter()
                .position(|&u| u == 0)
                .unwrap_or(serial_utf16.len());
            let decoded = String::from_utf16_lossy(&serial_utf16[..nul_pos]);
            return parse_bt_serial_mac(&decoded);
        }

        let fetched = fetch_feature_report(handle, family.bt_address_report_id(), feature_buf);
        fetched.then(|| extract_pairing_mac(feature_buf)).flatten()
    }

    fn write_report_overlapped(
        handle: win_base::HANDLE,
        event: win_base::HANDLE,
        payload: &[u8],
    ) -> bool {
        // SAFETY: `OVERLAPPED` is plain C data zero-initialized before setting `hEvent`.
        let mut ov: win_io::OVERLAPPED = unsafe { zeroed() };
        ov.hEvent = event;
        let mut transferred = 0u32;

        // SAFETY: `payload` and `ov` stay pinned on stack until completion or cancellation below.
        let immediate = unsafe {
            win_fs::WriteFile(
                handle,
                payload.as_ptr(),
                payload.len() as u32,
                null_mut(),
                &mut ov,
            )
        };
        // SAFETY: Querying thread-local Win32 error code.
        if immediate == 0 && unsafe { win_base::GetLastError() } != win_base::ERROR_IO_PENDING {
            return false;
        }
        // SAFETY: Overlapped write was initiated above.
        let completed = unsafe {
            win_io::GetOverlappedResultEx(handle, &ov, &mut transferred, OUTPUT_TIMEOUT_MS, 0)
        };
        if completed != 0 {
            return true;
        }
        // SAFETY: Cancel and drain completion so the kernel never touches `payload` after return.
        unsafe {
            let _ = win_io::CancelIoEx(handle, &ov);
            let _ = win_io::GetOverlappedResult(handle, &ov, &mut transferred, 1);
        }
        false
    }

    fn send_trigger_release(
        handle: win_base::HANDLE,
        write_evt: win_base::HANDLE,
        desc: DeviceDescriptor,
        out_bytes: usize,
    ) {
        if desc.family != Sony::DualSense || out_bytes == 0 || write_evt.is_null() {
            return;
        }
        let pkt = build_output_packet(
            desc.family,
            desc.bus,
            out_bytes,
            OutputCommand {
                low_motor: 0,
                high_motor: 0,
                trigger_pair: TriggerPair::release_both(),
                led_rgb: None,
            },
        );
        if !write_report_overlapped(handle, write_evt, &pkt) {
            tracing::debug!(
                controller = desc.family.label(),
                bluetooth = (desc.bus == BusKind::Bluetooth),
                "DualSense trigger-release output write failed"
            );
        }
    }

    fn open_sony_hid(path_utf16: &[u16]) -> Option<(SafeHandle, HidBuffers, Sony, bool)> {
        let mut zpath = Vec::with_capacity(path_utf16.len() + 1);
        zpath.extend_from_slice(path_utf16);
        zpath.push(0);

        let access = win_base::GENERIC_READ | win_base::GENERIC_WRITE;
        let share = win_fs::FILE_SHARE_READ | win_fs::FILE_SHARE_WRITE;
        // SAFETY: NUL-terminated UTF-16 path; standard overlapped HID open.
        let raw_handle = unsafe {
            win_fs::CreateFileW(
                zpath.as_ptr(),
                access,
                share,
                null(),
                win_fs::OPEN_EXISTING,
                win_fs::FILE_FLAG_OVERLAPPED,
                null_mut(),
            )
        };
        let handle = SafeHandle::new(raw_handle)?;

        let mut attrs = hid::HIDD_ATTRIBUTES {
            Size: size_of::<hid::HIDD_ATTRIBUTES>() as u32,
            ..Default::default()
        };
        // SAFETY: Open HID handle with properly sized `HIDD_ATTRIBUTES`.
        if !unsafe { hid::HidD_GetAttributes(handle.raw(), &mut attrs) } {
            return None;
        }
        let family = Sony::identify(attrs.VendorID, attrs.ProductID)?;
        let buffers = HidBuffers::query(handle.raw())?;
        let is_dongle = attrs.VendorID == SONY_VID && attrs.ProductID == PID_DS4_WIRELESS_ADAPTER;
        Some((handle, buffers, family, is_dongle))
    }

    fn discover_devices() {
        if GATE.exiting() {
            return;
        }
        let all_paths = enumerate_hid_paths();

        {
            let mut guard = lock_registry();
            let Registry {
                sessions,
                ignored_twins,
            } = &mut *guard;
            ignored_twins.retain(|(twin_path, twin_mac)| {
                all_paths.contains(twin_path)
                    && sessions.iter().any(|s| s.bt_mac == Some(*twin_mac))
            });
        }

        for candidate_path in all_paths {
            if GATE.exiting() {
                return;
            }
            let lower = String::from_utf16_lossy(&candidate_path).to_ascii_lowercase();
            let has_sony_vid = lower.contains("054c");
            if !has_sony_vid {
                continue;
            }
            {
                let guard = lock_registry();
                let already_open = guard.sessions.iter().any(|s| s.dev_path == candidate_path);
                let known_twin = guard
                    .ignored_twins
                    .iter()
                    .any(|(p, _)| *p == candidate_path);
                if already_open || known_twin {
                    continue;
                }
            }

            let Some((handle, mut buffers, family, is_dongle)) = open_sony_hid(&candidate_path)
            else {
                continue;
            };
            let bus = if lower.contains("{00001124-") || buffers.in_buf.len() > 64 {
                BusKind::Bluetooth
            } else {
                BusKind::Usb
            };

            if !request_full_reports(handle.raw(), family, &mut buffers.feat_buf) {
                tracing::debug!(
                    path = %lower,
                    controller = family.label(),
                    "Sony HID device enumerated but unresponsive"
                );
                continue;
            }

            let bt_mac = read_controller_mac(handle.raw(), family, bus, &mut buffers.feat_buf);
            static NEXT_CONN_ID: AtomicU64 = AtomicU64::new(1);
            let raw_addr = handle.raw().addr();

            let registered_id = {
                let mut guard = lock_registry();
                if GATE.exiting() {
                    None
                } else if bt_mac.is_some() && guard.sessions.iter().any(|s| s.bt_mac == bt_mac) {
                    if let Some(addr) = bt_mac {
                        guard.ignored_twins.push((candidate_path.clone(), addr));
                    }
                    None
                } else {
                    let id = NEXT_CONN_ID.fetch_add(1, Ordering::Relaxed);
                    guard
                        .sessions
                        .push(PadSession::create(id, raw_addr, candidate_path, bt_mac));
                    Some(id)
                }
            };

            let Some(conn_id) = registered_id else {
                if !GATE.exiting() {
                    tracing::info!(
                        path = %lower,
                        controller = family.label(),
                        bluetooth = (bus == BusKind::Bluetooth),
                        "skipping duplicate transport for already-attached Sony controller"
                    );
                }
                continue;
            };

            let desc = DeviceDescriptor {
                family,
                bus,
                is_dongle,
            };
            tracing::info!(
                path = %lower,
                controller = family.label(),
                bluetooth = (bus == BusKind::Bluetooth),
                "PlayStation HID controller attached"
            );

            let was_attached = GATE.swap_attached(true);
            sync_loader_hooks();
            gi::haptics::notify_controller_attached();
            if !was_attached && enabled() {
                tracing::info!(
                    "PlayStation controller features active (adaptive triggers, lightbar, R2 notch, PS5 rumble)"
                );
            }

            let owned_raw = handle.into_raw();
            let raw_bits = owned_raw.addr();
            if let Err(err) = std::thread::Builder::new()
                .name(String::from("pegasus-ps-reader"))
                .spawn(move || reader_thread(raw_bits as win_base::HANDLE, conn_id, desc, buffers))
            {
                unregister_session(conn_id);
                // SAFETY: Reader thread failed to spawn; we retain sole handle ownership.
                unsafe { win_base::CloseHandle(owned_raw) };
                tracing::warn!(error = %err, "failed to spawn PlayStation HID reader thread");
            }
        }

        let any_open = !lock_registry().sessions.is_empty();
        if GATE.swap_attached(any_open) != any_open {
            sync_loader_hooks();
        }
    }

    fn reader_thread(
        raw_handle: win_base::HANDLE,
        conn_id: u64,
        desc: DeviceDescriptor,
        mut buffers: HidBuffers,
    ) {
        let handle = SafeHandle(raw_handle);
        // SAFETY: Unnamed manual-reset Win32 events for overlapped read/write I/O.
        let read_evt = SafeHandle::new(unsafe { win_thr::CreateEventW(null(), 1, 0, null()) });
        let write_evt = SafeHandle::new(unsafe { win_thr::CreateEventW(null(), 1, 0, null()) });

        let touch_policy = gi::touchpad::active_policy();
        let mut gestures = gi::touchpad::GestureEngine::create();

        let mut sent_motors = (0u16, 0u16);
        let mut wanted_motors = (0u16, 0u16);
        // Sentinel forces an explicit initial trigger-release packet on first write.
        let mut sent_triggers = TriggerPair::from_sides([0xFF; 11], [0xFF; 11]);
        let mut sent_rgb: Option<[u8; 3]> = None;
        let mut logged_write_err = false;

        if let Some(we) = &write_evt {
            send_trigger_release(handle.raw(), we.raw(), desc, buffers.out_report_bytes);
        }

        let update_session = |new_state: Option<gi::PadState>,
                              new_pulse: Option<Option<(u32, Instant)>>|
         -> Option<(u16, u16)> {
            let mut guard = lock_registry();
            let sess = guard.sessions.iter_mut().find(|s| s.conn_id == conn_id)?;
            sess.latest = new_state;
            if let Some(pulse) = new_pulse {
                sess.swipe_pulse = pulse;
            }
            Some(sess.motor_cmd)
        };

        let exit_reason = 'poll: loop {
            if GATE.exiting() {
                break 'poll "shutdown";
            }
            let Some(re) = &read_evt else {
                break 'poll "event allocation failed";
            };

            let target_triggers = desired_triggers();
            let target_rgb = current_lightbar_rgb();
            let rgb_dirty = target_rgb.is_some() && target_rgb != sent_rgb;

            if let Some(we) = &write_evt
                && buffers.out_report_bytes > 0
                && (wanted_motors != sent_motors || target_triggers != sent_triggers || rgb_dirty)
            {
                let delta_triggers = compute_trigger_delta(sent_triggers, target_triggers);
                sent_motors = wanted_motors;
                sent_triggers = target_triggers;
                sent_rgb = target_rgb;

                let pkt = build_output_packet(
                    desc.family,
                    desc.bus,
                    buffers.out_report_bytes,
                    OutputCommand {
                        low_motor: wanted_motors.0,
                        high_motor: wanted_motors.1,
                        trigger_pair: delta_triggers,
                        led_rgb: target_rgb,
                    },
                );
                if !write_report_overlapped(handle.raw(), we.raw(), &pkt)
                    && !logged_write_err
                    && !GATE.exiting()
                {
                    logged_write_err = true;
                    tracing::info!(
                        controller = desc.family.label(),
                        bluetooth = (desc.bus == BusKind::Bluetooth),
                        "PlayStation output report write timed out or failed"
                    );
                }
            }

            if GATE.exiting() {
                break 'poll "shutdown";
            }

            // SAFETY: Zeroed `OVERLAPPED` bound to our manual-reset `read_evt`.
            let mut ov: win_io::OVERLAPPED = unsafe { zeroed() };
            ov.hEvent = re.raw();
            let mut bytes_read = 0u32;

            // SAFETY: `buffers.in_buf` and `ov` outlive the read; every exit path cancels and drains.
            let read_ok = unsafe {
                win_fs::ReadFile(
                    handle.raw(),
                    buffers.in_buf.as_mut_ptr(),
                    buffers.in_buf.len() as u32,
                    null_mut(),
                    &mut ov,
                )
            };
            // SAFETY: Thread-local Win32 error lookup.
            let start_err = unsafe { win_base::GetLastError() };
            if read_ok == 0 && start_err != win_base::ERROR_IO_PENDING {
                break 'poll if GATE.exiting() {
                    "shutdown"
                } else {
                    "read start failed"
                };
            }

            loop {
                // SAFETY: Overlapped read was started above.
                let completed = unsafe {
                    win_io::GetOverlappedResultEx(
                        handle.raw(),
                        &ov,
                        &mut bytes_read,
                        SILENCE_PROBE_MS,
                        0,
                    )
                };
                if completed != 0 {
                    if bytes_read == 0 {
                        break 'poll "zero-byte read";
                    }
                    break;
                }
                // SAFETY: Thread-local Win32 error lookup.
                let wait_err = unsafe { win_base::GetLastError() };
                if wait_err != win_base::WAIT_TIMEOUT {
                    break 'poll if GATE.exiting() {
                        "shutdown"
                    } else {
                        "io error"
                    };
                }
                if GATE.exiting() {
                    // SAFETY: Cancel and drain pending overlapped read before exiting.
                    unsafe {
                        let _ = win_io::CancelIoEx(handle.raw(), &ov);
                        let _ = win_io::GetOverlappedResult(handle.raw(), &ov, &mut bytes_read, 1);
                    }
                    break 'poll "shutdown";
                }

                gestures.clear_state();
                let _ = update_session(None, Some(None));
                if !request_full_reports(handle.raw(), desc.family, &mut buffers.feat_buf) {
                    // SAFETY: Cancel and drain pending overlapped read before exiting.
                    unsafe {
                        let _ = win_io::CancelIoEx(handle.raw(), &ov);
                        let _ = win_io::GetOverlappedResult(handle.raw(), &ov, &mut bytes_read, 1);
                    }
                    break 'poll "controller stopped responding";
                }
            }

            let raw_packet = &buffers.in_buf[..bytes_read as usize];
            let mut pulse_update: Option<Option<(u32, Instant)>> = None;

            let decoded = if desc.is_dongle && is_ds4_dongle_unpaired(raw_packet) {
                gestures.clear_state();
                pulse_update = Some(None);
                Some(None)
            } else {
                let over_bt = desc.bus == BusKind::Bluetooth;
                decode_input_report(desc.family, raw_packet, desc.bus).map(|mut state| {
                    if touch_policy != gi::touchpad::TouchpadPolicy::Inactive {
                        let touch_samples =
                            gi::touchpad::decode_hid_report(desc.family, raw_packet, over_bt);
                        let flags = extract_touch_flags(desc.family, raw_packet, desc.bus);
                        let now = Instant::now();
                        let ctx = gi::touchpad::TouchContext {
                            policy: touch_policy,
                            click_pressed: flags.touchpad_clicked,
                            map_active: crate::mapmouse::is_map_active(),
                            menu_open: crate::settings::is_open(),
                            timestamp: now,
                        };
                        let actions = gestures.process(ctx, &touch_samples);
                        if actions.click_to_menu {
                            remap_right_click_to_menu(&mut state, flags.share_create_down);
                        }
                        if actions.pan_delta != [0.0, 0.0] {
                            crate::mapmouse::on_touchpad_drag(
                                actions.pan_delta[0],
                                actions.pan_delta[1],
                            );
                        }
                        if actions.zoom_wheel != 0 {
                            crate::mapmouse::on_touchpad_zoom(actions.zoom_wheel);
                        }
                        if actions.cancel_pulse {
                            pulse_update = Some(None);
                        }
                        if actions.swipe_dpad != 0 {
                            pulse_update = Some(Some((
                                actions.swipe_dpad,
                                now + gi::touchpad::SWIPE_PULSE_TTL,
                            )));
                        }
                    }
                    Some(state)
                })
            };

            if let Some(next_state) = decoded
                && let Some(motors) = update_session(next_state, pulse_update)
            {
                wanted_motors = motors;
            }
        };

        if GATE.exiting() {
            if let Some(sess) = lock_registry()
                .sessions
                .iter_mut()
                .find(|s| s.conn_id == conn_id)
            {
                sess.sending_teardown = true;
            }
            if let Some(we) = &write_evt
                && buffers.out_report_bytes > 0
            {
                let release_pkt = build_teardown_packet(
                    desc.family,
                    desc.bus,
                    buffers.out_report_bytes,
                    sent_rgb.is_some(),
                );
                let _ = write_report_overlapped(handle.raw(), we.raw(), &release_pkt);
            }
        } else if let Some(we) = &write_evt {
            send_trigger_release(handle.raw(), we.raw(), desc, buffers.out_report_bytes);
        }

        tracing::info!(
            reason = exit_reason,
            controller = desc.family.label(),
            bluetooth = (desc.bus == BusKind::Bluetooth),
            "PlayStation HID controller detached"
        );
        unregister_session(conn_id);
        drop(write_evt);
        drop(read_evt);
        drop(handle);
    }

    /// Enumerates all currently present Windows HID device interface paths (UTF-16, no trailing NUL).
    fn enumerate_hid_paths() -> Vec<Vec<u16>> {
        let mut results = Vec::new();
        // SAFETY: Standard SetupAPI enumeration over our own heap buffers; handle destroyed on return.
        unsafe {
            let mut hid_guid = zeroed();
            hid::HidD_GetHidGuid(&mut hid_guid);

            let enum_flags = setupdi::DIGCF_PRESENT | setupdi::DIGCF_DEVICEINTERFACE;
            let dev_set = setupdi::SetupDiGetClassDevsW(&hid_guid, null(), null_mut(), enum_flags);
            if dev_set == win_base::INVALID_HANDLE_VALUE as isize {
                return results;
            }

            let iface_cb = size_of::<setupdi::SP_DEVICE_INTERFACE_DATA>() as u32;
            let detail_cb = size_of::<setupdi::SP_DEVICE_INTERFACE_DETAIL_DATA_W>() as u32;
            let detail_offset = offset_of!(setupdi::SP_DEVICE_INTERFACE_DETAIL_DATA_W, DevicePath);

            let mut member_idx = 0u32;
            loop {
                let mut iface_data = setupdi::SP_DEVICE_INTERFACE_DATA {
                    cbSize: iface_cb,
                    ..zeroed()
                };
                let ok = setupdi::SetupDiEnumDeviceInterfaces(
                    dev_set,
                    null(),
                    &hid_guid,
                    member_idx,
                    &mut iface_data,
                );
                if ok == 0 {
                    break;
                }
                member_idx += 1;

                let mut required_bytes = 0u32;
                let _ = setupdi::SetupDiGetDeviceInterfaceDetailW(
                    dev_set,
                    &iface_data,
                    null_mut(),
                    0,
                    &mut required_bytes,
                    null_mut(),
                );
                if (required_bytes as usize) <= detail_offset {
                    continue;
                }

                let mut backing = vec![0u64; (required_bytes as usize).div_ceil(8)];
                let detail_ptr =
                    backing.as_mut_ptr() as *mut setupdi::SP_DEVICE_INTERFACE_DETAIL_DATA_W;
                (*detail_ptr).cbSize = detail_cb;

                let got = setupdi::SetupDiGetDeviceInterfaceDetailW(
                    dev_set,
                    &iface_data,
                    detail_ptr,
                    required_bytes,
                    null_mut(),
                    null_mut(),
                );
                if got == 0 {
                    continue;
                }

                let path_start = std::ptr::addr_of!((*detail_ptr).DevicePath).cast::<u16>();
                let max_units = (required_bytes as usize - detail_offset) / 2;
                let raw_slice = std::slice::from_raw_parts(path_start, max_units);
                let len = raw_slice.iter().position(|&c| c == 0).unwrap_or(max_units);
                results.push(raw_slice[..len].to_vec());
            }

            setupdi::SetupDiDestroyDeviceInfoList(dev_set);
        }
        results
    }

    #[cfg(test)]
    mod host_tests {
        use std::time::{Duration, Instant};

        use super::{PadSession, collect_live_states, gi, remap_right_click_to_menu};

        fn pad_buttons(bits: u32) -> gi::PadState {
            gi::PadState {
                buttons: bits,
                ..Default::default()
            }
        }

        #[test]
        fn live_state_snapshot_reuses_capacity_and_expires_pulses() {
            let pressed_a = pad_buttons(gi::A);
            let origin_time = Instant::now();
            let expiry = origin_time + Duration::from_millis(80);

            let mut s1 = PadSession::create(10, 0, Vec::new(), None);
            s1.latest = Some(pressed_a);
            s1.swipe_pulse = Some((gi::UP, expiry));

            let mut s2 = PadSession::create(20, 0, Vec::new(), None);
            s2.latest = None;
            s2.swipe_pulse = Some((gi::DOWN, expiry));

            let sessions = [s1, s2];
            let mut out = Vec::with_capacity(4);
            out.push((99, gi::PadState::default()));
            let ptr_before = out.as_ptr();
            let cap_before = out.capacity();

            collect_live_states(&sessions, origin_time + Duration::from_millis(30), &mut out);
            assert_eq!(out, [(10, pad_buttons(gi::A | gi::UP))]);
            assert_eq!(out.as_ptr(), ptr_before);
            assert_eq!(out.capacity(), cap_before);

            collect_live_states(&sessions, expiry, &mut out);
            assert_eq!(out, [(10, pressed_a)]);
        }

        #[test]
        fn right_click_remap_retains_view_when_create_held() {
            let mut solo = pad_buttons(gi::VIEW);
            remap_right_click_to_menu(&mut solo, false);
            assert_eq!(solo.buttons, gi::MENU);

            let mut chord = pad_buttons(gi::VIEW);
            remap_right_click_to_menu(&mut chord, true);
            assert_eq!(chord.buttons, gi::VIEW | gi::MENU);
        }
    }
}

// === Unit tests ===

#[cfg(test)]
mod playstation_tests {
    use super::{
        BusKind, GATE, Mode, OutputCommand, Sony, TriggerPair, TriggerSetting, assign_slots,
        build_output_packet, build_teardown_packet, clear_all_effects, compute_crc32,
        compute_trigger_delta, current_lightbar_rgb, decode_bool_option, decode_hid_mode,
        decode_input_report, decode_rgb_override, decode_trigger_setting, decode_wall_rumble_flag,
        desired_triggers, encode_scalar_rumble, extract_pairing_mac, gi, identify_hid_path,
        is_ds4_dongle_unpaired, lock_effects, merge_trigger_sources, parse_bt_serial_mac, presets,
        release_trigger, set_levels,
    };

    fn pad_with_buttons(bits: u32) -> gi::PadState {
        gi::PadState {
            buttons: bits,
            ..Default::default()
        }
    }

    fn make_dualsense_usb_packet(sticks: [u8; 4], triggers: [u8; 2], buttons: [u8; 3]) -> [u8; 64] {
        let mut buf = [0u8; 64];
        buf[0] = 0x01;
        buf[1..5].copy_from_slice(&sticks);
        buf[5..7].copy_from_slice(&triggers);
        buf[8..11].copy_from_slice(&buttons);
        buf
    }

    fn centered(axis: f32) -> bool {
        axis.abs() < 0.01
    }

    #[test]
    fn sony_vendor_product_and_path_detection() {
        assert_eq!(Sony::identify(0x054C, 0x0CE6), Some(Sony::DualSense));
        assert_eq!(Sony::identify(0x054C, 0x0DF2), Some(Sony::DualSense));
        assert_eq!(Sony::identify(0x054C, 0x05C4), Some(Sony::DualShock4));
        assert_eq!(Sony::identify(0x054C, 0x09CC), Some(Sony::DualShock4));
        assert_eq!(Sony::identify(0x054C, 0x0BA0), Some(Sony::DualShock4));
        assert_eq!(Sony::identify(0x054C, 0x0268), None);
        assert_eq!(Sony::identify(0x045E, 0x0B12), None);

        let paths: &[(&str, Option<Sony>)] = &[
            (
                r"\\?\HID#VID_054C&PID_0CE6&MI_03#8&1a2b3c&0&0000#{4d1e55b2}",
                Some(Sony::DualSense),
            ),
            (
                r"\\?\hid#{00001124-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0ce6#9&0",
                Some(Sony::DualSense),
            ),
            (
                r"\\?\HID#VID_054C&PID_0DF2#7&aa&0&0000#{4d1e55b2}",
                Some(Sony::DualSense),
            ),
            (
                r"\\?\HID#VID_054C&PID_09CC#7&bb&0&0000#{4d1e55b2}",
                Some(Sony::DualShock4),
            ),
            (
                r"\\?\HID#VID_045E&PID_0B13&IG_00#7&cc&0&0000#{4d1e55b2}",
                None,
            ),
            (
                r"\\?\hid#{0000111e-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0d58#a&0",
                None,
            ),
            ("invalid-device-path", None),
        ];
        for &(path, expected) in paths {
            assert_eq!(identify_hid_path(path), expected, "path={path}");
        }
    }

    #[test]
    fn slot_assignment_respects_modes_and_preserves_affinity() {
        let (p_a, p_b, p_x, p_y) = (
            pad_with_buttons(gi::A),
            pad_with_buttons(gi::B),
            pad_with_buttons(gi::X),
            pad_with_buttons(gi::Y),
        );
        let empty = [None; gi::PADS];
        let mut owners = [None; gi::PADS];

        assert_eq!(
            assign_slots(Mode::Auto, empty, &mut owners, || vec![(1, p_a)])[0],
            Some(p_a)
        );
        let xinput_slot2 = [None, None, Some(p_y), None];
        assert_eq!(
            assign_slots(Mode::Auto, xinput_slot2, &mut owners, || {
                panic!("HID callback must not run in Auto when XInput is present")
            }),
            xinput_slot2
        );
        assert_eq!(
            assign_slots(Mode::Off, empty, &mut owners, || {
                panic!("HID callback must not run in Off mode")
            }),
            empty
        );

        let xinput_slot1 = [None, Some(p_x), None, None];
        owners = [None; gi::PADS];
        assert_eq!(
            assign_slots(Mode::Both, xinput_slot1, &mut owners, || {
                vec![(11, p_a), (22, p_b)]
            }),
            [Some(p_a), Some(p_x), Some(p_b), None]
        );
        assert_eq!(
            assign_slots(Mode::Both, xinput_slot1, &mut owners, || vec![(22, p_b)]),
            [None, Some(p_x), Some(p_b), None]
        );
        assert_eq!(
            assign_slots(Mode::Both, xinput_slot1, &mut owners, || {
                vec![(22, p_b), (33, p_a)]
            }),
            [Some(p_a), Some(p_x), Some(p_b), None]
        );
    }

    #[test]
    fn dualsense_usb_and_bluetooth_input_decoding() {
        let usb = make_dualsense_usb_packet([0, 0, 128, 128], [255, 0], [0x20 | 5, 0x22, 0]);
        let decoded_usb = decode_input_report(Sony::DualSense, &usb, BusKind::Usb).unwrap();
        assert_eq!(
            decoded_usb.buttons,
            gi::A | gi::RIGHT_SHOULDER | gi::MENU | gi::DOWN | gi::LEFT
        );
        assert_eq!((decoded_usb.left_x, decoded_usb.left_y), (-1.0, 1.0));
        assert!(centered(decoded_usb.right_x) && centered(decoded_usb.right_y));
        assert_eq!(
            (decoded_usb.left_trigger, decoded_usb.right_trigger),
            (1.0, 0.0)
        );

        let usb_ref = make_dualsense_usb_packet([255, 255, 0, 255], [0, 128], [0x88, 0x40, 0x02]);
        let mut bt_full = vec![0x31u8, 0x00];
        bt_full.extend_from_slice(&usb_ref[1..]);
        bt_full.resize(78, 0);
        let decoded_bt =
            decode_input_report(Sony::DualSense, &bt_full, BusKind::Bluetooth).unwrap();
        assert_eq!(
            decoded_bt,
            decode_input_report(Sony::DualSense, &usb_ref, BusKind::Usb).unwrap()
        );
        assert_eq!(decoded_bt.buttons, gi::Y | gi::LEFT_STICK | gi::VIEW);
        let axes = [
            decoded_bt.left_x,
            decoded_bt.left_y,
            decoded_bt.right_x,
            decoded_bt.right_y,
        ];
        assert_eq!(axes, [1.0, -1.0, -1.0, -1.0]);
        assert_eq!(
            decode_input_report(Sony::DualSense, &bt_full, BusKind::Usb),
            None
        );

        let bt_short = [0x01, 128, 128, 128, 128, 0x10, 0x01, 0x02, 128, 255];
        let decoded_short =
            decode_input_report(Sony::DualSense, &bt_short, BusKind::Bluetooth).unwrap();
        assert_eq!(
            decoded_short.buttons,
            gi::X | gi::UP | gi::LEFT_SHOULDER | gi::VIEW
        );
        assert!((decoded_short.left_trigger - 0.5).abs() < 0.01);
        assert_eq!(decoded_short.right_trigger, 1.0);
    }

    #[test]
    fn dualshock4_usb_bluetooth_and_dongle_decoding() {
        let mut ds4_usb = [0u8; 64];
        ds4_usb[0] = 0x01;
        ds4_usb[1..5].copy_from_slice(&[128, 128, 255, 0]);
        ds4_usb[5] = 0x40 | 2;
        ds4_usb[6] = 0x10 | 0x80;
        ds4_usb[7] = 0x02;
        ds4_usb[8] = 0;
        ds4_usb[9] = 255;

        let state = decode_input_report(Sony::DualShock4, &ds4_usb, BusKind::Usb).unwrap();
        let expected_bits = gi::B | gi::RIGHT | gi::VIEW | gi::RIGHT_STICK;
        assert_eq!(state.buttons, expected_bits);
        assert_eq!(
            [state.right_x, state.right_y, state.right_trigger],
            [1.0, 1.0, 1.0]
        );
        assert!(centered(state.left_x) && centered(state.left_y) && state.left_trigger == 0.0);

        assert_eq!(
            decode_input_report(Sony::DualShock4, &ds4_usb[..10], BusKind::Bluetooth),
            Some(state)
        );
        let mut ds4_bt = vec![0x11u8, 0xC0, 0x00];
        ds4_bt.extend_from_slice(&ds4_usb[1..]);
        ds4_bt.resize(547, 0);
        assert_eq!(
            decode_input_report(Sony::DualShock4, &ds4_bt, BusKind::Bluetooth),
            Some(state)
        );

        assert_eq!(
            decode_input_report(Sony::DualShock4, &[0x05, 0, 0], BusKind::Usb),
            None
        );
        assert_eq!(
            decode_input_report(Sony::DualShock4, &ds4_usb[..9], BusKind::Usb),
            None
        );
        assert_eq!(
            decode_input_report(Sony::DualSense, &[], BusKind::Usb),
            None
        );
        assert_eq!(
            decode_input_report(Sony::DualSense, &ds4_bt, BusKind::Bluetooth),
            None
        );
        assert_eq!(
            decode_input_report(Sony::DualShock4, &[0x31; 78], BusKind::Bluetooth),
            None
        );

        assert!(!is_ds4_dongle_unpaired(&ds4_usb));
        ds4_usb[31] = 0x04;
        assert!(is_ds4_dongle_unpaired(&ds4_usb));
        assert!(!is_ds4_dongle_unpaired(&ds4_usb[..32]));
    }

    #[test]
    fn mac_extraction_and_ieee_crc32_vectors() {
        let mut feat = [0u8; 16];
        feat[0] = 0x09;
        feat[1..7].copy_from_slice(&[0x10, 0x20, 0x30, 0x40, 0x50, 0x60]);
        assert_eq!(
            extract_pairing_mac(&feat),
            Some([0x10, 0x20, 0x30, 0x40, 0x50, 0x60])
        );
        assert_eq!(extract_pairing_mac(&[0x09]), None);
        assert_eq!(extract_pairing_mac(&[0x09, 0, 0, 0, 0, 0, 0]), None);

        let expected = Some([0x56, 0x34, 0x12, 0xEF, 0xCD, 0xAB]);
        assert_eq!(parse_bt_serial_mac("abcdef123456"), expected);
        assert_eq!(parse_bt_serial_mac("AB:CD:EF:12:34:56"), expected);
        assert_eq!(parse_bt_serial_mac("ab-cd-ef-12-34-56"), expected);
        assert_eq!(parse_bt_serial_mac("000000000000"), None);
        assert_eq!(parse_bt_serial_mac("abcdef12345"), None);
        assert_eq!(parse_bt_serial_mac("abcdef1234567"), None);
        assert_eq!(parse_bt_serial_mac("Wireless Controller"), None);
        assert_eq!(parse_bt_serial_mac(""), None);

        assert_eq!(compute_crc32(&[b"1234", b"56789"]), 0xCBF4_3926);
    }

    #[test]
    fn output_packets_encode_motors_triggers_lightbar_and_bt_crc() {
        let make_pkt = |dev, bus, len, low, high, pair, rgb| {
            let cmd = OutputCommand {
                low_motor: low,
                high_motor: high,
                trigger_pair: pair,
                led_rgb: rgb,
            };
            build_output_packet(dev, bus, len, cmd)
        };

        let ds = Sony::DualSense;
        let ds_usb = make_pkt(
            ds,
            BusKind::Usb,
            48,
            0xFF00,
            0x8000,
            TriggerPair::empty(),
            None,
        );
        assert_eq!(ds_usb.len(), 48);
        assert_eq!(&ds_usb[..5], &[0x02, 0x03, 0x00, 0x80, 0xFF]);

        let ds4_usb = make_pkt(
            Sony::DualShock4,
            BusKind::Usb,
            32,
            0x1000,
            0x2000,
            TriggerPair::empty(),
            None,
        );
        assert_eq!(ds4_usb.len(), 32);
        assert_eq!(&ds4_usb[..6], &[0x05, 0x01, 0x00, 0x00, 0x20, 0x10]);

        for family in [ds, Sony::DualShock4] {
            for len in [78usize, 547] {
                let pkt = make_pkt(
                    family,
                    BusKind::Bluetooth,
                    len,
                    0xFFFF,
                    0,
                    TriggerPair::empty(),
                    None,
                );
                assert_eq!(pkt.len(), len);
                let crc = compute_crc32(&[&[0xA2], &pkt[..74]]);
                assert_eq!(&pkt[74..78], &crc.to_le_bytes());
                assert!(pkt[78..].iter().all(|&b| b == 0));
            }
        }

        let r2_sample = [0x06, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let l2_sample = [0x03, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
        let trig = TriggerPair::from_sides(l2_sample, r2_sample);

        let ds_trig_usb = make_pkt(ds, BusKind::Usb, 48, 0, 0, trig, Some(presets::RGB_MAGENTA));
        assert_eq!(ds_trig_usb[1], 0x0F);
        assert_eq!(ds_trig_usb[2] & 0x04, 0x04);
        assert_eq!(&ds_trig_usb[11..22], &trig.r2_bytes);
        assert_eq!(&ds_trig_usb[22..33], &trig.l2_bytes);
        assert_eq!(&ds_trig_usb[45..48], &presets::RGB_MAGENTA);

        let ds_trig_bt = make_pkt(
            ds,
            BusKind::Bluetooth,
            547,
            0,
            0,
            trig,
            Some(presets::RGB_RED),
        );
        assert_eq!(ds_trig_bt[3], 0x0F);
        assert_eq!(ds_trig_bt[4] & 0x04, 0x04);
        assert_eq!(&ds_trig_bt[13..24], &trig.r2_bytes);
        assert_eq!(&ds_trig_bt[24..35], &trig.l2_bytes);
        assert_eq!(&ds_trig_bt[47..50], &presets::RGB_RED);

        let ds4_rgb_usb = make_pkt(
            Sony::DualShock4,
            BusKind::Usb,
            32,
            0x8000,
            0x4000,
            trig,
            Some(presets::RGB_MAGENTA),
        );
        assert_eq!(ds4_rgb_usb[1], 0x03);
        assert_eq!((ds4_rgb_usb[4], ds4_rgb_usb[5]), (0x40, 0x80));
        assert_eq!(&ds4_rgb_usb[6..9], &presets::RGB_MAGENTA);

        let ds4_rgb_bt = make_pkt(
            Sony::DualShock4,
            BusKind::Bluetooth,
            547,
            0x2000,
            0x1000,
            TriggerPair::empty(),
            Some(presets::RGB_RED),
        );
        assert_eq!(&ds4_rgb_bt[..4], &[0x11, 0xC0, 0x00, 0x03]);
        assert_eq!((ds4_rgb_bt[6], ds4_rgb_bt[7]), (0x10, 0x20));
        assert_eq!(&ds4_rgb_bt[8..11], &presets::RGB_RED);

        let td_usb = build_teardown_packet(Sony::DualSense, BusKind::Usb, 48, false);
        assert_eq!(td_usb[1], 0x0F);
        assert_eq!(td_usb[2] & 0x04, 0);
        assert_eq!(&td_usb[11..22], &release_trigger());
        assert_eq!(&td_usb[22..33], &release_trigger());

        let td_bt = build_teardown_packet(Sony::DualSense, BusKind::Bluetooth, 547, true);
        assert_eq!(td_bt[3], 0x0F);
        assert_eq!(td_bt[4] & 0x04, 0x04);
        assert_eq!(&td_bt[47..50], &presets::RGB_DEFAULT_BLUE);
        let td_crc = compute_crc32(&[&[0xA2], &td_bt[..74]]);
        assert_eq!(&td_bt[74..78], &td_crc.to_le_bytes());

        let td_ds4 = build_teardown_packet(Sony::DualShock4, BusKind::Usb, 32, true);
        assert_eq!(td_ds4[1], 0x03);
        assert_eq!((td_ds4[4], td_ds4[5]), (0, 0));
        assert_eq!(&td_ds4[6..9], &presets::RGB_DEFAULT_BLUE);
    }

    #[test]
    fn adaptive_trigger_curves_blending_and_release_transitions() {
        let curve = presets::feedback_curve([1, 1, 1, 1, 1, 1, 1, 1, 2, 1]);
        assert_eq!(curve[0], 0x21);
        assert_eq!(&curve[1..3], &[0xFF, 0x03]);
        let bits = u32::from_le_bytes(curve[3..7].try_into().unwrap());
        assert_eq!((bits >> 24) & 0x7, 1);
        assert_eq!((bits >> 21) & 0x7, 0);

        let brake_pkt = presets::feedback_curve(presets::HEAVY_BRAKE_CURVE);
        assert_eq!(&brake_pkt[..3], &[0x21, 0xF8, 0x03]);
        assert_eq!(presets::feedback_curve([0; 10]), release_trigger());

        let full_vib = encode_scalar_rumble(1.0, false);
        assert_eq!(full_vib[0], 0x26);
        assert_eq!(&full_vib[1..3], &[0xFF, 0x03]);
        assert_eq!(&full_vib[3..7], &[0xFF, 0xFF, 0xFF, 0x3F]);
        assert_eq!(full_vib[9], 80);

        let full_wall = encode_scalar_rumble(1.0, true);
        assert_eq!(full_wall[0], 0x21);
        assert_eq!(full_wall[9], 0);

        assert_eq!(encode_scalar_rumble(0.0, false), [0u8; 11]);
        assert_eq!(encode_scalar_rumble(0.05, false), [0u8; 11]);
        assert_eq!(encode_scalar_rumble(0.05, true), [0u8; 11]);

        let mut right_snap = [0u8; 11];
        right_snap[..4].copy_from_slice(&[0x25, 0x44, 0x00, 0x07]);
        let title_side = TriggerPair::from_sides([0; 11], right_snap);
        let rumble_both = TriggerPair::from_sides(full_vib, full_vib);
        let blended = merge_trigger_sources(title_side, rumble_both);
        assert_eq!(blended.l2_bytes, full_vib);
        assert_eq!(blended.r2_bytes, right_snap);

        let delta = compute_trigger_delta(blended, TriggerPair::empty());
        assert_eq!(delta.l2_bytes, release_trigger());
        assert_eq!(delta.r2_bytes, release_trigger());
        let idle_delta = compute_trigger_delta(TriggerPair::release_both(), TriggerPair::empty());
        assert_eq!(idle_delta, TriggerPair::empty());
    }

    #[test]
    fn env_and_lightbar_parsers_cover_aliases_and_whitespace() {
        assert_eq!(decode_trigger_setting(None), TriggerSetting::OnAttach);
        assert_eq!(decode_trigger_setting(Some("  ")), TriggerSetting::OnAttach);
        assert_eq!(decode_trigger_setting(Some("0")), TriggerSetting::Disabled);
        assert_eq!(
            decode_trigger_setting(Some(" OFF ")),
            TriggerSetting::Disabled
        );
        assert_eq!(
            decode_trigger_setting(Some("false")),
            TriggerSetting::Disabled
        );
        assert_eq!(decode_trigger_setting(Some("1 ")), TriggerSetting::AlwaysOn);
        assert_eq!(
            decode_trigger_setting(Some(" TRUE ")),
            TriggerSetting::AlwaysOn
        );
        assert_eq!(
            decode_trigger_setting(Some("2")),
            TriggerSetting::DiagnosticWall
        );
        assert_eq!(
            decode_trigger_setting(Some(" 3 ")),
            TriggerSetting::PresetPreview
        );

        assert_eq!(decode_hid_mode(None), Mode::Auto);
        assert_eq!(decode_hid_mode(Some("0")), Mode::Off);
        assert_eq!(decode_hid_mode(Some(" no ")), Mode::Off);
        assert_eq!(decode_hid_mode(Some("1 ")), Mode::Both);

        assert!(decode_bool_option(Some("yes")));
        assert!(decode_bool_option(Some(" 1 ")));
        assert!(!decode_bool_option(Some("0")));
        assert!(!decode_bool_option(None));

        assert!(decode_wall_rumble_flag(Some(" WALL ")));
        assert!(!decode_wall_rumble_flag(Some("vibrate")));
        assert!(!decode_wall_rumble_flag(None));

        assert_eq!(decode_rgb_override("off"), Some([0, 0, 0]));
        assert_eq!(decode_rgb_override(" OFF "), Some([0, 0, 0]));
        assert_eq!(decode_rgb_override("#FF0080"), Some([0xFF, 0x00, 0x80]));
        assert_eq!(decode_rgb_override("red "), Some(presets::RGB_RED));
        assert_eq!(decode_rgb_override("orange"), Some(presets::RGB_AMBER));
        assert_eq!(decode_rgb_override("pink"), Some(presets::RGB_MAGENTA));
        assert_eq!(decode_rgb_override("white"), Some(presets::RGB_WHITE));
        assert_eq!(decode_rgb_override("not-a-color"), None);
    }

    #[cfg(windows)]
    #[test]
    fn shutdown_and_detach_are_idempotent_and_wake_promptly() {
        use std::sync::Mutex;
        use std::time::{Duration, Instant};

        use super::{stop_rumble, sync_loader_hooks, win_hid};

        static TEST_LOCK: Mutex<()> = Mutex::new(());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        struct ResetOnDrop;
        impl Drop for ResetOnDrop {
            fn drop(&mut self) {
                GATE.set_exiting(false);
                GATE.set_attached(false);
                sync_loader_hooks();
                clear_all_effects();
                gi::haptics::reset_test_state();
            }
        }
        let _reset = ResetOnDrop;

        gi::shutdown();
        gi::shutdown();
        assert!(!gi::stop_playstation_rumble());
        assert!(!gi::haptics::worker_is_active_for_test());
        assert_eq!(desired_triggers(), TriggerPair::empty());

        GATE.set_exiting(false);
        gi::haptics::reset_test_state();

        let snap =
            gi::ps5_trigger::synthesize_packet(gi::ps5_trigger::TriggerEffect::SectionSnap {
                begin_zone: 2,
                release_zone: 6,
                force: 8,
            });
        let live = TriggerPair::from_sides([0; 11], snap);
        win_hid::insert_mock_session(5101, true);
        {
            let mut eff = lock_effects();
            eff.title_triggers = live;
            eff.title_rgb = Some(presets::RGB_RED);
        }
        assert_eq!(desired_triggers(), live);
        assert_eq!(current_lightbar_rgb(), Some(presets::RGB_RED));

        win_hid::unregister_session(5101);
        assert!(!GATE.attached());
        assert_eq!(desired_triggers(), TriggerPair::empty());
        assert_eq!(current_lightbar_rgb(), None);
        assert_eq!(
            compute_trigger_delta(live, desired_triggers()).r2_bytes,
            release_trigger()
        );

        GATE.set_exiting(false);
        gi::haptics::reset_test_state();
        win_hid::insert_mock_session(5102, true);
        lock_effects().title_triggers = live;

        let releaser = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(16));
            win_hid::unregister_session(5102);
        });
        let start = Instant::now();
        assert!(stop_rumble());
        assert!(start.elapsed() < Duration::from_millis(200));
        releaser.join().unwrap();

        assert!(!stop_rumble());
        set_levels(1.0, 1.0);
        assert_eq!(desired_triggers(), TriggerPair::empty());
    }
}
