//! PlayStation pads read straight from HID: the PS4's DualShock 4 (both
//! revisions and Sony's wireless adapter) and the PS5's DualSense and
//! DualSense Edge. They are not XInput devices, so without a remapper (Steam
//! Input, DS4Windows) XInput never lists them. Reports can be USB or
//! Bluetooth. A scan thread looks for new pads every [`SCAN`]; each pad has a
//! reader thread that keeps its latest state until the pad goes away, and
//! sends the pad the motor speeds the title last asked for. By default XInput
//! has priority over HID, since a remapper can present the same pad twice.
//!
//! Unless explicitly disabled with `PEGASUS_DS_TRIGGERS=0`, connecting a
//! PlayStation controller automatically activates PS5 adaptive-trigger
//! forwarding, dynamic title lightbar colours, the R2 vehicle notch, and the
//! PS5 rumble split curve.
//!
//! The DualShock 4 reading and the rumble reports (both pads, with the CRC
//! that Bluetooth output reports carry) are ported from
//! FrancescoGelosoEterea/VIscosity, commit d8db7a0 (`gameinput/hid.rs`, by
//! marquezini), GPL-3.0 like this crate. Its report layouts are the ones
//! Linux's `hid-playstation` and `hid-sony` drivers read and write. This
//! reader opens Sony's pads only; other HID pads are [`super::generic`]'s.

use super::PadState;
use super::{A, B, DOWN, LEFT, RIGHT, UP, X, Y};
use super::{LEFT_SHOULDER, LEFT_STICK, MENU, RIGHT_SHOULDER, RIGHT_STICK, VIEW};

const SONY: u16 = 0x054C;
/// The DualShock 4 wireless adapter: a USB device that sends the USB
/// reports of the pad paired with it, and reports while no pad is.
const DONGLE: u16 = 0x0BA0;

/// The pads we read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sony {
    DualShock4,
    DualSense,
}

impl Sony {
    /// The pad with this vendor and product id, `None` for anything else.
    pub(super) fn of(vendor: u16, product: u16) -> Option<Sony> {
        match (vendor, product) {
            // Both revisions, and the wireless adapter.
            (SONY, 0x05C4 | 0x09CC | DONGLE) => Some(Sony::DualShock4),
            // DualSense and DualSense Edge.
            (SONY, 0x0CE6 | 0x0DF2) => Some(Sony::DualSense),
            _ => None,
        }
    }

    /// The calibration feature report: asking for it switches a pad on
    /// Bluetooth from its short reports to the full ones.
    #[cfg(windows)]
    fn full_reports_feature(self) -> u8 {
        match self {
            Sony::DualShock4 => 0x02,
            Sony::DualSense => 0x05,
        }
    }

    /// The feature report with the pad's Bluetooth address at 1..7: the
    /// DualSense's on both transports, the DualShock 4's over USB only.
    #[cfg(windows)]
    fn pairing_feature(self) -> u8 {
        match self {
            Sony::DualShock4 => 0x12,
            Sony::DualSense => 0x09,
        }
    }

    #[cfg(windows)]
    fn display_name(self) -> &'static str {
        match self {
            Sony::DualShock4 => "DualShock 4",
            Sony::DualSense => "DualSense",
        }
    }
}

/// One DualSense adaptive-trigger effect: the eleven bytes Sony's output
/// report carries (mode, then ten parameters).
pub(super) type Trigger = [u8; 11];

/// The latest effect on each trigger. Zero mode means no active effect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Triggers {
    pub left: Trigger,
    pub right: Trigger,
}

/// Real adaptive-trigger & lightbar presets as the title's PlayStation version sets them
/// (its control settings), for the 1.0.2.1 build.
pub(super) mod title_presets {
    use super::{Trigger, encode_multi_position};

    /// 10-zone `Strength` curves (`0` = disabled, `1..=8` = resistance level).
    pub const RIFLE_SHOTGUN_SNIPER: [u8; 10] = [1, 1, 1, 1, 1, 1, 1, 2, 2, 1];
    pub const VEH_BRAKE_HEAVY: [u8; 10] = [0, 0, 0, 2, 3, 5, 5, 3, 2, 2];

    /// Lightbar RGB colors from `<Category>lightEffects</Category>`.
    pub const LIGHTBAR_MAGENTA: [u8; 3] = [0xF3, 0x30, 0xD9];
    pub const LIGHTBAR_RED: [u8; 3] = [0xFF, 0x00, 0x00];
    pub const LIGHTBAR_AMBER: [u8; 3] = [0x94, 0x4F, 0x00];
    pub const LIGHTBAR_WHITE: [u8; 3] = [0xFF, 0xFF, 0xFF];

    pub fn resistance(strengths: [u8; 10]) -> Trigger {
        encode_multi_position(0x21, strengths, 0)
    }
}

/// Hardware triggers helper constructors.
impl Triggers {
    /// The effect for each side, left first.
    const fn pair(left: Trigger, right: Trigger) -> Self {
        Self { left, right }
    }

    const fn zeroed() -> Self {
        Self::pair([0; 11], [0; 11])
    }

    const fn both_off() -> Self {
        Self::pair(effect_off(), effect_off())
    }
}

/// Parsed operating mode for `PEGASUS_DS_TRIGGERS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TriggerPolicy {
    Inactive,
    AutoAttach,
    Forced,
    FixedTest,
    PresetDemo,
}

fn is_disabled_token(token: &str) -> bool {
    token == "0"
        || token.eq_ignore_ascii_case("off")
        || token.eq_ignore_ascii_case("false")
        || token.eq_ignore_ascii_case("no")
}

fn is_enabled_token(token: &str) -> bool {
    token == "1"
        || token.eq_ignore_ascii_case("on")
        || token.eq_ignore_ascii_case("true")
        || token.eq_ignore_ascii_case("yes")
}

fn parse_trigger_policy(raw: Option<&str>) -> TriggerPolicy {
    let trimmed = match raw {
        Some(text) => text.trim(),
        None => return TriggerPolicy::AutoAttach,
    };
    if trimmed.is_empty() {
        return TriggerPolicy::AutoAttach;
    }
    if is_disabled_token(trimmed) {
        return TriggerPolicy::Inactive;
    }
    if is_enabled_token(trimmed) {
        return TriggerPolicy::Forced;
    }
    match trimmed {
        "2" => TriggerPolicy::FixedTest,
        "3" => TriggerPolicy::PresetDemo,
        _ => TriggerPolicy::AutoAttach,
    }
}

fn active_trigger_policy() -> TriggerPolicy {
    static POLICY: std::sync::LazyLock<TriggerPolicy> = std::sync::LazyLock::new(|| {
        parse_trigger_policy(
            pegasus_core::env::var("PEGASUS_DS_TRIGGERS")
                .ok()
                .as_deref(),
        )
    });
    *POLICY
}

/// Parses a whitespace-trimmed boolean switch (`1`, `on`, `true`, `yes`).
fn parse_bool_flag(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(is_enabled_token)
}

pub(super) fn env_flag(key: &str) -> bool {
    parse_bool_flag(pegasus_core::env::var(key).ok().as_deref())
}

/// Coordinates PlayStation controller attachment state and orderly process-exit release.
struct PadLifecycle {
    attached: std::sync::atomic::AtomicBool,
    shutting_down: std::sync::atomic::AtomicBool,
}

impl PadLifecycle {
    const fn new() -> Self {
        Self {
            attached: std::sync::atomic::AtomicBool::new(false),
            shutting_down: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn is_attached(&self) -> bool {
        self.attached.load(std::sync::atomic::Ordering::Acquire)
    }

    fn set_attached(&self, connected: bool) {
        self.attached
            .store(connected, std::sync::atomic::Ordering::Release);
    }

    fn swap_attached(&self, connected: bool) -> bool {
        self.attached
            .swap(connected, std::sync::atomic::Ordering::AcqRel)
    }

    fn is_shutting_down(&self) -> bool {
        self.shutting_down
            .load(std::sync::atomic::Ordering::Acquire)
    }

    fn set_shutting_down(&self, exiting: bool) {
        self.shutting_down
            .store(exiting, std::sync::atomic::Ordering::Release);
    }
}

static LIFECYCLE: PadLifecycle = PadLifecycle::new();

/// True when the startup trigger, R2 vehicle notch, and PS5 rumble curve hooks
/// should be armed (active immediately if a controller is present or forced, or
/// held in standby until hotplug).
#[inline]
pub(super) fn trigger_hooks_wanted() -> bool {
    match active_trigger_policy() {
        TriggerPolicy::Inactive => false,
        TriggerPolicy::Forced | TriggerPolicy::FixedTest | TriggerPolicy::PresetDemo => true,
        TriggerPolicy::AutoAttach => {
            #[cfg(windows)]
            {
                !matches!(mode(), Mode::Off)
            }
            #[cfg(not(windows))]
            {
                false
            }
        }
    }
}

/// Active DualSense effect routing gate:
/// - `PEGASUS_DS_TRIGGERS=0`: disables adaptive triggers, title lightbar, R2 notch, and PS5 rumble.
/// - `PEGASUS_DS_TRIGGERS=1` (or automatic when any PlayStation pad is attached): forwards title effects.
/// - `PEGASUS_DS_TRIGGERS=2`: fixed strong feedback test on both triggers.
/// - `PEGASUS_DS_TRIGGERS=3`: the title's PlayStation preset demo (left = brake curve, right = rifle break).
pub(super) fn enabled() -> bool {
    match active_trigger_policy() {
        TriggerPolicy::Inactive => false,
        TriggerPolicy::Forced | TriggerPolicy::FixedTest | TriggerPolicy::PresetDemo => true,
        TriggerPolicy::AutoAttach => {
            #[cfg(windows)]
            {
                !matches!(mode(), Mode::Off) && LIFECYCLE.is_attached()
            }
            #[cfg(not(windows))]
            {
                false
            }
        }
    }
}

#[cfg(windows)]
fn propagate_hook_state() {
    let active_now = enabled();
    pegasus_loader::vehicle_notch::set_active(active_now);
    pegasus_loader::ps5_rumble::set_active(active_now);
}

fn reset_effect_bank() {
    EFFECTS.clear_all();
}

/// Optional DualSense lightbar override via `PEGASUS_DS_LIGHTBAR`
/// (`#RRGGBB`, `RRGGBB`, `red`, `amber`, `magenta`, `white`).
pub(super) fn configured_lightbar() -> Option<[u8; 3]> {
    static LIGHTBAR: std::sync::LazyLock<Option<[u8; 3]>> = std::sync::LazyLock::new(|| {
        let raw = pegasus_core::env::var("PEGASUS_DS_LIGHTBAR").ok()?;
        parse_lightbar_color(&raw)
    });
    *LIGHTBAR
}

fn parse_lightbar_color(raw: &str) -> Option<[u8; 3]> {
    let s = raw.trim();
    // "off" darkens the bar; names map to the title's own preset colours.
    let named = |name: &str| s.eq_ignore_ascii_case(name);
    if named("off") {
        return Some([0; 3]);
    }
    if named("red") {
        return Some(title_presets::LIGHTBAR_RED);
    }
    if named("amber") || named("orange") {
        return Some(title_presets::LIGHTBAR_AMBER);
    }
    if named("magenta") || named("pink") {
        return Some(title_presets::LIGHTBAR_MAGENTA);
    }
    if named("white") {
        return Some(title_presets::LIGHTBAR_WHITE);
    }
    let hex = s.strip_prefix('#').unwrap_or(s);
    if hex.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some([r, g, b])
}

/// A strong vibration on both triggers: full force on every zone. It stays
/// until the process ends, so a pad that takes it is easy to tell from one
/// that does not.
fn test_effect() -> Triggers {
    let both = zone_effect(0x21, 7, 0);
    Triggers::pair(both, both)
}

/// Sends real the title's own PlayStation presets (left = heavy brake curve, right = rifle break).
fn title_demo_effect() -> Triggers {
    let left_curve = title_presets::resistance(title_presets::VEH_BRAKE_HEAVY);
    let right_curve = title_presets::resistance(title_presets::RIFLE_SHOTGUN_SNIPER);
    Triggers::pair(left_curve, right_curve)
}

/// Cleanly disables an adaptive trigger motor (DualSense mode `0x05`).
pub(super) const fn effect_off() -> Trigger {
    [0x05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

/// Encodes a 10-zone `Strength` array (`0` = zone inactive, `1..=8` = force)
/// into DualSense's 11-byte multi-position payload (`0x21` Feedback,
/// `0x25` Weapon, or `0x26` Vibration with `frequency_hz` at byte 9).
pub(super) fn encode_multi_position(mode: u8, strengths: [u8; 10], frequency_hz: u8) -> Trigger {
    let mut effect = [0u8; 11];
    let mut mask = 0u16;
    let mut packed = 0u32;
    // Zones at strength 0 stay out of the mask and the packed forces.
    let used = strengths
        .iter()
        .enumerate()
        .filter(|&(_, &strength)| strength != 0);
    for (zone, &strength) in used {
        mask |= 1u16 << zone;
        let force = u32::from(strength.min(8) - 1);
        packed |= force << (3 * zone);
    }
    if mask == 0 {
        return effect_off();
    }
    effect[0] = mode;
    effect[1] = (mask & 0xFF) as u8;
    effect[2] = ((mask >> 8) & 0x03) as u8;
    effect[3..7].copy_from_slice(&packed.to_le_bytes());
    effect[9] = frequency_hz;
    effect
}

/// Sony's uniform zone-bitmask form across all 10 zones (`force` in `0..=7`).
fn zone_effect(mode: u8, force: u8, frequency: u8) -> Trigger {
    let mut effect = [0u8; 11];
    effect[0] = mode;
    effect[1] = 0xFF; // zones 0..7
    effect[2] = 0x03; // zones 8..9
    let force = u32::from(force.min(7));
    let mut bits = 0u32;
    for zone in 0..10 {
        bits |= force << (3 * zone);
    }
    effect[3..7].copy_from_slice(&bits.to_le_bytes());
    effect[9] = frequency;
    effect
}

/// Thread-safe holder for title-issued adaptive triggers, GameInput rumble fallback
/// trigger payloads, and dynamic title lightbar RGB state.
struct EffectBank {
    title_triggers: std::sync::Mutex<Triggers>,
    rumble_triggers: std::sync::Mutex<Triggers>,
    title_rgb: std::sync::Mutex<Option<[u8; 3]>>,
}

impl EffectBank {
    const fn new() -> Self {
        let zero = Triggers::pair([0; 11], [0; 11]);
        Self {
            title_triggers: std::sync::Mutex::new(zero),
            rumble_triggers: std::sync::Mutex::new(zero),
            title_rgb: std::sync::Mutex::new(None),
        }
    }

    fn guard<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        m.lock().unwrap_or_else(|poison| poison.into_inner())
    }

    fn load_title_triggers(&self) -> Triggers {
        *Self::guard(&self.title_triggers)
    }

    fn store_title_triggers(&self, next: Triggers) {
        *Self::guard(&self.title_triggers) = next;
    }

    fn load_rumble_triggers(&self) -> Triggers {
        *Self::guard(&self.rumble_triggers)
    }

    fn store_rumble_triggers(&self, next: Triggers) {
        *Self::guard(&self.rumble_triggers) = next;
    }

    fn load_title_rgb(&self) -> Option<[u8; 3]> {
        *Self::guard(&self.title_rgb)
    }

    fn store_title_rgb(&self, rgb: Option<[u8; 3]>) {
        *Self::guard(&self.title_rgb) = rgb;
    }

    fn clear_all(&self) {
        self.store_title_triggers(Triggers::default());
        self.store_rumble_triggers(Triggers::default());
        self.store_title_rgb(None);
    }
}

static EFFECTS: EffectBank = EffectBank::new();

/// The effects to send: the title's own effects (from the hook) when it
/// built any this frame, otherwise the trigger levels GameInput's
/// `SetRumble` carries.
pub(super) fn triggers() -> Triggers {
    if LIFECYCLE.is_shutting_down() || !enabled() {
        return Triggers::zeroed();
    }
    match active_trigger_policy() {
        TriggerPolicy::FixedTest => return test_effect(),
        TriggerPolicy::PresetDemo => return title_demo_effect(),
        _ => {}
    }
    blend_trigger_sources(
        EFFECTS.load_title_triggers(),
        EFFECTS.load_rumble_triggers(),
    )
}

/// Blends title-authored trigger effects with fallback `SetRumble` levels
/// independently per side so an effect on R2 never masks trigger vibration on L2.
fn blend_trigger_sources(title: Triggers, fallback: Triggers) -> Triggers {
    let select = |primary: Trigger, secondary: Trigger| -> Trigger {
        if primary[0] != 0 { primary } else { secondary }
    };
    let left = select(title.left, fallback.left);
    let right = select(title.right, fallback.right);
    Triggers { left, right }
}

/// Resolves the hardware report triggers from the previous sent state and the
/// newly desired state: if a previously active trigger (`mode != 0 && mode != 0x05`)
/// drops to zero, emit `effect_off()` (`0x05`) so the hardware releases it.
pub(super) fn resolve_trigger_transition(sent: Triggers, wanted: Triggers) -> Triggers {
    let transition = |prev: Trigger, next: Trigger| -> Trigger {
        if next[0] != 0 {
            next
        } else if prev[0] != 0 && prev[0] != 0x05 {
            effect_off()
        } else {
            [0u8; 11]
        }
    };
    let next_left = transition(sent.left, wanted.left);
    let next_right = transition(sent.right, wanted.right);
    Triggers::pair(next_left, next_right)
}

/// The title's trigger levels from `SetRumble` (`params[2]`, `params[3]`).
pub(super) fn set_levels(left: f32, right: f32) {
    if LIFECYCLE.is_shutting_down() {
        return;
    }
    let next = Triggers::pair(vibration(left), vibration(right));
    EFFECTS.store_rumble_triggers(next);
}

fn parse_wall_rumble_override(raw: Option<&str>) -> bool {
    raw.is_some_and(|val| val.trim().eq_ignore_ascii_case("wall"))
}

fn wall_rumble_enabled() -> bool {
    static WALL_MODE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        parse_wall_rumble_override(
            pegasus_core::env::var("PEGASUS_DS_TRIGGER_RUMBLE")
                .ok()
                .as_deref(),
        )
    });
    *WALL_MODE
}

/// Maps a scalar trigger rumble level (`0.0..=1.0`) to DualSense adaptive-trigger
/// vibration (`0x26`) with dynamic frequency (`28..=80` Hz), or `0x21` rigid wall
/// when `PEGASUS_DS_TRIGGER_RUMBLE=wall`.
fn vibration(level: f32) -> Trigger {
    encode_scalar_trigger(level, wall_rumble_enabled())
}

fn encode_scalar_trigger(level: f32, rigid_wall: bool) -> Trigger {
    if level <= 0.0 {
        return [0; 11];
    }
    let clamped = level.clamp(0.0, 1.0);
    let force = (clamped * 7.0).round() as u8;
    // Zero packed force across enabled zones causes DualSense firmware to latch level-1 stiffness.
    if force < 1 {
        return [0; 11];
    }
    if rigid_wall {
        zone_effect(0x21, force, 0)
    } else {
        let freq = (28.0 + clamped * 52.0).round() as u8;
        zone_effect(0x26, force, freq)
    }
}

/// Where the title's `pad` class apply lives in the 1.0.2.1 image, and the
/// vtable slot that holds it (also the base vtable's slot 22).
#[cfg(windows)]
const APPLY_RVA: usize = 0xc16250;
#[cfg(windows)]
const APPLY_SLOT_RVA: usize = 0x65f1cf0;
/// Upper bound on the mapped image, for validating pointers the title passes.
#[cfg(windows)]
const IMAGE_MAX: usize = 0xb06c200;

/// Default PlayStation blue restored when the title issues a lightbar reset (type 2).
const DEFAULT_LIGHTBAR_RGB: [u8; 3] = [0x00, 0x00, 0x40];

/// Resolves active lightbar RGB: explicit `PEGASUS_DS_LIGHTBAR` override wins
/// over dynamic colours requested by the title's pad effect system.
/// From lobomfz/VIctory-xmem#273 (`pad_effects.rs`).
fn active_lightbar() -> Option<[u8; 3]> {
    configured_lightbar().or_else(|| EFFECTS.load_title_rgb())
}

/// Redirects the title's pad effect apply vtable slot through [`apply_hook`] and
/// arms the PS5 R2 vehicle notch and rumble curve patches. Runs immediately when
/// a PlayStation controller is detected or forced on, or stays in standby until
/// hotplug so Xbox controllers remain unaffected.
#[cfg(windows)]
pub(super) fn install_hook() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

    static ARMED_ONCE: AtomicBool = AtomicBool::new(false);
    if ARMED_ONCE.swap(true, Ordering::AcqRel) {
        return;
    }
    LIFECYCLE.set_attached(present());
    let should_arm = trigger_hooks_wanted();
    if !should_arm {
        tracing::debug!("adaptive triggers: disabled by environment configuration");
        return;
    }
    let active_now = enabled();
    let Some(img_base) = crate::runtime::main_image() else {
        return;
    };
    let img_size = crate::runtime::image_size(img_base);
    if APPLY_SLOT_RVA + size_of::<usize>() > img_size {
        return;
    }
    let slot = (img_base + APPLY_SLOT_RVA) as *mut usize;
    let original = img_base + APPLY_RVA;
    // SAFETY: the slot is in the mapped image's read-only data.
    if unsafe { std::ptr::read_volatile(slot) } != original {
        tracing::debug!("adaptive triggers: the pad apply slot is not this build's");
        return;
    }
    let mut old = 0;
    // SAFETY: the slot is inside the mapped image.
    if unsafe {
        VirtualProtect(
            slot.cast(),
            std::mem::size_of::<usize>(),
            PAGE_READWRITE,
            &mut old,
        )
    } == 0
    {
        tracing::warn!("adaptive triggers: could not make the pad apply slot writable");
        return;
    }
    // SAFETY: writable now, and the original is called before it is replaced.
    unsafe { std::ptr::write_volatile(slot, apply_hook as *const () as usize) };
    // SAFETY: restore the page's protection.
    unsafe { VirtualProtect(slot.cast(), std::mem::size_of::<usize>(), old, &mut old) };
    ORIGINAL.store(original, Ordering::SeqCst);
    if active_now {
        tracing::info!("adaptive triggers: forwarding title DualSense effects");
    } else {
        tracing::info!(
            "adaptive triggers: hooks armed in standby until a PlayStation pad attaches"
        );
    }
    let trace_effects = env_flag("PEGASUS_PAD_EFFECTS_LOG");
    // SAFETY: title image (`img_base..img_base + img_size`) is mapped and idle at init time.
    unsafe {
        pegasus_loader::vehicle_notch::install(img_base, img_size, trace_effects, active_now);
        pegasus_loader::ps5_rumble::install(img_base, img_size, active_now);
    }
}

#[cfg(windows)]
static ORIGINAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(windows)]
unsafe extern "system" fn apply_hook(
    pad: *mut std::ffi::c_void,
    list: *const std::ffi::c_void,
) -> u8 {
    use std::sync::atomic::Ordering;
    pegasus_loader::vehicle_notch::set_pad(pad.addr());
    let original = ORIGINAL.load(Ordering::Acquire);
    if original == 0 {
        return 0;
    }
    // SAFETY: the slot held this function until [`install_hook`] replaced it.
    let original: unsafe extern "system" fn(*mut std::ffi::c_void, *const std::ffi::c_void) -> u8 =
        unsafe { std::mem::transmute(original) };
    // SAFETY: forwarded from the title's call.
    let result = unsafe { original(pad, list) };
    if !LIFECYCLE.is_shutting_down()
        && enabled()
        && let Some(img_base) = crate::runtime::main_image()
    {
        // SAFETY: `capture` bounds-checks every pointer against the title image.
        unsafe { capture(img_base, list) };
    }
    result
}

/// Logs the first occurrence of each `(kind, target)` pair emitted by title pad logic.
#[cfg(windows)]
fn record_effect_once(kind: i32, target: u32) {
    static OBSERVED: std::sync::Mutex<Vec<(i32, u32)>> = std::sync::Mutex::new(Vec::new());
    let mut table = OBSERVED.lock().unwrap_or_else(|e| e.into_inner());
    if table.len() < 64 && !table.contains(&(kind, target)) {
        table.push((kind, target));
        tracing::info!(
            kind,
            target,
            "adaptive triggers: observed new title pad effect (0/1 motors, 2 L2, 3 R2, 4 lightbar)"
        );
    }
}

/// Reads the effect objects the title built and keeps the last one of each
/// trigger. The list is `{ pointer, count }` at `list`.
#[cfg(windows)]
unsafe fn capture(base: usize, list: *const std::ffi::c_void) {
    // Title emits deltas on state transitions; preserve each trigger slot until superseded.
    if list.is_null() {
        return;
    }
    // SAFETY: the title passes this layout.
    let objects =
        unsafe { std::ptr::read_unaligned(list.cast::<*const *const std::ffi::c_void>()) };
    let count = unsafe { std::ptr::read_unaligned((list as *const u8).add(8).cast::<u32>()) };
    if objects.is_null() || count == 0 || count > 64 {
        return;
    }
    let in_image = |address: usize, size: usize| {
        address >= base && address.saturating_add(size) <= base.saturating_add(IMAGE_MAX)
    };
    let mut next_triggers = EFFECTS.load_title_triggers();
    for index in 0..count as usize {
        // SAFETY: checked pointer array.
        let object = unsafe { std::ptr::read_unaligned(objects.add(index)) };
        // The objects are heap allocations; only their vtable and getter
        // have to be in the title image.
        if object.is_null() {
            continue;
        }
        // SAFETY: the object starts with its vtable.
        let vtable = unsafe { std::ptr::read_unaligned(object.cast::<usize>()) };
        if !in_image(vtable, 16) {
            continue;
        }
        // SAFETY: the type getter is the object's second vtable method.
        let getter = unsafe { std::ptr::read_unaligned((vtable as *const usize).add(1)) };
        if !in_image(getter, 1) {
            continue;
        }
        let getter: unsafe extern "system" fn(*const std::ffi::c_void) -> i32 =
            unsafe { std::mem::transmute(getter) };
        // SAFETY: a method of this object's vtable.
        let ty = unsafe { getter(object) };
        let obj_bytes = object as *const u8;
        // SAFETY: title effect descriptor stores target id at +0x08 and 16-byte params at +0x10.
        let target_id = unsafe { std::ptr::read_unaligned(obj_bytes.add(8).cast::<u32>()) };
        let param_block =
            unsafe { std::ptr::read_unaligned(obj_bytes.add(0x10).cast::<[u8; 16]>()) };
        record_effect_once(ty, target_id);
        // Target 4 drives the controller RGB lightbar (kind 1 = set RGB, kind 2 = default blue).
        // 4 the light bar (lobomfz/VIctory-xmem#273).
        if target_id == 4 {
            let rgb = match ty {
                1 => Some([param_block[0], param_block[1], param_block[2]]),
                2 => Some(DEFAULT_LIGHTBAR_RGB),
                _ => None,
            };
            if let Some(rgb_val) = rgb {
                EFFECTS.store_title_rgb(Some(rgb_val));
            }
            continue;
        }
        let dest = match target_id {
            2 => &mut next_triggers.left,
            3 => &mut next_triggers.right,
            _ => continue,
        };
        let Some(decoded) = super::ps5_trigger::decode_title_effect(ty, &param_block) else {
            continue;
        };
        // Collapse hardware release (`0x05`) to zeroed state so the HID loop emits the off transition.
        let wire = super::ps5_trigger::synthesize_packet(decoded);
        *dest = if wire[0] == 0x05 { [0; 11] } else { wire };
    }
    EFFECTS.store_title_triggers(next_triggers);
}

/// The D-pad hat (low nibble of the first button byte): 0 up, clockwise in
/// eighths, 8 and above centred.
fn hat(value: u8) -> u32 {
    match value & 0xF {
        0 => UP,
        1 => UP | RIGHT,
        2 => RIGHT,
        3 => RIGHT | DOWN,
        4 => DOWN,
        5 => DOWN | LEFT,
        6 => LEFT,
        7 => LEFT | UP,
        _ => 0,
    }
}

/// Face buttons in the first button byte, the rest in the second and third
/// (the PS button and the mute button have no console pad button). Both pads
/// lay the three bytes out alike; the DualShock 4's Share is the
/// DualSense's Create.
const BUTTONS: [(usize, u8, u32); 11] = [
    (0, 0x10, X), // square
    (0, 0x20, A), // cross
    (0, 0x40, B), // circle
    (0, 0x80, Y), // triangle
    (1, 0x01, LEFT_SHOULDER),
    (1, 0x02, RIGHT_SHOULDER),
    (1, 0x10, VIEW), // create
    (1, 0x20, MENU), // options
    (1, 0x40, LEFT_STICK),
    (1, 0x80, RIGHT_STICK),
    (2, 0x02, VIEW), // touchpad click
];

/// Byte offsets inside a Sony HID input packet for analog sticks, triggers, and button bytes.
#[derive(Clone, Copy)]
struct InputLayout {
    sticks: usize,
    triggers: usize,
    buttons: usize,
}

fn resolve_input_layout(device: Sony, report_id: u8, over_bt: bool) -> Option<InputLayout> {
    let (sticks, triggers, buttons) = match device {
        Sony::DualSense => match (report_id, over_bt) {
            (0x01, false) => (1, 5, 8),
            (0x31, true) => (2, 6, 9),
            (0x01, true) => (1, 8, 5),
            _ => return None,
        },
        Sony::DualShock4 => match report_id {
            0x01 => (1, 8, 5),
            0x11 => (3, 10, 7),
            _ => return None,
        },
    };
    Some(InputLayout {
        sticks,
        triggers,
        buttons,
    })
}

/// Raw state of the Create/Share button and mechanical touchpad click switch.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Copy, Default)]
struct MetaSwitches {
    create_held: bool,
    pad_clicked: bool,
}

#[cfg_attr(not(windows), allow(dead_code))]
fn read_meta_switches(device: Sony, report: &[u8], over_bt: bool) -> MetaSwitches {
    let Some(id) = report.first().copied() else {
        return MetaSwitches::default();
    };
    let Some(layout) = resolve_input_layout(device, id, over_bt) else {
        return MetaSwitches::default();
    };
    let Some(btn_slice) = report.get(layout.buttons..layout.buttons + 3) else {
        return MetaSwitches::default();
    };
    MetaSwitches {
        create_held: (btn_slice[1] & 0x10) != 0,
        pad_clicked: (btn_slice[2] & 0x02) != 0,
    }
}

/// Remaps a right-half touchpad click from `VIEW` to `MENU` while retaining
/// `VIEW` whenever Create/Share is pressed simultaneously.
#[cfg_attr(not(windows), allow(dead_code))]
fn remap_right_touchpad_click(pad_state: &mut PadState, also_create_held: bool) {
    if !also_create_held {
        pad_state.buttons &= !VIEW;
    }
    pad_state.buttons |= MENU;
}

/// The pad in one input report, `None` for a report of another kind.
/// `bluetooth`: the pad is connected over Bluetooth, where the DualSense's
/// full report is 0x31 (one byte further in) and 0x01 is the short report
/// the pad sends before it was asked for the full one. The DualShock 4's
/// 0x01 is the same report over USB and Bluetooth (buttons before the
/// triggers, as in the DualSense's short one), and its full Bluetooth report
/// 0x11 is that two bytes further in; 0x11 is never a USB report, so it
/// needs no transport.
pub(super) fn parse(pad: Sony, report: &[u8], bluetooth: bool) -> Option<PadState> {
    // Offsets of the sticks (LX LY RX RY), the triggers (L2 R2) and the
    // three button bytes.
    let InputLayout {
        sticks,
        triggers,
        buttons,
    } = resolve_input_layout(pad, *report.first()?, bluetooth)?;
    if report.len() < sticks + 4 || report.len() < triggers + 2 || report.len() < buttons + 3 {
        return None;
    }
    let btn_bytes = &report[buttons..buttons + 3];
    // 0 to 255 with 128 centred; down is positive on the pad, up here.
    let axis = |v: u8| ((f32::from(v) - 127.5) / 127.5).clamp(-1.0, 1.0);
    Some(PadState {
        buttons: BUTTONS
            .iter()
            .filter(|&&(byte, mask, _)| btn_bytes[byte] & mask != 0)
            .fold(hat(btn_bytes[0]), |all, &(_, _, bit)| all | bit),
        left_trigger: f32::from(report[triggers]) / 255.0,
        right_trigger: f32::from(report[triggers + 1]) / 255.0,
        left_x: axis(report[sticks]),
        left_y: -axis(report[sticks + 1]),
        right_x: axis(report[sticks + 2]),
        right_y: -axis(report[sticks + 3]),
    })
}

/// The Bluetooth address in a pairing feature report (0x09, the address at
/// 1..7 on both transports), `None` when it is too short or all zeros.
fn mac(pairing: &[u8]) -> Option<[u8; 6]> {
    let mac: [u8; 6] = pairing.get(1..7)?.try_into().ok()?;
    (mac != [0; 6]).then_some(mac)
}

/// The Bluetooth address in the serial number Windows gives a Bluetooth HID
/// device (twelve hex digits, the first byte first as the address is
/// written; separators allowed), in the pairing report's order (last byte
/// first), `None` for anything else. A DualShock 4 on Bluetooth has no
/// pairing report to ask, and without the address its USB twin is not
/// recognised: only that is lost when this reads nothing.
fn serial_mac(serial: &str) -> Option<[u8; 6]> {
    let digits: Vec<u8> = serial
        .bytes()
        .filter(|c| !matches!(c, b':' | b'-'))
        .map(|c| char::from(c).to_digit(16).map(|d| d as u8))
        .collect::<Option<_>>()?;
    if digits.len() != 12 {
        return None;
    }
    let mut mac = [0u8; 6];
    // Last byte first.
    for (byte, pair) in mac.iter_mut().rev().zip(digits.chunks(2)) {
        *byte = pair[0] << 4 | pair[1];
    }
    (mac != [0; 6]).then_some(mac)
}

/// The DualShock 4 adapter's report while no pad is paired with it: bit 2
/// of byte 31 of its 64-byte USB report, which a pad (wired or through the
/// adapter) leaves clear (as Linux's `hid-sony` reads it).
fn dongle_empty(report: &[u8]) -> bool {
    report.len() >= 64 && report[0] == 0x01 && report[31] & 0x04 != 0
}

/// CRC-32 (IEEE) as Sony's Bluetooth output reports carry it.
fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = !0u32;
    for byte in parts.iter().flat_map(|p| p.iter()) {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// The output report that sets the motors (`low` the left, heavy one;
/// `high` the right, light one) and, on a DualSense, the adaptive-trigger
/// effects in `triggers`. Over Bluetooth the report is 78 bytes ending in
/// its CRC (seeded with 0xA2, the HID output header). Windows takes a write
/// as long as the device's longest output report (`length`, 547 bytes for
/// these pads over Bluetooth), so the report is padded with zeros to that
/// after the CRC, which stays at 74.
/// Writes DualSense adaptive-trigger payloads and optional RGB lightbar control
/// into the shared payload region starting at `base`.
fn write_dualsense_payload(buf: &mut [u8], base: usize, trig: Triggers, rgb: Option<[u8; 3]>) {
    const FLAG0_RIGHT_TRIGGER: u8 = 0x04;
    const FLAG0_LEFT_TRIGGER: u8 = 0x08;
    const FLAG1_LIGHTBAR_CTL: u8 = 0x04;

    if trig.right[0] != 0 {
        buf[base] |= FLAG0_RIGHT_TRIGGER;
        buf[base + 10..base + 21].copy_from_slice(&trig.right);
    }
    if trig.left[0] != 0 {
        buf[base] |= FLAG0_LEFT_TRIGGER;
        buf[base + 21..base + 32].copy_from_slice(&trig.left);
    }
    if let Some(color) = rgb
        && buf.len() > base + 46
    {
        buf[base + 1] |= FLAG1_LIGHTBAR_CTL;
        buf[base + 38] |= 0x02;
        buf[base + 41] = 0x02;
        buf[base + 44..base + 47].copy_from_slice(&color);
    }
}

/// Writes DualShock 4 RGB lightbar bytes (valid flag bit 1) into `buf` at `base`.
fn write_dualshock4_rgb(buf: &mut [u8], base: usize, rgb: Option<[u8; 3]>) {
    const FLAG0_LED: u8 = 0x02;
    if let Some(color) = rgb
        && buf.len() > base + 7
    {
        buf[base] |= FLAG0_LED;
        buf[base + 5..base + 8].copy_from_slice(&color);
    }
}

#[cfg(test)]
pub(super) fn rumble_report(
    device: Sony,
    over_bt: bool,
    report_len: usize,
    low: u16,
    high: u16,
    triggers: Triggers,
) -> Vec<u8> {
    rumble_report_with_lightbar(device, over_bt, report_len, low, high, triggers, None)
}

pub(super) fn rumble_report_with_lightbar(
    device: Sony,
    over_bt: bool,
    report_len: usize,
    low: u16,
    high: u16,
    triggers: Triggers,
    lightbar: Option<[u8; 3]>,
) -> Vec<u8> /* Sony USB/BT output packet */ {
    let (low, high) = ((low >> 8) as u8, (high >> 8) as u8);
    let min_usb = if device == Sony::DualSense && lightbar.is_some() {
        48
    } else {
        32
    };
    let mut r = vec![0u8; if over_bt { 78 } else { report_len.max(min_usb) }];
    // Where the part both transports share (flags, then the motors) starts.
    let common = match (device, over_bt) {
        (Sony::DualSense, false) => {
            r[0] = 0x02;
            1
        }
        (Sony::DualSense, true) => {
            r[0] = 0x31u8;
            r[1] = 0x00; // sequence 0
            r[2] = 0x10; // the tag Sony's driver sends
            3
        }
        (Sony::DualShock4, false) => {
            r[0] = 0x05;
            1
        }
        (Sony::DualShock4, true) => {
            r[0] = 0x11u8;
            r[1] = 0xC0; // a HID report, with a CRC
            3
        }
    };
    // DualSense: compatible vibration and haptics select, plus active triggers/RGB.
    // DualShock 4: motor control flag, optionally combined with RGB LED flag.
    r[common] = match device {
        Sony::DualSense => 0x03,
        Sony::DualShock4 => 0x01,
    };
    let motors = match device {
        Sony::DualSense => common + 2,
        Sony::DualShock4 => common + 3,
    };
    r[motors] = high;
    r[motors + 1] = low;
    if device == Sony::DualSense {
        write_dualsense_payload(&mut r, common, triggers, lightbar);
    } else {
        write_dualshock4_rgb(&mut r, common, lightbar);
    }
    if over_bt {
        let crc = crc32(&[&[0xA2], &r[..74]]);
        r[74..].copy_from_slice(&crc.to_le_bytes());
        r.resize(report_len.max(78), 0);
    }
    r
}

/// Synthesizes the process-exit release packet: halts both rumble motors,
/// sends explicit trigger-off (`0x05`) to DualSense actuators, and restores
/// default PlayStation blue lightbar colour when `restore_led` is requested.
pub(super) fn build_release_report(
    device: Sony,
    over_bt: bool,
    report_len: usize,
    restore_led: bool,
) -> Vec<u8> {
    let led = restore_led.then_some(DEFAULT_LIGHTBAR_RGB);
    rumble_report_with_lightbar(device, over_bt, report_len, 0, 0, Triggers::both_off(), led)
}

#[cfg(windows)]
use host::hid_paths;
#[cfg(all(test, windows))]
use host::pads;
#[cfg(windows)]
pub(super) use host::{pads_into, rumble, stop_rumble};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,  // Disable native PlayStation HID polling
    Auto, // Poll PlayStation HID only while XInput reports no pads
    Both, // Poll PlayStation HID alongside XInput pads
}

fn parse_hid_mode(raw: Option<&str>) -> Mode {
    match raw.map(str::trim) {
        Some(token) if is_disabled_token(token) => Mode::Off,
        Some("1") => Mode::Both,
        _ => Mode::Auto,
    }
}

/// `PEGASUS_DUALSENSE`, named before the DualShock 4 was read and kept for
/// both: 0 reads no PlayStation pad, 1 reads them beside XInput's pads, and
/// anything else only while XInput lists none.
#[cfg(windows)]
pub(super) fn mode() -> Mode {
    static HID_MODE: std::sync::LazyLock<Mode> = std::sync::LazyLock::new(|| {
        parse_hid_mode(pegasus_core::env::var("PEGASUS_DUALSENSE").ok().as_deref())
    });
    *HID_MODE
}

/// True when capacitive touchpad map navigation should keep world-map hooks
/// active even in controller-only mode.
#[inline]
pub(crate) fn touchpad_drives_map() -> bool {
    #[cfg(windows)]
    {
        !matches!(mode(), Mode::Off) && super::touchpad::active_policy().allows_map_nav()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Whether a PlayStation pad (DualSense, DualSense Edge or DualShock 4) is
/// connected, read from the HID device paths alone, without opening one:
/// the runner draws PlayStation prompts at the start when it is (unless
/// `PEGASUS_PROMPTS=xbox`).
/// None with `PEGASUS_DUALSENSE=0`, which reads no PlayStation pad.
#[cfg(windows)]
pub(super) fn present() -> bool {
    if matches!(mode(), Mode::Off) {
        return false;
    }
    let paths = hid_paths();
    paths
        .iter()
        .any(|path| in_path(&String::from_utf16_lossy(path)).is_some())
}

/// The PlayStation pad a HID device path names by its vendor and product
/// id: `vid_054c&pid_0ce6` on USB, `vid&0002054c_pid&0ce6` on Bluetooth.
pub(super) fn in_path(path: &str) -> Option<Sony> {
    let path = path.to_ascii_lowercase();
    let hex = |key: &str| -> Option<u16> {
        let at = path.find(key)? + key.len();
        u16::from_str_radix(path.get(at..at + 4)?, 16).ok()
    };
    let vendor = hex("vid_").or_else(|| hex("vid&0002"))?;
    let product = hex("pid_").or_else(|| hex("pid&"))?;
    Sony::of(vendor, product)
}

/// XInput does not identify the corresponding physical HID device. Prefer
/// it in automatic mode. If both sources are requested, retain the slot of
/// every connected HID pad unless that slot has been claimed by XInput.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn slots(
    mode: Mode,
    mut xinput: [Option<PadState>; super::PADS],
    assigned: &mut [Option<u64>; super::PADS],
    hid: impl FnOnce() -> Vec<(u64, PadState)>,
) -> [Option<PadState>; super::PADS] {
    if mode == Mode::Off || mode == Mode::Auto && xinput.iter().any(Option::is_some) {
        assigned.fill(None);
        return xinput;
    }
    let pads = hid();
    for (slot, owner) in xinput.iter_mut().zip(assigned.iter_mut()) {
        if slot.is_none()
            && let Some((_, state)) = pads.iter().find(|(id, _)| Some(*id) == *owner)
        {
            *slot = Some(*state);
        } else {
            *owner = None;
        }
    }
    for (id, state) in pads {
        if assigned.contains(&Some(id)) {
            continue;
        }
        let Some(slot) = xinput.iter().position(Option::is_none) else {
            break;
        };
        xinput[slot] = Some(state);
        assigned[slot] = Some(id);
    }
    xinput
}

#[cfg(windows)]
mod host {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Condvar as ExitCondvar, LazyLock, Mutex, PoisonError};
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
        DIGCF_DEVICEINTERFACE, DIGCF_PRESENT, SP_DEVICE_INTERFACE_DATA,
        SP_DEVICE_INTERFACE_DETAIL_DATA_W, SetupDiDestroyDeviceInfoList,
        SetupDiEnumDeviceInterfaces, SetupDiGetClassDevsW, SetupDiGetDeviceInterfaceDetailW,
    };
    use windows_sys::Win32::Devices::HumanInterfaceDevice::{
        HIDD_ATTRIBUTES, HIDP_CAPS, HIDP_STATUS_SUCCESS, HidD_FreePreparsedData,
        HidD_GetAttributes, HidD_GetFeature, HidD_GetHidGuid, HidD_GetPreparsedData,
        HidD_GetSerialNumberString, HidP_GetCaps,
    };
    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_IO_PENDING, GENERIC_READ, GENERIC_WRITE, GetLastError, HANDLE,
        INVALID_HANDLE_VALUE, WAIT_TIMEOUT,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_OVERLAPPED, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
        ReadFile, WriteFile,
    };
    use windows_sys::Win32::System::IO::{
        CancelIoEx, GetOverlappedResult, GetOverlappedResultEx, OVERLAPPED,
    };
    use windows_sys::Win32::System::Threading::CreateEventW;

    use super::{
        DONGLE, LIFECYCLE, PadState, SONY, Sony, Triggers, active_lightbar, build_release_report,
        dongle_empty, enabled, mac, parse, propagate_hook_state, read_meta_switches,
        remap_right_touchpad_click, reset_effect_bank, resolve_trigger_transition,
        rumble_report_with_lightbar, serial_mac, triggers,
    };

    /// How often to look for newly connected pads.
    const SCAN: Duration = Duration::from_secs(2);

    /// A pad in full-report mode sends reports all the time (hundreds a
    /// second); this long without one and we ask it whether it is still
    /// there. Over Bluetooth Windows can keep the device after the pad is
    /// switched off or out of range, and a read then waits for ever.
    const QUIET_MS: u32 = 500;

    /// The longest a reader waits for a rumble report to go out before it
    /// gives up on it and reads on.
    const WRITE_MS: u32 = 100;

    struct ActivePad {
        /// This connection's: a pad that reconnects gets a new one.
        id: u64,
        /// Open Win32 HID file handle stored as integer while registered in [`PADS`].
        raw_handle: usize,
        path: Vec<u16>,
        /// The pad's Bluetooth address, the same over USB and Bluetooth:
        /// one pad seen through both is opened once.
        mac: Option<[u8; 6]>,
        /// `None` until the first report, and while the pad is silent.
        state: Option<PadState>,
        /// Pending virtual D-pad swipe pulse and its expiry instant.
        swipe_pulse: Option<(u32, Instant)>,
        /// The motor speeds (low, high) the title asked for last; the
        /// reader sends them when they change.
        rumble: (u16, u16),
        /// True once the reader exits its read loop to issue the final shutdown report.
        exiting_write: bool,
    }

    impl ActivePad {
        fn new(id: u64, raw_handle: usize, path: Vec<u16>, bt_mac: Option<[u8; 6]>) -> Self {
            Self {
                id,
                raw_handle,
                path,
                mac: bt_mac,
                state: Option::None,
                swipe_pulse: Option::None,
                rumble: (0u16, 0u16),
                exiting_write: false,
            }
        }
    }

    /// The open pads, in the order they were found.
    static PADS: Mutex<Vec<ActivePad>> = Mutex::new(Vec::new());
    /// Signaled whenever a reader thread completes release and unregisters from [`PADS`].
    static DETACH_CV: ExitCondvar = ExitCondvar::new();

    fn lock() -> std::sync::MutexGuard<'static, Vec<ActivePad>> {
        PADS.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Paths found to be a pad already open over its other transport, with
    /// its address: not opened again on every scan (two feature reports
    /// and a log line each time) while that pad stays open.
    static TWINS: Mutex<Vec<(Vec<u16>, [u8; 6])>> = Mutex::new(Vec::new());

    fn lock_twins() -> std::sync::MutexGuard<'static, Vec<(Vec<u16>, [u8; 6])>> {
        TWINS.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn snapshot_states_at(entries: &[ActivePad], instant: Instant, dst: &mut Vec<(u64, PadState)>) {
        dst.clear();
        for pad_slot in entries {
            let Some(mut snapshot) = pad_slot.state else {
                continue;
            };
            if let Some((mask, until)) = pad_slot.swipe_pulse
                && instant < until
            {
                snapshot.buttons |= mask;
            }
            dst.push((pad_slot.id, snapshot));
        }
    }

    fn snapshot_states(entries: &[ActivePad], dst: &mut Vec<(u64, PadState)>) {
        snapshot_states_at(entries, Instant::now(), dst);
    }

    /// The open pads' latest states with their connection ids, oldest
    /// connection first, without the pads that are silent or yet to report;
    /// the first call starts looking for them.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(in super::super) fn pads() -> Vec<(u64, PadState)> {
        let mut collected = Vec::new();
        pads_into(&mut collected);
        collected
    }

    pub(in super::super) fn pads_into(dst: &mut Vec<(u64, PadState)>) {
        static STARTED: LazyLock<()> = LazyLock::new(|| {
            let _ = std::thread::Builder::new()
                .name(String::from("pegasus-ps-scan"))
                .spawn(|| {
                    while !LIFECYCLE.is_shutting_down() {
                        scan();
                        std::thread::sleep(SCAN);
                    }
                });
        });
        LazyLock::force(&STARTED);
        let active = lock();
        snapshot_states(&active, dst);
    }

    /// Asks pad `id` (a connection id from [`pads`]) to run its motors at
    /// these speeds; its reader sends them with the next report. A pad that
    /// went away is ignored.
    pub(in super::super) fn rumble(conn_id: u64, low: u16, high: u16) {
        let mut active = lock();
        if let Some(entry) = active.iter_mut().find(|entry| entry.id == conn_id) {
            entry.rumble = (low, high);
        }
    }

    /// Halts rumble motors and disengages DualSense adaptive triggers (`0x05`)
    /// across all open PlayStation controllers during process teardown.
    /// Idempotent and does not spawn the scan thread if never initialized.
    pub(in super::super) fn stop_rumble() -> bool {
        LIFECYCLE.set_shutting_down(true);
        LIFECYCLE.set_attached(false);
        propagate_hook_state();
        reset_effect_bank();

        let wait_until = Instant::now() + Duration::from_millis(250);
        let mut active = lock();
        if active.is_empty() {
            return false;
        }

        let cancel_readers = |entries: &mut Vec<ActivePad>| {
            for entry in entries.iter_mut() {
                entry.rumble = (0, 0);
                if !entry.exiting_write {
                    // SAFETY: handle stays open while `entry` remains in `PADS`.
                    let _ = unsafe { CancelIoEx(entry.raw_handle as HANDLE, std::ptr::null()) };
                }
            }
        };

        cancel_readers(&mut active);
        while !active.is_empty() {
            let Some(remaining) = wait_until.checked_duration_since(Instant::now()) else {
                break;
            };
            let slice = remaining.min(Duration::from_millis(50));
            let (next_guard, timeout) = DETACH_CV
                .wait_timeout(active, slice)
                .unwrap_or_else(|poison| poison.into_inner());
            active = next_guard;
            if timeout.timed_out() && !active.is_empty() {
                cancel_readers(&mut active);
            }
        }
        true
    }

    /// Unregisters `conn_id`, updates attachment tracking, wakes shutdown waiters,
    /// and deactivates PS5-only loader hooks if no PlayStation controller remains.
    pub(super) fn detach_pad(conn_id: u64) {
        let remaining_pads = {
            let mut active = lock();
            active.retain(|entry| entry.id != conn_id);
            let still_open = !active.is_empty();
            LIFECYCLE.set_attached(still_open);
            DETACH_CV.notify_all();
            still_open
        };
        if !remaining_pads {
            propagate_hook_state();
            if !enabled() {
                reset_effect_bank();
            }
        }
    }

    #[cfg(test)]
    pub(super) fn register_mock_pad(conn_id: u64, exiting_write: bool) {
        let mut entry = ActivePad::new(conn_id, 0, Vec::new(), None);
        entry.rumble = (0x8000, 0x4000);
        entry.exiting_write = exiting_write;
        lock().push(entry);
        LIFECYCLE.set_attached(true);
        propagate_hook_state();
    }

    #[cfg(test)]
    #[test]
    fn snapshot_states_preserves_buffer_and_expires_swipe_pulses() {
        let base_state = PadState {
            buttons: super::A,
            ..PadState::default()
        };
        let make_pad = |conn_id, state, swipe_pulse| {
            let mut pad = ActivePad::new(conn_id, 0, Vec::new(), None);
            pad.state = state;
            pad.swipe_pulse = swipe_pulse;
            pad
        };
        let origin = Instant::now();
        let ttl = origin + Duration::from_millis(80);
        let sample_pads = [
            make_pad(1, Some(base_state), Some((super::UP, ttl))),
            make_pad(2, None, Some((super::DOWN, ttl))),
        ];
        let mut dst = Vec::with_capacity(2);
        dst.push((77, PadState::default()));
        let orig_ptr = dst.as_ptr();
        let orig_cap = dst.capacity();

        snapshot_states_at(&sample_pads, origin + Duration::from_millis(25), &mut dst);
        let expected_merged = PadState {
            buttons: super::A | super::UP,
            ..PadState::default()
        };
        assert_eq!(dst, [(1, expected_merged)]);
        assert_eq!(dst.capacity(), orig_cap);
        assert_eq!(dst.as_ptr(), orig_ptr);

        // Expired swipe pulse stops merging even if no subsequent HID packet arrives.
        snapshot_states_at(&sample_pads, ttl, &mut dst);
        assert_eq!(dst, [(1, base_state)]);
    }

    #[cfg(test)]
    #[test]
    fn right_touchpad_click_remap_preserves_create_view_bit() {
        let mut pad_only = PadState::default();
        pad_only.buttons = super::VIEW;
        remap_right_touchpad_click(&mut pad_only, false);
        assert_eq!(pad_only.buttons, super::MENU);

        let mut pad_and_create = PadState::default();
        pad_and_create.buttons = super::VIEW;
        remap_right_touchpad_click(&mut pad_and_create, true);
        assert_eq!(pad_and_create.buttons, super::VIEW | super::MENU);
    }

    /// Windows sizes each report buffer for its top-level HID collection.
    /// The calibration and pairing reports use the same feature buffer; an
    /// output report is written as long as `output`, 0 when the pad
    /// declares none (then it does not rumble).
    struct Reports {
        input: Vec<u8>,
        feature: Vec<u8>,
        output: usize,
    }

    impl Reports {
        fn for_device(handle: HANDLE) -> Option<Self> {
            let mut data = 0;
            // SAFETY: the device is open and the output is writable.
            if !unsafe { HidD_GetPreparsedData(handle, &mut data) } {
                return None;
            }
            let mut caps = HIDP_CAPS::default();
            // SAFETY: `data` was obtained above and is released after its last use.
            let status = unsafe { HidP_GetCaps(data, &mut caps) };
            unsafe { HidD_FreePreparsedData(data) };
            if status != HIDP_STATUS_SUCCESS
                || caps.InputReportByteLength == 0
                || caps.FeatureReportByteLength == 0
            {
                return None;
            }
            Some(Self {
                input: vec![0; usize::from(caps.InputReportByteLength)],
                feature: vec![0; usize::from(caps.FeatureReportByteLength)],
                output: usize::from(caps.OutputReportByteLength),
            })
        }
    }

    /// Feature report `id` into `buffer` (its first byte), `false` when the
    /// pad did not answer. A round trip to the pad, so over Bluetooth it also
    /// tells whether the pad is still there.
    fn feature(handle: HANDLE, id: u8, buffer: &mut [u8]) -> bool {
        buffer.fill(0);
        buffer[0] = id;
        // SAFETY: the buffer is as long as we say.
        unsafe { HidD_GetFeature(handle, buffer.as_mut_ptr().cast(), buffer.len() as u32) }
    }

    /// Asks for the calibration report: it switches a pad on Bluetooth to
    /// full reports (DualSense 0x31, DualShock 4 0x11), again after it
    /// reconnected; over USB it changes nothing. `false` when the pad did
    /// not answer.
    fn full_reports(handle: HANDLE, pad: Sony, buffer: &mut [u8]) -> bool {
        feature(handle, pad.full_reports_feature(), buffer)
    }

    /// The pad's Bluetooth address, `None` when it does not tell: from its
    /// pairing report, or for a DualShock 4 on Bluetooth (no pairing report
    /// there) from the serial number Windows gives the device.
    fn address(handle: HANDLE, pad: Sony, bluetooth: bool, buffer: &mut [u8]) -> Option<[u8; 6]> {
        if pad == Sony::DualShock4 && bluetooth {
            let mut serial = [0u16; 128];
            // SAFETY: the buffer is as long as we say, in bytes.
            let ok = unsafe {
                HidD_GetSerialNumberString(
                    handle,
                    serial.as_mut_ptr().cast(),
                    size_of_val(&serial) as u32,
                )
            };
            let end = serial.iter().position(|&c| c == 0).unwrap_or(serial.len());
            return ok
                .then(|| serial_mac(&String::from_utf16_lossy(&serial[..end])))
                .flatten();
        }
        feature(handle, pad.pairing_feature(), buffer)
            .then(|| mac(buffer))
            .flatten()
    }

    /// Writes one output report, waiting at most [`WRITE_MS`] for it;
    /// `false` when it did not go out (the reader then notices a pad that
    /// went away on its own).
    fn write(handle: HANDLE, event: HANDLE, report: &[u8]) -> bool {
        // SAFETY: plain data; only the event is set.
        let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
        overlapped.hEvent = event;
        let mut put = 0;
        // SAFETY: the report and `overlapped` outlive the write: every way
        // out below waits for it to end first.
        let started = unsafe {
            WriteFile(
                handle,
                report.as_ptr(),
                report.len() as u32,
                std::ptr::null_mut(),
                &mut overlapped,
            )
        };
        // SAFETY: plain query.
        if started == 0 && unsafe { GetLastError() } != ERROR_IO_PENDING {
            return false;
        }
        // SAFETY: the write started above.
        if unsafe { GetOverlappedResultEx(handle, &overlapped, &mut put, WRITE_MS, 0) } != 0 {
            return true;
        }
        // SAFETY: cancel the write and wait for it to end, so nothing reads
        // the report once we return.
        unsafe {
            let _ = CancelIoEx(handle, &overlapped);
            GetOverlappedResult(handle, &overlapped, &mut put, 1);
        }
        false
    }

    /// Opens the pads not open yet, each with a reader thread.
    fn scan() {
        if LIFECYCLE.is_shutting_down() {
            return;
        }
        let paths = hid_paths();
        {
            let active_pads = lock();
            // A twin whose pad went away is opened again: over USB, say,
            // after the Bluetooth link dropped with the cable still in.
            lock_twins().retain(|(path, mac)| {
                paths.contains(path) && active_pads.iter().any(|entry| entry.mac == Some(*mac))
            });
        }
        for dev_path in paths {
            if LIFECYCLE.is_shutting_down() {
                return;
            }
            // Cheap filter before opening anything: Sony's vendor id is in
            // the path, as `vid_054c` (USB) or `vid&0002054c` (Bluetooth).
            let lower = String::from_utf16_lossy(&dev_path).to_ascii_lowercase();
            if !lower.contains("054c") {
                continue;
            }
            if lock().iter().any(|entry| entry.path == dev_path)
                || lock_twins().iter().any(|(twin, _)| *twin == dev_path)
            {
                continue;
            }
            let Some((handle, mut reports, device, dongle)) = open(&dev_path) else {
                continue;
            };
            // The Bluetooth HID service in the path; reports longer than USB's
            // 64 bytes are Bluetooth's too.
            let over_bt = lower.contains("{00001124-") || reports.input.len() > 64;
            let link = Link {
                device,
                dongle,
                over_bt,
            };
            let name = device.display_name();
            // A paired pad that is switched off can still be listed over
            // Bluetooth, and the DualShock 4 adapter without a pad: it does
            // not answer.
            if !full_reports(handle, device, &mut reports.feature) {
                tracing::debug!(path = %lower, pad = name, "PlayStation pad listed but not answering");
                // SAFETY: just opened, nothing else has it.
                unsafe { CloseHandle(handle) };
                continue;
            }
            let mac = address(handle, device, over_bt, &mut reports.feature);
            static NEXT_ID: AtomicU64 = AtomicU64::new(0);
            let handle_bits = handle.addr();
            let assigned_id = {
                let mut active_pads = lock();
                if LIFECYCLE.is_shutting_down() {
                    None
                } else {
                    let is_duplicate =
                        mac.is_some() && active_pads.iter().any(|entry| entry.mac == mac);
                    (!is_duplicate).then(|| {
                        let conn_id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
                        let path = dev_path.clone();
                        active_pads.push(ActivePad::new(conn_id, handle_bits, path, mac));
                        conn_id
                    })
                }
            };
            let Some(id) = assigned_id else {
                if !LIFECYCLE.is_shutting_down() {
                    tracing::info!(
                        path = %lower,
                        pad = name,
                        over_bt,
                        "PlayStation pad already attached via alternate transport"
                    );
                    if let Some(addr) = mac {
                        lock_twins().push((dev_path, addr));
                    }
                }
                // SAFETY: just opened, nothing else has it.
                unsafe { CloseHandle(handle) };
                continue;
            };
            tracing::info!(path = %lower, pad = name, bluetooth = over_bt, "PlayStation pad connected");
            let previously_attached = LIFECYCLE.swap_attached(true);
            propagate_hook_state();
            super::super::haptics::notify_controller_attached();
            if !previously_attached && enabled() {
                tracing::info!(
                    "PlayStation controller active: adaptive triggers, lightbar, R2 notch, and PS5 rumble enabled"
                );
            }
            if let Err(error) = std::thread::Builder::new()
                .name("PlayStation pad reader".into())
                .spawn(move || read(handle_bits as HANDLE, id, link, reports))
            {
                detach_pad(id);
                // SAFETY: just opened, and no reader has it.
                unsafe { CloseHandle(handle) };
                tracing::warn!(%error, "could not start a PlayStation pad reader");
            }
        }
        // Keep attachment state synchronized with live open handles so asleep BT
        // entries never keep PS5-only loader hooks armed while no controller responds.
        let has_open_pad = !lock().is_empty();
        if LIFECYCLE.swap_attached(has_open_pad) != has_open_pad {
            propagate_hook_state();
        }
    }

    /// What a reader needs to know about its pad.
    #[derive(Clone, Copy)]
    struct Link {
        device: Sony,
        /// The DualShock 4 adapter, which reports while no pad is paired.
        dongle: bool,
        over_bt: bool,
    }

    /// Reads reports until the pad goes away, then forgets it. Between
    /// reports it sends the pad the motor speeds the title asked for, when
    /// they changed: here rather than on the title's thread, which a write
    /// to a pad that went quiet would hold up.
    fn read(handle: HANDLE, id: u64, link: Link, mut reports: Reports) {
        let Link {
            device: kind,
            dongle,
            over_bt,
        } = link;
        // Updates published pad state + optional swipe pulse and fetches latest rumble speeds.
        let publish_state =
            |next_state: Option<PadState>, next_pulse: Option<Option<(u32, Instant)>>| {
                lock().iter_mut().find(|entry| entry.id == id).map(|entry| {
                    entry.state = next_state;
                    if let Some(pulse_val) = next_pulse {
                        entry.swipe_pulse = pulse_val;
                    }
                    entry.rumble
                })
            };
        let touch_policy = super::super::touchpad::active_policy();
        let mut gesture_engine = super::super::touchpad::GestureEngine::create();
        // SAFETY: unnamed manual-reset events; no security attributes.
        let (event, wrote) = unsafe {
            (
                CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()),
                CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()),
            )
        };
        // The speeds and effects the pad was sent last (a new connection's
        // motors are still) and the ones the title wants.
        let (mut sent, mut wanted) = ((0, 0), (0, 0));
        // Seed `sent_triggers` with a non-zero sentinel so the first output write
        // explicitly clears any residual trigger stiffness left by a prior session.
        let mut sent_triggers = Triggers::pair([0xFF; 11], [0xFF; 11]);
        let mut sent_rgb: Option<[u8; 3]> = None;
        let mut write_failed = false;
        disengage_dualsense_triggers(handle, wrote, kind, over_bt, reports.output);
        let why = 'pad: loop {
            if LIFECYCLE.is_shutting_down() {
                break 'pad "shutdown";
            }
            if event.is_null() {
                break 'pad "no event";
            }
            let wanted_triggers = triggers();
            let desired_rgb = active_lightbar();
            let rgb_changed = desired_rgb.is_some() && desired_rgb != sent_rgb;
            if (wanted != sent || wanted_triggers != sent_triggers || rgb_changed)
                && reports.output > 0
                && !wrote.is_null()
            {
                let outgoing_triggers = resolve_trigger_transition(sent_triggers, wanted_triggers);
                sent = wanted;
                sent_triggers = wanted_triggers;
                sent_rgb = desired_rgb;
                let report = rumble_report_with_lightbar(
                    kind,
                    over_bt,
                    reports.output,
                    wanted.0,
                    wanted.1,
                    outgoing_triggers,
                    desired_rgb,
                );
                if !write(handle, wrote, &report) && !write_failed && !LIFECYCLE.is_shutting_down()
                {
                    write_failed = true;
                    tracing::info!(
                        device = kind.display_name(),
                        over_bt,
                        "a PlayStation pad rumble report did not go out"
                    );
                }
            }
            if LIFECYCLE.is_shutting_down() {
                break 'pad "shutdown";
            }
            // SAFETY: plain data; only the event is set.
            let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
            overlapped.hEvent = event;
            let mut got = 0;
            // SAFETY: the buffer and `overlapped` outlive the read: every way
            // out below waits for it to end first.
            let started = unsafe {
                ReadFile(
                    handle,
                    reports.input.as_mut_ptr(),
                    reports.input.len() as u32,
                    std::ptr::null_mut(),
                    &mut overlapped,
                )
            };
            // SAFETY: plain query.
            if started == 0 && unsafe { GetLastError() } != ERROR_IO_PENDING {
                let reason = if LIFECYCLE.is_shutting_down() {
                    "shutdown"
                } else {
                    "io error"
                };
                break 'pad reason;
            }
            loop {
                // SAFETY: the read started above.
                let done =
                    unsafe { GetOverlappedResultEx(handle, &overlapped, &mut got, QUIET_MS, 0) };
                if done != 0 {
                    if got == 0 {
                        break 'pad "read nothing";
                    }
                    break;
                }
                // SAFETY: plain query.
                if unsafe { GetLastError() } != WAIT_TIMEOUT {
                    let reason = if LIFECYCLE.is_shutting_down() {
                        "shutdown"
                    } else {
                        "io error"
                    };
                    break 'pad reason;
                }
                if LIFECYCLE.is_shutting_down() {
                    // SAFETY: cancel pending overlapped read and drain completion before returning.
                    unsafe {
                        let _ = CancelIoEx(handle, &overlapped);
                        let _ = GetOverlappedResult(handle, &overlapped, &mut got, 1);
                    }
                    break 'pad "shutdown";
                }
                // Silent: whatever was held is not held any more, and the
                // pad may be gone without the read failing.
                gesture_engine.clear_state();
                publish_state(None, Some(None));
                if !full_reports(handle, kind, &mut reports.feature) {
                    // SAFETY: cancel the read and wait for it to end, so
                    // nothing writes into the input buffer once we return.
                    unsafe {
                        let _ = CancelIoEx(handle, &overlapped);
                        let _ = GetOverlappedResult(handle, &overlapped, &mut got, 1);
                    }
                    break 'pad "not answering";
                }
            }
            let report = &reports.input[..got as usize];
            // The adapter without a pad: nothing held, and no pad listed.
            let mut next_pulse: Option<Option<(u32, Instant)>> = None;
            let state = if dongle && dongle_empty(report) {
                gesture_engine.clear_state();
                next_pulse = Some(None);
                Some(None)
            } else {
                parse(kind, report, over_bt).map(|mut parsed_pad| {
                    if touch_policy != super::super::touchpad::TouchpadPolicy::Inactive {
                        let samples =
                            super::super::touchpad::decode_hid_report(kind, report, over_bt);
                        let meta = read_meta_switches(kind, report, over_bt);
                        let stamp = Instant::now();
                        let touch_ctx = super::super::touchpad::TouchContext {
                            policy: touch_policy,
                            click_pressed: meta.pad_clicked,
                            map_active: crate::mapmouse::is_map_active(),
                            menu_open: crate::settings::is_open(),
                            timestamp: stamp,
                        };
                        let actions = gesture_engine.process(touch_ctx, &samples);
                        if actions.click_to_menu {
                            remap_right_touchpad_click(&mut parsed_pad, meta.create_held);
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
                            next_pulse = Some(None);
                        }
                        if actions.swipe_dpad != 0 {
                            next_pulse = Some(Some((
                                actions.swipe_dpad,
                                stamp + super::super::touchpad::SWIPE_PULSE_TTL,
                            )));
                        }
                    }
                    Some(parsed_pad)
                })
            };
            if let Some(next_state) = state
                && let Some(motor_cmd) = publish_state(next_state, next_pulse)
            {
                wanted = motor_cmd;
            }
        };
        if LIFECYCLE.is_shutting_down() {
            if let Some(entry) = lock().iter_mut().find(|entry| entry.id == id) {
                entry.exiting_write = true;
            }
            if !wrote.is_null() && reports.output > 0 {
                let final_pkt =
                    build_release_report(kind, over_bt, reports.output, sent_rgb.is_some());
                let _ = write(handle, wrote, &final_pkt);
            }
        }
        tracing::info!(
            reason = why,
            device = kind.display_name(),
            over_bt,
            "PlayStation pad disconnected"
        );
        // Explicitly release DualSense triggers on normal disconnect to prevent latched stiffness.
        if !LIFECYCLE.is_shutting_down() {
            disengage_dualsense_triggers(handle, wrote, kind, over_bt, reports.output);
        }
        detach_pad(id);
        // SAFETY: ours, and nothing uses them any more.
        unsafe {
            for event in [event, wrote] {
                if !event.is_null() {
                    CloseHandle(event);
                }
            }
            CloseHandle(handle);
        }
    }

    /// Sends DualSense mode `0x05` (actuator off) to both triggers when applicable.
    fn disengage_dualsense_triggers(
        dev_handle: HANDLE,
        write_evt: HANDLE,
        device: Sony,
        over_bt: bool,
        out_len: usize,
    ) {
        if device != Sony::DualSense || out_len == 0 || write_evt.is_null() {
            return;
        }
        let pkt =
            rumble_report_with_lightbar(device, over_bt, out_len, 0, 0, Triggers::both_off(), None);
        if !write(dev_handle, write_evt, &pkt) {
            tracing::debug!(
                device = device.display_name(),
                over_bt,
                "DualSense trigger-disengage packet write failed"
            );
        }
    }

    /// The pad at `path` opened for reading and writing, which pad it is and
    /// whether it is the DualShock 4 adapter; `None` when it is something
    /// else or cannot be opened.
    fn open(path: &[u16]) -> Option<(HANDLE, Reports, Sony, bool)> {
        let mut name = path.to_vec();
        name.push(0);
        // SAFETY: a terminated path; no security attributes or template.
        let handle = unsafe {
            CreateFileW(
                name.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED,
                std::ptr::null_mut(),
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            return None;
        }
        let mut attributes = HIDD_ATTRIBUTES {
            Size: size_of::<HIDD_ATTRIBUTES>() as u32,
            ..Default::default()
        };
        // SAFETY: an open device and room for its attributes.
        let ours = unsafe { HidD_GetAttributes(handle, &mut attributes) }
            .then(|| Sony::of(attributes.VendorID, attributes.ProductID))
            .flatten();
        if let Some(pad) = ours
            && let Some(reports) = Reports::for_device(handle)
        {
            let dongle = attributes.VendorID == SONY && attributes.ProductID == DONGLE;
            return Some((handle, reports, pad, dongle));
        }
        // SAFETY: just opened.
        unsafe { CloseHandle(handle) };
        None
    }

    /// The device paths of the HID devices present, without terminators
    /// (also [`super::super::generic`]'s scan).
    pub(in super::super) fn hid_paths() -> Vec<Vec<u16>> {
        let mut paths = Vec::new();
        // SAFETY: plain queries into buffers we own; the list is destroyed
        // before returning.
        unsafe {
            let mut guid = std::mem::zeroed();
            HidD_GetHidGuid(&mut guid);
            let dev_info = SetupDiGetClassDevsW(
                &guid,
                std::ptr::null(),
                std::ptr::null_mut(),
                DIGCF_PRESENT | DIGCF_DEVICEINTERFACE,
            );
            if dev_info == INVALID_HANDLE_VALUE as isize {
                return paths;
            }
            for index in 0.. {
                let mut interface = SP_DEVICE_INTERFACE_DATA {
                    cbSize: size_of::<SP_DEVICE_INTERFACE_DATA>() as u32,
                    ..std::mem::zeroed()
                };
                let enum_ok = SetupDiEnumDeviceInterfaces(
                    dev_info,
                    std::ptr::null(),
                    &guid,
                    index,
                    &mut interface,
                );
                if enum_ok == 0 {
                    break;
                }
                let mut size = 0;
                SetupDiGetDeviceInterfaceDetailW(
                    dev_info,
                    &interface,
                    std::ptr::null_mut(),
                    0,
                    &mut size,
                    std::ptr::null_mut(),
                );
                if size == 0 {
                    continue;
                }
                // u64s keep the detail's alignment.
                let mut buffer = vec![0u64; (size as usize).div_ceil(8)];
                let detail = buffer
                    .as_mut_ptr()
                    .cast::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>();
                (*detail).cbSize = size_of::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>() as u32;
                let detail_ok = SetupDiGetDeviceInterfaceDetailW(
                    dev_info,
                    &interface,
                    detail,
                    size,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                );
                if detail_ok == 0 {
                    continue;
                }
                let start = std::ptr::addr_of!((*detail).DevicePath).cast::<u16>();
                let room = (size as usize
                    - std::mem::offset_of!(SP_DEVICE_INTERFACE_DETAIL_DATA_W, DevicePath))
                    / 2;
                let wide = std::slice::from_raw_parts(start, room);
                let end = wide.iter().position(|&c| c == 0).unwrap_or(room);
                paths.push(wide[..end].to_vec());
            }
            SetupDiDestroyDeviceInfoList(dev_info);
        }
        paths
    }
}

#[cfg(test)]
mod tests {
    /// A title effect on one trigger does not override fallback rumble on the other trigger.
    #[test]
    fn trigger_source_blending_is_independent_per_side() {
        use super::{Triggers, blend_trigger_sources};
        let mut snap = [0u8; 11];
        snap[..4].copy_from_slice(&[0x25, 0x44, 0x00, 0x07]);
        let mut rumble = [0u8; 11];
        rumble[0] = 0x26;
        rumble[9] = 40;
        let title_only = Triggers::pair([0; 11], snap);
        let rumble_both = Triggers::pair(rumble, rumble);
        let blended = blend_trigger_sources(title_only, rumble_both);
        assert_eq!(blended.left, rumble);
        assert_eq!(blended.right, snap);
        assert_eq!(
            blend_trigger_sources(Triggers::default(), rumble_both),
            rumble_both
        );
        assert_eq!(
            blend_trigger_sources(title_only, Triggers::default()),
            title_only
        );
    }

    #[test]
    fn a_playstation_pad_is_found_by_its_device_path() {
        use super::{Sony, in_path};
        let usb = r"\\?\HID#VID_054C&PID_0CE6&MI_03#8&1a2b3c&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        let bluetooth = r"\\?\hid#{00001124-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0ce6#9&2b3c4d&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        let edge = r"\\?\HID#VID_054C&PID_0DF2#7&aa&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        let ds4 = r"\\?\HID#VID_054C&PID_09CC#7&bb&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        let xbox =
            r"\\?\HID#VID_045E&PID_0B13&IG_00#7&cc&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        let sony_other =
            r"\\?\HID#VID_054C&PID_1234#7&dd&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        assert_eq!(in_path(usb), Some(Sony::DualSense));
        assert_eq!(in_path(bluetooth), Some(Sony::DualSense));
        assert_eq!(in_path(edge), Some(Sony::DualSense));
        assert_eq!(in_path(ds4), Some(Sony::DualShock4));
        assert_eq!(in_path(xbox), None);
        assert_eq!(in_path(sony_other), None);
        // Sony headphones share the vendor id: not a pad.
        let headphones = r"\\?\hid#{0000111e-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0d58#a&2&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        assert_eq!(in_path(headphones), None);
        assert_eq!(in_path("no ids here"), None);
    }

    use super::*;

    #[test]
    fn automatic_input_prefers_the_remapper_in_any_slot_and_falls_back_to_hid() {
        let physical = PadState {
            buttons: A,
            ..PadState::default()
        };
        let remapped = PadState {
            buttons: Y,
            ..PadState::default()
        };
        let mut assigned = [None; super::super::PADS];
        let none = [None; super::super::PADS];
        let xinput = [None, None, Some(remapped), None];

        assert_eq!(
            slots(Mode::Auto, none, &mut assigned, || vec![(1, physical)])[0],
            Some(physical)
        );
        assert_eq!(
            slots(Mode::Auto, xinput, &mut assigned, || panic!(
                "HID not needed"
            )),
            xinput
        );
        assert_eq!(
            slots(Mode::Off, none, &mut assigned, || panic!("HID disabled")),
            none
        );
        assert_eq!(
            slots(Mode::Auto, none, &mut assigned, || vec![(2, physical)])[0],
            Some(physical)
        );
    }

    #[test]
    fn a_surviving_hid_pad_keeps_its_slot_through_disconnect_and_reconnect() {
        let pressing = |buttons| PadState {
            buttons,
            ..PadState::default()
        };
        let (a, b, x) = (pressing(A), pressing(B), pressing(X));
        let xinput = [None, Some(x), None, None];
        let mut assigned = [None; super::super::PADS];
        assert_eq!(
            slots(Mode::Both, xinput, &mut assigned, || vec![(7, a), (8, b)]),
            [Some(a), Some(x), Some(b), None]
        );
        assert_eq!(
            slots(Mode::Both, xinput, &mut assigned, || vec![(8, b)]),
            [None, Some(x), Some(b), None]
        );
        assert_eq!(
            slots(Mode::Both, xinput, &mut assigned, || vec![(8, b), (9, a)]),
            [Some(a), Some(x), Some(b), None]
        );
    }

    #[test]
    fn the_pairing_report_holds_the_address() {
        let mut pairing = [0u8; 20];
        pairing[0] = 0x09;
        pairing[1..7].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(mac(&pairing), Some([1, 2, 3, 4, 5, 6]));
        // a pad that answered with nothing cannot be told apart
        assert_eq!(mac(&[0x09; 1]), None);
        assert_eq!(mac(&[0x09, 0, 0, 0, 0, 0, 0]), None);
    }

    #[test]
    fn a_usb_report_reads_as_a_pad() {
        let mut report = [0u8; 64];
        report[0] = 0x01;
        report[1..5].copy_from_slice(&[0, 255, 128, 128]); // left stick: left, down
        report[5] = 255; // L2
        report[8] = 0x20 | 2; // cross, D-pad right
        report[9] = 0x20 | 0x01; // options, L1
        let pad = parse(Sony::DualSense, &report, false).unwrap();
        assert_eq!(pad.buttons, A | RIGHT | MENU | LEFT_SHOULDER);
        assert_eq!(
            (pad.left_x, pad.left_y, pad.left_trigger),
            (-1.0, -1.0, 1.0)
        );
        assert!(pad.right_x.abs() < 0.01 && pad.right_y.abs() < 0.01);
    }

    #[test]
    fn bluetooth_reports_read_one_byte_further_in() {
        let mut report = [0u8; 78];
        report[0] = 0x31;
        report[2..6].copy_from_slice(&[128, 0, 255, 128]); // left up, right right
        report[7] = 255; // R2
        report[9] = 0x80 | 8; // triangle, D-pad centred
        let pad = parse(Sony::DualSense, &report, true).unwrap();
        assert_eq!(pad.buttons, Y);
        assert_eq!(
            (pad.left_y, pad.right_x, pad.right_trigger),
            (1.0, 1.0, 1.0)
        );
        // the same bytes over USB are not a pad report
        assert_eq!(parse(Sony::DualSense, &report, false), None);
    }

    #[test]
    fn the_short_bluetooth_report_reads_too() {
        let mut report = [0u8; 78];
        report[0] = 0x01;
        report[1..5].copy_from_slice(&[128; 4]);
        report[5] = 0x40 | 4; // circle, D-pad down
        report[7] = 0x02; // touchpad click
        report[8] = 128; // L2 halfway
        let pad = parse(Sony::DualSense, &report, true).unwrap();
        assert_eq!(pad.buttons, B | DOWN | VIEW);
        assert!((pad.left_trigger - 0.5).abs() < 0.01);
    }

    // Ported from VIscosity's hid.rs tests (commit d8db7a0), adapted to
    // this reader: sticks centre at 127.5 here, so 128 reads as nearly 0.

    /// A DualSense USB report: sticks, triggers, counter, three button
    /// bytes, the rest zero.
    fn dualsense_usb(sticks: [u8; 4], triggers: [u8; 2], buttons: [u8; 3]) -> Vec<u8> {
        let mut r = vec![0u8; 64];
        r[0] = 0x01u8;
        r[1..5].copy_from_slice(&sticks);
        r[5..7].copy_from_slice(&triggers);
        r[8..11].copy_from_slice(&buttons);
        r
    }

    fn at_rest(v: f32) -> bool {
        v.abs() < 0.01
    }

    #[test]
    fn a_dualsense_on_usb_reads_as_a_console_pad() {
        // Cross, R1, Options, D-pad down-left; left stick fully up and
        // left, right stick at rest, L2 full.
        let r = dualsense_usb([0, 0, 128, 128], [255, 0], [0x20 | 5, 0x02 | 0x20, 0]);
        let pad = parse(Sony::DualSense, &r, false).unwrap();
        assert_eq!(pad.buttons, A | RIGHT_SHOULDER | MENU | DOWN | LEFT);
        assert_eq!((pad.left_x, pad.left_y), (-1.0, 1.0));
        assert!(at_rest(pad.right_x) && at_rest(pad.right_y));
        assert_eq!((pad.left_trigger, pad.right_trigger), (1.0, 0.0));
    }

    #[test]
    fn a_dualsense_on_bluetooth_reads_in_both_report_forms() {
        // The full report: the USB layout one byte later.
        let usb = dualsense_usb([255, 255, 0, 255], [0, 128], [0x80 | 8, 0x40, 0x02]);
        let mut full = vec![0x31, 0x00];
        full.extend(&usb[1..]);
        full.resize(78, 0);
        let pad = parse(Sony::DualSense, &full, true).unwrap();
        assert_eq!(pad, parse(Sony::DualSense, &usb, false).unwrap());
        assert_eq!(pad.buttons, Y | LEFT_STICK | VIEW);
        assert_eq!(
            (pad.left_x, pad.left_y, pad.right_x, pad.right_y),
            (1.0, -1.0, -1.0, -1.0)
        );
        // The short report before the full ones are asked for: buttons
        // before triggers.
        let short = [0x01, 128, 128, 128, 128, 0x10, 0x01, 0, 0, 255];
        let pad = parse(Sony::DualSense, &short, true).unwrap();
        assert_eq!(pad.buttons, X | UP | LEFT_SHOULDER);
        assert_eq!(pad.right_trigger, 1.0);
    }

    #[test]
    fn a_dualshock_4_reads_on_usb_and_bluetooth() {
        let mut usb = vec![0u8; 64];
        usb[0] = 0x01u8;
        usb[1..5].copy_from_slice(&[128, 128, 255, 0]);
        usb[5] = 0x40 | 2; // circle, D-pad right
        usb[6] = 0x10 | 0x80; // share, R3
        usb[7] = 0x02; // touchpad click
        usb[8] = 0;
        usb[9] = 255;
        let pad = parse(Sony::DualShock4, &usb, false).unwrap();
        assert_eq!(pad.buttons, B | RIGHT | VIEW | RIGHT_STICK);
        assert_eq!(
            (pad.right_x, pad.right_y, pad.right_trigger),
            (1.0, 1.0, 1.0)
        );
        assert!(at_rest(pad.left_x) && at_rest(pad.left_y) && pad.left_trigger == 0.0);
        // The same 0x01 report on Bluetooth, before the full ones: the 10
        // bytes the pad sends then.
        assert_eq!(parse(Sony::DualShock4, &usb[..10], true), Some(pad));
        // The full Bluetooth report: two bytes further in.
        let mut bt = vec![0x11, 0xC0, 0x00];
        bt.extend(&usb[1..]);
        bt.resize(547, 0);
        assert_eq!(parse(Sony::DualShock4, &bt, true), Some(pad));
        // Reports that are not input state, or too short.
        assert_eq!(parse(Sony::DualShock4, &[0x05, 0, 0], false), None);
        assert_eq!(parse(Sony::DualShock4, &usb[..9], false), None);
        assert_eq!(parse(Sony::DualSense, &[], false), None);
        // A DualShock 4 report is not a DualSense's, nor the other way.
        assert_eq!(parse(Sony::DualSense, &bt, true), None);
        assert_eq!(parse(Sony::DualShock4, &[0x31; 78], true), None);
    }

    #[test]
    fn the_adapter_without_a_pad_reads_as_no_pad() {
        let mut report = [0u8; 64];
        report[0] = 0x01;
        assert!(!dongle_empty(&report));
        report[31] = 0x04;
        assert!(dongle_empty(&report));
        // only the 64-byte USB report says so
        assert!(!dongle_empty(&report[..32]));
    }

    #[test]
    fn a_bluetooth_serial_number_holds_the_address_last_byte_first() {
        let pairing = Some([0x56, 0x34, 0x12, 0xEF, 0xCD, 0xAB]);
        assert_eq!(serial_mac("abcdef123456"), pairing);
        assert_eq!(serial_mac("AB:CD:EF:12:34:56"), pairing);
        assert_eq!(serial_mac("ab-cd-ef-12-34-56"), pairing);
        assert_eq!(serial_mac("000000000000"), None);
        assert_eq!(serial_mac("abcdef12345"), None);
        assert_eq!(serial_mac("abcdef1234567"), None);
        assert_eq!(serial_mac("Wireless Controller"), None);
        assert_eq!(serial_mac(""), None);
    }

    #[test]
    fn the_crc_is_ieee_crc_32() {
        assert_eq!(crc32(&[b"1234", b"56789"]), 0xCBF4_3926);
    }

    #[test]
    fn rumble_reports_put_the_motors_where_sony_reads_them() {
        let none = Triggers::default();
        let r = rumble_report(Sony::DualSense, false, 48, 0xFF00, 0x8000, none);
        assert_eq!(r.len(), 48);
        assert_eq!(&r[..5], &[0x02, 0x03, 0x00, 0x80, 0xFF]);
        let r = rumble_report(Sony::DualShock4, false, 32, 0x1000, 0x2000, none);
        assert_eq!(r.len(), 32);
        assert_eq!(&r[..6], &[0x05, 0x01, 0x00, 0x00, 0x20, 0x10]);
        // Over Bluetooth the CRC ends the 78-byte report however long the
        // write is.
        for pad in [Sony::DualSense, Sony::DualShock4] {
            for length in [78, 547] {
                let r = rumble_report(pad, true, length, 0xFFFF, 0, Triggers::default());
                assert_eq!(r.len(), length);
                let crc = crc32(&[&[0xA2], &r[..74]]);
                assert_eq!(&r[74..78], &crc.to_le_bytes());
                assert!(r[78..].iter().all(|&b| b == 0));
            }
        }
        let r = rumble_report(Sony::DualSense, true, 547, 0xFFFF, 0, Triggers::default());
        assert_eq!(&r[..7], &[0x31, 0x00, 0x10, 0x03, 0x00, 0x00, 0xFF]);
        let r = rumble_report(Sony::DualShock4, true, 547, 0xFFFF, 0, Triggers::default());
        assert_eq!(&r[..8], &[0x11, 0xC0, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF]);
    }

    #[test]
    fn dualsense_reports_carry_trigger_effects() {
        let triggers = Triggers {
            right: [0x06, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            left: [0x03, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        };
        let r = rumble_report(Sony::DualSense, false, 48, 0, 0, triggers);
        assert_eq!(r[1], 0x03 | 0x04 | 0x08);
        assert_eq!(&r[11..22], &triggers.right);
        assert_eq!(&r[22..33], &triggers.left);

        // Bluetooth moves the shared part three bytes in, so the effects do
        // too.
        let r = rumble_report(Sony::DualSense, true, 547, 0, 0, triggers);
        assert_eq!(r[3], 0x03 | 0x04 | 0x08);
        assert_eq!(&r[13..24], &triggers.right);
        assert_eq!(&r[24..35], &triggers.left);

        // The DualShock 4 has no adaptive triggers; only the motors.
        let r = rumble_report(Sony::DualShock4, false, 32, 0, 0, triggers);
        assert_eq!(r[1], 0x01);
        assert!(r[2..].iter().all(|&b| b == 0));
    }

    #[test]
    fn trigger_levels_use_the_vibration_form_and_release_cleanly() {
        let eff = vibration(1.0);
        assert_eq!(eff[0], 0x26);
        assert_eq!(&eff[1..3], &[0xFF, 0x03]);
        assert_eq!(&eff[3..7], &[0xFF, 0xFF, 0xFF, 0x3F]);
        assert_eq!(eff[9], 80);
        assert_eq!(vibration(0.0), [0u8; 11]);

        let cur_active = Triggers::pair(eff, [0u8; 11]);
        let next_off = resolve_trigger_transition(cur_active, Triggers::default());
        assert_eq!(next_off.left, effect_off());
        assert_eq!(next_off.right, [0u8; 11]);
    }

    #[test]
    fn title_presets_encode_multi_position_and_lightbar() {
        let pistol = title_presets::resistance([1, 1, 1, 1, 1, 1, 1, 1, 2, 1]);
        assert_eq!(pistol[0], 0x21);
        assert_eq!(&pistol[1..3], &[0xFF, 0x03]);
        // Zone 8 has strength 2 (encoded 1), others have strength 1 (encoded 0).
        let packed = u32::from_le_bytes(pistol[3..7].try_into().unwrap());
        assert_eq!((packed >> (3 * 8)) & 0x7, 1);
        assert_eq!((packed >> (3 * 7)) & 0x7, 0);

        let brake = title_presets::resistance(title_presets::VEH_BRAKE_HEAVY);
        assert_eq!(brake[0], 0x21);
        // Zones 0..=2 disabled (0), zones 3..=9 enabled -> 0b11_1111_1000 = 0x03F8.
        assert_eq!(&brake[1..3], &[0xF8, 0x03]);

        let (none, magenta) = (Triggers::default(), Some(title_presets::LIGHTBAR_MAGENTA));
        let ds_usb = rumble_report_with_lightbar(Sony::DualSense, false, 48, 0, 0, none, magenta);
        assert_eq!(ds_usb[2] & 0x04, 0x04);
        assert_eq!(&ds_usb[45..48], &[0xF3, 0x30, 0xD9]);

        let red = Some(title_presets::LIGHTBAR_RED);
        let ds_bt = rumble_report_with_lightbar(Sony::DualSense, true, 547, 0, 0, none, red);
        assert_eq!(ds_bt[4] & 0x04, 0x04);
        assert_eq!(&ds_bt[47..50], &[0xFF, 0x00, 0x00]);
    }

    #[test]
    fn dualshock4_rgb_output_covers_usb_bluetooth_and_reset() {
        let lit = |bt, len, low, high, rgb| {
            let none = Triggers::default();
            rumble_report_with_lightbar(Sony::DualShock4, bt, len, low, high, none, Some(rgb))
        };
        let ds4_usb = lit(false, 32, 0x8000, 0x4000, title_presets::LIGHTBAR_MAGENTA);
        assert_eq!(ds4_usb[0], 0x05u8);
        assert_eq!(ds4_usb[1], 0x03u8);
        assert_eq!((ds4_usb[4], ds4_usb[5]), (0x40, 0x80));
        assert_eq!(&ds4_usb[6..9], &title_presets::LIGHTBAR_MAGENTA);

        let ds4_bt = lit(true, 547, 0x2000, 0x1000, title_presets::LIGHTBAR_RED);
        assert_eq!(ds4_bt[0], 0x11u8);
        assert_eq!(ds4_bt[1], 0xC0u8);
        assert_eq!(ds4_bt[3], 0x03u8);
        assert_eq!((ds4_bt[6], ds4_bt[7]), (0x10, 0x20));
        assert_eq!(&ds4_bt[8..11], &title_presets::LIGHTBAR_RED);
        let expected_crc = crc32(&[&[0xA2], &ds4_bt[..74]]);
        assert_eq!(&ds4_bt[74..78], &expected_crc.to_le_bytes());

        let reset_pkt = build_release_report(Sony::DualShock4, false, 32, true);
        assert_eq!(reset_pkt[1], 0x03u8);
        assert_eq!((reset_pkt[4], reset_pkt[5]), (0, 0));
        assert_eq!(&reset_pkt[6..9], &DEFAULT_LIGHTBAR_RGB);

        let motors_only =
            rumble_report(Sony::DualShock4, false, 32, 0x8000, 0, Triggers::default());
        assert_eq!(motors_only[1], 0x01u8);
        assert_eq!(&motors_only[6..9], &[0, 0, 0]);
    }

    #[test]
    fn sony_pads_are_known_by_vendor_and_product() {
        assert_eq!(Sony::of(0x054C, 0x0CE6), Some(Sony::DualSense));
        assert_eq!(Sony::of(0x054C, 0x0DF2), Some(Sony::DualSense));
        assert_eq!(Sony::of(0x054C, 0x05C4), Some(Sony::DualShock4));
        assert_eq!(Sony::of(0x054C, 0x09CC), Some(Sony::DualShock4));
        assert_eq!(Sony::of(0x054C, 0x0BA0), Some(Sony::DualShock4));
        assert_eq!(Sony::of(0x054C, 0x0268), None); // DualShock 3
        assert_eq!(Sony::of(0x045E, 0x0B12), None);
    }

    #[test]
    fn config_parsers_handle_whitespace_case_and_aliases() {
        assert_eq!(parse_trigger_policy(None), TriggerPolicy::AutoAttach);
        assert_eq!(parse_trigger_policy(Some("")), TriggerPolicy::AutoAttach);
        assert_eq!(parse_trigger_policy(Some("   ")), TriggerPolicy::AutoAttach);
        assert_eq!(parse_trigger_policy(Some("0")), TriggerPolicy::Inactive);
        assert_eq!(parse_trigger_policy(Some("0 ")), TriggerPolicy::Inactive);
        assert_eq!(parse_trigger_policy(Some(" off ")), TriggerPolicy::Inactive);
        assert_eq!(parse_trigger_policy(Some("FALSE")), TriggerPolicy::Inactive);
        assert_eq!(parse_trigger_policy(Some("1 ")), TriggerPolicy::Forced);
        assert_eq!(parse_trigger_policy(Some(" true ")), TriggerPolicy::Forced);
        assert_eq!(parse_trigger_policy(Some("2 ")), TriggerPolicy::FixedTest);
        assert_eq!(parse_trigger_policy(Some(" 3 ")), TriggerPolicy::PresetDemo);

        assert_eq!(parse_hid_mode(None), Mode::Auto);
        assert_eq!(parse_hid_mode(Some("0 ")), Mode::Off);
        assert_eq!(parse_hid_mode(Some(" off ")), Mode::Off);
        assert_eq!(parse_hid_mode(Some("1 ")), Mode::Both);

        assert!(parse_bool_flag(Some("1")));
        assert!(parse_bool_flag(Some("1 ")));
        assert!(parse_bool_flag(Some(" true ")));
        assert!(!parse_bool_flag(Some("0 ")));
        assert!(!parse_bool_flag(None));

        assert!(parse_wall_rumble_override(Some("wall")));
        assert!(parse_wall_rumble_override(Some("wall ")));
        assert!(parse_wall_rumble_override(Some(" WALL ")));
        assert!(!parse_wall_rumble_override(Some("0 ")));
        assert!(!parse_wall_rumble_override(None));

        let wall_pkt = encode_scalar_trigger(1.0, true);
        assert_eq!(wall_pkt[0], 0x21u8);
        assert_eq!(wall_pkt[9], 0u8);
        let vib_pkt = encode_scalar_trigger(1.0, false);
        assert_eq!(vib_pkt[0], 0x26u8);
        assert_eq!(vib_pkt[9], 80u8);
    }

    #[test]
    fn shutdown_release_packet_disengages_motors_and_triggers() {
        let usb_pkt = build_release_report(Sony::DualSense, false, 48, false);
        assert_eq!(usb_pkt[0], 0x02u8);
        assert_eq!(usb_pkt[1], 0x0F);
        assert_eq!(usb_pkt[2] & 0x04, 0);
        assert_eq!((usb_pkt[3], usb_pkt[4]), (0, 0));
        assert_eq!(&usb_pkt[11..22], &effect_off());
        assert_eq!(&usb_pkt[22..33], &effect_off());

        let bt_pkt = build_release_report(Sony::DualSense, true, 547, true);
        assert_eq!(bt_pkt[0], 0x31u8);
        assert_eq!(bt_pkt[3], 0x0F);
        assert_eq!(bt_pkt[4] & 0x04, 0x04);
        assert_eq!((bt_pkt[5], bt_pkt[6]), (0, 0));
        assert_eq!(&bt_pkt[13..24], &effect_off());
        assert_eq!(&bt_pkt[24..35], &effect_off());
        assert_eq!(&bt_pkt[47..50], &DEFAULT_LIGHTBAR_RGB);
        let expected_crc = crc32(&[&[0xA2], &bt_pkt[..74]]);
        assert_eq!(&bt_pkt[74..78], &expected_crc.to_le_bytes());

        let ds4_pkt = build_release_report(Sony::DualShock4, false, 32, false);
        assert_eq!(&ds4_pkt[..6], &[0x05, 0x01, 0x00, 0x00, 0x00, 0x00]);
    }

    /// With a pad connected: sends the fixed test effect (feedback on the
    /// right trigger, a weapon stop on the left) for a few seconds. A pad that
    /// takes it is easy to tell from one that does not.
    #[cfg(windows)]
    #[test]
    #[ignore = "needs a pad: cargo test -p pegasus-hle connected_playstation_triggers -- --ignored --nocapture"]
    fn connected_playstation_triggers() {
        use std::time::{Duration, Instant};
        // `test_mode` is read once, and nothing else has asked yet.
        // SAFETY: this test runs by itself; no other thread reads the environment.
        unsafe { std::env::set_var("PEGASUS_DS_TRIGGERS", "2") };
        let found = Instant::now();
        while pads().is_empty() && found.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(100));
        }
        eprintln!("sending the fixed trigger effect for 8 seconds");
        std::thread::sleep(Duration::from_secs(8));
    }

    #[test]
    fn zero_intensity_and_subthreshold_rumble_never_latch_stiff() {
        let off_vib = super::super::ps5_trigger::synthesize_packet(
            super::super::ps5_trigger::TriggerEffect::ContinuousVibration {
                start_zone: 0,
                intensity: 0,
                frequency_hz: 40,
            },
        );
        assert_eq!(off_vib, effect_off());
        assert_eq!(encode_scalar_trigger(0.05, false), [0u8; 11]);
        assert_eq!(encode_scalar_trigger(0.05, true), [0u8; 11]);
        let held = Triggers::pair([0; 11], vibration(0.5));
        let next = resolve_trigger_transition(held, Triggers::default());
        assert_eq!(next.right, effect_off());
    }

    #[test]
    fn lightbar_parser_accepts_off_named_and_hex_values() {
        let cases: &[(&str, Option<[u8; 3]>)] = &[
            ("off", Some([0, 0, 0])),
            (" OFF ", Some([0, 0, 0])),
            ("#FF0080", Some([0xFF, 0x00, 0x80])),
            ("red ", Some(title_presets::LIGHTBAR_RED)),
            ("bogus", None),
        ];
        for &(input, expected) in cases {
            assert_eq!(parse_lightbar_color(input), expected, "input={input:?}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn teardown_is_idempotent_across_cold_disconnect_and_concurrent_detach() {
        use super::super as gi;
        use std::sync::Mutex;
        use std::time::{Duration, Instant};

        static SERIALIZE_TEST: Mutex<()> = Mutex::new(());
        let _lock = SERIALIZE_TEST.lock().unwrap_or_else(|e| e.into_inner());

        struct CleanupGuard;
        impl Drop for CleanupGuard {
            fn drop(&mut self) {
                LIFECYCLE.set_shutting_down(false);
                LIFECYCLE.set_attached(false);
                propagate_hook_state();
                reset_effect_bank();
                gi::haptics::reset_test_state();
            }
        }
        let _cleanup = CleanupGuard;

        // Cold shutdown with zero attached pads is idempotent and leaves haptics unstarted.
        gi::shutdown();
        gi::shutdown();
        assert!(!gi::stop_playstation_rumble());
        assert!(!gi::haptics::worker_is_active_for_test());
        assert_eq!(triggers(), Triggers::zeroed());

        LIFECYCLE.set_shutting_down(false);
        gi::haptics::reset_test_state();

        // Mid-effect disconnect clears trigger/lightbar state and deactivates PS5 hooks.
        let snap_pkt =
            gi::ps5_trigger::synthesize_packet(gi::ps5_trigger::TriggerEffect::SectionSnap {
                begin_zone: 2,
                release_zone: 6,
                force: 8,
            });
        let live_trig = Triggers::pair([0; 11], snap_pkt);
        host::register_mock_pad(9101, true);
        EFFECTS.store_title_triggers(live_trig);
        EFFECTS.store_title_rgb(Some(title_presets::LIGHTBAR_RED));
        assert_eq!(triggers(), live_trig);
        assert_eq!(active_lightbar(), Some(title_presets::LIGHTBAR_RED));

        host::detach_pad(9101);
        assert!(!LIFECYCLE.is_attached());
        assert_eq!(triggers(), Triggers::zeroed());
        assert_eq!(active_lightbar(), None);
        let off_step = resolve_trigger_transition(live_trig, triggers());
        assert_eq!(off_step.right, effect_off());

        // Back to back after the detach, as a release guard and exit both do.
        for _ in 0..2 {
            gi::shutdown();
        }
        assert!(!gi::stop_playstation_rumble());

        // Concurrent detach during active shutdown wakes `stop_rumble` promptly.
        LIFECYCLE.set_shutting_down(false);
        gi::haptics::reset_test_state();
        host::register_mock_pad(9102, true);
        EFFECTS.store_title_triggers(live_trig);

        let worker = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(18));
            let pkt = build_release_report(Sony::DualSense, false, 48, true);
            assert_eq!(&pkt[11..22], &effect_off());
            assert_eq!(&pkt[22..33], &effect_off());
            host::detach_pad(9102);
        });
        let t0 = Instant::now();
        let had_active_pad = stop_rumble();
        assert!(had_active_pad);
        assert!(t0.elapsed() < Duration::from_millis(200));
        worker.join().unwrap();

        gi::shutdown();
        let second_stop = stop_rumble();
        assert!(!second_stop);
        let (lt, rt) = (1.0_f32, 1.0_f32);
        set_levels(lt, rt);
        assert_eq!(triggers(), Triggers::zeroed());
    }

    /// With a pad connected: rumbles each PlayStation pad for a second, then
    /// prints every change of state for `PEGASUS_PAD_SECONDS` (default 20).
    #[cfg(windows)]
    #[test]
    #[ignore = "needs a pad: cargo test -p pegasus-hle connected_playstation_pads -- --ignored --nocapture"]
    fn connected_playstation_pads() {
        use std::time::{Duration, Instant};
        let found = Instant::now();
        while pads().is_empty() && found.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(100));
        }
        let ids: Vec<u64> = pads().iter().map(|&(id, _)| id).collect();
        eprintln!("PlayStation pads: {ids:?}");
        for &id in &ids {
            rumble(id, 0xFFFF, 0x8000);
        }
        std::thread::sleep(Duration::from_secs(1));
        for &id in &ids {
            rumble(id, 0, 0);
        }
        let seconds = pegasus_core::env::var("PEGASUS_PAD_SECONDS")
            .ok()
            .and_then(|val| val.trim().parse::<u64>().ok())
            .unwrap_or(20);
        let end = Instant::now() + Duration::from_secs(seconds);
        let mut last = Vec::new();
        while Instant::now() < end {
            let now = pads();
            if now != last {
                for (id, pad) in &now {
                    eprintln!(
                        "pad {id}: buttons {:#06x} lt {:.2} rt {:.2} left ({:.2}, {:.2}) right ({:.2}, {:.2})",
                        pad.buttons,
                        pad.left_trigger,
                        pad.right_trigger,
                        pad.left_x,
                        pad.left_y,
                        pad.right_x,
                        pad.right_y
                    );
                }
                last = now;
            }
            std::thread::sleep(Duration::from_millis(8));
        }
    }
}
