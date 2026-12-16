//! Full Mouse & Keyboard support for PegasusVI (`PEGASUS_CONTROLS=auto|mnk|pad`)
//! plus interactive mouse cursor & pointer routing for the `F1` Settings Menu.
//!
//! - Official-grade Rockstar PC Native controls (RDR2 PC on-foot / `RMB` lock-on /
//!   `Tab` radial wheel with visible centered cursor + GTA V PC vehicle & aircraft +
//!   native PC menu navigation), with `Classic PC` & full `F1 -> Controls` remapping
//! - True 1:1 Direct Raw Mouse Camera (`crate::mousehook`, default on) with live
//!   fallback to velocity-filtered right-stick look (`PEGASUS_MOUSE_CAMERA=stick`)
//! - Native world map mouse (`crate::mapmouse`: cursor tracking, click waypoint,
//!   1:1 drag pan, cursor-pivot wheel zoom, auto cursor show/restore)
//! - Controls profiles (`PC Native` / `Classic PC` / `Custom`), fully mappable
//!   keyboard + `Mouse1..Mouse5`, 1-button Focus (`CapsLock` / `MMB` -> `LS+RS`),
//!   opt-in Walk key, default-on unarmed LMB melee, separate ADS aiming sensitivity
//!   (saved `look_sensitivity` never scaled), and non-UTF-8 safe `controls.ini`
//! - Vehicle & aircraft controls (`crate::vehicle`): default-on keyboard driving,
//!   1.5 s vehicle camera auto-center (`on` / `auto` / `off`), cinematic-aware Space
//!   handbrake, in-vehicle horn (`E`) / radio wheel (`Q`) / headlights (`H`) / duck (`X`) /
//!   drive-by weapon switch (`Tab`), RMB wheel strobe fix, GTA V PC pilot-seat aircraft
//!   binds, and `Alt` right-stick mouse mode for minigames
//! - Centre-locked 1x1 cursor clip while captured so relative Raw Input never stalls
//!   at window edges; automatic centered window-clipped cursor on the `Tab` radial wheel;
//!   auto release on `F1` menu / `F5` mod bridge / world map / focus loss / `Alt+Tab`

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    AtomicBool, AtomicI64, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use pegasus_game::prompts::{PromptContext, PromptPreference};

use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ControlsMode {
    #[default]
    Auto = 0,
    Mnk = 1,
    Pad = 2,
}

impl ControlsMode {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Mnk, Self::Pad];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Mnk => "mnk",
            Self::Pad => "pad",
        }
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Mnk,
            2 => Self::Pad,
            _ => Self::Auto,
        }
    }

    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "default" => Some(Self::Auto),
            "mnk" | "kbm" | "kb" | "mouse" | "keyboard" => Some(Self::Mnk),
            "pad" | "controller" | "gamepad" => Some(Self::Pad),
            _ => None,
        }
    }
}

/// Vehicle camera auto-center mode (`vehicle_auto_center` / `PEGASUS_VEHICLE_AUTO_CENTER`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AutoCenterMode {
    /// Stock title behavior: auto-center vehicle camera normally.
    #[default]
    On = 0,
    /// Hold camera free for 1.5 s after mouse motion, then auto-center smoothly.
    Auto = 1,
    /// Never auto-center vehicle camera while in a vehicle.
    Off = 2,
}

impl AutoCenterMode {
    pub const ALL: [Self; 3] = [Self::On, Self::Auto, Self::Off];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Auto => "auto",
            Self::Off => "off",
        }
    }

    pub const fn ini_value(self) -> &'static str {
        match self {
            Self::On => "1",
            Self::Auto => "auto",
            Self::Off => "0",
        }
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Auto,
            2 => Self::Off,
            _ => Self::On,
        }
    }

    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "auto" | "delay" | "pc" => Some(Self::Auto),
            "0" | "off" | "false" | "no" => Some(Self::Off),
            "1" | "on" | "true" | "yes" => Some(Self::On),
            _ => None,
        }
    }
}

/// Active input mode (`Auto`, `Mnk`, `Pad`), initialized from `PEGASUS_CONTROLS` / `controls.ini`
/// and editable live in `F1 -> Controls`.
pub fn controls_mode() -> ControlsMode {
    if !STORE_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
    ControlsMode::from_u8(INPUT_MODE.load(Ordering::Relaxed))
}

pub fn mnk_enabled() -> bool {
    controls_mode() != ControlsMode::Pad
}

static RAW_DX: AtomicI64 = AtomicI64::new(0);
static RAW_DY: AtomicI64 = AtomicI64::new(0);
static WHEEL_ACCUM: AtomicI64 = AtomicI64::new(0);
static MOUSE_BUTTONS: AtomicU32 = AtomicU32::new(0);
static CAPTURED: AtomicBool = AtomicBool::new(false);
static WAS_CAPTURED_BEFORE_MENU: AtomicBool = AtomicBool::new(false);
static LAST_HWND: AtomicUsize = AtomicUsize::new(0);
/// Tracks which Win32 window currently owns Raw Input registration and cursor capture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FocusTracker {
    raw_input_target: usize,
    captured_window: usize,
}

impl FocusTracker {
    fn should_register_raw(&self, hwnd: usize, force_retarget: bool) -> bool {
        if hwnd == 0 || self.raw_input_target == hwnd {
            return false;
        }
        force_retarget || self.raw_input_target == 0
    }

    fn owns_focus_loss(&self, hwnd: usize) -> bool {
        match (hwnd, self.captured_window) {
            (0, _) => false,
            (id, cap) if cap != 0 => cap == id,
            (id, _) => self.raw_input_target == 0 || self.raw_input_target == id,
        }
    }
}

static FOCUS_TRACKER: Mutex<FocusTracker> = Mutex::new(FocusTracker {
    raw_input_target: 0,
    captured_window: 0,
});
static STORE_INIT: AtomicBool = AtomicBool::new(false);
static INPUT_MODE: AtomicU8 = AtomicU8::new(ControlsMode::Auto as u8);
static MOUSE_CAMERA_DIRECT: AtomicBool = AtomicBool::new(true);
static MAP_MOUSE_ENABLED: AtomicBool = AtomicBool::new(true);
static PROMPT_PREF: AtomicU8 = AtomicU8::new(PromptPreference::Auto as u8);
static REBIND_CAPTURING: AtomicBool = AtomicBool::new(false);
static REBIND_LISTENING: AtomicBool = AtomicBool::new(false);
static REBIND_MOUSE_VK: AtomicU8 = AtomicU8::new(0);
static CONFIG_REV: AtomicU64 = AtomicU64::new(0);
static SENS_BITS: AtomicU32 = AtomicU32::new(0);
static INVERT_Y: AtomicBool = AtomicBool::new(false);
static WHEEL_INVERT: AtomicBool = AtomicBool::new(false);
/// `controls.ini` schema version (`2` = Detour 10 PC Native defaults: keyboard driving ON,
/// unarmed LMB melee ON, default vehicle/aircraft binds, `M` = 1-tap Map, `MMB` Focus).
const CONTROLS_SCHEMA_VERSION: u32 = 2;
/// `lmb_melee` / `PEGASUS_LMB_MELEE` (on by default in PC Native): on foot and unarmed,
/// LMB also presses melee (`B` on 1.0.2.1 standard scheme, `X` in Classic PC).
static LMB_MELEE: AtomicBool = AtomicBool::new(true);
/// True when `Profile::Classic` is active so unarmed LMB melee sends `X` (Scheme 1/3)
/// instead of `B` (default 1.0.2.1 Scheme 2/3).
static LMB_MELEE_USES_X: AtomicBool = AtomicBool::new(false);
/// `ads_sensitivity` / `PEGASUS_ADS_SENS` (1.0 by default): look sensitivity
/// multiplier while aiming a weapon on foot (stick and direct camera).
static ADS_SENS_BITS: AtomicU32 = AtomicU32::new(0);
/// Aiming a weapon on foot right now (set by `mnk_pad`, cleared on `discard_motion`).
static ARMED_AIMING: AtomicBool = AtomicBool::new(false);
/// `walk_scale` / `PEGASUS_WALK_SCALE`: left stick length while the walk key is held.
static WALK_SCALE_BITS: AtomicU32 = AtomicU32::new(0);
const DEFAULT_WALK_SCALE: f32 = 0.4;
static VEHICLE_AUTO_CENTER_MODE: AtomicU8 = AtomicU8::new(AutoCenterMode::On as u8);
static KEYBOARD_DRIVING: AtomicBool = AtomicBool::new(true);
/// Capture was released because the world map opened; restored when it closes.
static MAP_RELEASED: AtomicBool = AtomicBool::new(false);
/// Visible centered radial mouse cursor state while the `Tab` weapon/item wheel is open.
static WHEEL_CURSOR_WANTED: AtomicBool = AtomicBool::new(false);
static WHEEL_CURSOR_ACTIVE: AtomicBool = AtomicBool::new(false);
static WHEEL_CURSOR_RESTORE_CAPTURE: AtomicBool = AtomicBool::new(false);
static WHEEL_STICK_X_BITS: AtomicU32 = AtomicU32::new(0);
static WHEEL_STICK_Y_BITS: AtomicU32 = AtomicU32::new(0);
/// True while holding `right_stick_mouse` (default Alt) under direct camera
/// to steer the 360-degree Right Stick with the mouse (minigames).
static RIGHT_STICK_MOUSE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Cached map-open flag updated every 8 ms poll so high-rate `WM_INPUT` avoids
/// re-walking map pointers during gameplay.
static MAP_OPEN_HINT: AtomicBool = AtomicBool::new(false);
static LAST_MAP_POLL_US: AtomicU64 = AtomicU64::new(0);
const MAP_HINT_MAX_AGE_US: u64 = 50_000;
const WM_PEGASUS_SYNC_CURSOR: u32 = 0x8050; // WM_APP + 0x50
const WM_PEGASUS_SYNC_WHEEL_CURSOR: u32 = 0x8051; // WM_APP + 0x51
/// `F9` temporarily overrides `keyboard_driving` back to on-foot bindings
/// (kept off `F5` so external mod overlays have zero hotkey conflict).
const FORCE_ON_FOOT_VK: usize = 0x78; // VK_F9

pub fn right_stick_mouse_active() -> bool {
    RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed)
}

const MIN_SENS: f32 = 0.05;
const MAX_SENS: f32 = 10.0;
const MIN_ADS_SENS: f32 = 0.10;
const MAX_ADS_SENS: f32 = 2.00;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ControlMeta {
    pub(crate) key: &'static str,
    pub(crate) aliases: &'static [&'static str],
    pub(crate) label: &'static str,
    pub(crate) about: &'static str,
    pub(crate) default_text: &'static str,
}

const KEY_DRAG_LEFT: &str = "left_stick_drag";
const KEY_DRAG_RIGHT: &str = "right_stick_drag";
const KEY_FLIGHT_THROTTLE_UP: &str = "flight_throttle_up";
const KEY_FLIGHT_THROTTLE_DOWN: &str = "flight_throttle_down";
const KEY_FLIGHT_YAW_LEFT: &str = "flight_yaw_left";
const KEY_FLIGHT_YAW_RIGHT: &str = "flight_yaw_right";
const KEY_FLIGHT_PITCH_DOWN: &str = "flight_pitch_down";
const KEY_FLIGHT_PITCH_UP: &str = "flight_pitch_up";
const KEY_FLIGHT_ROLL_LEFT: &str = "flight_roll_left";
const KEY_FLIGHT_ROLL_RIGHT: &str = "flight_roll_right";
const KEY_FLIGHT_FIRE: &str = "flight_fire";
const KEY_FLIGHT_GEAR: &str = "flight_gear";

impl ControlMeta {
    const fn aliased(
        ini_key: &'static str,
        aliases: &'static [&'static str],
        title: &'static str,
        desc: &'static str,
        default_text: &'static str,
    ) -> ControlMeta {
        Self {
            key: ini_key,
            aliases,
            label: title,
            about: desc,
            default_text,
        }
    }

    const fn simple(
        ini_key: &'static str,
        title: &'static str,
        desc: &'static str,
        default_text: &'static str,
    ) -> ControlMeta {
        Self::aliased(ini_key, &[], title, desc, default_text)
    }

    const fn optional(
        ini_key: &'static str,
        title: &'static str,
        desc: &'static str,
    ) -> ControlMeta {
        Self::aliased(ini_key, &[], title, desc, "none")
    }
}

/// Ordered list of key/mouse bindings editable live in `F1 -> Controls`.
pub(crate) const CONTROLS: &[ControlMeta] = &[
    ControlMeta::optional(
        "walk",
        "Walk (hold)",
        "Hold to walk slowly (shortens left stick to walk_scale, default 0.4). Unbound unless set here or via PEGASUS_WALK_KEY.",
    ),
    ControlMeta::aliased(
        "move_up",
        &["moveup"],
        "Move forward / Gas",
        "Move forward on foot, or accelerate in a vehicle when Keyboard Driving is On.",
        "W",
    ),
    ControlMeta::aliased(
        "move_down",
        &["movedown"],
        "Move backward / Brake",
        "Move backward on foot, or brake/reverse in a vehicle when Keyboard Driving is On.",
        "S",
    ),
    ControlMeta::aliased(
        "move_left",
        &["moveleft"],
        "Move left / Steer left",
        "Strafe left on foot, or steer left in a vehicle.",
        "A",
    ),
    ControlMeta::aliased(
        "move_right",
        &["moveright"],
        "Move right / Steer right",
        "Strafe right on foot, or steer right in a vehicle.",
        "D",
    ),
    ControlMeta::aliased(
        "sprint",
        &["a"],
        "Sprint / Run (A)",
        "Xbox A: sprint on foot (menus use Enter / Space for confirm).",
        "Shift",
    ),
    ControlMeta::aliased(
        "jump",
        &["x", "melee"],
        "Jump / Climb (X)",
        "Xbox X: jump or climb on foot (Tab switches drive-by weapon in vehicles).",
        "Space",
    ),
    ControlMeta::aliased(
        "reload",
        &["b"],
        "Reload / Melee (B)",
        "Xbox B: reload or melee on foot, Cinematic Camera in vehicles (Esc / Backspace in menus).",
        "R",
    ),
    ControlMeta::aliased(
        "enter_vehicle",
        &["y"],
        "Enter / Interact (Y)",
        "Xbox Y: enter, hijack, or exit vehicles and interact in world.",
        "F",
    ),
    ControlMeta::simple(
        "interact",
        "Interact / Context (E)",
        "D-pad Right on foot, Greet in RMB lock-on, Next item in Tab wheel, Next tab in menus.",
        "E",
    ),
    ControlMeta::aliased(
        "weapon_wheel",
        &["lb"],
        "Weapon wheel (LB)",
        "Hold on foot for weapon/item wheel with radial cursor; tap in vehicles to switch weapon.",
        "Tab",
    ),
    ControlMeta::aliased(
        "cover",
        &["rb"],
        "Cover / Car fire (RB)",
        "Take cover on foot, Prev item in Tab wheel, Prev tab in menus, fire in vehicles.",
        "Q",
    ),
    ControlMeta::aliased(
        "crouch",
        &["ls"],
        "Crouch / Rest (LS)",
        "Left stick click: crouch or rest on foot, recenter map.",
        "Ctrl",
    ),
    ControlMeta::aliased(
        "look_behind",
        &["rs"],
        "Look behind (RS)",
        "Right stick click: look behind you on foot or in vehicles.",
        "C",
    ),
    ControlMeta::simple(
        "focus",
        "Focus / Eagle Eye (LS+RS)",
        "Presses LS + RS together in one button (default CapsLock, Mouse3).",
        "CapsLock, Mouse3",
    ),
    ControlMeta::simple(
        "handbrake",
        "Driving handbrake (A)",
        "Vehicle handbrake when Keyboard Driving is On (yields to X in Cinematic Camera for Auto Drive).",
        "Space",
    ),
    ControlMeta::simple(
        "horn",
        "Horn (in vehicle)",
        "Hold to sound the horn while driving (presses LS; requires Keyboard Driving).",
        "E",
    ),
    ControlMeta::simple(
        "radio_wheel",
        "Radio / Vehicle menu",
        "While driving (Keyboard Driving): presses D-pad Left for radio / vehicle menu.",
        "Q",
    ),
    ControlMeta::simple(
        "headlights",
        "Headlights (in vehicle)",
        "While driving (Keyboard Driving): toggles headlights / convertible roof (D-pad Right).",
        "H",
    ),
    ControlMeta::simple(
        "duck",
        "Duck (in vehicle)",
        "While driving (Keyboard Driving): hold to duck in vehicle (presses A).",
        "X",
    ),
    ControlMeta::aliased(
        "right_stick_mouse",
        &["rightstickmouse"],
        "Mouse -> Right stick",
        "Hold in Direct 1:1 mode to steer the 360-degree Right Stick with the mouse (minigames).",
        "Alt",
    ),
    ControlMeta::aliased(
        "shoot_key",
        &["rt"],
        "Shoot / Trigger (RT)",
        "Right Trigger bind (defaults to LMB + X; binding to a mouse button frees LMB).",
        "X",
    ),
    ControlMeta::aliased(
        "aim_key",
        &["lt"],
        "Aim / Lock-On (LT)",
        "Left Trigger bind (defaults to RMB + Z; unarmed hold activates RDR2-style E/F/R/Q prompts).",
        "Z",
    ),
    ControlMeta::aliased(
        "menu",
        &["start"],
        "Pause / Menu (Start)",
        "Open the pause menu (default Esc, P; Esc acts as Back while a menu is open).",
        "Esc, P",
    ),
    ControlMeta::aliased(
        "map",
        &["open_map", "world_map"],
        "World Map (View)",
        "One-tap toggle for the World Map (sends View to open instantly, B to close; default M).",
        "M",
    ),
    ControlMeta::aliased(
        "view",
        &["back", "select"],
        "Camera View",
        "Toggles Cinematic Camera in vehicles without opening the World Map (default V).",
        "V",
    ),
    ControlMeta::aliased(
        "dpad_up",
        &["dpadup"],
        "D-pad Up (Phone)",
        "D-pad Up: phone / menu up.",
        "Up",
    ),
    ControlMeta::aliased(
        "dpad_down",
        &["dpaddown"],
        "D-pad Down",
        "D-pad Down: objective / minimap / quick nav.",
        "Down",
    ),
    ControlMeta::aliased(
        "dpad_left",
        &["dpadleft"],
        "D-pad Left",
        "D-pad Left: radio / menu left.",
        "Left",
    ),
    ControlMeta::aliased(
        "dpad_right",
        &["dpadright"],
        "D-pad Right",
        "D-pad Right: partner menu / interact / menu right.",
        "Right",
    ),
    ControlMeta::optional(
        KEY_DRAG_LEFT,
        "Left stick mouse drag (hold)",
        "While held, drags the analog left stick with the mouse for lock/dial minigames (Classic: Mouse4).",
    ),
    ControlMeta::optional(
        KEY_DRAG_RIGHT,
        "Right stick mouse drag (hold)",
        "While held, drags the analog right stick with the mouse for lock/dial minigames (Classic: Mouse5).",
    ),
    ControlMeta::simple(
        KEY_FLIGHT_THROTTLE_UP,
        "Flight: throttle up / ascend",
        "Active in pilot seat: increases throttle or helicopter collective (RT).",
        "W, NumAdd",
    ),
    ControlMeta::simple(
        KEY_FLIGHT_THROTTLE_DOWN,
        "Flight: throttle down / descend",
        "Active in pilot seat: reduces throttle or helicopter collective (LT).",
        "S, NumSubtract",
    ),
    ControlMeta::simple(
        KEY_FLIGHT_YAW_LEFT,
        "Flight: rudder left (X)",
        "Active in pilot seat: yaws aircraft left via Xbox X.",
        "A, Num7",
    ),
    ControlMeta::simple(
        KEY_FLIGHT_YAW_RIGHT,
        "Flight: rudder right (B)",
        "Active in pilot seat: yaws aircraft right via Xbox B.",
        "D, Num9",
    ),
    ControlMeta::simple(
        KEY_FLIGHT_PITCH_DOWN,
        "Flight: pitch nose down",
        "Active in pilot seat: pitches aircraft forward via left stick up.",
        "Num8, Up",
    ),
    ControlMeta::simple(
        KEY_FLIGHT_PITCH_UP,
        "Flight: pitch nose up",
        "Active in pilot seat: pitches aircraft back via left stick down.",
        "Num5, Down",
    ),
    ControlMeta::simple(
        KEY_FLIGHT_ROLL_LEFT,
        "Flight: bank left",
        "Active in pilot seat: rolls aircraft left via left stick left.",
        "Num4, Left",
    ),
    ControlMeta::simple(
        KEY_FLIGHT_ROLL_RIGHT,
        "Flight: bank right",
        "Active in pilot seat: rolls aircraft right via left stick right.",
        "Num6, Right",
    ),
    ControlMeta::simple(
        KEY_FLIGHT_FIRE,
        "Flight: fire weapons (RB)",
        "Active in pilot seat: fires aircraft weapons via RB.",
        "Space, Mouse1, Num0",
    ),
    ControlMeta::simple(
        KEY_FLIGHT_GEAR,
        "Flight: landing gear (L3)",
        "Active in pilot seat: retracts or deploys landing gear via L3.",
        "G",
    ),
];

/// Pilot-seat flight actions indexed inside [`AircraftMap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlightAction {
    ThrottleUp = 0,
    ThrottleDown = 1,
    YawLeft = 2,
    YawRight = 3,
    PitchDown = 4,
    PitchUp = 5,
    RollLeft = 6,
    RollRight = 7,
    Fire = 8,
    LandingGear = 9,
}

impl FlightAction {
    const COUNT: usize = 10;
    const INI_KEYS: [(Self, &'static [&'static str]); Self::COUNT] = [
        (
            Self::ThrottleUp,
            &[KEY_FLIGHT_THROTTLE_UP, "flightthrottleup"],
        ),
        (
            Self::ThrottleDown,
            &[KEY_FLIGHT_THROTTLE_DOWN, "flightthrottledown"],
        ),
        (Self::YawLeft, &[KEY_FLIGHT_YAW_LEFT, "flightyawleft"]),
        (Self::YawRight, &[KEY_FLIGHT_YAW_RIGHT, "flightyawright"]),
        (Self::PitchDown, &[KEY_FLIGHT_PITCH_DOWN, "flightpitchdown"]),
        (Self::PitchUp, &[KEY_FLIGHT_PITCH_UP, "flightpitchup"]),
        (Self::RollLeft, &[KEY_FLIGHT_ROLL_LEFT, "flightrollleft"]),
        (Self::RollRight, &[KEY_FLIGHT_ROLL_RIGHT, "flightrollright"]),
        (Self::Fire, &[KEY_FLIGHT_FIRE, "flightfire"]),
        (Self::LandingGear, &[KEY_FLIGHT_GEAR, "flightgear"]),
    ];
    const DEFAULT_VKS: [(Self, &'static [u8]); Self::COUNT] = [
        (Self::ThrottleUp, &[b'W', 0x6B]),
        (Self::ThrottleDown, &[b'S', 0x6D]),
        (Self::YawLeft, &[b'A', 0x67]),
        (Self::YawRight, &[b'D', 0x69]),
        (Self::PitchDown, &[0x68, 0x26]),
        (Self::PitchUp, &[0x65, 0x28]),
        (Self::RollLeft, &[0x64, 0x25]),
        (Self::RollRight, &[0x66, 0x27]),
        (Self::Fire, &[0x20, 0x01, 0x60]),
        (Self::LandingGear, &[b'G']),
    ];

    fn default_vks(self) -> &'static [u8] {
        Self::DEFAULT_VKS[self as usize].1
    }
}

/// Pilot-seat key map with an O(1) 256-bit virtual-key claim bitset so
/// flight polling performs zero heap allocations per tick.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct AircraftMap {
    slots: [Vec<u8>; FlightAction::COUNT],
    claimed_bits: [u64; 4],
}

impl AircraftMap {
    fn from_lookup(mut fetch: impl FnMut(&[&str], &[u8]) -> Vec<u8>) -> Self {
        let mut map = Self::default();
        for &(action, aliases) in &FlightAction::INI_KEYS {
            let vks = fetch(aliases, action.default_vks());
            for &vk in &vks {
                map.claimed_bits[(vk >> 6) as usize] |= 1u64 << (vk & 63);
            }
            map.slots[action as usize] = vks;
        }
        map
    }

    fn keys_for(&self, action: FlightAction) -> &[u8] {
        &self.slots[action as usize]
    }

    fn has_any(&self) -> bool {
        self.claimed_bits != [0; 4]
    }

    fn is_claimed(&self, vk: u8) -> bool {
        (self.claimed_bits[(vk >> 6) as usize] & (1u64 << (vk & 63))) != 0
    }

    #[cfg(test)]
    fn iter_vks(&self) -> impl Iterator<Item = u8> + '_ {
        self.slots.iter().flat_map(|v| v.iter().copied())
    }
}

const MB_LEFT: u32 = 1 << 0;
const MB_RIGHT: u32 = 1 << 1;
const MB_MIDDLE: u32 = 1 << 2;
const MB_X1: u32 = 1 << 3;
const MB_X2: u32 = 1 << 4;

#[derive(Debug, Clone, PartialEq, Eq)]
struct Bindings {
    buttons: Vec<(u8, u32)>,
    focus_vks: Vec<u8>,
    left_trigger_vk: u8,
    right_trigger_vk: u8,
    move_up: u8,
    move_down: u8,
    move_left: u8,
    move_right: u8,
    handbrake_vk: u8,
    right_stick_mouse_vk: u8,
    map_vks: Vec<u8>,
    camera_view_vks: Vec<u8>,
    walk_vks: Vec<u8>,
    horn_vks: Vec<u8>,
    radio_vks: Vec<u8>,
    headlights_vks: Vec<u8>,
    duck_vks: Vec<u8>,
    /// Virtual keys held to drag the analog left or right stick directly with the mouse.
    drag_left_vks: Vec<u8>,
    drag_right_vks: Vec<u8>,
    /// Pilot-seat aircraft overrides (GTA V PC defaults in PC Native; Classic preset overrides).
    aircraft: AircraftMap,
}

fn parse_vk(name: &str) -> Option<u8> {
    let s = name.trim().to_ascii_uppercase();
    if s.len() == 1 {
        let b = s.as_bytes()[0];
        if b.is_ascii_alphanumeric() {
            return Some(b);
        }
    }
    if let Some(hex) = s.strip_prefix("0X")
        && let Ok(v) = u8::from_str_radix(hex, 16)
    {
        return Some(v);
    }
    match s.as_str() {
        "MOUSE1" | "LMB" | "LEFTMOUSE" => Some(0x01),
        "MOUSE2" | "RMB" | "RIGHTMOUSE" => Some(0x02),
        "MOUSE3" | "MMB" => Some(0x04),
        "MOUSE4" | "XBUTTON1" => Some(0x05),
        "MOUSE5" | "XBUTTON2" => Some(0x06),
        "SPACE" | "SPACEBAR" => Some(0x20),
        "SHIFT" => Some(0x10),
        "LSHIFT" | "LEFT_SHIFT" | "LEFTSHIFT" => Some(0xA0),
        "RSHIFT" | "RIGHT_SHIFT" | "RIGHTSHIFT" => Some(0xA1),
        "CTRL" | "CONTROL" => Some(0x11),
        "LCTRL" | "LCONTROL" | "LEFT_CTRL" | "LEFTCTRL" => Some(0xA2),
        "RCTRL" | "RCONTROL" | "RIGHT_CTRL" | "RIGHTCTRL" => Some(0xA3),
        "ALT" | "MENU" => Some(0x12),
        "LALT" | "LMENU" | "LEFT_ALT" | "LEFTALT" => Some(0xA4),
        "RALT" | "RMENU" | "RIGHT_ALT" | "RIGHTALT" => Some(0xA5),
        "TAB" => Some(0x09),
        "ENTER" | "RETURN" => Some(0x0D),
        "ESC" | "ESCAPE" => Some(0x1B),
        "BACKSPACE" | "BACK" => Some(0x08),
        "UP" | "ARROW_UP" => Some(0x26),
        "DOWN" | "ARROW_DOWN" => Some(0x28),
        "LEFT" | "ARROW_LEFT" => Some(0x25),
        "RIGHT" | "ARROW_RIGHT" => Some(0x27),
        "CAPSLOCK" | "CAPS" => Some(0x14),
        "INSERT" | "INS" => Some(0x2D),
        "DELETE" | "DEL" => Some(0x2E),
        "HOME" => Some(0x24),
        "END" => Some(0x23),
        "PAGEUP" | "PGUP" => Some(0x21),
        "PAGEDOWN" | "PGDN" => Some(0x22),
        "F1" => Some(0x70),
        "F2" => Some(0x71),
        "F3" => Some(0x72),
        "F4" => Some(0x73),
        "F5" => Some(0x74),
        "F6" => Some(0x75),
        "F7" => Some(0x76),
        "F8" => Some(0x77),
        "F9" => Some(0x78),
        "F10" => Some(0x79),
        "F11" => Some(0x7A),
        "F12" => Some(0x7B),
        "NUM0" | "NUMPAD0" => Some(0x60),
        "NUM1" | "NUMPAD1" => Some(0x61),
        "NUM2" | "NUMPAD2" => Some(0x62),
        "NUM3" | "NUMPAD3" => Some(0x63),
        "NUM4" | "NUMPAD4" => Some(0x64),
        "NUM5" | "NUMPAD5" => Some(0x65),
        "NUM6" | "NUMPAD6" => Some(0x66),
        "NUM7" | "NUMPAD7" => Some(0x67),
        "NUM8" | "NUMPAD8" => Some(0x68),
        "NUM9" | "NUMPAD9" => Some(0x69),
        "MINUS" | "-" => Some(0xBD),
        "EQUALS" | "PLUS" | "=" => Some(0xBB),
        "COMMA" | "," => Some(0xBC),
        "PERIOD" | "DOT" | "." => Some(0xBE),
        "SLASH" | "/" => Some(0xBF),
        "SEMICOLON" | ";" => Some(0xBA),
        "LBRACKET" | "[" => Some(0xDB),
        "RBRACKET" | "]" => Some(0xDD),
        "BACKSLASH" | "\\" => Some(0xDC),
        "GRAVE" | "TILDE" | "`" => Some(0xC0),
        "QUOTE" | "'" => Some(0xDE),
        other => parse_numpad_operator_vk(other),
    }
}

const NUMPAD_OPERATORS: [(u8, &str, &[&str]); 5] = [
    (
        0x6A,
        "NumMultiply",
        &["NUMMULTIPLY", "NUMPADMULTIPLY", "NUM*"],
    ),
    (0x6B, "NumAdd", &["NUMADD", "NUMPADADD", "NUMPLUS", "NUM+"]),
    (
        0x6D,
        "NumSubtract",
        &["NUMSUBTRACT", "NUMPADSUBTRACT", "NUMMINUS", "NUM-"],
    ),
    (0x6E, "NumDecimal", &["NUMDECIMAL", "NUMPADDECIMAL", "NUM."]),
    (0x6F, "NumDivide", &["NUMDIVIDE", "NUMPADDIVIDE", "NUM/"]),
];

fn parse_numpad_operator_vk(upper: &str) -> Option<u8> {
    NUMPAD_OPERATORS
        .iter()
        .find(|&&(_, _, aliases)| aliases.contains(&upper))
        .map(|&(vk, _, _)| vk)
}

fn vk_name(vk: u8) -> String {
    if vk.is_ascii_uppercase() || vk.is_ascii_digit() {
        return (vk as char).to_string();
    }
    match vk {
        0x01 => "Mouse1".to_owned(),
        0x02 => "Mouse2".to_owned(),
        0x04 => "Mouse3".to_owned(),
        0x05 => "Mouse4".to_owned(),
        0x06 => "Mouse5".to_owned(),
        0x20 => "Space".to_owned(),
        0x10 => "Shift".to_owned(),
        0xA0 => "LShift".to_owned(),
        0xA1 => "RShift".to_owned(),
        0x11 => "Ctrl".to_owned(),
        0xA2 => "LCtrl".to_owned(),
        0xA3 => "RCtrl".to_owned(),
        0x12 => "Alt".to_owned(),
        0xA4 => "LAlt".to_owned(),
        0xA5 => "RAlt".to_owned(),
        0x09 => "Tab".to_owned(),
        0x0D => "Enter".to_owned(),
        0x1B => "Esc".to_owned(),
        0x08 => "Backspace".to_owned(),
        0x26 => "Up".to_owned(),
        0x28 => "Down".to_owned(),
        0x25 => "Left".to_owned(),
        0x27 => "Right".to_owned(),
        0x14 => "CapsLock".to_owned(),
        0x2D => "Insert".to_owned(),
        0x2E => "Delete".to_owned(),
        0x24 => "Home".to_owned(),
        0x23 => "End".to_owned(),
        0x21 => "PageUp".to_owned(),
        0x22 => "PageDown".to_owned(),
        0x70..=0x7B => format!("F{}", vk - 0x70 + 1),
        0x60..=0x69 => format!("Num{}", vk - 0x60),
        0x6A..=0x6F => NUMPAD_OPERATORS
            .iter()
            .find(|&&(code, _, _)| code == vk)
            .map(|&(_, label, _)| label.to_owned())
            .unwrap_or_else(|| format!("0x{vk:02X}")),
        0xBD => "Minus".to_owned(),
        0xBB => "Equals".to_owned(),
        0xBC => "Comma".to_owned(),
        0xBE => "Period".to_owned(),
        0xBF => "Slash".to_owned(),
        0xBA => "Semicolon".to_owned(),
        0xDB => "LBracket".to_owned(),
        0xDD => "RBracket".to_owned(),
        0xDC => "Backslash".to_owned(),
        0xC0 => "Grave".to_owned(),
        0xDE => "Quote".to_owned(),
        other => format!("0x{other:02X}"),
    }
}

fn normalize_rebind_vk(vk: u8) -> u8 {
    match vk {
        0xA0 | 0xA1 => 0x10,
        0xA2 | 0xA3 => 0x11,
        0xA4 | 0xA5 => 0x12,
        other => other,
    }
}

fn parse_ini_text(text: &str) -> HashMap<String, String> {
    let mut custom = HashMap::new();
    for line in text.trim_start_matches('\u{FEFF}').lines() {
        let t = line.split([';', '#']).next().unwrap_or("").trim();
        if t.is_empty() || t.starts_with('[') {
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            let key = k.trim().trim_start_matches('\u{FEFF}').to_ascii_lowercase();
            let val = v.trim().to_owned();
            if !key.is_empty() && !val.is_empty() {
                custom.insert(key, val);
            }
        }
    }
    custom
}

/// Reads `controls.ini`, decoding UTF-16 LE/BE BOMs and non-UTF-8 code pages safely.
fn read_controls(path: &Path) -> Option<String> {
    std::fs::read(path)
        .ok()
        .map(|bytes| decode_controls(&bytes))
}

/// Decodes raw `controls.ini` bytes as UTF-16 (LE/BE BOM) or lossy UTF-8.
pub(crate) fn decode_controls(bytes: &[u8]) -> String {
    let utf16 = |rest: &[u8], word: fn([u8; 2]) -> u16| {
        let words = rest.chunks_exact(2).map(|c| word([c[0], c[1]]));
        char::decode_utf16(words)
            .map(|c| c.unwrap_or('\u{FFFD}'))
            .collect()
    };
    match bytes {
        [0xFF, 0xFE, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => utf16(rest, u16::from_be_bytes),
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

fn key_held(keys: &[KeyState], vk: u8) -> bool {
    // `gameinput::host::keys()` reports left/right virtual keys (`0xA0..=0xA5`)
    // instead of generic `VK_SHIFT`/`VK_CONTROL`/`VK_MENU` (`0x10..=0x12`).
    match vk {
        0x10 => keys
            .iter()
            .any(|k| matches!(k.virtual_key, 0x10 | 0xA0 | 0xA1)),
        0x11 => keys
            .iter()
            .any(|k| matches!(k.virtual_key, 0x11 | 0xA2 | 0xA3)),
        0x12 => keys
            .iter()
            .any(|k| matches!(k.virtual_key, 0x12 | 0xA4 | 0xA5)),
        _ => keys.iter().any(|k| k.virtual_key == vk),
    }
}

struct LiveStore {
    path: PathBuf,
    raw_text: String,
    entries: HashMap<String, String>,
    bindings: Arc<Bindings>,
    input_mode: ControlsMode,
    mouse_camera_direct: bool,
    map_mouse: bool,
    prompt_pref: PromptPreference,
    sens: f32,
    ads_sens: f32,
    invert_y: bool,
    wheel_invert: bool,
    lmb_melee: bool,
    vehicle_auto_center: AutoCenterMode,
    keyboard_driving: bool,
    profile: Profile,
}

fn default_controls_save_path() -> PathBuf {
    if let Ok(explicit) = pegasus_core::env::var("PEGASUS_CONTROLS_INI") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    #[cfg(test)]
    {
        return std::env::temp_dir()
            .join(format!("pegasus_test_controls_{}.ini", std::process::id()));
    }
    #[cfg(not(test))]
    {
        let title = crate::runtime::title();
        if !title.storage.as_os_str().is_empty() {
            return title.settings_file().with_file_name("controls.ini");
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(bin) = exe.parent()
        {
            let leaf = bin.file_name();
            let in_bin_subdir = leaf.is_some_and(|n| n.eq_ignore_ascii_case("bin"));
            if in_bin_subdir && let Some(root) = bin.parent() {
                return root.join("controls.ini");
            }
            return bin.join("controls.ini");
        }
        PathBuf::from("controls.ini")
    }
}

/// Walk keys: `walk` in `controls.ini`, else `PEGASUS_WALK_KEY`, else none.
fn walk_keys(custom: &HashMap<String, String>) -> Vec<u8> {
    let raw = custom
        .get("walk")
        .cloned()
        .or_else(|| pegasus_core::env::var("PEGASUS_WALK_KEY").ok())
        .unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("unbound")
    {
        return Vec::new();
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        if let Some(vk) = parse_vk(part.trim())
            && !out.contains(&vk)
        {
            out.push(vk);
        }
    }
    out
}

/// Map keys: `map`/`open_map`/`world_map` in `controls.ini`, else `PEGASUS_MAP_KEY`, else `M`.
fn map_keys(custom: &HashMap<String, String>) -> Vec<u8> {
    let raw = ["map", "open_map", "world_map"]
        .into_iter()
        .find_map(|k| custom.get(k).cloned())
        .or_else(|| pegasus_core::env::var("PEGASUS_MAP_KEY").ok());
    let Some(raw) = raw else {
        return vec![b'M'];
    };
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("unbound") {
        return Vec::new();
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        if let Some(vk) = parse_vk(part.trim())
            && !out.contains(&vk)
        {
            out.push(vk);
        }
    }
    if out.is_empty() { vec![b'M'] } else { out }
}

fn build_bindings(custom: &HashMap<String, String>) -> Bindings {
    let keys_for = |names: &[&str], defaults: &[u8]| -> Vec<u8> {
        for &name in names {
            if let Some(raw) = custom.get(name) {
                let trimmed = raw.trim();
                if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("unbound") {
                    return Vec::new();
                }
                let parsed: Vec<u8> = trimmed
                    .split(',')
                    .filter_map(|part| parse_vk(part.trim()))
                    .collect();
                if !parsed.is_empty() {
                    return parsed;
                }
            }
        }
        defaults.to_vec()
    };
    let key_for = |names: &[&str], default: u8| -> Vec<u8> {
        if default == 0 {
            keys_for(names, &[])
        } else {
            keys_for(names, &[default])
        }
    };

    let mut buttons: Vec<(u8, u32)> = Vec::new();
    for vk in keys_for(&["menu", "start"], &[0x1B, b'P']) {
        buttons.push((vk, MENU));
    }
    // Honor explicit legacy `pause = <key>` overrides without duplicating default `P`.
    if custom.contains_key("pause") {
        for vk in key_for(&["pause"], 0) {
            if !buttons.contains(&(vk, MENU)) {
                buttons.push((vk, MENU));
            }
        }
    }
    let mut push_bind = |names: &[&str], default: u8, bit: u32| {
        for vk in key_for(names, default) {
            buttons.push((vk, bit));
        }
    };
    push_bind(&["a", "sprint"], 0x10, A);
    push_bind(&["confirm"], 0x0D, A);
    // As for every other pad button, the pad-letter key (`x`) is read before its
    // action name (`jump`): a file with both binds X from `x`. Unbound, X is Space.
    let space_vk: u8 = 0x20;
    push_bind(&["x", "jump"], space_vk, X);
    push_bind(&["b", "reload"], b'R', B);
    push_bind(&["cancel"], 0x08, B);
    push_bind(&["y", "enter_vehicle"], b'F', Y);
    push_bind(&["interact"], b'E', RIGHT);
    push_bind(&["lb", "weapon_wheel"], 0x09, LEFT_SHOULDER);
    push_bind(&["rb", "cover"], b'Q', RIGHT_SHOULDER);
    push_bind(&["ls", "crouch"], 0x11, LEFT_STICK);
    push_bind(&["rs", "look_behind"], b'C', RIGHT_STICK);
    push_bind(&["dpadup", "dpad_up"], 0x26, UP);
    push_bind(&["dpaddown", "dpad_down"], 0x28, DOWN);
    push_bind(&["dpadleft", "dpad_left"], 0x25, LEFT);
    push_bind(&["dpadright", "dpad_right"], 0x27, RIGHT);
    // Optional `melee` binding adds secondary X-button keys without displacing `jump`.
    buttons.extend(
        key_for(&["melee"], 0)
            .into_iter()
            .filter(|&vk| vk != 0)
            .map(|vk| (vk, X)),
    );
    buttons.push((b'1', UP));
    buttons.push((b'2', DOWN));
    buttons.push((b'3', LEFT));
    buttons.push((b'4', RIGHT));

    let single_key = |names: &[&str], default: u8| -> u8 {
        for &name in names {
            if let Some(raw) = custom.get(name) {
                let trimmed = raw.trim();
                if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("unbound") {
                    return 0;
                }
                if let Some(vk) = trimmed.split(',').find_map(|part| parse_vk(part.trim())) {
                    return vk;
                }
            }
        }
        default
    };

    let optional_keys = |names: &[&str]| -> Vec<u8> {
        key_for(names, 0)
            .into_iter()
            .filter(|&vk| vk != 0)
            .collect()
    };

    Bindings {
        buttons,
        focus_vks: keys_for(&["focus"], &[0x14, 0x04]),
        left_trigger_vk: single_key(&["lt", "aim_key"], b'Z'),
        right_trigger_vk: single_key(&["rt", "shoot_key"], b'X'),
        move_up: single_key(&["moveup", "move_up"], b'W'),
        move_down: single_key(&["movedown", "move_down"], b'S'),
        move_left: single_key(&["moveleft", "move_left"], b'A'),
        move_right: single_key(&["moveright", "move_right"], b'D'),
        handbrake_vk: single_key(&["handbrake"], 0x20),
        right_stick_mouse_vk: single_key(&["rightstickmouse", "right_stick_mouse"], 0x12),
        map_vks: map_keys(custom),
        camera_view_vks: keys_for(&["view", "back", "select"], &[b'V']),
        walk_vks: walk_keys(custom),
        horn_vks: keys_for(&["horn"], &[b'E']),
        radio_vks: keys_for(&["radio_wheel"], &[b'Q']),
        headlights_vks: keys_for(&["headlights"], &[b'H']),
        duck_vks: keys_for(&["duck"], &[b'X']),
        drag_left_vks: optional_keys(&["left_stick_drag"]),
        drag_right_vks: optional_keys(&["right_stick_drag"]),
        aircraft: AircraftMap::from_lookup(|names, defaults| keys_for(names, defaults)),
    }
}

/// Updates `key = value` inside an INI text in place while preserving comments,
/// sections, and unrelated lines. Removes duplicate `aliases` so old alias keys
/// cannot shadow a newly edited value.
fn upsert_ini_key(text: &str, key: &str, aliases: &[&str], value: &str) -> String {
    let matches_target = |k: &str| -> bool {
        k.eq_ignore_ascii_case(key) || aliases.iter().any(|a| k.eq_ignore_ascii_case(a))
    };
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let mut out_lines: Vec<String> = Vec::new();
    let mut replaced = false;
    for raw_line in text.trim_start_matches('\u{FEFF}').lines() {
        let trimmed = raw_line.trim();
        let code = trimmed.split([';', '#']).next().unwrap_or("").trim();
        if !code.is_empty()
            && !code.starts_with('[')
            && let Some((lhs, _)) = code.split_once('=')
            && matches_target(lhs.trim())
        {
            if !replaced {
                out_lines.push(format!("{key} = {value}"));
                replaced = true;
            }
            continue;
        }
        out_lines.push(raw_line.to_owned());
    }
    if !replaced {
        if out_lines.is_empty() {
            const HEADER: &str =
                "; Mouse & Keyboard controls for PegasusVI (editable live via F1 -> Controls)";
            out_lines.push(HEADER.to_owned());
        }
        out_lines.push(format!("{key} = {value}"));
    }
    format!("{}{eol}", out_lines.join(eol))
}

fn save_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("ini.new");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

fn sync_atomics(s: &LiveStore) {
    INPUT_MODE.store(s.input_mode as u8, Ordering::Release);
    MOUSE_CAMERA_DIRECT.store(s.mouse_camera_direct, Ordering::Release);
    crate::mousehook::set_direct_enabled(s.mouse_camera_direct);
    MAP_MOUSE_ENABLED.store(s.map_mouse, Ordering::Release);
    crate::mapmouse::set_enabled(s.map_mouse);
    PROMPT_PREF.store(s.prompt_pref as u8, Ordering::Release);
    #[cfg(windows)]
    {
        pegasus_game::prompts::hook::set_preference(s.prompt_pref);
        if s.input_mode == ControlsMode::Mnk {
            pegasus_game::prompts::hook::set_active_input(false, false);
        }
    }
    SENS_BITS.store(s.sens.to_bits(), Ordering::Relaxed);
    ADS_SENS_BITS.store(s.ads_sens.to_bits(), Ordering::Relaxed);
    INVERT_Y.store(s.invert_y, Ordering::Relaxed);
    WHEEL_INVERT.store(s.wheel_invert, Ordering::Relaxed);
    LMB_MELEE.store(s.lmb_melee, Ordering::Relaxed);
    LMB_MELEE_USES_X.store(s.profile == Profile::Classic, Ordering::Relaxed);
    VEHICLE_AUTO_CENTER_MODE.store(s.vehicle_auto_center as u8, Ordering::Relaxed);
    crate::vehicle::set_auto_center_mode(s.vehicle_auto_center);
    KEYBOARD_DRIVING.store(s.keyboard_driving, Ordering::Relaxed);
    crate::vehicle::set_keyboard_driving(s.keyboard_driving);
    pegasus_game::prompts::use_context_bound_keys(all_context_bound_keys_of(
        &s.bindings,
        s.keyboard_driving,
    ));
    CONFIG_REV.fetch_add(1, Ordering::Release);
    STORE_INIT.store(true, Ordering::Release);
}

struct IniConfigView<'a>(&'a HashMap<String, String>);

impl<'a> IniConfigView<'a> {
    fn parse_flag(raw: &str) -> bool {
        raw == "1" || raw.eq_ignore_ascii_case("true") || raw.eq_ignore_ascii_case("on")
    }

    fn parse_finite_f32(raw: &str) -> Option<f32> {
        str::parse::<f32>(raw.trim()).ok().filter(|v| v.is_finite())
    }

    fn env_float(env_var: &str) -> Option<f32> {
        let raw = pegasus_core::env::var(env_var).ok()?;
        Self::parse_finite_f32(&raw)
    }

    fn flag(&self, ini_key: &str, env_var: &str) -> bool {
        if let Some(val) = self.0.get(ini_key) {
            Self::parse_flag(val)
        } else {
            pegasus_core::env::var(env_var)
                .ok()
                .is_some_and(|raw| Self::parse_flag(raw.trim()))
        }
    }

    fn schema_version(&self) -> u32 {
        self.0
            .get("config_version")
            .and_then(|raw| raw.trim().parse::<u32>().ok())
            .unwrap_or(1)
    }

    fn bounded_f32(&self, ini_key: &str, env_var: &str, default: f32, lo: f32, hi: f32) -> f32 {
        self.0
            .get(ini_key)
            .and_then(|raw| Self::parse_finite_f32(raw))
            .or_else(|| Self::env_float(env_var))
            .unwrap_or(default)
            .clamp(lo, hi)
    }
}

fn store() -> &'static Mutex<LiveStore> {
    static STORE: OnceLock<Mutex<LiveStore>> = OnceLock::new();
    STORE.get_or_init(|| {
        let mut custom: HashMap<String, String> = HashMap::new();
        let mut raw_text = String::new();
        let mut loaded_path: Option<PathBuf> = None;
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(explicit) = pegasus_core::env::var("PEGASUS_CONTROLS_INI") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                candidates.push(PathBuf::from(trimmed));
            }
        }
        #[cfg(not(test))]
        {
            let title = crate::runtime::title();
            if !title.storage.as_os_str().is_empty() {
                candidates.push(title.settings_file().with_file_name("controls.ini"));
            }
            if let Ok(exe) = std::env::current_exe() {
                if let Some(root) = exe.parent().and_then(|p| p.parent()) {
                    candidates.push(root.join("controls.ini"));
                }
                if let Some(bin) = exe.parent() {
                    candidates.push(bin.join("controls.ini"));
                }
            }
            if let Ok(cwd) = std::env::current_dir() {
                candidates.push(cwd.join("controls.ini"));
            }
        }
        for path in &candidates {
            if let Some(text) = read_controls(path) {
                custom = parse_ini_text(&text);
                raw_text = text;
                loaded_path = Some(path.clone());
                tracing::info!(
                    file = %path.display(),
                    entries = custom.len(),
                    "loaded custom controls.ini"
                );
                break;
            }
        }

        let view = IniConfigView(&custom);

        // Input mode: PEGASUS_CONTROLS > controls.ini `input_mode` > legacy `enabled` > Auto.
        let input_mode = pegasus_core::env::var("PEGASUS_CONTROLS")
            .ok()
            .and_then(|v| ControlsMode::parse(&v))
            .or_else(|| {
                custom
                    .get("input_mode")
                    .and_then(|v| ControlsMode::parse(v))
            })
            .or_else(|| {
                custom.get("enabled").map(|v| {
                    if IniConfigView::parse_flag(v) {
                        ControlsMode::Auto
                    } else {
                        ControlsMode::Pad
                    }
                })
            })
            .unwrap_or(ControlsMode::Auto);

        // Mouse camera: PEGASUS_MOUSE_CAMERA > controls.ini `mouse_camera` > direct (true).
        let mouse_camera_direct = pegasus_core::env::var("PEGASUS_MOUSE_CAMERA")
            .ok()
            .map(|v| crate::mousehook::parse_direct_camera(Some(&v)))
            .or_else(|| {
                custom
                    .get("mouse_camera")
                    .map(|v| crate::mousehook::parse_direct_camera(Some(v)))
            })
            .unwrap_or(true);

        // Map mouse: PEGASUS_MAP_MOUSE > controls.ini `map_mouse` > on (true).
        let map_mouse = pegasus_core::env::var("PEGASUS_MAP_MOUSE")
            .ok()
            .map(|v| {
                !(v.trim() == "0"
                    || v.trim().eq_ignore_ascii_case("off")
                    || v.trim().eq_ignore_ascii_case("false"))
            })
            .or_else(|| {
                custom.get("map_mouse").map(|v| {
                    !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false"))
                })
            })
            .unwrap_or(true);

        // Prompt preference: PEGASUS_PROMPTS > controls.ini `prompts` > Auto.
        let prompt_pref = pegasus_core::env::var("PEGASUS_PROMPTS")
            .ok()
            .and_then(|v| PromptPreference::parse(&v))
            .or_else(|| {
                custom
                    .get("prompts")
                    .and_then(|v| PromptPreference::parse(v))
            })
            .unwrap_or(PromptPreference::Auto);

        let sens = custom
            .get("sensitivity")
            .or_else(|| custom.get("mouse_sensitivity"))
            .and_then(|s| IniConfigView::parse_finite_f32(s))
            .filter(|v| *v >= 0.01)
            .or_else(|| IniConfigView::env_float("PEGASUS_MOUSE_SENS").filter(|v| *v > 0.05))
            .unwrap_or(1.0)
            .clamp(MIN_SENS, MAX_SENS);

        let ads_sens = view.bounded_f32(
            "ads_sensitivity",
            "PEGASUS_ADS_SENS",
            1.0,
            MIN_ADS_SENS,
            MAX_ADS_SENS,
        );
        let invert_y = view.flag("invert_y", "PEGASUS_MOUSE_INVERT_Y");
        let wheel_invert = view.flag("wheel_invert", "PEGASUS_WHEEL_SCROLL_INVERT");

        let vehicle_auto_center = custom
            .get("vehicle_auto_center")
            .and_then(|v| AutoCenterMode::parse(v))
            .or_else(|| {
                pegasus_core::env::var("PEGASUS_VEHICLE_AUTO_CENTER")
                    .ok()
                    .and_then(|v| AutoCenterMode::parse(&v))
            })
            .unwrap_or(AutoCenterMode::On);

        let schema_version = view.schema_version();
        let walk_scale = view.bounded_f32(
            "walk_scale",
            "PEGASUS_WALK_SCALE",
            DEFAULT_WALK_SCALE,
            0.1,
            0.95,
        );
        let pilot_mouse = view.flag("flight_mouse", "PEGASUS_FLIGHT_MOUSE");
        let drag_counts = view.bounded_f32(
            "stick_drag_range",
            "PEGASUS_STICK_DRAG_RANGE",
            PUZZLE_DEFAULT_COUNTS,
            50.0,
            5000.0,
        );

        let profile = infer_profile(&custom);
        let (migrated, added_pairs) = backfill_preset_defaults(&custom, profile);
        if !added_pairs.is_empty() {
            for &(key, default_val) in &added_pairs {
                raw_text = upsert_ini_key(&raw_text, key, &[], default_val);
            }
            tracing::info!(
                active_profile = profile.as_str(),
                backfilled = added_pairs.len(),
                "controls.ini: backfilled preset puzzle-drag and aircraft bindings"
            );
            custom = migrated;
        }
        // Clean in-memory v1 -> v2 upgrade for unmodified Modern PC configs so existing
        // users automatically receive PC Native defaults (keyboard driving ON, unarmed LMB
        // melee ON, default vehicle/aircraft/MMB focus binds) without mutating disk on read.
        if schema_version < CONTROLS_SCHEMA_VERSION && profile == Profile::Modern {
            upgrade_legacy_v1_modern_entries(&mut custom, &mut raw_text);
        }

        let keyboard_driving = resolve_modern_default_flag(
            &custom,
            "keyboard_driving",
            pegasus_core::env::var("PEGASUS_KEYBOARD_DRIVING")
                .ok()
                .as_deref(),
            profile,
            schema_version,
            true,
        );
        let lmb_melee = resolve_modern_default_flag(
            &custom,
            "lmb_melee",
            pegasus_core::env::var("PEGASUS_LMB_MELEE").ok().as_deref(),
            profile,
            schema_version,
            true,
        );

        PILOT_MOUSE_ENABLED.store(pilot_mouse, Ordering::Relaxed);
        PUZZLE_DRAG_COUNTS_BITS.store(drag_counts.to_bits(), Ordering::Relaxed);
        WALK_SCALE_BITS.store(walk_scale.to_bits(), Ordering::Relaxed);

        let resolved_bindings = Arc::new(build_bindings(&custom));
        if resolved_bindings.aircraft.has_any()
            || !resolved_bindings.drag_left_vks.is_empty()
            || !resolved_bindings.drag_right_vks.is_empty()
        {
            let fmt_vks = |vks: &[u8]| vks.iter().map(|&vk| vk_name(vk)).collect::<Vec<_>>();
            tracing::info!(
                drag_left = ?fmt_vks(&resolved_bindings.drag_left_vks),
                drag_right = ?fmt_vks(&resolved_bindings.drag_right_vks),
                drag_counts,
                aircraft_bound = resolved_bindings.aircraft.has_any(),
                pilot_mouse,
                "kbm: analog drag / pilot-seat aircraft bindings active"
            );
        }
        tracing::info!(
            input_mode = input_mode.as_str(),
            mouse_camera = if mouse_camera_direct {
                "direct"
            } else {
                "stick"
            },
            map_mouse,
            prompts = prompt_pref.as_str(),
            sensitivity = sens,
            ads_sensitivity = ads_sens,
            invert_y,
            wheel_invert,
            keyboard_driving,
            vehicle_auto_center = vehicle_auto_center.as_str(),
            lmb_melee,
            binds = resolved_bindings.buttons.len(),
            active_profile = profile.as_str(),
            "mouse & keyboard config ready"
        );

        let live = LiveStore {
            path: loaded_path.unwrap_or_else(default_controls_save_path),
            raw_text,
            entries: custom,
            bindings: resolved_bindings,
            input_mode,
            mouse_camera_direct,
            map_mouse,
            prompt_pref,
            sens,
            ads_sens,
            invert_y,
            wheel_invert,
            lmb_melee,
            vehicle_auto_center,
            keyboard_driving,
            profile,
        };
        sync_atomics(&live);
        Mutex::new(live)
    })
}

/// Returns the active bindings snapshot (cached per thread via `CONFIG_REV` so
/// the 8 ms poll never contends on `store()` unless controls were edited).
fn load_config() -> Arc<Bindings> {
    if !STORE_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
    thread_local! {
        static CACHE: std::cell::RefCell<Option<(u64, Arc<Bindings>)>> = const { std::cell::RefCell::new(None) };
    }
    let rev = CONFIG_REV.load(Ordering::Acquire);
    CACHE.with(|cell| {
        if let Some((cached_rev, ref b)) = *cell.borrow()
            && cached_rev == rev
        {
            return Arc::clone(b);
        }
        let guard = store().lock().unwrap_or_else(|e| e.into_inner());
        let b = Arc::clone(&guard.bindings);
        let cur_rev = CONFIG_REV.load(Ordering::Acquire);
        drop(guard);
        *cell.borrow_mut() = Some((cur_rev, Arc::clone(&b)));
        b
    })
}

fn mutate_and_save(f: impl FnOnce(&mut LiveStore)) -> Result<PathBuf, String> {
    let (path, text) = {
        let mut guard = store().lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard);
        let ver_str = CONTROLS_SCHEMA_VERSION.to_string();
        guard
            .entries
            .insert("config_version".to_owned(), ver_str.clone());
        guard.raw_text = upsert_ini_key(&guard.raw_text, "config_version", &[], &ver_str);
        guard.bindings = Arc::new(build_bindings(&guard.entries));
        sync_atomics(&guard);
        (guard.path.clone(), guard.raw_text.clone())
    };
    save_atomic(&path, &text)
        .map(|()| path)
        .map_err(|e| e.to_string())
}

pub(crate) fn set_capturing_rebind(capturing: bool, listening: bool) {
    REBIND_CAPTURING.store(capturing, Ordering::Release);
    REBIND_LISTENING.store(capturing && listening, Ordering::Release);
    if !capturing {
        REBIND_MOUSE_VK.store(0, Ordering::Release);
    }
}

/// True while the `F1 -> Controls` menu is actively waiting for the user to press a rebind key.
#[inline]
pub(crate) fn is_capturing_rebind() -> bool {
    REBIND_CAPTURING.load(Ordering::Acquire)
}

/// Returns a sanitized snapshot of active controls configuration and keybinds
/// (strictly parsed option/binding values, zero filesystem paths) for `F10` diagnostics.
pub(crate) fn controls_snapshot() -> Vec<(String, String)> {
    let mut out = Vec::new();
    let guard = store().lock().unwrap_or_else(|e| e.into_inner());
    out.push((
        "input_mode".to_owned(),
        guard.input_mode.as_str().to_owned(),
    ));
    out.push(("profile".to_owned(), guard.profile.as_str().to_owned()));
    out.push((
        "mouse_camera".to_owned(),
        if guard.mouse_camera_direct {
            "direct".to_owned()
        } else {
            "stick".to_owned()
        },
    ));
    out.push(("map_mouse".to_owned(), guard.map_mouse.to_string()));
    out.push(("prompts".to_owned(), guard.prompt_pref.as_str().to_owned()));
    out.push(("sensitivity".to_owned(), format!("{:.3}", guard.sens)));
    out.push((
        "ads_sensitivity".to_owned(),
        format!("{:.3}", guard.ads_sens),
    ));
    out.push(("invert_y".to_owned(), guard.invert_y.to_string()));
    out.push((
        "wheel_scroll_invert".to_owned(),
        guard.wheel_invert.to_string(),
    ));
    out.push(("lmb_melee".to_owned(), guard.lmb_melee.to_string()));
    out.push((
        "vehicle_auto_center".to_owned(),
        guard.vehicle_auto_center.as_str().to_owned(),
    ));
    out.push((
        "keyboard_driving".to_owned(),
        guard.keyboard_driving.to_string(),
    ));

    let mut extra: Vec<(String, String)> = guard
        .entries
        .iter()
        .filter(|(k, v)| {
            let kl = k.to_ascii_lowercase();
            !matches!(
                kl.as_str(),
                "input_mode"
                    | "profile"
                    | "mouse_camera"
                    | "map_mouse"
                    | "prompts"
                    | "sensitivity"
                    | "ads_sensitivity"
                    | "invert_y"
                    | "wheel_scroll_invert"
                    | "lmb_melee"
                    | "vehicle_auto_center"
                    | "keyboard_driving"
            ) && !v.contains('\\')
                && !v.contains('/')
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    extra.sort_by(|a, b| a.0.cmp(&b.0));
    out.extend(extra);
    out
}

pub(crate) fn take_rebind_mouse_vk() -> Option<u8> {
    match REBIND_MOUSE_VK.swap(0, Ordering::AcqRel) {
        0 => None,
        vk => Some(vk),
    }
}

pub(crate) fn set_controls_mode(mode: ControlsMode) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.input_mode = mode;
        s.entries
            .insert("input_mode".to_owned(), mode.as_str().to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "input_mode", &["enabled"], mode.as_str());
    })
}

pub fn mouse_camera_direct() -> bool {
    let _ = load_config();
    MOUSE_CAMERA_DIRECT.load(Ordering::Relaxed)
}

pub(crate) fn set_mouse_camera_direct(direct: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.mouse_camera_direct = direct;
        let val = if direct { "direct" } else { "stick" };
        s.entries.insert("mouse_camera".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "mouse_camera", &[], val);
    })
}

pub fn map_mouse_enabled() -> bool {
    let _ = load_config();
    MAP_MOUSE_ENABLED.load(Ordering::Relaxed)
}

pub(crate) fn set_map_mouse(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.map_mouse = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("map_mouse".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "map_mouse", &[], val);
    })
}

pub fn prompt_preference() -> PromptPreference {
    let _ = load_config();
    PromptPreference::from_u8(PROMPT_PREF.load(Ordering::Acquire))
}

pub(crate) fn set_prompt_preference(pref: PromptPreference) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.prompt_pref = pref;
        let val = pref.as_str();
        s.entries.insert("prompts".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "prompts", &[], val);
    })
}

pub(crate) fn set_sensitivity(sens: f32) -> Result<PathBuf, String> {
    let clamped = sens.clamp(MIN_SENS, MAX_SENS);
    mutate_and_save(|s| {
        s.sens = clamped;
        let val = format!("{clamped:.2}");
        s.entries.insert("sensitivity".to_owned(), val.clone());
        s.entries.remove("mouse_sensitivity");
        s.raw_text = upsert_ini_key(&s.raw_text, "sensitivity", &["mouse_sensitivity"], &val);
    })
}

pub(crate) fn adjust_sensitivity(factor: f32) -> f32 {
    let cur = look_sensitivity();
    let next = (cur * factor).clamp(MIN_SENS, MAX_SENS);
    let _ = set_sensitivity(next);
    next
}

pub fn ads_sensitivity() -> f32 {
    let _ = load_config();
    ads_multiplier()
}

pub(crate) fn set_ads_sensitivity(sens: f32) -> Result<PathBuf, String> {
    let clamped = sens.clamp(MIN_ADS_SENS, MAX_ADS_SENS);
    mutate_and_save(|s| {
        s.ads_sens = clamped;
        let val = format!("{clamped:.2}");
        s.entries.insert("ads_sensitivity".to_owned(), val.clone());
        s.raw_text = upsert_ini_key(&s.raw_text, "ads_sensitivity", &[], &val);
    })
}

pub(crate) fn set_invert_y(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.invert_y = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("invert_y".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "invert_y", &[], val);
    })
}

pub(crate) fn wheel_invert() -> bool {
    let _ = load_config();
    WHEEL_INVERT.load(Ordering::Relaxed)
}

pub(crate) fn set_wheel_invert(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.wheel_invert = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("wheel_invert".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "wheel_invert", &[], val);
    })
}

pub(crate) fn lmb_melee() -> bool {
    let _ = load_config();
    LMB_MELEE.load(Ordering::Relaxed)
}

pub(crate) fn set_lmb_melee(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.lmb_melee = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("lmb_melee".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "lmb_melee", &[], val);
    })
}

pub(crate) fn set_vehicle_auto_center_mode(mode: AutoCenterMode) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.vehicle_auto_center = mode;
        let val = mode.ini_value();
        s.entries
            .insert("vehicle_auto_center".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "vehicle_auto_center", &[], val);
    })
}

pub(crate) fn set_keyboard_driving(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.keyboard_driving = on;
        let val = if on { "1" } else { "0" };
        s.entries
            .insert("keyboard_driving".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "keyboard_driving", &[], val);
    })
}

pub(crate) fn format_binding(control_key: &str) -> String {
    let guard = store().lock().unwrap_or_else(|e| e.into_inner());
    let Some(meta) = CONTROLS.iter().find(|m| m.key == control_key) else {
        return "(unknown)".to_owned();
    };
    let lookup = std::iter::once(meta.key)
        .chain(meta.aliases.iter().copied())
        .find_map(|k| guard.entries.get(k));
    match lookup {
        Some(configured) => {
            let trimmed = configured.trim();
            if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("unbound") {
                "(unbound)".to_owned()
            } else {
                let names: Vec<String> = trimmed
                    .split(',')
                    .filter_map(|p| parse_vk(p.trim()).map(vk_name))
                    .collect();
                if names.is_empty() {
                    meta.default_text.to_owned()
                } else {
                    names.join(", ")
                }
            }
        }
        None if meta.key == "walk" => {
            let names: Vec<String> = guard
                .bindings
                .walk_vks
                .iter()
                .map(|&vk| vk_name(vk))
                .collect();
            if names.is_empty() {
                "(unbound)".to_owned()
            } else {
                names.join(", ")
            }
        }
        None if meta.key == "map" => {
            let names: Vec<String> = guard
                .bindings
                .map_vks
                .iter()
                .map(|&vk| vk_name(vk))
                .collect();
            if names.is_empty() {
                "(unbound)".to_owned()
            } else {
                names.join(", ")
            }
        }
        None if meta.default_text == "none" => "(unbound)".to_owned(),
        None => meta.default_text.to_owned(),
    }
}

pub(crate) fn rebind_control(control_key: &str, raw_vk: u8) -> Result<(String, PathBuf), String> {
    let meta = CONTROLS
        .iter()
        .find(|m| m.key == control_key)
        .ok_or_else(|| format!("unknown control: {control_key}"))?;
    let vk = normalize_rebind_vk(raw_vk);
    let name = vk_name(vk);
    let path = mutate_and_save(|s| {
        for &alias in meta.aliases {
            s.entries.remove(alias);
        }
        s.entries.insert(meta.key.to_owned(), name.clone());
        s.raw_text = upsert_ini_key(&s.raw_text, meta.key, meta.aliases, &name);
        mark_custom(s);
    })?;
    Ok((name, path))
}

pub(crate) fn clear_control(control_key: &str) -> Result<PathBuf, String> {
    let meta = CONTROLS
        .iter()
        .find(|m| m.key == control_key)
        .ok_or_else(|| format!("unknown control: {control_key}"))?;
    mutate_and_save(|s| {
        for &alias in meta.aliases {
            s.entries.remove(alias);
        }
        s.entries.insert(meta.key.to_owned(), "none".to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, meta.key, meta.aliases, "none");
        mark_custom(s);
    })
}

/// Key & mouse binding profile selectable in `F1 -> Controls`.
///
/// `Modern` is the built-in default layout; `Classic` is the classic PC action-game
/// layout mapped onto the title's default pad scheme (`Shift` run, `Space` jump,
/// `Ctrl` crouch, `F`/`E` enter/interact, `Mouse3`/`B` melee, `G` walk/horn,
/// `Q` cover/radio, `H` headlights); `Custom` is any hand-edited or rebound layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Profile {
    Modern,
    Classic,
    Custom,
}

impl Profile {
    pub(crate) const ALL: [Profile; 3] = [Profile::Modern, Profile::Classic, Profile::Custom];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Profile::Modern => "modern",
            Profile::Classic => "classic",
            Profile::Custom => "custom",
        }
    }

    pub(crate) fn i18n_key(self) -> &'static str {
        match self {
            Profile::Modern => "controls.profile.modern",
            Profile::Classic => "controls.profile.classic",
            Profile::Custom => "controls.profile.custom",
        }
    }

    fn parse(text: &str) -> Option<Profile> {
        match text.trim().to_ascii_lowercase().as_str() {
            "modern" | "default" => Some(Profile::Modern),
            "classic" => Some(Profile::Classic),
            "custom" => Some(Profile::Custom),
            _ => None,
        }
    }

    fn preset(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Profile::Classic => CLASSIC_PRESET,
            Profile::Modern | Profile::Custom => &[],
        }
    }
}

/// Classic PC action-game layout mapped onto the title's default pad scheme.
const CLASSIC_PRESET: &[(&str, &str)] = &[
    ("move_up", "W"),
    ("move_down", "S"),
    ("move_left", "A"),
    ("move_right", "D"),
    ("walk", "G"),
    ("sprint", "SPACE"),
    ("jump", "MOUSE3, B"),
    ("crouch", "SHIFT"),
    ("reload", "CTRL"),
    ("enter_vehicle", "F, E"),
    ("interact", "none"),
    ("weapon_wheel", "TAB"),
    ("cover", "Q"),
    ("look_behind", "C"),
    ("focus", "CAPSLOCK"),
    ("confirm", "ENTER"),
    ("cancel", "BACKSPACE"),
    ("view", "V"),
    ("menu", "ESC"),
    ("pause", "P"),
    ("map", "M"),
    ("dpad_up", "UP, T"),
    ("dpad_down", "DOWN"),
    ("dpad_left", "LEFT"),
    ("dpad_right", "RIGHT"),
    ("aim_key", "Z"),
    ("shoot_key", "X"),
    ("handbrake", "SPACE"),
    ("right_stick_mouse", "ALT"),
    ("horn", "G"),
    ("radio_wheel", "Q"),
    ("headlights", "H"),
    ("duck", "none"),
    // Analog puzzle stick drags on side mouse buttons + dual WASD/Numpad pilot-seat controls.
    (KEY_DRAG_LEFT, "MOUSE4"),
    (KEY_DRAG_RIGHT, "MOUSE5"),
    (KEY_FLIGHT_THROTTLE_UP, "NUMADD"),
    (KEY_FLIGHT_THROTTLE_DOWN, "NUMSUBTRACT"),
    (KEY_FLIGHT_YAW_LEFT, "Q, NUM7"),
    (KEY_FLIGHT_YAW_RIGHT, "E, NUM9"),
    (KEY_FLIGHT_PITCH_DOWN, "W, NUM8"),
    (KEY_FLIGHT_PITCH_UP, "S, NUM5"),
    (KEY_FLIGHT_ROLL_LEFT, "A, NUM4"),
    (KEY_FLIGHT_ROLL_RIGHT, "D, NUM6"),
    (KEY_FLIGHT_FIRE, "SPACE, NUM0"),
    (KEY_FLIGHT_GEAR, "G"),
];

/// Upgrade-compatible keys backfilled into existing `profile = classic` configs
/// without reclassifying them as `Custom`.
const CLASSIC_UPGRADE_KEYS: [&str; 12] = [
    KEY_DRAG_LEFT,
    KEY_DRAG_RIGHT,
    KEY_FLIGHT_THROTTLE_UP,
    KEY_FLIGHT_THROTTLE_DOWN,
    KEY_FLIGHT_YAW_LEFT,
    KEY_FLIGHT_YAW_RIGHT,
    KEY_FLIGHT_PITCH_DOWN,
    KEY_FLIGHT_PITCH_UP,
    KEY_FLIGHT_ROLL_LEFT,
    KEY_FLIGHT_ROLL_RIGHT,
    KEY_FLIGHT_FIRE,
    KEY_FLIGHT_GEAR,
];

fn backfill_preset_defaults(
    entries: &HashMap<String, String>,
    profile: Profile,
) -> (HashMap<String, String>, Vec<(&'static str, &'static str)>) {
    let mut merged = entries.clone();
    let mut added = Vec::new();
    for &(ini_key, default_val) in profile.preset() {
        if CLASSIC_UPGRADE_KEYS.contains(&ini_key) && !merged.contains_key(ini_key) {
            merged.insert(ini_key.to_owned(), default_val.to_owned());
            added.push((ini_key, default_val));
        }
    }
    (merged, added)
}

/// Collects every `controls.ini` key and alias associated with key/mouse bindings.
fn binding_key_names() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = Vec::new();
    for m in CONTROLS {
        names.push(m.key);
        names.extend(m.aliases.iter().copied());
    }
    names.extend(["confirm", "cancel", "pause"]);
    names
}

fn remove_ini_keys(text: &str, names: &[&str]) -> String {
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let kept: Vec<&str> = text
        .trim_start_matches('\u{FEFF}')
        .lines()
        .filter(|raw_line| {
            let code = raw_line.split([';', '#']).next().unwrap_or("").trim();
            if code.is_empty() || code.starts_with('[') {
                return true;
            }
            match code.split_once('=') {
                Some((lhs, _)) => !names.iter().any(|n| lhs.trim().eq_ignore_ascii_case(n)),
                None => true,
            }
        })
        .collect();
    (!kept.is_empty())
        .then(|| format!("{}{eol}", kept.join(eol)))
        .unwrap_or_default()
}

/// Resolves a boolean toggle that flipped to default-ON in schema v2 (`keyboard_driving`,
/// `lmb_melee`): env var wins, unmodified v1 `Modern` configs upgrade cleanly to `default_on`,
/// and explicit v2 or `Custom` / `Classic` settings are preserved verbatim.
fn resolve_modern_default_flag(
    custom: &HashMap<String, String>,
    ini_key: &str,
    env_val: Option<&str>,
    profile: Profile,
    schema_version: u32,
    default_on: bool,
) -> bool {
    if let Some(raw) = env_val {
        return IniConfigView::parse_flag(raw.trim());
    }
    if schema_version < CONTROLS_SCHEMA_VERSION && profile == Profile::Modern {
        return default_on;
    }
    if let Some(val) = custom.get(ini_key) {
        IniConfigView::parse_flag(val)
    } else {
        default_on
    }
}

/// Legacy v1 `Modern` keys that `reset_defaults()` previously wrote explicitly before v2
/// upgraded `focus`, `menu`, `horn`, `radio_wheel`, `headlights`, `duck`, and pilot binds.
const LEGACY_V1_MODERN_DEFAULTS: &[(&str, &str)] = &[
    ("move_up", "W"),
    ("move_down", "S"),
    ("move_left", "A"),
    ("move_right", "D"),
    ("sprint", "Shift"),
    ("jump", "Space"),
    ("reload", "R"),
    ("enter_vehicle", "F"),
    ("interact", "E"),
    ("weapon_wheel", "Tab"),
    ("cover", "Q"),
    ("crouch", "Ctrl"),
    ("look_behind", "C"),
    ("focus", "CapsLock"),
    ("handbrake", "Space"),
    ("right_stick_mouse", "Alt"),
    ("shoot_key", "X"),
    ("aim_key", "Z"),
    ("menu", "Esc"),
    ("map", "M"),
    ("view", "V"),
    ("dpad_up", "Up"),
    ("dpad_down", "Down"),
    ("dpad_left", "Left"),
    ("dpad_right", "Right"),
];

fn is_legacy_v1_modern_entries(entries: &HashMap<String, String>) -> bool {
    let schema = entries
        .get("config_version")
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(1);
    if schema >= CONTROLS_SCHEMA_VERSION {
        return false;
    }
    let names = binding_key_names();
    let mut saw_v1_diff = false;
    for (k, v) in entries {
        if !names.contains(&k.as_str()) {
            continue;
        }
        let Some(&(_, expected)) = LEGACY_V1_MODERN_DEFAULTS
            .iter()
            .find(|&&(lk, _)| lk.eq_ignore_ascii_case(k))
        else {
            return false;
        };
        if !v.trim().eq_ignore_ascii_case(expected) {
            return false;
        }
        if matches!(k.as_str(), "focus" | "menu") {
            saw_v1_diff = true;
        }
    }
    saw_v1_diff
}

fn upgrade_legacy_v1_modern_entries(entries: &mut HashMap<String, String>, raw_text: &mut String) {
    // Strip untouched v1 focus/menu defaults so build_bindings uses v2 PC Native defaults
    // (`CapsLock, Mouse3` and `Esc, P`), while preserving user sensitivity/mode preferences.
    let strip_if_legacy = |entries: &mut HashMap<String, String>,
                           raw_text: &mut String,
                           key: &str,
                           legacy_val: &str| {
        if entries
            .get(key)
            .is_some_and(|v| v.trim().eq_ignore_ascii_case(legacy_val))
        {
            entries.remove(key);
            *raw_text = remove_ini_keys(raw_text, &[key]);
        }
    };
    strip_if_legacy(entries, raw_text, "focus", "CapsLock");
    strip_if_legacy(entries, raw_text, "menu", "Esc");
}

fn infer_profile(entries: &HashMap<String, String>) -> Profile {
    let matches = |p: Profile| {
        if p == Profile::Modern && is_legacy_v1_modern_entries(entries) {
            return true;
        }
        let preset: HashMap<String, String> = p
            .preset()
            .iter()
            .map(|&(k, v)| (k.to_owned(), v.to_owned()))
            .collect();
        let (upgraded, _) = backfill_preset_defaults(entries, p);
        build_bindings(&preset) == build_bindings(&upgraded)
    };
    match entries.get("profile").and_then(|v| Profile::parse(v)) {
        Some(Profile::Custom) => Profile::Custom,
        Some(p) => {
            if matches(p) {
                p
            } else {
                Profile::Custom
            }
        }
        None => [Profile::Modern, Profile::Classic]
            .into_iter()
            .find(|&p| matches(p))
            .unwrap_or(Profile::Custom),
    }
}

fn set_profile_entry(s: &mut LiveStore, p: Profile) {
    s.profile = p;
    s.entries
        .insert("profile".to_owned(), p.as_str().to_owned());
    s.raw_text = upsert_ini_key(&s.raw_text, "profile", &[], p.as_str());
}

fn mark_custom(s: &mut LiveStore) {
    set_profile_entry(s, Profile::Custom);
}

fn apply_profile_to(raw_text: &mut String, entries: &mut HashMap<String, String>, p: Profile) {
    if p != Profile::Custom {
        let names = binding_key_names();
        *raw_text = remove_ini_keys(raw_text, &names);
        entries.retain(|k, _| !names.contains(&k.as_str()));
        for &(ini_key, default_val) in p.preset() {
            entries.insert(ini_key.to_owned(), default_val.to_owned());
            *raw_text = upsert_ini_key(raw_text, ini_key, &[], default_val);
        }
    }
    entries.insert("profile".to_owned(), p.as_str().to_owned());
    *raw_text = upsert_ini_key(raw_text, "profile", &[], p.as_str());
}

pub(crate) fn profile() -> Profile {
    store().lock().unwrap_or_else(|e| e.into_inner()).profile
}

pub(crate) fn set_profile(p: Profile) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        apply_profile_to(&mut s.raw_text, &mut s.entries, p);
        s.profile = p;
    })
}

fn default_controls_ini_text() -> String {
    let mut lines = vec![
        "; Mouse & Keyboard controls for PegasusVI (editable live via F1 -> Controls)".to_owned(),
        format!("config_version = {CONTROLS_SCHEMA_VERSION}"),
        "input_mode = auto".to_owned(),
        "mouse_camera = direct".to_owned(),
        "map_mouse = 1".to_owned(),
        "prompts = auto".to_owned(),
        "profile = modern".to_owned(),
        "sensitivity = 1.00".to_owned(),
        "ads_sensitivity = 1.00".to_owned(),
        "invert_y = 0".to_owned(),
        "wheel_invert = 0".to_owned(),
        "keyboard_driving = 1".to_owned(),
        "vehicle_auto_center = 1".to_owned(),
        "lmb_melee = 1".to_owned(),
    ];
    for m in CONTROLS.iter().filter(|m| m.default_text != "none") {
        lines.push(format!("{} = {}", m.key, m.default_text));
    }
    let mut text = lines.join("\n");
    text.push('\n');
    text
}

pub(crate) fn reset_defaults() -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.raw_text = default_controls_ini_text();
        s.entries = parse_ini_text(&s.raw_text);
        s.input_mode = ControlsMode::Auto;
        s.mouse_camera_direct = true;
        s.map_mouse = true;
        s.prompt_pref = PromptPreference::Auto;
        s.sens = 1.0;
        s.ads_sens = 1.0;
        s.invert_y = false;
        s.wheel_invert = false;
        s.lmb_melee = true;
        s.vehicle_auto_center = AutoCenterMode::On;
        s.keyboard_driving = true;
        set_profile_entry(s, Profile::Modern);
    })
}

/// Keys bound to each gamepad control on foot (first choice first) for PC key-cap prompts.
pub fn bound_keys() -> Vec<(pegasus_core::pad::PadControl, Vec<u8>)> {
    bound_keys_for_context(PromptContext::OnFoot)
}

/// Keys bound to each gamepad control for a specific [`PromptContext`].
pub fn bound_keys_for_context(ctx: PromptContext) -> Vec<(pegasus_core::pad::PadControl, Vec<u8>)> {
    let cfg = load_config();
    let kbd_drive = KEYBOARD_DRIVING.load(Ordering::Relaxed);
    bound_keys_for_context_of(&cfg, kbd_drive, ctx)
}

/// All six context-specific PC key-cap tables for live Scaleform prompt switching.
pub fn all_context_bound_keys()
-> [Vec<(pegasus_core::pad::PadControl, Vec<u8>)>; PromptContext::COUNT] {
    let cfg = load_config();
    let kbd_drive = KEYBOARD_DRIVING.load(Ordering::Relaxed);
    all_context_bound_keys_of(&cfg, kbd_drive)
}

fn all_context_bound_keys_of(
    cfg: &Bindings,
    keyboard_driving: bool,
) -> [Vec<(pegasus_core::pad::PadControl, Vec<u8>)>; PromptContext::COUNT] {
    std::array::from_fn(|i| {
        bound_keys_for_context_of(cfg, keyboard_driving, PromptContext::from_u8(i as u8))
    })
}

#[cfg(test)]
fn bound_keys_of(cfg: &Bindings) -> Vec<(pegasus_core::pad::PadControl, Vec<u8>)> {
    bound_keys_for_context_of(
        cfg,
        KEYBOARD_DRIVING.load(Ordering::Relaxed),
        PromptContext::OnFoot,
    )
}

fn bound_keys_for_context_of(
    cfg: &Bindings,
    keyboard_driving: bool,
    ctx: PromptContext,
) -> Vec<(pegasus_core::pad::PadControl, Vec<u8>)> {
    use pegasus_core::pad::PadControl as Pad;
    const VK_LBUTTON: u8 = 0x01;
    const VK_RBUTTON: u8 = 0x02;
    const VK_MBUTTON: u8 = 0x04;
    const VK_XBUTTON1: u8 = 0x05;
    const VK_XBUTTON2: u8 = 0x06;

    let keys = |bit: u32| -> Vec<u8> {
        let mut found: Vec<u8> = Vec::new();
        for &(vk, bound) in &cfg.buttons {
            if bound == bit && !found.contains(&vk) {
                found.push(vk);
            }
        }
        found
    };
    let then = |mut first: Vec<u8>, more: &[u8]| -> Vec<u8> {
        for &vk in more {
            if vk != 0 && !first.contains(&vk) {
                first.push(vk);
            }
        }
        first
    };
    let one = |vk: u8| if vk != 0 { vec![vk] } else { Vec::new() };
    let mouse_claimed = |vk: u8| {
        cfg.buttons.iter().any(|&(k, _)| k == vk)
            || cfg.focus_vks.contains(&vk)
            || cfg.map_vks.contains(&vk)
            || cfg.walk_vks.contains(&vk)
            || cfg.left_trigger_vk == vk
            || cfg.right_trigger_vk == vk
            || cfg.drag_left_vks.contains(&vk)
            || cfg.drag_right_vks.contains(&vk)
    };
    let then_mouse = |first: Vec<u8>, vk: u8| -> Vec<u8> {
        if mouse_claimed(vk) {
            first
        } else {
            then(first, &[vk])
        }
    };
    let trigger_keys = |vk: u8, default_mouse: u8| -> Vec<u8> {
        if is_mouse_vk(vk) {
            vec![vk]
        } else {
            then(vec![default_mouse], &[vk])
        }
    };
    let view_keys = if !cfg.map_vks.is_empty() {
        cfg.map_vks.clone()
    } else {
        cfg.camera_view_vks.clone()
    };

    // Base table: On-Foot bindings (no menu Enter/Backspace override — Menu has its own context).
    let mut table = vec![
        (Pad::Menu, keys(MENU)),
        (Pad::View, view_keys.clone()),
        (Pad::A, keys(A)),
        (Pad::B, keys(B)),
        (Pad::X, keys(X)),
        (Pad::Y, keys(Y)),
        (Pad::Up, keys(UP)),
        (Pad::Down, keys(DOWN)),
        (Pad::Left, keys(LEFT)),
        (Pad::Right, keys(RIGHT)),
        (
            Pad::LeftShoulder,
            then_mouse(keys(LEFT_SHOULDER), VK_XBUTTON1),
        ),
        (
            Pad::RightShoulder,
            then_mouse(keys(RIGHT_SHOULDER), VK_XBUTTON2),
        ),
        (Pad::LeftStick, keys(LEFT_STICK)),
        (Pad::RightStick, then_mouse(keys(RIGHT_STICK), VK_MBUTTON)),
        (
            Pad::LeftTrigger,
            trigger_keys(cfg.left_trigger_vk, VK_RBUTTON),
        ),
        (
            Pad::RightTrigger,
            trigger_keys(cfg.right_trigger_vk, VK_LBUTTON),
        ),
        (Pad::LeftStickUp, one(cfg.move_up)),
        (Pad::LeftStickDown, one(cfg.move_down)),
        (Pad::LeftStickLeft, one(cfg.move_left)),
        (Pad::LeftStickRight, one(cfg.move_right)),
        (Pad::RightStickUp, vec![pegasus_core::pad::VK_MOUSE_UP]),
        (Pad::RightStickDown, vec![pegasus_core::pad::VK_MOUSE_DOWN]),
        (Pad::RightStickLeft, vec![pegasus_core::pad::VK_MOUSE_LEFT]),
        (
            Pad::RightStickRight,
            vec![pegasus_core::pad::VK_MOUSE_RIGHT],
        ),
    ];

    let set_ctrl = |rows: &mut Vec<(Pad, Vec<u8>)>, ctrl: Pad, vks: Vec<u8>| {
        if let Some((_, slot)) = rows.iter_mut().find(|(c, _)| *c == ctrl) {
            *slot = vks;
        }
    };

    match ctx {
        PromptContext::OnFoot => table,
        PromptContext::Menu => {
            set_ctrl(&mut table, Pad::LeftShoulder, vec![b'Q']);
            set_ctrl(&mut table, Pad::RightShoulder, vec![b'E']);
            set_ctrl(&mut table, Pad::A, vec![0x0D, 0x20]);
            set_ctrl(&mut table, Pad::B, vec![0x1B, 0x08]);
            set_ctrl(&mut table, Pad::X, vec![b'F']);
            set_ctrl(&mut table, Pad::Y, vec![b'R']);
            set_ctrl(
                &mut table,
                Pad::View,
                if !view_keys.is_empty() {
                    view_keys
                } else {
                    vec![0x09]
                },
            );
            set_ctrl(&mut table, Pad::LeftStick, vec![0x11]);
            set_ctrl(&mut table, Pad::RightStick, vec![b'C']);
            set_ctrl(&mut table, Pad::Up, vec![0x26]);
            set_ctrl(&mut table, Pad::Down, vec![0x28]);
            set_ctrl(&mut table, Pad::Left, vec![0x25]);
            set_ctrl(&mut table, Pad::Right, vec![0x27]);
            set_ctrl(&mut table, Pad::LeftTrigger, vec![VK_RBUTTON]);
            set_ctrl(&mut table, Pad::RightTrigger, vec![VK_LBUTTON]);
            table
        }
        PromptContext::Wheel => {
            // Keeps user's bound weapon_wheel (default Tab) for LB; maps exact wheel overrides.
            set_ctrl(&mut table, Pad::RightShoulder, vec![b'R']);
            set_ctrl(&mut table, Pad::Left, vec![b'Q']);
            set_ctrl(&mut table, Pad::Right, vec![b'E']);
            set_ctrl(&mut table, Pad::A, vec![VK_LBUTTON, b'F', 0x20]);
            set_ctrl(&mut table, Pad::X, vec![b'X']);
            set_ctrl(&mut table, Pad::Y, vec![b'G']);
            table
        }
        PromptContext::LockOn => {
            set_ctrl(&mut table, Pad::X, vec![b'E']);
            set_ctrl(&mut table, Pad::B, vec![b'F']);
            set_ctrl(&mut table, Pad::Y, vec![b'R']);
            set_ctrl(&mut table, Pad::A, vec![b'Q']);
            set_ctrl(&mut table, Pad::RightShoulder, vec![b'G']);
            set_ctrl(&mut table, Pad::Right, vec![b'H']);
            table
        }
        PromptContext::Vehicle => {
            if !keyboard_driving {
                return table;
            }
            if cfg.move_up != 0 {
                set_ctrl(&mut table, Pad::RightTrigger, vec![cfg.move_up]);
            }
            if cfg.move_down != 0 {
                set_ctrl(&mut table, Pad::LeftTrigger, vec![cfg.move_down]);
            }
            let a_vks = then(one(cfg.handbrake_vk), &cfg.duck_vks);
            if !a_vks.is_empty() {
                set_ctrl(&mut table, Pad::A, a_vks);
            }
            if !cfg.horn_vks.is_empty() {
                set_ctrl(&mut table, Pad::LeftStick, cfg.horn_vks.clone());
            }
            if !cfg.headlights_vks.is_empty() {
                set_ctrl(&mut table, Pad::Right, cfg.headlights_vks.clone());
            }
            if !cfg.radio_vks.is_empty() {
                set_ctrl(&mut table, Pad::Left, cfg.radio_vks.clone());
            }
            set_ctrl(&mut table, Pad::RightShoulder, vec![VK_LBUTTON]);
            set_ctrl(&mut table, Pad::X, vec![0x09]);
            if !cfg.camera_view_vks.is_empty() {
                set_ctrl(&mut table, Pad::B, cfg.camera_view_vks.clone());
            }
            set_ctrl(&mut table, Pad::LeftStickUp, vec![0x10]);
            set_ctrl(&mut table, Pad::LeftStickDown, vec![0x11]);
            table
        }
        PromptContext::Aircraft => {
            if !cfg.aircraft.has_any() {
                return bound_keys_for_context_of(cfg, keyboard_driving, PromptContext::Vehicle);
            }
            let air = &cfg.aircraft;
            let set_flight = |rows: &mut Vec<(Pad, Vec<u8>)>, ctrl: Pad, act: FlightAction| {
                let vks = air.keys_for(act);
                if !vks.is_empty() {
                    set_ctrl(rows, ctrl, vks.to_vec());
                }
            };
            set_flight(&mut table, Pad::RightTrigger, FlightAction::ThrottleUp);
            set_flight(&mut table, Pad::LeftTrigger, FlightAction::ThrottleDown);
            set_flight(&mut table, Pad::X, FlightAction::YawLeft);
            set_flight(&mut table, Pad::B, FlightAction::YawRight);
            set_flight(&mut table, Pad::LeftStick, FlightAction::LandingGear);
            let mut fire = air.keys_for(FlightAction::Fire).to_vec();
            if let Some(pos) = fire.iter().position(|&vk| vk == VK_LBUTTON)
                && pos != 0
            {
                fire.remove(pos);
                fire.insert(0, VK_LBUTTON);
            }
            if !fire.is_empty() {
                set_ctrl(&mut table, Pad::RightShoulder, fire);
            }
            set_flight(&mut table, Pad::LeftStickUp, FlightAction::PitchDown);
            set_flight(&mut table, Pad::LeftStickDown, FlightAction::PitchUp);
            set_flight(&mut table, Pad::LeftStickLeft, FlightAction::RollLeft);
            set_flight(&mut table, Pad::LeftStickRight, FlightAction::RollRight);
            table
        }
    }
}

/// Selects the active [`PromptContext`] using the exact override precedence of [`mnk_pad`].
const fn resolve_prompt_context(
    in_menu: bool,
    wheel_open: bool,
    in_pilot_seat: bool,
    in_driver_seat: bool,
    lock_on: bool,
) -> PromptContext {
    if in_menu {
        PromptContext::Menu
    } else if wheel_open {
        PromptContext::Wheel
    } else if in_pilot_seat {
        PromptContext::Aircraft
    } else if in_driver_seat {
        PromptContext::Vehicle
    } else if lock_on {
        PromptContext::LockOn
    } else {
        PromptContext::OnFoot
    }
}

#[inline]
fn publish_prompt_context(ctx: PromptContext) {
    #[cfg(windows)]
    pegasus_game::prompts::hook::set_prompt_context(ctx);
    #[cfg(not(windows))]
    let _ = ctx;
}

pub fn mouse_captured() -> bool {
    CAPTURED.load(Ordering::Relaxed)
}

/// Cached world-map open hint read by the dedicated raw-mouse thread without touching title memory.
pub(super) fn map_open_hint() -> bool {
    MAP_OPEN_HINT.load(Ordering::Relaxed)
}

/// Whether vertical mouse-wheel inversion is active.
pub(super) fn wheel_inverted() -> bool {
    WHEEL_INVERT.load(Ordering::Relaxed)
}

/// Lock-free ingestion point for the dedicated `HWND_MESSAGE` raw-mouse thread.
pub(super) fn ingest_raw_mouse_delta(dx: i64, dy: i64, wheel: i64) {
    if dx != 0 {
        RAW_DX.fetch_add(dx, Ordering::Relaxed);
    }
    if dy != 0 {
        RAW_DY.fetch_add(dy, Ordering::Relaxed);
    }
    if wheel != 0 {
        WHEEL_ACCUM.fetch_add(wheel, Ordering::Relaxed);
    }
    if dx != 0 || dy != 0 {
        crate::vehicle::note_mouse_motion();
        if controls_mode() != ControlsMode::Pad {
            pegasus_game::prompts::hook::set_active_input(false, false);
        }
        if !RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed) {
            crate::mousehook::add_motion_i64(dx, dy);
        }
    }
}

pub(super) fn discard_motion() {
    RAW_DX.store(0, Ordering::Relaxed);
    RAW_DY.store(0, Ordering::Relaxed);
    WHEEL_ACCUM.store(0, Ordering::Relaxed);
    ARMED_AIMING.store(false, Ordering::Relaxed);
    crate::mousehook::clear_motion();
    let mut f = LOOK_FILTER.lock().unwrap_or_else(|e| e.into_inner());
    f.vx = 0.0;
    f.vy = 0.0;
    f.last_sample = None;
    f.last_motion = None;
    // A held puzzle drag is not motion to throw away: it keeps its place and
    // goes on from there when the mouse comes back.
    MAP_MACRO.lock().unwrap_or_else(|e| e.into_inner()).reset();
}

/// The saved base look sensitivity (`controls.ini` `sensitivity`, `PEGASUS_MOUSE_SENS`;
/// 1.0 by default). Never multiplied by `ads_sensitivity` so UI and `[`/`]` stay exact.
pub fn look_sensitivity() -> f32 {
    let _ = load_config();
    f32::from_bits(SENS_BITS.load(Ordering::Relaxed)).max(0.01)
}

/// Runtime camera look sensitivity (`look_sensitivity() * ads_sensitivity()` while aiming armed).
pub fn camera_look_sensitivity() -> f32 {
    effective_look_sensitivity(
        look_sensitivity(),
        ads_multiplier(),
        ARMED_AIMING.load(Ordering::Relaxed),
    )
}

fn effective_look_sensitivity(base: f32, ads_mult: f32, armed_aiming: bool) -> f32 {
    if armed_aiming {
        (base * ads_mult).max(0.01)
    } else {
        base.max(0.01)
    }
}

fn ads_multiplier() -> f32 {
    match ADS_SENS_BITS.load(Ordering::Relaxed) {
        0 => 1.0,
        bits => f32::from_bits(bits).clamp(MIN_ADS_SENS, MAX_ADS_SENS),
    }
}

fn apply_lmb_melee(
    on_foot: bool,
    wheel_open: bool,
    mouse_mask: u32,
    feature_on: bool,
    unarmed: Option<bool>,
    use_x: bool,
    pad_buttons: &mut u32,
) {
    if feature_on && on_foot && !wheel_open && (mouse_mask & MB_LEFT) != 0 && unarmed == Some(true)
    {
        *pad_buttons |= if use_x { X } else { B };
    }
}

/// Converts a client-space cursor position `(cx, cy)` inside `(width, height)` into a
/// centered radial-wheel right-stick vector `(rx, ry)` in `[-1.0, 1.0]`.
///
/// Keeps a clean resting deadzone at the center of the wheel (`2.5%` of the shorter
/// viewport edge, minimum `10 px`) and clears RAGE's internal radial-wheel deadzone
/// smoothly once the pointer moves out toward any of the 8 wedges.
fn compute_wheel_cursor_stick(cx: i32, cy: i32, width: i32, height: i32) -> (f32, f32) {
    if width <= 0 || height <= 0 {
        return (0.0, 0.0);
    }
    let mid_x = width as f32 * 0.5;
    let mid_y = height as f32 * 0.5;
    let dx = cx as f32 - mid_x;
    let dy = -(cy as f32 - mid_y);
    let min_dim = width.min(height) as f32;
    let deadzone = (min_dim * 0.025).max(10.0);
    let outer_radius = (min_dim * 0.18).max(deadzone + 20.0);
    let dist = dx.hypot(dy);
    if dist <= deadzone || !dist.is_finite() {
        return (0.0, 0.0);
    }
    let t = ((dist - deadzone) / (outer_radius - deadzone)).clamp(0.0, 1.0);
    let mag = 0.35 + 0.65 * t;
    ((dx / dist) * mag, (dy / dist) * mag)
}

fn clear_wheel_cursor_stick() {
    WHEEL_STICK_X_BITS.store(0, Ordering::Relaxed);
    WHEEL_STICK_Y_BITS.store(0, Ordering::Relaxed);
}

fn wheel_cursor_stick() -> Option<(f32, f32)> {
    if !WHEEL_CURSOR_ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let x = f32::from_bits(WHEEL_STICK_X_BITS.load(Ordering::Relaxed));
    let y = f32::from_bits(WHEEL_STICK_Y_BITS.load(Ordering::Relaxed));
    Some((
        if x.is_finite() {
            x.clamp(-1.0, 1.0)
        } else {
            0.0
        },
        if y.is_finite() {
            y.clamp(-1.0, 1.0)
        } else {
            0.0
        },
    ))
}

fn notify_wheel_cursor_state(open: bool) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::HWND;
        use windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW;
        let raw = LAST_HWND.load(Ordering::Acquire);
        if raw != 0 {
            let hwnd = raw as HWND;
            unsafe {
                PostMessageW(hwnd, WM_PEGASUS_SYNC_WHEEL_CURSOR, usize::from(open), 0);
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = open;
    }
}

fn walk_stick(x: f32, y: f32, scale: f32) -> (f32, f32) {
    let len = x.hypot(y);
    if len <= 0.001 {
        return (x, y);
    }
    (x / len * scale, y / len * scale)
}

pub fn vehicle_auto_center_mode() -> AutoCenterMode {
    let _ = load_config();
    AutoCenterMode::from_u8(VEHICLE_AUTO_CENTER_MODE.load(Ordering::Relaxed))
}

pub fn keyboard_driving_wanted() -> bool {
    let _ = load_config();
    KEYBOARD_DRIVING.load(Ordering::Relaxed)
}

/// Reports whether any pilot-seat flight override is bound so `crate::vehicle`
/// polls player seating state only when needed.
pub fn flight_overrides_bound() -> bool {
    controls_mode() != ControlsMode::Pad && load_config().aircraft.has_any()
}

/// Reports whether vertical camera look inversion (`invert_y`) is active.
pub fn look_invert_y() -> bool {
    let _ = load_config();
    INVERT_Y.load(Ordering::Relaxed)
}

#[cfg(windows)]
fn register_raw_input_for_window(
    window: windows_sys::Win32::Foundation::HWND,
    retarget: bool,
) -> bool {
    use windows_sys::Win32::UI::Input::{RAWINPUTDEVICE, RegisterRawInputDevices};
    if controls_mode() == ControlsMode::Pad {
        return false;
    }
    let hwnd_val = window as usize;
    let mut tracker = FOCUS_TRACKER.lock().unwrap_or_else(|e| e.into_inner());
    if !tracker.should_register_raw(hwnd_val, retarget) {
        if hwnd_val != 0 && super::raw_mouse::is_active() {
            super::raw_mouse::set_target_hwnd(hwnd_val);
        }
        return hwnd_val != 0 && tracker.raw_input_target == hwnd_val;
    }
    let _ = load_config();
    // Prefer the dedicated `HWND_MESSAGE` raw-mouse thread when enabled and visible.
    // Because Win32 mouse Raw Input registration is process-wide, do NOT overwrite it
    // with the presenter HWND once the dedicated sink owns registration.
    if super::raw_mouse::ensure_started(hwnd_val) {
        tracker.raw_input_target = hwnd_val;
        return true;
    }
    let device = RAWINPUTDEVICE {
        usUsagePage: 0x01,
        usUsage: 0x02,
        dwFlags: 0,
        hwndTarget: window,
    };
    let registered =
        unsafe { RegisterRawInputDevices(&device, 1, size_of::<RAWINPUTDEVICE>() as u32) != 0 };
    if registered {
        let was_other = tracker.raw_input_target != 0 && tracker.raw_input_target != hwnd_val;
        tracker.raw_input_target = hwnd_val;
        if was_other {
            tracing::info!("kbm: retargeted Win32 Raw Input mouse registration to active HWND");
        } else {
            tracing::info!("kbm: registered Win32 Raw Input mouse device");
        }
    } else {
        tracing::warn!("kbm: Win32 RegisterRawInputDevices returned failure");
    }
    registered
}

#[cfg(windows)]
pub fn register_raw_mouse(window: windows_sys::Win32::Foundation::HWND) {
    let _ = register_raw_input_for_window(window, false);
}

/// Constrains the Win32 cursor to a 1x1 pixel rect at the client-area center
/// while captured so relative mouse packets never stall against screen borders.
#[cfg(windows)]
fn lock_cursor_at_center(window: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::Foundation::{POINT as WinPoint, RECT as WinRect};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::WindowsAndMessaging as win_ui;
    unsafe {
        let mut client = WinRect::default();
        if win_ui::GetClientRect(window, &mut client) == 0 {
            return;
        }
        let mut mid = WinPoint {
            x: client.left + (client.right - client.left) / 2,
            y: client.top + (client.bottom - client.top) / 2,
        };
        ClientToScreen(window, &mut mid);
        let _ = win_ui::SetCursorPos(mid.x, mid.y);
        let pin = WinRect {
            left: mid.x,
            top: mid.y,
            right: mid.x.saturating_add(1),
            bottom: mid.y.saturating_add(1),
        };
        win_ui::ClipCursor(&pin);
    }
}

#[cfg(windows)]
pub fn set_capture(window: windows_sys::Win32::Foundation::HWND, enable: bool) {
    use windows_sys::Win32::UI::WindowsAndMessaging as win_ui;
    let hwnd_val = window as usize;
    if enable {
        let _ = register_raw_input_for_window(window, true);
    }
    let was_captured = CAPTURED.swap(enable, Ordering::AcqRel);
    let prev_owner = {
        let mut tracker = FOCUS_TRACKER.lock().unwrap_or_else(|e| e.into_inner());
        let old = tracker.captured_window;
        tracker.captured_window = if enable { hwnd_val } else { 0 };
        old
    };
    if was_captured == enable && (!enable || prev_owner == hwnd_val) {
        return;
    }
    unsafe {
        if enable {
            lock_cursor_at_center(window);
            if !was_captured {
                while win_ui::ShowCursor(0) >= 0 {}
            }
            tracing::debug!("kbm: mouse capture engaged (center-pinned)");
        } else {
            win_ui::ClipCursor(std::ptr::null());
            while win_ui::ShowCursor(1) < 0 {}
            MOUSE_BUTTONS.store(0, Ordering::Relaxed);
            RIGHT_STICK_MOUSE_ACTIVE.store(false, Ordering::Relaxed);
            discard_motion();
            tracing::debug!("mouse: released");
        }
    }
}

/// Unconditionally clears any cursor clip/capture before process restart or shutdown.
pub fn release_cursor() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::UI::WindowsAndMessaging as win_ui;
        CAPTURED.store(false, Ordering::Release);
        FOCUS_TRACKER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .captured_window = 0;
        WAS_CAPTURED_BEFORE_MENU.store(false, Ordering::Release);
        MAP_RELEASED.store(false, Ordering::Release);
        WHEEL_CURSOR_WANTED.store(false, Ordering::Release);
        WHEEL_CURSOR_ACTIVE.store(false, Ordering::Release);
        WHEEL_CURSOR_RESTORE_CAPTURE.store(false, Ordering::Release);
        clear_wheel_cursor_stick();
        unsafe {
            win_ui::ClipCursor(std::ptr::null());
            while win_ui::ShowCursor(1) < 0 {}
        }
    }
}

/// Clips the OS cursor strictly to the window's client rectangle in screen space
/// and optionally recenters it to the radial wheel center `(cw/2, ch/2)`.
#[cfg(windows)]
fn clip_cursor_to_client_rect(window: windows_sys::Win32::Foundation::HWND, recenter: bool) {
    use windows_sys::Win32::Foundation::{POINT as WinPoint, RECT as WinRect};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::WindowsAndMessaging as win_ui;
    unsafe {
        let mut client = WinRect::default();
        if win_ui::GetClientRect(window, &mut client) == 0 {
            return;
        }
        let mut tl = WinPoint {
            x: client.left,
            y: client.top,
        };
        let mut br = WinPoint {
            x: client.right,
            y: client.bottom,
        };
        ClientToScreen(window, &mut tl);
        ClientToScreen(window, &mut br);
        if br.x <= tl.x || br.y <= tl.y {
            return;
        }
        if recenter {
            let mid_x = tl.x + (br.x - tl.x) / 2;
            let mid_y = tl.y + (br.y - tl.y) / 2;
            let _ = win_ui::SetCursorPos(mid_x, mid_y);
        }
        let screen_rect = WinRect {
            left: tl.x,
            top: tl.y,
            right: br.x,
            bottom: br.y,
        };
        win_ui::ClipCursor(&screen_rect);
    }
}

#[cfg(windows)]
fn show_wheel_arrow_cursor() {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        IDC_ARROW, LoadCursorW, SetCursor, ShowCursor,
    };
    unsafe {
        while ShowCursor(1) < 0 {}
        let hcur = LoadCursorW(std::ptr::null_mut(), IDC_ARROW);
        if !hcur.is_null() {
            SetCursor(hcur);
        }
    }
}

#[cfg(windows)]
fn enter_wheel_cursor(window: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::UI::WindowsAndMessaging as win_ui;
    if crate::settings::is_open()
        || super::mod_bridge::is_input_captured()
        || crate::mapmouse::is_map_active()
        || controls_mode() == ControlsMode::Pad
        || unsafe { win_ui::GetForegroundWindow() != window }
    {
        return;
    }
    if CAPTURED.load(Ordering::Acquire) {
        WHEEL_CURSOR_RESTORE_CAPTURE.store(true, Ordering::Release);
        set_capture(window, false);
    }
    WHEEL_CURSOR_ACTIVE.store(true, Ordering::Release);
    clear_wheel_cursor_stick();
    clip_cursor_to_client_rect(window, true);
    show_wheel_arrow_cursor();
}

#[cfg(windows)]
fn exit_wheel_cursor(window: windows_sys::Win32::Foundation::HWND, allow_recapture: bool) {
    use windows_sys::Win32::UI::WindowsAndMessaging as win_ui;
    let was_active = WHEEL_CURSOR_ACTIVE.swap(false, Ordering::AcqRel);
    clear_wheel_cursor_stick();
    if !was_active {
        if !allow_recapture {
            WHEEL_CURSOR_RESTORE_CAPTURE.store(false, Ordering::Release);
        }
        return;
    }
    unsafe { win_ui::ClipCursor(std::ptr::null()) };
    MOUSE_BUTTONS.store(0, Ordering::Relaxed);
    let should_restore = WHEEL_CURSOR_RESTORE_CAPTURE.swap(false, Ordering::AcqRel);
    if allow_recapture
        && should_restore
        && !crate::settings::is_open()
        && !super::mod_bridge::is_input_captured()
        && !crate::mapmouse::is_map_active()
        && mnk_enabled()
        && unsafe { win_ui::GetForegroundWindow() == window }
    {
        set_capture(window, true);
    }
}

/// Dispatch decision for a Win32 message received while the world map is open.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MapDispatch {
    /// Leave mouse capture and normal gameplay routing intact.
    Bypass,
    /// Keep capture intact (wheel-only mode), but forward this message to `mapmouse`.
    ForwardOnly,
    /// Release capture for OS cursor navigation without forwarding this specific message.
    ReleaseOnly,
    /// Release capture and forward pointer/wheel message to `mapmouse`.
    ReleaseAndForward,
}

#[cfg(windows)]
impl MapDispatch {
    fn releases_capture(self) -> bool {
        matches!(self, Self::ReleaseOnly | Self::ReleaseAndForward)
    }

    fn forwards_to_map(self) -> bool {
        matches!(self, Self::ForwardOnly | Self::ReleaseAndForward)
    }
}

#[cfg(windows)]
fn classify_map_message(wheel_only: bool, msg: u32) -> MapDispatch {
    use windows_sys::Win32::UI::WindowsAndMessaging as win_ui;
    match (wheel_only, msg) {
        (true, win_ui::WM_MOUSEWHEEL) => MapDispatch::ForwardOnly,
        (true, _) => MapDispatch::Bypass,
        (
            false,
            win_ui::WM_MOUSEMOVE
            | win_ui::WM_LBUTTONDOWN
            | win_ui::WM_LBUTTONUP
            | win_ui::WM_RBUTTONDOWN
            | win_ui::WM_RBUTTONUP
            | win_ui::WM_MBUTTONDOWN
            | win_ui::WM_MBUTTONUP
            | win_ui::WM_XBUTTONDOWN
            | win_ui::WM_MOUSEWHEEL,
        ) => MapDispatch::ReleaseAndForward,
        (false, _) => MapDispatch::ReleaseOnly,
    }
}

#[cfg(windows)]
fn hide_cursor_in_pad_mode(msg: u32, lparam: isize, is_foreground: bool) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging as win_ui;
    let hit_area = (lparam as u32) & 0xFFFF;
    is_foreground && msg == win_ui::WM_SETCURSOR && hit_area == win_ui::HTCLIENT
}

/// Notifies the window thread when the `F1` Settings Menu opens or closes so the
/// Windows cursor is immediately unlocked/shown on open and cleanly restored on close.
pub fn notify_menu_state_changed(open: bool) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::HWND;
        use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, PostMessageW};
        if open {
            if CAPTURED.load(Ordering::Acquire)
                || WHEEL_CURSOR_RESTORE_CAPTURE.swap(false, Ordering::AcqRel)
            {
                WAS_CAPTURED_BEFORE_MENU.store(true, Ordering::Release);
            }
            WHEEL_CURSOR_WANTED.store(false, Ordering::Release);
            WHEEL_CURSOR_ACTIVE.store(false, Ordering::Release);
            clear_wheel_cursor_stick();
            unsafe { ClipCursor(std::ptr::null()) };
        }
        let raw = LAST_HWND.load(Ordering::Acquire);
        if raw != 0 {
            let hwnd = raw as HWND;
            unsafe {
                PostMessageW(hwnd, WM_PEGASUS_SYNC_CURSOR, usize::from(open), 0);
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = open;
    }
}

#[cfg(windows)]
fn client_to_modal_logical(
    window: windows_sys::Win32::Foundation::HWND,
    client_x: i32,
    client_y: i32,
) -> Option<(i32, i32)> {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::UI::WindowsAndMessaging::GetClientRect;
    let rect = pegasus_gpu::overlay::live_menu_rect()?;
    let mut bounds = RECT::default();
    if unsafe { GetClientRect(window, &mut bounds) } == 0 {
        return None;
    }
    let cw = (bounds.right - bounds.left).max(1) as f64;
    let ch = (bounds.bottom - bounds.top).max(1) as f64;
    let bx = (f64::from(client_x) * f64::from(rect.back_w) / cw).round() as i32;
    let by = (f64::from(client_y) * f64::from(rect.back_h) / ch).round() as i32;
    Some(rect.to_logical(bx, by))
}

#[cfg(windows)]
fn ensure_menu_cursor_visible(window: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        ClipCursor, IDC_ARROW, IDC_HAND, LoadCursorW, SetCursor, ShowCursor,
    };
    if WHEEL_CURSOR_ACTIVE.swap(false, Ordering::AcqRel) {
        WHEEL_CURSOR_WANTED.store(false, Ordering::Release);
        clear_wheel_cursor_stick();
        if WHEEL_CURSOR_RESTORE_CAPTURE.swap(false, Ordering::AcqRel) {
            WAS_CAPTURED_BEFORE_MENU.store(true, Ordering::Release);
        }
        unsafe { ClipCursor(std::ptr::null()) };
    }
    if CAPTURED.load(Ordering::Acquire) {
        WAS_CAPTURED_BEFORE_MENU.store(true, Ordering::Release);
        set_capture(window, false);
    }
    unsafe {
        while ShowCursor(1) < 0 {}
        let cursor_id = if crate::settings::cursor_is_hand() || super::mod_bridge::cursor_is_hand()
        {
            IDC_HAND
        } else {
            IDC_ARROW
        };
        let hcur = LoadCursorW(std::ptr::null_mut(), cursor_id);
        if !hcur.is_null() {
            SetCursor(hcur);
        }
    }
}

#[cfg(windows)]
fn release_focus_if_owner(window: windows_sys::Win32::Foundation::HWND) {
    use crate::mapmouse;
    let owns = FOCUS_TRACKER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .owns_focus_loss(window as usize);
    if owns {
        let _ = MAP_RELEASED.swap(false, Ordering::Relaxed);
        WHEEL_CURSOR_WANTED.store(false, Ordering::Release);
        exit_wheel_cursor(window, false);
        mapmouse::on_focus_lost();
        set_capture(window, false);
    }
}

#[cfg(windows)]
fn recenter_if_captured_owner(window: windows_sys::Win32::Foundation::HWND) {
    let is_owner = CAPTURED.load(Ordering::Acquire)
        && FOCUS_TRACKER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .captured_window
            == window as usize;
    if is_owner {
        lock_cursor_at_center(window);
    }
}

#[cfg(windows)]
pub fn handle_window_message(
    window: windows_sys::Win32::Foundation::HWND,
    message: u32,
    w_param: usize,
    l_param: isize,
) -> bool {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::Graphics::Gdi::ScreenToClient;
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTHEADER, RID_INPUT, RIM_TYPEMOUSE,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging as win_ui;

    LAST_HWND.store(window as usize, Ordering::Release);

    if message == WM_PEGASUS_SYNC_CURSOR {
        if w_param != 0 {
            ensure_menu_cursor_visible(window);
        } else if !crate::settings::is_open()
            && !super::mod_bridge::is_input_captured()
            && WAS_CAPTURED_BEFORE_MENU.swap(false, Ordering::AcqRel)
            && mnk_enabled()
            && !crate::mapmouse::is_map_active()
        {
            set_capture(window, true);
        }
        return true;
    }

    if message == WM_PEGASUS_SYNC_WHEEL_CURSOR {
        if w_param != 0 {
            enter_wheel_cursor(window);
        } else {
            exit_wheel_cursor(window, true);
        }
        return true;
    }

    // Interactive F1 Settings Menu intercepts all mouse events (even in Gamepad mode).
    if crate::settings::is_open() {
        let capturing = REBIND_CAPTURING.load(Ordering::Acquire);
        let listening = capturing && REBIND_LISTENING.load(Ordering::Acquire);
        let low_x = (l_param as u32 & 0xFFFF) as i16 as i32;
        let high_y = ((l_param as u32 >> 16) & 0xFFFF) as i16 as i32;
        match message {
            win_ui::WM_KILLFOCUS => {
                set_capture(window, false);
                return false;
            }
            win_ui::WM_SETCURSOR => {
                if (l_param as u32 & 0xFFFF) == 1
                /* HTCLIENT */
                {
                    ensure_menu_cursor_visible(window);
                    return true;
                }
                return false;
            }
            win_ui::WM_MOUSEMOVE => {
                ensure_menu_cursor_visible(window);
                if !capturing && let Some((lx, ly)) = client_to_modal_logical(window, low_x, high_y)
                {
                    crate::settings::on_mouse_move(lx, ly);
                }
                return true;
            }
            win_ui::WM_LBUTTONDOWN => {
                ensure_menu_cursor_visible(window);
                if listening {
                    REBIND_MOUSE_VK.store(0x01, Ordering::Release);
                    return true;
                }
                if !capturing && let Some((lx, ly)) = client_to_modal_logical(window, low_x, high_y)
                {
                    crate::settings::on_mouse_down(lx, ly);
                }
                return true;
            }
            win_ui::WM_LBUTTONUP => {
                crate::settings::on_mouse_up();
                return true;
            }
            win_ui::WM_RBUTTONDOWN => {
                if listening {
                    REBIND_MOUSE_VK.store(0x02, Ordering::Release);
                    return true;
                }
                if !capturing {
                    crate::settings::on_right_click();
                }
                return true;
            }
            win_ui::WM_MBUTTONDOWN => {
                if listening {
                    REBIND_MOUSE_VK.store(0x04, Ordering::Release);
                }
                return true;
            }
            win_ui::WM_XBUTTONDOWN => {
                if listening {
                    let hi = (w_param >> 16) as u16;
                    if hi == 1 {
                        REBIND_MOUSE_VK.store(0x05, Ordering::Release);
                    } else if hi == 2 {
                        REBIND_MOUSE_VK.store(0x06, Ordering::Release);
                    }
                }
                return true;
            }
            win_ui::WM_RBUTTONUP
            | win_ui::WM_MBUTTONUP
            | win_ui::WM_XBUTTONUP
            | win_ui::WM_INPUT => {
                return true;
            }
            win_ui::WM_MOUSEWHEEL => {
                if !capturing {
                    let mut pt = POINT {
                        x: low_x,
                        y: high_y,
                    };
                    unsafe { ScreenToClient(window, &mut pt) };
                    let delta = ((w_param >> 16) as u16) as i16;
                    let (lx, ly) = client_to_modal_logical(window, pt.x, pt.y).unwrap_or((0, 0));
                    crate::settings::on_mouse_wheel(lx, ly, delta);
                }
                return true;
            }
            _ => {}
        }
    } else if super::mod_bridge::is_input_captured() {
        let low_x = (l_param as u32 & 0xFFFF) as i16 as i32;
        let high_y = ((l_param as u32 >> 16) & 0xFFFF) as i16 as i32;
        let client_dims = || -> (u32, u32) {
            let mut rc = windows_sys::Win32::Foundation::RECT::default();
            if unsafe { win_ui::GetClientRect(window, &mut rc) } != 0 {
                (
                    (rc.right - rc.left).max(1) as u32,
                    (rc.bottom - rc.top).max(1) as u32,
                )
            } else {
                (1, 1)
            }
        };
        match message {
            win_ui::WM_KILLFOCUS => {
                set_capture(window, false);
                return false;
            }
            win_ui::WM_SETCURSOR => {
                if (l_param as u32 & 0xFFFF) == 1 {
                    ensure_menu_cursor_visible(window);
                    return true;
                }
                return false;
            }
            win_ui::WM_MOUSEMOVE => {
                ensure_menu_cursor_visible(window);
                let (cw, ch) = client_dims();
                super::mod_bridge::on_mouse_move(low_x, high_y, cw, ch);
                return true;
            }
            win_ui::WM_LBUTTONDOWN => {
                ensure_menu_cursor_visible(window);
                let (cw, ch) = client_dims();
                super::mod_bridge::on_mouse_move(low_x, high_y, cw, ch);
                super::mod_bridge::on_mouse_button(1, true);
                return true;
            }
            win_ui::WM_LBUTTONUP => {
                super::mod_bridge::on_mouse_button(1, false);
                return true;
            }
            win_ui::WM_RBUTTONDOWN => {
                super::mod_bridge::on_mouse_button(2, true);
                return true;
            }
            win_ui::WM_RBUTTONUP => {
                super::mod_bridge::on_mouse_button(2, false);
                return true;
            }
            win_ui::WM_MBUTTONDOWN => {
                super::mod_bridge::on_mouse_button(4, true);
                return true;
            }
            win_ui::WM_MBUTTONUP => {
                super::mod_bridge::on_mouse_button(4, false);
                return true;
            }
            win_ui::WM_MOUSEWHEEL => {
                let mut pt = POINT {
                    x: low_x,
                    y: high_y,
                };
                unsafe { ScreenToClient(window, &mut pt) };
                let (cw, ch) = client_dims();
                super::mod_bridge::on_mouse_move(pt.x, pt.y, cw, ch);
                let delta = ((w_param >> 16) as u16) as i16;
                super::mod_bridge::on_mouse_wheel(delta);
                return true;
            }
            win_ui::WM_INPUT | win_ui::WM_XBUTTONDOWN | win_ui::WM_XBUTTONUP => {
                return true;
            }
            _ => {}
        }
    }

    if controls_mode() == ControlsMode::Pad {
        if mouse_captured() {
            set_capture(window, false);
        }
        let is_fg = unsafe { win_ui::GetForegroundWindow() == window };
        if hide_cursor_in_pad_mode(message, l_param, is_fg) {
            unsafe { win_ui::SetCursor(std::ptr::null_mut()) };
            return true;
        }
        return false;
    }
    let _ = register_raw_input_for_window(window, false);

    // Fast path for high-rate captured `WM_INPUT` packets: skip `mapmouse::is_map_active()`
    // when the 8 ms poll recently confirmed the map is closed.
    let hint_fresh = {
        let last = LAST_MAP_POLL_US.load(Ordering::Acquire);
        last != 0 && super::now().saturating_sub(last) <= MAP_HINT_MAX_AGE_US
    };
    let on_map = if message == win_ui::WM_INPUT
        && CAPTURED.load(Ordering::Relaxed)
        && !MAP_RELEASED.load(Ordering::Relaxed)
        && hint_fresh
        && !MAP_OPEN_HINT.load(Ordering::Relaxed)
    {
        false
    } else {
        crate::mapmouse::is_map_active()
    };
    if on_map {
        if WHEEL_CURSOR_ACTIVE.load(Ordering::Acquire) {
            let restore = WHEEL_CURSOR_RESTORE_CAPTURE.swap(false, Ordering::AcqRel);
            WHEEL_CURSOR_WANTED.store(false, Ordering::Release);
            exit_wheel_cursor(window, false);
            if restore {
                MAP_RELEASED.store(true, Ordering::Relaxed);
            }
        }
        let dispatch = classify_map_message(crate::mapmouse::wheel_pulses_only(), message);
        if dispatch.releases_capture() && mouse_captured() {
            set_capture(window, false);
            MAP_RELEASED.store(true, Ordering::Relaxed);
        }
        if dispatch.forwards_to_map() {
            crate::mapmouse::on_message(window, message, w_param, l_param);
            return false;
        }
    } else if MAP_RELEASED.load(Ordering::Relaxed)
        && matches!(message, win_ui::WM_MOUSEMOVE | win_ui::WM_INPUT)
        && !crate::settings::is_open()
        && !WHEEL_CURSOR_ACTIVE.load(Ordering::Acquire)
    {
        MAP_RELEASED.swap(false, Ordering::Relaxed);
        set_capture(window, true);
    }

    // Visible centered radial mouse cursor while `Tab` weapon/item wheel (`HUD_QUICK_SELECT`) is open:
    // tracks pointer offset from window center -> right stick, clips inside window, passes clicks/scroll.
    if WHEEL_CURSOR_ACTIVE.load(Ordering::Acquire) {
        let low_x = (l_param as u32 & 0xFFFF) as i16 as i32;
        let high_y = ((l_param as u32 >> 16) & 0xFFFF) as i16 as i32;
        match message {
            win_ui::WM_SETCURSOR => {
                if (l_param as u32 & 0xFFFF) == win_ui::HTCLIENT {
                    show_wheel_arrow_cursor();
                    return true;
                }
                return false;
            }
            win_ui::WM_MOUSEMOVE => {
                show_wheel_arrow_cursor();
                let mut rc = windows_sys::Win32::Foundation::RECT::default();
                if unsafe { win_ui::GetClientRect(window, &mut rc) } != 0 {
                    let (rx, ry) = compute_wheel_cursor_stick(
                        low_x,
                        high_y,
                        rc.right - rc.left,
                        rc.bottom - rc.top,
                    );
                    WHEEL_STICK_X_BITS.store(rx.to_bits(), Ordering::Relaxed);
                    WHEEL_STICK_Y_BITS.store(ry.to_bits(), Ordering::Relaxed);
                }
                return true;
            }
            win_ui::WM_SIZE | win_ui::WM_MOVE => {
                clip_cursor_to_client_rect(window, false);
                return false;
            }
            win_ui::WM_KILLFOCUS => {
                release_focus_if_owner(window);
                return false;
            }
            win_ui::WM_ACTIVATE => {
                if (w_param & 0xFFFF) == 0 {
                    release_focus_if_owner(window);
                } else {
                    clip_cursor_to_client_rect(window, false);
                }
                return false;
            }
            win_ui::WM_LBUTTONDOWN => {
                MOUSE_BUTTONS.fetch_or(MB_LEFT, Ordering::Relaxed);
                return true;
            }
            win_ui::WM_LBUTTONUP => {
                MOUSE_BUTTONS.fetch_and(!MB_LEFT, Ordering::Relaxed);
                return true;
            }
            win_ui::WM_RBUTTONDOWN => {
                MOUSE_BUTTONS.fetch_or(MB_RIGHT, Ordering::Relaxed);
                return true;
            }
            win_ui::WM_RBUTTONUP => {
                MOUSE_BUTTONS.fetch_and(!MB_RIGHT, Ordering::Relaxed);
                return true;
            }
            win_ui::WM_MBUTTONDOWN => {
                MOUSE_BUTTONS.fetch_or(MB_MIDDLE, Ordering::Relaxed);
                return true;
            }
            win_ui::WM_MBUTTONUP => {
                MOUSE_BUTTONS.fetch_and(!MB_MIDDLE, Ordering::Relaxed);
                return true;
            }
            win_ui::WM_XBUTTONDOWN => {
                let hi = (w_param >> 16) as u16;
                if hi == 1 {
                    MOUSE_BUTTONS.fetch_or(MB_X1, Ordering::Relaxed);
                } else if hi == 2 {
                    MOUSE_BUTTONS.fetch_or(MB_X2, Ordering::Relaxed);
                }
                return true;
            }
            win_ui::WM_XBUTTONUP => {
                let hi = (w_param >> 16) as u16;
                if hi == 1 {
                    MOUSE_BUTTONS.fetch_and(!MB_X1, Ordering::Relaxed);
                } else if hi == 2 {
                    MOUSE_BUTTONS.fetch_and(!MB_X2, Ordering::Relaxed);
                }
                return true;
            }
            win_ui::WM_MOUSEWHEEL => {
                // Always accumulate wheel ticks here because `raw_mouse` drops packets while `!captured`.
                let delta = ((w_param >> 16) as u16) as i16;
                let signed = if WHEEL_INVERT.load(Ordering::Relaxed) {
                    -i64::from(delta)
                } else {
                    i64::from(delta)
                };
                WHEEL_ACCUM.fetch_add(signed, Ordering::Relaxed);
                return true;
            }
            win_ui::WM_INPUT => {
                return true;
            }
            _ => {}
        }
    }

    match message {
        win_ui::WM_SIZE | win_ui::WM_MOVE => {
            recenter_if_captured_owner(window);
            false
        }
        win_ui::WM_KILLFOCUS => {
            release_focus_if_owner(window);
            false
        }
        win_ui::WM_ACTIVATE => {
            if (w_param & 0xFFFF) == 0 {
                release_focus_if_owner(window);
            } else {
                super::raw_mouse::set_target_hwnd(window as usize);
                recenter_if_captured_owner(window);
            }
            false
        }
        win_ui::WM_LBUTTONDOWN => {
            if !mouse_captured() && super::maps_keys() {
                set_capture(window, true);
                return true;
            }
            MOUSE_BUTTONS.fetch_or(MB_LEFT, Ordering::Relaxed);
            false
        }
        win_ui::WM_LBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_LEFT, Ordering::Relaxed);
            false
        }
        win_ui::WM_RBUTTONDOWN => {
            MOUSE_BUTTONS.fetch_or(MB_RIGHT, Ordering::Relaxed);
            false
        }
        win_ui::WM_RBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_RIGHT, Ordering::Relaxed);
            false
        }
        win_ui::WM_MBUTTONDOWN => {
            MOUSE_BUTTONS.fetch_or(MB_MIDDLE, Ordering::Relaxed);
            false
        }
        win_ui::WM_MBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_MIDDLE, Ordering::Relaxed);
            false
        }
        win_ui::WM_XBUTTONDOWN => {
            let hi = (w_param >> 16) as u16;
            if hi == 1 {
                MOUSE_BUTTONS.fetch_or(MB_X1, Ordering::Relaxed);
            } else if hi == 2 {
                MOUSE_BUTTONS.fetch_or(MB_X2, Ordering::Relaxed);
            }
            false
        }
        win_ui::WM_XBUTTONUP => {
            let hi = (w_param >> 16) as u16;
            if hi == 1 {
                MOUSE_BUTTONS.fetch_and(!MB_X1, Ordering::Relaxed);
            } else if hi == 2 {
                MOUSE_BUTTONS.fetch_and(!MB_X2, Ordering::Relaxed);
            }
            false
        }
        win_ui::WM_MOUSEWHEEL => {
            if mouse_captured() && !super::raw_mouse::is_active() {
                let delta = ((w_param >> 16) as u16) as i16;
                let signed = if WHEEL_INVERT.load(Ordering::Relaxed) {
                    -i64::from(delta)
                } else {
                    i64::from(delta)
                };
                WHEEL_ACCUM.fetch_add(signed, Ordering::Relaxed);
            }
            false
        }
        win_ui::WM_KEYDOWN => {
            let is_repeat = (l_param & (1 << 30)) != 0;
            if w_param == usize::from(super::SETTINGS_HOTKEY_VK)
                && (CAPTURED.load(Ordering::Acquire) || WHEEL_CURSOR_ACTIVE.load(Ordering::Acquire))
            {
                if WHEEL_CURSOR_RESTORE_CAPTURE.swap(false, Ordering::AcqRel)
                    || CAPTURED.load(Ordering::Acquire)
                {
                    WAS_CAPTURED_BEFORE_MENU.store(true, Ordering::Release);
                }
                WHEEL_CURSOR_WANTED.store(false, Ordering::Release);
                exit_wheel_cursor(window, false);
                set_capture(window, false);
            } else if !is_repeat && !crate::settings::is_open() {
                if w_param == FORCE_ON_FOOT_VK {
                    let next = !FORCE_ON_FOOT_MODE.fetch_xor(true, Ordering::SeqCst);
                    tracing::info!(active = next, "mouse: force on-foot mode toggled (F9)");
                    return true;
                } else if w_param == 0x75
                /* VK_F6 */
                {
                    let next = !mouse_captured();
                    set_capture(window, next);
                    return true;
                } else if w_param == 0x77 /* VK_F8 */ && crate::vehicle::auto_center_hook_active() {
                    let next = crate::vehicle::cycle_auto_center();
                    let _ = set_vehicle_auto_center_mode(next);
                    return true;
                } else if mouse_captured() {
                    if w_param == 0xDB
                    /* '[' */
                    {
                        let next = adjust_sensitivity(1.0 / 1.15);
                        tracing::info!(sensitivity = next, "mouse sensitivity decreased");
                        return true;
                    } else if w_param == 0xDD
                    /* ']' */
                    {
                        let next = adjust_sensitivity(1.15);
                        tracing::info!(sensitivity = next, "mouse sensitivity increased");
                        return true;
                    }
                }
            }
            false
        }
        win_ui::WM_INPUT => {
            if !mouse_captured() || super::raw_mouse::is_active() {
                return false;
            }
            let mut raw = std::mem::MaybeUninit::<RAWINPUT>::zeroed();
            let mut size = size_of::<RAWINPUT>() as u32;
            let bytes_read = unsafe {
                GetRawInputData(
                    l_param as HRAWINPUT,
                    RID_INPUT,
                    raw.as_mut_ptr().cast(),
                    &mut size,
                    size_of::<RAWINPUTHEADER>() as u32,
                )
            };
            if bytes_read != u32::MAX {
                let raw = unsafe { raw.assume_init() };
                if raw.header.dwType == RIM_TYPEMOUSE as u32 {
                    let m = unsafe { raw.data.mouse };
                    if (m.usFlags & 1) == 0 {
                        ingest_raw_mouse_delta(i64::from(m.lLastX), i64::from(m.lLastY), 0);
                    }
                }
            }
            false
        }
        _ => false,
    }
}

struct LookFilter {
    vx: f32,
    vy: f32,
    last_sample: Option<Instant>,
    last_motion: Option<Instant>,
}

static LOOK_FILTER: Mutex<LookFilter> = Mutex::new(LookFilter {
    vx: 0.0,
    vy: 0.0,
    last_sample: None,
    last_motion: None,
});

/// Converts raw mouse counts into a responsive right-stick vector using a
/// velocity-filtered radial deadzone-clear curve (`0.24 + 0.76 * len.min(1.0)`).
fn smooth_mouse_stick(dx: f32, dy: f32, sens: f32, invert_y: bool) -> (f32, f32) {
    let now = Instant::now();
    let (vx, vy) = {
        let mut f = LOOK_FILTER.lock().unwrap_or_else(|e| e.into_inner());
        let dt = f
            .last_sample
            .replace(now)
            .map(|t| now.duration_since(t).as_secs_f32())
            .unwrap_or(0.004)
            .clamp(0.001, 0.05);
        if dx != 0.0 || dy != 0.0 {
            f.last_motion = Some(now);
        }
        if f.last_motion
            .is_none_or(|t| now.duration_since(t).as_millis() >= 40)
        {
            f.vx = 0.0;
            f.vy = 0.0;
            return (0.0_f32, 0.0_f32);
        }
        let weight = 1.0 - (-dt / 0.008).exp();
        let scale = sens * 0.00145 / dt;
        let vertical_dir: f32 = if invert_y { 1.0 } else { -1.0 };
        let target_x = dx * scale;
        let target_y = dy * vertical_dir * scale;
        f.vx += weight * (target_x - f.vx);
        f.vy += weight * (target_y - f.vy);
        (f.vx, f.vy)
    };

    let length = vx.hypot(vy);
    if length <= 0.001 {
        return (0.0_f32, 0.0_f32);
    }
    let gain = (0.24 + 0.76 * length.min(1.0)) / length;
    ((vx * gain).clamp(-1.0, 1.0), (vy * gain).clamp(-1.0, 1.0))
}

fn bound_vk_held(keys: &[KeyState], mb: u32, vk: u8) -> bool {
    match vk {
        0x01 => mb & MB_LEFT != 0,
        0x02 => mb & MB_RIGHT != 0,
        0x04 => mb & MB_MIDDLE != 0,
        0x05 => mb & MB_X1 != 0,
        0x06 => mb & MB_X2 != 0,
        _ => key_held(keys, vk),
    }
}

fn any_bound_vk_held(keys: &[KeyState], mb: u32, vks: &[u8]) -> bool {
    vks.iter().any(|&vk| bound_vk_held(keys, mb, vk))
}

fn is_mouse_vk(vk: u8) -> bool {
    matches!(vk, 0x01 | 0x02 | 0x04 | 0x05 | 0x06)
}

/// `F9` temporarily overrides `keyboard_driving` back to on-foot bindings.
static FORCE_ON_FOOT_MODE: AtomicBool = AtomicBool::new(false);

fn normalize_unit_circle(x: f32, y: f32) -> (f32, f32) {
    let len = x.hypot(y);
    if len > 1.0 {
        (x / len, y / len)
    } else {
        (x, y)
    }
}

/// Keys remapped by RDR2-style unarmed `RMB` (`LT`) lock-on context prompts.
fn is_lock_on_context_key(vk: u8) -> bool {
    matches!(vk, b'E' | b'F' | b'R' | b'Q' | b'G' | b'H')
}

/// Applies RDR2 PC-style unarmed `RMB` (`LT`) lock-on context prompt bindings:
/// - `E` -> `X` (Positive Interact / Greet / Context 1 — eliminates awkward `Space`)
/// - `F` -> `B` (Negative Interact / Threaten / Antagonize / Melee)
/// - `R` -> `Y` (Rob / Grapple / Interact 3 / Feed)
/// - `Q` -> `A` (Extra Lock-On Prompt / Defuse — eliminates awkward `Shift`)
/// - `G` -> `RB` (Additional Context Option 5, e.g. Drink)
/// - `H` -> `RIGHT` (Additional Context Option 6 / Partner)
fn apply_lock_on_overrides(held_keys: &[KeyState], pad_buttons: &mut u32) {
    if key_held(held_keys, b'E') {
        *pad_buttons |= X;
    }
    if key_held(held_keys, b'F') {
        *pad_buttons |= B;
    }
    if key_held(held_keys, b'R') {
        *pad_buttons |= Y;
    }
    if key_held(held_keys, b'Q') {
        *pad_buttons |= A;
    }
    if key_held(held_keys, b'G') {
        *pad_buttons |= RIGHT_SHOULDER;
    }
    if key_held(held_keys, b'H') {
        *pad_buttons |= RIGHT;
    }
}

/// Applies RDR2 PC-style `Tab` Radial Weapon & Item Wheel (`HUD_QUICK_SELECT`) controls:
/// - Keeps `Tab` / `weapon_wheel` (`LB`) held so the wheel stays open
/// - `R` -> `RB` (Switch wheel category: `WEAPONS` <-> `ITEMS`)
/// - `Q` / Mouse Scroll Up -> `D-Pad Left` (Previous item / ammo in wedge)
/// - `E` / Mouse Scroll Down -> `D-Pad Right` (Next item / ammo in wedge)
/// - `LMB` / `F` / `Space` -> `A` (Equip / Toggle Mask, Hat, Attachment, or Use Item — never `Shift`)
/// - `X` -> `X` (Quick Health / Painkillers), `G` -> `Y` (Quick Adrenaline / Boost)
/// - Suppresses `LT` / `RT` triggers so clicking `LMB` inside the wheel never fires a weapon
/// - Drives Right Stick `(rx, ry)` from the visible centered radial cursor when active
#[allow(clippy::too_many_arguments)]
fn apply_wheel_overrides(
    bindings: &Bindings,
    held_keys: &[KeyState],
    mouse_bits: u32,
    wheel_delta: i64,
    cursor_stick: Option<(f32, f32)>,
    pad_buttons: &mut u32,
    lt: &mut f32,
    rt: &mut f32,
    rx: &mut f32,
    ry: &mut f32,
) {
    let mut wheel_btns = 0u32;
    // Keep weapon_wheel (LB) held while the user holds Tab / Mouse4.
    let lb_held = bindings
        .buttons
        .iter()
        .any(|&(vk, bit)| bit == LEFT_SHOULDER && bound_vk_held(held_keys, mouse_bits, vk))
        || ((mouse_bits & MB_X1) != 0 && !bindings.drag_left_vks.contains(&0x05));
    if lb_held {
        wheel_btns |= LEFT_SHOULDER;
    }
    if key_held(held_keys, b'R') {
        wheel_btns |= RIGHT_SHOULDER;
    }
    if key_held(held_keys, b'Q') || wheel_delta > 0 {
        wheel_btns |= LEFT;
    }
    if key_held(held_keys, b'E') || wheel_delta < 0 {
        wheel_btns |= RIGHT;
    }
    if (mouse_bits & MB_LEFT) != 0 || key_held(held_keys, b'F') || key_held(held_keys, 0x20) {
        wheel_btns |= A;
    }
    if key_held(held_keys, b'X') {
        wheel_btns |= X;
    }
    if key_held(held_keys, b'G') {
        wheel_btns |= Y;
    }
    *pad_buttons = wheel_btns;
    *lt = 0.0;
    *rt = 0.0;
    if let Some((wx, wy)) = cursor_stick {
        *rx = wx;
        *ry = wy;
    }
}

/// Prevents `Esc` held while opening the Pause Menu from immediately sending `B`
/// on the very next poll and closing the menu before the player releases `Esc`.
#[derive(Debug, Default)]
struct MenuEdgeGuard {
    was_in_menu: bool,
    suppress_esc_b: bool,
}

impl MenuEdgeGuard {
    fn update(&mut self, in_menu: bool, esc_held: bool) -> bool {
        if in_menu && !self.was_in_menu {
            self.suppress_esc_b = esc_held;
        } else if !in_menu || !esc_held {
            self.suppress_esc_b = false;
        }
        self.was_in_menu = in_menu;
        self.suppress_esc_b
    }
}

static MENU_EDGE_GUARD: Mutex<MenuEdgeGuard> = Mutex::new(MenuEdgeGuard {
    was_in_menu: false,
    suppress_esc_b: false,
});

/// Evaluates native PC menu controls for Frontend, Pause, Shop, Dialogue, and World Map screens:
/// - `Enter` / `Space` -> `A` (Accept / Confirm / Set Destination — kills `Shift`)
/// - `Esc` (after release) / `Backspace` / `RMB` (non-map menus) -> `B` (Back / Cancel — kills `R`)
/// - `Q` / `E` -> `LB` / `RB` (Previous / Next Tab)
/// - `WASD` & Arrow keys -> Navigate (`D-Pad` in menus; `WASD` stick pan + Arrows `D-Pad` on World Map)
/// - `F` -> `X`, `R` -> `Y`, `Tab` -> `VIEW` (non-map menus), `Ctrl` -> `LS`, `C` -> `RS`
fn eval_menu_pad(
    bindings: &Bindings,
    held_keys: &[KeyState],
    mouse_bits: u32,
    map_open: bool,
    suppress_esc_b: bool,
) -> (u32, f32, f32) {
    let on = |vk: u8| -> f32 { if key_held(held_keys, vk) { 1.0 } else { 0.0 } };
    let mut buttons = 0u32;

    if key_held(held_keys, 0x0D) || key_held(held_keys, 0x20) {
        buttons |= A;
    }
    if (!suppress_esc_b && key_held(held_keys, 0x1B))
        || key_held(held_keys, 0x08)
        || (!map_open && (mouse_bits & MB_RIGHT) != 0)
    {
        buttons |= B;
    }
    if key_held(held_keys, b'Q') {
        buttons |= LEFT_SHOULDER;
    }
    if key_held(held_keys, b'E') {
        buttons |= RIGHT_SHOULDER;
    }
    if key_held(held_keys, b'F') {
        buttons |= X;
    }
    if key_held(held_keys, b'R') {
        buttons |= Y;
    }
    if !map_open && key_held(held_keys, 0x09) {
        buttons |= VIEW;
    }
    if key_held(held_keys, 0x11) {
        buttons |= LEFT_STICK;
    }
    if key_held(held_keys, b'C') {
        buttons |= RIGHT_STICK;
    }

    // Arrows always navigate via D-Pad.
    if key_held(held_keys, 0x26) {
        buttons |= UP;
    }
    if key_held(held_keys, 0x28) {
        buttons |= DOWN;
    }
    if key_held(held_keys, 0x25) {
        buttons |= LEFT;
    }
    if key_held(held_keys, 0x27) {
        buttons |= RIGHT;
    }

    let (lx, ly) = if map_open {
        // World map: WASD smoothly pans the map cursor via left stick while Arrows step sidebar filters.
        (
            on(bindings.move_right) - on(bindings.move_left),
            on(bindings.move_up) - on(bindings.move_down),
        )
    } else {
        // Pause / Shop / Frontend menus: WASD navigates via D-Pad cleanly without double-stepping.
        if key_held(held_keys, bindings.move_up) {
            buttons |= UP;
        }
        if key_held(held_keys, bindings.move_down) {
            buttons |= DOWN;
        }
        if key_held(held_keys, bindings.move_left) {
            buttons |= LEFT;
        }
        if key_held(held_keys, bindings.move_right) {
            buttons |= RIGHT;
        }
        (0.0, 0.0)
    };

    (buttons, lx, ly)
}

#[allow(clippy::too_many_arguments)]
fn eval_buttons_filtered(
    bindings: &Bindings,
    held_keys: &[KeyState],
    mouse_bits: u32,
    driving: bool,
    cinematic: bool,
    direct_active: bool,
    wheel_open: bool,
    lock_on: bool,
    pilot_filter: Option<&AircraftMap>,
) -> u32 {
    let in_vehicle = driving;
    let lean_key = |vk: u8| matches!(vk, 0x10 | 0x11 | 0xA0..=0xA3);
    let handbrake_active = driving && !cinematic && bindings.handbrake_vk != 0;
    let claimed_by_pilot = |vk: u8| pilot_filter.is_some_and(|air| air.is_claimed(vk));
    let tab_switches_vehicle_weapon = driving && !wheel_open;
    let mut buttons = bindings
        .buttons
        .iter()
        .filter(|&&(vk, _)| {
            !claimed_by_pilot(vk)
                && !(lock_on && is_lock_on_context_key(vk))
                && !(driving && lean_key(vk))
                && !(handbrake_active && vk == bindings.handbrake_vk)
                && !(tab_switches_vehicle_weapon && vk == 0x09)
                && !(in_vehicle
                    && (bindings.horn_vks.contains(&vk)
                        || bindings.radio_vks.contains(&vk)
                        || bindings.headlights_vks.contains(&vk)
                        || bindings.duck_vks.contains(&vk)
                        || bindings.camera_view_vks.contains(&vk)))
                && bound_vk_held(held_keys, mouse_bits, vk)
        })
        .fold(0u32, |all, &(_, bit)| all | bit);
    if in_vehicle {
        if any_bound_vk_held(held_keys, mouse_bits, &bindings.horn_vks) {
            buttons |= LEFT_STICK;
        }
        if any_bound_vk_held(held_keys, mouse_bits, &bindings.radio_vks) {
            buttons |= LEFT;
        }
        if any_bound_vk_held(held_keys, mouse_bits, &bindings.headlights_vks) {
            buttons |= RIGHT;
        }
        if any_bound_vk_held(held_keys, mouse_bits, &bindings.duck_vks) {
            buttons |= A;
        }
        if any_bound_vk_held(held_keys, mouse_bits, &bindings.camera_view_vks) {
            buttons |= B;
        }
        if tab_switches_vehicle_weapon && key_held(held_keys, 0x09) {
            buttons |= X;
        }
    }
    if handbrake_active && bound_vk_held(held_keys, mouse_bits, bindings.handbrake_vk) {
        buttons |= A;
    }

    if bindings
        .focus_vks
        .iter()
        .copied()
        .any(|vk| !claimed_by_pilot(vk) && bound_vk_held(held_keys, mouse_bits, vk))
    {
        buttons |= LEFT_STICK | RIGHT_STICK;
    }

    let mouse_claimed = |vk: u8| {
        claimed_by_pilot(vk)
            || bindings.buttons.iter().any(|&(k, _)| k == vk)
            || bindings.focus_vks.contains(&vk)
            || bindings.map_vks.contains(&vk)
            || (handbrake_active && bindings.handbrake_vk == vk)
            || (direct_active && bindings.right_stick_mouse_vk == vk)
            || bindings.left_trigger_vk == vk
            || bindings.right_trigger_vk == vk
            || (pilot_filter.is_none() && bindings.walk_vks.contains(&vk))
            || bindings.drag_left_vks.contains(&vk)
            || bindings.drag_right_vks.contains(&vk)
            || (in_vehicle
                && (bindings.horn_vks.contains(&vk)
                    || bindings.radio_vks.contains(&vk)
                    || bindings.headlights_vks.contains(&vk)
                    || bindings.duck_vks.contains(&vk)
                    || bindings.camera_view_vks.contains(&vk)))
    };
    if mouse_bits & MB_MIDDLE != 0 && !mouse_claimed(0x04) {
        buttons |= RIGHT_STICK;
    }
    if mouse_bits & MB_X1 != 0 && !mouse_claimed(0x05) {
        buttons |= LEFT_SHOULDER;
    }
    if mouse_bits & MB_X2 != 0 && !mouse_claimed(0x06) {
        buttons |= RIGHT_SHOULDER;
    }
    if lock_on {
        apply_lock_on_overrides(held_keys, &mut buttons);
    }
    buttons
}

#[cfg(test)]
fn eval_buttons(
    binds: &Bindings,
    held_keys: &[KeyState],
    mouse_bits: u32,
    driving: bool,
    cinematic: bool,
    direct_active: bool,
) -> u32 {
    eval_buttons_filtered(
        binds,
        held_keys,
        mouse_bits,
        driving,
        cinematic,
        direct_active,
        false,
        false,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_driving_overrides(
    bindings: &Bindings,
    held_keys: &[KeyState],
    mouse_bits: u32,
    radial_wheel_active: bool,
    cinematic: bool,
    pad_buttons: &mut u32,
    lt: &mut f32,
    rt: &mut f32,
    ly: &mut f32,
) {
    let on = |vk: u8| -> f32 { if key_held(held_keys, vk) { 1.0 } else { 0.0 } };
    let rt_key_claimed_by_duck = bindings.duck_vks.contains(&bindings.right_trigger_vk);
    let rt_fallback = if rt_key_claimed_by_duck {
        0.0
    } else {
        on(bindings.right_trigger_vk)
    };
    if cinematic {
        *lt = (*lt).max(on(bindings.move_down));
        *rt = (*rt).max(on(bindings.move_up));
    } else {
        *lt = on(bindings.left_trigger_vk).max(on(bindings.move_down));
        *rt = rt_fallback.max(on(bindings.move_up));
        if !radial_wheel_active && (mouse_bits & MB_LEFT) != 0 {
            *pad_buttons |= RIGHT_SHOULDER;
        }
    }
    *ly = on(0x10) - on(0x11);
}

/// One-tap `VIEW` (`0x2`) pulse to open GTA VI 1.0.2.1's World Map instantaneously,
/// and `B` (`0x20`) close-pulse when toggling the World Map closed via `map` (`M`).
const MAP_OPEN_TAP_US: u64 = 150_000;
const MAP_CLOSE_PULSE_US: u64 = 150_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum MapMacroAction {
    #[default]
    Ready,
    Opening {
        until_us: u64,
    },
    Closing {
        until_us: u64,
    },
}

#[derive(Debug, Default)]
struct MapMacro {
    was_held: bool,
    action: MapMacroAction,
}

impl MapMacro {
    fn reset(&mut self) {
        self.was_held = false;
        self.action = MapMacroAction::Ready;
    }

    fn poll(&mut self, key_down: bool, map_open: bool, now_us: u64) -> u32 {
        let rising = key_down && !self.was_held;
        self.was_held = key_down;

        match self.action {
            MapMacroAction::Opening { until_us } if now_us >= until_us || map_open => {
                self.action = MapMacroAction::Ready;
            }
            MapMacroAction::Closing { until_us } if now_us >= until_us || !map_open => {
                self.action = MapMacroAction::Ready;
            }
            _ => {}
        }

        if rising && self.action == MapMacroAction::Ready {
            self.action = if map_open {
                MapMacroAction::Closing {
                    until_us: now_us.saturating_add(MAP_CLOSE_PULSE_US),
                }
            } else {
                MapMacroAction::Opening {
                    until_us: now_us.saturating_add(MAP_OPEN_TAP_US),
                }
            };
        }

        match self.action {
            MapMacroAction::Ready => 0,
            MapMacroAction::Opening { .. } => VIEW,
            MapMacroAction::Closing { .. } => B,
        }
    }
}

static MAP_MACRO: Mutex<MapMacro> = Mutex::new(MapMacro {
    was_held: false,
    action: MapMacroAction::Ready,
});

/// Radial deadzone clearance and displacement parameters for mouse-dragged analog sticks.
const PUZZLE_DEADZONE: f32 = 0.24;
const PUZZLE_REST_RADIUS: f32 = 0.02;
const PUZZLE_DEFAULT_COUNTS: f32 = 400.0;

static PUZZLE_DRAG_COUNTS_BITS: AtomicU32 = AtomicU32::new(0);
static PILOT_MOUSE_ENABLED: AtomicBool = AtomicBool::new(false);

fn puzzle_drag_counts() -> f32 {
    let raw_bits = PUZZLE_DRAG_COUNTS_BITS.load(Ordering::Relaxed);
    if raw_bits == 0 {
        PUZZLE_DEFAULT_COUNTS
    } else {
        f32::from_bits(raw_bits)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DragCursor {
    x: f32,
    y: f32,
}

impl DragCursor {
    fn integrate(self, dx: f32, dy: f32, counts_per_unit: f32, invert_y: bool) -> Self {
        let dy_signed = if invert_y { dy } else { -dy };
        let (x, y) = normalize_unit_circle(
            self.x + dx / counts_per_unit,
            self.y + dy_signed / counts_per_unit,
        );
        Self { x, y }
    }

    fn to_stick_axes(self) -> (f32, f32) {
        let radius = self.x.hypot(self.y);
        if radius < PUZZLE_REST_RADIUS {
            return (0.0_f32, 0.0_f32);
        }
        let scaled = PUZZLE_DEADZONE + (1.0 - PUZZLE_DEADZONE) * radius.min(1.0);
        let factor = scaled / radius;
        (self.x * factor, self.y * factor)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DragSlot(Option<DragCursor>);

impl DragSlot {
    fn reset_slot(&mut self) {
        self.0 = None;
    }

    fn advance(
        &mut self,
        active: bool,
        dx: f32,
        dy: f32,
        counts_per_unit: f32,
        invert_y: bool,
    ) -> Option<(f32, f32)> {
        if !active {
            self.reset_slot();
            return None;
        }
        let next = self
            .0
            .unwrap_or_default()
            .integrate(dx, dy, counts_per_unit, invert_y);
        self.0 = Some(next);
        Some(next.to_stick_axes())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct StickDragController {
    left_cursor: DragSlot,
    right_cursor: DragSlot,
}

impl StickDragController {
    fn update_pair(
        &mut self,
        left_active: bool,
        right_active: bool,
        dx: f32,
        dy: f32,
        counts_per_unit: f32,
        invert_y: bool,
    ) -> (Option<(f32, f32)>, Option<(f32, f32)>) {
        let left = self
            .left_cursor
            .advance(left_active, dx, dy, counts_per_unit, invert_y);
        let right = self
            .right_cursor
            .advance(right_active, dx, dy, counts_per_unit, invert_y);
        (left, right)
    }
}

static STICK_DRAG: Mutex<StickDragController> = Mutex::new(StickDragController {
    left_cursor: DragSlot(None),
    right_cursor: DragSlot(None),
});

/// Mutable pad channels written by [`apply_pilot_controls`].
struct PilotChannels {
    buttons: u32,
    lt: f32,
    rt: f32,
    lx: f32,
    ly: f32,
}

fn eval_pilot_buttons(
    binds: &Bindings,
    held_keys: &[KeyState],
    mouse_bits: u32,
    direct_active: bool,
) -> u32 {
    eval_buttons_filtered(
        binds,
        held_keys,
        mouse_bits,
        false,
        false,
        direct_active,
        false,
        false,
        Some(&binds.aircraft),
    )
}

/// Applies pilot-seat aircraft mappings (left stick roll/pitch, triggers throttle,
/// X/B rudder yaw, RB weapons, L3 landing gear) while leaving unclaimed move keys
/// and mouse triggers active.
fn apply_pilot_controls(
    bindings: &Bindings,
    held_keys: &[KeyState],
    mouse_bits: u32,
    ch: &mut PilotChannels,
) {
    let air = &bindings.aircraft;
    let action_axis = |act: FlightAction| -> f32 {
        if any_bound_vk_held(held_keys, mouse_bits, air.keys_for(act)) {
            1.0
        } else {
            0.0
        }
    };
    let unclaimed_move = |vk: u8| -> f32 {
        if vk != 0 && !air.is_claimed(vk) && bound_vk_held(held_keys, mouse_bits, vk) {
            1.0
        } else {
            0.0
        }
    };

    let roll_delta = action_axis(FlightAction::RollRight) - action_axis(FlightAction::RollLeft)
        + unclaimed_move(bindings.move_right)
        - unclaimed_move(bindings.move_left);
    let pitch_delta = action_axis(FlightAction::PitchDown) - action_axis(FlightAction::PitchUp)
        + unclaimed_move(bindings.move_up)
        - unclaimed_move(bindings.move_down);
    ch.lx = roll_delta.clamp(-1.0, 1.0);
    ch.ly = pitch_delta.clamp(-1.0, 1.0);
    ch.rt = ch.rt.max(action_axis(FlightAction::ThrottleUp));
    ch.lt = ch.lt.max(action_axis(FlightAction::ThrottleDown));

    for (act, bit) in [
        (FlightAction::YawLeft, X),
        (FlightAction::YawRight, B),
        (FlightAction::Fire, RIGHT_SHOULDER),
        (FlightAction::LandingGear, LEFT_STICK),
    ] {
        if any_bound_vk_held(held_keys, mouse_bits, air.keys_for(act)) {
            ch.buttons |= bit;
        }
    }
}

fn select_dominant_axis(keyboard_val: f32, mouse_val: f32) -> f32 {
    if mouse_val.abs() > keyboard_val.abs() {
        mouse_val
    } else {
        keyboard_val
    }
}

/// Builds a `PadState` from PC Mouse & Keyboard when KB+M is active.
pub(super) fn mnk_pad(keys: &[KeyState]) -> PadState {
    let cfg = load_config();
    let on = |vk: u8| -> f32 { if key_held(keys, vk) { 1.0 } else { 0.0 } };

    let direct_active = crate::mousehook::active();
    let captured = CAPTURED.load(Ordering::Relaxed);
    let map_open = crate::mapmouse::map_is_open();
    MAP_OPEN_HINT.store(crate::mapmouse::is_map_active(), Ordering::Relaxed);
    LAST_MAP_POLL_US.store(super::now(), Ordering::Release);
    let ui_state = crate::mousehook::refresh_ui_state();
    let wheel_open = ui_state.radial_wheel;
    let menu_active = ui_state.menu_active;
    let in_menu = menu_active || map_open;

    // Synchronize the visible centered radial mouse cursor with `Tab` wheel state.
    let wheel_cursor_allowed = wheel_open
        && !in_menu
        && !crate::settings::is_open()
        && !super::mod_bridge::is_input_captured()
        && mnk_enabled();
    let wheel_cursor_active = WHEEL_CURSOR_ACTIVE.load(Ordering::Acquire);
    if wheel_cursor_allowed && (captured || wheel_cursor_active) {
        if !WHEEL_CURSOR_WANTED.swap(true, Ordering::AcqRel) {
            notify_wheel_cursor_state(true);
        }
    } else if WHEEL_CURSOR_WANTED.swap(false, Ordering::AcqRel) || wheel_cursor_active {
        clear_wheel_cursor_stick();
        notify_wheel_cursor_state(false);
    }

    let mb = if captured || wheel_cursor_active {
        MOUSE_BUTTONS.load(Ordering::Relaxed)
    } else {
        0
    };

    let suppress_esc_b = MENU_EDGE_GUARD
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .update(in_menu, key_held(keys, 0x1B));

    // Dedicated rebindable World Map toggle (`map`, default `M`): one-tap View to open
    // immediately and one-tap B to close when open.
    let map_key_down = any_bound_vk_held(keys, mb, &cfg.map_vks);
    let map_macro_bits = MAP_MACRO.lock().unwrap_or_else(|e| e.into_inner()).poll(
        map_key_down,
        map_open,
        super::now(),
    );

    // Context A: Frontend, Pause, Shop, Dialogue, or World Map -> Native PC Menu controls.
    if in_menu {
        publish_prompt_context(PromptContext::Menu);
        ARMED_AIMING.store(false, Ordering::Relaxed);
        RIGHT_STICK_MOUSE_ACTIVE.store(false, Ordering::Relaxed);
        let _ = RAW_DX.swap(0, Ordering::Relaxed);
        let _ = RAW_DY.swap(0, Ordering::Relaxed);
        let _ = WHEEL_ACCUM.swap(0, Ordering::Relaxed);

        let (mut pad_buttons, lx_val, ly_val) =
            eval_menu_pad(&cfg, keys, mb, map_open, suppress_esc_b);
        pad_buttons |= map_macro_bits;
        let mut lt_val = 0.0_f32;
        let mut rt_val = 0.0_f32;
        if map_open {
            let map = crate::mapmouse::pad();
            for (pressed, bit) in [
                (map.a, A),
                (map.b, B),
                (map.x, X),
                (map.left_shoulder, LEFT_SHOULDER),
                (map.right_shoulder, RIGHT_SHOULDER),
            ] {
                if pressed {
                    pad_buttons |= bit;
                }
            }
            if map.left_trigger {
                lt_val = 1.0;
            }
            if map.right_trigger {
                rt_val = 1.0;
            }
        }
        return PadState {
            buttons: pad_buttons,
            left_trigger: lt_val,
            right_trigger: rt_val,
            left_x: lx_val,
            left_y: ly_val,
            right_x: 0.0,
            right_y: 0.0,
        };
    }

    // Poll vehicle seat once per tick for driving, pilot aircraft, and on-foot lock-on/melee.
    use crate::vehicle::{self, Seat};
    let on_foot_forced = FORCE_ON_FOOT_MODE.load(Ordering::Relaxed);
    let seat_role = if on_foot_forced {
        Seat::None
    } else {
        vehicle::seat()
    };
    let in_driver_seat = vehicle::keyboard_driving() && matches!(seat_role, Seat::Driver);
    let in_pilot_seat = cfg.aircraft.has_any() && matches!(seat_role, Seat::AircraftPilot);
    let on_foot = matches!(seat_role, Seat::None);
    let pilot_mouse_steers =
        in_pilot_seat && captured && PILOT_MOUSE_ENABLED.load(Ordering::Relaxed);

    // Triggers: binding a trigger to a mouse button frees LMB/RMB.
    let bound_trigger = |vk: u8, hard_bit: u32, pilot_mouse_vk: u8| -> f32 {
        let mouse_claimed_by_pilot = in_pilot_seat && cfg.aircraft.is_claimed(pilot_mouse_vk);
        if bound_vk_held(keys, mb, vk) && !(in_pilot_seat && cfg.aircraft.is_claimed(vk)) {
            1.0
        } else if !is_mouse_vk(vk) && !mouse_claimed_by_pilot && (mb & hard_bit) != 0 {
            1.0
        } else {
            0.0
        }
    };
    let mut lt_val = bound_trigger(cfg.left_trigger_vk, MB_RIGHT, 0x02);
    let mut rt_val = bound_trigger(cfg.right_trigger_vk, MB_LEFT, 0x01);

    // Weapon state on foot: drives unarmed `RMB` lock-on prompts, unarmed LMB melee, and ADS sensitivity.
    let unarmed = if on_foot && !wheel_open {
        crate::vehicle::is_unarmed()
    } else {
        None
    };
    let lock_on = on_foot && !wheel_open && lt_val > 0.5 && unarmed == Some(true);
    publish_prompt_context(resolve_prompt_context(
        false,
        wheel_open,
        in_pilot_seat,
        in_driver_seat,
        lock_on,
    ));

    // Right-Stick mouse hold (default Alt) under Direct 1:1 camera: temporarily pauses
    // direct camera and steers the 360-degree analog right stick directly with the mouse.
    let rs_mouse_held = direct_active
        && captured
        && !wheel_open
        && cfg.right_stick_mouse_vk != 0
        && bound_vk_held(keys, mb, cfg.right_stick_mouse_vk)
        && !key_held(keys, 0x0D)
        && !key_held(keys, 0x09);

    let drag_permitted = captured && !wheel_open;
    let drag_left_held = drag_permitted && any_bound_vk_held(keys, mb, &cfg.drag_left_vks);
    let drag_right_held = drag_permitted && any_bound_vk_held(keys, mb, &cfg.drag_right_vks);
    let mouse_steers_stick =
        rs_mouse_held || drag_left_held || drag_right_held || pilot_mouse_steers;
    if mouse_steers_stick && !RIGHT_STICK_MOUSE_ACTIVE.swap(true, Ordering::Relaxed) {
        crate::mousehook::clear_motion();
    } else if !mouse_steers_stick {
        RIGHT_STICK_MOUSE_ACTIVE.store(false, Ordering::Relaxed);
    }

    let cinematic = in_driver_seat && crate::vehicle::is_cinematic_camera_active();
    let mut pad_buttons = if in_pilot_seat {
        eval_pilot_buttons(&cfg, keys, mb, direct_active)
    } else {
        eval_buttons_filtered(
            &cfg,
            keys,
            mb,
            in_driver_seat,
            cinematic,
            direct_active,
            wheel_open,
            lock_on,
            None,
        )
    };
    pad_buttons |= map_macro_bits;

    let wheel = WHEEL_ACCUM.swap(0, Ordering::Relaxed);
    if !wheel_open {
        if wheel > 0 {
            pad_buttons |= LEFT;
        } else if wheel < 0 {
            pad_buttons |= RIGHT;
        }
    }

    let mut ly_val = on(cfg.move_up) - on(cfg.move_down);
    let mut lx_val = on(cfg.move_right) - on(cfg.move_left);
    if in_driver_seat {
        apply_driving_overrides(
            &cfg,
            keys,
            mb,
            wheel_open,
            cinematic,
            &mut pad_buttons,
            &mut lt_val,
            &mut rt_val,
            &mut ly_val,
        );
    } else if in_pilot_seat {
        let mut ch = PilotChannels {
            buttons: pad_buttons,
            lt: lt_val,
            rt: rt_val,
            lx: lx_val,
            ly: ly_val,
        };
        apply_pilot_controls(&cfg, keys, mb, &mut ch);
        pad_buttons = ch.buttons;
        lt_val = ch.lt;
        rt_val = ch.rt;
        lx_val = ch.lx;
        ly_val = ch.ly;
    }

    apply_lmb_melee(
        on_foot,
        wheel_open,
        mb,
        LMB_MELEE.load(Ordering::Relaxed),
        unarmed,
        LMB_MELEE_USES_X.load(Ordering::Relaxed),
        &mut pad_buttons,
    );
    ARMED_AIMING.store(
        on_foot && !wheel_open && unarmed == Some(false) && lt_val > 0.5,
        Ordering::Relaxed,
    );

    let dx = RAW_DX.swap(0, Ordering::Relaxed) as f32;
    let dy = RAW_DY.swap(0, Ordering::Relaxed) as f32;
    let sens = camera_look_sensitivity();
    let y_inverted = INVERT_Y.load(Ordering::Relaxed);
    let (dragged_left, dragged_right) = STICK_DRAG
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .update_pair(
            drag_left_held,
            drag_right_held,
            dx,
            dy,
            puzzle_drag_counts(),
            y_inverted,
        );

    let direct_owns_camera = !rs_mouse_held && crate::mousehook::camera_live();
    let (mut rx, mut ry) = if let Some(right_vec) = dragged_right {
        right_vec
    } else if dragged_left.is_some() {
        (0.0_f32, 0.0_f32)
    } else if pilot_mouse_steers {
        let (stick_x, stick_y) = smooth_mouse_stick(dx, dy, sens, y_inverted);
        lx_val = select_dominant_axis(lx_val, stick_x);
        ly_val = select_dominant_axis(ly_val, stick_y);
        (0.0_f32, 0.0_f32)
    } else if direct_owns_camera {
        (0.0_f32, 0.0_f32)
    } else {
        smooth_mouse_stick(dx, dy, sens, y_inverted)
    };

    // Context B: `Tab` Radial Weapon & Item Wheel (`HUD_QUICK_SELECT`) overrides + centered radial cursor.
    if wheel_open {
        apply_wheel_overrides(
            &cfg,
            keys,
            mb,
            wheel,
            wheel_cursor_stick(),
            &mut pad_buttons,
            &mut lt_val,
            &mut rt_val,
            &mut rx,
            &mut ry,
        );
    }

    if rx == 0.0 && ry == 0.0 {
        (rx, ry) = normalize_unit_circle(on(b'L') - on(b'J'), on(b'I') - on(b'K'));
    }

    if !in_driver_seat && !in_pilot_seat && any_bound_vk_held(keys, mb, &cfg.walk_vks) {
        let raw_bits = WALK_SCALE_BITS.load(Ordering::Relaxed);
        let scale = if raw_bits == 0 {
            DEFAULT_WALK_SCALE
        } else {
            f32::from_bits(raw_bits)
        };
        (lx_val, ly_val) = walk_stick(lx_val, ly_val, scale);
    }
    if let Some((dlx, dly)) = dragged_left {
        lx_val = dlx;
        ly_val = dly;
    }

    PadState {
        buttons: pad_buttons,
        left_trigger: lt_val,
        right_trigger: rt_val,
        left_x: lx_val,
        left_y: ly_val,
        right_x: rx,
        right_y: ry,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ks(vk: u8) -> KeyState {
        KeyState {
            virtual_key: vk,
            ..Default::default()
        }
    }

    fn default_bindings() -> Bindings {
        build_bindings(&HashMap::new())
    }

    fn preset_map(p: Profile) -> HashMap<String, String> {
        p.preset()
            .iter()
            .map(|&(k, v)| (k.to_owned(), v.to_owned()))
            .collect()
    }

    type PromptTable = [(pegasus_core::pad::PadControl, Vec<u8>)];

    fn keys_of(table: &PromptTable, control: pegasus_core::pad::PadControl) -> Vec<u8> {
        table
            .iter()
            .find(|(c, _)| *c == control)
            .map(|(_, keys)| keys.clone())
            .unwrap_or_default()
    }

    #[test]
    fn x_key_is_read_before_its_jump_alias() {
        // Expected values from the bindings before the wave 1a rewrite.
        let x_keys = |pairs: &[(&str, &str)]| -> Vec<u8> {
            let custom: HashMap<String, String> = pairs
                .iter()
                .map(|&(k, v)| (k.to_owned(), v.to_owned()))
                .collect();
            build_bindings(&custom)
                .buttons
                .iter()
                .filter(|&&(_, bit)| bit == X)
                .map(|&(vk, _)| vk)
                .collect()
        };
        assert_eq!(x_keys(&[("x", "K"), ("jump", "SPACE")]), vec![b'K']);
        assert_eq!(x_keys(&[("jump", "J")]), vec![b'J']);
        assert_eq!(x_keys(&[("x", "garbage"), ("jump", "J")]), vec![b'J']);
        assert_eq!(x_keys(&[("x", "none"), ("jump", "J")]), Vec::<u8>::new());
        assert_eq!(x_keys(&[("x", "K"), ("jump", "none")]), vec![b'K']);
    }

    #[test]
    fn ini_parses_with_utf8_bom_comments_and_sections() {
        let raw = "\u{FEFF}sensitivity = 2.5 ; fast\r\n[Controls]\r\njump = E # remap jump\r\nsprint = LSHIFT\r\n";
        let map = parse_ini_text(raw);
        assert_eq!(map.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(map.get("jump").map(String::as_str), Some("E"));
        assert_eq!(map.get("sprint").map(String::as_str), Some("LSHIFT"));
    }

    #[test]
    fn non_utf8_controls_ini_utf16_le_be_and_ansi_are_read() {
        let dir = std::env::temp_dir().join(format!("pegasus-controls-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch folder");
        let text = "jump = E\r\nsensitivity = 2\r\n";
        let mut le = vec![0xFF, 0xFE];
        le.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
        let mut be = vec![0xFE, 0xFF];
        be.extend(text.encode_utf16().flat_map(u16::to_be_bytes));
        let ansi = b"; touche \xE9\r\njump = E\r\nsensitivity = 2\r\n".to_vec();
        for (name, bytes) in [("le.ini", le), ("be.ini", be), ("ansi.ini", ansi)] {
            let path = dir.join(name);
            std::fs::write(&path, bytes).expect("file written");
            let map = parse_ini_text(&read_controls(&path).unwrap_or_default());
            assert_eq!(map.get("jump").map(String::as_str), Some("E"), "{name}");
            assert_eq!(
                map.get("sensitivity").map(String::as_str),
                Some("2"),
                "{name}"
            );
        }
        assert_eq!(read_controls(&dir.join("missing.ini")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn walk_key_is_unbound_by_default_and_read_from_controls_ini() {
        let none = build_bindings(&parse_ini_text("sprint = SHIFT\n"));
        if pegasus_core::env::var("PEGASUS_WALK_KEY").is_err() {
            assert!(none.walk_vks.is_empty());
        }
        let cfg = build_bindings(&parse_ini_text("walk = G, Mouse4\n"));
        assert_eq!(cfg.walk_vks, vec![b'G', 0x05]);
        let off = build_bindings(&parse_ini_text("walk = none\n"));
        assert!(off.walk_vks.is_empty());
    }

    #[test]
    fn profile_inference_and_switching_keep_options_intact() {
        assert_eq!(
            infer_profile(&parse_ini_text("sensitivity = 2.0\n")),
            Profile::Modern
        );
        assert_eq!(
            infer_profile(&parse_ini_text("sprint = Ctrl\n")),
            Profile::Custom
        );
        assert_eq!(
            infer_profile(&preset_map(Profile::Classic)),
            Profile::Classic
        );

        let mut text =
            "; my file\nsensitivity = 2.5\nsprint = Ctrl\nA = Shift\nlb = Q\nprofile = custom\n"
                .to_owned();
        let mut map = parse_ini_text(&text);
        apply_profile_to(&mut text, &mut map, Profile::Classic);
        let reloaded = parse_ini_text(&text);
        assert_eq!(reloaded, map);
        assert_eq!(reloaded.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(reloaded.get("sprint").map(String::as_str), Some("SPACE"));
        assert_eq!(reloaded.get("crouch").map(String::as_str), Some("SHIFT"));
        assert!(!reloaded.contains_key("a") && !reloaded.contains_key("lb"));
        assert_eq!(reloaded.get("profile").map(String::as_str), Some("classic"));
        assert!(text.contains("; my file"));
        assert_eq!(infer_profile(&reloaded), Profile::Classic);

        apply_profile_to(&mut text, &mut map, Profile::Modern);
        let reloaded = parse_ini_text(&text);
        assert_eq!(reloaded.get("profile").map(String::as_str), Some("modern"));
        assert_eq!(reloaded.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(infer_profile(&reloaded), Profile::Modern);
        assert_eq!(build_bindings(&reloaded), build_bindings(&HashMap::new()));
    }

    #[test]
    fn classic_preset_valid_keys_and_actions() {
        let names = binding_key_names();
        for &(k, v) in CLASSIC_PRESET {
            assert!(names.contains(&k), "{k} is not a binding key");
            if !v.eq_ignore_ascii_case("none") {
                for part in v.split(',') {
                    assert!(parse_vk(part.trim()).is_some(), "{k} = {v}: bad key {part}");
                }
            }
        }
        let classic = build_bindings(&preset_map(Profile::Classic));
        let press = |vk: u8| eval_buttons(&classic, &[ks(vk)], 0, false, false, false);
        assert_eq!(press(0x10), LEFT_STICK);
        assert_eq!(press(0x20), A);
        assert_eq!(press(0x11), B);
        assert_eq!(press(b'F'), Y);
        assert_eq!(press(b'E'), Y);
        assert_eq!(press(b'R'), 0);
        assert_eq!(press(b'Q'), RIGHT_SHOULDER);
        assert_eq!(press(b'C'), RIGHT_STICK);
        assert_eq!(press(0x09), LEFT_SHOULDER);
        assert_eq!(press(0x14), LEFT_STICK | RIGHT_STICK);
        assert_eq!(press(b'B'), X);
        assert_eq!(
            eval_buttons(&classic, &[], MB_MIDDLE, false, false, false),
            X
        );
        assert_eq!(
            eval_buttons(&classic, &[ks(0x20)], 0, true, false, false),
            A
        );
        assert_eq!(
            eval_buttons(&classic, &[ks(b'G')], 0, true, false, false),
            LEFT_STICK
        );
        assert_eq!(
            eval_buttons(&classic, &[ks(b'Q')], 0, true, false, false),
            LEFT
        );
        assert_eq!(
            eval_buttons(&classic, &[ks(b'H')], 0, true, false, false),
            RIGHT
        );
    }

    #[test]
    fn horn_radio_headlights_act_only_in_vehicle() {
        let mut cfg = default_bindings();
        cfg.horn_vks = vec![b'G'];
        cfg.radio_vks = vec![b'Q'];
        cfg.headlights_vks = vec![b'H'];
        assert_eq!(
            eval_buttons(&cfg, &[ks(b'Q')], 0, false, false, false),
            RIGHT_SHOULDER
        );
        assert_eq!(eval_buttons(&cfg, &[ks(b'G')], 0, false, false, false), 0);
        assert_eq!(eval_buttons(&cfg, &[ks(b'H')], 0, false, false, false), 0);
        assert_eq!(
            eval_buttons(&cfg, &[ks(b'G')], 0, true, false, false),
            LEFT_STICK
        );
        assert_eq!(eval_buttons(&cfg, &[ks(b'Q')], 0, true, false, false), LEFT);
        assert_eq!(
            eval_buttons(&cfg, &[ks(b'H')], 0, true, false, false),
            RIGHT
        );
    }

    #[test]
    fn walk_stick_and_ads_sensitivity_and_lmb_melee() {
        let (x, y) = walk_stick(1.0, 1.0, 0.4);
        assert!((x.hypot(y) - 0.4).abs() < 1e-5);
        assert_eq!(walk_stick(0.0, 0.0, 0.4), (0.0, 0.0));

        assert!((effective_look_sensitivity(0.8, 0.5, false) - 0.8).abs() < 1e-6);
        assert!((effective_look_sensitivity(0.8, 0.5, true) - 0.4).abs() < 1e-6);

        ARMED_AIMING.store(true, Ordering::Relaxed);
        discard_motion();
        assert!(!ARMED_AIMING.load(Ordering::Relaxed));

        // PC Native (Scheme 2/3): unarmed LMB melee sends B; Classic PC (Scheme 1/3): sends X.
        let run = |on_foot, wheel, mb, enabled, unarmed, use_x| {
            let mut b = 0;
            apply_lmb_melee(on_foot, wheel, mb, enabled, unarmed, use_x, &mut b);
            b
        };
        assert_eq!(run(true, false, MB_LEFT, true, Some(true), false), B);
        assert_eq!(run(true, false, MB_LEFT, true, Some(true), true), X);
        assert_eq!(run(true, false, MB_LEFT, false, Some(true), false), 0);
        assert_eq!(run(true, false, MB_LEFT, true, Some(false), false), 0);
        assert_eq!(run(true, false, MB_LEFT, true, None, false), 0);
        assert_eq!(run(false, false, MB_LEFT, true, Some(true), false), 0);
        assert_eq!(run(true, true, MB_LEFT, true, Some(true), false), 0);
    }

    #[test]
    fn focus_melee_and_mouse_button_trigger_binds() {
        let def = default_bindings();
        assert_eq!(
            eval_buttons(&def, &[ks(0x14)], 0, false, false, false),
            LEFT_STICK | RIGHT_STICK
        );
        assert_eq!(
            eval_buttons(&def, &[], MB_X1, false, false, false),
            LEFT_SHOULDER
        );

        let b = build_bindings(&parse_ini_text("focus = Mouse4\n"));
        assert_eq!(
            eval_buttons(&b, &[], MB_X1, false, false, false),
            LEFT_STICK | RIGHT_STICK
        );
        assert_eq!(
            eval_buttons(&b, &[], MB_X2, false, false, false),
            RIGHT_SHOULDER
        );

        let melee_cfg = build_bindings(&parse_ini_text("melee = Mouse4\n"));
        assert_eq!(eval_buttons(&melee_cfg, &[], MB_X1, false, false, false), X);

        let b = build_bindings(&parse_ini_text("rt = Mouse4\n"));
        assert_eq!(b.right_trigger_vk, 0x05);
        assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, false), 0);
        assert_eq!(
            keys_of(
                &bound_keys_of(&b),
                pegasus_core::pad::PadControl::RightTrigger
            ),
            vec![0x05]
        );
    }

    #[test]
    fn driving_space_handbrake_rmb_no_strobe_and_cinematic_yield() {
        let binds = default_bindings();
        let space = [ks(0x20)];
        assert_eq!(eval_buttons(&binds, &space, 0, false, false, false), X);
        assert_eq!(eval_buttons(&binds, &space, 0, true, false, false), A);
        assert_eq!(eval_buttons(&binds, &space, 0, true, true, false), X);

        let (mut pad, mut lt, mut rt, mut ly) = (0u32, 1.0, 0.0, 0.0);
        apply_driving_overrides(
            &binds,
            &[],
            MB_RIGHT,
            false,
            false,
            &mut pad,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(pad & LEFT_SHOULDER, 0);
        assert_eq!(lt, 0.0);

        apply_driving_overrides(
            &binds,
            &[],
            MB_LEFT,
            false,
            false,
            &mut pad,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_ne!(pad & RIGHT_SHOULDER, 0);

        let mut wheel_buttons = 0u32;
        apply_driving_overrides(
            &binds,
            &[],
            MB_LEFT,
            true,
            false,
            &mut wheel_buttons,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(wheel_buttons & RIGHT_SHOULDER, 0);
    }

    #[test]
    fn bound_keys_reflect_controls_ini_and_mouse_buttons() {
        use pegasus_core::pad::PadControl as Pad;
        let bound = bound_keys_of(&default_bindings());
        assert_eq!(keys_of(&bound, Pad::Menu), vec![0x1B, b'P']);
        assert_eq!(keys_of(&bound, Pad::View), vec![b'M']);
        assert_eq!(keys_of(&bound, Pad::Y), vec![b'F']);
        assert_eq!(keys_of(&bound, Pad::X), vec![0x20]);
        assert_eq!(keys_of(&bound, Pad::A), vec![0x10, 0x0D]);
        assert_eq!(keys_of(&bound, Pad::B), vec![b'R', 0x08]);
        assert_eq!(keys_of(&bound, Pad::LeftStick), vec![0x11]);
        // MMB is claimed by Focus (LS+RS) in PC Native, so RightStick displays C cleanly.
        assert_eq!(keys_of(&bound, Pad::RightStick), vec![b'C']);
        assert_eq!(keys_of(&bound, Pad::LeftShoulder), vec![0x09, 0x05]);
        assert_eq!(keys_of(&bound, Pad::RightTrigger), vec![0x01, b'X']);
        assert_eq!(keys_of(&bound, Pad::LeftTrigger), vec![0x02, b'Z']);
        assert_eq!(keys_of(&bound, Pad::LeftStickUp), vec![b'W']);
        assert_eq!(
            keys_of(&bound, Pad::RightStickUp),
            vec![pegasus_core::pad::VK_MOUSE_UP]
        );
        assert_eq!(
            keys_of(&bound, Pad::RightStickDown),
            vec![pegasus_core::pad::VK_MOUSE_DOWN]
        );
        assert_eq!(
            keys_of(&bound, Pad::RightStickLeft),
            vec![pegasus_core::pad::VK_MOUSE_LEFT]
        );
        assert_eq!(
            keys_of(&bound, Pad::RightStickRight),
            vec![pegasus_core::pad::VK_MOUSE_RIGHT]
        );

        // Every PadControl in both PC Native (Modern) and Classic PC profiles produces a non-empty PC key-cap.
        for profile_map in [HashMap::new(), preset_map(Profile::Classic)] {
            let bound = bound_keys_of(&build_bindings(&profile_map));
            for &ctrl in pegasus_core::pad::PadControl::ALL {
                assert!(
                    !keys_of(&bound, ctrl).is_empty(),
                    "control {ctrl:?} has no bound PC key for prompts"
                );
            }
        }
    }

    #[test]
    fn open_map_macro_taps_view_to_open_toggles_b_to_close_and_v_never_opens_map() {
        // Default binding is M and exposed in CONTROLS beside Pause/Menu.
        let map_meta = CONTROLS
            .iter()
            .find(|m| m.key == "map")
            .expect("map control in CONTROLS");
        assert_eq!(map_meta.default_text, "M");
        assert_eq!(default_bindings().map_vks, vec![b'M']);
        assert_eq!(default_bindings().camera_view_vks, vec![b'V']);
        // V must NEVER send VIEW (0x2 = Map in 1.0.2.1) on foot, and toggles Cinematic Cam (B) in vehicles.
        let def = default_bindings();
        assert_eq!(eval_buttons(&def, &[ks(b'V')], 0, false, false, false), 0);
        assert_eq!(eval_buttons(&def, &[ks(b'V')], 0, true, false, false), B);
        assert_eq!(
            build_bindings(&parse_ini_text("map = Tab\n")).map_vks,
            vec![0x09]
        );
        assert!(
            build_bindings(&parse_ini_text("map = none\n"))
                .map_vks
                .is_empty()
        );
        assert_eq!(
            build_bindings(&preset_map(Profile::Classic)).map_vks,
            vec![b'M']
        );
        // Binding map to Mouse4 claims Mouse4 away from default LB.
        let b_m4 = build_bindings(&parse_ini_text("map = Mouse4\n"));
        assert_eq!(eval_buttons(&b_m4, &[], MB_X1, false, false, false), 0);

        // Tap M while map closed -> pulses VIEW for 150 ms (instant 1-tap Map in 1.0.2.1).
        let mut m = MapMacro::default();
        assert_eq!(m.poll(false, false, 1_000), 0);
        assert_eq!(m.poll(true, false, 10_000), VIEW);
        assert_eq!(m.poll(false, false, 50_000), VIEW);
        assert_eq!(m.poll(false, false, 159_999), VIEW);
        assert_eq!(m.poll(false, false, 160_000), 0);

        // Re-tap while already opening does not extend the pulse.
        assert_eq!(m.poll(true, false, 600_000), VIEW);
        assert_eq!(m.poll(false, false, 650_000), VIEW);
        assert_eq!(m.poll(true, false, 700_000), VIEW);
        assert_eq!(m.poll(false, false, 750_000), 0);

        // Releases VIEW early as soon as map reports open.
        assert_eq!(m.poll(true, false, 2_000_000), VIEW);
        assert_eq!(m.poll(true, true, 2_050_000), 0);
        // Holding M across map open does not re-trigger Closing until released & pressed again.
        assert_eq!(m.poll(true, true, 2_100_000), 0);
        assert_eq!(m.poll(false, true, 2_150_000), 0);

        // Tap M while map is open -> pulses B for 150 ms (or stops early when map closes).
        assert_eq!(m.poll(true, true, 3_000_000), B);
        assert_eq!(m.poll(false, true, 3_100_000), B);
        assert_eq!(m.poll(false, true, 3_150_000), 0);

        // Early stop when map closes during Closing pulse.
        assert_eq!(m.poll(true, true, 4_000_000), B);
        assert_eq!(m.poll(false, false, 4_040_000), 0);
    }

    #[test]
    fn vk_name_round_trips_and_upsert_preserves_comments() {
        for vk in [
            0x01, 0x02, 0x04, 0x05, 0x06, b'W', b'E', b'0', b'9', 0x20, 0x10, 0x11, 0x12, 0x09,
            0x0D, 0x1B, 0x08, 0x25, 0x26, 0x27, 0x28, 0x14, 0x2D, 0x2E, 0x24, 0x23, 0x21, 0x22,
            0x70, 0x7B, 0x60, 0x69, 0x6A, 0x6B, 0x6D, 0x6E, 0x6F, 0xBD, 0xBB, 0xBC, 0xBE, 0xBF,
            0xBA, 0xDB, 0xDD, 0xDC, 0xC0, 0xDE,
        ] {
            let name = vk_name(vk);
            assert_eq!(
                parse_vk(&name),
                Some(vk),
                "round-trip failed for {vk:#x} ({name})"
            );
        }
        let raw = "; User comment\n[Controls]\na = Shift\nsensitivity = 1.5\njump = Space\n";
        let updated = upsert_ini_key(raw, "sprint", &["a"], "Ctrl");
        assert!(updated.contains("; User comment"));
        assert!(updated.contains("sprint = Ctrl"));
        assert!(!updated.contains("a = Shift"));
        assert!(updated.contains("sensitivity = 1.5"));
    }

    #[test]
    fn modifier_vks_match_left_and_right_host_keys() {
        let keys = [ks(0xA0), ks(0xA3), ks(0xA4)];
        assert!(key_held(&keys, 0x10));
        assert!(key_held(&keys, 0xA0));
        assert!(!key_held(&keys, 0xA1));
        assert!(key_held(&keys, 0x11));
        assert!(key_held(&keys, 0x12));
    }
    fn eval_pilot_sample(
        binds: &Bindings,
        held_keys: &[KeyState],
        mouse_bits: u32,
    ) -> (u32, f32, f32, f32, f32) {
        let mut ch = PilotChannels {
            buttons: eval_pilot_buttons(binds, held_keys, mouse_bits, true),
            lt: 0.0,
            rt: 0.0,
            lx: 0.0,
            ly: 0.0,
        };
        apply_pilot_controls(binds, held_keys, mouse_bits, &mut ch);
        (ch.buttons, ch.lt, ch.rt, ch.lx, ch.ly)
    }

    #[test]
    fn modern_profile_populates_gta_pc_vehicle_and_aircraft_defaults_and_leaves_puzzle_drag_unbound()
     {
        let empty = HashMap::new();
        let defaults = build_bindings(&empty);
        assert!(defaults.aircraft.has_any());
        assert_eq!(defaults.horn_vks, vec![b'E']);
        assert_eq!(defaults.radio_vks, vec![b'Q']);
        assert_eq!(defaults.headlights_vks, vec![b'H']);
        assert_eq!(defaults.duck_vks, vec![b'X']);
        assert_eq!(defaults.focus_vks, vec![0x14, 0x04]);
        assert!(defaults.drag_left_vks.is_empty());
        assert!(defaults.drag_right_vks.is_empty());
        assert_eq!(infer_profile(&empty), Profile::Modern);

        // GTA V PC pilot-seat defaults have unique VKs across all 10 flight actions.
        let mut seen = std::collections::HashSet::new();
        for vk in defaults.aircraft.iter_vks() {
            assert!(seen.insert(vk), "duplicate PC Native flight VK {vk:#x}");
            assert!(defaults.aircraft.is_claimed(vk));
        }

        let mut map = HashMap::new();
        map.insert("profile".to_owned(), "modern".to_owned());
        let (migrated, added) = backfill_preset_defaults(&map, Profile::Modern);
        assert_eq!(migrated, map);
        assert!(added.is_empty());
    }

    #[test]
    fn classic_profile_aircraft_binds_have_unique_vks_and_complete_upgrade_metadata() {
        let cfg = build_bindings(&preset_map(Profile::Classic));
        assert_eq!(cfg.aircraft.keys_for(FlightAction::ThrottleUp), &[0x6B]);
        assert_eq!(cfg.aircraft.keys_for(FlightAction::ThrottleDown), &[0x6D]);
        assert_eq!(cfg.aircraft.keys_for(FlightAction::YawLeft), &[b'Q', 0x67]);
        assert_eq!(cfg.aircraft.keys_for(FlightAction::YawRight), &[b'E', 0x69]);
        assert_eq!(
            cfg.aircraft.keys_for(FlightAction::PitchDown),
            &[b'W', 0x68]
        );
        assert_eq!(cfg.aircraft.keys_for(FlightAction::PitchUp), &[b'S', 0x65]);
        assert_eq!(cfg.aircraft.keys_for(FlightAction::RollLeft), &[b'A', 0x64]);
        assert_eq!(
            cfg.aircraft.keys_for(FlightAction::RollRight),
            &[b'D', 0x66]
        );
        assert_eq!(cfg.aircraft.keys_for(FlightAction::Fire), &[0x20, 0x60]);
        assert_eq!(cfg.aircraft.keys_for(FlightAction::LandingGear), &[b'G']);
        assert_eq!(cfg.drag_left_vks, vec![0x05]);
        assert_eq!(cfg.drag_right_vks, vec![0x06]);
        assert!(cfg.duck_vks.is_empty());

        let mut seen = std::collections::HashSet::new();
        for vk in cfg.aircraft.iter_vks() {
            assert!(seen.insert(vk), "duplicate flight VK {vk:#x}");
            assert!(cfg.aircraft.is_claimed(vk));
        }

        for upgrade_key in CLASSIC_UPGRADE_KEYS {
            assert!(
                CLASSIC_PRESET.iter().any(|&(k, _)| k == upgrade_key),
                "missing classic preset entry for {upgrade_key}"
            );
            assert!(
                CONTROLS.iter().any(|meta| meta.key == upgrade_key),
                "upgrade key {upgrade_key} must exist in CONTROLS"
            );
        }
    }

    #[test]
    fn legacy_classic_ini_backfills_new_keys_while_respecting_custom_edits() {
        let mut legacy = preset_map(Profile::Classic);
        for upgrade_key in CLASSIC_UPGRADE_KEYS {
            legacy.remove(upgrade_key);
        }
        legacy.insert("profile".to_owned(), "classic".to_owned());
        assert_eq!(infer_profile(&legacy), Profile::Classic);

        let (upgraded, added) = backfill_preset_defaults(&legacy, Profile::Classic);
        assert_eq!(added.len(), CLASSIC_UPGRADE_KEYS.len());
        assert_eq!(
            upgraded.get("flight_pitch_down").map(String::as_str),
            Some("W, NUM8")
        );
        assert_eq!(
            upgraded.get("left_stick_drag").map(String::as_str),
            Some("MOUSE4")
        );

        // Even without an explicit `profile = classic` line, legacy layout still infers Classic.
        legacy.remove("profile");
        assert_eq!(infer_profile(&legacy), Profile::Classic);

        // User-edited key switches to Custom and does not backfill Classic additions.
        legacy.insert("jump".to_owned(), "J".to_owned());
        assert_eq!(infer_profile(&legacy), Profile::Custom);
        let (custom_out, custom_added) = backfill_preset_defaults(&legacy, Profile::Custom);
        assert!(custom_added.is_empty());
        assert!(build_bindings(&custom_out).drag_left_vks.is_empty());

        // Explicitly unbinding a flight key marks the profile Custom.
        let mut unbound = preset_map(Profile::Classic);
        unbound.insert("profile".to_owned(), "classic".to_owned());
        unbound.insert("flight_pitch_down".to_owned(), "none".to_owned());
        assert_eq!(infer_profile(&unbound), Profile::Custom);
    }

    #[test]
    fn profile_switch_cleans_aircraft_and_drag_keys_on_modern() {
        let mut raw = "sensitivity = 2.0\nflight_pitch_down = NUM8\nleft_stick_drag = MOUSE4\nprofile = classic\n".to_owned();
        let mut map = parse_ini_text(&raw);
        apply_profile_to(&mut raw, &mut map, Profile::Modern);
        let after_modern = parse_ini_text(&raw);
        assert!(!after_modern.contains_key("flight_pitch_down"));
        assert!(!after_modern.contains_key("left_stick_drag"));
        assert_eq!(
            after_modern.get("sensitivity").map(String::as_str),
            Some("2.0")
        );

        apply_profile_to(&mut raw, &mut map, Profile::Classic);
        let after_classic = parse_ini_text(&raw);
        assert_eq!(
            after_classic.get("flight_roll_right").map(String::as_str),
            Some("D, NUM6")
        );
        assert_eq!(infer_profile(&after_classic), Profile::Classic);
    }

    #[test]
    fn pilot_seat_controls_translate_wasd_numpad_and_preserve_triggers() {
        let cfg = build_bindings(&preset_map(Profile::Classic));

        let single_key_cases: [(&[u8], (u32, f32, f32, f32, f32)); 10] = [
            (&[b'W', 0x68], (0, 0.0, 0.0, 0.0, 1.0)),
            (&[b'S', 0x65], (0, 0.0, 0.0, 0.0, -1.0)),
            (&[b'A', 0x64], (0, 0.0, 0.0, -1.0, 0.0)),
            (&[b'D', 0x66], (0, 0.0, 0.0, 1.0, 0.0)),
            (&[b'Q', 0x67], (X, 0.0, 0.0, 0.0, 0.0)),
            (&[b'E', 0x69], (B, 0.0, 0.0, 0.0, 0.0)),
            (&[0x6B], (0, 0.0, 1.0, 0.0, 0.0)),
            (&[0x6D], (0, 1.0, 0.0, 0.0, 0.0)),
            (&[0x20, 0x60], (RIGHT_SHOULDER, 0.0, 0.0, 0.0, 0.0)),
            (&[b'G'], (LEFT_STICK, 0.0, 0.0, 0.0, 0.0)),
        ];
        for (vks, want) in single_key_cases {
            for &vk in vks {
                assert_eq!(eval_pilot_sample(&cfg, &[ks(vk)], 0), want, "vk={vk:#x}");
            }
        }

        // Existing trigger inputs (e.g. LMB/RMB) are retained alongside pilot controls.
        let mut ch = PilotChannels {
            buttons: 0,
            lt: 1.0,
            rt: 1.0,
            lx: 0.0,
            ly: 0.0,
        };
        apply_pilot_controls(&cfg, &[], MB_LEFT | MB_RIGHT, &mut ch);
        assert_eq!((ch.lt, ch.rt), (1.0, 1.0));

        // Simultaneous diagonal and duplicate aliases stay clamped to [-1, 1].
        let (_, _, _, diag_x, diag_y) = eval_pilot_sample(&cfg, &[ks(0x65), ks(0x66)], 0);
        assert_eq!((diag_x, diag_y), (1.0, -1.0));
        assert_eq!(eval_pilot_sample(&cfg, &[ks(b'W'), ks(0x68)], 0).4, 1.0);
    }

    #[test]
    fn pilot_claims_override_on_foot_buttons_and_support_compact_aliases() {
        let cfg = build_bindings(&parse_ini_text(
            "dpad_up = NUM8\nFlightPitchDown = Num8\nflightyawleft = Q\nFlightFire = Mouse4, Space\nflightgear = G\n",
        ));
        let (btns, _, rt, _, ly) = eval_pilot_sample(&cfg, &[ks(0x68)], 0);
        assert_eq!(btns & UP, 0);
        assert_eq!((rt, ly), (0.0, 1.0));
        assert_eq!(eval_pilot_sample(&cfg, &[ks(b'Q')], 0).0, X);
        // W defaults to ThrottleUp (RT) in PC Native pilot controls unless overridden.
        assert_eq!(eval_pilot_sample(&cfg, &[ks(b'W')], 0).2, 1.0);
        assert_eq!(eval_pilot_sample(&cfg, &[ks(0x20)], 0).0, RIGHT_SHOULDER);
        assert_eq!(eval_pilot_sample(&cfg, &[], MB_X1).0, RIGHT_SHOULDER);
        assert_eq!(eval_pilot_sample(&cfg, &[ks(b'G')], 0).0, LEFT_STICK);

        // Off-seat evaluation leaves on-foot bindings untouched.
        assert_eq!(eval_buttons(&cfg, &[ks(0x68)], 0, false, false, false), UP);
        assert_eq!(
            eval_buttons(&cfg, &[ks(b'Q')], 0, false, false, false),
            RIGHT_SHOULDER
        );
        assert_eq!(
            (parse_vk("NumAdd"), vk_name(0x6D).as_str()),
            (Some(0x6B), "NumSubtract")
        );

        // The compact spellings land in the very key lists, in the order written.
        let flight = &cfg.aircraft;
        assert_eq!(flight.keys_for(FlightAction::PitchDown), [0x68]);
        assert_eq!(flight.keys_for(FlightAction::YawLeft), [b'Q']);
        assert_eq!(flight.keys_for(FlightAction::Fire), [0x05, 0x20]);
        assert_eq!(flight.keys_for(FlightAction::LandingGear), [b'G']);

        // The same claims written with the underscore keys behave alike.
        let spelled = build_bindings(&parse_ini_text(
            "dpad_up = NUM8
flight_pitch_down = NUM8
flight_yaw_left = Q
",
        ));
        let (held, _, trigger, _, stick_y) = eval_pilot_sample(&spelled, &[ks(0x68)], 0);
        assert_eq!(held & UP, 0, "Num8 flies, it does not press D-pad Up");
        assert_eq!((trigger, stick_y), (0.0, 1.0));
        assert_eq!(eval_pilot_sample(&spelled, &[ks(b'Q')], 0).0, X);
        assert_eq!(eval_pilot_sample(&spelled, &[ks(b'W')], 0).2, 1.0);
        let on_foot = |keys: &[KeyState]| eval_buttons(&spelled, keys, 0, false, false, false);
        assert_eq!(on_foot(&[ks(0x68)]), UP);
        assert_eq!(on_foot(&[ks(b'Q')]), RIGHT_SHOULDER);
    }

    #[test]
    fn stick_drag_controller_integrates_clamps_rim_clears_deadzone_and_recenters() {
        let counts = 400.0;
        let half = DragCursor::default().integrate(200.0, 0.0, counts, false);
        assert!((half.x - 0.5).abs() < 1e-6 && half.y == 0.0);
        assert_eq!(half.integrate(0.0, 0.0, counts, false), half);

        assert!(
            DragCursor::default()
                .integrate(0.0, -400.0, counts, false)
                .y
                > 0.99
        );
        assert!(DragCursor::default().integrate(0.0, -400.0, counts, true).y < -0.99);

        let rim = DragCursor::default().integrate(4000.0, 0.0, counts, false);
        assert!((rim.x - 1.0).abs() < 1e-6);
        let swept = rim.integrate(0.0, -400.0, counts, false);
        assert!((swept.x.hypot(swept.y) - 1.0).abs() < 1e-5);
        assert!(swept.y > 0.5);

        assert_eq!(DragCursor { x: 0.01, y: 0.0 }.to_stick_axes(), (0.0, 0.0));
        let (ox, oy) = DragCursor { x: 0.1, y: 0.1 }.to_stick_axes();
        assert!((ox - oy).abs() < 1e-6 && ox.hypot(oy) > PUZZLE_DEADZONE);
        let (fx, _) = DragCursor { x: 1.0, y: 0.0 }.to_stick_axes();
        assert!((fx - 1.0).abs() < 1e-6);

        let mut ctrl = StickDragController::default();
        let (l1, r1) = ctrl.update_pair(true, false, 400.0, 0.0, counts, false);
        assert!(l1.is_some() && r1.is_none());
        let (l_hold, _) = ctrl.update_pair(true, false, 0.0, 0.0, counts, false);
        let (hx, hy) = l_hold.expect("held stick");
        assert!((hx - 1.0).abs() < 1e-5 && hy == 0.0);

        let (l_rel, _) = ctrl.update_pair(false, false, 50.0, 0.0, counts, false);
        assert_eq!(l_rel, None);
        assert_eq!(ctrl.left_cursor.0, None);
        let (l_new, _) = ctrl.update_pair(true, false, 0.0, 0.0, counts, false);
        assert_eq!(l_new, Some((0.0, 0.0)));
    }

    /// Releasing the mouse (also what opening or closing the F1 menu does) throws
    /// away pending motion but not a held puzzle drag: the stick stays where it was.
    #[test]
    fn letting_go_of_the_mouse_keeps_a_held_puzzle_drag_in_place() {
        let counts = 400.0;
        let mut drag = STICK_DRAG.lock().unwrap_or_else(|e| e.into_inner());
        *drag = StickDragController::default();
        let (pushed, _) = drag.update_pair(true, false, 200.0, 0.0, counts, false);
        assert!(pushed.is_some());
        drop(drag);

        discard_motion();

        let mut drag = STICK_DRAG.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(drag.left_cursor.0, Some(DragCursor { x: 0.5, y: 0.0 }));
        let (still, _) = drag.update_pair(true, false, 0.0, 0.0, counts, false);
        let (sx, sy) = still.expect("the drag is still held");
        // Half way out: dead zone 0.24 plus 0.76 of the half radius.
        assert!(
            (sx - 0.62).abs() < 1e-6 && sy == 0.0,
            "stick at ({sx}, {sy})"
        );
        *drag = StickDragController::default();
    }

    #[test]
    fn side_mouse_buttons_claimed_by_drag_suppress_default_bumpers_and_prompts() {
        use pegasus_core::pad::PadControl as Pad;
        let classic = build_bindings(&preset_map(Profile::Classic));
        assert_eq!(eval_buttons(&classic, &[], MB_X1, false, false, true), 0);
        assert_eq!(eval_buttons(&classic, &[], MB_X2, false, false, true), 0);
        let prompts = bound_keys_of(&classic);
        assert!(!keys_of(&prompts, Pad::LeftShoulder).contains(&0x05));
        assert!(!keys_of(&prompts, Pad::RightShoulder).contains(&0x06));

        let modern = default_bindings();
        assert_eq!(
            eval_buttons(&modern, &[], MB_X1, false, false, true),
            LEFT_SHOULDER
        );
        assert_eq!(
            eval_buttons(&modern, &[], MB_X2, false, false, true),
            RIGHT_SHOULDER
        );
    }

    #[test]
    fn secondary_melee_binding_augments_x_without_removing_jump() {
        let both = build_bindings(&parse_ini_text("jump = SPACE\nmelee = Mouse4\n"));
        assert_eq!(eval_buttons(&both, &[], MB_X1, false, false, false), X);
        assert_eq!(eval_buttons(&both, &[ks(0x20)], 0, false, false, false), X);

        let extra_only = build_bindings(&parse_ini_text("melee = Mouse4\n"));
        assert_eq!(
            eval_buttons(&extra_only, &[ks(0x20)], 0, false, false, false),
            X
        );

        let melee_only = build_bindings(&parse_ini_text("jump = none\nmelee = Mouse4\n"));
        assert_eq!(
            eval_buttons(&melee_only, &[], MB_X1, false, false, false),
            X
        );
        assert_eq!(
            eval_buttons(&melee_only, &[ks(0x20)], 0, false, false, false),
            0
        );
    }

    #[test]
    #[cfg(windows)]
    fn pad_mode_cursor_hides_only_inside_foreground_client_rect() {
        use windows_sys::Win32::UI::WindowsAndMessaging as win_ui;
        assert!(hide_cursor_in_pad_mode(
            win_ui::WM_SETCURSOR,
            win_ui::HTCLIENT as isize,
            true
        ));
        assert!(!hide_cursor_in_pad_mode(
            win_ui::WM_SETCURSOR,
            win_ui::HTCAPTION as isize,
            true
        ));
        assert!(!hide_cursor_in_pad_mode(
            win_ui::WM_SETCURSOR,
            win_ui::HTLEFT as isize,
            true
        ));
        assert!(!hide_cursor_in_pad_mode(
            win_ui::WM_SETCURSOR,
            win_ui::HTCLIENT as isize,
            false
        ));
        assert!(!hide_cursor_in_pad_mode(
            win_ui::WM_MOUSEMOVE,
            win_ui::HTCLIENT as isize,
            true
        ));
    }

    #[test]
    #[cfg(windows)]
    fn map_message_classifier_handles_full_and_wheel_only_modes() {
        use windows_sys::Win32::UI::WindowsAndMessaging as win_ui;
        assert_eq!(
            classify_map_message(true, win_ui::WM_MOUSEWHEEL),
            MapDispatch::ForwardOnly
        );
        assert_eq!(
            classify_map_message(true, win_ui::WM_MOUSEMOVE),
            MapDispatch::Bypass
        );
        assert_eq!(
            classify_map_message(true, win_ui::WM_LBUTTONDOWN),
            MapDispatch::Bypass
        );
        assert_eq!(
            classify_map_message(false, win_ui::WM_MOUSEMOVE),
            MapDispatch::ReleaseAndForward
        );
        assert_eq!(
            classify_map_message(false, win_ui::WM_INPUT),
            MapDispatch::ReleaseOnly
        );
    }

    #[test]
    fn focus_tracker_retargets_raw_input_and_guards_focus_loss() {
        let mut tracker = FocusTracker::default();
        assert!(tracker.should_register_raw(0x100, false));
        tracker.raw_input_target = 0x100;
        assert!(!tracker.should_register_raw(0x100, true));
        assert!(!tracker.should_register_raw(0x200, false));
        assert!(tracker.should_register_raw(0x200, true));

        tracker.captured_window = 0x200;
        assert!(tracker.owns_focus_loss(0x200));
        assert!(!tracker.owns_focus_loss(0x100));

        tracker.captured_window = 0;
        assert!(tracker.owns_focus_loss(0x100));
        assert!(!tracker.owns_focus_loss(0x200));
    }

    #[test]
    fn pc_native_on_foot_defaults_and_f5_trainer_zero_conflict() {
        let def = default_bindings();
        let press = |vk: u8| eval_buttons(&def, &[ks(vk)], 0, false, false, false);
        assert_eq!(press(0xA0), A); // LShift -> Sprint
        assert_eq!(press(0x20), X); // Space -> Jump / Climb
        assert_eq!(press(0xA2), LEFT_STICK); // LCtrl -> Crouch
        assert_eq!(press(b'Q'), RIGHT_SHOULDER); // Q -> Cover
        assert_eq!(press(0x09), LEFT_SHOULDER); // Tab -> Weapon Wheel
        assert_eq!(press(b'E'), RIGHT); // E -> Interact / D-pad Right
        assert_eq!(press(b'F'), Y); // F -> Enter / Interact
        assert_eq!(press(b'R'), B); // R -> Reload / Melee
        assert_eq!(press(b'C'), RIGHT_STICK); // C -> Look Behind
        assert_eq!(press(0x1B), MENU); // Esc -> Pause
        assert_eq!(press(b'P'), MENU); // P -> Pause
        assert_eq!(press(0x14), LEFT_STICK | RIGHT_STICK); // CapsLock -> Focus
        assert_eq!(
            eval_buttons(&def, &[], MB_MIDDLE, false, false, false),
            LEFT_STICK | RIGHT_STICK
        ); // MMB -> Focus (RDR2 PC)
        // V never triggers VIEW (World Map) on foot.
        assert_eq!(press(b'V'), 0);
        // Force-on-foot hotkey stays on F9 (0x78), never colliding with F5 (0x74) mod_bridge / trainer.
        assert_eq!(FORCE_ON_FOOT_VK, 0x78);
        assert_ne!(FORCE_ON_FOOT_VK, 0x74);
    }

    #[test]
    fn rmb_unarmed_lock_on_maps_e_f_r_q_g_h_without_shift_or_space_and_preserves_armed_ads() {
        let def = default_bindings();
        let lock_press = |vk: u8| {
            eval_buttons_filtered(
                &def,
                &[ks(vk)],
                MB_RIGHT,
                false,
                false,
                true,
                false,
                true,
                None,
            )
        };
        assert_eq!(lock_press(b'E'), X); // Positive / Greet (kills Space)
        assert_eq!(lock_press(b'F'), B); // Negative / Threaten / Melee
        assert_eq!(lock_press(b'R'), Y); // Rob / Grapple / Interact 3
        assert_eq!(lock_press(b'Q'), A); // Extra Lock-On / Defuse (kills Shift)
        assert_eq!(lock_press(b'G'), RIGHT_SHOULDER); // Context Option 5
        assert_eq!(lock_press(b'H'), RIGHT); // Context Option 6

        // Armed ADS (`lock_on = false`): combat binds remain untouched (`R` reloads B, `Q` cover RB).
        let ads_press = |vk: u8| {
            eval_buttons_filtered(
                &def,
                &[ks(vk)],
                MB_RIGHT,
                false,
                false,
                true,
                false,
                false,
                None,
            )
        };
        assert_eq!(ads_press(b'R'), B);
        assert_eq!(ads_press(b'Q'), RIGHT_SHOULDER);
        assert_eq!(ads_press(b'F'), Y);
        assert_eq!(ads_press(0x20), X);
        assert_eq!(ads_press(0x10), A);
    }

    #[test]
    fn tab_radial_wheel_overrides_kill_shift_and_visible_cursor_drives_right_stick() {
        let def = default_bindings();
        let run_wheel = |keys: &[KeyState], mb: u32, scroll: i64, stick: Option<(f32, f32)>| {
            let (mut btns, mut lt, mut rt, mut rx, mut ry) = (0u32, 1.0, 1.0, 0.0, 0.0);
            apply_wheel_overrides(
                &def, keys, mb, scroll, stick, &mut btns, &mut lt, &mut rt, &mut rx, &mut ry,
            );
            (btns, lt, rt, rx, ry)
        };

        // Holding Tab keeps LB open, suppresses triggers, and applies centered radial cursor vector.
        let (btns, lt, rt, rx, ry) = run_wheel(&[ks(0x09)], 0, 0, Some((0.8, 0.6)));
        assert_eq!(btns, LEFT_SHOULDER);
        assert_eq!((lt, rt), (0.0, 0.0));
        assert!((rx - 0.8).abs() < 1e-6 && (ry - 0.6).abs() < 1e-6);

        // R switches wheel category (WEAPONS <-> ITEMS via RB).
        assert_eq!(
            run_wheel(&[ks(0x09), ks(b'R')], 0, 0, None).0,
            LEFT_SHOULDER | RIGHT_SHOULDER
        );
        // Q / Scroll Up cycles Previous (D-Pad Left); E / Scroll Down cycles Next (D-Pad Right).
        assert_eq!(
            run_wheel(&[ks(0x09), ks(b'Q')], 0, 0, None).0,
            LEFT_SHOULDER | LEFT
        );
        assert_eq!(run_wheel(&[ks(0x09)], 0, 120, None).0, LEFT_SHOULDER | LEFT);
        assert_eq!(
            run_wheel(&[ks(0x09), ks(b'E')], 0, 0, None).0,
            LEFT_SHOULDER | RIGHT
        );
        assert_eq!(
            run_wheel(&[ks(0x09)], 0, -120, None).0,
            LEFT_SHOULDER | RIGHT
        );

        // LMB / F / Space equip or toggle mask/hat/item (A) without firing RT or requiring Shift.
        let (lmb_btns, _, lmb_rt, _, _) = run_wheel(&[ks(0x09)], MB_LEFT, 0, None);
        assert_eq!(lmb_btns, LEFT_SHOULDER | A);
        assert_eq!(lmb_rt, 0.0);
        assert_eq!(
            run_wheel(&[ks(0x09), ks(b'F')], 0, 0, None).0,
            LEFT_SHOULDER | A
        );
        assert_eq!(
            run_wheel(&[ks(0x09), ks(0x20)], 0, 0, None).0,
            LEFT_SHOULDER | A
        );
        // Shift does not confirm inside the wheel.
        assert_eq!(
            run_wheel(&[ks(0x09), ks(0x10)], 0, 0, None).0,
            LEFT_SHOULDER
        );
        // Quick consumables: X -> Health (X), G -> Adrenaline (Y).
        assert_eq!(
            run_wheel(&[ks(0x09), ks(b'X')], 0, 0, None).0,
            LEFT_SHOULDER | X
        );
        assert_eq!(
            run_wheel(&[ks(0x09), ks(b'G')], 0, 0, None).0,
            LEFT_SHOULDER | Y
        );

        // Visible radial cursor math: center deadzone, 4 cardinal directions, Y-up inversion, clamp.
        assert_eq!(
            compute_wheel_cursor_stick(1280, 720, 2560, 1440),
            (0.0, 0.0)
        );
        assert_eq!(
            compute_wheel_cursor_stick(1290, 725, 2560, 1440),
            (0.0, 0.0)
        );
        assert_eq!(compute_wheel_cursor_stick(0, 0, 0, 0), (0.0, 0.0));
        let (ux, uy) = compute_wheel_cursor_stick(1280, 400, 2560, 1440);
        assert!(ux.abs() < 1e-5 && (uy - 1.0).abs() < 1e-5, "up=({ux},{uy})");
        let (dx, dy) = compute_wheel_cursor_stick(1280, 1100, 2560, 1440);
        assert!(
            dx.abs() < 1e-5 && (dy + 1.0).abs() < 1e-5,
            "down=({dx},{dy})"
        );
        let (rx, ry) = compute_wheel_cursor_stick(1700, 720, 2560, 1440);
        assert!(
            (rx - 1.0).abs() < 1e-5 && ry.abs() < 1e-5,
            "right=({rx},{ry})"
        );
        let (lx, ly) = compute_wheel_cursor_stick(800, 720, 2560, 1440);
        assert!(
            (lx + 1.0).abs() < 1e-5 && ly.abs() < 1e-5,
            "left=({lx},{ly})"
        );
        // Just outside deadzone instantly clears RAGE's radial deadzone (>= 0.35).
        let (mx, my) = compute_wheel_cursor_stick(1330, 720, 2560, 1440);
        assert!(mx >= 0.35 && mx < 0.7 && my.abs() < 1e-5, "mid=({mx},{my})");
    }

    #[test]
    fn pc_native_vehicle_and_pilot_aircraft_defaults_match_gta_v_pc() {
        let def = default_bindings();
        // Driving binds (default-ON keyboard driving): E horn, H headlights, Q radio, X duck, Tab switch weapon, F exit, C look behind, R/V cinematic cam.
        let drv = |vk: u8| eval_buttons(&def, &[ks(vk)], 0, true, false, true);
        assert_eq!(drv(0x20), A); // Space -> Handbrake
        assert_eq!(drv(b'F'), Y); // F -> Enter / Exit
        assert_eq!(drv(b'E'), LEFT_STICK); // E -> Horn
        assert_eq!(drv(b'H'), RIGHT); // H -> Headlights (D-Pad Right)
        assert_eq!(drv(b'Q'), LEFT); // Q -> Radio / Vehicle Wheel
        assert_eq!(drv(b'X'), A); // X -> Duck in Vehicle
        assert_eq!(drv(0x09), X); // Tab -> Switch Drive-By Weapon
        assert_eq!(drv(b'C'), RIGHT_STICK); // C -> Look Behind
        assert_eq!(drv(b'R'), B); // R -> Cinematic Camera
        assert_eq!(drv(b'V'), B); // V -> Cinematic Camera (never opens Map!)

        // Holding X to duck in driver seat must NOT floor the gas pedal (RT stays 0).
        let (mut pad, mut lt, mut rt, mut ly) = (0u32, 0.0, 0.0, 0.0);
        apply_driving_overrides(
            &def,
            &[ks(b'X')],
            0,
            false,
            false,
            &mut pad,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(rt, 0.0);
        // W / S still drive gas (RT) / brake (LT) cleanly.
        apply_driving_overrides(
            &def,
            &[ks(b'W')],
            0,
            false,
            false,
            &mut pad,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(rt, 1.0);
        apply_driving_overrides(
            &def,
            &[ks(b'S')],
            0,
            false,
            false,
            &mut pad,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(lt, 1.0);

        // Pilot-seat GTA V PC Aircraft controls: W/S throttle, A/D yaw, Num8/5 & Arrows pitch, Num4/6 & Arrows roll, G gear, Space/LMB fire.
        assert_eq!(
            eval_pilot_sample(&def, &[ks(b'W')], 0),
            (0, 0.0, 1.0, 0.0, 0.0)
        );
        assert_eq!(
            eval_pilot_sample(&def, &[ks(b'S')], 0),
            (0, 1.0, 0.0, 0.0, 0.0)
        );
        assert_eq!(
            eval_pilot_sample(&def, &[ks(b'A')], 0),
            (X, 0.0, 0.0, 0.0, 0.0)
        );
        assert_eq!(
            eval_pilot_sample(&def, &[ks(b'D')], 0),
            (B, 0.0, 0.0, 0.0, 0.0)
        );
        assert_eq!(
            eval_pilot_sample(&def, &[ks(0x68)], 0),
            (0, 0.0, 0.0, 0.0, 1.0)
        );
        assert_eq!(
            eval_pilot_sample(&def, &[ks(0x26)], 0),
            (0, 0.0, 0.0, 0.0, 1.0)
        );
        assert_eq!(
            eval_pilot_sample(&def, &[ks(0x65)], 0),
            (0, 0.0, 0.0, 0.0, -1.0)
        );
        assert_eq!(
            eval_pilot_sample(&def, &[ks(0x28)], 0),
            (0, 0.0, 0.0, 0.0, -1.0)
        );
        assert_eq!(
            eval_pilot_sample(&def, &[ks(0x64)], 0),
            (0, 0.0, 0.0, -1.0, 0.0)
        );
        assert_eq!(
            eval_pilot_sample(&def, &[ks(0x25)], 0),
            (0, 0.0, 0.0, -1.0, 0.0)
        );
        assert_eq!(
            eval_pilot_sample(&def, &[ks(0x66)], 0),
            (0, 0.0, 0.0, 1.0, 0.0)
        );
        assert_eq!(
            eval_pilot_sample(&def, &[ks(0x27)], 0),
            (0, 0.0, 0.0, 1.0, 0.0)
        );
        assert_eq!(
            eval_pilot_sample(&def, &[ks(b'G')], 0),
            (LEFT_STICK, 0.0, 0.0, 0.0, 0.0)
        );
        assert_eq!(
            eval_pilot_sample(&def, &[ks(0x20)], 0),
            (RIGHT_SHOULDER, 0.0, 0.0, 0.0, 0.0)
        );
        assert_eq!(
            eval_pilot_sample(&def, &[], MB_LEFT),
            (RIGHT_SHOULDER, 0.0, 0.0, 0.0, 0.0)
        );
    }

    #[test]
    fn native_pc_menu_navigation_kills_shift_confirm_and_r_back_with_esc_debounce() {
        let def = default_bindings();

        // Pause / Shop / Frontend menu (`map_open = false`):
        assert_eq!(
            eval_menu_pad(&def, &[ks(0x0D)], 0, false, false),
            (A, 0.0, 0.0)
        ); // Enter -> A
        assert_eq!(
            eval_menu_pad(&def, &[ks(0x20)], 0, false, false),
            (A, 0.0, 0.0)
        ); // Space -> A
        assert_eq!(
            eval_menu_pad(&def, &[ks(0x1B)], 0, false, false),
            (B, 0.0, 0.0)
        ); // Esc -> B
        assert_eq!(
            eval_menu_pad(&def, &[ks(0x1B)], 0, false, true),
            (0, 0.0, 0.0)
        ); // Esc suppressed on entry
        assert_eq!(
            eval_menu_pad(&def, &[ks(0x08)], 0, false, false),
            (B, 0.0, 0.0)
        ); // Backspace -> B
        assert_eq!(
            eval_menu_pad(&def, &[], MB_RIGHT, false, false),
            (B, 0.0, 0.0)
        ); // RMB -> B
        assert_eq!(
            eval_menu_pad(&def, &[ks(b'Q')], 0, false, false),
            (LEFT_SHOULDER, 0.0, 0.0)
        ); // Q -> Prev Tab
        assert_eq!(
            eval_menu_pad(&def, &[ks(b'E')], 0, false, false),
            (RIGHT_SHOULDER, 0.0, 0.0)
        ); // E -> Next Tab
        assert_eq!(
            eval_menu_pad(&def, &[ks(b'F')], 0, false, false),
            (X, 0.0, 0.0)
        ); // F -> X
        assert_eq!(
            eval_menu_pad(&def, &[ks(b'R')], 0, false, false),
            (Y, 0.0, 0.0)
        ); // R -> Y (never Back!)
        assert_eq!(
            eval_menu_pad(&def, &[ks(0x09)], 0, false, false),
            (VIEW, 0.0, 0.0)
        ); // Tab -> VIEW
        assert_eq!(
            eval_menu_pad(&def, &[ks(0x10)], 0, false, false),
            (0, 0.0, 0.0)
        ); // Shift never confirms!
        // WASD & Arrows navigate via D-Pad without double-stepping Left Stick.
        assert_eq!(
            eval_menu_pad(&def, &[ks(b'W')], 0, false, false),
            (UP, 0.0, 0.0)
        );
        assert_eq!(
            eval_menu_pad(&def, &[ks(b'S')], 0, false, false),
            (DOWN, 0.0, 0.0)
        );
        assert_eq!(
            eval_menu_pad(&def, &[ks(b'A')], 0, false, false),
            (LEFT, 0.0, 0.0)
        );
        assert_eq!(
            eval_menu_pad(&def, &[ks(b'D')], 0, false, false),
            (RIGHT, 0.0, 0.0)
        );
        assert_eq!(
            eval_menu_pad(&def, &[ks(0x26)], 0, false, false),
            (UP, 0.0, 0.0)
        );

        // World Map (`map_open = true`): WASD pans via left stick, RMB yields to mapmouse, Q/E switch tabs.
        assert_eq!(
            eval_menu_pad(&def, &[ks(b'W')], 0, true, false),
            (0, 0.0, 1.0)
        );
        assert_eq!(
            eval_menu_pad(&def, &[ks(b'D')], 0, true, false),
            (0, 1.0, 0.0)
        );
        assert_eq!(
            eval_menu_pad(&def, &[], MB_RIGHT, true, false),
            (0, 0.0, 0.0)
        );
        assert_eq!(
            eval_menu_pad(&def, &[ks(0x11)], 0, true, false),
            (LEFT_STICK, 0.0, 0.0)
        );
        assert_eq!(
            eval_menu_pad(&def, &[ks(b'C')], 0, true, false),
            (RIGHT_STICK, 0.0, 0.0)
        );

        // MenuEdgeGuard suppresses Esc->B only if Esc was held across menu entry until released.
        let mut guard = MenuEdgeGuard::default();
        assert!(!guard.update(false, true)); // Gameplay: Esc pressed to open Pause
        assert!(guard.update(true, true)); // Menu just opened while Esc still held -> suppress B!
        assert!(guard.update(true, true)); // Still held -> still suppressed
        assert!(!guard.update(true, false)); // Released inside menu
        assert!(!guard.update(true, true)); // Pressed again inside menu -> allowed to close via B!
    }

    #[test]
    fn controls_ini_v1_modern_migrates_cleanly_while_preserving_v2_and_custom() {
        // Exact user v1 `controls.ini` shape (`profile = modern`, legacy `keyboard_driving = 0`, no schema version).
        let user_v1 = parse_ini_text(
            "input_mode = auto\nprompts = auto\nkeyboard_driving = 0\nvehicle_auto_center = auto\nprofile = modern\n",
        );
        let prof = infer_profile(&user_v1);
        assert_eq!(prof, Profile::Modern);
        let v1_ver = IniConfigView(&user_v1).schema_version();
        assert_eq!(v1_ver, 1);
        assert!(resolve_modern_default_flag(
            &user_v1,
            "keyboard_driving",
            None,
            prof,
            v1_ver,
            true
        ));
        assert!(resolve_modern_default_flag(
            &user_v1,
            "lmb_melee",
            None,
            prof,
            v1_ver,
            true
        ));

        // Explicit v2 opt-out (`config_version = 2`, `keyboard_driving = 0`) is respected forever.
        let user_v2_off = parse_ini_text(
            "config_version = 2\nprofile = modern\nkeyboard_driving = 0\nlmb_melee = 0\n",
        );
        let v2_ver = IniConfigView(&user_v2_off).schema_version();
        assert_eq!(v2_ver, 2);
        assert!(!resolve_modern_default_flag(
            &user_v2_off,
            "keyboard_driving",
            None,
            Profile::Modern,
            v2_ver,
            true
        ));
        assert!(!resolve_modern_default_flag(
            &user_v2_off,
            "lmb_melee",
            None,
            Profile::Modern,
            v2_ver,
            true
        ));

        // Custom profile preserves explicit v1 flags & custom keys untouched.
        let custom_v1 = parse_ini_text("sprint = Ctrl\nkeyboard_driving = 0\n");
        assert_eq!(infer_profile(&custom_v1), Profile::Custom);
        assert!(!resolve_modern_default_flag(
            &custom_v1,
            "keyboard_driving",
            None,
            Profile::Custom,
            1,
            true
        ));

        // Legacy v1 `reset_defaults()` file (explicit `focus = CapsLock`, `menu = Esc`) upgrades to Modern v2.
        let mut legacy_reset =
            parse_ini_text("profile = modern\nfocus = CapsLock\nmenu = Esc\njump = Space\n");
        assert_eq!(infer_profile(&legacy_reset), Profile::Modern);
        let mut raw = "profile = modern\nfocus = CapsLock\nmenu = Esc\njump = Space\n".to_owned();
        upgrade_legacy_v1_modern_entries(&mut legacy_reset, &mut raw);
        let upgraded = build_bindings(&legacy_reset);
        assert_eq!(upgraded.focus_vks, vec![0x14, 0x04]);
        assert!(upgraded.buttons.contains(&(b'P', MENU)));

        // Generated default_controls_ini_text includes config_version = 2 and default-ON flags.
        let generated = parse_ini_text(&default_controls_ini_text());
        assert_eq!(
            generated.get("config_version").map(String::as_str),
            Some("2")
        );
        assert_eq!(
            generated.get("keyboard_driving").map(String::as_str),
            Some("1")
        );
        assert_eq!(generated.get("lmb_melee").map(String::as_str), Some("1"));
        assert_eq!(generated.get("horn").map(String::as_str), Some("E"));
        assert_eq!(generated.get("headlights").map(String::as_str), Some("H"));
        assert_eq!(generated.get("radio_wheel").map(String::as_str), Some("Q"));
        assert_eq!(generated.get("duck").map(String::as_str), Some("X"));
        assert_eq!(infer_profile(&generated), Profile::Modern);
    }

    #[test]
    fn six_prompt_contexts_match_active_bindings_across_profiles_and_driving_modes() {
        use pegasus_core::pad::PadControl as Pad;
        let modern = default_bindings();

        // 1. OnFoot (Modern PC Native): actual on-foot binds (A=Shift, B=R, LB=Tab, RB=Q, D-Right=E).
        let on_foot = bound_keys_for_context_of(&modern, true, PromptContext::OnFoot);
        assert_eq!(keys_of(&on_foot, Pad::LeftShoulder)[0], 0x09); // Tab
        assert_eq!(keys_of(&on_foot, Pad::RightShoulder)[0], b'Q');
        assert_eq!(keys_of(&on_foot, Pad::A)[0], 0x10); // Shift
        assert_eq!(keys_of(&on_foot, Pad::X)[0], 0x20); // Space
        assert_eq!(keys_of(&on_foot, Pad::B)[0], b'R');
        assert_eq!(keys_of(&on_foot, Pad::Y)[0], b'F');
        assert_eq!(keys_of(&on_foot, Pad::View)[0], b'M');
        assert_eq!(keys_of(&on_foot, Pad::LeftStick)[0], 0x11); // Ctrl
        assert_eq!(keys_of(&on_foot, Pad::RightStick)[0], b'C');
        assert_eq!(keys_of(&on_foot, Pad::Right)[0], b'E');
        assert_eq!(keys_of(&on_foot, Pad::RightTrigger)[0], 0x01); // LMB
        assert_eq!(keys_of(&on_foot, Pad::LeftTrigger)[0], 0x02); // RMB

        // 2. Menu (Pause / Frontend / Map / Shop): LB=Q, RB=E, A=Enter, B=Esc, X=F, Y=R.
        let menu = bound_keys_for_context_of(&modern, true, PromptContext::Menu);
        assert_eq!(keys_of(&menu, Pad::LeftShoulder)[0], b'Q');
        assert_eq!(keys_of(&menu, Pad::RightShoulder)[0], b'E');
        assert_eq!(keys_of(&menu, Pad::A)[0], 0x0D); // Enter
        assert_eq!(keys_of(&menu, Pad::B)[0], 0x1B); // Esc
        assert_eq!(keys_of(&menu, Pad::X)[0], b'F');
        assert_eq!(keys_of(&menu, Pad::Y)[0], b'R');
        assert_eq!(keys_of(&menu, Pad::View)[0], b'M');
        assert_eq!(keys_of(&menu, Pad::LeftStick)[0], 0x11); // Ctrl
        assert_eq!(keys_of(&menu, Pad::RightStick)[0], b'C');

        // 3. Wheel (Tab Radial Weapon/Item Wheel): LB=Tab, RB=R, D-Left=Q, D-Right=E, A=LMB, X=X, Y=G.
        let wheel = bound_keys_for_context_of(&modern, true, PromptContext::Wheel);
        assert_eq!(keys_of(&wheel, Pad::LeftShoulder)[0], 0x09); // Tab
        assert_eq!(keys_of(&wheel, Pad::RightShoulder)[0], b'R');
        assert_eq!(keys_of(&wheel, Pad::Left)[0], b'Q');
        assert_eq!(keys_of(&wheel, Pad::Right)[0], b'E');
        assert_eq!(keys_of(&wheel, Pad::A)[0], 0x01); // LMB
        assert_eq!(keys_of(&wheel, Pad::X)[0], b'X');
        assert_eq!(keys_of(&wheel, Pad::Y)[0], b'G');

        // 4. LockOn (RMB Unarmed Lock-On): X=E, B=F, Y=R, A=Q, RB=G, D-Right=H.
        let lock_on = bound_keys_for_context_of(&modern, true, PromptContext::LockOn);
        assert_eq!(keys_of(&lock_on, Pad::X)[0], b'E');
        assert_eq!(keys_of(&lock_on, Pad::B)[0], b'F');
        assert_eq!(keys_of(&lock_on, Pad::Y)[0], b'R');
        assert_eq!(keys_of(&lock_on, Pad::A)[0], b'Q');
        assert_eq!(keys_of(&lock_on, Pad::RightShoulder)[0], b'G');
        assert_eq!(keys_of(&lock_on, Pad::Right)[0], b'H');

        // 5. Vehicle (keyboard_driving = true): RT=W, LT=S, A=Space, Y=F, LS=E, D-Right=H, D-Left=Q, RB=LMB, X=Tab, B=V, RS=C.
        let veh = bound_keys_for_context_of(&modern, true, PromptContext::Vehicle);
        assert_eq!(keys_of(&veh, Pad::RightTrigger)[0], b'W');
        assert_eq!(keys_of(&veh, Pad::LeftTrigger)[0], b'S');
        assert_eq!(keys_of(&veh, Pad::A)[0], 0x20); // Space (handbrake)
        assert_eq!(keys_of(&veh, Pad::Y)[0], b'F');
        assert_eq!(keys_of(&veh, Pad::LeftStick)[0], b'E'); // Horn
        assert_eq!(keys_of(&veh, Pad::Right)[0], b'H'); // Headlights
        assert_eq!(keys_of(&veh, Pad::Left)[0], b'Q'); // Radio
        assert_eq!(keys_of(&veh, Pad::RightShoulder)[0], 0x01); // LMB drive-by fire
        assert_eq!(keys_of(&veh, Pad::X)[0], 0x09); // Tab switch drive-by weapon
        assert_eq!(keys_of(&veh, Pad::B)[0], b'V'); // Cinematic cam
        assert_eq!(keys_of(&veh, Pad::RightStick)[0], b'C');

        // When keyboard_driving is disabled, Vehicle falls back accurately to OnFoot triggers/binds.
        let veh_off = bound_keys_for_context_of(&modern, false, PromptContext::Vehicle);
        assert_eq!(keys_of(&veh_off, Pad::RightTrigger)[0], 0x01); // LMB
        assert_eq!(keys_of(&veh_off, Pad::LeftTrigger)[0], 0x02); // RMB
        assert_eq!(keys_of(&veh_off, Pad::A)[0], 0x10); // Shift

        // 6. Aircraft (pilot seat): RT=W, LT=S, X=A, B=D, LS=G, RB=LMB.
        let air = bound_keys_for_context_of(&modern, true, PromptContext::Aircraft);
        assert_eq!(keys_of(&air, Pad::RightTrigger)[0], b'W');
        assert_eq!(keys_of(&air, Pad::LeftTrigger)[0], b'S');
        assert_eq!(keys_of(&air, Pad::X)[0], b'A');
        assert_eq!(keys_of(&air, Pad::B)[0], b'D');
        assert_eq!(keys_of(&air, Pad::LeftStick)[0], b'G');
        assert_eq!(keys_of(&air, Pad::RightShoulder)[0], 0x01); // LMB

        // Classic PC profile reflects Classic binds (e.g., A=Space on foot, Horn=G in vehicle, custom wheel LB).
        let classic = build_bindings(&preset_map(Profile::Classic));
        let classic_foot = bound_keys_for_context_of(&classic, false, PromptContext::OnFoot);
        assert_eq!(keys_of(&classic_foot, Pad::A)[0], 0x20); // Space in Classic
        let classic_veh = bound_keys_for_context_of(&classic, true, PromptContext::Vehicle);
        assert_eq!(keys_of(&classic_veh, Pad::LeftStick)[0], b'G'); // Classic horn = G

        // Custom weapon_wheel rebind updates Wheel LB dynamically while keeping RB=R.
        let custom = build_bindings(&parse_ini_text("weapon_wheel = V\n"));
        let custom_wheel = bound_keys_for_context_of(&custom, true, PromptContext::Wheel);
        assert_eq!(keys_of(&custom_wheel, Pad::LeftShoulder)[0], b'V');
        assert_eq!(keys_of(&custom_wheel, Pad::RightShoulder)[0], b'R');

        // Precedence check: Menu > Wheel > Aircraft > Vehicle > LockOn > OnFoot.
        assert_eq!(
            resolve_prompt_context(true, true, true, true, true),
            PromptContext::Menu
        );
        assert_eq!(
            resolve_prompt_context(false, true, true, true, true),
            PromptContext::Wheel
        );
        assert_eq!(
            resolve_prompt_context(false, false, true, true, true),
            PromptContext::Aircraft
        );
        assert_eq!(
            resolve_prompt_context(false, false, false, true, true),
            PromptContext::Vehicle
        );
        assert_eq!(
            resolve_prompt_context(false, false, false, false, true),
            PromptContext::LockOn
        );
        assert_eq!(
            resolve_prompt_context(false, false, false, false, false),
            PromptContext::OnFoot
        );

        // Every PadControl across all 6 contexts in both profiles has at least one printable VK.
        for (binds, kbd_drv) in [(&modern, true), (&classic, false), (&classic, true)] {
            for ctx in PromptContext::ALL {
                let tbl = bound_keys_for_context_of(binds, kbd_drv, ctx);
                for &ctrl in Pad::ALL {
                    assert!(
                        !keys_of(&tbl, ctrl).is_empty(),
                        "{ctx:?} missing key for {ctrl:?}"
                    );
                }
            }
        }
    }
}
