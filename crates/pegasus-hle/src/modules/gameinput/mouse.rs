//! Full Mouse & Keyboard support for PegasusVI (`PEGASUS_CONTROLS=auto|mnk|pad`)
//! plus interactive mouse cursor & pointer routing for the `F1` Settings Menu.
//!
//! - True 1:1 Direct Raw Mouse Camera (`crate::mousehook`, default on) with live
//!   fallback to velocity-filtered right-stick look (`PEGASUS_MOUSE_CAMERA=stick`)
//! - Native world map mouse (`crate::mapmouse`: cursor tracking, click waypoint,
//!   1:1 drag pan, cursor-pivot wheel zoom, auto cursor show/restore)
//! - Controls profiles (`Modern PC` / `Classic PC` / `Custom`), fully mappable
//!   keyboard + `Mouse1..Mouse5`, 1-button Focus (`LS+RS`), opt-in Walk key,
//!   unarmed LMB melee, separate ADS aiming sensitivity (saved `look_sensitivity`
//!   never scaled), and non-UTF-8 safe `controls.ini` reader/writer
//! - Vehicle controls (`crate::vehicle`): keyboard driving, 1.5 s vehicle camera
//!   auto-center (`on` / `auto` / `off`), cinematic-aware Space handbrake,
//!   in-vehicle horn / radio wheel / headlights, RMB wheel strobe fix, `Alt`
//!   right-stick mouse mode for minigames
//! - Centre-locked 1x1 cursor clip while captured so relative Raw Input never stalls
//!   at window edges, auto release on `F1` menu / world map / focus loss / `Alt+Tab`

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use pegasus_game::prompts::PromptPreference;

use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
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
#[repr(u8)]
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

static RAW_DX: AtomicI32 = AtomicI32::new(0);
static RAW_DY: AtomicI32 = AtomicI32::new(0);
static WHEEL_ACCUM: AtomicI32 = AtomicI32::new(0);
static MOUSE_BUTTONS: AtomicU32 = AtomicU32::new(0);
static CAPTURED: AtomicBool = AtomicBool::new(false);
static WAS_CAPTURED_BEFORE_MENU: AtomicBool = AtomicBool::new(false);
static LAST_HWND: AtomicUsize = AtomicUsize::new(0);
static RAW_INPUT_HWND: Mutex<usize> = Mutex::new(0);
static CAPTURE_HWND: AtomicUsize = AtomicUsize::new(0);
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
/// `lmb_melee` / `PEGASUS_LMB_MELEE` (off by default): on foot and unarmed,
/// LMB also presses X (melee).
static LMB_MELEE: AtomicBool = AtomicBool::new(false);
/// `ads_sensitivity` / `PEGASUS_ADS_SENS` (1.0 by default): look sensitivity
/// multiplier while aiming a weapon on foot (stick and direct camera).
static ADS_SENS_BITS: AtomicU32 = AtomicU32::new(0);
/// Aiming a weapon on foot right now (set by `mnk_pad`, cleared on `discard_motion`).
static ARMED_AIMING: AtomicBool = AtomicBool::new(false);
/// `walk_scale` / `PEGASUS_WALK_SCALE`: left stick length while the walk key is held.
static WALK_SCALE_BITS: AtomicU32 = AtomicU32::new(0);
const DEFAULT_WALK_SCALE: f32 = 0.4;
static VEHICLE_AUTO_CENTER_MODE: AtomicU8 = AtomicU8::new(AutoCenterMode::On as u8);
static KEYBOARD_DRIVING: AtomicBool = AtomicBool::new(false);
/// Capture was released because the world map opened; restored when it closes.
static MAP_RELEASED: AtomicBool = AtomicBool::new(false);
/// True while holding `right_stick_mouse` (default Alt) under direct camera
/// to steer the 360-degree Right Stick with the mouse (minigames).
static RIGHT_STICK_MOUSE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Cached map-open flag updated every 8 ms poll so high-rate `WM_INPUT` avoids
/// re-walking map pointers during gameplay.
static MAP_OPEN_HINT: AtomicBool = AtomicBool::new(false);
static LAST_MAP_POLL_US: AtomicU64 = AtomicU64::new(0);
const MAP_HINT_MAX_AGE_US: u64 = 50_000;
const WM_PEGASUS_SYNC_CURSOR: u32 = 0x8050; // WM_APP + 0x50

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

/// Ordered list of key/mouse bindings editable live in `F1 -> Controls`.
pub(crate) const CONTROLS: &[ControlMeta] = &[
    ControlMeta {
        key: "walk",
        aliases: &[],
        label: "Walk (hold)",
        about: "Hold to walk slowly (shortens left stick to walk_scale, default 0.4). Unbound unless set here or via PEGASUS_WALK_KEY.",
        default_text: "none",
    },
    ControlMeta {
        key: "move_up",
        aliases: &["moveup"],
        label: "Move forward / Gas",
        about: "Move forward on foot, or accelerate in a vehicle when Keyboard Driving is On.",
        default_text: "W",
    },
    ControlMeta {
        key: "move_down",
        aliases: &["movedown"],
        label: "Move backward / Brake",
        about: "Move backward on foot, or brake/reverse in a vehicle when Keyboard Driving is On.",
        default_text: "S",
    },
    ControlMeta {
        key: "move_left",
        aliases: &["moveleft"],
        label: "Move left / Steer left",
        about: "Strafe left on foot, or steer left in a vehicle.",
        default_text: "A",
    },
    ControlMeta {
        key: "move_right",
        aliases: &["moveright"],
        label: "Move right / Steer right",
        about: "Strafe right on foot, or steer right in a vehicle.",
        default_text: "D",
    },
    ControlMeta {
        key: "sprint",
        aliases: &["a"],
        label: "Sprint / Handbrake (A)",
        about: "Xbox A: sprint/jump depending on scheme, confirm in menus.",
        default_text: "Shift",
    },
    ControlMeta {
        key: "jump",
        aliases: &["x", "melee"],
        label: "Jump / Melee (X)",
        about: "Xbox X: jump/climb/melee on foot, switch weapon in vehicles.",
        default_text: "Space",
    },
    ControlMeta {
        key: "reload",
        aliases: &["b"],
        label: "Reload / Cancel (B)",
        about: "Xbox B: reload/crouch/cancel, back in menus.",
        default_text: "R",
    },
    ControlMeta {
        key: "enter_vehicle",
        aliases: &["y"],
        label: "Enter / Hijack (Y)",
        about: "Xbox Y: enter, hijack, or exit vehicles.",
        default_text: "F",
    },
    ControlMeta {
        key: "interact",
        aliases: &[],
        label: "Interact (D-pad Right)",
        about: "Context interact action (also drives D-pad Right).",
        default_text: "E",
    },
    ControlMeta {
        key: "weapon_wheel",
        aliases: &["lb"],
        label: "Weapon wheel (LB)",
        about: "Left bumper: hold to open the weapon/item wheel.",
        default_text: "Tab",
    },
    ControlMeta {
        key: "cover",
        aliases: &["rb"],
        label: "Cover / Car fire (RB)",
        about: "Right bumper: take cover on foot, fire weapon from vehicle.",
        default_text: "Q",
    },
    ControlMeta {
        key: "crouch",
        aliases: &["ls"],
        label: "Crouch / Horn (LS)",
        about: "Left stick click: crouch/stealth/run on foot, horn in vehicles.",
        default_text: "Ctrl",
    },
    ControlMeta {
        key: "look_behind",
        aliases: &["rs"],
        label: "Look behind (RS)",
        about: "Right stick click: look behind you (MMB also triggers RS unless rebound).",
        default_text: "C",
    },
    ControlMeta {
        key: "focus",
        aliases: &[],
        label: "Focus / Special (LS+RS)",
        about: "Presses LS + RS together in one button (CapsLock, Mouse4, Mouse5, or any key).",
        default_text: "CapsLock",
    },
    ControlMeta {
        key: "handbrake",
        aliases: &[],
        label: "Driving handbrake (A)",
        about: "Vehicle handbrake when Keyboard Driving is On (yields to X in Cinematic Camera for Auto Drive).",
        default_text: "Space",
    },
    ControlMeta {
        key: "horn",
        aliases: &[],
        label: "Horn (in vehicle)",
        about: "Hold to sound the horn while driving (presses LS; requires Keyboard Driving). Unbound by default.",
        default_text: "none",
    },
    ControlMeta {
        key: "radio_wheel",
        aliases: &[],
        label: "Radio / Vehicle menu",
        about: "While driving (Keyboard Driving): presses D-pad Left for radio / vehicle menu. Unbound by default.",
        default_text: "none",
    },
    ControlMeta {
        key: "headlights",
        aliases: &[],
        label: "Headlights (in vehicle)",
        about: "While driving (Keyboard Driving): toggles headlights (presses B). Unbound by default.",
        default_text: "none",
    },
    ControlMeta {
        key: "right_stick_mouse",
        aliases: &["rightstickmouse"],
        label: "Mouse -> Right stick",
        about: "Hold in Direct 1:1 mode to steer the 360-degree Right Stick with the mouse (minigames).",
        default_text: "Alt",
    },
    ControlMeta {
        key: "shoot_key",
        aliases: &["rt"],
        label: "Shoot / Trigger (RT)",
        about: "Right Trigger bind (defaults to LMB + X; binding to a mouse button frees LMB).",
        default_text: "X",
    },
    ControlMeta {
        key: "aim_key",
        aliases: &["lt"],
        label: "Aim / Trigger (LT)",
        about: "Left Trigger bind (defaults to RMB + Z; binding to a mouse button frees RMB).",
        default_text: "Z",
    },
    ControlMeta {
        key: "menu",
        aliases: &["start"],
        label: "Pause / Menu (Start)",
        about: "Open the pause menu (Esc opens Pause Menu, or hold for Map; use Open Map to open the World Map directly).",
        default_text: "Esc",
    },
    ControlMeta {
        key: "map",
        aliases: &["open_map", "world_map"],
        label: "Open Map (hold Start)",
        about: "Tap to open the World Map directly (holds Start ~550 ms) or close it when already open (default M).",
        default_text: "M",
    },
    ControlMeta {
        key: "view",
        aliases: &["back", "select"],
        label: "Camera / View (Back)",
        about: "Cycle camera distance or view mode.",
        default_text: "V",
    },
    ControlMeta {
        key: "dpad_up",
        aliases: &["dpadup"],
        label: "D-pad Up (Phone)",
        about: "D-pad Up: phone / menu up.",
        default_text: "Up",
    },
    ControlMeta {
        key: "dpad_down",
        aliases: &["dpaddown"],
        label: "D-pad Down",
        about: "D-pad Down: character switch / menu down.",
        default_text: "Down",
    },
    ControlMeta {
        key: "dpad_left",
        aliases: &["dpadleft"],
        label: "D-pad Left",
        about: "D-pad Left: context action / menu left.",
        default_text: "Left",
    },
    ControlMeta {
        key: "dpad_right",
        aliases: &["dpadright"],
        label: "D-pad Right",
        about: "D-pad Right: interact / menu right.",
        default_text: "Right",
    },
    ControlMeta {
        key: "left_stick_drag",
        aliases: &[],
        label: "Puzzle drag: left stick (hold)",
        about: "Hold to drag the left stick with the mouse for puzzles (Classic PC: Mouse4).",
        default_text: "none",
    },
    ControlMeta {
        key: "right_stick_drag",
        aliases: &[],
        label: "Puzzle drag: right stick (hold)",
        about: "Hold to drag the right stick with the mouse for lock/dial puzzles (Classic PC: Mouse5).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_throttle_up",
        aliases: &[],
        label: "Aircraft: throttle up / climb",
        about: "Pilot seat only: throttle up / helicopter climb (RT; Classic PC: Num+).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_throttle_down",
        aliases: &[],
        label: "Aircraft: throttle down / descend",
        about: "Pilot seat only: brake / helicopter descend (LT; Classic PC: Num-).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_yaw_left",
        aliases: &[],
        label: "Aircraft: yaw left (X)",
        about: "Pilot seat only: yaw / rudder left (X; Classic PC: Q, Num7).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_yaw_right",
        aliases: &[],
        label: "Aircraft: yaw right (B)",
        about: "Pilot seat only: yaw / rudder right (B; Classic PC: E, Num9).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_pitch_down",
        aliases: &[],
        label: "Aircraft: pitch forward (nose down)",
        about: "Pilot seat only: pitch nose down (LS up; Classic PC: W, Num8).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_pitch_up",
        aliases: &[],
        label: "Aircraft: pitch back (nose up)",
        about: "Pilot seat only: pitch nose up / climb (LS down; Classic PC: S, Num5).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_roll_left",
        aliases: &[],
        label: "Aircraft: roll left",
        about: "Pilot seat only: roll left (LS left; Classic PC: A, Num4).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_roll_right",
        aliases: &[],
        label: "Aircraft: roll right",
        about: "Pilot seat only: roll right (LS right; Classic PC: D, Num6).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_fire",
        aliases: &[],
        label: "Aircraft: fire (RB)",
        about: "Pilot seat only: fire aircraft weapons (RB; Classic PC: Space, Num0).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_gear",
        aliases: &[],
        label: "Aircraft: landing gear (L3)",
        about: "Pilot seat only: toggle landing gear (L3; Classic PC: G).",
        default_text: "none",
    },
];

/// The keys that fly an aircraft from the pilot's seat (`flight_*`,
/// `flight_gear` in `controls.ini`). All unbound by default (the Modern PC
/// profile): mouse & keyboard then flies as before, through the on-foot keys.
#[derive(Clone, Debug, Default, PartialEq)]
struct FlightBinds {
    throttle_up: Vec<u8>,
    throttle_down: Vec<u8>,
    yaw_left: Vec<u8>,
    yaw_right: Vec<u8>,
    pitch_down: Vec<u8>,
    pitch_up: Vec<u8>,
    roll_left: Vec<u8>,
    roll_right: Vec<u8>,
    fire: Vec<u8>,
    gear: Vec<u8>,
}

impl FlightBinds {
    fn all(&self) -> impl Iterator<Item = u8> + '_ {
        [
            &self.throttle_up,
            &self.throttle_down,
            &self.yaw_left,
            &self.yaw_right,
            &self.pitch_down,
            &self.pitch_up,
            &self.roll_left,
            &self.roll_right,
            &self.fire,
            &self.gear,
        ]
        .into_iter()
        .flatten()
        .copied()
    }

    /// Any flight key is bound: only then is the pilot's seat read and flown.
    fn any(&self) -> bool {
        self.all().next().is_some()
    }

    fn claims(&self, vk: u8) -> bool {
        self.all().any(|k| k == vk)
    }
}

const MB_LEFT: u32 = 1 << 0;
const MB_RIGHT: u32 = 1 << 1;
const MB_MIDDLE: u32 = 1 << 2;
const MB_X1: u32 = 1 << 3;
const MB_X2: u32 = 1 << 4;

#[derive(Clone, Debug, PartialEq)]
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
    walk_vks: Vec<u8>,
    horn_vks: Vec<u8>,
    radio_vks: Vec<u8>,
    headlights_vks: Vec<u8>,
    /// Held: the mouse places the left / right stick (puzzle drag). None by default.
    left_drag_vks: Vec<u8>,
    right_drag_vks: Vec<u8>,
    /// Pilot-seat keys. None by default.
    flight: FlightBinds,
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
        "NUMMULTIPLY" | "NUMPADMULTIPLY" | "NUM*" => Some(0x6A),
        "NUMADD" | "NUMPADADD" | "NUMPLUS" | "NUM+" => Some(0x6B),
        "NUMSUBTRACT" | "NUMPADSUBTRACT" | "NUMMINUS" | "NUM-" => Some(0x6D),
        "NUMDECIMAL" | "NUMPADDECIMAL" | "NUM." => Some(0x6E),
        "NUMDIVIDE" | "NUMPADDIVIDE" | "NUM/" => Some(0x6F),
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
        _ => None,
    }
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
        0x6A => "NumMultiply".to_owned(),
        0x6B => "NumAdd".to_owned(),
        0x6D => "NumSubtract".to_owned(),
        0x6E => "NumDecimal".to_owned(),
        0x6F => "NumDivide".to_owned(),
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
    std::fs::read(path).ok().map(|bytes| decode_controls(&bytes))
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
        0x10 => keys.iter().any(|k| matches!(k.virtual_key, 0x10 | 0xA0 | 0xA1)),
        0x11 => keys.iter().any(|k| matches!(k.virtual_key, 0x11 | 0xA2 | 0xA3)),
        0x12 => keys.iter().any(|k| matches!(k.virtual_key, 0x12 | 0xA4 | 0xA5)),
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
        return std::env::temp_dir().join(format!("pegasus_test_controls_{}.ini", std::process::id()));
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
            if bin
                .file_name()
                .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
                && let Some(root) = bin.parent()
            {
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
    if out.is_empty() {
        vec![b'M']
    } else {
        out
    }
}

fn build_bindings(custom: &HashMap<String, String>) -> Bindings {
    let key_for = |names: &[&str], default: u8| -> Vec<u8> {
        for &name in names {
            if let Some(raw) = custom.get(name) {
                let trimmed = raw.trim();
                if trimmed.eq_ignore_ascii_case("none")
                    || trimmed.eq_ignore_ascii_case("unbound")
                {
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
        vec![default]
    };

    let mut buttons: Vec<(u8, u32)> = Vec::new();
    let mut push_bind = |names: &[&str], default: u8, bit: u32| {
        for vk in key_for(names, default) {
            buttons.push((vk, bit));
        }
    };
    push_bind(&["menu", "start"], 0x1B, MENU);
    push_bind(&["pause"], b'P', MENU);
    push_bind(&["view", "back", "select"], b'V', VIEW);
    push_bind(&["a", "sprint"], 0x10, A);
    push_bind(&["confirm"], 0x0D, A);
    push_bind(&["x", "jump"], 0x20, X);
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
    // `melee`: additional keys for X beside `jump`'s, none by default (#990).
    for vk in key_for(&["melee"], 0) {
        if vk != 0 {
            buttons.push((vk, X));
        }
    }
    buttons.push((b'1', UP));
    buttons.push((b'2', DOWN));
    buttons.push((b'3', LEFT));
    buttons.push((b'4', RIGHT));

    let single_key = |names: &[&str], default: u8| -> u8 {
        for &name in names {
            if let Some(raw) = custom.get(name) {
                let trimmed = raw.trim();
                if trimmed.eq_ignore_ascii_case("none")
                    || trimmed.eq_ignore_ascii_case("unbound")
                {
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
        key_for(names, 0).into_iter().filter(|&vk| vk != 0).collect()
    };

    Bindings {
        buttons,
        focus_vks: key_for(&["focus"], 0x14),
        left_trigger_vk: single_key(&["lt", "aim_key"], b'Z'),
        right_trigger_vk: single_key(&["rt", "shoot_key"], b'X'),
        move_up: single_key(&["moveup", "move_up"], b'W'),
        move_down: single_key(&["movedown", "move_down"], b'S'),
        move_left: single_key(&["moveleft", "move_left"], b'A'),
        move_right: single_key(&["moveright", "move_right"], b'D'),
        handbrake_vk: single_key(&["handbrake"], 0x20),
        right_stick_mouse_vk: single_key(&["rightstickmouse", "right_stick_mouse"], 0x12),
        map_vks: map_keys(custom),
        walk_vks: walk_keys(custom),
        horn_vks: optional_keys(&["horn"]),
        radio_vks: optional_keys(&["radio_wheel"]),
        headlights_vks: optional_keys(&["headlights"]),
        left_drag_vks: optional_keys(&["left_stick_drag"]),
        right_drag_vks: optional_keys(&["right_stick_drag"]),
        flight: FlightBinds {
            throttle_up: optional_keys(&["flight_throttle_up", "flightthrottleup"]),
            throttle_down: optional_keys(&["flight_throttle_down", "flightthrottledown"]),
            yaw_left: optional_keys(&["flight_yaw_left", "flightyawleft"]),
            yaw_right: optional_keys(&["flight_yaw_right", "flightyawright"]),
            pitch_down: optional_keys(&["flight_pitch_down", "flightpitchdown"]),
            pitch_up: optional_keys(&["flight_pitch_up", "flightpitchup"]),
            roll_left: optional_keys(&["flight_roll_left", "flightrollleft"]),
            roll_right: optional_keys(&["flight_roll_right", "flightrollright"]),
            fire: optional_keys(&["flight_fire", "flightfire"]),
            gear: optional_keys(&["flight_gear", "flightgear"]),
        },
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
            out_lines.push("; Mouse & Keyboard controls for PegasusVI (editable live via F1 -> Controls)".to_owned());
        }
        out_lines.push(format!("{key} = {value}"));
    }
    let mut joined = out_lines.join(eol);
    joined.push_str(eol);
    joined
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
    VEHICLE_AUTO_CENTER_MODE.store(s.vehicle_auto_center as u8, Ordering::Relaxed);
    crate::vehicle::set_auto_center_mode(s.vehicle_auto_center);
    KEYBOARD_DRIVING.store(s.keyboard_driving, Ordering::Relaxed);
    crate::vehicle::set_keyboard_driving(s.keyboard_driving);
    pegasus_game::prompts::use_bound_keys(bound_keys_of(&s.bindings));
    CONFIG_REV.fetch_add(1, Ordering::Release);
    STORE_INIT.store(true, Ordering::Release);
}

fn store() -> &'static Mutex<LiveStore> {
    static STORE: OnceLock<Mutex<LiveStore>> = OnceLock::new();
    STORE.get_or_init(|| {
        let on_off = |v: &str| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        let env_f32 = |name: &str| {
            pegasus_core::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
        };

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
                    path = %path.display(),
                    entries = custom.len(),
                    "loaded custom controls.ini"
                );
                break;
            }
        }

        // Input mode: PEGASUS_CONTROLS > controls.ini `input_mode` > legacy `enabled` > Auto.
        let input_mode = pegasus_core::env::var("PEGASUS_CONTROLS")
            .ok()
            .and_then(|v| ControlsMode::parse(&v))
            .or_else(|| custom.get("input_mode").and_then(|v| ControlsMode::parse(v)))
            .or_else(|| {
                custom.get("enabled").map(|v| {
                    if on_off(v) {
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
            .map(|v| !(v.trim() == "0" || v.trim().eq_ignore_ascii_case("off") || v.trim().eq_ignore_ascii_case("false")))
            .or_else(|| {
                custom
                    .get("map_mouse")
                    .map(|v| !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")))
            })
            .unwrap_or(true);

        // Prompt preference: PEGASUS_PROMPTS > controls.ini `prompts` > Auto.
        let prompt_pref = pegasus_core::env::var("PEGASUS_PROMPTS")
            .ok()
            .and_then(|v| PromptPreference::parse(&v))
            .or_else(|| custom.get("prompts").and_then(|v| PromptPreference::parse(v)))
            .unwrap_or(PromptPreference::Auto);

        let sens = custom
            .get("sensitivity")
            .or_else(|| custom.get("mouse_sensitivity"))
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.01)
            .or_else(|| env_f32("PEGASUS_MOUSE_SENS").filter(|v| *v > 0.05))
            .unwrap_or(1.0)
            .clamp(MIN_SENS, MAX_SENS);

        let ads_sens = custom
            .get("ads_sensitivity")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .or_else(|| env_f32("PEGASUS_ADS_SENS"))
            .unwrap_or(1.0)
            .clamp(MIN_ADS_SENS, MAX_ADS_SENS);

        let invert_y = custom
            .get("invert_y")
            .map(|v| on_off(v))
            .unwrap_or_else(|| pegasus_core::env::var("PEGASUS_MOUSE_INVERT_Y").is_ok_and(|v| on_off(v.trim())));

        let wheel_invert = custom
            .get("wheel_invert")
            .map(|v| on_off(v))
            .unwrap_or_else(|| pegasus_core::env::var("PEGASUS_WHEEL_SCROLL_INVERT").is_ok_and(|v| on_off(v.trim())));

        let vehicle_auto_center = custom
            .get("vehicle_auto_center")
            .and_then(|v| AutoCenterMode::parse(v))
            .or_else(|| {
                pegasus_core::env::var("PEGASUS_VEHICLE_AUTO_CENTER")
                    .ok()
                    .and_then(|v| AutoCenterMode::parse(&v))
            })
            .unwrap_or(AutoCenterMode::On);

        let keyboard_driving = custom
            .get("keyboard_driving")
            .map(|v| on_off(v))
            .unwrap_or_else(|| pegasus_core::env::var("PEGASUS_KEYBOARD_DRIVING").is_ok_and(|v| on_off(v.trim())));

        let lmb_melee = custom
            .get("lmb_melee")
            .map(|v| on_off(v))
            .unwrap_or_else(|| pegasus_core::env::var("PEGASUS_LMB_MELEE").is_ok_and(|v| on_off(v.trim())));

        let walk_scale = custom
            .get("walk_scale")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .or_else(|| env_f32("PEGASUS_WALK_SCALE"))
            .unwrap_or(DEFAULT_WALK_SCALE)
            .clamp(0.1, 0.95);
        let flight_mouse = custom
            .get("flight_mouse")
            .map(|v| on_off(v))
            .unwrap_or_else(|| pegasus_core::env::var("PEGASUS_FLIGHT_MOUSE").is_ok_and(|v| on_off(v.trim())));
        let drag_range = custom
            .get("stick_drag_range")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .or_else(|| env_f32("PEGASUS_STICK_DRAG_RANGE"))
            .unwrap_or(DEFAULT_DRAG_RANGE)
            .clamp(50.0, 5000.0);
        FLIGHT_MOUSE.store(flight_mouse, Ordering::Relaxed);
        DRAG_RANGE_BITS.store(drag_range.to_bits(), Ordering::Relaxed);
        WALK_SCALE_BITS.store(walk_scale.to_bits(), Ordering::Relaxed);

        let profile = infer_profile(&custom);
        // A profile file from before a preset gained keys: take the new ones
        // (in memory, and in the text written on the next save).
        let filled = with_preset_additions(&custom, profile);
        if filled.len() != custom.len() {
            for &k in PRESET_ADDITIONS {
                if !custom.contains_key(k)
                    && let Some(v) = filled.get(k)
                {
                    raw_text = upsert_ini_key(&raw_text, k, &[], v);
                }
            }
            tracing::info!(
                profile = profile.as_str(),
                added = filled.len() - custom.len(),
                "controls profile: new preset bindings taken (puzzle drag, flight keys)"
            );
            custom = filled;
        }
        let bindings = Arc::new(build_bindings(&custom));
        if bindings.flight.any() || !bindings.left_drag_vks.is_empty() || !bindings.right_drag_vks.is_empty() {
            let names = |vks: &[u8]| vks.iter().map(|&vk| vk_name(vk)).collect::<Vec<_>>();
            tracing::info!(
                left_stick_drag = ?names(&bindings.left_drag_vks),
                right_stick_drag = ?names(&bindings.right_drag_vks),
                stick_drag_range = drag_range,
                flight_keys = bindings.flight.any(),
                flight_mouse,
                "mouse & keyboard: puzzle drag / pilot-seat flight keys"
            );
        }
        tracing::info!(
            input_mode = input_mode.as_str(),
            mouse_camera = if mouse_camera_direct { "direct" } else { "stick" },
            map_mouse,
            prompts = prompt_pref.as_str(),
            sensitivity = sens,
            ads_sensitivity = ads_sens,
            invert_y,
            wheel_invert,
            keyboard_driving,
            vehicle_auto_center = vehicle_auto_center.as_str(),
            lmb_melee,
            binds = bindings.buttons.len(),
            profile = profile.as_str(),
            "mouse & keyboard config ready"
        );

        let live = LiveStore {
            path: loaded_path.unwrap_or_else(default_controls_save_path),
            raw_text,
            entries: custom,
            bindings,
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
        Some(raw) => {
            let trimmed = raw.trim();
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
            let names: Vec<String> = guard.bindings.walk_vks.iter().map(|&vk| vk_name(vk)).collect();
            if names.is_empty() {
                "(unbound)".to_owned()
            } else {
                names.join(", ")
            }
        }
        None if meta.key == "map" => {
            let names: Vec<String> = guard.bindings.map_vks.iter().map(|&vk| vk_name(vk)).collect();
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
    // Added after the profile shipped (see `PRESET_ADDITIONS`): puzzle drag
    // on the mouse's side buttons, and GTA V PC's flight keys (pilot seat only).
    ("left_stick_drag", "MOUSE4"),
    ("right_stick_drag", "MOUSE5"),
    // Aircraft keys (WASD pitch / roll,
    // Q / E yaw, Space fire; LMB / RMB stay the throttle triggers), plus the
    // numpad as GTA V PC has it (NumLock on). No key is bound twice.
    ("flight_throttle_up", "NUMADD"),
    ("flight_throttle_down", "NUMSUBTRACT"),
    ("flight_yaw_left", "Q, NUM7"),
    ("flight_yaw_right", "E, NUM9"),
    ("flight_pitch_down", "W, NUM8"),
    ("flight_pitch_up", "S, NUM5"),
    ("flight_roll_left", "A, NUM4"),
    ("flight_roll_right", "D, NUM6"),
    ("flight_fire", "SPACE, NUM0"),
    ("flight_gear", "G"),
];

/// Preset keys added after `profile = classic` files were already written. A
/// file that names the profile but not these keys is still that profile:
/// the missing keys take the preset's value (filled in at load, so the
/// Classic PC profile picks up new bindings without turning Custom).
const PRESET_ADDITIONS: &[&str] = &[
    "left_stick_drag",
    "right_stick_drag",
    "flight_throttle_up",
    "flight_throttle_down",
    "flight_yaw_left",
    "flight_yaw_right",
    "flight_pitch_down",
    "flight_pitch_up",
    "flight_roll_left",
    "flight_roll_right",
    "flight_fire",
    "flight_gear",
];

/// `entries` with every [`PRESET_ADDITIONS`] key it lacks set to `p`'s value.
fn with_preset_additions(entries: &HashMap<String, String>, p: Profile) -> HashMap<String, String> {
    let mut filled = entries.clone();
    for &(k, v) in p.preset() {
        if PRESET_ADDITIONS.contains(&k) && !filled.contains_key(k) {
            filled.insert(k.to_owned(), v.to_owned());
        }
    }
    filled
}

/// Every `controls.ini` key (and alias) that binds a key or mouse button.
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
    let mut joined = kept.join(eol);
    if !joined.is_empty() {
        joined.push_str(eol);
    }
    joined
}

fn infer_profile(entries: &HashMap<String, String>) -> Profile {
    let matches = |p: Profile| {
        let preset: HashMap<String, String> = p
            .preset()
            .iter()
            .map(|&(k, v)| (k.to_owned(), v.to_owned()))
            .collect();
        build_bindings(&preset) == build_bindings(&with_preset_additions(entries, p))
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
    s.entries.insert("profile".to_owned(), p.as_str().to_owned());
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
        for &(k, v) in p.preset() {
            entries.insert(k.to_owned(), v.to_owned());
            *raw_text = upsert_ini_key(raw_text, k, &[], v);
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
        "input_mode = auto".to_owned(),
        "mouse_camera = direct".to_owned(),
        "map_mouse = 1".to_owned(),
        "prompts = auto".to_owned(),
        "profile = modern".to_owned(),
        "sensitivity = 1.00".to_owned(),
        "ads_sensitivity = 1.00".to_owned(),
        "invert_y = 0".to_owned(),
        "wheel_invert = 0".to_owned(),
        "keyboard_driving = 0".to_owned(),
        "vehicle_auto_center = 1".to_owned(),
        "lmb_melee = 0".to_owned(),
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
        s.lmb_melee = false;
        s.vehicle_auto_center = AutoCenterMode::On;
        s.keyboard_driving = false;
        set_profile_entry(s, Profile::Modern);
    })
}

/// Keys bound to each gamepad control (first choice first) for dynamic PC key-cap prompts.
pub fn bound_keys() -> Vec<(pegasus_core::pad::PadControl, Vec<u8>)> {
    let cfg = load_config();
    bound_keys_of(&cfg)
}

fn bound_keys_of(cfg: &Bindings) -> Vec<(pegasus_core::pad::PadControl, Vec<u8>)> {
    use pegasus_core::pad::PadControl as C;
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
            || cfg.left_drag_vks.contains(&vk)
            || cfg.right_drag_vks.contains(&vk)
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
    vec![
        (C::Menu, keys(MENU)),
        (C::View, keys(VIEW)),
        (C::A, keys(A)),
        (C::B, keys(B)),
        (C::X, keys(X)),
        (C::Y, keys(Y)),
        (C::Up, keys(UP)),
        (C::Down, keys(DOWN)),
        (C::Left, keys(LEFT)),
        (C::Right, keys(RIGHT)),
        (C::LeftShoulder, then_mouse(keys(LEFT_SHOULDER), VK_XBUTTON1)),
        (C::RightShoulder, then_mouse(keys(RIGHT_SHOULDER), VK_XBUTTON2)),
        (C::LeftStick, keys(LEFT_STICK)),
        (C::RightStick, then_mouse(keys(RIGHT_STICK), VK_MBUTTON)),
        (C::LeftTrigger, trigger_keys(cfg.left_trigger_vk, VK_RBUTTON)),
        (C::RightTrigger, trigger_keys(cfg.right_trigger_vk, VK_LBUTTON)),
        (C::LeftStickUp, one(cfg.move_up)),
        (C::LeftStickDown, one(cfg.move_down)),
        (C::LeftStickLeft, one(cfg.move_left)),
        (C::LeftStickRight, one(cfg.move_right)),
        (C::RightStickUp, vec![pegasus_core::pad::VK_MOUSE_UP]),
        (C::RightStickDown, vec![pegasus_core::pad::VK_MOUSE_DOWN]),
        (C::RightStickLeft, vec![pegasus_core::pad::VK_MOUSE_LEFT]),
        (C::RightStickRight, vec![pegasus_core::pad::VK_MOUSE_RIGHT]),
    ]
}

pub fn mouse_captured() -> bool {
    CAPTURED.load(Ordering::Relaxed)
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
    f.last = None;
    f.last_motion = None;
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
    mb: u32,
    enabled: bool,
    unarmed: Option<bool>,
    buttons: &mut u32,
) {
    if enabled && on_foot && !wheel_open && mb & MB_LEFT != 0 && unarmed == Some(true) {
        *buttons |= X;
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

/// Whether any pilot-seat flight key is bound (`flight_*` / `flight_gear`):
/// `crate::vehicle` then reads where the player sits.
pub fn flight_keys_wanted() -> bool {
    mnk_enabled() && load_config().flight.any()
}

/// Whether the mouse's vertical look is inverted (`invert_y`).
pub fn look_invert_y() -> bool {
    let _ = load_config();
    INVERT_Y.load(Ordering::Relaxed)
}

#[cfg(any(windows, test))]
fn needs_raw_input_registration(current_target: usize, hwnd: usize, force_retarget: bool) -> bool {
    if hwnd == 0 || current_target == hwnd {
        return false;
    }
    force_retarget || current_target == 0
}

#[cfg(any(windows, test))]
fn owns_window_focus(capture_hwnd: usize, raw_input_hwnd: usize, hwnd: usize) -> bool {
    if hwnd == 0 {
        return false;
    }
    if capture_hwnd != 0 {
        return capture_hwnd == hwnd;
    }
    raw_input_hwnd == 0 || raw_input_hwnd == hwnd
}

#[cfg(windows)]
fn ensure_raw_mouse_registered(
    hwnd: windows_sys::Win32::Foundation::HWND,
    force_retarget: bool,
) -> bool {
    use windows_sys::Win32::UI::Input::{RAWINPUTDEVICE, RegisterRawInputDevices};
    if !mnk_enabled() {
        return false;
    }
    let target = hwnd as usize;
    let mut current = RAW_INPUT_HWND.lock().unwrap_or_else(|e| e.into_inner());
    if !needs_raw_input_registration(*current, target, force_retarget) {
        return *current == target && target != 0;
    }
    let _ = load_config();
    let rid = RAWINPUTDEVICE {
        usUsagePage: 0x01,
        usUsage: 0x02,
        dwFlags: 0,
        hwndTarget: hwnd,
    };
    let ok = unsafe { RegisterRawInputDevices(&rid, 1, size_of::<RAWINPUTDEVICE>() as u32) } != 0;
    if ok {
        let retargeted = *current != 0 && *current != target;
        *current = target;
        if retargeted {
            tracing::info!("mouse: Raw Input retargeted to active window");
        } else {
            tracing::info!("mouse: Raw Input registered for KB+M camera control");
        }
    } else {
        tracing::warn!("mouse: RegisterRawInputDevices failed");
    }
    ok
}

#[cfg(windows)]
pub fn register_raw_mouse(hwnd: windows_sys::Win32::Foundation::HWND) {
    let _ = ensure_raw_mouse_registered(hwnd, false);
}

/// Pins the OS cursor to a 1x1 clip at the client centre while captured so
/// relative Raw Input deltas never stall at the window edges.
#[cfg(windows)]
fn clip_cursor_to_client_center(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::Foundation::{POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, GetClientRect, SetCursorPos};
    unsafe {
        let mut rc = RECT::default();
        if GetClientRect(hwnd, &mut rc) == 0 {
            return;
        }
        let mut center = POINT {
            x: (rc.left + rc.right) / 2,
            y: (rc.top + rc.bottom) / 2,
        };
        ClientToScreen(hwnd, &mut center);
        let _ = SetCursorPos(center.x, center.y);
        let clip = RECT {
            left: center.x,
            top: center.y,
            right: center.x + 1,
            bottom: center.y + 1,
        };
        ClipCursor(&clip);
    }
}

#[cfg(windows)]
pub fn set_capture(hwnd: windows_sys::Win32::Foundation::HWND, capture: bool) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, ShowCursor};
    let target = hwnd as usize;
    if capture {
        let _ = ensure_raw_mouse_registered(hwnd, true);
    }
    let prev = CAPTURED.swap(capture, Ordering::AcqRel);
    let prev_hwnd = if capture {
        CAPTURE_HWND.swap(target, Ordering::AcqRel)
    } else {
        CAPTURE_HWND.swap(0, Ordering::AcqRel)
    };
    if prev == capture && (!capture || prev_hwnd == target) {
        return;
    }
    unsafe {
        if capture {
            clip_cursor_to_client_center(hwnd);
            if !prev {
                while ShowCursor(0) >= 0 {}
            }
            tracing::debug!("mouse: captured for camera look (centre-locked)");
        } else {
            ClipCursor(std::ptr::null());
            while ShowCursor(1) < 0 {}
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
        use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, ShowCursor};
        CAPTURED.store(false, Ordering::Release);
        CAPTURE_HWND.store(0, Ordering::Release);
        WAS_CAPTURED_BEFORE_MENU.store(false, Ordering::Release);
        MAP_RELEASED.store(false, Ordering::Release);
        unsafe {
            ClipCursor(std::ptr::null());
            while ShowCursor(1) < 0 {}
        }
    }
}

/// What the open world map does with a window message: whether the mouse is
/// let go for it (and taken back once the map closes), and whether the
/// message goes to the map (`crate::mapmouse`) instead of the play handling.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MapRoute {
    let_go: bool,
    to_map: bool,
}

/// [`MapRoute`] of `message` while the map is open. With
/// `PEGASUS_MAP_MOUSE=wheel` (`wheel_only`) the mouse is never let go and the
/// map gets the wheel alone: moves, raw input and the buttons stay on the
/// captured path, as in play.
#[cfg(windows)]
fn map_route(wheel_only: bool, message: u32) -> MapRoute {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    if wheel_only {
        return MapRoute {
            let_go: false,
            to_map: message == wm::WM_MOUSEWHEEL,
        };
    }
    let to_map = matches!(
        message,
        wm::WM_MOUSEMOVE
            | wm::WM_LBUTTONDOWN
            | wm::WM_LBUTTONUP
            | wm::WM_RBUTTONDOWN
            | wm::WM_RBUTTONUP
            | wm::WM_MBUTTONDOWN
            | wm::WM_MBUTTONUP
            | wm::WM_XBUTTONDOWN
            | wm::WM_MOUSEWHEEL
    );
    MapRoute { let_go: true, to_map }
}

#[cfg(windows)]
fn should_hide_pad_cursor(message: u32, lparam: isize, foreground: bool) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    message == wm::WM_SETCURSOR && foreground && (lparam as u16) == wm::HTCLIENT as u16
}

/// Notifies the window thread when the `F1` Settings Menu opens or closes so the
/// Windows cursor is immediately unlocked/shown on open and cleanly restored on close.
pub fn notify_menu_state_changed(open: bool) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::HWND;
        use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, PostMessageW};
        if open {
            if CAPTURED.load(Ordering::Acquire) {
                WAS_CAPTURED_BEFORE_MENU.store(true, Ordering::Release);
            }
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
    hwnd: windows_sys::Win32::Foundation::HWND,
    client_x: i32,
    client_y: i32,
) -> Option<(i32, i32)> {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::UI::WindowsAndMessaging::GetClientRect;
    let rect = pegasus_gpu::overlay::live_menu_rect()?;
    let mut rc = RECT::default();
    if unsafe { GetClientRect(hwnd, &mut rc) } == 0 {
        return None;
    }
    let cw = (rc.right - rc.left).max(1) as f64;
    let ch = (rc.bottom - rc.top).max(1) as f64;
    let bx = (f64::from(client_x) * f64::from(rect.back_w) / cw).round() as i32;
    let by = (f64::from(client_y) * f64::from(rect.back_h) / ch).round() as i32;
    Some(rect.to_logical(bx, by))
}

#[cfg(windows)]
fn ensure_menu_cursor_visible(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        IDC_ARROW, IDC_HAND, LoadCursorW, SetCursor, ShowCursor,
    };
    if CAPTURED.load(Ordering::Acquire) {
        WAS_CAPTURED_BEFORE_MENU.store(true, Ordering::Release);
        set_capture(hwnd, false);
    }
    unsafe {
        while ShowCursor(1) < 0 {}
        let cursor_id = if crate::settings::cursor_is_hand() {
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
pub fn handle_window_message(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> bool {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::Graphics::Gdi::ScreenToClient;
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTHEADER, RID_INPUT, RIM_TYPEMOUSE,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    LAST_HWND.store(hwnd as usize, Ordering::Release);

    if message == WM_PEGASUS_SYNC_CURSOR {
        if wparam != 0 {
            ensure_menu_cursor_visible(hwnd);
        } else if WAS_CAPTURED_BEFORE_MENU.swap(false, Ordering::AcqRel)
            && mnk_enabled()
            && !crate::mapmouse::is_map_active()
        {
            set_capture(hwnd, true);
        }
        return true;
    }

    // Interactive F1 Settings Menu intercepts all mouse events (even in Gamepad mode).
    if crate::settings::is_open() {
        let capturing = REBIND_CAPTURING.load(Ordering::Acquire);
        let listening = capturing && REBIND_LISTENING.load(Ordering::Acquire);
        let low_x = (lparam as u32 & 0xFFFF) as i16 as i32;
        let high_y = ((lparam as u32 >> 16) & 0xFFFF) as i16 as i32;
        match message {
            wm::WM_KILLFOCUS => {
                set_capture(hwnd, false);
                return false;
            }
            wm::WM_SETCURSOR => {
                if (lparam as u32 & 0xFFFF) == 1 /* HTCLIENT */ {
                    ensure_menu_cursor_visible(hwnd);
                    return true;
                }
                return false;
            }
            wm::WM_MOUSEMOVE => {
                ensure_menu_cursor_visible(hwnd);
                if !capturing
                    && let Some((lx, ly)) = client_to_modal_logical(hwnd, low_x, high_y)
                {
                    crate::settings::on_mouse_move(lx, ly);
                }
                return true;
            }
            wm::WM_LBUTTONDOWN => {
                ensure_menu_cursor_visible(hwnd);
                if listening {
                    REBIND_MOUSE_VK.store(0x01, Ordering::Release);
                    return true;
                }
                if !capturing
                    && let Some((lx, ly)) = client_to_modal_logical(hwnd, low_x, high_y)
                {
                    crate::settings::on_mouse_down(lx, ly);
                }
                return true;
            }
            wm::WM_LBUTTONUP => {
                crate::settings::on_mouse_up();
                return true;
            }
            wm::WM_RBUTTONDOWN => {
                if listening {
                    REBIND_MOUSE_VK.store(0x02, Ordering::Release);
                    return true;
                }
                if !capturing {
                    crate::settings::on_right_click();
                }
                return true;
            }
            wm::WM_MBUTTONDOWN => {
                if listening {
                    REBIND_MOUSE_VK.store(0x04, Ordering::Release);
                }
                return true;
            }
            wm::WM_XBUTTONDOWN => {
                if listening {
                    let hi = (wparam >> 16) as u16;
                    if hi == 1 {
                        REBIND_MOUSE_VK.store(0x05, Ordering::Release);
                    } else if hi == 2 {
                        REBIND_MOUSE_VK.store(0x06, Ordering::Release);
                    }
                }
                return true;
            }
            wm::WM_RBUTTONUP | wm::WM_MBUTTONUP | wm::WM_XBUTTONUP | wm::WM_INPUT => {
                return true;
            }
            wm::WM_MOUSEWHEEL => {
                if !capturing {
                    let mut pt = POINT { x: low_x, y: high_y };
                    unsafe { ScreenToClient(hwnd, &mut pt) };
                    let delta = ((wparam >> 16) as u16) as i16;
                    let (lx, ly) = client_to_modal_logical(hwnd, pt.x, pt.y).unwrap_or((0, 0));
                    crate::settings::on_mouse_wheel(lx, ly, delta);
                }
                return true;
            }
            _ => {}
        }
    }

    if !mnk_enabled() {
        if CAPTURED.load(Ordering::Relaxed) {
            set_capture(hwnd, false);
        }
        let foreground = unsafe { wm::GetForegroundWindow() == hwnd };
        if should_hide_pad_cursor(message, lparam, foreground) {
            unsafe { wm::SetCursor(std::ptr::null_mut()) };
            return true;
        }
        return false;
    }
    register_raw_mouse(hwnd);

    // Fast path for high-rate captured `WM_INPUT` packets: skip `mapmouse::is_map_active()`
    // when the 8 ms poll recently confirmed the map is closed.
    let hint_fresh = {
        let last = LAST_MAP_POLL_US.load(Ordering::Acquire);
        last != 0 && super::now().saturating_sub(last) <= MAP_HINT_MAX_AGE_US
    };
    let on_map = if message == wm::WM_INPUT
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
        let route = map_route(crate::mapmouse::wheel_only(), message);
        if route.let_go && CAPTURED.load(Ordering::Relaxed) {
            set_capture(hwnd, false);
            MAP_RELEASED.store(true, Ordering::Relaxed);
        }
        if route.to_map {
            crate::mapmouse::on_message(hwnd, message, wparam, lparam);
            return false;
        }
    } else if MAP_RELEASED.load(Ordering::Relaxed)
        && matches!(message, wm::WM_MOUSEMOVE | wm::WM_INPUT)
        && !crate::settings::is_open()
    {
        MAP_RELEASED.store(false, Ordering::Relaxed);
        set_capture(hwnd, true);
    }

    match message {
        wm::WM_SIZE | wm::WM_MOVE => {
            if CAPTURED.load(Ordering::Acquire)
                && CAPTURE_HWND.load(Ordering::Acquire) == hwnd as usize
            {
                clip_cursor_to_client_center(hwnd);
            }
            false
        }
        wm::WM_KILLFOCUS => {
            let raw_target = *RAW_INPUT_HWND.lock().unwrap_or_else(|e| e.into_inner());
            if owns_window_focus(CAPTURE_HWND.load(Ordering::Acquire), raw_target, hwnd as usize) {
                MAP_RELEASED.store(false, Ordering::Relaxed);
                crate::mapmouse::on_focus_lost();
                set_capture(hwnd, false);
            }
            false
        }
        wm::WM_ACTIVATE => {
            if (wparam & 0xFFFF) == 0 {
                let raw_target = *RAW_INPUT_HWND.lock().unwrap_or_else(|e| e.into_inner());
                if owns_window_focus(
                    CAPTURE_HWND.load(Ordering::Acquire),
                    raw_target,
                    hwnd as usize,
                ) {
                    MAP_RELEASED.store(false, Ordering::Relaxed);
                    crate::mapmouse::on_focus_lost();
                    set_capture(hwnd, false);
                }
            } else if CAPTURED.load(Ordering::Acquire)
                && CAPTURE_HWND.load(Ordering::Acquire) == hwnd as usize
            {
                clip_cursor_to_client_center(hwnd);
            }
            false
        }
        wm::WM_LBUTTONDOWN => {
            if !CAPTURED.load(Ordering::Relaxed) && super::maps_keys() {
                set_capture(hwnd, true);
                return true;
            }
            MOUSE_BUTTONS.fetch_or(MB_LEFT, Ordering::Relaxed);
            false
        }
        wm::WM_LBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_LEFT, Ordering::Relaxed);
            false
        }
        wm::WM_RBUTTONDOWN => {
            MOUSE_BUTTONS.fetch_or(MB_RIGHT, Ordering::Relaxed);
            false
        }
        wm::WM_RBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_RIGHT, Ordering::Relaxed);
            false
        }
        wm::WM_MBUTTONDOWN => {
            MOUSE_BUTTONS.fetch_or(MB_MIDDLE, Ordering::Relaxed);
            false
        }
        wm::WM_MBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_MIDDLE, Ordering::Relaxed);
            false
        }
        wm::WM_XBUTTONDOWN => {
            let hi = (wparam >> 16) as u16;
            if hi == 1 {
                MOUSE_BUTTONS.fetch_or(MB_X1, Ordering::Relaxed);
            } else if hi == 2 {
                MOUSE_BUTTONS.fetch_or(MB_X2, Ordering::Relaxed);
            }
            false
        }
        wm::WM_XBUTTONUP => {
            let hi = (wparam >> 16) as u16;
            if hi == 1 {
                MOUSE_BUTTONS.fetch_and(!MB_X1, Ordering::Relaxed);
            } else if hi == 2 {
                MOUSE_BUTTONS.fetch_and(!MB_X2, Ordering::Relaxed);
            }
            false
        }
        wm::WM_MOUSEWHEEL => {
            if CAPTURED.load(Ordering::Relaxed) {
                let delta = ((wparam >> 16) as u16) as i16;
                let signed = if WHEEL_INVERT.load(Ordering::Relaxed) {
                    -i32::from(delta)
                } else {
                    i32::from(delta)
                };
                WHEEL_ACCUM.fetch_add(signed, Ordering::Relaxed);
            }
            false
        }
        wm::WM_KEYDOWN => {
            let is_repeat = (lparam & (1 << 30)) != 0;
            if wparam == usize::from(super::SETTINGS_HOTKEY_VK) && CAPTURED.load(Ordering::Acquire) {
                WAS_CAPTURED_BEFORE_MENU.store(true, Ordering::Release);
                set_capture(hwnd, false);
            } else if !is_repeat && !crate::settings::is_open() {
                if wparam == 0x74 /* VK_F5 */ {
                    let next = !FORCE_ON_FOOT_MODE.fetch_xor(true, Ordering::SeqCst);
                    tracing::info!(active = next, "mouse: force on-foot mode toggled (F5)");
                    return true;
                } else if wparam == 0x75 /* VK_F6 */ {
                    let next = !CAPTURED.load(Ordering::Relaxed);
                    set_capture(hwnd, next);
                    return true;
                } else if wparam == 0x77 /* VK_F8 */ && crate::vehicle::auto_center_hook_active() {
                    let next = crate::vehicle::cycle_auto_center();
                    let _ = set_vehicle_auto_center_mode(next);
                    return true;
                } else if CAPTURED.load(Ordering::Relaxed) {
                    if wparam == 0xDB /* '[' */ {
                        let next = adjust_sensitivity(1.0 / 1.15);
                        tracing::info!(sensitivity = next, "mouse sensitivity decreased");
                        return true;
                    } else if wparam == 0xDD /* ']' */ {
                        let next = adjust_sensitivity(1.15);
                        tracing::info!(sensitivity = next, "mouse sensitivity increased");
                        return true;
                    }
                }
            }
            false
        }
        wm::WM_INPUT => {
            if !CAPTURED.load(Ordering::Relaxed) {
                return false;
            }
            let mut raw = std::mem::MaybeUninit::<RAWINPUT>::zeroed();
            let mut size = size_of::<RAWINPUT>() as u32;
            let got = unsafe {
                GetRawInputData(
                    lparam as HRAWINPUT,
                    RID_INPUT,
                    raw.as_mut_ptr().cast(),
                    &mut size,
                    size_of::<RAWINPUTHEADER>() as u32,
                )
            };
            if got != u32::MAX {
                let raw = unsafe { raw.assume_init() };
                if raw.header.dwType == RIM_TYPEMOUSE as u32 {
                    let m = unsafe { raw.data.mouse };
                    if (m.usFlags & 1) == 0 {
                        RAW_DX.fetch_add(m.lLastX, Ordering::Relaxed);
                        RAW_DY.fetch_add(m.lLastY, Ordering::Relaxed);
                        if m.lLastX != 0 || m.lLastY != 0 {
                            crate::vehicle::note_mouse_motion();
                            if controls_mode() != ControlsMode::Pad {
                                pegasus_game::prompts::hook::set_active_input(false, false);
                            }
                        }
                        if !RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed) {
                            crate::mousehook::add_motion(m.lLastX, m.lLastY);
                        }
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
    last: Option<Instant>,
    last_motion: Option<Instant>,
}

static LOOK_FILTER: Mutex<LookFilter> = Mutex::new(LookFilter {
    vx: 0.0,
    vy: 0.0,
    last: None,
    last_motion: None,
});

/// Converts raw mouse counts into a responsive right-stick vector using a
/// velocity-filtered radial deadzone-clear curve (`0.24 + 0.76 * len.min(1.0)`).
fn smooth_mouse_stick(dx: f32, dy: f32, sens: f32, invert_y: bool) -> (f32, f32) {
    let now = Instant::now();
    let (vx, vy) = {
        let mut f = LOOK_FILTER.lock().unwrap_or_else(|e| e.into_inner());
        let dt = f
            .last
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
            return (0.0, 0.0);
        }
        let weight = 1.0 - (-dt / 0.020).exp();
        let scale = sens * 0.00125 / dt;
        let y_sign = if invert_y { 1.0 } else { -1.0 };
        let target_x = dx * scale;
        let target_y = dy * y_sign * scale;
        f.vx += weight * (target_x - f.vx);
        f.vy += weight * (target_y - f.vy);
        (f.vx, f.vy)
    };

    let length = vx.hypot(vy);
    if length <= 0.001 {
        return (0.0, 0.0);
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

/// `F5` temporarily overrides `keyboard_driving` back to on-foot bindings.
static FORCE_ON_FOOT_MODE: AtomicBool = AtomicBool::new(false);

fn normalize_unit_circle(x: f32, y: f32) -> (f32, f32) {
    let len = x.hypot(y);
    if len > 1.0 { (x / len, y / len) } else { (x, y) }
}

fn eval_buttons(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    driving: bool,
    cinematic: bool,
    direct_active: bool,
) -> u32 {
    let in_vehicle = driving;
    let lean_key = |vk: u8| matches!(vk, 0x10 | 0x11 | 0xA0..=0xA3);
    let handbrake_active = driving && !cinematic && cfg.handbrake_vk != 0;
    let mut buttons = cfg
        .buttons
        .iter()
        .filter(|&&(vk, _)| {
            !(driving && lean_key(vk))
                && !(handbrake_active && vk == cfg.handbrake_vk)
                && !(in_vehicle
                    && (cfg.horn_vks.contains(&vk)
                        || cfg.radio_vks.contains(&vk)
                        || cfg.headlights_vks.contains(&vk)))
                && bound_vk_held(keys, mb, vk)
        })
        .fold(0u32, |all, &(_, bit)| all | bit);
    if in_vehicle {
        if any_bound_vk_held(keys, mb, &cfg.horn_vks) {
            buttons |= LEFT_STICK;
        }
        if any_bound_vk_held(keys, mb, &cfg.radio_vks) {
            buttons |= LEFT;
        }
        if any_bound_vk_held(keys, mb, &cfg.headlights_vks) {
            buttons |= B;
        }
    }
    if handbrake_active && bound_vk_held(keys, mb, cfg.handbrake_vk) {
        buttons |= A;
    }

    if cfg.focus_vks.iter().copied().any(|vk| bound_vk_held(keys, mb, vk)) {
        buttons |= LEFT_STICK | RIGHT_STICK;
    }

    let mouse_claimed = |vk: u8| {
        cfg.buttons.iter().any(|&(k, _)| k == vk)
            || cfg.focus_vks.contains(&vk)
            || cfg.map_vks.contains(&vk)
            || (handbrake_active && cfg.handbrake_vk == vk)
            || (direct_active && cfg.right_stick_mouse_vk == vk)
            || cfg.left_trigger_vk == vk
            || cfg.right_trigger_vk == vk
            || cfg.walk_vks.contains(&vk)
            || cfg.left_drag_vks.contains(&vk)
            || cfg.right_drag_vks.contains(&vk)
            || (in_vehicle
                && (cfg.horn_vks.contains(&vk)
                    || cfg.radio_vks.contains(&vk)
                    || cfg.headlights_vks.contains(&vk)))
    };
    if mb & MB_MIDDLE != 0 && !mouse_claimed(0x04) {
        buttons |= RIGHT_STICK;
    }
    if mb & MB_X1 != 0 && !mouse_claimed(0x05) {
        buttons |= LEFT_SHOULDER;
    }
    if mb & MB_X2 != 0 && !mouse_claimed(0x06) {
        buttons |= RIGHT_SHOULDER;
    }
    buttons
}

#[allow(clippy::too_many_arguments)]
fn apply_driving_overrides(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    radial_wheel_active: bool,
    cinematic: bool,
    buttons: &mut u32,
    left_trigger: &mut f32,
    right_trigger: &mut f32,
    left_y: &mut f32,
) {
    let on = |vk: u8| -> f32 {
        if key_held(keys, vk) {
            1.0
        } else {
            0.0
        }
    };
    if cinematic {
        *left_trigger = (*left_trigger).max(on(cfg.move_down));
        *right_trigger = (*right_trigger).max(on(cfg.move_up));
    } else {
        *left_trigger = on(cfg.left_trigger_vk).max(on(cfg.move_down));
        *right_trigger = on(cfg.right_trigger_vk).max(on(cfg.move_up));
        if !radial_wheel_active && (mb & MB_LEFT) != 0 {
            *buttons |= RIGHT_SHOULDER;
        }
    }
    *left_y = on(0x10) - on(0x11);
}

/// Hold-Start (`MENU`) duration to open the title's World Map directly, and
/// close-pulse (`B`) duration when toggling the World Map closed via `map` (`M`).
const MAP_OPEN_HOLD_US: u64 = 550_000;
const MAP_CLOSE_PULSE_US: u64 = 150_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum MapMacroAction {
    #[default]
    Idle,
    Opening { until_us: u64 },
    Closing { until_us: u64 },
}

#[derive(Debug, Default)]
struct MapMacro {
    was_held: bool,
    action: MapMacroAction,
}

impl MapMacro {
    fn reset(&mut self) {
        self.was_held = false;
        self.action = MapMacroAction::Idle;
    }

    fn poll(&mut self, key_down: bool, map_open: bool, now_us: u64) -> u32 {
        let rising = key_down && !self.was_held;
        self.was_held = key_down;

        match self.action {
            MapMacroAction::Opening { until_us } if now_us >= until_us || map_open => {
                self.action = MapMacroAction::Idle;
            }
            MapMacroAction::Closing { until_us } if now_us >= until_us || !map_open => {
                self.action = MapMacroAction::Idle;
            }
            _ => {}
        }

        if rising && self.action == MapMacroAction::Idle {
            self.action = if map_open {
                MapMacroAction::Closing {
                    until_us: now_us.saturating_add(MAP_CLOSE_PULSE_US),
                }
            } else {
                MapMacroAction::Opening {
                    until_us: now_us.saturating_add(MAP_OPEN_HOLD_US),
                }
            };
        }

        match self.action {
            MapMacroAction::Idle => 0,
            MapMacroAction::Opening { .. } => MENU,
            MapMacroAction::Closing { .. } => B,
        }
    }
}

static MAP_MACRO: Mutex<MapMacro> = Mutex::new(MapMacro {
    was_held: false,
    action: MapMacroAction::Idle,
});

/// The game's stick dead zone, cleared radially for the puzzle drag (as the
/// mouse-look curve does) so a small drag already registers its direction.
const DRAG_DEAD_ZONE: f32 = 0.24;
/// Drags shorter than this (stick units) stay centered.
const DRAG_REST: f32 = 0.02;
const DEFAULT_DRAG_RANGE: f32 = 400.0;

/// `stick_drag_range` / `PEGASUS_STICK_DRAG_RANGE`: mouse counts from the center
/// to a full stick (400 by default: about half an inch at 800 DPI).
static DRAG_RANGE_BITS: AtomicU32 = AtomicU32::new(0);
/// `flight_mouse` / `PEGASUS_FLIGHT_MOUSE` (off by default): in the pilot's seat
/// (with flight keys bound) the mouse flies (pitch / roll on the left stick)
/// instead of turning the camera, as GTA V's "mouse control for flying".
static FLIGHT_MOUSE: AtomicBool = AtomicBool::new(false);

/// Where the puzzle drag has put each stick (raw, before the dead-zone clear).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DragSticks {
    left: Option<(f32, f32)>,
    right: Option<(f32, f32)>,
}

static DRAG: Mutex<DragSticks> = Mutex::new(DragSticks { left: None, right: None });

/// The stick's place after `dx`, `dy` mouse counts: `range` counts make a
/// full stick, mouse up is stick up (unless `invert_y`), and it stays inside
/// the unit circle, so circling the mouse turns the stick round its rim.
fn drag_step(pos: (f32, f32), dx: f32, dy: f32, range: f32, invert_y: bool) -> (f32, f32) {
    let y_sign = if invert_y { 1.0 } else { -1.0 };
    normalize_unit_circle(pos.0 + dx / range, pos.1 + dy * y_sign / range)
}

/// The stick a drag place gives the game: centered while short, else its
/// direction kept and its length lifted past the dead zone.
fn drag_output(pos: (f32, f32)) -> (f32, f32) {
    let len = pos.0.hypot(pos.1);
    if len < DRAG_REST {
        return (0.0, 0.0);
    }
    let out = DRAG_DEAD_ZONE + (1.0 - DRAG_DEAD_ZONE) * len.min(1.0);
    (pos.0 / len * out, pos.1 / len * out)
}

/// Advances one stick's drag: held, it starts at the center and follows the
/// mouse; released, it is gone (the stick recenters).
fn advance_drag(slot: &mut Option<(f32, f32)>, held: bool, dx: f32, dy: f32, range: f32, invert_y: bool) -> Option<(f32, f32)> {
    if !held {
        *slot = None;
        return None;
    }
    let pos = drag_step(slot.unwrap_or((0.0, 0.0)), dx, dy, range, invert_y);
    *slot = Some(pos);
    Some(drag_output(pos))
}

fn drag_range() -> f32 {
    match DRAG_RANGE_BITS.load(Ordering::Relaxed) {
        0 => DEFAULT_DRAG_RANGE,
        bits => f32::from_bits(bits),
    }
}

/// `eval_buttons` in the pilot's seat: keys bound to flying do that only.
fn eval_flight_buttons(cfg: &Bindings, keys: &[KeyState], mb: u32, direct_active: bool) -> u32 {
    let mut free = Bindings {
        buttons: cfg.buttons.iter().copied().filter(|&(vk, _)| !cfg.flight.claims(vk)).collect(),
        focus_vks: cfg.focus_vks.iter().copied().filter(|&vk| !cfg.flight.claims(vk)).collect(),
        ..cfg.clone()
    };
    // A mouse button bound to flying does not also press its stand-in pad button.
    let mut mb_free = mb;
    for (vk, bit) in [(0x04, MB_MIDDLE), (0x05, MB_X1), (0x06, MB_X2)] {
        if cfg.flight.claims(vk) {
            mb_free &= !bit;
        }
    }
    free.walk_vks.clear();
    eval_buttons(&free, keys, mb_free, false, false, direct_active)
}

/// The pilot's-seat keys on the pad the title's aircraft read (RT / LT throttle
/// or climb / descend, X / B yaw, the left stick pitch and roll, RB fire, L3
/// the landing gear). Move keys that are not flight
/// keys still move the left stick; LMB / RMB stay RT / LT.
#[allow(clippy::too_many_arguments)]
fn apply_flight_overrides(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    buttons: &mut u32,
    left_trigger: &mut f32,
    right_trigger: &mut f32,
    left_x: &mut f32,
    left_y: &mut f32,
) {
    let f = &cfg.flight;
    let held = |vks: &[u8]| -> f32 { if any_bound_vk_held(keys, mb, vks) { 1.0 } else { 0.0 } };
    let free = |vks: &[u8]| -> f32 {
        if vks.iter().any(|&vk| !f.claims(vk) && bound_vk_held(keys, mb, vk)) { 1.0 } else { 0.0 }
    };
    *left_x = (held(&f.roll_right) - held(&f.roll_left) + free(&[cfg.move_right]) - free(&[cfg.move_left])).clamp(-1.0, 1.0);
    *left_y = (held(&f.pitch_down) - held(&f.pitch_up) + free(&[cfg.move_up]) - free(&[cfg.move_down])).clamp(-1.0, 1.0);
    *right_trigger = right_trigger.max(held(&f.throttle_up));
    *left_trigger = left_trigger.max(held(&f.throttle_down));
    // Aircraft scheme: yaw left / right are X / B, fire is RB, landing gear is L3.
    if held(&f.yaw_left) > 0.0 {
        *buttons |= X;
    }
    if held(&f.yaw_right) > 0.0 {
        *buttons |= B;
    }
    if held(&f.fire) > 0.0 {
        *buttons |= RIGHT_SHOULDER;
    }
    if held(&f.gear) > 0.0 {
        *buttons |= LEFT_STICK;
    }
}

/// Of a key axis and a mouse axis, the one pushed further.
fn stronger(key: f32, mouse: f32) -> f32 {
    if mouse.abs() > key.abs() { mouse } else { key }
}

/// Builds a `PadState` from PC Mouse & Keyboard when KB+M is active.
pub(super) fn mnk_pad(keys: &[KeyState]) -> PadState {
    let cfg = load_config();
    let on = |vk: u8| -> f32 {
        if key_held(keys, vk) {
            1.0
        } else {
            0.0
        }
    };

    let direct_active = crate::mousehook::active();
    let captured = CAPTURED.load(Ordering::Relaxed);
    let map_open = crate::mapmouse::map_is_open();
    MAP_OPEN_HINT.store(crate::mapmouse::is_map_active(), Ordering::Relaxed);
    LAST_MAP_POLL_US.store(super::now(), Ordering::Release);
    let wheel_open = crate::mousehook::refresh_radial_wheel_cache();

    let mb = if captured {
        MOUSE_BUTTONS.load(Ordering::Relaxed)
    } else {
        0
    };

    // Where the player sits, read only when a seat feature is on.
    let force_on_foot = FORCE_ON_FOOT_MODE.load(Ordering::Relaxed);
    let seat = if !force_on_foot && (crate::vehicle::keyboard_driving() || cfg.flight.any()) {
        crate::vehicle::seat()
    } else {
        crate::vehicle::Seat::None
    };
    let driving = crate::vehicle::keyboard_driving() && seat == crate::vehicle::Seat::Driver;
    let flying = cfg.flight.any() && seat == crate::vehicle::Seat::AircraftPilot;
    let flight_mouse = flying && captured && !map_open && FLIGHT_MOUSE.load(Ordering::Relaxed);

    // Right-Stick mouse hold (default Alt) under Direct 1:1 camera: temporarily pauses
    // direct camera and steers the 360-degree analog right stick directly with the mouse.
    let rs_mouse_held = direct_active
        && captured
        && cfg.right_stick_mouse_vk != 0
        && bound_vk_held(keys, mb, cfg.right_stick_mouse_vk)
        && !key_held(keys, 0x0D) // don't collide with Alt+Enter
        && !key_held(keys, 0x09); // don't collide with Alt+Tab
    // Puzzle drag (`left_stick_drag` / `right_stick_drag`): while held the
    // mouse places that stick, and it stays where the mouse leaves it.
    let drag_ok = captured && !map_open;
    let left_drag_held = drag_ok && any_bound_vk_held(keys, mb, &cfg.left_drag_vks);
    let right_drag_held = drag_ok && any_bound_vk_held(keys, mb, &cfg.right_drag_vks);
    // The mouse is on a stick now, not the direct camera.
    let mouse_on_pad = rs_mouse_held || left_drag_held || right_drag_held || flight_mouse;
    let was_on_pad = RIGHT_STICK_MOUSE_ACTIVE.swap(mouse_on_pad, Ordering::Relaxed);
    if mouse_on_pad && !was_on_pad {
        crate::mousehook::clear_motion();
    }

    let cinematic = driving && crate::vehicle::is_cinematic_camera_active();
    let mut buttons = if flying {
        eval_flight_buttons(&cfg, keys, mb, direct_active)
    } else {
        eval_buttons(&cfg, keys, mb, driving, cinematic, direct_active)
    };

    // Dedicated rebindable Open Map key (`map`, default `M`): tap holds Start (~550 ms)
    // when closed to jump straight to the World Map, and pulses B (~150 ms) when open.
    let map_key_down = any_bound_vk_held(keys, mb, &cfg.map_vks);
    buttons |= MAP_MACRO
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .poll(map_key_down, map_open, super::now());

    let wheel = WHEEL_ACCUM.swap(0, Ordering::Relaxed);
    if wheel > 0 {
        buttons |= LEFT;
    } else if wheel < 0 {
        buttons |= RIGHT;
    }

    // Triggers: binding a trigger to a mouse button frees LMB/RMB.
    let bound_trigger = |vk: u8, hard_bit: u32| -> f32 {
        if bound_vk_held(keys, mb, vk) {
            1.0
        } else if !is_mouse_vk(vk) && mb & hard_bit != 0 {
            1.0
        } else {
            0.0
        }
    };
    let mut left_trigger = bound_trigger(cfg.left_trigger_vk, MB_RIGHT);
    let mut right_trigger = bound_trigger(cfg.right_trigger_vk, MB_LEFT);
    let mut left_y = on(cfg.move_up) - on(cfg.move_down);
    let mut left_x = on(cfg.move_right) - on(cfg.move_left);
    if driving {
        apply_driving_overrides(
            &cfg,
            keys,
            mb,
            wheel_open,
            cinematic,
            &mut buttons,
            &mut left_trigger,
            &mut right_trigger,
            &mut left_y,
        );
    } else if flying {
        apply_flight_overrides(
            &cfg,
            keys,
            mb,
            &mut buttons,
            &mut left_trigger,
            &mut right_trigger,
            &mut left_x,
            &mut left_y,
        );
    }

    // World map clicks (`crate::mapmouse`).
    let map = crate::mapmouse::pad();
    for (pressed, bit) in [
        (map.a, A),
        (map.b, B),
        (map.x, X),
        (map.left_shoulder, LEFT_SHOULDER),
        (map.right_shoulder, RIGHT_SHOULDER),
    ] {
        if pressed {
            buttons |= bit;
        }
    }
    if map.left_trigger {
        left_trigger = 1.0;
    }
    if map.right_trigger {
        right_trigger = 1.0;
    }

    // Weapon-aware extras: unarmed LMB melee & separate ADS aiming sensitivity.
    let weapon_extras = LMB_MELEE.load(Ordering::Relaxed) || ads_multiplier() != 1.0;
    let on_foot = weapon_extras && crate::vehicle::seat() == crate::vehicle::Seat::None;
    let unarmed = if weapon_extras && on_foot {
        crate::vehicle::is_unarmed()
    } else {
        None
    };
    apply_lmb_melee(
        on_foot,
        wheel_open,
        mb,
        LMB_MELEE.load(Ordering::Relaxed),
        unarmed,
        &mut buttons,
    );
    ARMED_AIMING.store(
        on_foot && !wheel_open && unarmed == Some(false) && left_trigger > 0.5,
        Ordering::Relaxed,
    );

    let dx = RAW_DX.swap(0, Ordering::Relaxed) as f32;
    let dy = RAW_DY.swap(0, Ordering::Relaxed) as f32;
    let sens = camera_look_sensitivity();
    let invert_y = INVERT_Y.load(Ordering::Relaxed);
    let (left_drag, right_drag) = {
        let mut d = DRAG.lock().unwrap_or_else(|e| e.into_inner());
        let range = drag_range();
        (
            advance_drag(&mut d.left, left_drag_held, dx, dy, range, invert_y),
            advance_drag(&mut d.right, right_drag_held, dx, dy, range, invert_y),
        )
    };
    let (mut rx, mut ry) = if let Some(r) = right_drag {
        r
    } else if left_drag.is_some() {
        (0.0, 0.0)
    } else if flight_mouse {
        let (mx, my) = smooth_mouse_stick(dx, dy, sens, invert_y);
        left_x = stronger(left_x, mx);
        left_y = stronger(left_y, my);
        (0.0, 0.0)
    } else if !rs_mouse_held && crate::mousehook::camera_live() {
        (0.0, 0.0)
    } else if crate::mapmouse::wheel_only() && MAP_OPEN_HINT.load(Ordering::Relaxed) {
        (0.0, 0.0)
    } else {
        smooth_mouse_stick(dx, dy, sens, invert_y)
    };

    if rx == 0.0 && ry == 0.0 {
        (rx, ry) = normalize_unit_circle(on(b'L') - on(b'J'), on(b'I') - on(b'K'));
    }

    if !driving && !flying && cfg.walk_vks.iter().any(|&vk| bound_vk_held(keys, mb, vk)) {
        let scale = match WALK_SCALE_BITS.load(Ordering::Relaxed) {
            0 => DEFAULT_WALK_SCALE,
            bits => f32::from_bits(bits),
        };
        (left_x, left_y) = walk_stick(left_x, left_y, scale);
    }
    if let Some(l) = left_drag {
        (left_x, left_y) = l;
    }

    PadState {
        buttons,
        left_trigger,
        right_trigger,
        left_x,
        left_y,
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

    fn keys_of(
        bound: &[(pegasus_core::pad::PadControl, Vec<u8>)],
        control: pegasus_core::pad::PadControl,
    ) -> Vec<u8> {
        bound
            .iter()
            .find(|(c, _)| *c == control)
            .map(|(_, keys)| keys.clone())
            .unwrap_or_default()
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
            assert_eq!(map.get("sensitivity").map(String::as_str), Some("2"), "{name}");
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
        assert_eq!(infer_profile(&parse_ini_text("sensitivity = 2.0\n")), Profile::Modern);
        assert_eq!(infer_profile(&parse_ini_text("sprint = Ctrl\n")), Profile::Custom);
        assert_eq!(infer_profile(&preset_map(Profile::Classic)), Profile::Classic);

        let mut text = "; my file\nsensitivity = 2.5\nsprint = Ctrl\nA = Shift\nlb = Q\nprofile = custom\n".to_owned();
        let mut entries = parse_ini_text(&text);
        apply_profile_to(&mut text, &mut entries, Profile::Classic);
        let parsed = parse_ini_text(&text);
        assert_eq!(parsed, entries);
        assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(parsed.get("sprint").map(String::as_str), Some("SPACE"));
        assert_eq!(parsed.get("crouch").map(String::as_str), Some("SHIFT"));
        assert!(!parsed.contains_key("a") && !parsed.contains_key("lb"));
        assert_eq!(parsed.get("profile").map(String::as_str), Some("classic"));
        assert!(text.contains("; my file"));
        assert_eq!(infer_profile(&parsed), Profile::Classic);

        apply_profile_to(&mut text, &mut entries, Profile::Modern);
        let parsed = parse_ini_text(&text);
        assert_eq!(parsed.get("profile").map(String::as_str), Some("modern"));
        assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(infer_profile(&parsed), Profile::Modern);
        assert_eq!(build_bindings(&parsed), build_bindings(&HashMap::new()));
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
        let b = build_bindings(&preset_map(Profile::Classic));
        let press = |vk: u8| eval_buttons(&b, &[ks(vk)], 0, false, false, false);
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
        assert_eq!(eval_buttons(&b, &[], MB_MIDDLE, false, false, false), X);
        assert_eq!(eval_buttons(&b, &[ks(0x20)], 0, true, false, false), A);
        assert_eq!(eval_buttons(&b, &[ks(b'G')], 0, true, false, false), LEFT_STICK);
        assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, true, false, false), LEFT);
        assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, true, false, false), B);
    }

    #[test]
    fn horn_radio_headlights_act_only_in_vehicle() {
        let mut b = default_bindings();
        b.horn_vks = vec![b'G'];
        b.radio_vks = vec![b'Q'];
        b.headlights_vks = vec![b'H'];
        assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, false, false, false), RIGHT_SHOULDER);
        assert_eq!(eval_buttons(&b, &[ks(b'G')], 0, false, false, false), 0);
        assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, false, false, false), 0);
        assert_eq!(eval_buttons(&b, &[ks(b'G')], 0, true, false, false), LEFT_STICK);
        assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, true, false, false), LEFT);
        assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, true, false, false), B);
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

        let run = |on_foot, wheel, mb, enabled, unarmed| {
            let mut b = 0;
            apply_lmb_melee(on_foot, wheel, mb, enabled, unarmed, &mut b);
            b & X != 0
        };
        assert!(run(true, false, MB_LEFT, true, Some(true)));
        assert!(!run(true, false, MB_LEFT, false, Some(true)));
        assert!(!run(true, false, MB_LEFT, true, Some(false)));
        assert!(!run(true, false, MB_LEFT, true, None));
        assert!(!run(false, false, MB_LEFT, true, Some(true)));
        assert!(!run(true, true, MB_LEFT, true, Some(true)));
    }

    #[test]
    fn focus_melee_and_mouse_button_trigger_binds() {
        let def = default_bindings();
        assert_eq!(eval_buttons(&def, &[ks(0x14)], 0, false, false, false), LEFT_STICK | RIGHT_STICK);
        assert_eq!(eval_buttons(&def, &[], MB_X1, false, false, false), LEFT_SHOULDER);

        let b = build_bindings(&parse_ini_text("focus = Mouse4\n"));
        assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, false), LEFT_STICK | RIGHT_STICK);
        assert_eq!(eval_buttons(&b, &[], MB_X2, false, false, false), RIGHT_SHOULDER);

        let b = build_bindings(&parse_ini_text("melee = Mouse4\n"));
        assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, false), X);

        let b = build_bindings(&parse_ini_text("rt = Mouse4\n"));
        assert_eq!(b.right_trigger_vk, 0x05);
        assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, false), 0);
        assert_eq!(keys_of(&bound_keys_of(&b), pegasus_core::pad::PadControl::RightTrigger), vec![0x05]);
    }

    #[test]
    fn driving_space_handbrake_rmb_no_strobe_and_cinematic_yield() {
        let cfg = default_bindings();
        let space = [ks(0x20)];
        assert_eq!(eval_buttons(&cfg, &space, 0, false, false, false), X);
        assert_eq!(eval_buttons(&cfg, &space, 0, true, false, false), A);
        assert_eq!(eval_buttons(&cfg, &space, 0, true, true, false), X);

        let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 1.0, 0.0, 0.0);
        apply_driving_overrides(&cfg, &[], MB_RIGHT, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
        assert_eq!(buttons & LEFT_SHOULDER, 0);
        assert_eq!(lt, 0.0);

        apply_driving_overrides(&cfg, &[], MB_LEFT, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
        assert_ne!(buttons & RIGHT_SHOULDER, 0);

        let mut wheel_buttons = 0u32;
        apply_driving_overrides(&cfg, &[], MB_LEFT, true, false, &mut wheel_buttons, &mut lt, &mut rt, &mut ly);
        assert_eq!(wheel_buttons & RIGHT_SHOULDER, 0);
    }

    #[test]
    fn bound_keys_reflect_controls_ini_and_mouse_buttons() {
        use pegasus_core::pad::PadControl as C;
        let bound = bound_keys_of(&default_bindings());
        assert_eq!(keys_of(&bound, C::Y), vec![b'F']);
        assert_eq!(keys_of(&bound, C::X), vec![0x20]);
        assert_eq!(keys_of(&bound, C::A), vec![0x10, 0x0D]);
        assert_eq!(keys_of(&bound, C::LeftStick), vec![0x11]);
        assert_eq!(keys_of(&bound, C::RightStick), vec![b'C', 0x04]);
        assert_eq!(keys_of(&bound, C::LeftShoulder), vec![0x09, 0x05]);
        assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01, b'X']);
        assert_eq!(keys_of(&bound, C::LeftTrigger), vec![0x02, b'Z']);
        assert_eq!(keys_of(&bound, C::LeftStickUp), vec![b'W']);
        assert_eq!(keys_of(&bound, C::RightStickUp), vec![pegasus_core::pad::VK_MOUSE_UP]);
        assert_eq!(keys_of(&bound, C::RightStickDown), vec![pegasus_core::pad::VK_MOUSE_DOWN]);
        assert_eq!(keys_of(&bound, C::RightStickLeft), vec![pegasus_core::pad::VK_MOUSE_LEFT]);
        assert_eq!(keys_of(&bound, C::RightStickRight), vec![pegasus_core::pad::VK_MOUSE_RIGHT]);

        // Every PadControl in both Modern PC and Classic PC profiles produces a non-empty PC key-cap.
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
    fn open_map_macro_holds_menu_to_open_toggles_b_to_close_and_persists_in_ini() {
        // Default binding is M and exposed in CONTROLS beside Pause/Menu.
        let map_meta = CONTROLS.iter().find(|m| m.key == "map").expect("map control in CONTROLS");
        assert_eq!(map_meta.default_text, "M");
        assert_eq!(default_bindings().map_vks, vec![b'M']);
        assert_eq!(build_bindings(&parse_ini_text("map = Tab\n")).map_vks, vec![0x09]);
        assert!(build_bindings(&parse_ini_text("map = none\n")).map_vks.is_empty());
        assert_eq!(build_bindings(&preset_map(Profile::Classic)).map_vks, vec![b'M']);
        // Binding map to Mouse4 claims Mouse4 away from default LB.
        let b_m4 = build_bindings(&parse_ini_text("map = Mouse4\n"));
        assert_eq!(eval_buttons(&b_m4, &[], MB_X1, false, false, false), 0);

        // Tap M while map closed -> holds MENU for 550 ms even after M is released.
        let mut m = MapMacro::default();
        assert_eq!(m.poll(false, false, 1_000), 0);
        assert_eq!(m.poll(true, false, 10_000), MENU);
        assert_eq!(m.poll(false, false, 50_000), MENU);
        assert_eq!(m.poll(false, false, 559_999), MENU);
        assert_eq!(m.poll(false, false, 560_000), 0);

        // Re-tap while already opening does not extend the 550 ms hold past the title's threshold.
        assert_eq!(m.poll(true, false, 600_000), MENU);
        assert_eq!(m.poll(false, false, 650_000), MENU);
        assert_eq!(m.poll(true, false, 700_000), MENU);
        assert_eq!(m.poll(false, false, 1_150_000), 0);

        // Releases MENU early as soon as map reports open.
        assert_eq!(m.poll(true, false, 2_000_000), MENU);
        assert_eq!(m.poll(true, true, 2_200_000), 0);
        // Holding M across map open does not re-trigger Closing until released & pressed again.
        assert_eq!(m.poll(true, true, 2_250_000), 0);
        assert_eq!(m.poll(false, true, 2_300_000), 0);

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
            assert_eq!(parse_vk(&name), Some(vk), "round-trip failed for {vk:#x} ({name})");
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
    #[test]
    fn modern_default_binds_no_flight_or_drag_keys() {
        let b = build_bindings(&HashMap::new());
        assert!(!b.flight.any());
        assert!(b.left_drag_vks.is_empty() && b.right_drag_vks.is_empty());
        // The Modern PC profile is still a file that binds nothing.
        assert_eq!(infer_profile(&HashMap::new()), Profile::Modern);
        let mut modern = HashMap::new();
        modern.insert("profile".to_owned(), "modern".to_owned());
        assert_eq!(with_preset_additions(&modern, Profile::Modern), modern);
    }

    #[test]
    fn classic_preset_flies_with_upstream_gta_vi_keys_and_the_numpad() {
        let b = build_bindings(&preset_map(Profile::Classic));
        let f = &b.flight;
        // Throttle: Num+ / Num- (LMB / RMB are the throttle triggers themselves).
        assert_eq!(f.throttle_up, vec![0x6B]);
        assert_eq!(f.throttle_down, vec![0x6D]);
        // #482's keys first, the numpad as the alternate.
        assert_eq!(f.yaw_left, vec![b'Q', 0x67]);
        assert_eq!(f.yaw_right, vec![b'E', 0x69]);
        assert_eq!(f.pitch_down, vec![b'W', 0x68], "W / Num8: nose down");
        assert_eq!(f.pitch_up, vec![b'S', 0x65], "S / Num5: nose up");
        assert_eq!(f.roll_left, vec![b'A', 0x64]);
        assert_eq!(f.roll_right, vec![b'D', 0x66]);
        assert_eq!(f.fire, vec![0x20, 0x60]);
        assert_eq!(f.gear, vec![b'G']);
        // No key does two flight actions.
        let all: Vec<u8> = f.all().collect();
        let mut unique = all.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(all.len(), unique.len(), "a key is bound to two flight actions: {all:?}");
        assert_eq!(b.left_drag_vks, vec![0x05]);
        assert_eq!(b.right_drag_vks, vec![0x06]);
        for k in PRESET_ADDITIONS {
            assert!(CLASSIC_PRESET.iter().any(|&(n, _)| n == *k), "{k} is not in the preset");
            assert!(CONTROLS.iter().any(|m| m.key == *k && m.default_text == "none"), "{k}: unbound by default");
        }
    }

    #[test]
    fn a_classic_file_from_before_the_flight_keys_stays_classic_and_takes_them() {
        // The user's file: profile = classic with the layout as it shipped.
        let mut old = preset_map(Profile::Classic);
        for k in PRESET_ADDITIONS {
            old.remove(*k);
        }
        old.insert("profile".to_owned(), "classic".to_owned());
        assert_eq!(infer_profile(&old), Profile::Classic);
        let filled = with_preset_additions(&old, Profile::Classic);
        assert_eq!(filled.get("flight_pitch_down").map(String::as_str), Some("W, NUM8"));
        assert_eq!(filled.get("left_stick_drag").map(String::as_str), Some("MOUSE4"));
        // Without the profile line, the old exact layout is Classic PC too.
        old.remove("profile");
        assert_eq!(infer_profile(&old), Profile::Classic);
        // An edited old binding is still Custom; additions are not forced on Custom.
        old.insert("jump".to_owned(), "J".to_owned());
        assert_eq!(infer_profile(&old), Profile::Custom);
        assert!(!build_bindings(&with_preset_additions(&old, Profile::Custom)).flight.any());
        // A flight key the user cleared is respected (not refilled): Custom.
        let mut cleared = preset_map(Profile::Classic);
        cleared.insert("profile".to_owned(), "classic".to_owned());
        cleared.insert("flight_pitch_down".to_owned(), "none".to_owned());
        assert_eq!(infer_profile(&cleared), Profile::Custom);
    }

    #[test]
    fn switching_to_modern_removes_flight_and_drag_keys() {
        let mut text = "sensitivity = 2.0\nflight_pitch_down = NUM8\nleft_stick_drag = MOUSE4\nprofile = classic\n".to_owned();
        let mut entries = parse_ini_text(&text);
        apply_profile_to(&mut text, &mut entries, Profile::Modern);
        let parsed = parse_ini_text(&text);
        assert!(!parsed.contains_key("flight_pitch_down"));
        assert!(!parsed.contains_key("left_stick_drag"));
        assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.0"));
        apply_profile_to(&mut text, &mut entries, Profile::Classic);
        let parsed = parse_ini_text(&text);
        assert_eq!(parsed.get("flight_roll_right").map(String::as_str), Some("D, NUM6"));
        assert_eq!(infer_profile(&parsed), Profile::Classic);
    }

    fn fly(b: &Bindings, keys: &[KeyState], mb: u32) -> (u32, f32, f32, f32, f32) {
        let mut buttons = eval_flight_buttons(b, keys, mb, true);
        let (mut lt, mut rt) = (0.0, 0.0);
        let mut lx = 0.0;
        let mut ly = 0.0;
        apply_flight_overrides(b, keys, mb, &mut buttons, &mut lt, &mut rt, &mut lx, &mut ly);
        (buttons, lt, rt, lx, ly)
    }

    #[test]
    fn pilot_seat_keys_map_to_gta_vi_pad_flight_controls() {
        let b = build_bindings(&preset_map(Profile::Classic));
        // Each action by its upstream key and by its numpad key: the same pad input.
        // W / Num8 nose down (stick forward), S / Num5 nose up (stick back): no throttle.
        for vk in [b'W', 0x68] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 0.0, 1.0));
        }
        for vk in [b'S', 0x65] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 0.0, -1.0));
        }
        // A / Num4 roll left, D / Num6 roll right (left stick), not yaw.
        for vk in [b'A', 0x64] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, -1.0, 0.0));
        }
        for vk in [b'D', 0x66] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 1.0, 0.0));
        }
        // Q / Num7 yaw left (X), E / Num9 yaw right (B): not cover (RB), not LB / RB.
        for vk in [b'Q', 0x67] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (X, 0.0, 0.0, 0.0, 0.0));
        }
        for vk in [b'E', 0x69] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (B, 0.0, 0.0, 0.0, 0.0));
        }
        // Num+ throttle up (RT), Num- throttle down (LT).
        assert_eq!(fly(&b, &[ks(0x6B)], 0), (0, 0.0, 1.0, 0.0, 0.0));
        assert_eq!(fly(&b, &[ks(0x6D)], 0), (0, 1.0, 0.0, 0.0, 0.0));
        // Space / Num0 fire (RB), it does not jump / handbrake (A).
        for vk in [0x20, 0x60] {
            assert_eq!(fly(&b, &[ks(vk)], 0).0, RIGHT_SHOULDER);
        }
        // G landing gear (L3), not walk.
        assert_eq!(fly(&b, &[ks(b'G')], 0).0, LEFT_STICK);
        // LMB / RMB keep RT / LT (the triggers mnk_pad sets are not cleared).
        let (mut buttons, mut lt, mut rt, mut lx, mut ly) = (0, 1.0, 1.0, 0.0, 0.0);
        apply_flight_overrides(&b, &[], MB_LEFT | MB_RIGHT, &mut buttons, &mut lt, &mut rt, &mut lx, &mut ly);
        assert_eq!((lt, rt), (1.0, 1.0));
        // Diagonals: nose up + roll right together.
        let (_, _, _, lx, ly) = fly(&b, &[ks(0x65), ks(0x66)], 0);
        assert_eq!((lx, ly), (1.0, -1.0));
        // The key and its numpad twin together do not double the stick.
        assert_eq!(fly(&b, &[ks(b'W'), ks(0x68)], 0).4, 1.0);
    }

    #[test]
    fn flight_keys_win_over_their_on_foot_button_and_free_move_keys_still_steer() {
        // Custom: Num8 also bound to D-pad Up, W left as a move key only.
        let b = build_bindings(&parse_ini_text(
            "dpad_up = NUM8\nflight_pitch_down = NUM8\nflight_yaw_left = Q\n",
        ));
        let (buttons, _, rt, _, ly) = fly(&b, &[ks(0x68)], 0);
        assert_eq!(buttons & UP, 0, "Num8 flies, it does not press D-pad Up");
        assert_eq!(ly, 1.0);
        assert_eq!(rt, 0.0);
        // Q is yaw (X), not cover (RB); W still pushes the left stick.
        assert_eq!(fly(&b, &[ks(b'Q')], 0).0, X);
        assert_eq!(fly(&b, &[ks(b'W')], 0).4, 1.0);
        // Off the pilot seat nothing changes: Num8 is D-pad Up, Q is cover.
        assert_eq!(eval_buttons(&b, &[ks(0x68)], 0, false, false, false), UP);
        assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, false, false, false), RIGHT_SHOULDER);
    }

    #[test]
    fn flight_keys_accept_the_compact_spelling_of_upstream_pr_794() {
        let b = build_bindings(&parse_ini_text("FlightPitchDown = Num8\nflightyawleft = Q\nFlightFire = Mouse4, Space\nflightgear = G\n"));
        assert_eq!(b.flight.pitch_down, vec![0x68]);
        assert_eq!(b.flight.yaw_left, vec![b'Q']);
        assert_eq!(parse_vk("NumAdd"), Some(0x6B));
        assert_eq!(vk_name(0x6D), "NumSubtract");
        assert_eq!(b.flight.fire, vec![0x05, 0x20]);
        assert_eq!(b.flight.gear, vec![b'G']);
        // Flying with a fire key: Space does not also jump, and Mouse4 is not LB.
        assert_eq!(fly(&b, &[ks(0x20)], 0).0, RIGHT_SHOULDER);
        assert_eq!(fly(&b, &[], MB_X1).0, RIGHT_SHOULDER);
    }

    #[test]
    fn puzzle_drag_holds_its_place_and_turns_round_the_rim() {
        let range = 400.0;
        // 200 counts right: half a stick, held while the mouse rests.
        let p = drag_step((0.0, 0.0), 200.0, 0.0, range, false);
        assert!((p.0 - 0.5).abs() < 1e-6 && p.1 == 0.0);
        assert_eq!(drag_step(p, 0.0, 0.0, range, false), p);
        // Mouse up (negative counts) is stick up; invert_y flips it.
        assert!(drag_step((0.0, 0.0), 0.0, -400.0, range, false).1 > 0.99);
        assert!(drag_step((0.0, 0.0), 0.0, -400.0, range, true).1 < -0.99);
        // Pushed past the rim it stays on the unit circle and turns with the mouse.
        let rim = drag_step((0.0, 0.0), 4000.0, 0.0, range, false);
        assert!((rim.0 - 1.0).abs() < 1e-6);
        let turned = drag_step(rim, 0.0, -400.0, range, false);
        assert!((turned.0.hypot(turned.1) - 1.0).abs() < 1e-5);
        assert!(turned.1 > 0.5, "moving up at the right rim turns it upward");
        // Output: tiny drags rest, others clear the dead zone keeping the angle.
        assert_eq!(drag_output((0.01, 0.0)), (0.0, 0.0));
        let o = drag_output((0.1, 0.1));
        assert!((o.0 - o.1).abs() < 1e-6 && o.0.hypot(o.1) > DRAG_DEAD_ZONE);
        let full = drag_output((1.0, 0.0));
        assert!((full.0 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn puzzle_drag_recenters_on_release_and_starts_from_the_center() {
        let mut slot = None;
        assert!(advance_drag(&mut slot, true, 400.0, 0.0, 400.0, false).is_some());
        let held = advance_drag(&mut slot, true, 0.0, 0.0, 400.0, false).unwrap();
        assert!((held.0 - 1.0).abs() < 1e-5 && held.1 == 0.0, "held where the mouse left it");
        assert_eq!(advance_drag(&mut slot, false, 50.0, 0.0, 400.0, false), None);
        assert_eq!(slot, None);
        let again = advance_drag(&mut slot, true, 0.0, 0.0, 400.0, false);
        assert_eq!(again, Some((0.0, 0.0)), "a new hold starts centered");
    }

    #[test]
    fn side_buttons_bound_to_a_drag_do_not_press_lb_rb_or_show_in_prompts() {
        let b = build_bindings(&preset_map(Profile::Classic));
        assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, true), 0);
        assert_eq!(eval_buttons(&b, &[], MB_X2, false, false, true), 0);
        use pegasus_core::pad::PadControl as C;
        let bound = bound_keys_of(&b);
        assert!(!keys_of(&bound, C::LeftShoulder).contains(&0x05));
        assert!(!keys_of(&bound, C::RightShoulder).contains(&0x06));
        // Modern PC default: the side buttons are still LB / RB.
        let d = default_bindings();
        assert_eq!(eval_buttons(&d, &[], MB_X1, false, false, true), LEFT_SHOULDER);
        assert_eq!(eval_buttons(&d, &[], MB_X2, false, false, true), RIGHT_SHOULDER);
    }

    #[test]
    fn melee_adds_a_key_for_x_beside_jump() {
        let mouse4 = |b: &Bindings| eval_buttons(b, &[], MB_X1, false, false, false);
        let space = |b: &Bindings| eval_buttons(b, &[ks(0x20)], 0, false, false, false);
        let b = build_bindings(&parse_ini_text("jump = SPACE\nmelee = Mouse4\n"));
        assert_eq!(mouse4(&b), X, "Mouse4 presses X, not LB");
        assert_eq!(space(&b), X, "Space still jumps");
        let b = build_bindings(&parse_ini_text("melee = Mouse4\n"));
        assert_eq!(space(&b), X, "Space still jumps");
        let b = build_bindings(&parse_ini_text("jump = none\nmelee = Mouse4\n"));
        assert_eq!(mouse4(&b), X);
        assert_eq!(space(&b), 0);
    }

    #[test]
    #[cfg(windows)]
    fn gamepad_cursor_hides_only_over_foreground_client_area() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;
        assert!(should_hide_pad_cursor(wm::WM_SETCURSOR, wm::HTCLIENT as isize, true));
        assert!(!should_hide_pad_cursor(wm::WM_SETCURSOR, wm::HTCAPTION as isize, true));
        assert!(!should_hide_pad_cursor(wm::WM_SETCURSOR, wm::HTLEFT as isize, true));
        assert!(!should_hide_pad_cursor(wm::WM_SETCURSOR, wm::HTCLIENT as isize, false));
        assert!(!should_hide_pad_cursor(wm::WM_MOUSEMOVE, wm::HTCLIENT as isize, true));
    }

    #[test]
    #[cfg(windows)]
    fn on_the_map_the_wheel_mode_keeps_the_mouse_and_gives_the_map_the_wheel_alone() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;
        assert_eq!(map_route(true, wm::WM_MOUSEWHEEL), MapRoute { let_go: false, to_map: true });
        assert_eq!(map_route(true, wm::WM_MOUSEMOVE), MapRoute { let_go: false, to_map: false });
        assert_eq!(map_route(true, wm::WM_LBUTTONDOWN), MapRoute { let_go: false, to_map: false });
        assert_eq!(map_route(false, wm::WM_MOUSEMOVE), MapRoute { let_go: true, to_map: true });
        assert_eq!(map_route(false, wm::WM_INPUT), MapRoute { let_go: true, to_map: false });
    }

    #[test]
    fn raw_input_registration_and_focus_ownership_retarget_on_capture() {
        assert!(needs_raw_input_registration(0, 0x100, false));
        assert!(!needs_raw_input_registration(0x100, 0x100, true));
        assert!(!needs_raw_input_registration(0x100, 0x200, false));
        assert!(needs_raw_input_registration(0x100, 0x200, true));
        assert!(owns_window_focus(0x200, 0x100, 0x200));
        assert!(!owns_window_focus(0x200, 0x100, 0x100));
        assert!(owns_window_focus(0, 0x100, 0x100));
        assert!(!owns_window_focus(0, 0x100, 0x200));
    }

}
