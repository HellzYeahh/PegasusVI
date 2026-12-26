//! Official-grade Rockstar PC Native Mouse & Keyboard engine for PegasusVI
//! (`PEGASUS_CONTROLS=auto|mnk|pad`) and pointer routing for the `F1` overlay.
//!
//! Architecture:
//! - Data-driven virtual-key codec (`VK_CODEC`) and `controls.ini` schema v2 store
//!   with UTF-16/ANSI resilience, `PC Native` / `Classic PC` / `Custom` presets,
//!   and automatic in-memory v1 -> v2 Modern migration.
//! - Six live `PromptContext` bindings (`OnFoot`, `Menu`, `Wheel`, `LockOn`,
//!   `Vehicle`, `Aircraft`) published to Scaleform key-cap prompts.
//! - Window-thread cursor & message router handling `F1` Settings, `mod_bridge`,
//!   World Map (`crate::mapmouse`), centered window-clipped `Tab` radial wheel
//!   cursor, center-pinned 1x1 gameplay capture, and Raw Input ingestion.
//! - Pure evaluation pipeline (`mnk_pad`) combining direct 1:1 camera handoff,
//!   velocity-filtered stick look, puzzle analog drags, GTA V PC driving & pilot
//!   aircraft controls, unarmed `RMB` lock-on prompts, unarmed `LMB` melee, and
//!   1-tap `M` World Map toggle.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    AtomicBool, AtomicI64, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use pegasus_core::pad::PadControl;
use pegasus_game::prompts::{PromptContext, PromptPreference};

use crate::mapmouse as world_map;
use crate::mousehook as cam_hook;
use crate::vehicle as veh;

use super as gi;

#[cfg(windows)]
use windows_sys::Win32::Foundation as win_found;
#[cfg(windows)]
use windows_sys::Win32::Graphics::Gdi as win_gdi;
#[cfg(windows)]
use windows_sys::Win32::UI::Input as win_input;
#[cfg(windows)]
use windows_sys::Win32::UI::WindowsAndMessaging as win_msg;

const ZERO_AXIS: (f32, f32) = (0.0, 0.0);

#[inline]
fn settings_overlay_open() -> bool {
    crate::settings::is_open()
}

// ============================================================================
// Public configuration enums & control metadata
// ============================================================================

/// Active host input routing mode (`PEGASUS_CONTROLS` / `controls.ini` `input_mode`).
#[derive(Debug, Default, PartialEq, Eq, Clone, Copy)]
pub enum ControlsMode {
    #[default]
    Auto = 0,
    Mnk = 1,
    Pad = 2,
}

impl ControlsMode {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Mnk, Self::Pad];

    pub const fn as_str(self) -> &'static str {
        const LABELS: [&str; 3] = ["auto", "mnk", "pad"];
        LABELS[self as usize]
    }

    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            2 => Self::Pad,
            1 => Self::Mnk,
            _ => Self::Auto,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let token = raw.trim().to_ascii_lowercase();
        match token.as_str() {
            "pad" | "controller" | "gamepad" => Some(Self::Pad),
            "mnk" | "kbm" | "kb" | "mouse" | "keyboard" => Some(Self::Mnk),
            "" | "auto" | "default" => Some(Self::Auto),
            _ => None,
        }
    }
}

/// Vehicle camera auto-center policy (`vehicle_auto_center` / `PEGASUS_VEHICLE_AUTO_CENTER`).
#[derive(Debug, Default, PartialEq, Eq, Clone, Copy)]
pub enum AutoCenterMode {
    #[default]
    On = 0,
    Auto = 1,
    Off = 2,
}

type VehicleCamHold = AutoCenterMode;

impl VehicleCamHold {
    pub const ALL: [Self; 3] = [Self::On, Self::Auto, Self::Off];

    const fn meta(self) -> (&'static str, &'static str) {
        const SPECS: [(&str, &str); 3] = [("on", "1"), ("auto", "auto"), ("off", "0")];
        SPECS[self as usize]
    }

    pub const fn as_str(self) -> &'static str {
        self.meta().0
    }

    pub const fn ini_value(self) -> &'static str {
        self.meta().1
    }

    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Self::On,
            2 => Self::Off,
            _ if raw == 1 => Self::Auto,
            _ => Self::On,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "no" | "off" | "false" => Some(Self::Off),
            "1" | "yes" | "on" | "true" => Some(Self::On),
            "pc" | "delay" | "auto" => Some(Self::Auto),
            _ => None,
        }
    }
}

/// Preset profile selectable in `F1 -> Controls`.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum BindingProfile {
    Classic,
    Modern,
    Custom,
}

pub(crate) type Profile = BindingProfile;

impl BindingProfile {
    pub(crate) const ALL: [Self; 3] = [Self::Modern, Self::Classic, Self::Custom];

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Classic => "classic",
            Self::Custom => "custom",
            Self::Modern => "modern",
        }
    }

    pub(crate) const fn i18n_key(self) -> &'static str {
        match self {
            Self::Classic => "controls.profile.classic",
            Self::Custom => "controls.profile.custom",
            Self::Modern => "controls.profile.modern",
        }
    }

    fn decode(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "classic" => Some(Self::Classic),
            "custom" => Some(Self::Custom),
            "modern" | "default" => Some(Self::Modern),
            _ => None,
        }
    }

    fn preset_pairs(self) -> impl Iterator<Item = (&'static str, &'static str)> {
        let block = match self {
            Self::Classic => CLASSIC_LAYOUT_SPEC,
            Self::Modern | Self::Custom => "",
        };
        parse_spec_pairs(block)
    }
}

pub(crate) type StaticText = &'static str;

/// Metadata for a single live-rebindable row in `F1 -> Controls`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ControlDescriptor {
    pub(crate) key: StaticText,
    pub(crate) legacy_keys: &'static [StaticText],
    pub(crate) label: StaticText,
    pub(crate) about: StaticText,
    pub(crate) default_bind: StaticText,
}

pub(crate) type ControlMeta = ControlDescriptor;
type ControlCatalog = &'static [ControlMeta];

impl ControlDescriptor {
    const fn aliased(
        key: StaticText,
        legacy_keys: &'static [StaticText],
        label: StaticText,
        about: StaticText,
        default_bind: StaticText,
    ) -> Self {
        Self {
            key,
            legacy_keys,
            label,
            about,
            default_bind,
        }
    }

    const fn direct(
        key: StaticText,
        label: StaticText,
        about: StaticText,
        default_bind: StaticText,
    ) -> Self {
        Self::aliased(key, &[], label, about, default_bind)
    }

    const fn unbound(key: StaticText, label: StaticText, about: StaticText) -> Self {
        Self::aliased(key, &[], label, about, "none")
    }
}

const INI_DRAG_LEFT: &str = "left_stick_drag";
const INI_DRAG_RIGHT: &str = "right_stick_drag";
const INI_FLIGHT_THROTTLE_UP: &str = "flight_throttle_up";
const INI_FLIGHT_THROTTLE_DOWN: &str = "flight_throttle_down";
const INI_FLIGHT_YAW_LEFT: &str = "flight_yaw_left";
const INI_FLIGHT_YAW_RIGHT: &str = "flight_yaw_right";
const INI_FLIGHT_PITCH_DOWN: &str = "flight_pitch_down";
const INI_FLIGHT_PITCH_UP: &str = "flight_pitch_up";
const INI_FLIGHT_ROLL_LEFT: &str = "flight_roll_left";
const INI_FLIGHT_ROLL_RIGHT: &str = "flight_roll_right";
const INI_FLIGHT_FIRE: &str = "flight_fire";
const INI_FLIGHT_GEAR: &str = "flight_gear";

/// Ordered rebindable control catalog presented in `F1 -> Controls`.
pub(crate) const CONTROLS: ControlCatalog = &[
    ControlMeta::unbound(
        "walk",
        "Walk (hold)",
        "Hold to walk slowly (scales left stick to walk_scale, default 0.4). Unbound unless set here or via PEGASUS_WALK_KEY.",
    ),
    ControlMeta::aliased(
        "move_up",
        &["moveup"],
        "Move forward / Gas",
        "Move forward on foot, or accelerate while driving when Keyboard Driving is On.",
        "W",
    ),
    ControlMeta::aliased(
        "move_down",
        &["movedown"],
        "Move backward / Brake",
        "Move backward on foot, or brake/reverse while driving when Keyboard Driving is On.",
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
        "Xbox A: sprint on foot (menus confirm with Enter / Space).",
        "Shift",
    ),
    ControlMeta::aliased(
        "jump",
        &["x", "melee"],
        "Jump / Climb (X)",
        "Xbox X: jump or climb on foot (Tab cycles drive-by weapons in vehicles).",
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
    ControlMeta::direct(
        "interact",
        "Interact / Context (E)",
        "D-pad Right on foot, Greet during RMB lock-on, Next item in Tab wheel, Next tab in menus.",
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
    ControlMeta::direct(
        "focus",
        "Focus / Eagle Eye (LS+RS)",
        "Presses LS + RS together in one button (default CapsLock, Mouse3).",
        "CapsLock, Mouse3",
    ),
    ControlMeta::direct(
        "handbrake",
        "Driving handbrake (A)",
        "Vehicle handbrake when Keyboard Driving is On (yields to X in Cinematic Camera for Auto Drive).",
        "Space",
    ),
    ControlMeta::direct(
        "horn",
        "Horn (in vehicle)",
        "Hold to sound the horn while driving (presses LS; requires Keyboard Driving).",
        "E",
    ),
    ControlMeta::direct(
        "radio_wheel",
        "Radio / Vehicle menu",
        "While driving (Keyboard Driving): presses D-pad Left for radio / vehicle menu.",
        "Q",
    ),
    ControlMeta::direct(
        "headlights",
        "Headlights (in vehicle)",
        "While driving (Keyboard Driving): toggles headlights / convertible roof (D-pad Right).",
        "H",
    ),
    ControlMeta::direct(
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
    ControlMeta::unbound(
        INI_DRAG_LEFT,
        "Left stick mouse drag (hold)",
        "While held, drags the analog left stick with the mouse for lock/dial minigames (Classic: Mouse4).",
    ),
    ControlMeta::unbound(
        INI_DRAG_RIGHT,
        "Right stick mouse drag (hold)",
        "While held, drags the analog right stick with the mouse for lock/dial minigames (Classic: Mouse5).",
    ),
    ControlMeta::direct(
        INI_FLIGHT_THROTTLE_UP,
        "Flight: throttle up / ascend",
        "Active in pilot seat: increases throttle or helicopter collective (RT).",
        "W, NumAdd",
    ),
    ControlMeta::direct(
        INI_FLIGHT_THROTTLE_DOWN,
        "Flight: throttle down / descend",
        "Active in pilot seat: reduces throttle or helicopter collective (LT).",
        "S, NumSubtract",
    ),
    ControlMeta::direct(
        INI_FLIGHT_YAW_LEFT,
        "Flight: rudder left (X)",
        "Active in pilot seat: yaws aircraft left via Xbox X.",
        "A, Num7",
    ),
    ControlMeta::direct(
        INI_FLIGHT_YAW_RIGHT,
        "Flight: rudder right (B)",
        "Active in pilot seat: yaws aircraft right via Xbox B.",
        "D, Num9",
    ),
    ControlMeta::direct(
        INI_FLIGHT_PITCH_DOWN,
        "Flight: pitch nose down",
        "Active in pilot seat: pitches aircraft forward via left stick up.",
        "Num8, Up",
    ),
    ControlMeta::direct(
        INI_FLIGHT_PITCH_UP,
        "Flight: pitch nose up",
        "Active in pilot seat: pitches aircraft back via left stick down.",
        "Num5, Down",
    ),
    ControlMeta::direct(
        INI_FLIGHT_ROLL_LEFT,
        "Flight: bank left",
        "Active in pilot seat: rolls aircraft left via left stick left.",
        "Num4, Left",
    ),
    ControlMeta::direct(
        INI_FLIGHT_ROLL_RIGHT,
        "Flight: bank right",
        "Active in pilot seat: rolls aircraft right via left stick right.",
        "Num6, Right",
    ),
    ControlMeta::direct(
        INI_FLIGHT_FIRE,
        "Flight: fire weapons (RB)",
        "Active in pilot seat: fires aircraft weapons via RB.",
        "Space, Mouse1, Num0",
    ),
    ControlMeta::direct(
        INI_FLIGHT_GEAR,
        "Flight: landing gear (L3)",
        "Active in pilot seat: retracts or deploys landing gear via L3.",
        "G",
    ),
];

// ============================================================================
// Constants & atomic live state
// ============================================================================

const SCHEMA_VER: u32 = 2;
const SENS_RANGE: (f32, f32) = (0.05, 10.0);
const ADS_RANGE: (f32, f32) = (0.10, 2.00);
const DEFAULT_WALK_LEN: f32 = 0.4;
const MAP_HINT_TTL_US: u64 = 50_000;
const WM_SYNC_MENU_CURSOR: u32 = 0x8050;
const WM_SYNC_WHEEL_CURSOR: u32 = 0x8051;
/// `F9` toggles forced on-foot bindings (deliberately off `F5` so external trainers never conflict).
const FORCE_ON_FOOT_VK: usize = 0x78;

const MOUSE_BTN_L: u32 = 0x01;
const MOUSE_BTN_R: u32 = 0x02;
const MOUSE_BTN_M: u32 = 0x04;
const MOUSE_BTN_X1: u32 = 0x08;
const MOUSE_BTN_X2: u32 = 0x10;

mod mouse_vk {
    pub const LMB: u8 = 0x01;
    pub const RMB: u8 = 0x02;
    pub const MMB: u8 = 0x04;
    pub const X1: u8 = 0x05;
    pub const X2: u8 = 0x06;
}

const DRAG_DEADZONE: f32 = 0.24;
const DRAG_REST_EPS: f32 = 0.02;
const DRAG_DEFAULT_RANGE: f32 = 400.0;

const MAP_OPEN_PULSE_US: u64 = 150_000;
const MAP_CLOSE_PULSE_US: u64 = 150_000;

static DELTA_X: AtomicI64 = AtomicI64::new(0);
static DELTA_Y: AtomicI64 = AtomicI64::new(0);
static WHEEL_TICKS: AtomicI64 = AtomicI64::new(0);
static HELD_MOUSE_MASK: AtomicU32 = AtomicU32::new(0);
static POINTER_LOCKED: AtomicBool = AtomicBool::new(false);
static RESTORE_AFTER_MENU: AtomicBool = AtomicBool::new(false);
static ACTIVE_HWND: AtomicUsize = AtomicUsize::new(0);

static CONFIG_READY: AtomicBool = AtomicBool::new(false);
static MODE_ATOMIC: AtomicU8 = AtomicU8::new(ControlsMode::Auto as u8);
static DIRECT_CAM_ATOMIC: AtomicBool = AtomicBool::new(true);
static MAP_MOUSE_ATOMIC: AtomicBool = AtomicBool::new(true);
static PROMPT_PREF_ATOMIC: AtomicU8 = AtomicU8::new(PromptPreference::Auto as u8);
static REBIND_ACTIVE: AtomicBool = AtomicBool::new(false);
static REBIND_ARMED: AtomicBool = AtomicBool::new(false);
static REBIND_CAPTURED_MOUSE: AtomicU8 = AtomicU8::new(0);
static CONFIG_GEN: AtomicU64 = AtomicU64::new(0);
static BASE_SENS_BITS: AtomicU32 = AtomicU32::new(0);
static ADS_MULT_BITS: AtomicU32 = AtomicU32::new(0);
static INVERT_PITCH_ATOMIC: AtomicBool = AtomicBool::new(false);
static INVERT_WHEEL_ATOMIC: AtomicBool = AtomicBool::new(false);
static MELEE_ON_LMB: AtomicBool = AtomicBool::new(true);
static MELEE_SENDBIT_X: AtomicBool = AtomicBool::new(false);
static AIMING_ARMED_NOW: AtomicBool = AtomicBool::new(false);
static WALK_LEN_BITS: AtomicU32 = AtomicU32::new(0);
static AUTOCENTER_ATOMIC: AtomicU8 = AtomicU8::new(AutoCenterMode::On as u8);
static KBD_DRIVING_ATOMIC: AtomicBool = AtomicBool::new(true);
static RELEASED_FOR_MAP: AtomicBool = AtomicBool::new(false);
static WHEEL_UI_WANTED: AtomicBool = AtomicBool::new(false);
static WHEEL_UI_SHOWN: AtomicBool = AtomicBool::new(false);
static WHEEL_UI_RESTORE_LOCK: AtomicBool = AtomicBool::new(false);
static WHEEL_VEC_X_BITS: AtomicU32 = AtomicU32::new(0);
static WHEEL_VEC_Y_BITS: AtomicU32 = AtomicU32::new(0);
static RSTICK_MOUSE_HELD: AtomicBool = AtomicBool::new(false);
static MAP_HINT_OPEN: AtomicBool = AtomicBool::new(false);
static MAP_HINT_STAMP_US: AtomicU64 = AtomicU64::new(0);
static FORCE_ON_FOOT: AtomicBool = AtomicBool::new(false);
static DRAG_RANGE_BITS: AtomicU32 = AtomicU32::new(0);
static FLIGHT_MOUSE_ON: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct WindowOwnership {
    raw_sink_hwnd: usize,
    captured_hwnd: usize,
}

impl WindowOwnership {
    fn needs_registration(&self, hwnd: usize, force_switch: bool) -> bool {
        if hwnd == 0 || self.raw_sink_hwnd == hwnd {
            return false;
        }
        force_switch || self.raw_sink_hwnd == 0
    }

    fn matches_loss_owner(&self, hwnd: usize) -> bool {
        if hwnd == 0 {
            return false;
        }
        if self.captured_hwnd != 0 {
            self.captured_hwnd == hwnd
        } else {
            self.raw_sink_hwnd == 0 || self.raw_sink_hwnd == hwnd
        }
    }
}

static WINDOW_OWNER: Mutex<WindowOwnership> = Mutex::new(WindowOwnership {
    raw_sink_hwnd: 0,
    captured_hwnd: 0,
});

// ============================================================================
// Data-driven Virtual-Key codec
// ============================================================================

struct VkSpec {
    code: u8,
    canonical: StaticText,
    tokens: &'static [StaticText],
}

const fn vk_spec(code: u8, canonical: StaticText, tokens: &'static [StaticText]) -> VkSpec {
    VkSpec {
        code,
        canonical,
        tokens,
    }
}

const VK_CODEC: &[VkSpec] = &[
    vk_spec(mouse_vk::LMB, "Mouse1", &["MOUSE1", "LMB", "LEFTMOUSE"]),
    vk_spec(mouse_vk::RMB, "Mouse2", &["MOUSE2", "RMB", "RIGHTMOUSE"]),
    vk_spec(mouse_vk::MMB, "Mouse3", &["MOUSE3", "MMB"]),
    vk_spec(mouse_vk::X1, "Mouse4", &["MOUSE4", "XBUTTON1"]),
    vk_spec(mouse_vk::X2, "Mouse5", &["MOUSE5", "XBUTTON2"]),
    vk_spec(0x08, "Backspace", &["BACKSPACE", "BACK"]),
    vk_spec(0x09, "Tab", &["TAB"]),
    vk_spec(0x0D, "Enter", &["ENTER", "RETURN"]),
    vk_spec(0x10, "Shift", &["SHIFT"]),
    vk_spec(0x11, "Ctrl", &["CTRL", "CONTROL"]),
    vk_spec(0x12, "Alt", &["ALT", "MENU"]),
    vk_spec(0x14, "CapsLock", &["CAPSLOCK", "CAPS"]),
    vk_spec(0x1B, "Esc", &["ESC", "ESCAPE"]),
    vk_spec(0x20, "Space", &["SPACE", "SPACEBAR"]),
    vk_spec(0x21, "PageUp", &["PAGEUP", "PGUP"]),
    vk_spec(0x22, "PageDown", &["PAGEDOWN", "PGDN"]),
    vk_spec(0x23, "End", &["END"]),
    vk_spec(0x24, "Home", &["HOME"]),
    vk_spec(0x25, "Left", &["LEFT", "ARROW_LEFT"]),
    vk_spec(0x26, "Up", &["UP", "ARROW_UP"]),
    vk_spec(0x27, "Right", &["RIGHT", "ARROW_RIGHT"]),
    vk_spec(0x28, "Down", &["DOWN", "ARROW_DOWN"]),
    vk_spec(0x2D, "Insert", &["INSERT", "INS"]),
    vk_spec(0x2E, "Delete", &["DELETE", "DEL"]),
    vk_spec(
        0x6A,
        "NumMultiply",
        &["NUMMULTIPLY", "NUMPADMULTIPLY", "NUM*"],
    ),
    vk_spec(0x6B, "NumAdd", &["NUMADD", "NUMPADADD", "NUMPLUS", "NUM+"]),
    vk_spec(
        0x6D,
        "NumSubtract",
        &["NUMSUBTRACT", "NUMPADSUBTRACT", "NUMMINUS", "NUM-"],
    ),
    vk_spec(0x6E, "NumDecimal", &["NUMDECIMAL", "NUMPADDECIMAL", "NUM."]),
    vk_spec(0x6F, "NumDivide", &["NUMDIVIDE", "NUMPADDIVIDE", "NUM/"]),
    vk_spec(0xA0, "LShift", &["LSHIFT", "LEFT_SHIFT", "LEFTSHIFT"]),
    vk_spec(0xA1, "RShift", &["RSHIFT", "RIGHT_SHIFT", "RIGHTSHIFT"]),
    vk_spec(
        0xA2,
        "LCtrl",
        &["LCTRL", "LCONTROL", "LEFT_CTRL", "LEFTCTRL"],
    ),
    vk_spec(
        0xA3,
        "RCtrl",
        &["RCTRL", "RCONTROL", "RIGHT_CTRL", "RIGHTCTRL"],
    ),
    vk_spec(0xA4, "LAlt", &["LALT", "LMENU", "LEFT_ALT", "LEFTALT"]),
    vk_spec(0xA5, "RAlt", &["RALT", "RMENU", "RIGHT_ALT", "RIGHTALT"]),
    vk_spec(0xBA, "Semicolon", &["SEMICOLON", ";"]),
    vk_spec(0xBB, "Equals", &["EQUALS", "PLUS", "="]),
    vk_spec(0xBC, "Comma", &["COMMA", ","]),
    vk_spec(0xBD, "Minus", &["MINUS", "-"]),
    vk_spec(0xBE, "Period", &["PERIOD", "DOT", "."]),
    vk_spec(0xBF, "Slash", &["SLASH", "/"]),
    vk_spec(0xC0, "Grave", &["GRAVE", "TILDE", "`"]),
    vk_spec(0xDB, "LBracket", &["LBRACKET", "["]),
    vk_spec(0xDC, "Backslash", &["BACKSLASH", "\\"]),
    vk_spec(0xDD, "RBracket", &["RBRACKET", "]"]),
    vk_spec(0xDE, "Quote", &["QUOTE", "'"]),
];

fn decode_vk(raw: &str) -> Option<u8> {
    let up = raw.trim().to_ascii_uppercase();
    if up.len() == 1 {
        let ch = up.as_bytes()[0];
        if ch.is_ascii_alphanumeric() {
            return Some(ch);
        }
    }
    if let Some(hex_body) = up.strip_prefix("0X")
        && let Ok(parsed) = u8::from_str_radix(hex_body, 16)
    {
        return Some(parsed);
    }
    if let Some(rest) = up.strip_prefix('F')
        && let Ok(num) = rest.parse::<u8>()
        && (1..=12).contains(&num)
    {
        return Some(0x70 + num - 1);
    }
    if let Some(rest) = up.strip_prefix("NUMPAD").or_else(|| up.strip_prefix("NUM"))
        && rest.len() == 1
        && rest.as_bytes()[0].is_ascii_digit()
    {
        return Some(0x60 + (rest.as_bytes()[0] - b'0'));
    }
    VK_CODEC
        .iter()
        .find(|spec| spec.tokens.contains(&up.as_str()))
        .map(|spec| spec.code)
}

fn format_vk(code: u8) -> String {
    if code.is_ascii_uppercase() || code.is_ascii_digit() {
        return char::from(code).to_string();
    }
    if (0x70..=0x7B).contains(&code) {
        return format!("F{}", code - 0x70 + 1);
    }
    if (0x60..=0x69).contains(&code) {
        return format!("Num{}", code - 0x60);
    }
    VK_CODEC
        .iter()
        .find(|spec| spec.code == code)
        .map(|spec| spec.canonical.to_owned())
        .unwrap_or_else(|| format!("0x{code:02X}"))
}

fn collapse_modifier_vk(raw_vk: u8) -> u8 {
    match raw_vk {
        0xA0 | 0xA1 => 0x10,
        0xA2 | 0xA3 => 0x11,
        0xA4 | 0xA5 => 0x12,
        other => other,
    }
}

fn is_mouse_button_vk(vk: u8) -> bool {
    matches!(
        vk,
        mouse_vk::LMB | mouse_vk::RMB | mouse_vk::MMB | mouse_vk::X1 | mouse_vk::X2
    )
}

fn key_is_down(pressed: &[gi::KeyState], target_vk: u8) -> bool {
    match target_vk {
        0x10 => pressed
            .iter()
            .any(|k| matches!(k.virtual_key, 0x10 | 0xA0 | 0xA1)),
        0x11 => pressed
            .iter()
            .any(|k| matches!(k.virtual_key, 0x11 | 0xA2 | 0xA3)),
        0x12 => pressed
            .iter()
            .any(|k| matches!(k.virtual_key, 0x12 | 0xA4 | 0xA5)),
        vk => pressed.iter().any(|k| k.virtual_key == vk),
    }
}

fn binding_is_down(pressed: &[gi::KeyState], mouse_mask: u32, vk: u8) -> bool {
    match vk {
        mouse_vk::LMB => (mouse_mask & MOUSE_BTN_L) != 0,
        mouse_vk::RMB => (mouse_mask & MOUSE_BTN_R) != 0,
        mouse_vk::MMB => (mouse_mask & MOUSE_BTN_M) != 0,
        mouse_vk::X1 => (mouse_mask & MOUSE_BTN_X1) != 0,
        mouse_vk::X2 => (mouse_mask & MOUSE_BTN_X2) != 0,
        other => key_is_down(pressed, other),
    }
}

fn any_binding_down(pressed: &[gi::KeyState], mouse_mask: u32, vks: &[u8]) -> bool {
    vks.iter()
        .any(|&vk| binding_is_down(pressed, mouse_mask, vk))
}

// ============================================================================
// Pilot-seat aircraft bindings & main control binding map
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PilotAction {
    ThrottleUp = 0,
    ThrottleDown = 1,
    YawLeft = 2,
    YawRight = 3,
    PitchDown = 4,
    PitchUp = 5,
    RollLeft = 6,
    RollRight = 7,
    Fire = 8,
    Gear = 9,
}

impl PilotAction {
    const COUNT: usize = 10;
    const SPECS: [(Self, &'static [&'static str], &'static [u8]); Self::COUNT] = [
        (
            Self::ThrottleUp,
            &[INI_FLIGHT_THROTTLE_UP, "flightthrottleup"],
            &[b'W', 0x6B],
        ),
        (
            Self::ThrottleDown,
            &[INI_FLIGHT_THROTTLE_DOWN, "flightthrottledown"],
            &[b'S', 0x6D],
        ),
        (
            Self::YawLeft,
            &[INI_FLIGHT_YAW_LEFT, "flightyawleft"],
            &[b'A', 0x67],
        ),
        (
            Self::YawRight,
            &[INI_FLIGHT_YAW_RIGHT, "flightyawright"],
            &[b'D', 0x69],
        ),
        (
            Self::PitchDown,
            &[INI_FLIGHT_PITCH_DOWN, "flightpitchdown"],
            &[0x68, 0x26],
        ),
        (
            Self::PitchUp,
            &[INI_FLIGHT_PITCH_UP, "flightpitchup"],
            &[0x65, 0x28],
        ),
        (
            Self::RollLeft,
            &[INI_FLIGHT_ROLL_LEFT, "flightrollleft"],
            &[0x64, 0x25],
        ),
        (
            Self::RollRight,
            &[INI_FLIGHT_ROLL_RIGHT, "flightrollright"],
            &[0x66, 0x27],
        ),
        (
            Self::Fire,
            &[INI_FLIGHT_FIRE, "flightfire"],
            &[0x20, mouse_vk::LMB, 0x60],
        ),
        (Self::Gear, &[INI_FLIGHT_GEAR, "flightgear"], b"G"),
    ];
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct AircraftBindings {
    vks_by_action: [Vec<u8>; PilotAction::COUNT],
    vk_bitset: [u64; 4],
}

impl AircraftBindings {
    fn resolve(mut lookup: impl FnMut(&[&str], &[u8]) -> Vec<u8>) -> Self {
        let mut out = Self::default();
        for &(act, names, defaults) in &PilotAction::SPECS {
            let list = lookup(names, defaults);
            for &vk in &list {
                out.vk_bitset[(vk >> 6) as usize] |= 1u64 << (vk & 63);
            }
            out.vks_by_action[act as usize] = list;
        }
        out
    }

    fn vks(&self, action: PilotAction) -> &[u8] {
        &self.vks_by_action[action as usize]
    }

    fn any_bound(&self) -> bool {
        self.vk_bitset.iter().any(|&word| word != 0)
    }

    fn claims_vk(&self, vk: u8) -> bool {
        (self.vk_bitset[(vk >> 6) as usize] & (1u64 << (vk & 63))) != 0
    }

    #[cfg(test)]
    fn all_vks(&self) -> impl Iterator<Item = u8> + '_ {
        self.vks_by_action
            .iter()
            .flat_map(|slot| slot.iter().copied())
    }
}

#[derive(Debug, PartialEq, Eq, Clone)]
struct ControlBindings {
    digital_pairs: Vec<(u8, u32)>,
    focus_keys: Vec<u8>,
    lt_key: u8,
    rt_key: u8,
    fwd_key: u8,
    back_key: u8,
    left_key: u8,
    right_key: u8,
    handbrake_key: u8,
    rstick_hold_key: u8,
    map_keys: Vec<u8>,
    cinematic_view_keys: Vec<u8>,
    walk_keys: Vec<u8>,
    horn_keys: Vec<u8>,
    radio_keys: Vec<u8>,
    headlights_keys: Vec<u8>,
    duck_keys: Vec<u8>,
    drag_left_keys: Vec<u8>,
    drag_right_keys: Vec<u8>,
    aircraft: AircraftBindings,
}

fn is_unbound_token(text: &str) -> bool {
    text.eq_ignore_ascii_case("none") || text.eq_ignore_ascii_case("unbound")
}

fn parse_vk_csv(raw: &str) -> Vec<u8> {
    let mut list = Vec::new();
    for piece in raw.split(',') {
        if let Some(vk) = decode_vk(piece)
            && !list.contains(&vk)
        {
            list.push(vk);
        }
    }
    list
}

fn resolve_vk_list(kv_map: &HashMap<String, String>, names: &[&str], defaults: &[u8]) -> Vec<u8> {
    for &key in names {
        let Some(raw) = kv_map.get(key) else {
            continue;
        };
        let cleaned = raw.trim();
        if is_unbound_token(cleaned) {
            return Vec::new();
        }
        let found: Vec<u8> = cleaned.split(',').filter_map(decode_vk).collect();
        if found.is_empty() {
            continue;
        }
        return found;
    }
    defaults.to_vec()
}

fn resolve_single_vk(kv_map: &HashMap<String, String>, names: &[&str], default_vk: u8) -> u8 {
    for &key in names {
        let Some(raw) = kv_map.get(key) else {
            continue;
        };
        let cleaned = raw.trim();
        if is_unbound_token(cleaned) {
            return 0;
        }
        if let Some(vk) = cleaned.split(',').find_map(decode_vk) {
            return vk;
        }
    }
    default_vk
}

fn resolve_walk_vks(kv_map: &HashMap<String, String>) -> Vec<u8> {
    let raw = kv_map
        .get("walk")
        .cloned()
        .or_else(|| pegasus_core::env::var("PEGASUS_WALK_KEY").ok())
        .unwrap_or_default();
    let cleaned = raw.trim();
    if cleaned.is_empty() || is_unbound_token(cleaned) {
        return Vec::new();
    }
    parse_vk_csv(cleaned)
}

fn resolve_map_vks(kv_map: &HashMap<String, String>) -> Vec<u8> {
    let found = ["map", "open_map", "world_map"]
        .into_iter()
        .find_map(|k| kv_map.get(k).cloned())
        .or_else(|| pegasus_core::env::var("PEGASUS_MAP_KEY").ok());
    let Some(raw) = found else {
        return vec![b'M'];
    };
    let cleaned = raw.trim();
    if is_unbound_token(cleaned) {
        return Vec::new();
    }
    let list = parse_vk_csv(cleaned);
    if list.is_empty() { vec![b'M'] } else { list }
}

fn compile_bindings(kv_map: &HashMap<String, String>) -> ControlBindings {
    let mut digital_pairs: Vec<(u8, u32)> = Vec::new();
    for vk in resolve_vk_list(kv_map, &["menu", "start"], &[0x1B, b'P']) {
        digital_pairs.push((vk, gi::MENU));
    }
    if kv_map.contains_key("pause") {
        for vk in resolve_vk_list(kv_map, &["pause"], &[]) {
            if !digital_pairs.contains(&(vk, gi::MENU)) {
                digital_pairs.push((vk, gi::MENU));
            }
        }
    }

    const DIGITAL_SPECS: [(&[&str], u8, u32); 15] = [
        (&["a", "sprint"], 0x10, gi::A),
        (&["confirm"], 0x0D, gi::A),
        (&["x", "jump"], 0x20, gi::X),
        (&["b", "reload"], b'R', gi::B),
        (&["cancel"], 0x08, gi::B),
        (&["y", "enter_vehicle"], b'F', gi::Y),
        (&["interact"], b'E', gi::RIGHT),
        (&["lb", "weapon_wheel"], 0x09, gi::LEFT_SHOULDER),
        (&["rb", "cover"], b'Q', gi::RIGHT_SHOULDER),
        (&["ls", "crouch"], 0x11, gi::LEFT_STICK),
        (&["rs", "look_behind"], b'C', gi::RIGHT_STICK),
        (&["dpadup", "dpad_up"], 0x26, gi::UP),
        (&["dpaddown", "dpad_down"], 0x28, gi::DOWN),
        (&["dpadleft", "dpad_left"], 0x25, gi::LEFT),
        (&["dpadright", "dpad_right"], 0x27, gi::RIGHT),
    ];
    for &(names, def_vk, pad_bit) in &DIGITAL_SPECS {
        for vk in resolve_vk_list(kv_map, names, &[def_vk]) {
            digital_pairs.push((vk, pad_bit));
        }
    }
    // Optional `melee` adds secondary X-button bindings without overriding `jump`.
    for vk in resolve_vk_list(kv_map, &["melee"], &[]) {
        if vk != 0 {
            digital_pairs.push((vk, gi::X));
        }
    }
    for (digit_vk, pad_bit) in [
        (b'1', gi::UP),
        (b'2', gi::DOWN),
        (b'3', gi::LEFT),
        (b'4', gi::RIGHT),
    ] {
        digital_pairs.push((digit_vk, pad_bit));
    }

    ControlBindings {
        digital_pairs,
        focus_keys: resolve_vk_list(kv_map, &["focus"], &[0x14, mouse_vk::MMB]),
        lt_key: resolve_single_vk(kv_map, &["lt", "aim_key"], b'Z'),
        rt_key: resolve_single_vk(kv_map, &["rt", "shoot_key"], b'X'),
        fwd_key: resolve_single_vk(kv_map, &["moveup", "move_up"], b'W'),
        back_key: resolve_single_vk(kv_map, &["movedown", "move_down"], b'S'),
        left_key: resolve_single_vk(kv_map, &["moveleft", "move_left"], b'A'),
        right_key: resolve_single_vk(kv_map, &["moveright", "move_right"], b'D'),
        handbrake_key: resolve_single_vk(kv_map, &["handbrake"], 0x20),
        rstick_hold_key: resolve_single_vk(kv_map, &["rightstickmouse", "right_stick_mouse"], 0x12),
        map_keys: resolve_map_vks(kv_map),
        cinematic_view_keys: resolve_vk_list(kv_map, &["view", "back", "select"], b"V"),
        walk_keys: resolve_walk_vks(kv_map),
        horn_keys: resolve_vk_list(kv_map, &["horn"], b"E"),
        radio_keys: resolve_vk_list(kv_map, &["radio_wheel"], b"Q"),
        headlights_keys: resolve_vk_list(kv_map, &["headlights"], b"H"),
        duck_keys: resolve_vk_list(kv_map, &["duck"], b"X"),
        drag_left_keys: resolve_vk_list(kv_map, &[INI_DRAG_LEFT], &[])
            .into_iter()
            .filter(|&vk| vk != 0)
            .collect(),
        drag_right_keys: resolve_vk_list(kv_map, &[INI_DRAG_RIGHT], &[])
            .into_iter()
            .filter(|&vk| vk != 0)
            .collect(),
        aircraft: AircraftBindings::resolve(|names, defs| resolve_vk_list(kv_map, names, defs)),
    }
}

// ============================================================================
// INI codec, profiles, v1->v2 migration & persistent store
// ============================================================================

const UTF8_BOM: char = '\u{FEFF}';

fn strip_bom(input: &str) -> &str {
    input.trim_start_matches(UTF8_BOM)
}

/// Decodes raw `controls.ini` bytes supporting UTF-16 LE/BE BOMs and ANSI/UTF-8.
pub(crate) fn decode_controls(raw_bytes: &[u8]) -> String {
    let decode_u16 = |payload: &[u8], to_word: fn([u8; 2]) -> u16| -> String {
        let iter = payload
            .chunks_exact(2)
            .map(|pair| to_word([pair[0], pair[1]]));
        char::decode_utf16(iter)
            .map(|res| res.unwrap_or('\u{FFFD}'))
            .collect()
    };
    match raw_bytes {
        [0xFF, 0xFE, body @ ..] => decode_u16(body, u16::from_le_bytes),
        [0xFE, 0xFF, body @ ..] => decode_u16(body, u16::from_be_bytes),
        fallback => String::from_utf8_lossy(fallback).into_owned(),
    }
}

fn load_ini_file(path: &Path) -> Option<String> {
    let raw = std::fs::read(path).ok()?;
    Some(decode_controls(&raw))
}

fn parse_ini_entries(text: &str) -> HashMap<String, String> {
    let mut table = HashMap::new();
    for raw_line in strip_bom(text).lines() {
        let body = raw_line.split([';', '#']).next().unwrap_or("").trim();
        if body.is_empty() || body.starts_with('[') {
            continue;
        }
        let Some((lhs, rhs)) = body.split_once('=') else {
            continue;
        };
        let key = strip_bom(lhs.trim()).to_ascii_lowercase();
        let val = rhs.trim();
        if !(key.is_empty() || val.is_empty()) {
            table.insert(key, val.to_owned());
        }
    }
    table
}

fn patch_ini_key(text: &str, canonical: &str, aliases: &[&str], value: &str) -> String {
    let line_ending = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let is_match = |lhs: &str| {
        lhs.eq_ignore_ascii_case(canonical) || aliases.iter().any(|a| lhs.eq_ignore_ascii_case(a))
    };
    let mut lines = Vec::new();
    let mut inserted = false;
    for raw_row in strip_bom(text).lines() {
        let stripped = raw_row.trim().split([';', '#']).next().unwrap_or("").trim();
        let matched = !stripped.is_empty()
            && !stripped.starts_with('[')
            && stripped
                .split_once('=')
                .is_some_and(|(lhs, _)| is_match(lhs.trim()));
        if matched {
            if !inserted {
                lines.push(format!("{canonical} = {value}"));
                inserted = true;
            }
            continue;
        }
        lines.push(raw_row.to_owned());
    }
    if !inserted {
        if lines.is_empty() {
            lines.push(
                "; Mouse & Keyboard controls for PegasusVI (editable live via F1 -> Controls)"
                    .to_owned(),
            );
        }
        lines.push(format!("{canonical} = {value}"));
    }
    let mut joined = lines.join(line_ending);
    joined.push_str(line_ending);
    joined
}

fn strip_ini_keys(text: &str, targets: &[&str]) -> String {
    let line_ending = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let mut retained = Vec::new();
    for raw_row in strip_bom(text).lines() {
        let stripped = raw_row.split([';', '#']).next().unwrap_or("").trim();
        let drop_line = !stripped.is_empty()
            && !stripped.starts_with('[')
            && stripped.split_once('=').is_some_and(|(lhs, _)| {
                let k = lhs.trim();
                targets.iter().any(|t| k.eq_ignore_ascii_case(t))
            });
        if !drop_line {
            retained.push(raw_row);
        }
    }
    if retained.is_empty() {
        String::new()
    } else {
        let mut out = retained.join(line_ending);
        out.push_str(line_ending);
        out
    }
}

fn write_ini_atomic(path: &Path, content: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        std::fs::create_dir_all(dir)?;
    }
    let staged = path.with_extension("ini.new");
    std::fs::write(&staged, content)?;
    std::fs::rename(&staged, path)
}

fn parse_spec_pairs(spec: &'static str) -> impl Iterator<Item = (&'static str, &'static str)> {
    spec.lines().filter_map(|line| line.split_once('='))
}

const CLASSIC_LAYOUT_SPEC: &str = "\
move_up=W
move_down=S
move_left=A
move_right=D
walk=G
sprint=SPACE
jump=MOUSE3, B
crouch=SHIFT
reload=CTRL
enter_vehicle=F, E
interact=none
weapon_wheel=TAB
cover=Q
look_behind=C
focus=CAPSLOCK
confirm=ENTER
cancel=BACKSPACE
view=V
menu=ESC
pause=P
map=M
dpad_up=UP, T
dpad_down=DOWN
dpad_left=LEFT
dpad_right=RIGHT
aim_key=Z
shoot_key=X
handbrake=SPACE
right_stick_mouse=ALT
horn=G
radio_wheel=Q
headlights=H
duck=none
left_stick_drag=MOUSE4
right_stick_drag=MOUSE5
flight_throttle_up=NUMADD
flight_throttle_down=NUMSUBTRACT
flight_yaw_left=Q, NUM7
flight_yaw_right=E, NUM9
flight_pitch_down=W, NUM8
flight_pitch_up=S, NUM5
flight_roll_left=A, NUM4
flight_roll_right=D, NUM6
flight_fire=SPACE, NUM0
flight_gear=G";

const CLASSIC_BACKFILL_KEYS: [&str; 12] = [
    INI_DRAG_LEFT,
    INI_DRAG_RIGHT,
    INI_FLIGHT_THROTTLE_UP,
    INI_FLIGHT_THROTTLE_DOWN,
    INI_FLIGHT_YAW_LEFT,
    INI_FLIGHT_YAW_RIGHT,
    INI_FLIGHT_PITCH_DOWN,
    INI_FLIGHT_PITCH_UP,
    INI_FLIGHT_ROLL_LEFT,
    INI_FLIGHT_ROLL_RIGHT,
    INI_FLIGHT_FIRE,
    INI_FLIGHT_GEAR,
];

const V1_MODERN_SPEC: &str = "\
move_up=W
move_down=S
move_left=A
move_right=D
sprint=Shift
jump=Space
reload=R
enter_vehicle=F
interact=E
weapon_wheel=Tab
cover=Q
crouch=Ctrl
look_behind=C
focus=CapsLock
handbrake=Space
right_stick_mouse=Alt
shoot_key=X
aim_key=Z
menu=Esc
map=M
view=V
dpad_up=Up
dpad_down=Down
dpad_left=Left
dpad_right=Right";

fn all_binding_ini_keys() -> Vec<&'static str> {
    let mut keys = Vec::with_capacity(CONTROLS.len() * 2 + 4);
    for spec in CONTROLS {
        keys.push(spec.key);
        keys.extend_from_slice(spec.legacy_keys);
    }
    keys.extend_from_slice(&["confirm", "cancel", "pause"]);
    keys
}

fn backfill_classic_additions(
    kv_map: &HashMap<String, String>,
    chosen_profile: Profile,
) -> (HashMap<String, String>, Vec<(&'static str, &'static str)>) {
    let mut updated = kv_map.clone();
    let mut inserted = Vec::new();
    for (k, v) in chosen_profile.preset_pairs() {
        if CLASSIC_BACKFILL_KEYS.contains(&k) && !updated.contains_key(k) {
            updated.insert(k.to_owned(), v.to_owned());
            inserted.push((k, v));
        }
    }
    (updated, inserted)
}

fn matches_v1_modern_snapshot(kv_map: &HashMap<String, String>) -> bool {
    let ver = kv_map
        .get("config_version")
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .unwrap_or(1);
    if ver >= SCHEMA_VER {
        return false;
    }
    let bind_names = all_binding_ini_keys();
    let mut saw_upgradable = false;
    for (k, v) in kv_map {
        if !bind_names.contains(&k.as_str()) {
            continue;
        }
        let Some((_, expected)) =
            parse_spec_pairs(V1_MODERN_SPEC).find(|(bk, _)| bk.eq_ignore_ascii_case(k))
        else {
            return false;
        };
        if !v.trim().eq_ignore_ascii_case(expected) {
            return false;
        }
        if matches!(k.as_str(), "focus" | "menu") {
            saw_upgradable = true;
        }
    }
    saw_upgradable
}

fn migrate_v1_modern_in_memory(kv_map: &mut HashMap<String, String>, text: &mut String) {
    for &(key, old_default) in &[("focus", "CapsLock"), ("menu", "Esc")] {
        if kv_map
            .get(key)
            .is_some_and(|val| val.trim().eq_ignore_ascii_case(old_default))
        {
            kv_map.remove(key);
            *text = strip_ini_keys(text, &[key]);
        }
    }
}

fn detect_profile(kv_map: &HashMap<String, String>) -> Profile {
    let equals_profile = |candidate: Profile| -> bool {
        if candidate == BindingProfile::Modern && matches_v1_modern_snapshot(kv_map) {
            return true;
        }
        let ref_map: HashMap<String, String> = candidate
            .preset_pairs()
            .map(|(k, v)| (String::from(k), String::from(v)))
            .collect();
        let (filled, _) = backfill_classic_additions(kv_map, candidate);
        compile_bindings(&ref_map) == compile_bindings(&filled)
    };
    match kv_map
        .get("profile")
        .and_then(|v| BindingProfile::decode(v))
    {
        Some(BindingProfile::Custom) => BindingProfile::Custom,
        Some(declared) if equals_profile(declared) => declared,
        Some(_) => BindingProfile::Custom,
        None => [BindingProfile::Modern, BindingProfile::Classic]
            .into_iter()
            .find(|&p| equals_profile(p))
            .unwrap_or(BindingProfile::Custom),
    }
}

fn rewrite_profile_entries(
    raw_text: &mut String,
    kv_map: &mut HashMap<String, String>,
    target: Profile,
) {
    if target != BindingProfile::Custom {
        let bind_keys = all_binding_ini_keys();
        *raw_text = strip_ini_keys(raw_text, &bind_keys);
        kv_map.retain(|k, _| !bind_keys.contains(&k.as_str()));
        for (key, val) in target.preset_pairs() {
            kv_map.insert(key.to_owned(), val.to_owned());
            *raw_text = patch_ini_key(raw_text, key, &[], val);
        }
    }
    let tag = target.as_str();
    kv_map.insert("profile".to_owned(), tag.to_owned());
    *raw_text = patch_ini_key(raw_text, "profile", &[], tag);
}

fn parse_bool_str(raw: &str) -> bool {
    raw == "1" || raw.eq_ignore_ascii_case("true") || raw.eq_ignore_ascii_case("on")
}

fn resolve_v2_default_toggle(
    kv_map: &HashMap<String, String>,
    ini_key: &str,
    env_val: Option<&str>,
    chosen_profile: Profile,
    schema_ver: u32,
    v2_default: bool,
) -> bool {
    if let Some(env_raw) = env_val {
        return parse_bool_str(env_raw.trim());
    }
    if schema_ver < SCHEMA_VER && chosen_profile == BindingProfile::Modern {
        return v2_default;
    }
    kv_map
        .get(ini_key)
        .map_or(v2_default, |raw| parse_bool_str(raw))
}

struct IniReader<'a>(&'a HashMap<String, String>);

impl<'a> IniReader<'a> {
    fn finite_f32(raw: &str) -> Option<f32> {
        raw.trim().parse::<f32>().ok().filter(|v| v.is_finite())
    }

    fn env_f32(env_key: &str) -> Option<f32> {
        let raw = pegasus_core::env::var(env_key).ok()?;
        Self::finite_f32(&raw)
    }

    fn bool_or_env(&self, ini_key: &str, env_key: &str) -> bool {
        match self.0.get(ini_key) {
            Some(val) => parse_bool_str(val),
            None => pegasus_core::env::var(env_key)
                .ok()
                .is_some_and(|raw| parse_bool_str(raw.trim())),
        }
    }

    fn schema_ver(&self) -> u32 {
        self.0
            .get("config_version")
            .and_then(|raw| raw.trim().parse::<u32>().ok())
            .unwrap_or(1)
    }

    fn clamped_f32(&self, ini_key: &str, env_key: &str, fallback: f32, lo: f32, hi: f32) -> f32 {
        self.0
            .get(ini_key)
            .and_then(|raw| Self::finite_f32(raw))
            .or_else(|| Self::env_f32(env_key))
            .unwrap_or(fallback)
            .clamp(lo, hi)
    }
}

struct ConfigState {
    save_path: PathBuf,
    raw_ini: String,
    kv_map: HashMap<String, String>,
    bindings: Arc<ControlBindings>,
    input_mode: ControlsMode,
    direct_camera: bool,
    map_mouse: bool,
    prompt_pref: PromptPreference,
    sens: f32,
    ads_sens: f32,
    invert_y: bool,
    invert_wheel: bool,
    lmb_melee: bool,
    auto_center: AutoCenterMode,
    kbd_drive: bool,
    active_profile: Profile,
}

impl ConfigState {
    fn set_ini(&mut self, key: &str, aliases: &[&str], value: &str) {
        for &alias in aliases {
            self.kv_map.remove(alias);
        }
        self.kv_map.insert(key.to_owned(), value.to_owned());
        self.raw_ini = patch_ini_key(&self.raw_ini, key, aliases, value);
    }

    fn set_profile_tag(&mut self, next: Profile) {
        self.active_profile = next;
        self.set_ini("profile", &[], next.as_str());
    }
}

const CONTROLS_FILE: &str = "controls.ini";

fn default_save_destination() -> PathBuf {
    if let Ok(custom_path) = pegasus_core::env::var("PEGASUS_CONTROLS_INI") {
        let cleaned = custom_path.trim();
        if !cleaned.is_empty() {
            return PathBuf::from(cleaned);
        }
    }
    if cfg!(test) {
        return std::env::temp_dir()
            .join(format!("pegasus_test_controls_{}.ini", std::process::id()));
    }
    let title = crate::runtime::title();
    if !title.storage.as_os_str().is_empty() {
        return title.settings_file().with_file_name(CONTROLS_FILE);
    }
    if let Ok(exe_path) = pegasus_core::runtime_exe_path()
        && let Some(exe_dir) = exe_path.parent()
    {
        let in_bin = exe_dir
            .file_name()
            .is_some_and(|name| name.eq_ignore_ascii_case("bin"));
        if in_bin && let Some(root_dir) = exe_dir.parent() {
            return root_dir.join(CONTROLS_FILE);
        }
        return exe_dir.join(CONTROLS_FILE);
    }
    PathBuf::from(CONTROLS_FILE)
}

fn search_controls_paths() -> Vec<PathBuf> {
    let mut candidates = Vec::with_capacity(4);
    if let Ok(explicit) = pegasus_core::env::var("PEGASUS_CONTROLS_INI") {
        let cleaned = explicit.trim();
        if !cleaned.is_empty() {
            candidates.push(PathBuf::from(cleaned));
        }
    }
    if !cfg!(test) {
        let title = crate::runtime::title();
        if !title.storage.as_os_str().is_empty() {
            candidates.push(title.settings_file().with_file_name(CONTROLS_FILE));
        }
        if let Ok(exe_path) = pegasus_core::runtime_exe_path() {
            if let Some(root_dir) = exe_path.parent().and_then(Path::parent) {
                candidates.push(root_dir.join(CONTROLS_FILE));
            }
            if let Some(bin_dir) = exe_path.parent() {
                candidates.push(bin_dir.join(CONTROLS_FILE));
            }
        }
        if let Ok(work_dir) = std::env::current_dir() {
            candidates.push(work_dir.join(CONTROLS_FILE));
        }
    }
    candidates
}

fn publish_atomics(cfg: &ConfigState) {
    MODE_ATOMIC.store(cfg.input_mode as u8, Ordering::Release);
    DIRECT_CAM_ATOMIC.store(cfg.direct_camera, Ordering::Release);
    cam_hook::set_direct_enabled(cfg.direct_camera);
    MAP_MOUSE_ATOMIC.store(cfg.map_mouse, Ordering::Release);
    world_map::set_enabled(cfg.map_mouse);
    PROMPT_PREF_ATOMIC.store(cfg.prompt_pref as u8, Ordering::Release);
    #[cfg(windows)]
    {
        pegasus_game::prompts::hook::set_preference(cfg.prompt_pref);
        if cfg.input_mode == ControlsMode::Mnk {
            pegasus_game::prompts::hook::set_active_input(false, false);
        }
    }
    BASE_SENS_BITS.store(cfg.sens.to_bits(), Ordering::Relaxed);
    ADS_MULT_BITS.store(cfg.ads_sens.to_bits(), Ordering::Relaxed);
    INVERT_PITCH_ATOMIC.store(cfg.invert_y, Ordering::Relaxed);
    INVERT_WHEEL_ATOMIC.store(cfg.invert_wheel, Ordering::Relaxed);
    MELEE_ON_LMB.store(cfg.lmb_melee, Ordering::Relaxed);
    let classic_melee = cfg.active_profile == BindingProfile::Classic;
    MELEE_SENDBIT_X.store(classic_melee, Ordering::Relaxed);
    AUTOCENTER_ATOMIC.store(cfg.auto_center as u8, Ordering::Relaxed);
    veh::set_auto_center_mode(cfg.auto_center);
    KBD_DRIVING_ATOMIC.store(cfg.kbd_drive, Ordering::Relaxed);
    veh::set_keyboard_driving(cfg.kbd_drive);
    pegasus_game::prompts::use_context_bound_keys(build_all_prompt_tables(
        &cfg.bindings,
        cfg.kbd_drive,
    ));
    CONFIG_GEN.fetch_add(1, Ordering::Release);
    CONFIG_READY.store(true, Ordering::Release);
}

fn config_store() -> &'static Mutex<ConfigState> {
    static REPO: OnceLock<Mutex<ConfigState>> = OnceLock::new();
    REPO.get_or_init(|| {
        let mut kv_map = HashMap::new();
        let mut raw_ini = String::new();
        let mut found_path = None;
        for candidate in search_controls_paths() {
            if let Some(content) = load_ini_file(&candidate) {
                kv_map = parse_ini_entries(&content);
                raw_ini = content;
                tracing::info!(
                    path = %candidate.display(),
                    keys = kv_map.len(),
                    "controls.ini loaded"
                );
                found_path = Some(candidate);
                break;
            }
        }

        let reader = IniReader(&kv_map);
        let input_mode = pegasus_core::env::var("PEGASUS_CONTROLS")
            .ok()
            .and_then(|v| ControlsMode::parse(&v))
            .or_else(|| {
                kv_map
                    .get("input_mode")
                    .and_then(|v| ControlsMode::parse(v))
            })
            .or_else(|| {
                kv_map.get("enabled").map(|v| {
                    if parse_bool_str(v) {
                        ControlsMode::Auto
                    } else {
                        ControlsMode::Pad
                    }
                })
            })
            .unwrap_or(ControlsMode::Auto);

        let direct_camera = pegasus_core::env::var("PEGASUS_MOUSE_CAMERA")
            .ok()
            .map(|v| cam_hook::parse_direct_camera(Some(&v)))
            .or_else(|| {
                kv_map
                    .get("mouse_camera")
                    .map(|v| cam_hook::parse_direct_camera(Some(v)))
            })
            .unwrap_or(true);

        let is_disabled = |s: &str| {
            let t = s.trim();
            t == "0" || t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("false")
        };
        let map_mouse = pegasus_core::env::var("PEGASUS_MAP_MOUSE")
            .ok()
            .map(|v| !is_disabled(&v))
            .or_else(|| kv_map.get("map_mouse").map(|v| !is_disabled(v)))
            .unwrap_or(true);

        let prompt_pref = pegasus_core::env::var("PEGASUS_PROMPTS")
            .ok()
            .and_then(|v| PromptPreference::parse(&v))
            .or_else(|| {
                kv_map
                    .get("prompts")
                    .and_then(|v| PromptPreference::parse(v))
            })
            .unwrap_or(PromptPreference::Auto);

        let sens_raw = kv_map
            .get("sensitivity")
            .or_else(|| kv_map.get("mouse_sensitivity"));
        let sens = sens_raw
            .and_then(|s| IniReader::finite_f32(s))
            .filter(|v| *v >= 0.01)
            .or_else(|| IniReader::env_f32("PEGASUS_MOUSE_SENS").filter(|v| *v > 0.05))
            .unwrap_or(1.0)
            .clamp(SENS_RANGE.0, SENS_RANGE.1);

        let ads_sens = reader.clamped_f32(
            "ads_sensitivity",
            "PEGASUS_ADS_SENS",
            1.0,
            ADS_RANGE.0,
            ADS_RANGE.1,
        );
        let invert_y = reader.bool_or_env("invert_y", "PEGASUS_MOUSE_INVERT_Y");
        let invert_wheel = reader.bool_or_env("wheel_invert", "PEGASUS_WHEEL_SCROLL_INVERT");

        let auto_center = kv_map
            .get("vehicle_auto_center")
            .and_then(|v| AutoCenterMode::parse(v))
            .or_else(|| {
                let raw_ac = pegasus_core::env::var("PEGASUS_VEHICLE_AUTO_CENTER").ok()?;
                AutoCenterMode::parse(&raw_ac)
            })
            .unwrap_or_default();

        let schema_ver = reader.schema_ver();
        let walk_len = reader.clamped_f32(
            "walk_scale",
            "PEGASUS_WALK_SCALE",
            DEFAULT_WALK_LEN,
            0.1,
            0.95,
        );
        let flight_mouse = reader.bool_or_env("flight_mouse", "PEGASUS_FLIGHT_MOUSE");
        let drag_range = reader.clamped_f32(
            "stick_drag_range",
            "PEGASUS_STICK_DRAG_RANGE",
            DRAG_DEFAULT_RANGE,
            50.0,
            5000.0,
        );

        let active_profile = detect_profile(&kv_map);
        let (filled, added) = backfill_classic_additions(&kv_map, active_profile);
        if !added.is_empty() {
            for &(k, v) in &added {
                raw_ini = patch_ini_key(&raw_ini, k, &[], v);
            }
            tracing::info!(
                profile_name = active_profile.as_str(),
                count = added.len(),
                "controls.ini: backfilled classic preset aircraft and stick-drag binds"
            );
            kv_map = filled;
        }
        if schema_ver < SCHEMA_VER && active_profile == BindingProfile::Modern {
            migrate_v1_modern_in_memory(&mut kv_map, &mut raw_ini);
        }

        let kbd_env = pegasus_core::env::var("PEGASUS_KEYBOARD_DRIVING").ok();
        let kbd_drive = resolve_v2_default_toggle(
            &kv_map,
            "keyboard_driving",
            kbd_env.as_deref(),
            active_profile,
            schema_ver,
            true,
        );
        let melee_env = pegasus_core::env::var("PEGASUS_LMB_MELEE").ok();
        let lmb_melee = resolve_v2_default_toggle(
            &kv_map,
            "lmb_melee",
            melee_env.as_deref(),
            active_profile,
            schema_ver,
            true,
        );

        FLIGHT_MOUSE_ON.store(flight_mouse, Ordering::Relaxed);
        DRAG_RANGE_BITS.store(drag_range.to_bits(), Ordering::Relaxed);
        WALK_LEN_BITS.store(walk_len.to_bits(), Ordering::Relaxed);

        let bindings = Arc::new(compile_bindings(&kv_map));
        tracing::info!(
            mode = input_mode.as_str(),
            camera = if direct_camera { "direct" } else { "stick" },
            map_mouse,
            prompts = prompt_pref.as_str(),
            sens,
            ads_sens,
            invert_y,
            invert_wheel,
            kbd_drive,
            auto_center = auto_center.as_str(),
            lmb_melee,
            profile_name = active_profile.as_str(),
            bindings = bindings.digital_pairs.len(),
            "kbm configuration initialized"
        );

        let state = ConfigState {
            save_path: found_path.unwrap_or_else(default_save_destination),
            raw_ini,
            kv_map,
            bindings,
            input_mode,
            direct_camera,
            map_mouse,
            prompt_pref,
            sens,
            ads_sens,
            invert_y,
            invert_wheel,
            lmb_melee,
            auto_center,
            kbd_drive,
            active_profile,
        };
        publish_atomics(&state);
        Mutex::new(state)
    })
}

fn current_bindings() -> Arc<ControlBindings> {
    if !CONFIG_READY.load(Ordering::Acquire) {
        let _ = config_store();
    }
    thread_local! {
        static LOCAL_BINDINGS: RefCell<Option<(u64, Arc<ControlBindings>)>> = const { RefCell::new(None) };
    }
    let current_gen = CONFIG_GEN.load(Ordering::Acquire);
    LOCAL_BINDINGS.with(|slot| {
        if let Some((saved_gen, ref arc)) = *slot.borrow()
            && saved_gen == current_gen
        {
            return Arc::clone(arc);
        }
        let guard = config_store().lock().unwrap_or_else(|e| e.into_inner());
        let cloned = Arc::clone(&guard.bindings);
        let latest = CONFIG_GEN.load(Ordering::Acquire);
        drop(guard);
        *slot.borrow_mut() = Some((latest, Arc::clone(&cloned)));
        cloned
    })
}

fn commit_config_edit(edit: impl FnOnce(&mut ConfigState)) -> Result<PathBuf, String> {
    let (dest, payload) = {
        let mut guard = config_store().lock().unwrap_or_else(|e| e.into_inner());
        edit(&mut guard);
        let ver_text = SCHEMA_VER.to_string();
        guard.set_ini("config_version", &[], &ver_text);
        guard.bindings = Arc::new(compile_bindings(&guard.kv_map));
        publish_atomics(&guard);
        (guard.save_path.clone(), guard.raw_ini.clone())
    };
    write_ini_atomic(&dest, &payload)
        .map(|()| dest)
        .map_err(|err| err.to_string())
}

// ============================================================================
// Public / crate configuration getters & mutators
// ============================================================================

macro_rules! export_query {
    ($vis:vis, $name:ident, $ret:ty, $body:block) => {
        $vis fn $name() -> $ret $body
    };
}

export_query!(pub, controls_mode, ControlsMode, {
    if !CONFIG_READY.load(Ordering::Acquire) {
        let _ = config_store();
    }
    ControlsMode::from_u8(MODE_ATOMIC.load(Ordering::Relaxed))
});

export_query!(pub, mnk_enabled, bool, {
    controls_mode() != ControlsMode::Pad
});

export_query!(pub, right_stick_mouse_active, bool, {
    RSTICK_MOUSE_HELD.load(Ordering::Relaxed)
});

pub(crate) fn set_capturing_rebind(capturing: bool, listening: bool) {
    REBIND_ACTIVE.store(capturing, Ordering::Release);
    REBIND_ARMED.store(capturing && listening, Ordering::Release);
    if !capturing {
        REBIND_CAPTURED_MOUSE.store(0, Ordering::Release);
    }
}

#[inline]
pub(crate) fn is_capturing_rebind() -> bool {
    REBIND_ACTIVE.load(Ordering::Acquire)
}

export_query!(pub(crate), take_rebind_mouse_vk, Option<u8>, {
    let vk = REBIND_CAPTURED_MOUSE.swap(0, Ordering::AcqRel);
    (vk != 0).then_some(vk)
});

/// Returns sanitized active control settings for `F10` black-box diagnostics.
pub(crate) fn controls_snapshot() -> Vec<(String, String)> {
    const CANONICAL_KEYS: [&str; 12] = [
        "input_mode",
        "profile",
        "mouse_camera",
        "map_mouse",
        "prompts",
        "sensitivity",
        "ads_sensitivity",
        "invert_y",
        "wheel_scroll_invert",
        "lmb_melee",
        "vehicle_auto_center",
        "keyboard_driving",
    ];
    let guard = config_store().lock().unwrap_or_else(|e| e.into_inner());
    let mut snapshot = vec![
        (
            "input_mode".to_owned(),
            guard.input_mode.as_str().to_owned(),
        ),
        (
            "profile".to_owned(),
            guard.active_profile.as_str().to_owned(),
        ),
        (
            "mouse_camera".to_owned(),
            if guard.direct_camera {
                "direct"
            } else {
                "stick"
            }
            .to_owned(),
        ),
        ("map_mouse".to_owned(), guard.map_mouse.to_string()),
        ("prompts".to_owned(), guard.prompt_pref.as_str().to_owned()),
        ("sensitivity".to_owned(), format!("{:.3}", guard.sens)),
        (
            "ads_sensitivity".to_owned(),
            format!("{:.3}", guard.ads_sens),
        ),
        ("invert_y".to_owned(), guard.invert_y.to_string()),
        (
            "wheel_scroll_invert".to_owned(),
            guard.invert_wheel.to_string(),
        ),
        ("lmb_melee".to_owned(), guard.lmb_melee.to_string()),
        (
            "vehicle_auto_center".to_owned(),
            guard.auto_center.as_str().to_owned(),
        ),
        ("keyboard_driving".to_owned(), guard.kbd_drive.to_string()),
    ];
    let mut extras: Vec<(String, String)> = guard
        .kv_map
        .iter()
        .filter(|(k, v)| {
            let lower = k.to_ascii_lowercase();
            !CANONICAL_KEYS.contains(&lower.as_str()) && !v.contains('\\') && !v.contains('/')
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    extras.sort_by(|a, b| a.0.cmp(&b.0));
    snapshot.extend(extras);
    snapshot
}

pub(crate) fn set_controls_mode(mode: ControlsMode) -> Result<PathBuf, String> {
    commit_config_edit(|cfg| {
        cfg.input_mode = mode;
        cfg.set_ini("input_mode", &["enabled"], mode.as_str());
    })
}

pub fn mouse_camera_direct() -> bool {
    let _ = current_bindings();
    DIRECT_CAM_ATOMIC.load(Ordering::Relaxed)
}

pub(crate) fn set_mouse_camera_direct(direct: bool) -> Result<PathBuf, String> {
    commit_config_edit(|cfg| {
        cfg.direct_camera = direct;
        cfg.set_ini("mouse_camera", &[], if direct { "direct" } else { "stick" });
    })
}

pub fn map_mouse_enabled() -> bool {
    let _ = current_bindings();
    MAP_MOUSE_ATOMIC.load(Ordering::Relaxed)
}

pub(crate) fn set_map_mouse(enabled: bool) -> Result<PathBuf, String> {
    commit_config_edit(|cfg| {
        cfg.map_mouse = enabled;
        cfg.set_ini("map_mouse", &[], if enabled { "1" } else { "0" });
    })
}

pub fn prompt_preference() -> PromptPreference {
    let _ = current_bindings();
    PromptPreference::from_u8(PROMPT_PREF_ATOMIC.load(Ordering::Acquire))
}

pub(crate) fn set_prompt_preference(pref: PromptPreference) -> Result<PathBuf, String> {
    commit_config_edit(|cfg| {
        cfg.prompt_pref = pref;
        cfg.set_ini("prompts", &[], pref.as_str());
    })
}

pub(crate) fn set_sensitivity(scale: f32) -> Result<PathBuf, String> {
    let clamped = scale.clamp(SENS_RANGE.0, SENS_RANGE.1);
    commit_config_edit(|cfg| {
        cfg.sens = clamped;
        let formatted = format!("{clamped:.2}");
        cfg.set_ini("sensitivity", &["mouse_sensitivity"], &formatted);
    })
}

pub(crate) fn adjust_sensitivity(scale: f32) -> f32 {
    let next = (look_sensitivity() * scale).clamp(SENS_RANGE.0, SENS_RANGE.1);
    drop(set_sensitivity(next));
    next
}

pub fn ads_sensitivity() -> f32 {
    let _ = current_bindings();
    read_ads_mult()
}

pub(crate) fn set_ads_sensitivity(scale: f32) -> Result<PathBuf, String> {
    let clamped = scale.clamp(ADS_RANGE.0, ADS_RANGE.1);
    commit_config_edit(|cfg| {
        cfg.ads_sens = clamped;
        let formatted = format!("{clamped:.2}");
        cfg.set_ini("ads_sensitivity", &[], &formatted);
    })
}

pub(crate) fn set_invert_y(enabled: bool) -> Result<PathBuf, String> {
    commit_config_edit(|cfg| {
        cfg.invert_y = enabled;
        cfg.set_ini("invert_y", &[], if enabled { "1" } else { "0" });
    })
}

export_query!(pub(crate), wheel_invert, bool, {
    let _ = current_bindings();
    INVERT_WHEEL_ATOMIC.load(Ordering::Relaxed)
});

pub(crate) fn set_wheel_invert(enabled: bool) -> Result<PathBuf, String> {
    commit_config_edit(|cfg| {
        cfg.invert_wheel = enabled;
        cfg.set_ini("wheel_invert", &[], if enabled { "1" } else { "0" });
    })
}

pub(crate) fn lmb_melee() -> bool {
    let _ = current_bindings();
    MELEE_ON_LMB.load(Ordering::Relaxed)
}

pub(crate) fn set_lmb_melee(enabled: bool) -> Result<PathBuf, String> {
    commit_config_edit(|cfg| {
        cfg.lmb_melee = enabled;
        cfg.set_ini("lmb_melee", &[], if enabled { "1" } else { "0" });
    })
}

pub(crate) fn set_vehicle_auto_center_mode(next_mode: AutoCenterMode) -> Result<PathBuf, String> {
    commit_config_edit(|cfg| {
        cfg.auto_center = next_mode;
        cfg.set_ini("vehicle_auto_center", &[], next_mode.ini_value());
    })
}

pub(crate) fn set_keyboard_driving(enabled: bool) -> Result<PathBuf, String> {
    commit_config_edit(|cfg| {
        cfg.kbd_drive = enabled;
        cfg.set_ini("keyboard_driving", &[], if enabled { "1" } else { "0" });
    })
}

const UNBOUND_DISPLAY: &str = "(unbound)";

fn lookup_control_spec(action_key: &str) -> Result<&'static ControlMeta, String> {
    CONTROLS
        .iter()
        .find(|entry| entry.key == action_key)
        .ok_or_else(|| format!("unrecognized control key: {action_key}"))
}

pub(crate) fn format_binding(action_key: &str) -> String {
    let guard = config_store().lock().unwrap_or_else(|e| e.into_inner());
    let Ok(spec) = lookup_control_spec(action_key) else {
        return String::from("(unknown)");
    };
    let configured = std::iter::once(spec.key)
        .chain(spec.legacy_keys.iter().copied())
        .find_map(|key_name| guard.kv_map.get(key_name));
    let format_vks = |vks: &[u8]| -> String {
        if vks.is_empty() {
            String::from(UNBOUND_DISPLAY)
        } else {
            vks.iter()
                .map(|&vk| format_vk(vk))
                .collect::<Vec<_>>()
                .join(", ")
        }
    };
    if let Some(raw_val) = configured {
        let cleaned = raw_val.trim();
        if is_unbound_token(cleaned) {
            return String::from(UNBOUND_DISPLAY);
        }
        let labels: Vec<String> = cleaned
            .split(',')
            .filter_map(|tok| decode_vk(tok).map(format_vk))
            .collect();
        return if labels.is_empty() {
            String::from(spec.default_bind)
        } else {
            labels.join(", ")
        };
    }
    match spec.key {
        "walk" => format_vks(&guard.bindings.walk_keys),
        "map" => format_vks(&guard.bindings.map_keys),
        _ if spec.default_bind == "none" => String::from(UNBOUND_DISPLAY),
        _ => String::from(spec.default_bind),
    }
}

pub(crate) fn rebind_control(action_key: &str, vk_code: u8) -> Result<(String, PathBuf), String> {
    let spec = lookup_control_spec(action_key)?;
    let label = format_vk(collapse_modifier_vk(vk_code));
    let saved_at = commit_config_edit(|cfg| {
        cfg.set_ini(spec.key, spec.legacy_keys, &label);
        cfg.set_profile_tag(BindingProfile::Custom);
    })?;
    Ok((label, saved_at))
}

pub(crate) fn clear_control(action_key: &str) -> Result<PathBuf, String> {
    let spec = lookup_control_spec(action_key)?;
    commit_config_edit(|cfg| {
        cfg.set_ini(spec.key, spec.legacy_keys, "none");
        cfg.set_profile_tag(BindingProfile::Custom);
    })
}

export_query!(pub(crate), profile, Profile, {
    config_store()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .active_profile
});

pub(crate) fn set_profile(target: Profile) -> Result<PathBuf, String> {
    commit_config_edit(|cfg| {
        rewrite_profile_entries(&mut cfg.raw_ini, &mut cfg.kv_map, target);
        cfg.active_profile = target;
    })
}

fn build_default_ini_document() -> String {
    let header_pairs = [
        ("input_mode", "auto"),
        ("mouse_camera", "direct"),
        ("map_mouse", "1"),
        ("prompts", "auto"),
        ("profile", "modern"),
        ("sensitivity", "1.00"),
        ("ads_sensitivity", "1.00"),
        ("invert_y", "0"),
        ("wheel_invert", "0"),
        ("keyboard_driving", "1"),
        ("vehicle_auto_center", "1"),
        ("lmb_melee", "1"),
    ];
    let mut lines_out = Vec::with_capacity(header_pairs.len() + CONTROLS.len() + 2);
    lines_out.push(
        "; Mouse & Keyboard controls for PegasusVI (editable live via F1 -> Controls)".to_owned(),
    );
    lines_out.push(format!("config_version = {SCHEMA_VER}"));
    for (k, v) in header_pairs {
        lines_out.push(format!("{k} = {v}"));
    }
    for spec in CONTROLS.iter().filter(|m| m.default_bind != "none") {
        lines_out.push(format!("{} = {}", spec.key, spec.default_bind));
    }
    let mut out = lines_out.join("\n");
    out.push('\n');
    out
}

export_query!(pub(crate), reset_defaults, Result<PathBuf, String>, {
    commit_config_edit(|cfg| {
        cfg.raw_ini = build_default_ini_document();
        cfg.kv_map = parse_ini_entries(&cfg.raw_ini);
        cfg.input_mode = ControlsMode::Auto;
        cfg.direct_camera = true;
        cfg.map_mouse = true;
        cfg.prompt_pref = PromptPreference::Auto;
        cfg.sens = 1.0;
        cfg.ads_sens = 1.0;
        cfg.invert_y = false;
        cfg.invert_wheel = false;
        cfg.lmb_melee = true;
        cfg.auto_center = AutoCenterMode::On;
        cfg.kbd_drive = true;
        cfg.set_profile_tag(BindingProfile::Modern);
    })
});

// ============================================================================
// Context-aware PC key-cap prompt tables
// ============================================================================

/// Returns on-foot PC key-cap bindings for Scaleform prompts.
pub fn bound_keys() -> Vec<(PadControl, Vec<u8>)> {
    bound_keys_for_context(PromptContext::OnFoot)
}

/// Returns PC key-cap bindings for a specific [`PromptContext`].
pub fn bound_keys_for_context(ctx: PromptContext) -> Vec<(PadControl, Vec<u8>)> {
    let binds = current_bindings();
    let kbd_drive = KBD_DRIVING_ATOMIC.load(Ordering::Relaxed);
    build_prompt_table(&binds, kbd_drive, ctx)
}

/// Returns all six context-specific key-cap tables for live prompt switching.
pub fn all_context_bound_keys() -> [Vec<(PadControl, Vec<u8>)>; PromptContext::COUNT] {
    let binds = current_bindings();
    let kbd_drive = KBD_DRIVING_ATOMIC.load(Ordering::Relaxed);
    build_all_prompt_tables(&binds, kbd_drive)
}

fn build_all_prompt_tables(
    binds: &ControlBindings,
    kbd_drive: bool,
) -> [Vec<(PadControl, Vec<u8>)>; PromptContext::COUNT] {
    std::array::from_fn(|idx| {
        build_prompt_table(binds, kbd_drive, PromptContext::from_u8(idx as u8))
    })
}

fn append_unique(mut base: Vec<u8>, extra: &[u8]) -> Vec<u8> {
    for &vk in extra {
        if vk != 0 && !base.contains(&vk) {
            base.push(vk);
        }
    }
    base
}

fn is_mouse_claimed_globally(binds: &ControlBindings, vk: u8) -> bool {
    binds.digital_pairs.iter().any(|&(k, _)| k == vk)
        || binds.focus_keys.contains(&vk)
        || binds.map_keys.contains(&vk)
        || binds.walk_keys.contains(&vk)
        || binds.lt_key == vk
        || binds.rt_key == vk
        || binds.drag_left_keys.contains(&vk)
        || binds.drag_right_keys.contains(&vk)
}

fn build_prompt_table(
    binds: &ControlBindings,
    kbd_drive: bool,
    ctx: PromptContext,
) -> Vec<(PadControl, Vec<u8>)> {
    use PadControl as Pc;
    let pad_vks = |bit: u32| -> Vec<u8> {
        let mut collected = Vec::new();
        for &(vk, b) in &binds.digital_pairs {
            if b == bit && !collected.contains(&vk) {
                collected.push(vk);
            }
        }
        collected
    };
    let with_default_mouse = |list: Vec<u8>, mouse_vk: u8| -> Vec<u8> {
        if is_mouse_claimed_globally(binds, mouse_vk) {
            list
        } else {
            append_unique(list, &[mouse_vk])
        }
    };
    let trigger_vks = |bound_vk: u8, fallback_mouse: u8| -> Vec<u8> {
        if is_mouse_button_vk(bound_vk) {
            vec![bound_vk]
        } else {
            append_unique(vec![fallback_mouse], &[bound_vk])
        }
    };
    let single = |vk: u8| if vk != 0 { vec![vk] } else { Vec::new() };
    let view_vks = if binds.map_keys.is_empty() {
        binds.cinematic_view_keys.clone()
    } else {
        binds.map_keys.clone()
    };

    let mut table = vec![
        (Pc::Menu, pad_vks(gi::MENU)),
        (Pc::View, view_vks.clone()),
        (Pc::A, pad_vks(gi::A)),
        (Pc::B, pad_vks(gi::B)),
        (Pc::X, pad_vks(gi::X)),
        (Pc::Y, pad_vks(gi::Y)),
        (Pc::Up, pad_vks(gi::UP)),
        (Pc::Down, pad_vks(gi::DOWN)),
        (Pc::Left, pad_vks(gi::LEFT)),
        (Pc::Right, pad_vks(gi::RIGHT)),
        (
            Pc::LeftShoulder,
            with_default_mouse(pad_vks(gi::LEFT_SHOULDER), mouse_vk::X1),
        ),
        (
            Pc::RightShoulder,
            with_default_mouse(pad_vks(gi::RIGHT_SHOULDER), mouse_vk::X2),
        ),
        (Pc::LeftStick, pad_vks(gi::LEFT_STICK)),
        (
            Pc::RightStick,
            with_default_mouse(pad_vks(gi::RIGHT_STICK), mouse_vk::MMB),
        ),
        (Pc::LeftTrigger, trigger_vks(binds.lt_key, mouse_vk::RMB)),
        (Pc::RightTrigger, trigger_vks(binds.rt_key, mouse_vk::LMB)),
        (Pc::LeftStickUp, single(binds.fwd_key)),
        (Pc::LeftStickDown, single(binds.back_key)),
        (Pc::LeftStickLeft, single(binds.left_key)),
        (Pc::LeftStickRight, single(binds.right_key)),
        (Pc::RightStickUp, vec![pegasus_core::pad::VK_MOUSE_UP]),
        (Pc::RightStickDown, vec![pegasus_core::pad::VK_MOUSE_DOWN]),
        (Pc::RightStickLeft, vec![pegasus_core::pad::VK_MOUSE_LEFT]),
        (Pc::RightStickRight, vec![pegasus_core::pad::VK_MOUSE_RIGHT]),
    ];

    let override_row = |dst_tbl: &mut [(PadControl, Vec<u8>)], ctrl: PadControl, vks: Vec<u8>| {
        if let Some((_, dst)) = dst_tbl.iter_mut().find(|(c, _)| *c == ctrl) {
            *dst = vks;
        }
    };

    match ctx {
        PromptContext::OnFoot => table,
        PromptContext::Menu => {
            let menu_view = if view_vks.is_empty() {
                vec![0x09]
            } else {
                view_vks
            };
            for (ctrl, vks) in [
                (Pc::LeftShoulder, vec![b'Q']),
                (Pc::RightShoulder, vec![b'E']),
                (Pc::A, vec![0x0D, 0x20]),
                (Pc::B, vec![0x1B, 0x08]),
                (Pc::X, vec![b'F']),
                (Pc::Y, vec![b'R']),
                (Pc::View, menu_view),
                (Pc::LeftStick, vec![0x11]),
                (Pc::RightStick, vec![b'C']),
                (Pc::Up, vec![0x26]),
                (Pc::Down, vec![0x28]),
                (Pc::Left, vec![0x25]),
                (Pc::Right, vec![0x27]),
                (Pc::LeftTrigger, vec![mouse_vk::RMB]),
                (Pc::RightTrigger, vec![mouse_vk::LMB]),
            ] {
                override_row(&mut table, ctrl, vks);
            }
            table
        }
        PromptContext::Wheel => {
            for (ctrl, vks) in [
                (Pc::RightShoulder, vec![b'R']),
                (Pc::Left, vec![b'Q']),
                (Pc::Right, vec![b'E']),
                (Pc::A, vec![mouse_vk::LMB, b'F', 0x20]),
                (Pc::X, vec![b'X']),
                (Pc::Y, vec![b'G']),
            ] {
                override_row(&mut table, ctrl, vks);
            }
            table
        }
        PromptContext::LockOn => {
            for (ctrl, vks) in [
                (Pc::X, vec![b'E']),
                (Pc::B, vec![b'F']),
                (Pc::Y, vec![b'R']),
                (Pc::A, vec![b'Q']),
                (Pc::RightShoulder, vec![b'G']),
                (Pc::Right, vec![b'H']),
            ] {
                override_row(&mut table, ctrl, vks);
            }
            table
        }
        PromptContext::Vehicle => {
            if !kbd_drive {
                return table;
            }
            if binds.fwd_key != 0 {
                override_row(&mut table, Pc::RightTrigger, vec![binds.fwd_key]);
            }
            if binds.back_key != 0 {
                override_row(&mut table, Pc::LeftTrigger, vec![binds.back_key]);
            }
            let a_binds = append_unique(single(binds.handbrake_key), &binds.duck_keys);
            if !a_binds.is_empty() {
                override_row(&mut table, Pc::A, a_binds);
            }
            if !binds.horn_keys.is_empty() {
                override_row(&mut table, Pc::LeftStick, binds.horn_keys.clone());
            }
            if !binds.headlights_keys.is_empty() {
                override_row(&mut table, Pc::Right, binds.headlights_keys.clone());
            }
            if !binds.radio_keys.is_empty() {
                override_row(&mut table, Pc::Left, binds.radio_keys.clone());
            }
            override_row(&mut table, Pc::RightShoulder, vec![mouse_vk::LMB]);
            override_row(&mut table, Pc::X, vec![0x09]);
            if !binds.cinematic_view_keys.is_empty() {
                override_row(&mut table, Pc::B, binds.cinematic_view_keys.clone());
            }
            override_row(&mut table, Pc::LeftStickUp, vec![0x10]);
            override_row(&mut table, Pc::LeftStickDown, vec![0x11]);
            table
        }
        PromptContext::Aircraft => {
            if !binds.aircraft.any_bound() {
                return build_prompt_table(binds, kbd_drive, PromptContext::Vehicle);
            }
            let air = &binds.aircraft;
            let pairs = [
                (Pc::RightTrigger, PilotAction::ThrottleUp),
                (Pc::LeftTrigger, PilotAction::ThrottleDown),
                (Pc::X, PilotAction::YawLeft),
                (Pc::B, PilotAction::YawRight),
                (Pc::LeftStick, PilotAction::Gear),
                (Pc::LeftStickUp, PilotAction::PitchDown),
                (Pc::LeftStickDown, PilotAction::PitchUp),
                (Pc::LeftStickLeft, PilotAction::RollLeft),
                (Pc::LeftStickRight, PilotAction::RollRight),
            ];
            for (ctrl, act) in pairs {
                let list = air.vks(act);
                if !list.is_empty() {
                    override_row(&mut table, ctrl, list.to_vec());
                }
            }
            let mut fire_list = air.vks(PilotAction::Fire).to_vec();
            if let Some(pos) = fire_list.iter().position(|&vk| vk == mouse_vk::LMB)
                && pos > 0
            {
                fire_list.remove(pos);
                fire_list.insert(0, mouse_vk::LMB);
            }
            if !fire_list.is_empty() {
                override_row(&mut table, Pc::RightShoulder, fire_list);
            }
            table
        }
    }
}

const fn choose_prompt_context(
    in_menu: bool,
    wheel_open: bool,
    pilot: bool,
    driver: bool,
    lock_on: bool,
) -> PromptContext {
    if in_menu {
        PromptContext::Menu
    } else if wheel_open {
        PromptContext::Wheel
    } else if pilot {
        PromptContext::Aircraft
    } else if driver {
        PromptContext::Vehicle
    } else if lock_on {
        PromptContext::LockOn
    } else {
        PromptContext::OnFoot
    }
}

#[inline]
fn set_live_prompt_context(ctx: PromptContext) {
    #[cfg(windows)]
    pegasus_game::prompts::hook::set_prompt_context(ctx);
    #[cfg(unix)]
    let _ = ctx;
}

// ============================================================================
// Motion queues, sensitivity, radial cursor math, and stick filters
// ============================================================================

export_query!(pub, mouse_captured, bool, {
    POINTER_LOCKED.load(Ordering::Relaxed)
});

pub(super) fn map_open_hint() -> bool {
    MAP_HINT_OPEN.load(Ordering::Relaxed)
}

pub(super) fn wheel_inverted() -> bool {
    INVERT_WHEEL_ATOMIC.load(Ordering::Relaxed)
}

pub(super) fn ingest_raw_mouse_delta(dx: i64, dy: i64, wheel: i64) {
    if dx != 0 {
        DELTA_X.fetch_add(dx, Ordering::Relaxed);
    }
    if dy != 0 {
        DELTA_Y.fetch_add(dy, Ordering::Relaxed);
    }
    if wheel != 0 {
        WHEEL_TICKS.fetch_add(wheel, Ordering::Relaxed);
    }
    if (dx | dy) != 0 {
        if !super::raw_mouse::is_active() {
            pegasus_core::warp_input::push_raw_mouse_delta(dx, dy);
        }
        veh::note_mouse_motion();
        if controls_mode() != ControlsMode::Pad {
            pegasus_game::prompts::hook::set_active_input(false, false);
        }
        if !RSTICK_MOUSE_HELD.load(Ordering::Relaxed) {
            cam_hook::add_motion_i64(dx, dy);
        }
    }
}

pub(super) fn flush_pending_motion() {
    DELTA_X.store(0, Ordering::Relaxed);
    DELTA_Y.store(0, Ordering::Relaxed);
    WHEEL_TICKS.store(0, Ordering::Relaxed);
    AIMING_ARMED_NOW.store(false, Ordering::Relaxed);
    cam_hook::clear_motion();
    pegasus_core::warp_input::on_sim_input_sampled();
    STICK_VELOCITY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    // Held analog puzzle drags intentionally keep their stick position across cursor releases.
    MAP_TOGGLE_SM
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .reset();
}

export_query!(pub, look_sensitivity, f32, {
    let _ = current_bindings();
    f32::from_bits(BASE_SENS_BITS.load(Ordering::Relaxed)).max(0.01)
});

export_query!(pub, camera_look_sensitivity, f32, {
    let base = look_sensitivity();
    let ads = read_ads_mult();
    scale_look_sensitivity(base, ads, AIMING_ARMED_NOW.load(Ordering::Relaxed))
});

fn scale_look_sensitivity(base: f32, ads_mult: f32, armed_ads: bool) -> f32 {
    let effective = if armed_ads { base * ads_mult } else { base };
    effective.max(0.01)
}

fn read_ads_mult() -> f32 {
    let bits = ADS_MULT_BITS.load(Ordering::Relaxed);
    if bits == 0 {
        1.0
    } else {
        f32::from_bits(bits).clamp(ADS_RANGE.0, ADS_RANGE.1)
    }
}

export_query!(pub, vehicle_auto_center_mode, AutoCenterMode, {
    let _ = current_bindings();
    AutoCenterMode::from_u8(AUTOCENTER_ATOMIC.load(Ordering::Relaxed))
});

export_query!(pub, keyboard_driving_wanted, bool, {
    let _ = current_bindings();
    KBD_DRIVING_ATOMIC.load(Ordering::Relaxed)
});

pub fn flight_overrides_bound() -> bool {
    controls_mode() != ControlsMode::Pad && current_bindings().aircraft.any_bound()
}

export_query!(pub, look_invert_y, bool, {
    let _ = current_bindings();
    INVERT_PITCH_ATOMIC.load(Ordering::Relaxed)
});

fn scale_walk_vector(x: f32, y: f32, target_len: f32) -> (f32, f32) {
    let mag = x.hypot(y);
    if mag <= 0.001 {
        (x, y)
    } else {
        let ratio = target_len / mag;
        (x * ratio, y * ratio)
    }
}

fn clamp_unit_disk(x: f32, y: f32) -> (f32, f32) {
    let mag = x.hypot(y);
    if mag > 1.0 {
        (x / mag, y / mag)
    } else {
        (x, y)
    }
}

fn apply_unarmed_lmb_melee(
    on_foot: bool,
    wheel_open: bool,
    mouse_mask: u32,
    enabled: bool,
    unarmed: Option<bool>,
    classic_x: bool,
    btn_mask: &mut u32,
) {
    let ready = enabled
        && on_foot
        && !wheel_open
        && (mouse_mask & MOUSE_BTN_L) != 0
        && unarmed == Some(true);
    if ready {
        *btn_mask |= if classic_x { gi::X } else { gi::B };
    }
}

fn radial_cursor_to_stick(px_x: i32, px_y: i32, width: i32, height: i32) -> (f32, f32) {
    if width <= 0 || height <= 0 {
        return ZERO_AXIS;
    }
    let dx = px_x as f32 - (width as f32 * 0.5);
    let dy = (height as f32 * 0.5) - px_y as f32;
    let short_side = width.min(height) as f32;
    let inner = (short_side * 0.025).max(10.0);
    let outer = (short_side * 0.18).max(inner + 20.0);
    let radius = dx.hypot(dy);
    if !radius.is_finite() || radius <= inner {
        return ZERO_AXIS;
    }
    let frac = ((radius - inner) / (outer - inner)).clamp(0.0, 1.0);
    let stick_mag = 0.35 + 0.65 * frac;
    ((dx / radius) * stick_mag, (dy / radius) * stick_mag)
}

fn reset_wheel_stick() {
    WHEEL_VEC_X_BITS.store(0, Ordering::Relaxed);
    WHEEL_VEC_Y_BITS.store(0, Ordering::Relaxed);
}

fn sample_wheel_stick() -> Option<(f32, f32)> {
    if !WHEEL_UI_SHOWN.load(Ordering::Acquire) {
        return None;
    }
    let clamp_axis = |bits: u32| {
        let v = f32::from_bits(bits);
        if v.is_finite() {
            v.clamp(-1.0, 1.0)
        } else {
            0.0
        }
    };
    Some((
        clamp_axis(WHEEL_VEC_X_BITS.load(Ordering::Relaxed)),
        clamp_axis(WHEEL_VEC_Y_BITS.load(Ordering::Relaxed)),
    ))
}

fn post_wheel_cursor_toggle(open: bool) {
    #[cfg(windows)]
    {
        let raw = ACTIVE_HWND.load(Ordering::Acquire);
        if raw != 0 {
            // SAFETY: Valid window handle recorded on window thread.
            unsafe {
                win_msg::PostMessageW(
                    raw as win_found::HWND,
                    WM_SYNC_WHEEL_CURSOR,
                    usize::from(open),
                    0,
                );
            }
        }
    }
    #[cfg(unix)]
    let _ = open;
}

// ============================================================================
// Win32 cursor lock, raw input registration, and window message router
// ============================================================================

#[cfg(windows)]
fn register_raw_sink(window: win_found::HWND, force_switch: bool) -> bool {
    if matches!(controls_mode(), ControlsMode::Pad) {
        return false;
    }
    let hwnd_id = window as usize;
    let mut owner = WINDOW_OWNER.lock().unwrap_or_else(|e| e.into_inner());
    if !owner.needs_registration(hwnd_id, force_switch) {
        if hwnd_id != 0 && super::raw_mouse::is_active() {
            super::raw_mouse::set_target_hwnd(hwnd_id);
        }
        return hwnd_id != 0 && owner.raw_sink_hwnd == hwnd_id;
    }
    let _ = current_bindings();
    if super::raw_mouse::ensure_started(hwnd_id) {
        owner.raw_sink_hwnd = hwnd_id;
        return true;
    }
    let device_desc = win_input::RAWINPUTDEVICE {
        usUsagePage: 0x01,
        usUsage: 0x02,
        dwFlags: 0,
        hwndTarget: window,
    };
    // SAFETY: Valid `RAWINPUTDEVICE` descriptor for mouse input.
    let ok = unsafe {
        win_input::RegisterRawInputDevices(
            &device_desc,
            1,
            size_of::<win_input::RAWINPUTDEVICE>() as u32,
        ) != 0
    };
    if ok {
        let switched = owner.raw_sink_hwnd != 0 && owner.raw_sink_hwnd != hwnd_id;
        owner.raw_sink_hwnd = hwnd_id;
        if switched {
            tracing::info!("kbm: retargeted Win32 Raw Input mouse to active HWND");
        } else {
            tracing::info!("kbm: registered Win32 Raw Input mouse");
        }
    } else {
        tracing::warn!("kbm: RegisterRawInputDevices failed");
    }
    ok
}

#[cfg(windows)]
pub fn register_raw_mouse(window: win_found::HWND) {
    let _ = register_raw_sink(window, false);
}

#[cfg(windows)]
fn pin_cursor_center(window: win_found::HWND) {
    unsafe {
        let mut bounds = win_found::RECT::default();
        if win_msg::GetClientRect(window, &mut bounds) == 0 {
            return;
        }
        let mut mid = win_found::POINT {
            x: bounds.left + (bounds.right - bounds.left) / 2,
            y: bounds.top + (bounds.bottom - bounds.top) / 2,
        };
        win_gdi::ClientToScreen(window, &mut mid);
        let _ = win_msg::SetCursorPos(mid.x, mid.y);
        let pin_box = win_found::RECT {
            left: mid.x,
            top: mid.y,
            right: mid.x.saturating_add(1),
            bottom: mid.y.saturating_add(1),
        };
        win_msg::ClipCursor(&pin_box);
    }
}

#[cfg(windows)]
pub fn set_capture(window: win_found::HWND, enable: bool) {
    let hwnd_id = window as usize;
    if enable {
        let _ = register_raw_sink(window, true);
    }
    let was_locked = POINTER_LOCKED.swap(enable, Ordering::AcqRel);
    let prev_hwnd = {
        let mut owner = WINDOW_OWNER.lock().unwrap_or_else(|e| e.into_inner());
        let old = owner.captured_hwnd;
        owner.captured_hwnd = if enable { hwnd_id } else { 0 };
        old
    };
    if was_locked == enable && (!enable || prev_hwnd == hwnd_id) {
        return;
    }
    unsafe {
        if enable {
            pin_cursor_center(window);
            if !was_locked {
                while win_msg::ShowCursor(0) >= 0 {}
            }
            tracing::debug!("kbm: cursor captured (1x1 center pin)");
        } else {
            win_msg::ClipCursor(std::ptr::null());
            while win_msg::ShowCursor(1) < 0 {}
            HELD_MOUSE_MASK.store(0, Ordering::Relaxed);
            RSTICK_MOUSE_HELD.store(false, Ordering::Relaxed);
            flush_pending_motion();
            tracing::debug!("kbm: cursor released");
        }
    }
}

/// Releases any active cursor clip or hidden-cursor state on shutdown or restart.
pub fn release_cursor() {
    #[cfg(windows)]
    {
        POINTER_LOCKED.store(false, Ordering::Release);
        WINDOW_OWNER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .captured_hwnd = 0;
        RESTORE_AFTER_MENU.store(false, Ordering::Release);
        RELEASED_FOR_MAP.store(false, Ordering::Release);
        WHEEL_UI_WANTED.store(false, Ordering::Release);
        WHEEL_UI_SHOWN.store(false, Ordering::Release);
        WHEEL_UI_RESTORE_LOCK.store(false, Ordering::Release);
        reset_wheel_stick();
        unsafe { win_msg::ClipCursor(std::ptr::null()) };
        unsafe { while win_msg::ShowCursor(1) < 0 {} };
    }
}

#[cfg(windows)]
fn clip_cursor_inside_client(window: win_found::HWND, recenter: bool) {
    unsafe {
        let mut bounds = win_found::RECT::default();
        if win_msg::GetClientRect(window, &mut bounds) == 0 {
            return;
        }
        let mut top_left = win_found::POINT {
            x: bounds.left,
            y: bounds.top,
        };
        let mut bot_right = win_found::POINT {
            x: bounds.right,
            y: bounds.bottom,
        };
        win_gdi::ClientToScreen(window, &mut top_left);
        win_gdi::ClientToScreen(window, &mut bot_right);
        if bot_right.x <= top_left.x || bot_right.y <= top_left.y {
            return;
        }
        if recenter {
            let cx = top_left.x + (bot_right.x - top_left.x) / 2;
            let cy = top_left.y + (bot_right.y - top_left.y) / 2;
            let _ = win_msg::SetCursorPos(cx, cy);
        }
        let confine_box = win_found::RECT {
            left: top_left.x,
            top: top_left.y,
            right: bot_right.x,
            bottom: bot_right.y,
        };
        win_msg::ClipCursor(&confine_box);
    }
}

#[cfg(windows)]
fn apply_system_cursor(hand: bool) {
    unsafe {
        while win_msg::ShowCursor(1) < 0 {}
        let icon = if hand {
            win_msg::IDC_HAND
        } else {
            win_msg::IDC_ARROW
        };
        let handle = win_msg::LoadCursorW(std::ptr::null_mut(), icon);
        if handle.is_null() {
            return;
        }
        win_msg::SetCursor(handle);
    }
}

#[cfg(windows)]
fn activate_wheel_cursor(window: win_found::HWND) {
    let blocked = settings_overlay_open()
        || super::mod_bridge::is_input_captured()
        || world_map::is_map_active()
        || matches!(controls_mode(), ControlsMode::Pad)
        || unsafe { win_msg::GetForegroundWindow() != window };
    if blocked {
        return;
    }
    if POINTER_LOCKED.load(Ordering::Acquire) {
        WHEEL_UI_RESTORE_LOCK.store(true, Ordering::Release);
        set_capture(window, false);
    }
    WHEEL_UI_SHOWN.store(true, Ordering::Release);
    reset_wheel_stick();
    clip_cursor_inside_client(window, true);
    apply_system_cursor(false);
}

#[cfg(windows)]
fn deactivate_wheel_cursor(window: win_found::HWND, recapture: bool) {
    let was_shown = WHEEL_UI_SHOWN.swap(false, Ordering::AcqRel);
    reset_wheel_stick();
    if !was_shown {
        if !recapture {
            WHEEL_UI_RESTORE_LOCK.store(false, Ordering::Release);
        }
        return;
    }
    unsafe { win_msg::ClipCursor(std::ptr::null()) };
    HELD_MOUSE_MASK.store(0, Ordering::Relaxed);
    let had_lock = WHEEL_UI_RESTORE_LOCK.swap(false, Ordering::AcqRel);
    let can_relock = recapture
        && had_lock
        && !settings_overlay_open()
        && !super::mod_bridge::is_input_captured()
        && !world_map::is_map_active()
        && mnk_enabled()
        && unsafe { win_msg::GetForegroundWindow() == window };
    if can_relock {
        set_capture(window, true);
    }
}

#[cfg(windows)]
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum MapMsgAction {
    PassThrough,
    ForwardKeepLock,
    UnlockOnly,
    UnlockAndForward,
}

#[cfg(windows)]
fn route_map_message(wheel_only: bool, msg: u32) -> MapMsgAction {
    if wheel_only {
        return if msg == win_msg::WM_MOUSEWHEEL {
            MapMsgAction::ForwardKeepLock
        } else {
            MapMsgAction::PassThrough
        };
    }
    const FORWARDED_MSGS: [u32; 9] = [
        win_msg::WM_MOUSEMOVE,
        win_msg::WM_LBUTTONDOWN,
        win_msg::WM_LBUTTONUP,
        win_msg::WM_RBUTTONDOWN,
        win_msg::WM_RBUTTONUP,
        win_msg::WM_MBUTTONDOWN,
        win_msg::WM_MBUTTONUP,
        win_msg::WM_XBUTTONDOWN,
        win_msg::WM_MOUSEWHEEL,
    ];
    if FORWARDED_MSGS.contains(&msg) {
        MapMsgAction::UnlockAndForward
    } else {
        MapMsgAction::UnlockOnly
    }
}

#[cfg(windows)]
fn should_hide_pad_cursor(msg: u32, lparam: isize, foreground: bool) -> bool {
    let region = (lparam as u32) & 0xFFFF;
    foreground && msg == win_msg::WM_SETCURSOR && region == win_msg::HTCLIENT
}

/// Synchronizes cursor unlock/re-lock on the window thread when `F1` Settings or a mod menu toggles.
pub fn notify_menu_state_changed(open: bool) {
    #[cfg(windows)]
    {
        if open {
            let had_lock = POINTER_LOCKED.load(Ordering::Acquire)
                || WHEEL_UI_RESTORE_LOCK.swap(false, Ordering::AcqRel);
            if had_lock {
                RESTORE_AFTER_MENU.store(true, Ordering::Release);
            }
            WHEEL_UI_WANTED.store(false, Ordering::Release);
            WHEEL_UI_SHOWN.store(false, Ordering::Release);
            reset_wheel_stick();
            unsafe { win_msg::ClipCursor(std::ptr::null()) };
        }
        let raw = ACTIVE_HWND.load(Ordering::Acquire);
        if raw != 0 {
            unsafe {
                win_msg::PostMessageW(
                    raw as win_found::HWND,
                    WM_SYNC_MENU_CURSOR,
                    usize::from(open),
                    0,
                );
            }
        }
    }
    #[cfg(unix)]
    let _ = open;
}

#[cfg(windows)]
fn map_client_to_overlay(window: win_found::HWND, px_x: i32, px_y: i32) -> Option<(i32, i32)> {
    let menu_rect = pegasus_gpu::overlay::live_menu_rect()?;
    let mut bounds = win_found::RECT::default();
    if unsafe { win_msg::GetClientRect(window, &mut bounds) } == 0 {
        return None;
    }
    let width = (bounds.right - bounds.left).max(1) as f64;
    let height = (bounds.bottom - bounds.top).max(1) as f64;
    let back_x = (f64::from(px_x) * f64::from(menu_rect.back_w) / width).round() as i32;
    let back_y = (f64::from(px_y) * f64::from(menu_rect.back_h) / height).round() as i32;
    Some(menu_rect.to_logical(back_x, back_y))
}

#[cfg(windows)]
fn unlock_for_overlay_cursor(window: win_found::HWND) {
    if WHEEL_UI_SHOWN.swap(false, Ordering::AcqRel) {
        WHEEL_UI_WANTED.store(false, Ordering::Release);
        reset_wheel_stick();
        if WHEEL_UI_RESTORE_LOCK.swap(false, Ordering::AcqRel) {
            RESTORE_AFTER_MENU.store(true, Ordering::Release);
        }
        unsafe { win_msg::ClipCursor(std::ptr::null()) };
    }
    if POINTER_LOCKED.load(Ordering::Acquire) {
        RESTORE_AFTER_MENU.store(true, Ordering::Release);
        set_capture(window, false);
    }
    let hand = crate::settings::cursor_is_hand() || super::mod_bridge::cursor_is_hand();
    apply_system_cursor(hand);
}

#[cfg(windows)]
fn handle_focus_drop(window: win_found::HWND) {
    let owns = WINDOW_OWNER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .matches_loss_owner(window as usize);
    if owns {
        RELEASED_FOR_MAP.store(false, Ordering::Relaxed);
        WHEEL_UI_WANTED.store(false, Ordering::Release);
        deactivate_wheel_cursor(window, false);
        world_map::reset_on_focus_loss();
        set_capture(window, false);
    }
}

#[cfg(windows)]
fn repin_if_captured(window: win_found::HWND) {
    let owned = POINTER_LOCKED.load(Ordering::Acquire)
        && WINDOW_OWNER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .captured_hwnd
            == window as usize;
    if owned {
        pin_cursor_center(window);
    }
}

#[cfg(windows)]
fn decode_mouse_button_event(msg: u32, w_param: usize) -> Option<(u32, bool)> {
    let xbtn = || match (w_param >> 16) as u16 {
        1 => Some(MOUSE_BTN_X1),
        2 => Some(MOUSE_BTN_X2),
        _ => None,
    };
    match msg {
        win_msg::WM_LBUTTONDOWN => Some((MOUSE_BTN_L, true)),
        win_msg::WM_LBUTTONUP => Some((MOUSE_BTN_L, false)),
        win_msg::WM_RBUTTONDOWN => Some((MOUSE_BTN_R, true)),
        win_msg::WM_RBUTTONUP => Some((MOUSE_BTN_R, false)),
        win_msg::WM_MBUTTONDOWN => Some((MOUSE_BTN_M, true)),
        win_msg::WM_MBUTTONUP => Some((MOUSE_BTN_M, false)),
        win_msg::WM_XBUTTONDOWN => xbtn().map(|b| (b, true)),
        win_msg::WM_XBUTTONUP => xbtn().map(|b| (b, false)),
        _ => None,
    }
}

#[cfg(windows)]
fn apply_mouse_mask_bit(bit: u32, down: bool) {
    if down {
        HELD_MOUSE_MASK.fetch_or(bit, Ordering::Relaxed);
    } else {
        HELD_MOUSE_MASK.fetch_and(!bit, Ordering::Relaxed);
    }
}

#[cfg(windows)]
fn signed_wheel_from_wparam(w_param: usize) -> i64 {
    let raw = i64::from(((w_param >> 16) as u16) as i16);
    if INVERT_WHEEL_ATOMIC.load(Ordering::Relaxed) {
        -raw
    } else {
        raw
    }
}

#[cfg(windows)]
fn dispatch_settings_message(
    window: win_found::HWND,
    msg: u32,
    w_param: usize,
    l_param: isize,
) -> Option<bool> {
    let capturing = REBIND_ACTIVE.load(Ordering::Acquire);
    let listening = capturing && REBIND_ARMED.load(Ordering::Acquire);
    let px_x = (l_param as u32 & 0xFFFF) as i16 as i32;
    let px_y = ((l_param as u32 >> 16) & 0xFFFF) as i16 as i32;
    match msg {
        win_msg::WM_KILLFOCUS => {
            set_capture(window, false);
            Some(false)
        }
        win_msg::WM_SETCURSOR => {
            if (l_param as u32 & 0xFFFF) == win_msg::HTCLIENT {
                unlock_for_overlay_cursor(window);
                Some(true)
            } else {
                Some(false)
            }
        }
        win_msg::WM_MOUSEMOVE => {
            unlock_for_overlay_cursor(window);
            if !capturing && let Some((lx, ly)) = map_client_to_overlay(window, px_x, px_y) {
                crate::settings::on_mouse_move(lx, ly);
            }
            Some(true)
        }
        win_msg::WM_LBUTTONDOWN => {
            unlock_for_overlay_cursor(window);
            if listening {
                REBIND_CAPTURED_MOUSE.store(mouse_vk::LMB, Ordering::Release);
            } else if !capturing && let Some((lx, ly)) = map_client_to_overlay(window, px_x, px_y) {
                crate::settings::on_mouse_down(lx, ly);
            }
            Some(true)
        }
        win_msg::WM_LBUTTONUP => {
            crate::settings::on_mouse_up();
            Some(true)
        }
        win_msg::WM_RBUTTONDOWN => {
            if listening {
                REBIND_CAPTURED_MOUSE.store(mouse_vk::RMB, Ordering::Release);
            } else if !capturing {
                crate::settings::on_right_click();
            }
            Some(true)
        }
        win_msg::WM_MBUTTONDOWN => {
            if listening {
                REBIND_CAPTURED_MOUSE.store(mouse_vk::MMB, Ordering::Release);
            }
            Some(true)
        }
        win_msg::WM_XBUTTONDOWN => {
            if listening {
                match (w_param >> 16) as u16 {
                    1 => REBIND_CAPTURED_MOUSE.store(mouse_vk::X1, Ordering::Release),
                    2 => REBIND_CAPTURED_MOUSE.store(mouse_vk::X2, Ordering::Release),
                    _ => {}
                }
            }
            Some(true)
        }
        win_msg::WM_RBUTTONUP
        | win_msg::WM_MBUTTONUP
        | win_msg::WM_XBUTTONUP
        | win_msg::WM_INPUT => Some(true),
        win_msg::WM_MOUSEWHEEL => {
            if !capturing {
                let mut pt = win_found::POINT { x: px_x, y: px_y };
                unsafe { win_gdi::ScreenToClient(window, &mut pt) };
                let notches = ((w_param >> 16) as u16) as i16;
                let (lx, ly) = map_client_to_overlay(window, pt.x, pt.y).unwrap_or((0, 0));
                crate::settings::on_mouse_wheel(lx, ly, notches);
            }
            Some(true)
        }
        _ => None,
    }
}

#[cfg(windows)]
fn dispatch_mod_bridge_message(
    window: win_found::HWND,
    msg: u32,
    w_param: usize,
    l_param: isize,
) -> Option<bool> {
    let px_x = (l_param as u32 & 0xFFFF) as i16 as i32;
    let px_y = ((l_param as u32 >> 16) & 0xFFFF) as i16 as i32;
    let query_dims = || -> (u32, u32) {
        let mut bounds = win_found::RECT::default();
        if unsafe { win_msg::GetClientRect(window, &mut bounds) } != 0 {
            (
                (bounds.right - bounds.left).max(1) as u32,
                (bounds.bottom - bounds.top).max(1) as u32,
            )
        } else {
            (1, 1)
        }
    };
    match msg {
        win_msg::WM_KILLFOCUS => {
            set_capture(window, false);
            Some(false)
        }
        win_msg::WM_SETCURSOR => {
            if (l_param as u32 & 0xFFFF) == win_msg::HTCLIENT {
                unlock_for_overlay_cursor(window);
                Some(true)
            } else {
                Some(false)
            }
        }
        win_msg::WM_MOUSEMOVE => {
            unlock_for_overlay_cursor(window);
            let (cw, ch) = query_dims();
            super::mod_bridge::on_mouse_move(px_x, px_y, cw, ch);
            Some(true)
        }
        win_msg::WM_LBUTTONDOWN => {
            unlock_for_overlay_cursor(window);
            let (cw, ch) = query_dims();
            super::mod_bridge::on_mouse_move(px_x, px_y, cw, ch);
            super::mod_bridge::on_mouse_button(1, true);
            Some(true)
        }
        win_msg::WM_LBUTTONUP => {
            super::mod_bridge::on_mouse_button(1, false);
            Some(true)
        }
        win_msg::WM_RBUTTONDOWN => {
            super::mod_bridge::on_mouse_button(2, true);
            Some(true)
        }
        win_msg::WM_RBUTTONUP => {
            super::mod_bridge::on_mouse_button(2, false);
            Some(true)
        }
        win_msg::WM_MBUTTONDOWN => {
            super::mod_bridge::on_mouse_button(4, true);
            Some(true)
        }
        win_msg::WM_MBUTTONUP => {
            super::mod_bridge::on_mouse_button(4, false);
            Some(true)
        }
        win_msg::WM_MOUSEWHEEL => {
            let mut pt = win_found::POINT { x: px_x, y: px_y };
            unsafe { win_gdi::ScreenToClient(window, &mut pt) };
            let (cw, ch) = query_dims();
            super::mod_bridge::on_mouse_move(pt.x, pt.y, cw, ch);
            super::mod_bridge::on_mouse_wheel(((w_param >> 16) as u16) as i16);
            Some(true)
        }
        win_msg::WM_INPUT | win_msg::WM_XBUTTONDOWN | win_msg::WM_XBUTTONUP => Some(true),
        _ => None,
    }
}

#[cfg(windows)]
fn dispatch_wheel_cursor_message(
    window: win_found::HWND,
    msg: u32,
    w_param: usize,
    l_param: isize,
) -> Option<bool> {
    if let Some((bit, down)) = decode_mouse_button_event(msg, w_param) {
        apply_mouse_mask_bit(bit, down);
        return Some(true);
    }
    match msg {
        win_msg::WM_SETCURSOR => {
            if (l_param as u32 & 0xFFFF) == win_msg::HTCLIENT {
                apply_system_cursor(false);
                Some(true)
            } else {
                Some(false)
            }
        }
        win_msg::WM_MOUSEMOVE => {
            apply_system_cursor(false);
            let px_x = (l_param as u32 & 0xFFFF) as i16 as i32;
            let px_y = ((l_param as u32 >> 16) & 0xFFFF) as i16 as i32;
            let mut bounds = win_found::RECT::default();
            if unsafe { win_msg::GetClientRect(window, &mut bounds) } != 0 {
                let (rx, ry) = radial_cursor_to_stick(
                    px_x,
                    px_y,
                    bounds.right - bounds.left,
                    bounds.bottom - bounds.top,
                );
                WHEEL_VEC_X_BITS.store(rx.to_bits(), Ordering::Relaxed);
                WHEEL_VEC_Y_BITS.store(ry.to_bits(), Ordering::Relaxed);
            }
            Some(true)
        }
        win_msg::WM_SIZE | win_msg::WM_MOVE => {
            clip_cursor_inside_client(window, false);
            Some(false)
        }
        win_msg::WM_KILLFOCUS => {
            handle_focus_drop(window);
            Some(false)
        }
        win_msg::WM_ACTIVATE => {
            if (w_param & 0xFFFF) == 0 {
                handle_focus_drop(window);
            } else {
                clip_cursor_inside_client(window, false);
            }
            Some(false)
        }
        win_msg::WM_MOUSEWHEEL => {
            WHEEL_TICKS.fetch_add(signed_wheel_from_wparam(w_param), Ordering::Relaxed);
            Some(true)
        }
        win_msg::WM_INPUT => Some(true),
        _ => None,
    }
}

#[cfg(windows)]
fn ingest_win32_raw_input(l_param: isize) {
    if !mouse_captured() || super::raw_mouse::is_active() {
        return;
    }
    let mut packet = std::mem::MaybeUninit::<win_input::RAWINPUT>::zeroed();
    let mut buf_bytes = size_of::<win_input::RAWINPUT>() as u32;
    let hdr_bytes = size_of::<win_input::RAWINPUTHEADER>() as u32;
    let result_bytes = unsafe {
        win_input::GetRawInputData(
            l_param as win_input::HRAWINPUT,
            win_input::RID_INPUT,
            packet.as_mut_ptr().cast(),
            &mut buf_bytes,
            hdr_bytes,
        )
    };
    if result_bytes == u32::MAX {
        return;
    }
    let decoded = unsafe { packet.assume_init() };
    if decoded.header.dwType != win_input::RIM_TYPEMOUSE {
        return;
    }
    let mouse_rec = unsafe { decoded.data.mouse };
    if (mouse_rec.usFlags & 1) == 0 {
        ingest_raw_mouse_delta(i64::from(mouse_rec.lLastX), i64::from(mouse_rec.lLastY), 0);
    }
}

#[cfg(windows)]
fn dispatch_hotkey_keydown(window: win_found::HWND, w_param: usize, l_param: isize) -> bool {
    let repeated = (l_param & (1 << 30)) != 0;
    if w_param == usize::from(gi::SETTINGS_HOTKEY_VK)
        && (POINTER_LOCKED.load(Ordering::Acquire) || WHEEL_UI_SHOWN.load(Ordering::Acquire))
    {
        if WHEEL_UI_RESTORE_LOCK.swap(false, Ordering::AcqRel)
            || POINTER_LOCKED.load(Ordering::Acquire)
        {
            RESTORE_AFTER_MENU.store(true, Ordering::Release);
        }
        WHEEL_UI_WANTED.store(false, Ordering::Release);
        deactivate_wheel_cursor(window, false);
        set_capture(window, false);
        return false;
    }
    if repeated || settings_overlay_open() {
        return false;
    }
    if w_param == FORCE_ON_FOOT_VK {
        let active = !FORCE_ON_FOOT.fetch_xor(true, Ordering::SeqCst);
        tracing::info!(active, "kbm: force on-foot mode toggled (F9)");
        return true;
    }
    if w_param == 0x75 {
        set_capture(window, !mouse_captured());
        return true;
    }
    if w_param == 0x77 && veh::auto_center_hook_active() {
        let cycled = veh::cycle_auto_center();
        drop(set_vehicle_auto_center_mode(cycled));
        return true;
    }
    if mouse_captured() && matches!(w_param, 0xDB | 0xDD) {
        let factor = if w_param == 0xDB { 1.0 / 1.15 } else { 1.15 };
        let updated = adjust_sensitivity(factor);
        tracing::info!(sensitivity = updated, "kbm: look sensitivity adjusted");
        return true;
    }
    false
}

#[cfg(windows)]
pub fn handle_window_message(window: win_found::HWND, msg: u32, wp: usize, lp: isize) -> bool {
    ACTIVE_HWND.store(window as usize, Ordering::Release);

    if msg == WM_SYNC_MENU_CURSOR {
        if wp != 0 {
            unlock_for_overlay_cursor(window);
        } else if !settings_overlay_open()
            && !super::mod_bridge::is_input_captured()
            && RESTORE_AFTER_MENU.swap(false, Ordering::AcqRel)
            && mnk_enabled()
            && !world_map::is_map_active()
        {
            set_capture(window, true);
        }
        return true;
    }

    if msg == WM_SYNC_WHEEL_CURSOR {
        if wp != 0 {
            activate_wheel_cursor(window);
        } else {
            deactivate_wheel_cursor(window, true);
        }
        return true;
    }

    if settings_overlay_open() {
        if let Some(handled) = dispatch_settings_message(window, msg, wp, lp) {
            return handled;
        }
    } else if super::mod_bridge::is_input_captured()
        && let Some(handled) = dispatch_mod_bridge_message(window, msg, wp, lp)
    {
        return handled;
    }

    if matches!(controls_mode(), ControlsMode::Pad) {
        if mouse_captured() {
            set_capture(window, false);
        }
        let fg = unsafe { win_msg::GetForegroundWindow() == window };
        let hid = should_hide_pad_cursor(msg, lp, fg);
        if hid {
            unsafe { win_msg::SetCursor(std::ptr::null_mut()) };
        }
        return hid;
    }
    let _ = register_raw_sink(window, false);

    let last_poll = MAP_HINT_STAMP_US.load(Ordering::Acquire);
    let hint_fresh = last_poll != 0 && gi::now().saturating_sub(last_poll) <= MAP_HINT_TTL_US;
    let fast_skip_map = msg == win_msg::WM_INPUT
        && POINTER_LOCKED.load(Ordering::Relaxed)
        && !RELEASED_FOR_MAP.load(Ordering::Relaxed)
        && hint_fresh
        && !MAP_HINT_OPEN.load(Ordering::Relaxed);
    let map_open = !fast_skip_map && world_map::is_map_active();

    if map_open {
        if WHEEL_UI_SHOWN.load(Ordering::Acquire) {
            let restore = WHEEL_UI_RESTORE_LOCK.swap(false, Ordering::AcqRel);
            WHEEL_UI_WANTED.store(false, Ordering::Release);
            deactivate_wheel_cursor(window, false);
            if restore {
                RELEASED_FOR_MAP.store(true, Ordering::Relaxed);
            }
        }
        let route = route_map_message(world_map::wheel_pulses_only(), msg);
        if matches!(
            route,
            MapMsgAction::UnlockOnly | MapMsgAction::UnlockAndForward
        ) && mouse_captured()
        {
            set_capture(window, false);
            RELEASED_FOR_MAP.store(true, Ordering::Relaxed);
        }
        if matches!(
            route,
            MapMsgAction::ForwardKeepLock | MapMsgAction::UnlockAndForward
        ) {
            world_map::on_message(window, msg, wp, lp);
            return false;
        }
    } else if RELEASED_FOR_MAP.load(Ordering::Relaxed)
        && matches!(msg, win_msg::WM_MOUSEMOVE | win_msg::WM_INPUT)
        && !settings_overlay_open()
        && !WHEEL_UI_SHOWN.load(Ordering::Acquire)
    {
        RELEASED_FOR_MAP.store(false, Ordering::Relaxed);
        set_capture(window, true);
    }

    if WHEEL_UI_SHOWN.load(Ordering::Acquire)
        && let Some(handled) = dispatch_wheel_cursor_message(window, msg, wp, lp)
    {
        return handled;
    }

    if msg == win_msg::WM_LBUTTONDOWN && !mouse_captured() && gi::maps_keys() {
        set_capture(window, true);
        return true;
    }
    if let Some((bit, down)) = decode_mouse_button_event(msg, wp) {
        apply_mouse_mask_bit(bit, down);
        return false;
    }

    match msg {
        win_msg::WM_SIZE | win_msg::WM_MOVE => {
            repin_if_captured(window);
            false
        }
        win_msg::WM_KILLFOCUS => {
            handle_focus_drop(window);
            false
        }
        win_msg::WM_ACTIVATE => {
            if (wp & 0xFFFF) == 0 {
                handle_focus_drop(window);
            } else {
                super::raw_mouse::set_target_hwnd(window as usize);
                repin_if_captured(window);
            }
            false
        }
        win_msg::WM_MOUSEWHEEL => {
            if mouse_captured() && !super::raw_mouse::is_active() {
                WHEEL_TICKS.fetch_add(signed_wheel_from_wparam(wp), Ordering::Relaxed);
            }
            false
        }
        win_msg::WM_KEYDOWN => dispatch_hotkey_keydown(window, wp, lp),
        win_msg::WM_INPUT => {
            ingest_win32_raw_input(lp);
            false
        }
        _other => false,
    }
}

// ============================================================================
// Velocity-filtered stick look, puzzle analog drags, and map toggle macro
// ============================================================================

struct VelocityStickFilter {
    vel_x: f32,
    vel_y: f32,
    prev_tick: Option<Instant>,
    prev_move: Option<Instant>,
}

impl VelocityStickFilter {
    const fn idle() -> Self {
        Self {
            vel_x: 0.0,
            vel_y: 0.0,
            prev_tick: None,
            prev_move: None,
        }
    }

    fn clear(&mut self) {
        self.vel_x = 0.0;
        self.vel_y = 0.0;
        self.prev_tick = None;
        self.prev_move = None;
    }

    fn step(&mut self, dx: f32, dy: f32, sens: f32, invert_y: bool) -> (f32, f32) {
        let now_ts = Instant::now();
        let prev_stamp = self.prev_tick.replace(now_ts);
        let raw_dt = prev_stamp.map_or(0.004_f32, |ts| now_ts.duration_since(ts).as_secs_f32());
        let dt = raw_dt.clamp(0.001_f32, 0.05_f32);
        if (dx != 0.0) | (dy != 0.0) {
            self.prev_move = Some(now_ts);
        }
        let idle_expired = self
            .prev_move
            .is_none_or(|ts| now_ts.duration_since(ts).as_millis() >= 40);
        if idle_expired {
            self.vel_x = 0.0;
            self.vel_y = 0.0;
            return ZERO_AXIS;
        }
        let alpha = 1.0 - (-dt / 0.008).exp();
        let gain = sens * 0.00145 / dt;
        let pitch_dir = if invert_y { 1.0_f32 } else { -1.0_f32 };
        self.vel_x += alpha * (dx * gain - self.vel_x);
        self.vel_y += alpha * (dy * pitch_dir * gain - self.vel_y);

        let mag = self.vel_x.hypot(self.vel_y);
        if mag <= 0.001 {
            return ZERO_AXIS;
        }
        let curved = (0.24 + 0.76 * mag.min(1.0)) / mag;
        (
            (self.vel_x * curved).clamp(-1.0, 1.0),
            (self.vel_y * curved).clamp(-1.0, 1.0),
        )
    }
}

static STICK_VELOCITY: Mutex<VelocityStickFilter> = Mutex::new(VelocityStickFilter::idle());

fn filter_mouse_to_stick(dx: f32, dy: f32, sens: f32, invert_y: bool) -> (f32, f32) {
    STICK_VELOCITY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .step(dx, dy, sens, invert_y)
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct AnalogDragPoint {
    x: f32,
    y: f32,
}

impl AnalogDragPoint {
    fn step(self, dx: f32, dy: f32, range_counts: f32, invert_y: bool) -> Self {
        let dy_signed = if invert_y { dy } else { -dy };
        let (nx, ny) = clamp_unit_disk(
            self.x + dx / range_counts,
            self.y + dy_signed / range_counts,
        );
        Self { x: nx, y: ny }
    }

    fn as_stick(self) -> (f32, f32) {
        let r = self.x.hypot(self.y);
        if r < DRAG_REST_EPS {
            return ZERO_AXIS;
        }
        let out_r = DRAG_DEADZONE + (1.0 - DRAG_DEADZONE) * r.min(1.0);
        let k = out_r / r;
        (self.x * k, self.y * k)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct AnalogDragPair {
    left: Option<AnalogDragPoint>,
    right: Option<AnalogDragPoint>,
}

impl AnalogDragPair {
    fn update_slot(
        slot: &mut Option<AnalogDragPoint>,
        held: bool,
        dx: f32,
        dy: f32,
        range_counts: f32,
        invert_y: bool,
    ) -> Option<(f32, f32)> {
        if !held {
            *slot = None;
            return None;
        }
        let next = slot
            .unwrap_or_default()
            .step(dx, dy, range_counts, invert_y);
        *slot = Some(next);
        Some(next.as_stick())
    }

    fn tick(
        &mut self,
        left_held: bool,
        right_held: bool,
        dx: f32,
        dy: f32,
        range_counts: f32,
        invert_y: bool,
    ) -> (Option<(f32, f32)>, Option<(f32, f32)>) {
        (
            Self::update_slot(&mut self.left, left_held, dx, dy, range_counts, invert_y),
            Self::update_slot(&mut self.right, right_held, dx, dy, range_counts, invert_y),
        )
    }
}

static PUZZLE_DRAG: Mutex<AnalogDragPair> = Mutex::new(AnalogDragPair {
    left: None,
    right: None,
});

fn active_drag_range() -> f32 {
    let bits = DRAG_RANGE_BITS.load(Ordering::Relaxed);
    if bits == 0 {
        DRAG_DEFAULT_RANGE
    } else {
        f32::from_bits(bits)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum MapPulsePhase {
    #[default]
    Idle,
    PulseOpen {
        expires_us: u64,
    },
    PulseClose {
        expires_us: u64,
    },
}

#[derive(Debug, Default)]
struct MapToggleMacro {
    prev_down: bool,
    phase: MapPulsePhase,
}

impl MapToggleMacro {
    fn reset(&mut self) {
        self.prev_down = false;
        self.phase = MapPulsePhase::Idle;
    }

    fn step(&mut self, down: bool, map_open: bool, now_us: u64) -> u32 {
        let rising_edge = down && !self.prev_down;
        self.prev_down = down;

        match self.phase {
            MapPulsePhase::PulseOpen { expires_us } if now_us >= expires_us || map_open => {
                self.phase = MapPulsePhase::Idle;
            }
            MapPulsePhase::PulseClose { expires_us } if now_us >= expires_us || !map_open => {
                self.phase = MapPulsePhase::Idle;
            }
            _ => {}
        }

        if rising_edge && self.phase == MapPulsePhase::Idle {
            self.phase = if map_open {
                MapPulsePhase::PulseClose {
                    expires_us: now_us.saturating_add(MAP_CLOSE_PULSE_US),
                }
            } else {
                MapPulsePhase::PulseOpen {
                    expires_us: now_us.saturating_add(MAP_OPEN_PULSE_US),
                }
            };
        }

        match self.phase {
            MapPulsePhase::Idle => 0,
            MapPulsePhase::PulseOpen { .. } => gi::VIEW,
            MapPulsePhase::PulseClose { .. } => gi::B,
        }
    }
}

static MAP_TOGGLE_SM: Mutex<MapToggleMacro> = Mutex::new(MapToggleMacro {
    prev_down: false,
    phase: MapPulsePhase::Idle,
});

#[derive(Debug, Default)]
struct PauseEscGuard {
    prev_menu: bool,
    mask_esc: bool,
}

impl PauseEscGuard {
    fn step(&mut self, in_menu: bool, esc_down: bool) -> bool {
        if in_menu && !self.prev_menu {
            self.mask_esc = esc_down;
        } else if !in_menu || !esc_down {
            self.mask_esc = false;
        }
        self.prev_menu = in_menu;
        self.mask_esc
    }
}

static ESC_DEBOUNCE: Mutex<PauseEscGuard> = Mutex::new(PauseEscGuard {
    prev_menu: false,
    mask_esc: false,
});

// ============================================================================
// Context-specific pad synthesis (Menu, Wheel, Lock-On, Driving, Pilot, Foot)
// ============================================================================

fn is_lock_on_key(vk: u8) -> bool {
    matches!(vk, b'E' | b'F' | b'R' | b'Q' | b'G' | b'H')
}

fn apply_unarmed_lock_on(pressed: &[gi::KeyState], btn_mask: &mut u32) {
    const TABLE: [(u8, u32); 6] = [
        (b'E', gi::X),
        (b'F', gi::B),
        (b'R', gi::Y),
        (b'Q', gi::A),
        (b'G', gi::RIGHT_SHOULDER),
        (b'H', gi::RIGHT),
    ];
    let added = TABLE
        .into_iter()
        .filter(|&(vk, _)| key_is_down(pressed, vk))
        .fold(0u32, |acc, (_, bit)| acc | bit);
    *btn_mask |= added;
}

#[allow(clippy::too_many_arguments)]
fn apply_radial_wheel_controls(
    binds: &ControlBindings,
    pressed: &[gi::KeyState],
    mouse_mask: u32,
    wheel_ticks: i64,
    cursor_vec: Option<(f32, f32)>,
    btn_mask: &mut u32,
    lt: &mut f32,
    rt: &mut f32,
    rx: &mut f32,
    ry: &mut f32,
) {
    let mut out_btns = 0u32;
    let hold_lb = binds
        .digital_pairs
        .iter()
        .any(|&(vk, bit)| bit == gi::LEFT_SHOULDER && binding_is_down(pressed, mouse_mask, vk))
        || ((mouse_mask & MOUSE_BTN_X1) != 0 && !binds.drag_left_keys.contains(&mouse_vk::X1));
    if hold_lb {
        out_btns |= gi::LEFT_SHOULDER;
    }
    if key_is_down(pressed, b'R') {
        out_btns |= gi::RIGHT_SHOULDER;
    }
    if key_is_down(pressed, b'Q') || wheel_ticks > 0 {
        out_btns |= gi::LEFT;
    }
    if key_is_down(pressed, b'E') || wheel_ticks < 0 {
        out_btns |= gi::RIGHT;
    }
    if (mouse_mask & MOUSE_BTN_L) != 0 || key_is_down(pressed, b'F') || key_is_down(pressed, 0x20) {
        out_btns |= gi::A;
    }
    if key_is_down(pressed, b'X') {
        out_btns |= gi::X;
    }
    if key_is_down(pressed, b'G') {
        out_btns |= gi::Y;
    }
    *btn_mask = out_btns;
    *lt = 0.0;
    *rt = 0.0;
    if let Some((wx, wy)) = cursor_vec {
        *rx = wx;
        *ry = wy;
    }
}

fn evaluate_menu_controls(
    binds: &ControlBindings,
    pressed: &[gi::KeyState],
    mouse_mask: u32,
    map_open: bool,
    suppress_esc: bool,
) -> (u32, f32, f32) {
    let axis = |vk: u8| {
        if key_is_down(pressed, vk) {
            1.0_f32
        } else {
            0.0_f32
        }
    };
    let mut btns = 0u32;
    if key_is_down(pressed, 0x0D) || key_is_down(pressed, 0x20) {
        btns |= gi::A;
    }
    if (!suppress_esc && key_is_down(pressed, 0x1B))
        || key_is_down(pressed, 0x08)
        || (!map_open && (mouse_mask & MOUSE_BTN_R) != 0)
    {
        btns |= gi::B;
    }
    for (vk, pad_bit) in [
        (b'Q', gi::LEFT_SHOULDER),
        (b'E', gi::RIGHT_SHOULDER),
        (b'F', gi::X),
        (b'R', gi::Y),
        (0x11, gi::LEFT_STICK),
        (b'C', gi::RIGHT_STICK),
        (0x26, gi::UP),
        (0x28, gi::DOWN),
        (0x25, gi::LEFT),
        (0x27, gi::RIGHT),
    ] {
        if key_is_down(pressed, vk) {
            btns |= pad_bit;
        }
    }
    if !map_open && key_is_down(pressed, 0x09) {
        btns |= gi::VIEW;
    }
    if map_open {
        let pan_x = axis(binds.right_key) - axis(binds.left_key);
        let pan_y = axis(binds.fwd_key) - axis(binds.back_key);
        (btns, pan_x, pan_y)
    } else {
        for (vk, pad_bit) in [
            (binds.fwd_key, gi::UP),
            (binds.back_key, gi::DOWN),
            (binds.left_key, gi::LEFT),
            (binds.right_key, gi::RIGHT),
        ] {
            if key_is_down(pressed, vk) {
                btns |= pad_bit;
            }
        }
        (btns, 0.0, 0.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_gameplay_buttons(
    binds: &ControlBindings,
    pressed: &[gi::KeyState],
    mouse_mask: u32,
    driving: bool,
    cinematic_cam: bool,
    direct_cam: bool,
    wheel_open: bool,
    lock_on: bool,
    aircraft_filter: Option<&AircraftBindings>,
) -> u32 {
    let lean_mod = |vk: u8| matches!(vk, 0x10 | 0x11 | 0xA0..=0xA3);
    let handbrake_on = driving && !cinematic_cam && binds.handbrake_key != 0;
    let pilot_owns = |vk: u8| aircraft_filter.is_some_and(|air| air.claims_vk(vk));
    let tab_weapon_cycle = driving && !wheel_open;
    let vehicle_owns = |vk: u8| {
        driving
            && (binds.horn_keys.contains(&vk)
                || binds.radio_keys.contains(&vk)
                || binds.headlights_keys.contains(&vk)
                || binds.duck_keys.contains(&vk)
                || binds.cinematic_view_keys.contains(&vk))
    };

    let mut mask = 0u32;
    for &(vk, pad_bit) in &binds.digital_pairs {
        let masked_out = pilot_owns(vk)
            || (lock_on && is_lock_on_key(vk))
            || (driving && lean_mod(vk))
            || (handbrake_on && vk == binds.handbrake_key)
            || (tab_weapon_cycle && vk == 0x09)
            || vehicle_owns(vk);
        if !masked_out && binding_is_down(pressed, mouse_mask, vk) {
            mask |= pad_bit;
        }
    }

    if driving {
        for (list, pad_bit) in [
            (&binds.horn_keys, gi::LEFT_STICK),
            (&binds.radio_keys, gi::LEFT),
            (&binds.headlights_keys, gi::RIGHT),
            (&binds.duck_keys, gi::A),
            (&binds.cinematic_view_keys, gi::B),
        ] {
            if any_binding_down(pressed, mouse_mask, list) {
                mask |= pad_bit;
            }
        }
        if tab_weapon_cycle && key_is_down(pressed, 0x09) {
            mask |= gi::X;
        }
    }
    if handbrake_on && binding_is_down(pressed, mouse_mask, binds.handbrake_key) {
        mask |= gi::A;
    }

    if binds
        .focus_keys
        .iter()
        .copied()
        .any(|vk| !pilot_owns(vk) && binding_is_down(pressed, mouse_mask, vk))
    {
        mask |= gi::LEFT_STICK | gi::RIGHT_STICK;
    }

    let mouse_vk_claimed = |vk: u8| {
        pilot_owns(vk)
            || is_mouse_claimed_globally(binds, vk)
            || (handbrake_on && binds.handbrake_key == vk)
            || (direct_cam && binds.rstick_hold_key == vk)
            || (aircraft_filter.is_none() && binds.walk_keys.contains(&vk))
            || vehicle_owns(vk)
    };
    for (mouse_bit, vk, pad_bit) in [
        (MOUSE_BTN_M, mouse_vk::MMB, gi::RIGHT_STICK),
        (MOUSE_BTN_X1, mouse_vk::X1, gi::LEFT_SHOULDER),
        (MOUSE_BTN_X2, mouse_vk::X2, gi::RIGHT_SHOULDER),
    ] {
        if (mouse_mask & mouse_bit) != 0 && !mouse_vk_claimed(vk) {
            mask |= pad_bit;
        }
    }

    if lock_on {
        apply_unarmed_lock_on(pressed, &mut mask);
    }
    mask
}

#[allow(clippy::too_many_arguments)]
fn apply_vehicle_driving(
    binds: &ControlBindings,
    pressed: &[gi::KeyState],
    mouse_mask: u32,
    wheel_open: bool,
    cinematic_cam: bool,
    btn_mask: &mut u32,
    lt: &mut f32,
    rt: &mut f32,
    ly: &mut f32,
) {
    let key_axis = |vk: u8| {
        if key_is_down(pressed, vk) {
            1.0_f32
        } else {
            0.0_f32
        }
    };
    let rt_fallback = if binds.duck_keys.contains(&binds.rt_key) {
        0.0
    } else {
        key_axis(binds.rt_key)
    };
    if cinematic_cam {
        *lt = (*lt).max(key_axis(binds.back_key));
        *rt = (*rt).max(key_axis(binds.fwd_key));
    } else {
        *lt = key_axis(binds.lt_key).max(key_axis(binds.back_key));
        *rt = rt_fallback.max(key_axis(binds.fwd_key));
        if !wheel_open && (mouse_mask & MOUSE_BTN_L) != 0 {
            *btn_mask |= gi::RIGHT_SHOULDER;
        }
    }
    *ly = key_axis(0x10) - key_axis(0x11);
}

struct PilotOutput {
    buttons: u32,
    lt: f32,
    rt: f32,
    lx: f32,
    ly: f32,
}

fn apply_aircraft_pilot(
    binds: &ControlBindings,
    pressed: &[gi::KeyState],
    mouse_mask: u32,
    out: &mut PilotOutput,
) {
    let air = &binds.aircraft;
    let act_val = |act: PilotAction| {
        if any_binding_down(pressed, mouse_mask, air.vks(act)) {
            1.0_f32
        } else {
            0.0_f32
        }
    };
    let free_move = |vk: u8| {
        if vk != 0 && !air.claims_vk(vk) && binding_is_down(pressed, mouse_mask, vk) {
            1.0_f32
        } else {
            0.0_f32
        }
    };

    let roll = act_val(PilotAction::RollRight) - act_val(PilotAction::RollLeft)
        + free_move(binds.right_key)
        - free_move(binds.left_key);
    let pitch = act_val(PilotAction::PitchDown) - act_val(PilotAction::PitchUp)
        + free_move(binds.fwd_key)
        - free_move(binds.back_key);
    out.lx = roll.clamp(-1.0, 1.0);
    out.ly = pitch.clamp(-1.0, 1.0);
    out.rt = out.rt.max(act_val(PilotAction::ThrottleUp));
    out.lt = out.lt.max(act_val(PilotAction::ThrottleDown));

    for (act, pad_bit) in [
        (PilotAction::YawLeft, gi::X),
        (PilotAction::YawRight, gi::B),
        (PilotAction::Fire, gi::RIGHT_SHOULDER),
        (PilotAction::Gear, gi::LEFT_STICK),
    ] {
        if any_binding_down(pressed, mouse_mask, air.vks(act)) {
            out.buttons |= pad_bit;
        }
    }
}

fn pick_stronger_axis(kbd: f32, mouse: f32) -> f32 {
    if mouse.abs() > kbd.abs() { mouse } else { kbd }
}

/// Evaluates the synthesized gamepad reading from current PC keyboard & mouse state.
pub(super) fn mnk_pad(pressed: &[gi::KeyState]) -> gi::PadState {
    let binds = current_bindings();
    let key_axis = |vk: u8| {
        if key_is_down(pressed, vk) {
            1.0_f32
        } else {
            0.0_f32
        }
    };

    let direct_cam = cam_hook::active();
    let captured = POINTER_LOCKED.load(Ordering::Relaxed);
    let map_open = world_map::map_is_open();
    MAP_HINT_OPEN.store(world_map::is_map_active(), Ordering::Relaxed);
    MAP_HINT_STAMP_US.store(gi::now(), Ordering::Release);

    let ui = cam_hook::refresh_ui_state();
    let wheel_open = ui.radial_wheel;
    let in_menu = ui.menu_active || map_open;

    // Publish authoritative live gameplay-camera gate to WarpForge Frame Warp so
    // menus, map, weapon wheel, F1/F5 overlays, and uncaptured cursor auto-bypass.
    {
        use pegasus_core::warp_input::{self, BypassReason};
        let settings_open = settings_overlay_open() || super::mod_bridge::is_input_captured();
        let effective_captured = captured || super::script::synth_mouse_active();
        let (warp_cam_ok, bypass) = if settings_open || ui.menu_active {
            (false, BypassReason::Menu)
        } else if map_open {
            (false, BypassReason::Map)
        } else if wheel_open {
            (false, BypassReason::Wheel)
        } else if !effective_captured {
            (false, BypassReason::Cursor)
        } else if controls_mode() == ControlsMode::Pad {
            (false, BypassReason::Inactive)
        } else {
            (true, BypassReason::None)
        };
        warp_input::set_gameplay_camera_active(warp_cam_ok, bypass);
    }

    let wheel_cursor_ok = wheel_open
        && !in_menu
        && !settings_overlay_open()
        && !super::mod_bridge::is_input_captured()
        && mnk_enabled();
    let wheel_cursor_live = WHEEL_UI_SHOWN.load(Ordering::Acquire);
    if wheel_cursor_ok && (captured || wheel_cursor_live) {
        if !WHEEL_UI_WANTED.swap(true, Ordering::AcqRel) {
            post_wheel_cursor_toggle(true);
        }
    } else if WHEEL_UI_WANTED.swap(false, Ordering::AcqRel) || wheel_cursor_live {
        reset_wheel_stick();
        post_wheel_cursor_toggle(false);
    }

    let mouse_mask = if captured || wheel_cursor_live {
        HELD_MOUSE_MASK.load(Ordering::Relaxed)
    } else {
        0
    };

    let suppress_esc = ESC_DEBOUNCE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .step(in_menu, key_is_down(pressed, 0x1B));

    let map_toggle_down = any_binding_down(pressed, mouse_mask, &binds.map_keys);
    let map_macro_bits = MAP_TOGGLE_SM
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .step(map_toggle_down, map_open, gi::now());

    // Menu / Frontend / Shop / World Map context
    if in_menu {
        set_live_prompt_context(PromptContext::Menu);
        AIMING_ARMED_NOW.store(false, Ordering::Relaxed);
        RSTICK_MOUSE_HELD.store(false, Ordering::Relaxed);
        let _ = DELTA_X.swap(0, Ordering::Relaxed);
        let _ = DELTA_Y.swap(0, Ordering::Relaxed);
        let _ = WHEEL_TICKS.swap(0, Ordering::Relaxed);

        let (mut btns, lx, ly) =
            evaluate_menu_controls(&binds, pressed, mouse_mask, map_open, suppress_esc);
        btns |= map_macro_bits;
        let mut lt = 0.0_f32;
        let mut rt = 0.0_f32;
        if map_open {
            let map_pad = world_map::sample_buttons();
            for (flag, pad_bit) in [
                (map_pad.a, gi::A),
                (map_pad.b, gi::B),
                (map_pad.x, gi::X),
                (map_pad.lb, gi::LEFT_SHOULDER),
                (map_pad.rb, gi::RIGHT_SHOULDER),
            ] {
                if flag {
                    btns |= pad_bit;
                }
            }
            if map_pad.lt {
                lt = 1.0;
            }
            if map_pad.rt {
                rt = 1.0;
            }
        }
        return gi::PadState {
            buttons: btns,
            left_trigger: lt,
            right_trigger: rt,
            left_x: lx,
            left_y: ly,
            right_x: 0.0,
            right_y: 0.0,
        };
    }

    // Active gameplay seat classification
    let seat_role = if FORCE_ON_FOOT.load(Ordering::Relaxed) {
        veh::Seat::None
    } else {
        veh::seat()
    };
    let driver = veh::keyboard_driving() && seat_role == veh::Seat::Driver;
    let pilot = binds.aircraft.any_bound() && seat_role == veh::Seat::AircraftPilot;
    let on_foot = seat_role == veh::Seat::None;
    let pilot_mouse = pilot && captured && FLIGHT_MOUSE_ON.load(Ordering::Relaxed);

    let eval_trigger = |bound_vk: u8, default_bit: u32, default_vk: u8| -> f32 {
        let mouse_owned_by_pilot = pilot && binds.aircraft.claims_vk(default_vk);
        if (binding_is_down(pressed, mouse_mask, bound_vk)
            && !(pilot && binds.aircraft.claims_vk(bound_vk)))
            || (!is_mouse_button_vk(bound_vk)
                && !mouse_owned_by_pilot
                && (mouse_mask & default_bit) != 0)
        {
            1.0
        } else {
            0.0
        }
    };
    let mut lt = eval_trigger(binds.lt_key, MOUSE_BTN_R, mouse_vk::RMB);
    let mut rt = eval_trigger(binds.rt_key, MOUSE_BTN_L, mouse_vk::LMB);

    let unarmed = if on_foot && !wheel_open {
        veh::is_unarmed()
    } else {
        None
    };
    let lock_on = on_foot && !wheel_open && lt > 0.5 && unarmed == Some(true);
    set_live_prompt_context(choose_prompt_context(
        false, wheel_open, pilot, driver, lock_on,
    ));

    let rs_hold = direct_cam
        && captured
        && !wheel_open
        && binds.rstick_hold_key != 0
        && binding_is_down(pressed, mouse_mask, binds.rstick_hold_key)
        && !key_is_down(pressed, 0x0D)
        && !key_is_down(pressed, 0x09);
    let allow_drag = captured && !wheel_open;
    let drag_l = allow_drag && any_binding_down(pressed, mouse_mask, &binds.drag_left_keys);
    let drag_r = allow_drag && any_binding_down(pressed, mouse_mask, &binds.drag_right_keys);
    let mouse_on_stick = rs_hold || drag_l || drag_r || pilot_mouse;
    if mouse_on_stick && !RSTICK_MOUSE_HELD.swap(true, Ordering::Relaxed) {
        cam_hook::clear_motion();
    } else if !mouse_on_stick {
        RSTICK_MOUSE_HELD.store(false, Ordering::Relaxed);
    }

    let cinematic_cam = driver && veh::is_cinematic_camera_active();
    let mut btns = evaluate_gameplay_buttons(
        &binds,
        pressed,
        mouse_mask,
        !pilot && driver,
        !pilot && cinematic_cam,
        direct_cam,
        !pilot && wheel_open,
        !pilot && lock_on,
        pilot.then_some(&binds.aircraft),
    );
    btns |= map_macro_bits;

    let wheel_ticks = WHEEL_TICKS.swap(0, Ordering::Relaxed);
    if !wheel_open {
        if wheel_ticks > 0 {
            btns |= gi::LEFT;
        } else if wheel_ticks < 0 {
            btns |= gi::RIGHT;
        }
    }

    let mut ly = key_axis(binds.fwd_key) - key_axis(binds.back_key);
    let mut lx = key_axis(binds.right_key) - key_axis(binds.left_key);
    if driver {
        apply_vehicle_driving(
            &binds,
            pressed,
            mouse_mask,
            wheel_open,
            cinematic_cam,
            &mut btns,
            &mut lt,
            &mut rt,
            &mut ly,
        );
    } else if pilot {
        let mut out = PilotOutput {
            buttons: btns,
            lt,
            rt,
            lx,
            ly,
        };
        apply_aircraft_pilot(&binds, pressed, mouse_mask, &mut out);
        btns = out.buttons;
        lt = out.lt;
        rt = out.rt;
        lx = out.lx;
        ly = out.ly;
    }

    apply_unarmed_lmb_melee(
        on_foot,
        wheel_open,
        mouse_mask,
        MELEE_ON_LMB.load(Ordering::Relaxed),
        unarmed,
        MELEE_SENDBIT_X.load(Ordering::Relaxed),
        &mut btns,
    );
    let is_armed_ads = on_foot && !wheel_open && unarmed == Some(false) && lt > 0.5;
    AIMING_ARMED_NOW.store(is_armed_ads, Ordering::Relaxed);

    let dx = DELTA_X.swap(0, Ordering::Relaxed) as f32;
    let dy = DELTA_Y.swap(0, Ordering::Relaxed) as f32;
    let active_sens = camera_look_sensitivity();
    let inv_y = INVERT_PITCH_ATOMIC.load(Ordering::Relaxed);
    if !direct_cam || !cam_hook::camera_live() {
        let rad = 0.0015 * active_sens;
        pegasus_core::warp_input::on_sim_input_sampled_with_scale(rad, rad, inv_y);
    }

    let (dragged_l, dragged_r) = PUZZLE_DRAG.lock().unwrap_or_else(|e| e.into_inner()).tick(
        drag_l,
        drag_r,
        dx,
        dy,
        active_drag_range(),
        inv_y,
    );

    let direct_controls_view = !rs_hold && cam_hook::camera_live();
    let (mut look_x, mut look_y) = if let Some(vec_r) = dragged_r {
        vec_r
    } else if dragged_l.is_some() {
        ZERO_AXIS
    } else if pilot_mouse {
        let (sx, sy) = filter_mouse_to_stick(dx, dy, active_sens, inv_y);
        lx = pick_stronger_axis(lx, sx);
        ly = pick_stronger_axis(ly, sy);
        ZERO_AXIS
    } else if direct_controls_view {
        ZERO_AXIS
    } else {
        filter_mouse_to_stick(dx, dy, active_sens, inv_y)
    };

    if wheel_open {
        apply_radial_wheel_controls(
            &binds,
            pressed,
            mouse_mask,
            wheel_ticks,
            sample_wheel_stick(),
            &mut btns,
            &mut lt,
            &mut rt,
            &mut look_x,
            &mut look_y,
        );
    }

    if look_x == 0.0 && look_y == 0.0 {
        (look_x, look_y) = clamp_unit_disk(
            key_axis(b'L') - key_axis(b'J'),
            key_axis(b'I') - key_axis(b'K'),
        );
    }

    if !driver && !pilot && any_binding_down(pressed, mouse_mask, &binds.walk_keys) {
        let bits = WALK_LEN_BITS.load(Ordering::Relaxed);
        let len = if bits == 0 {
            DEFAULT_WALK_LEN
        } else {
            f32::from_bits(bits)
        };
        (lx, ly) = scale_walk_vector(lx, ly, len);
    }
    if let Some((dlx, dly)) = dragged_l {
        lx = dlx;
        ly = dly;
    }

    gi::PadState {
        left_trigger: lt,
        right_trigger: rt,
        left_x: lx,
        left_y: ly,
        right_x: look_x,
        right_y: look_y,
        buttons: btns,
    }
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod kbm_unit_tests {
    use super::gi::*;
    use super::mouse_vk;
    use super::*;

    fn key(vk: u8) -> KeyState {
        KeyState {
            virtual_key: vk,
            ..Default::default()
        }
    }

    fn modern_binds() -> ControlBindings {
        compile_bindings(&HashMap::new())
    }

    fn layout_map(prof: Profile) -> HashMap<String, String> {
        prof.preset_pairs()
            .map(|(k, v)| (String::from(k), String::from(v)))
            .collect()
    }

    fn prompt_vks(table: &[(PadControl, Vec<u8>)], ctrl: PadControl) -> Vec<u8> {
        table
            .iter()
            .find(|(c, _)| *c == ctrl)
            .map(|(_, list)| list.clone())
            .unwrap_or_default()
    }

    fn foot_prompts(binds: &ControlBindings) -> Vec<(PadControl, Vec<u8>)> {
        build_prompt_table(
            binds,
            KBD_DRIVING_ATOMIC.load(Ordering::Relaxed),
            PromptContext::OnFoot,
        )
    }

    fn eval_btn(
        binds: &ControlBindings,
        pressed: &[KeyState],
        mouse_mask: u32,
        driving: bool,
        cinematic_cam: bool,
        direct: bool,
    ) -> u32 {
        evaluate_gameplay_buttons(
            binds,
            pressed,
            mouse_mask,
            driving,
            cinematic_cam,
            direct,
            false,
            false,
            None,
        )
    }

    fn sample_pilot(
        binds: &ControlBindings,
        pressed: &[KeyState],
        mouse_mask: u32,
    ) -> (u32, f32, f32, f32, f32) {
        let mut out = PilotOutput {
            buttons: evaluate_gameplay_buttons(
                binds,
                pressed,
                mouse_mask,
                false,
                false,
                true,
                false,
                false,
                Some(&binds.aircraft),
            ),
            lt: 0.0,
            rt: 0.0,
            lx: 0.0,
            ly: 0.0,
        };
        apply_aircraft_pilot(binds, pressed, mouse_mask, &mut out);
        (out.buttons, out.lt, out.rt, out.lx, out.ly)
    }

    #[test]
    fn x_key_is_read_before_its_jump_alias() {
        let x_for = |pairs: &[(&str, &str)]| -> Vec<u8> {
            let map: HashMap<String, String> = pairs
                .iter()
                .map(|&(k, v)| (String::from(k), String::from(v)))
                .collect();
            compile_bindings(&map)
                .digital_pairs
                .iter()
                .filter(|&&(_, bit)| bit == X)
                .map(|&(vk, _)| vk)
                .collect()
        };
        assert_eq!(x_for(&[("x", "K"), ("jump", "SPACE")]), vec![b'K']);
        assert_eq!(x_for(&[("jump", "J")]), vec![b'J']);
        assert_eq!(x_for(&[("x", "garbage"), ("jump", "J")]), vec![b'J']);
        assert_eq!(x_for(&[("x", "none"), ("jump", "J")]), Vec::<u8>::new());
        assert_eq!(x_for(&[("x", "K"), ("jump", "none")]), vec![b'K']);
    }

    #[test]
    fn ini_parser_strips_bom_comments_and_section_headers() {
        let sample = "\u{FEFF}sensitivity = 2.5 ; fast\r\n[Controls]\r\njump = E # remap\r\nsprint = LSHIFT\r\n";
        let parsed = parse_ini_entries(sample);
        let read = |k: &str| parsed.get(k).map(String::as_str);
        assert_eq!(read("sensitivity"), Some("2.5"));
        assert_eq!(read("jump"), Some("E"));
        assert_eq!(read("sprint"), Some("LSHIFT"));
    }

    #[test]
    fn non_utf8_controls_ini_utf16_le_be_and_ansi_are_read() {
        let scratch =
            std::env::temp_dir().join(format!("pegasus_kbm_codec_{}", std::process::id()));
        std::fs::create_dir_all(&scratch).expect("mkdir");
        let body = "jump = E\r\nsensitivity = 2\r\n";
        let mut utf16_le = vec![0xFF, 0xFE];
        utf16_le.extend(body.encode_utf16().flat_map(u16::to_le_bytes));
        let mut utf16_be = vec![0xFE, 0xFF];
        utf16_be.extend(body.encode_utf16().flat_map(u16::to_be_bytes));
        let latin1 = b"; touche \xE9\r\njump = E\r\nsensitivity = 2\r\n".to_vec();

        for (file_name, bytes) in [
            ("le.ini", utf16_le),
            ("be.ini", utf16_be),
            ("ansi.ini", latin1),
        ] {
            let file_path = scratch.join(file_name);
            std::fs::write(&file_path, bytes).expect("write");
            let parsed = parse_ini_entries(&load_ini_file(&file_path).unwrap_or_default());
            assert_eq!(
                parsed.get("jump").map(String::as_str),
                Some("E"),
                "{file_name}"
            );
            assert_eq!(
                parsed.get("sensitivity").map(String::as_str),
                Some("2"),
                "{file_name}"
            );
        }
        assert_eq!(load_ini_file(&scratch.join("absent.ini")), None);
        drop(std::fs::remove_dir_all(&scratch));
    }

    #[test]
    fn walk_binding_defaults_unbound_and_parses_ini_csv() {
        let plain = compile_bindings(&parse_ini_entries("sprint = SHIFT\n"));
        if pegasus_core::env::var("PEGASUS_WALK_KEY").is_err() {
            assert!(plain.walk_keys.is_empty());
        }
        let multi = compile_bindings(&parse_ini_entries("walk = G, Mouse4\n"));
        assert_eq!(multi.walk_keys, vec![b'G', mouse_vk::X1]);
        let cleared = compile_bindings(&parse_ini_entries("walk = none\n"));
        assert!(cleared.walk_keys.is_empty());
    }

    #[test]
    fn profile_inference_and_switching_keep_options_intact() {
        assert_eq!(
            detect_profile(&parse_ini_entries("sensitivity = 2.0\n")),
            Profile::Modern
        );
        assert_eq!(
            detect_profile(&parse_ini_entries("sprint = Ctrl\n")),
            Profile::Custom
        );
        assert_eq!(
            detect_profile(&layout_map(Profile::Classic)),
            Profile::Classic
        );

        let mut text =
            "; my file\nsensitivity = 2.5\nsprint = Ctrl\nA = Shift\nlb = Q\nprofile = custom\n"
                .to_owned();
        let mut map = parse_ini_entries(&text);
        rewrite_profile_entries(&mut text, &mut map, Profile::Classic);
        let parsed_classic = parse_ini_entries(&text);
        assert_eq!(parsed_classic, map);
        assert_eq!(
            parsed_classic.get("sensitivity").map(String::as_str),
            Some("2.5")
        );
        assert_eq!(
            parsed_classic.get("sprint").map(String::as_str),
            Some("SPACE")
        );
        assert_eq!(
            parsed_classic.get("crouch").map(String::as_str),
            Some("SHIFT")
        );
        assert!(!parsed_classic.contains_key("a") && !parsed_classic.contains_key("lb"));
        assert_eq!(
            parsed_classic.get("profile").map(String::as_str),
            Some("classic")
        );
        assert!(text.contains("; my file"));
        assert_eq!(detect_profile(&parsed_classic), Profile::Classic);

        rewrite_profile_entries(&mut text, &mut map, Profile::Modern);
        let parsed_modern = parse_ini_entries(&text);
        assert_eq!(
            parsed_modern.get("profile").map(String::as_str),
            Some("modern")
        );
        assert_eq!(
            parsed_modern.get("sensitivity").map(String::as_str),
            Some("2.5")
        );
        assert_eq!(detect_profile(&parsed_modern), Profile::Modern);
        assert_eq!(compile_bindings(&parsed_modern), modern_binds());
    }

    #[test]
    fn classic_preset_valid_keys_and_actions() {
        let valid_names = all_binding_ini_keys();
        for (k, v) in parse_spec_pairs(CLASSIC_LAYOUT_SPEC) {
            assert!(valid_names.contains(&k), "unknown classic key {k}");
            if !is_unbound_token(v) {
                for tok in v.split(',') {
                    assert!(decode_vk(tok).is_some(), "bad vk {tok} in {k} = {v}");
                }
            }
        }
        let classic = compile_bindings(&layout_map(Profile::Classic));
        let tap = |vk: u8| eval_btn(&classic, &[key(vk)], 0, false, false, false);
        assert_eq!(tap(0x10), LEFT_STICK);
        assert_eq!(tap(0x20), A);
        assert_eq!(tap(0x11), B);
        assert_eq!(tap(b'F'), Y);
        assert_eq!(tap(b'E'), Y);
        assert_eq!(tap(b'R'), 0);
        assert_eq!(tap(b'Q'), RIGHT_SHOULDER);
        assert_eq!(tap(b'C'), RIGHT_STICK);
        assert_eq!(tap(0x09), LEFT_SHOULDER);
        assert_eq!(tap(0x14), LEFT_STICK | RIGHT_STICK);
        assert_eq!(tap(b'B'), X);
        assert_eq!(eval_btn(&classic, &[], MOUSE_BTN_M, false, false, false), X);
        assert_eq!(eval_btn(&classic, &[key(0x20)], 0, true, false, false), A);
        assert_eq!(
            eval_btn(&classic, &[key(b'G')], 0, true, false, false),
            LEFT_STICK
        );
        assert_eq!(
            eval_btn(&classic, &[key(b'Q')], 0, true, false, false),
            LEFT
        );
        assert_eq!(
            eval_btn(&classic, &[key(b'H')], 0, true, false, false),
            RIGHT
        );
    }

    #[test]
    fn horn_radio_headlights_act_only_in_vehicle() {
        let mut cfg = modern_binds();
        cfg.horn_keys = vec![b'G'];
        cfg.radio_keys = vec![b'Q'];
        cfg.headlights_keys = vec![b'H'];
        assert_eq!(
            eval_btn(&cfg, &[key(b'Q')], 0, false, false, false),
            RIGHT_SHOULDER
        );
        assert_eq!(eval_btn(&cfg, &[key(b'G')], 0, false, false, false), 0);
        assert_eq!(eval_btn(&cfg, &[key(b'H')], 0, false, false, false), 0);
        assert_eq!(
            eval_btn(&cfg, &[key(b'G')], 0, true, false, false),
            LEFT_STICK
        );
        assert_eq!(eval_btn(&cfg, &[key(b'Q')], 0, true, false, false), LEFT);
        assert_eq!(eval_btn(&cfg, &[key(b'H')], 0, true, false, false), RIGHT);
    }

    #[test]
    fn walk_stick_and_ads_sensitivity_and_lmb_melee() {
        let (wx, wy) = scale_walk_vector(1.0, 1.0, 0.4);
        assert!((wx.hypot(wy) - 0.4).abs() < 1e-5);
        assert_eq!(scale_walk_vector(0.0, 0.0, 0.4), (0.0, 0.0));

        assert!((scale_look_sensitivity(0.8, 0.5, false) - 0.8).abs() < 1e-6);
        assert!((scale_look_sensitivity(0.8, 0.5, true) - 0.4).abs() < 1e-6);

        AIMING_ARMED_NOW.store(true, Ordering::Relaxed);
        flush_pending_motion();
        assert!(!AIMING_ARMED_NOW.load(Ordering::Relaxed));

        let check = |foot, wheel, mb, en, unarmed, use_x| {
            let mut out = 0u32;
            apply_unarmed_lmb_melee(foot, wheel, mb, en, unarmed, use_x, &mut out);
            out
        };
        assert_eq!(check(true, false, MOUSE_BTN_L, true, Some(true), false), B);
        assert_eq!(check(true, false, MOUSE_BTN_L, true, Some(true), true), X);
        assert_eq!(check(true, false, MOUSE_BTN_L, false, Some(true), false), 0);
        assert_eq!(check(true, false, MOUSE_BTN_L, true, Some(false), false), 0);
        assert_eq!(check(true, false, MOUSE_BTN_L, true, None, false), 0);
        assert_eq!(check(false, false, MOUSE_BTN_L, true, Some(true), false), 0);
        assert_eq!(check(true, true, MOUSE_BTN_L, true, Some(true), false), 0);
    }

    #[test]
    fn focus_melee_and_mouse_button_trigger_binds() {
        let def = modern_binds();
        assert_eq!(
            eval_btn(&def, &[key(0x14)], 0, false, false, false),
            LEFT_STICK | RIGHT_STICK
        );
        assert_eq!(
            eval_btn(&def, &[], MOUSE_BTN_X1, false, false, false),
            LEFT_SHOULDER
        );

        let focus_m4 = compile_bindings(&parse_ini_entries("focus = Mouse4\n"));
        assert_eq!(
            eval_btn(&focus_m4, &[], MOUSE_BTN_X1, false, false, false),
            LEFT_STICK | RIGHT_STICK
        );
        assert_eq!(
            eval_btn(&focus_m4, &[], MOUSE_BTN_X2, false, false, false),
            RIGHT_SHOULDER
        );

        let melee_m4 = compile_bindings(&parse_ini_entries("melee = Mouse4\n"));
        assert_eq!(
            eval_btn(&melee_m4, &[], MOUSE_BTN_X1, false, false, false),
            X
        );

        let rt_m4 = compile_bindings(&parse_ini_entries("rt = Mouse4\n"));
        assert_eq!(rt_m4.rt_key, mouse_vk::X1);
        assert_eq!(eval_btn(&rt_m4, &[], MOUSE_BTN_X1, false, false, false), 0);
        assert_eq!(
            prompt_vks(&foot_prompts(&rt_m4), PadControl::RightTrigger),
            vec![mouse_vk::X1]
        );
    }

    #[test]
    fn driving_space_handbrake_rmb_no_strobe_and_cinematic_yield() {
        let def = modern_binds();
        let space = [key(0x20)];
        assert_eq!(eval_btn(&def, &space, 0, false, false, false), X);
        assert_eq!(eval_btn(&def, &space, 0, true, false, false), A);
        assert_eq!(eval_btn(&def, &space, 0, true, true, false), X);

        let (mut btns, mut lt, mut rt, mut ly) = (0u32, 1.0, 0.0, 0.0);
        apply_vehicle_driving(
            &def,
            &[],
            MOUSE_BTN_R,
            false,
            false,
            &mut btns,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(btns & LEFT_SHOULDER, 0);
        assert_eq!(lt, 0.0);

        apply_vehicle_driving(
            &def,
            &[],
            MOUSE_BTN_L,
            false,
            false,
            &mut btns,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_ne!(btns & RIGHT_SHOULDER, 0);

        let mut wheel_btns = 0u32;
        apply_vehicle_driving(
            &def,
            &[],
            MOUSE_BTN_L,
            true,
            false,
            &mut wheel_btns,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(wheel_btns & RIGHT_SHOULDER, 0);
    }

    #[test]
    fn bound_keys_reflect_controls_ini_and_mouse_buttons() {
        let table = foot_prompts(&modern_binds());
        assert_eq!(prompt_vks(&table, PadControl::Menu), vec![0x1B, b'P']);
        assert_eq!(prompt_vks(&table, PadControl::View), vec![b'M']);
        assert_eq!(prompt_vks(&table, PadControl::Y), vec![b'F']);
        assert_eq!(prompt_vks(&table, PadControl::X), vec![0x20]);
        assert_eq!(prompt_vks(&table, PadControl::A), vec![0x10, 0x0D]);
        assert_eq!(prompt_vks(&table, PadControl::B), vec![b'R', 0x08]);
        assert_eq!(prompt_vks(&table, PadControl::LeftStick), vec![0x11]);
        assert_eq!(prompt_vks(&table, PadControl::RightStick), vec![b'C']);
        assert_eq!(
            prompt_vks(&table, PadControl::LeftShoulder),
            vec![0x09, mouse_vk::X1]
        );
        assert_eq!(
            prompt_vks(&table, PadControl::RightTrigger),
            vec![mouse_vk::LMB, b'X']
        );
        assert_eq!(
            prompt_vks(&table, PadControl::LeftTrigger),
            vec![mouse_vk::RMB, b'Z']
        );
        assert_eq!(prompt_vks(&table, PadControl::LeftStickUp), vec![b'W']);
        assert_eq!(
            prompt_vks(&table, PadControl::RightStickUp),
            vec![pegasus_core::pad::VK_MOUSE_UP]
        );
        assert_eq!(
            prompt_vks(&table, PadControl::RightStickDown),
            vec![pegasus_core::pad::VK_MOUSE_DOWN]
        );
        assert_eq!(
            prompt_vks(&table, PadControl::RightStickLeft),
            vec![pegasus_core::pad::VK_MOUSE_LEFT]
        );
        assert_eq!(
            prompt_vks(&table, PadControl::RightStickRight),
            vec![pegasus_core::pad::VK_MOUSE_RIGHT]
        );

        for entries in [HashMap::new(), layout_map(Profile::Classic)] {
            let tbl = foot_prompts(&compile_bindings(&entries));
            let all_covered = PadControl::ALL
                .iter()
                .all(|&ctrl| !prompt_vks(&tbl, ctrl).is_empty());
            assert!(all_covered);
        }
    }

    #[test]
    fn open_map_macro_taps_view_to_open_toggles_b_to_close_and_v_never_opens_map() {
        let map_spec = CONTROLS
            .iter()
            .find(|entry| entry.key == "map")
            .expect("map row");
        assert_eq!(map_spec.default_bind, "M");
        let def = modern_binds();
        assert_eq!(def.map_keys, vec![b'M']);
        assert_eq!(def.cinematic_view_keys, vec![b'V']);
        assert_eq!(eval_btn(&def, &[key(b'V')], 0, false, false, false), 0);
        assert_eq!(eval_btn(&def, &[key(b'V')], 0, true, false, false), B);
        assert_eq!(
            compile_bindings(&parse_ini_entries("map = Tab\n")).map_keys,
            vec![0x09]
        );
        assert!(
            compile_bindings(&parse_ini_entries("map = none\n"))
                .map_keys
                .is_empty()
        );
        assert_eq!(
            compile_bindings(&layout_map(Profile::Classic)).map_keys,
            vec![b'M']
        );
        let map_m4 = compile_bindings(&parse_ini_entries("map = Mouse4\n"));
        assert_eq!(eval_btn(&map_m4, &[], MOUSE_BTN_X1, false, false, false), 0);

        let mut sm = MapToggleMacro::default();
        assert_eq!(sm.step(false, false, 1_000), 0);
        assert_eq!(sm.step(true, false, 10_000), VIEW);
        assert_eq!(sm.step(false, false, 50_000), VIEW);
        assert_eq!(sm.step(false, false, 159_999), VIEW);
        assert_eq!(sm.step(false, false, 160_000), 0);

        assert_eq!(sm.step(true, false, 600_000), VIEW);
        assert_eq!(sm.step(false, false, 650_000), VIEW);
        assert_eq!(sm.step(true, false, 700_000), VIEW);
        assert_eq!(sm.step(false, false, 750_000), 0);

        assert_eq!(sm.step(true, false, 2_000_000), VIEW);
        assert_eq!(sm.step(true, true, 2_050_000), 0);
        assert_eq!(sm.step(true, true, 2_100_000), 0);
        assert_eq!(sm.step(false, true, 2_150_000), 0);

        assert_eq!(sm.step(true, true, 3_000_000), B);
        assert_eq!(sm.step(false, true, 3_100_000), B);
        assert_eq!(sm.step(false, true, 3_150_000), 0);

        assert_eq!(sm.step(true, true, 4_000_000), B);
        assert_eq!(sm.step(false, false, 4_040_000), 0);
    }

    #[test]
    fn vk_name_round_trips_and_upsert_preserves_comments() {
        for vk in [
            mouse_vk::LMB,
            mouse_vk::RMB,
            mouse_vk::MMB,
            mouse_vk::X1,
            mouse_vk::X2,
            b'W',
            b'E',
            b'0',
            b'9',
            0x20,
            0x10,
            0x11,
            0x12,
            0x09,
            0x0D,
            0x1B,
            0x08,
            0x25,
            0x26,
            0x27,
            0x28,
            0x14,
            0x2D,
            0x2E,
            0x24,
            0x23,
            0x21,
            0x22,
            0x70,
            0x7B,
            0x60,
            0x69,
            0x6A,
            0x6B,
            0x6D,
            0x6E,
            0x6F,
            0xBD,
            0xBB,
            0xBC,
            0xBE,
            0xBF,
            0xBA,
            0xDB,
            0xDD,
            0xDC,
            0xC0,
            0xDE,
        ] {
            let label = format_vk(vk);
            assert_eq!(decode_vk(&label), Some(vk), "vk={vk:#x} label={label}");
        }
        let doc = "; User comment\n[Controls]\na = Shift\nsensitivity = 1.5\njump = Space\n";
        let next = patch_ini_key(doc, "sprint", &["a"], "Ctrl");
        assert!(next.contains("; User comment"));
        assert!(next.contains("sprint = Ctrl"));
        assert!(!next.contains("a = Shift"));
        assert!(next.contains("sensitivity = 1.5"));
    }

    #[test]
    fn modifier_keys_expand_to_left_and_right_scan_codes() {
        let held = [key(0xA0), key(0xA3), key(0xA4)];
        assert!(key_is_down(&held, 0x10));
        assert!(key_is_down(&held, 0xA0));
        assert!(!key_is_down(&held, 0xA1));
        assert!(key_is_down(&held, 0x11));
        assert!(key_is_down(&held, 0x12));
    }

    #[test]
    fn modern_profile_populates_gta_pc_vehicle_and_aircraft_defaults_and_leaves_puzzle_drag_unbound()
     {
        let empty = HashMap::new();
        let def = compile_bindings(&empty);
        assert!(def.aircraft.any_bound());
        assert_eq!(def.horn_keys, vec![b'E']);
        assert_eq!(def.radio_keys, vec![b'Q']);
        assert_eq!(def.headlights_keys, vec![b'H']);
        assert_eq!(def.duck_keys, vec![b'X']);
        assert_eq!(def.focus_keys, vec![0x14, mouse_vk::MMB]);
        assert!(def.drag_left_keys.is_empty());
        assert!(def.drag_right_keys.is_empty());
        assert_eq!(detect_profile(&empty), Profile::Modern);

        let mut unique = std::collections::HashSet::new();
        for vk in def.aircraft.all_vks() {
            assert!(unique.insert(vk), "dup flight vk {vk:#x}");
            assert!(def.aircraft.claims_vk(vk));
        }

        let mut mod_map = HashMap::new();
        mod_map.insert("profile".to_owned(), "modern".to_owned());
        let (out, added) = backfill_classic_additions(&mod_map, Profile::Modern);
        assert_eq!(out, mod_map);
        assert!(added.is_empty());
    }

    #[test]
    fn classic_profile_aircraft_binds_have_unique_vks_and_complete_upgrade_metadata() {
        let cfg = compile_bindings(&layout_map(Profile::Classic));
        assert_eq!(cfg.aircraft.vks(PilotAction::ThrottleUp), &[0x6B]);
        assert_eq!(cfg.aircraft.vks(PilotAction::ThrottleDown), &[0x6D]);
        assert_eq!(cfg.aircraft.vks(PilotAction::YawLeft), &[b'Q', 0x67]);
        assert_eq!(cfg.aircraft.vks(PilotAction::YawRight), &[b'E', 0x69]);
        assert_eq!(cfg.aircraft.vks(PilotAction::PitchDown), &[b'W', 0x68]);
        assert_eq!(cfg.aircraft.vks(PilotAction::PitchUp), &[b'S', 0x65]);
        assert_eq!(cfg.aircraft.vks(PilotAction::RollLeft), &[b'A', 0x64]);
        assert_eq!(cfg.aircraft.vks(PilotAction::RollRight), &[b'D', 0x66]);
        assert_eq!(cfg.aircraft.vks(PilotAction::Fire), &[0x20, 0x60]);
        assert_eq!(cfg.aircraft.vks(PilotAction::Gear), b"G");
        assert_eq!(cfg.drag_left_keys, vec![mouse_vk::X1]);
        assert_eq!(cfg.drag_right_keys, vec![mouse_vk::X2]);
        assert!(cfg.duck_keys.is_empty());

        let mut seen = std::collections::HashSet::new();
        for vk in cfg.aircraft.all_vks() {
            assert!(seen.insert(vk), "dup classic flight vk {vk:#x}");
            assert!(cfg.aircraft.claims_vk(vk));
        }

        for k in CLASSIC_BACKFILL_KEYS {
            assert!(parse_spec_pairs(CLASSIC_LAYOUT_SPEC).any(|(lk, _)| lk == k));
            assert!(CONTROLS.iter().any(|m| m.key == k));
        }
    }

    #[test]
    fn legacy_classic_ini_backfills_new_keys_while_respecting_custom_edits() {
        let mut old = layout_map(Profile::Classic);
        for k in CLASSIC_BACKFILL_KEYS {
            old.remove(k);
        }
        old.insert("profile".to_owned(), "classic".to_owned());
        assert_eq!(detect_profile(&old), Profile::Classic);

        let (filled, added) = backfill_classic_additions(&old, Profile::Classic);
        assert_eq!(added.len(), CLASSIC_BACKFILL_KEYS.len());
        assert_eq!(
            filled.get("flight_pitch_down").map(String::as_str),
            Some("W, NUM8")
        );
        assert_eq!(
            filled.get("left_stick_drag").map(String::as_str),
            Some("MOUSE4")
        );

        old.remove("profile");
        assert_eq!(detect_profile(&old), Profile::Classic);

        old.insert("jump".to_owned(), "J".to_owned());
        assert_eq!(detect_profile(&old), Profile::Custom);
        let (custom_map, custom_added) = backfill_classic_additions(&old, Profile::Custom);
        assert!(custom_added.is_empty());
        assert!(compile_bindings(&custom_map).drag_left_keys.is_empty());

        let mut unbound = layout_map(Profile::Classic);
        unbound.insert("profile".to_owned(), "classic".to_owned());
        unbound.insert("flight_pitch_down".to_owned(), "none".to_owned());
        assert_eq!(detect_profile(&unbound), Profile::Custom);
    }

    #[test]
    fn profile_switch_cleans_aircraft_and_drag_keys_on_modern() {
        let mut raw =
            "sensitivity = 2.0\nflight_pitch_down = NUM8\nleft_stick_drag = MOUSE4\nprofile = classic\n"
                .to_owned();
        let mut map = parse_ini_entries(&raw);
        rewrite_profile_entries(&mut raw, &mut map, Profile::Modern);
        let modern = parse_ini_entries(&raw);
        assert!(!modern.contains_key("flight_pitch_down"));
        assert!(!modern.contains_key("left_stick_drag"));
        assert_eq!(modern.get("sensitivity").map(String::as_str), Some("2.0"));

        rewrite_profile_entries(&mut raw, &mut map, Profile::Classic);
        let classic = parse_ini_entries(&raw);
        assert_eq!(
            classic.get("flight_roll_right").map(String::as_str),
            Some("D, NUM6")
        );
        assert_eq!(detect_profile(&classic), Profile::Classic);
    }

    #[test]
    fn pilot_seat_controls_translate_wasd_numpad_and_preserve_triggers() {
        let cfg = compile_bindings(&layout_map(Profile::Classic));
        let matrix: [(&[u8], (u32, f32, f32, f32, f32)); 10] = [
            (&[b'W', 0x68], (0, 0.0, 0.0, 0.0, 1.0)),
            (&[b'S', 0x65], (0, 0.0, 0.0, 0.0, -1.0)),
            (&[b'A', 0x64], (0, 0.0, 0.0, -1.0, 0.0)),
            (&[b'D', 0x66], (0, 0.0, 0.0, 1.0, 0.0)),
            (&[b'Q', 0x67], (X, 0.0, 0.0, 0.0, 0.0)),
            (&[b'E', 0x69], (B, 0.0, 0.0, 0.0, 0.0)),
            (&[0x6B], (0, 0.0, 1.0, 0.0, 0.0)),
            (&[0x6D], (0, 1.0, 0.0, 0.0, 0.0)),
            (&[0x20, 0x60], (RIGHT_SHOULDER, 0.0, 0.0, 0.0, 0.0)),
            (b"G", (LEFT_STICK, 0.0, 0.0, 0.0, 0.0)),
        ];
        for (vks, expected) in matrix {
            for &vk in vks {
                assert_eq!(sample_pilot(&cfg, &[key(vk)], 0), expected, "vk={vk:#x}");
            }
        }

        let mut out = PilotOutput {
            buttons: 0,
            lt: 1.0,
            rt: 1.0,
            lx: 0.0,
            ly: 0.0,
        };
        apply_aircraft_pilot(&cfg, &[], MOUSE_BTN_L | MOUSE_BTN_R, &mut out);
        assert_eq!((out.lt, out.rt), (1.0, 1.0));

        let (_, _, _, dx, dy) = sample_pilot(&cfg, &[key(0x65), key(0x66)], 0);
        assert_eq!((dx, dy), (1.0, -1.0));
        assert_eq!(sample_pilot(&cfg, &[key(b'W'), key(0x68)], 0).4, 1.0);
    }

    #[test]
    fn pilot_claims_override_on_foot_buttons_and_support_compact_aliases() {
        let cfg = compile_bindings(&parse_ini_entries(
            "dpad_up = NUM8\nFlightPitchDown = Num8\nflightyawleft = Q\nFlightFire = Mouse4, Space\nflightgear = G\n",
        ));
        let (btns, _, rt, _, ly) = sample_pilot(&cfg, &[key(0x68)], 0);
        assert_eq!(btns & UP, 0);
        assert_eq!((rt, ly), (0.0, 1.0));
        assert_eq!(sample_pilot(&cfg, &[key(b'Q')], 0).0, X);
        assert_eq!(sample_pilot(&cfg, &[key(b'W')], 0).2, 1.0);
        assert_eq!(sample_pilot(&cfg, &[key(0x20)], 0).0, RIGHT_SHOULDER);
        assert_eq!(sample_pilot(&cfg, &[], MOUSE_BTN_X1).0, RIGHT_SHOULDER);
        assert_eq!(sample_pilot(&cfg, &[key(b'G')], 0).0, LEFT_STICK);

        assert_eq!(eval_btn(&cfg, &[key(0x68)], 0, false, false, false), UP);
        assert_eq!(
            eval_btn(&cfg, &[key(b'Q')], 0, false, false, false),
            RIGHT_SHOULDER
        );
        assert_eq!(
            (decode_vk("NumAdd"), format_vk(0x6D).as_str()),
            (Some(0x6B), "NumSubtract")
        );

        assert_eq!(cfg.aircraft.vks(PilotAction::PitchDown), [0x68]);
        assert_eq!(cfg.aircraft.vks(PilotAction::YawLeft), [b'Q']);
        assert_eq!(cfg.aircraft.vks(PilotAction::Fire), [mouse_vk::X1, 0x20]);
        assert_eq!(cfg.aircraft.vks(PilotAction::Gear), [b'G']);

        let spelled = compile_bindings(&parse_ini_entries(
            "dpad_up = NUM8\nflight_pitch_down = NUM8\nflight_yaw_left = Q\n",
        ));
        let (held, _, trig, _, stick_y) = sample_pilot(&spelled, &[key(0x68)], 0);
        assert_eq!(held & UP, 0);
        assert_eq!((trig, stick_y), (0.0, 1.0));
        assert_eq!(sample_pilot(&spelled, &[key(b'Q')], 0).0, X);
        assert_eq!(sample_pilot(&spelled, &[key(b'W')], 0).2, 1.0);
        assert_eq!(eval_btn(&spelled, &[key(0x68)], 0, false, false, false), UP);
        assert_eq!(
            eval_btn(&spelled, &[key(b'Q')], 0, false, false, false),
            RIGHT_SHOULDER
        );
    }

    #[test]
    fn stick_drag_controller_integrates_clamps_rim_clears_deadzone_and_recenters() {
        let range = 400.0;
        let half = AnalogDragPoint::default().step(200.0, 0.0, range, false);
        assert!((half.x - 0.5).abs() < 1e-6 && half.y == 0.0);
        assert_eq!(half.step(0.0, 0.0, range, false), half);

        assert!(AnalogDragPoint::default().step(0.0, -400.0, range, false).y > 0.99);
        assert!(AnalogDragPoint::default().step(0.0, -400.0, range, true).y < -0.99);

        let rim = AnalogDragPoint::default().step(4000.0, 0.0, range, false);
        assert!((rim.x - 1.0).abs() < 1e-6);
        let arc = rim.step(0.0, -400.0, range, false);
        assert!((arc.x.hypot(arc.y) - 1.0).abs() < 1e-5 && arc.y > 0.5);

        assert_eq!(AnalogDragPoint { x: 0.01, y: 0.0 }.as_stick(), (0.0, 0.0));
        let (ox, oy) = AnalogDragPoint { x: 0.1, y: 0.1 }.as_stick();
        assert!((ox - oy).abs() < 1e-6 && ox.hypot(oy) > DRAG_DEADZONE);
        let (fx, _) = AnalogDragPoint { x: 1.0, y: 0.0 }.as_stick();
        assert!((fx - 1.0).abs() < 1e-6);

        let mut pair = AnalogDragPair::default();
        let (l1, r1) = pair.tick(true, false, 400.0, 0.0, range, false);
        assert!(l1.is_some() && r1.is_none());
        let (hold, _) = pair.tick(true, false, 0.0, 0.0, range, false);
        let (hx, hy) = hold.expect("held");
        assert!((hx - 1.0).abs() < 1e-5 && hy == 0.0);

        let (rel, _) = pair.tick(false, false, 50.0, 0.0, range, false);
        assert_eq!(rel, None);
        assert_eq!(pair.left, None);
        let (fresh, _) = pair.tick(true, false, 0.0, 0.0, range, false);
        assert_eq!(fresh, Some((0.0, 0.0)));
    }

    #[test]
    fn letting_go_of_the_mouse_keeps_a_held_puzzle_drag_in_place() {
        let range = 400.0;
        {
            let mut guard = PUZZLE_DRAG.lock().unwrap_or_else(|e| e.into_inner());
            *guard = AnalogDragPair::default();
            assert!(
                guard
                    .tick(true, false, 200.0, 0.0, range, false)
                    .0
                    .is_some()
            );
        }
        flush_pending_motion();
        {
            let mut guard = PUZZLE_DRAG.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(guard.left, Some(AnalogDragPoint { x: 0.5, y: 0.0 }));
            let (sx, sy) = guard
                .tick(true, false, 0.0, 0.0, range, false)
                .0
                .expect("still held");
            assert!((sx - 0.62).abs() < 1e-6 && sy == 0.0);
            *guard = AnalogDragPair::default();
        }
    }

    #[test]
    fn side_mouse_buttons_claimed_by_drag_suppress_default_bumpers_and_prompts() {
        let classic = compile_bindings(&layout_map(Profile::Classic));
        assert_eq!(eval_btn(&classic, &[], MOUSE_BTN_X1, false, false, true), 0);
        assert_eq!(eval_btn(&classic, &[], MOUSE_BTN_X2, false, false, true), 0);
        let tbl = foot_prompts(&classic);
        assert!(!prompt_vks(&tbl, PadControl::LeftShoulder).contains(&mouse_vk::X1));
        assert!(!prompt_vks(&tbl, PadControl::RightShoulder).contains(&mouse_vk::X2));

        let modern = modern_binds();
        assert_eq!(
            eval_btn(&modern, &[], MOUSE_BTN_X1, false, false, true),
            LEFT_SHOULDER
        );
        assert_eq!(
            eval_btn(&modern, &[], MOUSE_BTN_X2, false, false, true),
            RIGHT_SHOULDER
        );
    }

    #[test]
    fn secondary_melee_binding_augments_x_without_removing_jump() {
        let both = compile_bindings(&parse_ini_entries("jump = SPACE\nmelee = Mouse4\n"));
        assert_eq!(eval_btn(&both, &[], MOUSE_BTN_X1, false, false, false), X);
        assert_eq!(eval_btn(&both, &[key(0x20)], 0, false, false, false), X);

        let extra = compile_bindings(&parse_ini_entries("melee = Mouse4\n"));
        assert_eq!(eval_btn(&extra, &[key(0x20)], 0, false, false, false), X);

        let only_m4 = compile_bindings(&parse_ini_entries("jump = none\nmelee = Mouse4\n"));
        assert_eq!(
            eval_btn(&only_m4, &[], MOUSE_BTN_X1, false, false, false),
            X
        );
        assert_eq!(eval_btn(&only_m4, &[key(0x20)], 0, false, false, false), 0);
    }

    #[test]
    #[cfg(windows)]
    fn pad_mode_cursor_hides_only_inside_foreground_client_rect() {
        assert!(should_hide_pad_cursor(
            win_msg::WM_SETCURSOR,
            win_msg::HTCLIENT as isize,
            true
        ));
        assert!(!should_hide_pad_cursor(
            win_msg::WM_SETCURSOR,
            win_msg::HTCAPTION as isize,
            true
        ));
        assert!(!should_hide_pad_cursor(
            win_msg::WM_SETCURSOR,
            win_msg::HTLEFT as isize,
            true
        ));
        assert!(!should_hide_pad_cursor(
            win_msg::WM_SETCURSOR,
            win_msg::HTCLIENT as isize,
            false
        ));
        assert!(!should_hide_pad_cursor(
            win_msg::WM_MOUSEMOVE,
            win_msg::HTCLIENT as isize,
            true
        ));
    }

    #[test]
    #[cfg(windows)]
    fn map_message_classifier_handles_full_and_wheel_only_modes() {
        assert_eq!(
            route_map_message(true, win_msg::WM_MOUSEWHEEL),
            MapMsgAction::ForwardKeepLock
        );
        assert_eq!(
            route_map_message(true, win_msg::WM_MOUSEMOVE),
            MapMsgAction::PassThrough
        );
        assert_eq!(
            route_map_message(true, win_msg::WM_LBUTTONDOWN),
            MapMsgAction::PassThrough
        );
        assert_eq!(
            route_map_message(false, win_msg::WM_MOUSEMOVE),
            MapMsgAction::UnlockAndForward
        );
        assert_eq!(
            route_map_message(false, win_msg::WM_INPUT),
            MapMsgAction::UnlockOnly
        );
    }

    #[test]
    fn focus_tracker_retargets_raw_input_and_guards_focus_loss() {
        let mut owner = WindowOwnership::default();
        assert!(owner.needs_registration(0x100, false));
        owner.raw_sink_hwnd = 0x100;
        assert!(!owner.needs_registration(0x100, true));
        assert!(!owner.needs_registration(0x200, false));
        assert!(owner.needs_registration(0x200, true));

        owner.captured_hwnd = 0x200;
        assert!(owner.matches_loss_owner(0x200));
        assert!(!owner.matches_loss_owner(0x100));

        owner.captured_hwnd = 0;
        assert!(owner.matches_loss_owner(0x100));
        assert!(!owner.matches_loss_owner(0x200));
    }

    #[test]
    fn pc_native_on_foot_defaults_and_f5_trainer_zero_conflict() {
        let def = modern_binds();
        let tap = |vk: u8| eval_btn(&def, &[key(vk)], 0, false, false, false);
        assert_eq!(tap(0xA0), A);
        assert_eq!(tap(0x20), X);
        assert_eq!(tap(0xA2), LEFT_STICK);
        assert_eq!(tap(b'Q'), RIGHT_SHOULDER);
        assert_eq!(tap(0x09), LEFT_SHOULDER);
        assert_eq!(tap(b'E'), RIGHT);
        assert_eq!(tap(b'F'), Y);
        assert_eq!(tap(b'R'), B);
        assert_eq!(tap(b'C'), RIGHT_STICK);
        assert_eq!(tap(0x1B), MENU);
        assert_eq!(tap(b'P'), MENU);
        assert_eq!(tap(0x14), LEFT_STICK | RIGHT_STICK);
        assert_eq!(
            eval_btn(&def, &[], MOUSE_BTN_M, false, false, false),
            LEFT_STICK | RIGHT_STICK
        );
        assert_eq!(tap(b'V'), 0);
        assert_eq!(FORCE_ON_FOOT_VK, 0x78);
        assert_ne!(FORCE_ON_FOOT_VK, 0x74);
    }

    #[test]
    fn rmb_unarmed_lock_on_maps_e_f_r_q_g_h_without_shift_or_space_and_preserves_armed_ads() {
        let def = modern_binds();
        let lock = |vk: u8| {
            evaluate_gameplay_buttons(
                &def,
                &[key(vk)],
                MOUSE_BTN_R,
                false,
                false,
                true,
                false,
                true,
                None,
            )
        };
        assert_eq!(lock(b'E'), X);
        assert_eq!(lock(b'F'), B);
        assert_eq!(lock(b'R'), Y);
        assert_eq!(lock(b'Q'), A);
        assert_eq!(lock(b'G'), RIGHT_SHOULDER);
        assert_eq!(lock(b'H'), RIGHT);

        let ads = |vk: u8| {
            evaluate_gameplay_buttons(
                &def,
                &[key(vk)],
                MOUSE_BTN_R,
                false,
                false,
                true,
                false,
                false,
                None,
            )
        };
        assert_eq!(ads(b'R'), B);
        assert_eq!(ads(b'Q'), RIGHT_SHOULDER);
        assert_eq!(ads(b'F'), Y);
        assert_eq!(ads(0x20), X);
        assert_eq!(ads(0x10), A);
    }

    #[test]
    fn tab_radial_wheel_overrides_kill_shift_and_visible_cursor_drives_right_stick() {
        let def = modern_binds();
        let wheel_step = |keys: &[KeyState], mb: u32, scroll: i64, vec: Option<(f32, f32)>| {
            let (mut b, mut lt, mut rt, mut rx, mut ry) = (0u32, 1.0, 1.0, 0.0, 0.0);
            apply_radial_wheel_controls(
                &def, keys, mb, scroll, vec, &mut b, &mut lt, &mut rt, &mut rx, &mut ry,
            );
            (b, lt, rt, rx, ry)
        };

        let (b, lt, rt, rx, ry) = wheel_step(&[key(0x09)], 0, 0, Some((0.8, 0.6)));
        assert_eq!(b, LEFT_SHOULDER);
        assert_eq!((lt, rt), (0.0, 0.0));
        assert!((rx - 0.8).abs() < 1e-6 && (ry - 0.6).abs() < 1e-6);

        assert_eq!(
            wheel_step(&[key(0x09), key(b'R')], 0, 0, None).0,
            LEFT_SHOULDER | RIGHT_SHOULDER
        );
        assert_eq!(
            wheel_step(&[key(0x09), key(b'Q')], 0, 0, None).0,
            LEFT_SHOULDER | LEFT
        );
        assert_eq!(
            wheel_step(&[key(0x09)], 0, 120, None).0,
            LEFT_SHOULDER | LEFT
        );
        assert_eq!(
            wheel_step(&[key(0x09), key(b'E')], 0, 0, None).0,
            LEFT_SHOULDER | RIGHT
        );
        assert_eq!(
            wheel_step(&[key(0x09)], 0, -120, None).0,
            LEFT_SHOULDER | RIGHT
        );

        let (lb, _, lrt, _, _) = wheel_step(&[key(0x09)], MOUSE_BTN_L, 0, None);
        assert_eq!(lb, LEFT_SHOULDER | A);
        assert_eq!(lrt, 0.0);
        assert_eq!(
            wheel_step(&[key(0x09), key(b'F')], 0, 0, None).0,
            LEFT_SHOULDER | A
        );
        assert_eq!(
            wheel_step(&[key(0x09), key(0x20)], 0, 0, None).0,
            LEFT_SHOULDER | A
        );
        assert_eq!(
            wheel_step(&[key(0x09), key(0x10)], 0, 0, None).0,
            LEFT_SHOULDER
        );
        assert_eq!(
            wheel_step(&[key(0x09), key(b'X')], 0, 0, None).0,
            LEFT_SHOULDER | X
        );
        assert_eq!(
            wheel_step(&[key(0x09), key(b'G')], 0, 0, None).0,
            LEFT_SHOULDER | Y
        );

        assert_eq!(radial_cursor_to_stick(1280, 720, 2560, 1440), (0.0, 0.0));
        assert_eq!(radial_cursor_to_stick(1290, 725, 2560, 1440), (0.0, 0.0));
        assert_eq!(radial_cursor_to_stick(0, 0, 0, 0), (0.0, 0.0));
        let (ux, uy) = radial_cursor_to_stick(1280, 400, 2560, 1440);
        assert!(ux.abs() < 1e-5 && (uy - 1.0).abs() < 1e-5);
        let (dx, dy) = radial_cursor_to_stick(1280, 1100, 2560, 1440);
        assert!(dx.abs() < 1e-5 && (dy + 1.0).abs() < 1e-5);
        let (rx, ry) = radial_cursor_to_stick(1700, 720, 2560, 1440);
        assert!((rx - 1.0).abs() < 1e-5 && ry.abs() < 1e-5);
        let (lx, ly) = radial_cursor_to_stick(800, 720, 2560, 1440);
        assert!((lx + 1.0).abs() < 1e-5 && ly.abs() < 1e-5);
        let (mx, my) = radial_cursor_to_stick(1330, 720, 2560, 1440);
        assert!((0.35..0.7).contains(&mx) && my.abs() < 1e-5);
    }

    #[test]
    fn pc_native_vehicle_and_pilot_aircraft_defaults_match_gta_v_pc() {
        let def = modern_binds();
        let drv = |vk: u8| eval_btn(&def, &[key(vk)], 0, true, false, true);
        assert_eq!(drv(0x20), A);
        assert_eq!(drv(b'F'), Y);
        assert_eq!(drv(b'E'), LEFT_STICK);
        assert_eq!(drv(b'H'), RIGHT);
        assert_eq!(drv(b'Q'), LEFT);
        assert_eq!(drv(b'X'), A);
        assert_eq!(drv(0x09), X);
        assert_eq!(drv(b'C'), RIGHT_STICK);
        assert_eq!(drv(b'R'), B);
        assert_eq!(drv(b'V'), B);

        let (mut b, mut lt, mut rt, mut ly) = (0u32, 0.0, 0.0, 0.0);
        apply_vehicle_driving(
            &def,
            &[key(b'X')],
            0,
            false,
            false,
            &mut b,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(rt, 0.0);
        apply_vehicle_driving(
            &def,
            &[key(b'W')],
            0,
            false,
            false,
            &mut b,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(rt, 1.0);
        apply_vehicle_driving(
            &def,
            &[key(b'S')],
            0,
            false,
            false,
            &mut b,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(lt, 1.0);

        assert_eq!(sample_pilot(&def, &[key(b'W')], 0), (0, 0.0, 1.0, 0.0, 0.0));
        assert_eq!(sample_pilot(&def, &[key(b'S')], 0), (0, 1.0, 0.0, 0.0, 0.0));
        assert_eq!(sample_pilot(&def, &[key(b'A')], 0), (X, 0.0, 0.0, 0.0, 0.0));
        assert_eq!(sample_pilot(&def, &[key(b'D')], 0), (B, 0.0, 0.0, 0.0, 0.0));
        assert_eq!(sample_pilot(&def, &[key(0x68)], 0), (0, 0.0, 0.0, 0.0, 1.0));
        assert_eq!(sample_pilot(&def, &[key(0x26)], 0), (0, 0.0, 0.0, 0.0, 1.0));
        assert_eq!(
            sample_pilot(&def, &[key(0x65)], 0),
            (0, 0.0, 0.0, 0.0, -1.0)
        );
        assert_eq!(
            sample_pilot(&def, &[key(0x28)], 0),
            (0, 0.0, 0.0, 0.0, -1.0)
        );
        assert_eq!(
            sample_pilot(&def, &[key(0x64)], 0),
            (0, 0.0, 0.0, -1.0, 0.0)
        );
        assert_eq!(
            sample_pilot(&def, &[key(0x25)], 0),
            (0, 0.0, 0.0, -1.0, 0.0)
        );
        assert_eq!(sample_pilot(&def, &[key(0x66)], 0), (0, 0.0, 0.0, 1.0, 0.0));
        assert_eq!(sample_pilot(&def, &[key(0x27)], 0), (0, 0.0, 0.0, 1.0, 0.0));
        assert_eq!(
            sample_pilot(&def, &[key(b'G')], 0),
            (LEFT_STICK, 0.0, 0.0, 0.0, 0.0)
        );
        assert_eq!(
            sample_pilot(&def, &[key(0x20)], 0),
            (RIGHT_SHOULDER, 0.0, 0.0, 0.0, 0.0)
        );
        assert_eq!(
            sample_pilot(&def, &[], MOUSE_BTN_L),
            (RIGHT_SHOULDER, 0.0, 0.0, 0.0, 0.0)
        );
    }

    #[test]
    fn native_pc_menu_navigation_kills_shift_confirm_and_r_back_with_esc_debounce() {
        let def = modern_binds();
        assert_eq!(
            evaluate_menu_controls(&def, &[key(0x0D)], 0, false, false),
            (A, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(0x20)], 0, false, false),
            (A, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(0x1B)], 0, false, false),
            (B, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(0x1B)], 0, false, true),
            (0, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(0x08)], 0, false, false),
            (B, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[], MOUSE_BTN_R, false, false),
            (B, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(b'Q')], 0, false, false),
            (LEFT_SHOULDER, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(b'E')], 0, false, false),
            (RIGHT_SHOULDER, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(b'F')], 0, false, false),
            (X, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(b'R')], 0, false, false),
            (Y, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(0x09)], 0, false, false),
            (VIEW, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(0x10)], 0, false, false),
            (0, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(b'W')], 0, false, false),
            (UP, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(b'S')], 0, false, false),
            (DOWN, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(b'A')], 0, false, false),
            (LEFT, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(b'D')], 0, false, false),
            (RIGHT, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(0x26)], 0, false, false),
            (UP, 0.0, 0.0)
        );

        assert_eq!(
            evaluate_menu_controls(&def, &[key(b'W')], 0, true, false),
            (0, 0.0, 1.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(b'D')], 0, true, false),
            (0, 1.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[], MOUSE_BTN_R, true, false),
            (0, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(0x11)], 0, true, false),
            (LEFT_STICK, 0.0, 0.0)
        );
        assert_eq!(
            evaluate_menu_controls(&def, &[key(b'C')], 0, true, false),
            (RIGHT_STICK, 0.0, 0.0)
        );

        let mut esc_guard = PauseEscGuard::default();
        assert!(!esc_guard.step(false, true));
        assert!(esc_guard.step(true, true));
        assert!(esc_guard.step(true, true));
        assert!(!esc_guard.step(true, false));
        assert!(!esc_guard.step(true, true));
    }

    #[test]
    fn controls_ini_v1_modern_migrates_cleanly_while_preserving_v2_and_custom() {
        let v1 = parse_ini_entries(
            "input_mode = auto\nprompts = auto\nkeyboard_driving = 0\nvehicle_auto_center = auto\nprofile = modern\n",
        );
        let prof = detect_profile(&v1);
        assert_eq!(prof, Profile::Modern);
        let ver = IniReader(&v1).schema_ver();
        assert_eq!(ver, 1);
        assert!(resolve_v2_default_toggle(
            &v1,
            "keyboard_driving",
            None,
            prof,
            ver,
            true
        ));
        assert!(resolve_v2_default_toggle(
            &v1,
            "lmb_melee",
            None,
            prof,
            ver,
            true
        ));

        let v2_off = parse_ini_entries(
            "config_version = 2\nprofile = modern\nkeyboard_driving = 0\nlmb_melee = 0\n",
        );
        let v2_ver = IniReader(&v2_off).schema_ver();
        assert_eq!(v2_ver, 2);
        assert!(!resolve_v2_default_toggle(
            &v2_off,
            "keyboard_driving",
            None,
            Profile::Modern,
            v2_ver,
            true
        ));
        assert!(!resolve_v2_default_toggle(
            &v2_off,
            "lmb_melee",
            None,
            Profile::Modern,
            v2_ver,
            true
        ));

        let custom = parse_ini_entries("sprint = Ctrl\nkeyboard_driving = 0\n");
        assert_eq!(detect_profile(&custom), Profile::Custom);
        assert!(!resolve_v2_default_toggle(
            &custom,
            "keyboard_driving",
            None,
            Profile::Custom,
            1,
            true
        ));

        let mut legacy_reset =
            parse_ini_entries("profile = modern\nfocus = CapsLock\nmenu = Esc\njump = Space\n");
        assert_eq!(detect_profile(&legacy_reset), Profile::Modern);
        let mut raw = "profile = modern\nfocus = CapsLock\nmenu = Esc\njump = Space\n".to_owned();
        migrate_v1_modern_in_memory(&mut legacy_reset, &mut raw);
        let upgraded = compile_bindings(&legacy_reset);
        assert_eq!(upgraded.focus_keys, vec![0x14, mouse_vk::MMB]);
        assert!(upgraded.digital_pairs.contains(&(b'P', MENU)));

        let generated = parse_ini_entries(&build_default_ini_document());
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
        assert_eq!(detect_profile(&generated), Profile::Modern);
    }

    #[test]
    fn six_prompt_contexts_match_active_bindings_across_profiles_and_driving_modes() {
        let modern = modern_binds();

        let on_foot = build_prompt_table(&modern, true, PromptContext::OnFoot);
        assert_eq!(prompt_vks(&on_foot, PadControl::LeftShoulder)[0], 0x09);
        assert_eq!(prompt_vks(&on_foot, PadControl::RightShoulder)[0], b'Q');
        assert_eq!(prompt_vks(&on_foot, PadControl::A)[0], 0x10);
        assert_eq!(prompt_vks(&on_foot, PadControl::X)[0], 0x20);
        assert_eq!(prompt_vks(&on_foot, PadControl::B)[0], b'R');
        assert_eq!(prompt_vks(&on_foot, PadControl::Y)[0], b'F');
        assert_eq!(prompt_vks(&on_foot, PadControl::View)[0], b'M');
        assert_eq!(prompt_vks(&on_foot, PadControl::LeftStick)[0], 0x11);
        assert_eq!(prompt_vks(&on_foot, PadControl::RightStick)[0], b'C');
        assert_eq!(prompt_vks(&on_foot, PadControl::Right)[0], b'E');
        assert_eq!(
            prompt_vks(&on_foot, PadControl::RightTrigger)[0],
            mouse_vk::LMB
        );
        assert_eq!(
            prompt_vks(&on_foot, PadControl::LeftTrigger)[0],
            mouse_vk::RMB
        );

        let menu = build_prompt_table(&modern, true, PromptContext::Menu);
        assert_eq!(prompt_vks(&menu, PadControl::LeftShoulder)[0], b'Q');
        assert_eq!(prompt_vks(&menu, PadControl::RightShoulder)[0], b'E');
        assert_eq!(prompt_vks(&menu, PadControl::A)[0], 0x0D);
        assert_eq!(prompt_vks(&menu, PadControl::B)[0], 0x1B);
        assert_eq!(prompt_vks(&menu, PadControl::X)[0], b'F');
        assert_eq!(prompt_vks(&menu, PadControl::Y)[0], b'R');
        assert_eq!(prompt_vks(&menu, PadControl::View)[0], b'M');
        assert_eq!(prompt_vks(&menu, PadControl::LeftStick)[0], 0x11);
        assert_eq!(prompt_vks(&menu, PadControl::RightStick)[0], b'C');

        let wheel = build_prompt_table(&modern, true, PromptContext::Wheel);
        assert_eq!(prompt_vks(&wheel, PadControl::LeftShoulder)[0], 0x09);
        assert_eq!(prompt_vks(&wheel, PadControl::RightShoulder)[0], b'R');
        assert_eq!(prompt_vks(&wheel, PadControl::Left)[0], b'Q');
        assert_eq!(prompt_vks(&wheel, PadControl::Right)[0], b'E');
        assert_eq!(prompt_vks(&wheel, PadControl::A)[0], mouse_vk::LMB);
        assert_eq!(prompt_vks(&wheel, PadControl::X)[0], b'X');
        assert_eq!(prompt_vks(&wheel, PadControl::Y)[0], b'G');

        let lock_on = build_prompt_table(&modern, true, PromptContext::LockOn);
        assert_eq!(prompt_vks(&lock_on, PadControl::X)[0], b'E');
        assert_eq!(prompt_vks(&lock_on, PadControl::B)[0], b'F');
        assert_eq!(prompt_vks(&lock_on, PadControl::Y)[0], b'R');
        assert_eq!(prompt_vks(&lock_on, PadControl::A)[0], b'Q');
        assert_eq!(prompt_vks(&lock_on, PadControl::RightShoulder)[0], b'G');
        assert_eq!(prompt_vks(&lock_on, PadControl::Right)[0], b'H');

        let veh = build_prompt_table(&modern, true, PromptContext::Vehicle);
        assert_eq!(prompt_vks(&veh, PadControl::RightTrigger)[0], b'W');
        assert_eq!(prompt_vks(&veh, PadControl::LeftTrigger)[0], b'S');
        assert_eq!(prompt_vks(&veh, PadControl::A)[0], 0x20);
        assert_eq!(prompt_vks(&veh, PadControl::Y)[0], b'F');
        assert_eq!(prompt_vks(&veh, PadControl::LeftStick)[0], b'E');
        assert_eq!(prompt_vks(&veh, PadControl::Right)[0], b'H');
        assert_eq!(prompt_vks(&veh, PadControl::Left)[0], b'Q');
        assert_eq!(
            prompt_vks(&veh, PadControl::RightShoulder)[0],
            mouse_vk::LMB
        );
        assert_eq!(prompt_vks(&veh, PadControl::X)[0], 0x09);
        assert_eq!(prompt_vks(&veh, PadControl::B)[0], b'V');
        assert_eq!(prompt_vks(&veh, PadControl::RightStick)[0], b'C');

        let veh_off = build_prompt_table(&modern, false, PromptContext::Vehicle);
        assert_eq!(
            prompt_vks(&veh_off, PadControl::RightTrigger)[0],
            mouse_vk::LMB
        );
        assert_eq!(
            prompt_vks(&veh_off, PadControl::LeftTrigger)[0],
            mouse_vk::RMB
        );
        assert_eq!(prompt_vks(&veh_off, PadControl::A)[0], 0x10);

        let air = build_prompt_table(&modern, true, PromptContext::Aircraft);
        assert_eq!(prompt_vks(&air, PadControl::RightTrigger)[0], b'W');
        assert_eq!(prompt_vks(&air, PadControl::LeftTrigger)[0], b'S');
        assert_eq!(prompt_vks(&air, PadControl::X)[0], b'A');
        assert_eq!(prompt_vks(&air, PadControl::B)[0], b'D');
        assert_eq!(prompt_vks(&air, PadControl::LeftStick)[0], b'G');
        assert_eq!(
            prompt_vks(&air, PadControl::RightShoulder)[0],
            mouse_vk::LMB
        );

        let classic = compile_bindings(&layout_map(Profile::Classic));
        assert_eq!(
            prompt_vks(
                &build_prompt_table(&classic, false, PromptContext::OnFoot),
                PadControl::A
            )[0],
            0x20
        );
        assert_eq!(
            prompt_vks(
                &build_prompt_table(&classic, true, PromptContext::Vehicle),
                PadControl::LeftStick
            )[0],
            b'G'
        );

        let custom = compile_bindings(&parse_ini_entries("weapon_wheel = V\n"));
        let custom_wheel = build_prompt_table(&custom, true, PromptContext::Wheel);
        assert_eq!(prompt_vks(&custom_wheel, PadControl::LeftShoulder)[0], b'V');
        assert_eq!(
            prompt_vks(&custom_wheel, PadControl::RightShoulder)[0],
            b'R'
        );

        assert_eq!(
            choose_prompt_context(true, true, true, true, true),
            PromptContext::Menu
        );
        assert_eq!(
            choose_prompt_context(false, true, true, true, true),
            PromptContext::Wheel
        );
        assert_eq!(
            choose_prompt_context(false, false, true, true, true),
            PromptContext::Aircraft
        );
        assert_eq!(
            choose_prompt_context(false, false, false, true, true),
            PromptContext::Vehicle
        );
        assert_eq!(
            choose_prompt_context(false, false, false, false, true),
            PromptContext::LockOn
        );
        assert_eq!(
            choose_prompt_context(false, false, false, false, false),
            PromptContext::OnFoot
        );

        for (binds, kbd_drv) in [(&modern, true), (&classic, false), (&classic, true)] {
            for ctx in PromptContext::ALL {
                let tbl = build_prompt_table(binds, kbd_drv, ctx);
                for &ctrl in PadControl::ALL {
                    assert!(
                        !prompt_vks(&tbl, ctrl).is_empty(),
                        "{ctx:?} missing key for {ctrl:?}"
                    );
                }
            }
        }
    }
}
