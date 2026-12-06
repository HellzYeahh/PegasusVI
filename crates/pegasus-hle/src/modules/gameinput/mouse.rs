//! Full Mouse & Keyboard support for PegasusVI (`PEGASUS_CONTROLS=auto|mnk|pad`)
//! plus interactive mouse cursor & pointer routing for the `F1` Settings Menu.
//!
//! - Raw Input (`WM_INPUT`) mouse look mapped smoothly to the right analog stick
//! - Mouse buttons: LMB = Right Trigger (Shoot/Gas), RMB = Left Trigger (Aim/Brake),
//!   MMB = Right Stick Click, XButton1 = LB, XButton2 = RB
//! - Scroll wheel (`WM_MOUSEWHEEL`) for weapon/radio cycling (`PEGASUS_WHEEL_SCROLL_INVERT`)
//! - Natural PC GTA keybinds + customizable `controls.ini`
//! - Auto cursor capture on window click, auto release on focus loss, `F1` menu open, or `Alt+Tab`,
//!   and automatic capture restore when closing `F1` if previously captured.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::time::Instant;

use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK,
    UP, VIEW, X, Y, KeyState,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ControlsMode {
    Auto,
    Mnk,
    Pad,
}

pub fn controls_mode() -> ControlsMode {
    static MODE: OnceLock<ControlsMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let v = pegasus_core::env::var("PEGASUS_CONTROLS")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        match v.as_str() {
            "mnk" | "kbm" | "kb" | "mouse" | "keyboard" => ControlsMode::Mnk,
            "pad" | "controller" | "gamepad" => ControlsMode::Pad,
            _ => ControlsMode::Auto,
        }
    })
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
static REGISTERED: AtomicBool = AtomicBool::new(false);
const WM_PEGASUS_SYNC_CURSOR: u32 = 0x8050; // WM_APP + 0x50
static SENS_BITS: AtomicU32 = AtomicU32::new(0);
static INVERT_Y: AtomicBool = AtomicBool::new(false);
static WHEEL_INVERT: AtomicBool = AtomicBool::new(false);
static VEHICLE_AUTO_CENTER: AtomicBool = AtomicBool::new(true);

const MB_LEFT: u32 = 1 << 0;
const MB_RIGHT: u32 = 1 << 1;
const MB_MIDDLE: u32 = 1 << 2;
const MB_X1: u32 = 1 << 3;
const MB_X2: u32 = 1 << 4;

struct Bindings {
    // Map of virtual key code -> button bit
    buttons: Vec<(u8, u32)>,
    left_trigger_vk: u8,
    right_trigger_vk: u8,
    move_up: u8,
    move_down: u8,
    move_left: u8,
    move_right: u8,
}

fn parse_vk(name: &str) -> Option<u8> {
    let s = name.trim().to_ascii_uppercase();
    if s.len() == 1 {
        let b = s.as_bytes()[0];
        if b.is_ascii_alphanumeric() {
            return Some(b);
        }
    }
    if let Some(hex) = s.strip_prefix("0X") {
        if let Ok(v) = u8::from_str_radix(hex, 16) {
            return Some(v);
        }
    }
    match s.as_str() {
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
        _ => None,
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

fn key_held(keys: &[KeyState], vk: u8) -> bool {
    // `gameinput::host::keys()` intentionally omits generic VK_SHIFT/CONTROL/MENU
    // (0x10..=0x12) and reports left/right virtual keys (0xA0..=0xA5) instead.
    match vk {
        0x10 => keys.iter().any(|k| matches!(k.virtual_key, 0x10 | 0xA0 | 0xA1)),
        0x11 => keys.iter().any(|k| matches!(k.virtual_key, 0x11 | 0xA2 | 0xA3)),
        0x12 => keys.iter().any(|k| matches!(k.virtual_key, 0x12 | 0xA4 | 0xA5)),
        _ => keys.iter().any(|k| k.virtual_key == vk),
    }
}

fn load_config() -> &'static Bindings {
    static CONFIG: OnceLock<Bindings> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let mut sens = pegasus_core::env::var("PEGASUS_MOUSE_SENS")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.05)
            .unwrap_or(1.0);
        let mut invert_y = pegasus_core::env::var("PEGASUS_MOUSE_INVERT_Y")
            .is_ok_and(|v| v.trim() == "1");
        let mut wheel_inv = pegasus_core::env::var("PEGASUS_WHEEL_SCROLL_INVERT")
            .is_ok_and(|v| v.trim() == "1");
        let mut auto_center = pegasus_core::env::var("PEGASUS_VEHICLE_AUTO_CENTER")
            .map_or(true, |v| v.trim() != "0");

        let mut custom: HashMap<String, String> = HashMap::new();
        let mut candidates: Vec<std::path::PathBuf> = Vec::new();
        if let Ok(explicit) = pegasus_core::env::var("PEGASUS_CONTROLS_INI") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                candidates.push(std::path::PathBuf::from(trimmed));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(root) = exe.parent().and_then(|p| p.parent()) {
                candidates.push(root.join("controls.ini"));
                candidates.push(root.join("data").join("7952987A").join("controls.ini"));
            }
            if let Some(bin) = exe.parent() {
                candidates.push(bin.join("controls.ini"));
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join("controls.ini"));
        }
        for path in candidates {
            if let Ok(text) = std::fs::read_to_string(&path) {
                custom = parse_ini_text(&text);
                tracing::info!(
                    path = %path.display(),
                    entries = custom.len(),
                    "loaded custom controls.ini"
                );
                break;
            }
        }

        if let Some(v) = custom
            .get("sensitivity")
            .or_else(|| custom.get("mouse_sensitivity"))
            .and_then(|s| s.parse::<f32>().ok())
        {
            if v.is_finite() && v >= 0.01 {
                sens = v;
            }
        }
        if let Some(v) = custom.get("invert_y") {
            invert_y = v == "1" || v.eq_ignore_ascii_case("true");
        }
        if let Some(v) = custom.get("wheel_invert") {
            wheel_inv = v == "1" || v.eq_ignore_ascii_case("true");
        }
        if let Some(v) = custom.get("vehicle_auto_center") {
            auto_center = !(v == "0" || v.eq_ignore_ascii_case("false"));
        }

        SENS_BITS.store(sens.to_bits(), Ordering::Relaxed);
        INVERT_Y.store(invert_y, Ordering::Relaxed);
        WHEEL_INVERT.store(wheel_inv, Ordering::Relaxed);
        VEHICLE_AUTO_CENTER.store(auto_center, Ordering::Relaxed);

        let key_for = |names: &[&str], default: u8| -> Vec<u8> {
            for &name in names {
                if let Some(raw) = custom.get(name) {
                    let parsed: Vec<u8> = raw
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

        // Supports both descriptive key names (sprint, jump, enter_vehicle, ...)
        // and gamepad-style key names (A, X, Y, B, LB, RB, LS, RS, Menu, View, DpadUp, MoveUp, ...),
        // including comma-separated multi-key binds (e.g. `A = Shift, Enter`).
        let mut buttons: Vec<(u8, u32)> = Vec::new();
        let mut push_bind = |names: &[&str], default: u8, bit: u32| {
            for vk in key_for(names, default) {
                buttons.push((vk, bit));
            }
        };
        push_bind(&["menu", "start"], 0x1B, MENU);
        push_bind(&["pause"], b'P', MENU);
        push_bind(&["view", "back", "select"], b'V', VIEW);
        push_bind(&["map"], b'M', MENU);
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
        buttons.push((b'1', UP));
        buttons.push((b'2', DOWN));
        buttons.push((b'3', LEFT));
        buttons.push((b'4', RIGHT));

        let single_key = |names: &[&str], default: u8| -> u8 {
            key_for(names, default).into_iter().next().unwrap_or(default)
        };

        tracing::info!(
            sensitivity = sens,
            invert_y,
            wheel_invert = wheel_inv,
            binds = buttons.len(),
            "mouse & keyboard config ready"
        );

        Bindings {
            buttons,
            left_trigger_vk: single_key(&["lt", "aim_key"], b'Z'),
            right_trigger_vk: single_key(&["rt", "shoot_key"], b'X'),
            move_up: single_key(&["moveup", "move_up"], b'W'),
            move_down: single_key(&["movedown", "move_down"], b'S'),
            move_left: single_key(&["moveleft", "move_left"], b'A'),
            move_right: single_key(&["moveright", "move_right"], b'D'),
        }
    })
}

pub fn mouse_captured() -> bool {
    CAPTURED.load(Ordering::Relaxed)
}

#[cfg(windows)]
pub fn register_raw_mouse(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::UI::Input::{RAWINPUTDEVICE, RegisterRawInputDevices};
    if !mnk_enabled() || REGISTERED.swap(true, Ordering::Relaxed) {
        return;
    }
    let _ = load_config();
    let rid = RAWINPUTDEVICE {
        usUsagePage: 0x01, // HID_USAGE_PAGE_GENERIC
        usUsage: 0x02,     // HID_USAGE_GENERIC_MOUSE
        dwFlags: 0,
        hwndTarget: hwnd,
    };
    let ok = unsafe { RegisterRawInputDevices(&rid, 1, size_of::<RAWINPUTDEVICE>() as u32) };
    if ok == 0 {
        tracing::warn!("mouse: RegisterRawInputDevices failed");
    } else {
        tracing::info!("mouse: Raw Input registered for KB+M camera control");
    }
}

/// Pins the OS cursor to a 1x1 clip at the client centre while captured.
/// Full-client `ClipCursor` lets the pointer ride the edges and stalls relative
/// Raw Input deltas; centre-lock matches standard FPS relative-mouse behaviour.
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
    let prev = CAPTURED.swap(capture, Ordering::Relaxed);
    if prev == capture {
        return;
    }
    unsafe {
        if capture {
            clip_cursor_to_client_center(hwnd);
            while ShowCursor(0) >= 0 {}
            tracing::debug!("mouse: captured for camera look (centre-locked)");
        } else {
            ClipCursor(std::ptr::null());
            while ShowCursor(1) < 0 {}
            MOUSE_BUTTONS.store(0, Ordering::Relaxed);
            RAW_DX.store(0, Ordering::Relaxed);
            RAW_DY.store(0, Ordering::Relaxed);
            if let Ok(mut f) = LOOK_FILTER.lock() {
                f.vx = 0.0;
                f.vy = 0.0;
                f.last = None;
                f.last_motion = None;
            }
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
        WAS_CAPTURED_BEFORE_MENU.store(false, Ordering::Release);
        unsafe {
            ClipCursor(std::ptr::null());
            while ShowCursor(1) < 0 {}
        }
    }
}

/// Notifies the presentation window thread whenever the `F1` Settings Menu opens or closes
/// so the Windows mouse cursor is immediately unlocked/shown on open and cleanly restored on close.
pub fn notify_menu_state_changed(open: bool) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::HWND;
        use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, PostMessageW};
        if open {
            if CAPTURED.load(Ordering::Acquire) {
                WAS_CAPTURED_BEFORE_MENU.store(true, Ordering::Release);
            }
            // ClipCursor is process-wide; unlock immediately even from the poll thread.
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
    use windows_sys::Win32::UI::WindowsAndMessaging::{IDC_ARROW, IDC_HAND, LoadCursorW, SetCursor, ShowCursor};
    if CAPTURED.load(Ordering::Acquire) {
        WAS_CAPTURED_BEFORE_MENU.store(true, Ordering::Release);
        set_capture(hwnd, false);
    }
    unsafe {
        while ShowCursor(1) < 0 {}
        let cursor_id = if crate::settings::cursor_is_hand() { IDC_HAND } else { IDC_ARROW };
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
        } else if WAS_CAPTURED_BEFORE_MENU.swap(false, Ordering::AcqRel) && mnk_enabled() {
            set_capture(hwnd, true);
        }
        return true;
    }

    // Interactive F1 Settings Menu intercepts all mouse events (even in controller mode).
    if crate::settings::is_open() {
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
                if let Some((lx, ly)) = client_to_modal_logical(hwnd, low_x, high_y) {
                    crate::settings::on_mouse_move(lx, ly);
                }
                return true;
            }
            wm::WM_LBUTTONDOWN => {
                ensure_menu_cursor_visible(hwnd);
                if let Some((lx, ly)) = client_to_modal_logical(hwnd, low_x, high_y) {
                    crate::settings::on_mouse_down(lx, ly);
                }
                return true;
            }
            wm::WM_LBUTTONUP => {
                crate::settings::on_mouse_up();
                return true;
            }
            wm::WM_RBUTTONDOWN => {
                crate::settings::on_right_click();
                return true;
            }
            wm::WM_RBUTTONUP | wm::WM_MBUTTONDOWN | wm::WM_MBUTTONUP | wm::WM_XBUTTONDOWN | wm::WM_XBUTTONUP
            | wm::WM_INPUT => {
                return true;
            }
            wm::WM_MOUSEWHEEL => {
                // Win32 WM_MOUSEWHEEL delivers screen coordinates in lparam; convert to client space first.
                let mut pt = POINT { x: low_x, y: high_y };
                unsafe { ScreenToClient(hwnd, &mut pt) };
                let delta = ((wparam >> 16) as u16) as i16;
                let (lx, ly) = client_to_modal_logical(hwnd, pt.x, pt.y).unwrap_or((0, 0));
                crate::settings::on_mouse_wheel(lx, ly, delta);
                return true;
            }
            _ => {}
        }
    }

    if !mnk_enabled() {
        return false;
    }
    if !REGISTERED.load(Ordering::Relaxed) {
        register_raw_mouse(hwnd);
    }

    match message {
        wm::WM_SIZE | wm::WM_MOVE => {
            if CAPTURED.load(Ordering::Relaxed) {
                clip_cursor_to_client_center(hwnd);
            }
            false
        }
        wm::WM_KILLFOCUS => {
            set_capture(hwnd, false);
            false
        }
        wm::WM_ACTIVATE => {
            if (wparam & 0xFFFF) == 0 {
                set_capture(hwnd, false);
            } else if CAPTURED.load(Ordering::Relaxed) {
                clip_cursor_to_client_center(hwnd);
            }
            false
        }
        wm::WM_LBUTTONDOWN => {
            if !CAPTURED.load(Ordering::Relaxed)
                && (controls_mode() == ControlsMode::Mnk
                    || !super::HOST_PAD_USED.load(Ordering::Relaxed))
            {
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
            // F1 releases mouse capture cleanly when opening the Settings Menu.
            if wparam == usize::from(super::SETTINGS_HOTKEY_VK) && CAPTURED.load(Ordering::Acquire) {
                WAS_CAPTURED_BEFORE_MENU.store(true, Ordering::Release);
                set_capture(hwnd, false);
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
                        // Relative motion
                        RAW_DX.fetch_add(m.lLastX, Ordering::Relaxed);
                        RAW_DY.fetch_add(m.lLastY, Ordering::Relaxed);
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

/// Converts raw mouse counts into a responsive right-stick vector using Darner's
/// velocity-filtered radial deadzone-clear curve (`0.24 + 0.76 * len.min(1.0)`).
/// Clearing the game's ~0.24 right-stick deadzone radially preserves exact aim
/// direction while keeping slow and fast mouse sweeps responsive (Issues #11, #30).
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
        // Exponential smoothing (~20 ms tau, matching Darner's mnk.rs)
        let weight = 1.0 - (-dt / 0.020).exp();
        // Scale so `sensitivity = 1.0` maps ~800 counts/sec to full stick deflection
        // (responsive PC-like feel; scales linearly with `sensitivity` in controls.ini).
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
    // Darner radial deadzone clear (0.24 floor, linear to 1.0) preserving exact angle.
    let gain = (0.24 + 0.76 * length.min(1.0)) / length;
    ((vx * gain).clamp(-1.0, 1.0), (vy * gain).clamp(-1.0, 1.0))
}

/// Builds a `PadState` from PC Mouse & Keyboard when `PEGASUS_CONTROLS=mnk` or mouse is captured.
pub(super) fn mnk_pad(keys: &[KeyState]) -> PadState {
    let cfg = load_config();
    let on = |vk: u8| -> f32 {
        if key_held(keys, vk) {
            1.0
        } else {
            0.0
        }
    };

    let mut buttons = cfg
        .buttons
        .iter()
        .filter(|(vk, _)| on(*vk) != 0.0)
        .fold(0u32, |all, (_, bit)| all | bit);

    let mb = if CAPTURED.load(Ordering::Relaxed) {
        MOUSE_BUTTONS.load(Ordering::Relaxed)
    } else {
        0
    };
    if mb & MB_MIDDLE != 0 {
        buttons |= RIGHT_STICK;
    }
    if mb & MB_X1 != 0 {
        buttons |= LEFT_SHOULDER;
    }
    if mb & MB_X2 != 0 {
        buttons |= RIGHT_SHOULDER;
    }

    let wheel = WHEEL_ACCUM.swap(0, Ordering::Relaxed);
    if wheel > 0 {
        buttons |= LEFT;
    } else if wheel < 0 {
        buttons |= RIGHT;
    }

    let left_trigger = if mb & MB_RIGHT != 0 { 1.0 } else { on(cfg.left_trigger_vk) };
    let right_trigger = if mb & MB_LEFT != 0 { 1.0 } else { on(cfg.right_trigger_vk) };

    let dx = RAW_DX.swap(0, Ordering::Relaxed) as f32;
    let dy = RAW_DY.swap(0, Ordering::Relaxed) as f32;
    let sens = f32::from_bits(SENS_BITS.load(Ordering::Relaxed)).max(0.01);
    let (mut rx, mut ry) = smooth_mouse_stick(dx, dy, sens, INVERT_Y.load(Ordering::Relaxed));

    // If vehicle auto-center is disabled, keep tiny deadzone-breaking nudge only when moving
    if !VEHICLE_AUTO_CENTER.load(Ordering::Relaxed) && rx.abs() < 0.02 && ry.abs() < 0.02 {
        // Leave stick neutral
    }

    // Keyboard arrow-style fallback for right stick (I/J/K/L) if mouse isn't moving
    if rx == 0.0 {
        rx = on(b'L') - on(b'J');
    }
    if ry == 0.0 {
        ry = on(b'I') - on(b'K');
    }

    PadState {
        buttons,
        left_trigger,
        right_trigger,
        left_x: on(cfg.move_right) - on(cfg.move_left),
        left_y: on(cfg.move_up) - on(cfg.move_down),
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

    #[test]
    fn ini_parses_with_utf8_bom_comments_and_sections() {
        let raw = "\u{FEFF}sensitivity = 2.5 ; fast\r\n[Controls]\r\njump = E # remap jump\r\nsprint = LSHIFT\r\n";
        let map = parse_ini_text(raw);
        assert_eq!(map.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(map.get("jump").map(String::as_str), Some("E"));
        assert_eq!(map.get("sprint").map(String::as_str), Some("LSHIFT"));
    }

    #[test]
    fn modifier_vks_match_left_and_right_host_keys() {
        // Host reports VK_LSHIFT (0xA0), VK_RCONTROL (0xA3), VK_LMENU (0xA4)
        let keys = [ks(0xA0), ks(0xA3), ks(0xA4)];
        assert!(key_held(&keys, 0x10), "generic SHIFT must match VK_LSHIFT");
        assert!(key_held(&keys, 0xA0), "explicit LSHIFT must match VK_LSHIFT");
        assert!(!key_held(&keys, 0xA1), "explicit RSHIFT must not match VK_LSHIFT");
        assert!(key_held(&keys, 0x11), "generic CTRL must match VK_RCONTROL");
        assert!(key_held(&keys, 0x12), "generic ALT must match VK_LMENU");
    }

    #[test]
    fn parse_vk_supports_extended_keys() {
        assert_eq!(parse_vk("SHIFT"), Some(0x10));
        assert_eq!(parse_vk("LSHIFT"), Some(0xA0));
        assert_eq!(parse_vk("RCTRL"), Some(0xA3));
        assert_eq!(parse_vk("F5"), Some(0x74));
        assert_eq!(parse_vk("NUM0"), Some(0x60));
        assert_eq!(parse_vk("0x45"), Some(0x45));
    }
}
