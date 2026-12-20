//! Logical gamepad controls, default keyboard fallback virtual keys, and
//! physical-scan-code layout remapping shared between input translation and
//! on-screen prompt rendering.

// Win32 control and navigation virtual-key codes.

/// Win32 virtual-key code for Backspace (`0x08`).
pub const VK_BACK: u8 = 8;
/// Win32 virtual-key code for Tab (`0x09`).
pub const VK_TAB: u8 = 9;
/// Win32 virtual-key code for Enter / Return (`0x0D`).
pub const VK_RETURN: u8 = 0x0d;
/// Win32 virtual-key code for Escape (`0x1B`).
pub const VK_ESCAPE: u8 = 0x1b;

// Win32 directional arrow virtual-key codes.

/// Win32 virtual-key code for Left Arrow (`0x25`).
pub const VK_LEFT: u8 = 37;
/// Win32 virtual-key code for Up Arrow (`0x26`).
pub const VK_UP: u8 = 38;
/// Win32 virtual-key code for Right Arrow (`0x27`).
pub const VK_RIGHT: u8 = 39;
/// Win32 virtual-key code for Down Arrow (`0x28`).
pub const VK_DOWN: u8 = 40;

// Synthetic virtual-key codes in the Win32 unassigned block (`0xE8..=0xEB`)
// used to represent mouse-axis movement directions in PC key-cap prompts.

/// Synthetic virtual key for upward mouse movement (`0xE8`).
pub const VK_MOUSE_UP: u8 = 0xe8;
/// Synthetic virtual key for downward mouse movement (`0xE9`).
pub const VK_MOUSE_DOWN: u8 = 0xe9;
/// Synthetic virtual key for leftward mouse movement (`0xEA`).
pub const VK_MOUSE_LEFT: u8 = 0xea;
/// Synthetic virtual key for rightward mouse movement (`0xEB`).
pub const VK_MOUSE_RIGHT: u8 = 0xeb;

/// Canonical logical controls on an Xbox-layout gamepad, including digital
/// buttons, shoulder triggers, and four-way stick axes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PadControl {
    Menu = 0,
    View = 1,
    A = 2,
    B = 3,
    X = 4,
    Y = 5,
    Up = 6,
    Down = 7,
    Left = 8,
    Right = 9,
    LeftShoulder = 10,
    RightShoulder = 11,
    LeftStick = 12,
    RightStick = 13,
    LeftTrigger = 14,
    RightTrigger = 15,
    LeftStickUp = 16,
    LeftStickDown = 17,
    LeftStickLeft = 18,
    LeftStickRight = 19,
    RightStickUp = 20,
    RightStickDown = 21,
    RightStickLeft = 22,
    RightStickRight = 23,
}

impl PadControl {
    /// Complete ordered list of every [`PadControl`] variant.
    pub const ALL: &'static [Self] = &[
        Self::Menu,
        Self::View,
        Self::A,
        Self::B,
        Self::X,
        Self::Y,
        Self::Up,
        Self::Down,
        Self::Left,
        Self::Right,
        Self::LeftShoulder,
        Self::RightShoulder,
        Self::LeftStick,
        Self::RightStick,
        Self::LeftTrigger,
        Self::RightTrigger,
        Self::LeftStickUp,
        Self::LeftStickDown,
        Self::LeftStickLeft,
        Self::LeftStickRight,
        Self::RightStickUp,
        Self::RightStickDown,
        Self::RightStickLeft,
        Self::RightStickRight,
    ];
}

/// Default Win32 virtual-key code per [`PadControl`] discriminant when no
/// custom `controls.ini` binding overrides it.
const FALLBACK_VK_BY_INDEX: [u8; 24] = [
    VK_ESCAPE, // Menu
    VK_TAB,    // View
    VK_RETURN, // A
    VK_BACK,   // B
    b'X',      // X
    b'Y',      // Y
    VK_UP,     // Up
    VK_DOWN,   // Down
    VK_LEFT,   // Left
    VK_RIGHT,  // Right
    b'Q',      // LeftShoulder
    b'E',      // RightShoulder
    b'F',      // LeftStick
    b'H',      // RightStick
    b'Z',      // LeftTrigger
    b'C',      // RightTrigger
    b'W',      // LeftStickUp
    b'S',      // LeftStickDown
    b'A',      // LeftStickLeft
    b'D',      // LeftStickRight
    b'I',      // RightStickUp
    b'K',      // RightStickDown
    b'J',      // RightStickLeft
    b'L',      // RightStickRight
];

const _: () = assert!(PadControl::ALL.len() == FALLBACK_VK_BY_INDEX.len());

/// Returns the default keyboard virtual-key code assigned to `ctrl` in
/// fallback keyboard-pad mode.
#[must_use = "returns the Windows virtual key for this control"]
pub const fn fallback_key(ctrl: PadControl) -> u8 {
    FALLBACK_VK_BY_INDEX[ctrl as usize]
}

const fn scan_entry(scancode: u32, us_ascii: u8) -> (u32, u8) {
    (scancode, us_ascii)
}

/// Physical PS/2 Set-1 scan codes paired with their US-QWERTY ASCII uppercase
/// virtual keys for every letter polled positionally (so movement and action
/// clusters remain ergonomic on AZERTY/QWERTZ keyboards).
pub const LETTER_POSITIONS: [(u32, u8); 17] = [
    scan_entry(0x10, b'Q'),
    scan_entry(0x11, b'W'),
    scan_entry(0x12, b'E'),
    scan_entry(0x13, b'R'),
    scan_entry(0x15, b'Y'),
    scan_entry(0x17, b'I'),
    scan_entry(0x1e, b'A'),
    scan_entry(0x1f, b'S'),
    scan_entry(0x20, b'D'),
    scan_entry(0x21, b'F'),
    scan_entry(0x23, b'H'),
    scan_entry(0x24, b'J'),
    scan_entry(0x25, b'K'),
    scan_entry(0x26, b'L'),
    scan_entry(0x2c, b'Z'),
    scan_entry(0x2d, b'X'),
    scan_entry(0x2e, b'C'),
];

/// Looks up the US-QWERTY Set-1 scan code for a positionally polled letter VK.
#[must_use = "returns the US Set-1 scan code if mapped"]
pub fn letter_position(key_vk: u8) -> Option<u32> {
    for &(scancode, us_vk) in &LETTER_POSITIONS {
        if us_vk == key_vk {
            return Some(scancode);
        }
    }
    None
}

/// Translates a US-QWERTY positional letter VK into the ASCII uppercase letter
/// printed at that physical key under the active keyboard layout.
///
/// `translate_scan` maps a Set-1 scan code to a Win32 virtual key (e.g., via
/// `MapVirtualKeyExW`). Non-positional letters and scan codes that do not
/// produce `A..=Z` keep `us_vk` unchanged.
#[must_use = "returns the layout-mapped letter virtual key"]
pub fn letter_in_layout(us_vk: u8, translate_scan: impl Fn(u32) -> u32) -> u8 {
    let Some(scancode) = letter_position(us_vk) else {
        return us_vk;
    };
    let mapped = translate_scan(scancode);
    if (u32::from(b'A')..=u32::from(b'Z')).contains(&mapped) {
        mapped as u8
    } else {
        us_vk
    }
}

#[cfg(test)]
mod unit_tests {
    use std::collections::HashSet;

    use super::{LETTER_POSITIONS, PadControl, fallback_key, letter_in_layout, letter_position};

    const FR_AZERTY_PAIRS: &[(u32, u32)] = &[
        (0x10, b'A' as u32),
        (0x11, b'Z' as u32),
        (0x12, b'E' as u32),
        (0x1e, b'Q' as u32),
        (0x1f, b'S' as u32),
        (0x20, b'D' as u32),
        (0x2c, b'W' as u32),
        (0x32, 0xbc),
    ];

    fn fr_azerty_lookup(scancode: u32) -> u32 {
        FR_AZERTY_PAIRS
            .iter()
            .find_map(|&(sc, vk)| (sc == scancode).then_some(vk))
            .unwrap_or(0)
    }

    #[test]
    fn fallback_keys_are_distinct_across_all_controls() {
        assert_eq!(PadControl::ALL.len(), 24);
        let unique: HashSet<u8> = PadControl::ALL.iter().map(|&c| fallback_key(c)).collect();
        assert_eq!(unique.len(), PadControl::ALL.len());
    }

    #[test]
    fn positional_letters_translate_for_azerty_and_preserve_us_identity() {
        let remap_azerty = |vk| letter_in_layout(vk, fr_azerty_lookup);
        assert_eq!(b"WASDQZ".map(remap_azerty), *b"ZQSDAW");

        // Non-positional letter and missing layout entry both keep the original VK.
        assert_eq!(remap_azerty(b'M'), b'M');
        let empty_layout = |_: u32| 0u32;
        assert_eq!(letter_in_layout(b'E', empty_layout), b'E');

        // US layout maps every positional entry back to itself.
        let us_lookup = |sc: u32| -> u32 {
            LETTER_POSITIONS
                .iter()
                .find_map(|&(code, ch)| (code == sc).then_some(u32::from(ch)))
                .unwrap_or(0)
        };
        for &(sc, ch) in &LETTER_POSITIONS {
            assert_eq!(letter_position(ch), Some(sc));
            assert_eq!(letter_in_layout(ch, us_lookup), ch);
        }
        assert_eq!(letter_position(b'M'), None);
    }
}
