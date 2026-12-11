//! Exact values of the residency tiers, the texture classification over
//! every flag combination, and the switch.

use std::ffi::OsString;

use super::*;

#[test]
fn tiers_have_their_exact_values() {
    assert_eq!(value_of(Rank::Critical).0 as u32, 0xA001_0000);
    assert_eq!(value_of(Rank::Elevated).0 as u32, 0x9000_0000);
    assert_eq!(value_of(Rank::Low).0 as u32, 0x5000_0000);
}

#[test]
fn texture_flags_by_bit() {
    for flags in 0u32..64 {
        let want = match flags {
            f if f & 0b11 != 0 => Some(Rank::Critical),
            f if f & 0b100 != 0 => Some(Rank::Elevated),
            _ => None,
        };
        assert_eq!(for_texture_flags(flags), want, "flags {flags:#x}");
    }
    assert_eq!(for_texture_flags(u32::MAX), Some(Rank::Critical));
    assert_eq!(for_texture_flags(u32::MAX & !0b11), Some(Rank::Elevated));
    assert_eq!(for_texture_flags(u32::MAX & !0b111), None);
}

#[test]
fn switch_words() {
    for on in ["yes", "2", " ", "On", "offf", "nope", "0x0"] {
        assert!(flag_on(Some(std::ffi::OsStr::new(on))), "{on:?}");
    }
    for off in ["No", "Off", "False", " no", "0\n"] {
        assert!(!flag_on(Some(std::ffi::OsStr::new(off))), "{off:?}");
    }
    // Not text: on.
    assert!(flag_on(Some(
        &<OsString as std::os::windows::ffi::OsStringExt>::from_wide(&[0xD800])
    )));
    // The process's switch follows the same words.
    assert_eq!(
        enabled(),
        flag_on(std::env::var_os("PEGASUS_RESIDENCY_PRIORITY").as_deref())
    );
}
