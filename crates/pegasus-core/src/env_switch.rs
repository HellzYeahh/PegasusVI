//! Environment-driven boolean toggles and enumerated mode selectors.
//!
//! Boolean switches treat `1`, `on`, `true`, `yes` as enabled and `0`, `off`,
//! `false`, `no`, empty, or unset as disabled (ASCII case-insensitive, trimmed
//! of surrounding whitespace from shell `set VAR=0 && ...` quirks). Any other
//! unrecognized non-empty value activates the switch with a diagnostic warning.
//! Word selectors match case-insensitively against a caller-supplied allowlist.

use std::ffi;

/// Classification of a raw environment variable value parsed as a boolean switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SwitchState<'a> {
    Unprovided,
    TurnedOff,
    TurnedOn,
    Unrecognized(&'a ffi::OsStr),
}

fn classify_switch(raw: Option<&ffi::OsStr>) -> SwitchState<'_> {
    let raw_val = match raw {
        Some(inner) => inner,
        None => return SwitchState::Unprovided,
    };
    let text = raw_val.to_string_lossy();
    let trimmed = text.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("0")
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("no")
    {
        SwitchState::TurnedOff
    } else if trimmed.eq_ignore_ascii_case("1")
        || trimmed.eq_ignore_ascii_case("on")
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
    {
        SwitchState::TurnedOn
    } else {
        SwitchState::Unrecognized(raw_val)
    }
}

fn eval_switch(var_name: &str, raw: Option<&ffi::OsStr>) -> bool {
    match classify_switch(raw) {
        SwitchState::Unprovided | SwitchState::TurnedOff => false,
        SwitchState::TurnedOn => true,
        SwitchState::Unrecognized(bad) => {
            tracing::warn!(
                env = var_name,
                value = ?bad,
                "unrecognized boolean switch value; defaulting to enabled (expected 1 or 0)"
            );
            true
        }
    }
}

/// Evaluates environment variable `env_key` as a boolean switch.
///
/// Unset or off-words return `false`; on-words return `true`; unrecognized
/// non-empty values log a warning and return `true`.
pub fn on(env_key: &str) -> bool {
    let val = std::env::var_os(env_key);
    eval_switch(env_key, val.as_deref())
}

/// Evaluates environment variable `env_key` against an explicit slice of allowed ASCII words.
pub fn word<'a>(env_key: &str, allowed: &[&'a str]) -> Option<&'a str> {
    let val = std::env::var_os(env_key);
    word_in(env_key, val.as_deref(), allowed)
}

/// Matches a pre-fetched environment variable `value` against `allowed` words
/// (ASCII case-insensitive, trimmed). Logs a warning and returns `None` if
/// non-empty and not in `allowed`.
pub fn word_in<'a>(name: &str, value: Option<&ffi::OsStr>, allowed: &[&'a str]) -> Option<&'a str> {
    let os_val = value?;
    let utf8_lossy = os_val.to_string_lossy();
    let token = utf8_lossy.trim();
    if token.is_empty() {
        return None;
    }
    if let Some(&canonical) = allowed
        .iter()
        .find(|entry| entry.eq_ignore_ascii_case(token))
    {
        return Some(canonical);
    }
    let choices = allowed.join(", ");
    tracing::warn!(
        env = name,
        value = ?os_val,
        valid = %choices,
        "ignoring unrecognized mode option"
    );
    None
}

#[cfg(test)]
mod tests {
    use super::{SwitchState, classify_switch, eval_switch, word_in};
    use std::ffi as test_ffi;

    fn parse_str(s: &str) -> SwitchState<'_> {
        classify_switch(Some(test_ffi::OsStr::new(s)))
    }

    #[test]
    fn switch_classification_handles_on_off_and_unknown_tokens() {
        assert_eq!(classify_switch(None), SwitchState::Unprovided);

        // Padding as cmd leaves it (`set X=0 && ...` keeps the space), on
        // either side or both, and every case spelling.
        let off_spellings = [
            "", "   ", "0", " 0", "0 ", " 0 ", "0\r", "0\r\n", "off", " off ", "OFF", "false",
            "False", "no", "No", "NO",
        ];
        for disabled in off_spellings {
            assert_eq!(
                parse_str(disabled),
                SwitchState::TurnedOff,
                "input={disabled:?}"
            );
        }

        let on_spellings = [
            "1", " 1 ", " 1\t", "on", "ON", "true", "True", "TRUE", "yes", "YES",
        ];
        for enabled in on_spellings {
            assert_eq!(
                parse_str(enabled),
                SwitchState::TurnedOn,
                "input={enabled:?}"
            );
        }

        // Near misses: other digits, words that only start like a switch
        // word, and a quoted value.
        let near_misses = [
            "2", "00", "offline", "disabled", "enabled", "disable", "\"0\"", "nope",
        ];
        for invalid in near_misses {
            assert_eq!(
                parse_str(invalid),
                SwitchState::Unrecognized(test_ffi::OsStr::new(invalid)),
                "input={invalid:?}"
            );
        }
    }

    #[test]
    fn eval_switch_defaults_unknown_to_enabled() {
        assert!(!eval_switch("PEGASUS_UNIT", None));
        assert!(!eval_switch("PEGASUS_UNIT", Some(test_ffi::OsStr::new(""))));
        assert!(!eval_switch(
            "PEGASUS_UNIT",
            Some(test_ffi::OsStr::new("0"))
        ));
        assert!(eval_switch("PEGASUS_UNIT", Some(test_ffi::OsStr::new("1"))));
        assert!(eval_switch(
            "PEGASUS_UNIT",
            Some(test_ffi::OsStr::new("bogus"))
        ));
        let garbage = test_ffi::OsStr::new("garbage");
        assert!(eval_switch("PEGASUS_UNIT", Some(garbage)));
    }

    #[test]
    fn word_in_matches_case_insensitively_and_rejects_invalid_inputs() {
        const MODES: &[&str] = &["auto", "native", "off"];

        assert_eq!(word_in("PEGASUS_MODE", None, MODES), None);
        for blank in ["", " ", "\t\r\n"] {
            assert_eq!(
                word_in("PEGASUS_MODE", Some(test_ffi::OsStr::new(blank)), MODES),
                None
            );
        }

        for (raw, expected) in [
            ("auto", "auto"),
            ("AUTO", "auto"),
            (" Native ", "native"),
            ("off\r", "off"),
        ] {
            assert_eq!(
                word_in("PEGASUS_MODE", Some(test_ffi::OsStr::new(raw)), MODES),
                Some(expected)
            );
        }

        for bad in ["aut", "automatic", "auto native", "1", "0", "\"off\""] {
            assert_eq!(
                word_in("PEGASUS_MODE", Some(test_ffi::OsStr::new(bad)), MODES),
                None
            );
        }
        assert_eq!(
            word_in("PEGASUS_MODE", Some(test_ffi::OsStr::new("auto")), &[]),
            None
        );
    }

    /// A list whose words have near misses of their own (`fre`, `freely`)
    /// and share nothing with the switch vocabulary.
    const PRESETS: &[&str] = &["fast", "title", "free"];

    fn preset(raw: &str) -> Option<&'static str> {
        word_in("PEGASUS_PRESET", Some(test_ffi::OsStr::new(raw)), PRESETS)
    }

    #[test]
    fn word_in_resolves_every_listed_word_and_nothing_near_one() {
        assert_eq!(word_in("PEGASUS_PRESET", None, PRESETS), None);
        assert_eq!(preset(""), None);
        assert_eq!(preset(" "), None);
        assert_eq!(preset("\r\n"), None);

        // Each listed word with the spellings that must resolve to it.
        let spellings_of: [(&str, &[&str]); 3] = [
            ("fast", &["fast", "FAST"]),
            ("title", &["title", "Title"]),
            ("free", &["free", "FREE", " free ", "free\r"]),
        ];
        for (canonical, spellings) in spellings_of {
            for &raw in spellings {
                assert_eq!(preset(raw), Some(canonical), "raw={raw:?}");
            }
        }

        // A prefix, an extension, two words at once, quotes, switch words.
        for raw in ["fre", "freely", "fast title", "\"free\"", "1", "0"] {
            assert_eq!(preset(raw), None, "raw={raw:?}");
        }

        // An empty list accepts nothing, not even a word another list has.
        let listed_elsewhere = test_ffi::OsStr::new("fast");
        assert_eq!(word_in("PEGASUS_PRESET", Some(listed_elsewhere), &[]), None);
    }

    #[cfg(windows)]
    #[test]
    fn word_in_rejects_a_listed_word_broken_by_a_lone_surrogate() {
        use std::os::windows::ffi::OsStringExt as WinOsStringExt;
        // "fr", an unpaired high surrogate, then "ee".
        let broken_free = test_ffi::OsString::from_wide(&[0x66, 0x72, 0xD800, 0x65, 0x65]);
        assert_eq!(word_in("PEGASUS_PRESET", Some(&broken_free), PRESETS), None);
    }

    #[cfg(target_family = "unix")]
    #[test]
    fn word_in_rejects_a_listed_word_broken_by_invalid_utf8() {
        use std::os::unix::ffi::OsStrExt as UnixOsStrExt;
        // "fre", a byte that can never start UTF-8, then "e".
        let broken_free = test_ffi::OsStr::from_bytes(b"fre\xffe");
        assert_eq!(word_in("PEGASUS_PRESET", Some(broken_free), PRESETS), None);
    }

    #[cfg(windows)]
    #[test]
    fn word_in_rejects_unpaired_utf16_surrogates() {
        use std::os::windows::ffi::OsStringExt as WinOsStringExt;
        let malformed = test_ffi::OsString::from_wide(&[0x6F, 0xD800, 0x66, 0x66]);
        assert_eq!(word_in("PEGASUS_MODE", Some(&malformed), &["off"]), None);
    }
}
