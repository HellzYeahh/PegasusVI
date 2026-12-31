//! Runtime UI localization and display-width utilities for PegasusVI.
//!
//! Persisted configuration tokens and diagnostic protocol identifiers stay in English;
//! only user-facing overlay menus, HUD labels, and advisor messages are localized.

use std::fmt::{Display, Write as _};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Environment variable overriding the active UI language (`auto`/`system` or BCP-47 tag).
pub const LANGUAGE: &str = "PEGASUS_LANGUAGE";

struct LocaleTable {
    code: &'static str,
    label: &'static str,
    fallbacks: &'static [&'static str],
    entries: &'static [(&'static str, &'static str)],
}

impl LocaleTable {
    fn get(&self, key: &str) -> Option<&'static str> {
        let pos = self
            .entries
            .binary_search_by_key(&key, |entry| entry.0)
            .ok()?;
        Some(self.entries[pos].1)
    }

    fn matches_tag(&self, candidate: &str) -> bool {
        self.code.eq_ignore_ascii_case(candidate)
            || self
                .fallbacks
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(candidate))
    }
}

include!(concat!(env!("OUT_DIR"), "/locales.rs"));

static ACTIVE_LOCALE: AtomicUsize = AtomicUsize::new(DEFAULT_LOCALE_IDX);

fn normalize_tag(raw: &str) -> String {
    let base = raw.trim().split(['.', '@']).next().unwrap_or_default();
    let mut normalized = String::with_capacity(base.len());
    for ch in base.chars() {
        normalized.push(if ch == '_' { '-' } else { ch });
    }
    normalized
}

fn match_locale_index(raw: &str) -> Option<usize> {
    let cleaned = normalize_tag(raw);
    if cleaned.is_empty() {
        return None;
    }
    let mut probe = cleaned.as_str();
    loop {
        if let Some(pos) = LOCALE_TABLES.iter().position(|tbl| tbl.matches_tag(probe)) {
            return Some(pos);
        }
        match probe.rsplit_once('-') {
            Some((parent, _)) if !parent.is_empty() => probe = parent,
            _ => return None,
        }
    }
}

fn is_auto_token(tag: &str) -> bool {
    tag.eq_ignore_ascii_case("auto") || tag.eq_ignore_ascii_case("system")
}

fn clean_opt(raw: Option<&str>) -> Option<&str> {
    raw.map(str::trim).filter(|s| !s.is_empty())
}

fn pick_locale_index<S: AsRef<str>>(
    cli_override: Option<&str>,
    env_override: Option<&str>,
    os_prefs: impl IntoIterator<Item = S>,
) -> usize {
    let chosen = match clean_opt(cli_override).or_else(|| clean_opt(env_override)) {
        Some(requested) if !is_auto_token(requested) => match_locale_index(requested),
        _ => os_prefs
            .into_iter()
            .find_map(|pref| match_locale_index(pref.as_ref())),
    };
    chosen.unwrap_or(DEFAULT_LOCALE_IDX)
}

fn active_table() -> &'static LocaleTable {
    let slot = ACTIVE_LOCALE.load(Ordering::Acquire);
    LOCALE_TABLES
        .get(slot)
        .unwrap_or(&LOCALE_TABLES[DEFAULT_LOCALE_IDX])
}

/// Iterates over all bundled `(tag, native_display_name)` pairs.
pub fn languages() -> impl Iterator<Item = (&'static str, &'static str)> {
    LOCALE_TABLES.iter().map(|tbl| (tbl.code, tbl.label))
}

/// Resolves a user/OS language tag to its canonical bundled catalog tag.
pub fn language_tag(tag: &str) -> Option<&'static str> {
    match_locale_index(tag).map(|idx| LOCALE_TABLES[idx].code)
}

/// Resolves a user/OS language tag to its native human-readable name.
pub fn language_name(tag: &str) -> Option<&'static str> {
    match_locale_index(tag).map(|idx| LOCALE_TABLES[idx].label)
}

/// Initializes the process-wide locale using `explicit` -> `PEGASUS_LANGUAGE` -> OS UI languages.
pub fn initialize(explicit: Option<&str>) {
    let cli_val = clean_opt(explicit);
    let env_val = if cli_val.is_none() {
        crate::env::var(LANGUAGE).ok()
    } else {
        None
    };
    let os_iter = std::iter::once_with(detect_os_languages).flatten();
    let selected = pick_locale_index(cli_val, env_val.as_deref(), os_iter);
    ACTIVE_LOCALE.store(selected, Ordering::Release);
}

/// Updates the active UI language immediately (e.g. from the in-game settings overlay).
/// Passing `None`, `"auto"`, or `"system"` restores OS-language detection.
pub fn set_language(tag: Option<&str>) {
    let selected = match clean_opt(tag) {
        Some(code) if !is_auto_token(code) => {
            match_locale_index(code).unwrap_or(DEFAULT_LOCALE_IDX)
        }
        _ => detect_os_languages()
            .into_iter()
            .find_map(|pref| match_locale_index(&pref))
            .unwrap_or(DEFAULT_LOCALE_IDX),
    };
    ACTIVE_LOCALE.store(selected, Ordering::Release);
}

/// Returns the canonical BCP-47 tag of the currently active catalog.
pub fn language() -> &'static str {
    active_table().code
}

/// Looks up `key` in the active catalog, falling back to English when absent.
pub fn lookup(key: &str) -> Option<&'static str> {
    let tbl = active_table();
    tbl.get(key)
        .or_else(|| LOCALE_TABLES[DEFAULT_LOCALE_IDX].get(key))
}

/// Iterates over every canonical message key defined in the English source catalog.
pub fn keys() -> impl Iterator<Item = &'static str> {
    LOCALE_TABLES[DEFAULT_LOCALE_IDX]
        .entries
        .iter()
        .map(|entry| entry.0)
}

/// Returns the localized message for `key`, or `key` itself when undefined.
pub fn text(key: &str) -> &str {
    lookup(key).unwrap_or(key)
}

fn interpolate(pattern: &str, params: &[&dyn Display]) -> String {
    let mut rendered = String::with_capacity(pattern.len() + params.len() * 8);
    let mut remaining = pattern;
    while let Some(open_pos) = remaining.find('{') {
        rendered.push_str(&remaining[..open_pos]);
        let after_open = &remaining[open_pos + 1..];
        let replaced = after_open.find('}').and_then(|close_rel| {
            let token = &after_open[..close_rel];
            let arg_idx = token.parse::<usize>().ok()?;
            let arg = params.get(arg_idx)?;
            let _ = write!(rendered, "{arg}");
            Some(&after_open[close_rel + 1..])
        });
        if let Some(next_tail) = replaced {
            remaining = next_tail;
        } else {
            rendered.push('{');
            remaining = after_open;
        }
    }
    rendered.push_str(remaining);
    rendered
}

/// Formats a localized template by substituting positional `{0}`, `{1}`, ... arguments.
pub fn format(key: &str, args: &[&dyn Display]) -> String {
    interpolate(text(key), args)
}

const WIDE_SCALAR_SPANS: &[(u32, u32)] = &[
    (0x1100, 0x115F),
    (0x2E80, 0x303E),
    (0x3040, 0xA4CF),
    (0xAC00, 0xD7A3),
    (0xF900, 0xFAFF),
    (0xFE10, 0xFE6F),
    (0xFF00, 0xFF60),
    (0xFFE0, 0xFFE6),
    (0x20000, 0x2FFFD),
];

/// Returns the display column width of `c`: `2` for CJK / full-width codepoints, `1` otherwise.
pub fn char_width(c: char) -> usize {
    let scalar = c as u32;
    let is_wide = WIDE_SCALAR_SPANS
        .iter()
        .any(|&(lo, hi)| scalar >= lo && scalar <= hi);
    if is_wide { 2 } else { 1 }
}

/// Computes the summed display column width of `text`.
pub fn display_width(text: &str) -> usize {
    text.chars().fold(0usize, |acc, ch| acc + char_width(ch))
}

#[cfg(windows)]
fn detect_os_languages() -> Vec<String> {
    const MUI_FLAG_LANGUAGE_NAME: u32 = 0x8;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetUserPreferredUILanguages(
            dw_flags: u32,
            pul_num_languages: *mut u32,
            pwsz_languages_buffer: *mut u16,
            pcch_languages_buffer: *mut u32,
        ) -> i32;
    }

    let mut num_langs = 0u32;
    let mut buf_units = 0u32;
    // SAFETY: null output buffer requests the required UTF-16 unit count.
    let probe_ok = unsafe {
        GetUserPreferredUILanguages(
            MUI_FLAG_LANGUAGE_NAME,
            &mut num_langs,
            std::ptr::null_mut(),
            &mut buf_units,
        )
    };
    if probe_ok == 0 || buf_units == 0 {
        return Vec::new();
    }

    let mut wide_buf = vec![0u16; buf_units as usize];
    // SAFETY: `wide_buf` holds `buf_units` UTF-16 code units as queried above.
    let read_ok = unsafe {
        GetUserPreferredUILanguages(
            MUI_FLAG_LANGUAGE_NAME,
            &mut num_langs,
            wide_buf.as_mut_ptr(),
            &mut buf_units,
        )
    };
    if read_ok == 0 {
        return Vec::new();
    }

    let mut langs = Vec::with_capacity(num_langs as usize);
    for slice in wide_buf.split(|&u| u == 0) {
        if slice.is_empty() {
            break;
        }
        langs.push(String::from_utf16_lossy(slice));
    }
    langs
}

#[cfg(not(windows))]
fn detect_os_languages() -> Vec<String> {
    for env_key in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(val) = std::env::var(env_key) {
            if !val.trim().is_empty() {
                return vec![val];
            }
        }
    }
    Vec::new()
}

#[cfg(test)]
mod i18n_tests {
    use super::*;
    use std::collections::BTreeSet;

    fn extract_placeholders(template: &str) -> BTreeSet<&str> {
        let mut found = BTreeSet::new();
        let mut slice = template;
        while let Some(open) = slice.find('{') {
            let tail = &slice[open + 1..];
            let Some(close) = tail.find('}') else {
                break;
            };
            found.insert(&tail[..close]);
            slice = &tail[close + 1..];
        }
        found
    }

    #[test]
    fn bcp47_normalization_handles_regions_scripts_and_posix_suffixes() {
        let cases = [
            ("en", Some("en")),
            ("en-GB", Some("en")),
            ("en_US.UTF-8", Some("en")),
            ("de-CH", Some("de")),
            ("fr-BE", Some("fr")),
            ("pl_PL.UTF-8", Some("pl")),
            ("tr-TR", Some("tr")),
            ("ZH_cn.UTF-8@Hans", Some("zh-CN")),
            ("zh-Hant-TW", Some("zh-TW")),
            ("zh-MO", Some("zh-TW")),
            ("  zh-CN  ", Some("zh-CN")),
            ("", None),
            ("zz-ZZ", None),
        ];
        for (input, expected) in cases {
            assert_eq!(language_tag(input), expected, "tag input={input:?}");
        }
    }

    #[test]
    fn precedence_prefers_cli_then_env_and_auto_defers_to_os() {
        let code_at = |idx: usize| LOCALE_TABLES[idx].code;
        assert_eq!(
            code_at(pick_locale_index(Some("de"), Some("fr"), ["zh-CN"])),
            "de"
        );
        assert_eq!(
            code_at(pick_locale_index(Some("  "), Some("pl"), ["en"])),
            "pl"
        );
        assert_eq!(
            code_at(pick_locale_index(
                Some("auto"),
                Some("en"),
                ["zz_ZZ.UTF-8", "zh_TW.UTF-8"]
            )),
            "zh-TW"
        );
        assert_eq!(
            code_at(pick_locale_index(None, Some("SYSTEM"), ["fr-FR"])),
            "fr"
        );
        assert_eq!(
            code_at(pick_locale_index(Some("unknown"), Some("de"), ["tr-TR"])),
            "en"
        );
    }

    #[test]
    fn positional_interpolation_preserves_unmatched_braces() {
        assert_eq!(
            interpolate("{1} / {0} (repeat {0})", &[&"alpha", &42]),
            "42 / alpha (repeat alpha)"
        );
        assert_eq!(
            interpolate("oob {5}, named {foo}, open {", &[&"only"]),
            "oob {5}, named {foo}, open {"
        );
    }

    #[test]
    fn east_asian_width_accounts_for_fullwidth_and_latin() {
        assert_eq!(display_width("PegasusVI"), 9);
        assert_eq!(display_width("Deutsch / Français / Türkçe / Łódź"), 34);
        assert_eq!(display_width("显示 Display"), 12);
        assert_eq!(display_width("顯示設定"), 8);
    }

    #[test]
    fn bundled_catalogs_are_complete_sorted_unique_and_placeholder_aligned() {
        let en = &LOCALE_TABLES[DEFAULT_LOCALE_IDX];
        assert_eq!(LOCALE_TABLES.len(), 7, "must bundle exactly 7 locales");

        let mut registered_ids: Vec<&str> = Vec::new();
        for tbl in LOCALE_TABLES {
            for token in std::iter::once(tbl.code).chain(tbl.fallbacks.iter().copied()) {
                assert!(
                    !registered_ids
                        .iter()
                        .any(|seen| seen.eq_ignore_ascii_case(token)),
                    "colliding locale identifier {token:?}"
                );
                registered_ids.push(token);
            }
            for adj in tbl.entries.windows(2) {
                assert!(
                    adj[0].0 < adj[1].0,
                    "{}: keys out of order {:?} >= {:?}",
                    tbl.code,
                    adj[0].0,
                    adj[1].0
                );
            }
            assert_eq!(
                tbl.entries.len(),
                en.entries.len(),
                "{}: key count mismatch ({} vs English {})",
                tbl.code,
                tbl.entries.len(),
                en.entries.len()
            );
            for &(key, value) in tbl.entries {
                let en_val = en
                    .get(key)
                    .unwrap_or_else(|| panic!("{}: key {key:?} absent in English", tbl.code));
                assert_eq!(
                    extract_placeholders(value),
                    extract_placeholders(en_val),
                    "{}: placeholder mismatch for key {key:?}",
                    tbl.code
                );
            }
        }
    }

    #[test]
    fn solarius_gi_has_seven_locale_parity_and_opsec_clean_copy() {
        const FORBIDDEN_SUBSTRINGS: &[&str] = &[
            "0x",
            "34fb51b8",
            "a53a7977",
            "#4656",
            "#4781",
            "#4666",
            "#5046",
            "cs_screenprobes",
            "ic_shade",
        ];
        const FORBIDDEN_WORDS: &[&str] = &["rage", "tlas", "srv", "uav", "cbv"];
        let en = &LOCALE_TABLES[DEFAULT_LOCALE_IDX];
        assert_eq!(
            en.get("setting.solarius_gi.label"),
            Some("Solarius RT Overdrive"),
            "missing or outdated English setting.solarius_gi.label"
        );
        let en_about = en
            .get("setting.solarius_gi.about")
            .expect("missing English setting.solarius_gi.about");

        for tbl in LOCALE_TABLES {
            let label = tbl
                .get("setting.solarius_gi.label")
                .unwrap_or_else(|| panic!("{}: missing setting.solarius_gi.label", tbl.code));
            let about = tbl
                .get("setting.solarius_gi.about")
                .unwrap_or_else(|| panic!("{}: missing setting.solarius_gi.about", tbl.code));
            assert!(!label.trim().is_empty(), "{}: empty label", tbl.code);
            assert!(!about.trim().is_empty(), "{}: empty about", tbl.code);
            if tbl.code != "en" {
                assert_ne!(
                    about, en_about,
                    "{}: setting.solarius_gi.about must be translated, not English fallback",
                    tbl.code
                );
            }
            for text in [label, about] {
                let lower = text.to_ascii_lowercase();
                for token in FORBIDDEN_SUBSTRINGS {
                    assert!(
                        !lower.contains(token),
                        "{}: OpSec leak token {token:?} in {text:?}",
                        tbl.code
                    );
                }
                for word in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
                    assert!(
                        !FORBIDDEN_WORDS.contains(&word),
                        "{}: OpSec leak word {word:?} in {text:?}",
                        tbl.code
                    );
                    let is_hex_hash =
                        word.len() == 8 && word.chars().all(|c| c.is_ascii_hexdigit());
                    assert!(
                        !is_hex_hash,
                        "{}: possible hex hash {word:?} in {text:?}",
                        tbl.code
                    );
                }
            }
        }
    }

    #[test]
    fn hyperion_pieces_has_seven_locale_parity_and_translated_copy() {
        const KEYS: &[&str] = &[
            "hyperion.bake_mode.label",
            "hyperion.bake_mode.textures_only",
            "hyperion.bake_mode.textures_and_pieces",
            "hyperion.bake_mode.textures_only_hint",
            "hyperion.bake_mode.textures_and_pieces_hint",
            "hyperion.pieces.label",
            "hyperion.pieces.status_zero_bake",
            "hyperion.pieces.status_ready",
            "hyperion.pieces.status_corrupt",
            "hyperion.pieces.estimate",
            "hyperion.pieces.confirm_note",
        ];
        let en = &LOCALE_TABLES[DEFAULT_LOCALE_IDX];
        for &key in KEYS {
            let en_val = en.get(key).unwrap_or_else(|| panic!("en: missing {key:?}"));
            assert!(!en_val.trim().is_empty(), "en: empty {key:?}");
            for tbl in LOCALE_TABLES {
                let val = tbl
                    .get(key)
                    .unwrap_or_else(|| panic!("{}: missing {key:?}", tbl.code));
                assert!(!val.trim().is_empty(), "{}: empty {key:?}", tbl.code);
                if tbl.code != "en" {
                    assert_ne!(
                        val, en_val,
                        "{}: {key:?} must be translated, not English fallback",
                        tbl.code
                    );
                }
            }
        }
    }
}
