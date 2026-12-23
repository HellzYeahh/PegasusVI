//! Comment-preserving INI parser and serializer for PegasusVI `settings.ini`.
//!
//! Keeps raw source lines intact so F1 Settings Menu writes update individual
//! `key = value` assignments in place without discarding comments, blank lines,
//! or user section layout.

use std::fmt::Write as FmtWrite;

use pegasus_game::settings::{
    Page as TabPage, SETTINGS as ALL_SETTINGS, Setting as SettingSpec, When as ApplyWhen,
};

/// Parsed `key = value` record tagged with its 1-based line number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IniEntry<'a> {
    pub(super) line_no: usize,
    pub(super) name: &'a str,
    pub(super) val: &'a str,
}

/// Editable line-oriented INI buffer backing `settings.ini`.
#[derive(Clone, Debug, Default)]
pub(super) struct IniDoc {
    rows: Vec<String>,
}

/// Canonical `[section]` header name for a settings page.
pub(super) fn section_name(tab: TabPage) -> &'static str {
    match tab {
        TabPage::Display => "display",
        TabPage::Overlay => "overlay",
        TabPage::Graphics => "graphics",
        TabPage::Advanced => "advanced",
    }
}

/// Extracts `(key, value)` from a non-comment assignment line, stripping any
/// trailing `;` or `#` inline comment.
fn parse_key_value(raw: &str) -> Option<(&str, &str)> {
    let trimmed = raw.trim();
    let first = *trimmed.as_bytes().first()?;
    if matches!(first, b';' | b'#' | b'[') {
        return None;
    }
    let (lhs, rhs) = trimmed.split_once('=')?;
    let clean_val = rhs.split([';', '#']).next().unwrap_or_default().trim();
    Some((lhs.trim(), clean_val))
}

fn is_non_assignment_valid_line(raw: &str) -> bool {
    let trimmed = raw.trim();
    match trimmed.as_bytes().first().copied() {
        None | Some(b';' | b'#') => true,
        Some(b'[') => trimmed.ends_with(']'),
        _ => false,
    }
}

impl IniDoc {
    /// Parses `src` into editable raw lines while keeping all formatting untouched.
    pub(super) fn from_str(src: &str) -> Self {
        Self {
            rows: src.lines().map(String::from).collect(),
        }
    }

    /// Yields 1-based line indices that are malformed (not blank, comment,
    /// closed `[section]` header, or `key = value` assignment).
    pub(super) fn invalid_lines(&self) -> impl Iterator<Item = usize> + '_ {
        self.rows.iter().enumerate().filter_map(|(idx, line)| {
            let valid = is_non_assignment_valid_line(line) || parse_key_value(line).is_some();
            (!valid).then_some(idx + 1)
        })
    }

    /// Iterates every valid `key = value` entry in file order.
    pub(super) fn pairs(&self) -> impl Iterator<Item = IniEntry<'_>> {
        self.rows.iter().enumerate().filter_map(|(idx, line)| {
            let (name, val) = parse_key_value(line)?;
            Some(IniEntry {
                line_no: idx + 1,
                name,
                val,
            })
        })
    }

    /// Replaces the last existing assignment for `key` in place, or inserts a new
    /// line at the end of `tab`'s `[section]` (appending that section if missing).
    pub(super) fn upsert(&mut self, key: &str, value: &str, tab: TabPage) {
        let entry_line = format!("{key} = {value}");
        if let Some(pos) = self
            .rows
            .iter()
            .rposition(|row| parse_key_value(row).is_some_and(|(k, _)| k == key))
        {
            self.rows[pos] = entry_line;
            return;
        }

        let header = format!("[{}]", section_name(tab));
        if let Some(sec_start) = self.rows.iter().position(|row| row.trim() == header) {
            let sec_end = self.rows[sec_start + 1..]
                .iter()
                .position(|row| row.trim().starts_with('['))
                .map_or(self.rows.len(), |delta| sec_start + 1 + delta);
            let anchor = (sec_start + 1..sec_end)
                .rev()
                .find(|&row_idx| parse_key_value(&self.rows[row_idx]).is_some())
                .unwrap_or(sec_start);
            self.rows.insert(anchor + 1, entry_line);
        } else {
            self.rows.extend([String::new(), header, entry_line]);
        }
    }

    /// Serializes the document to LF-terminated INI text.
    pub(super) fn to_ini_string(&self) -> String {
        let mut out = self.rows.join("\n");
        out.push('\n');
        out
    }
}

/// Summarizes allowed values for comments and validation diagnostics.
pub(super) fn describe_choices(spec: &SettingSpec) -> String {
    let opts = spec.choices;
    let sequential_ints: Option<Vec<i64>> = opts
        .iter()
        .map(|opt| {
            opt.text
                .parse::<i64>()
                .ok()
                .filter(|&n| (n as f64) == opt.value)
        })
        .collect();

    if let Some(nums) = sequential_ints
        && nums.len() > 4
        && nums.windows(2).all(|w| w[1] == w[0] + 1)
    {
        return format!("default, {} to {}", opts[0].text, opts[opts.len() - 1].text);
    }

    let mut summary = String::from("default");
    for opt in opts {
        summary.push_str(", ");
        summary.push_str(opt.text);
    }
    summary
}

/// Formats English activation timing notes for generated `settings.ini` comments.
pub(super) fn format_timing_en(timing: ApplyWhen) -> String {
    match timing {
        ApplyWhen::Now => String::from("Takes effect immediately."),
        ApplyWhen::Reset => {
            String::from("Takes effect immediately after rebuilding renderer resources.")
        }
        ApplyWhen::Start(reason) => format!("Takes effect on next launch ({reason})."),
    }
}

/// Generates a fresh commented `settings.ini` with the catalog defaults.
pub(super) fn generate_default_ini() -> String {
    let mut out = String::from(
        "; PegasusVI settings file: graphics options for the title and PegasusVI layer controls.\n\
; \n\
; `default` leaves the title's own value (or PegasusVI's default for layer options).\n\
; The in-game Settings Menu (F1) edits the same options and writes changes here immediately\n\
; while preserving comments. Matching PEGASUS_* environment variables override this file.\n",
    );

    for tab in TabPage::ALL {
        out.push('\n');
        let heading = match tab {
            TabPage::Display => "; Display, resolution, upscaling, frame generation, and pacing.\n",
            TabPage::Overlay => {
                "; Performance HUD (F2), overlay transparency, and display language.\n"
            }
            TabPage::Graphics => "; Core visual quality settings (low, medium, high, ultra).\n",
            TabPage::Advanced => "; Fine-grained engine, ray-tracing, shadow, and LOD tunables.\n",
        };
        out.push_str(heading);
        let _ = writeln!(out, "[{}]", section_name(tab));

        for spec in ALL_SETTINGS.iter().filter(|item| item.page == tab) {
            let _ = writeln!(out, "\n; {}. {}", spec.label, spec.about);
            let allowed = describe_choices(spec);
            let timing = format_timing_en(spec.when);
            if let Some(env_var) = spec.env {
                let _ = writeln!(
                    out,
                    "; Values: {allowed}. {timing} {env_var} overrides this entry."
                );
            } else {
                let _ = writeln!(out, "; Values: {allowed}. {timing}");
            }
            let seed = if matches!(
                spec.target,
                pegasus_game::settings::Target::MenuTransparency
                    | pegasus_game::settings::Target::HudTransparency
            ) {
                "50"
            } else {
                "default"
            };
            let _ = writeln!(out, "{} = {seed}", spec.key);
        }
    }
    out
}

const START_REASON_KEYS: &[(&str, &str)] = &[
    (
        "the title makes its window and back buffers at this size once, at start",
        "setting.start_reason.resolution",
    ),
    (
        "the title sets its console memory pools and base rendering profile once, at start",
        "setting.start_reason.console_profile",
    ),
    (
        "no hook of the condition of the settings manager's update",
        "setting.start_reason.no_update_hook",
    ),
    (
        "no compatible upscaler or frame reset hook",
        "setting.start_reason.no_upscaler_or_reset",
    ),
    (
        "the title reads this setting once, at start",
        "setting.start_reason.boot_only",
    ),
    (
        "the title rebuilds these resources only on launch",
        "setting.start_reason.boot_resources",
    ),
];

/// Localized activation timing footer text for the F1 Settings Menu.
pub(super) fn when_localized(timing: ApplyWhen) -> String {
    let ApplyWhen::Start(reason) = timing else {
        let key = match timing {
            ApplyWhen::Now => "menu.effect.now",
            ApplyWhen::Reset => "menu.effect.reset",
            ApplyWhen::Start(_) => unreachable!(),
        };
        return String::from(pegasus_core::i18n::text(key));
    };
    let text = START_REASON_KEYS
        .iter()
        .find_map(|&(msg, key)| (msg == reason).then(|| pegasus_core::i18n::text(key)))
        .unwrap_or(reason);
    pegasus_core::i18n::format("menu.effect.start", &[&text])
}

// Unit tests covering comment-preserving INI parsing and in-place serialization.
#[cfg(test)]
mod ini_file_tests {
    use super::{IniDoc, TabPage};

    #[test]
    fn ini_preserves_comments_and_inserts_into_matching_section() {
        let seed = "; top note\n[display]\n; kept\nframe_rate = 60 ; inline\n\n[graphics]\nshadows = high\n";
        let mut doc = IniDoc::from_str(seed);
        assert_eq!(doc.invalid_lines().count(), 0);

        let pairs: Vec<_> = doc.pairs().map(|e| (e.name, e.val)).collect();
        assert_eq!(pairs, vec![("frame_rate", "60"), ("shadows", "high")]);

        doc.upsert("frame_rate", "120", TabPage::Display);
        doc.upsert("resolution", "1440p", TabPage::Display);
        doc.upsert("ray_tracing", "high", TabPage::Advanced);

        let serialized = doc.to_ini_string();
        assert!(serialized.contains("; top note"));
        assert!(serialized.contains("; kept"));
        assert!(serialized.contains("frame_rate = 120\nresolution = 1440p\n"));
        assert!(serialized.contains("[advanced]\nray_tracing = high\n"));
    }

    #[test]
    fn stray_lines_are_reported_by_one_based_line_number() {
        let doc = IniDoc::from_str("[display]\ngood = 1\nbroken_line\n# comment\n[unclosed\n");
        let bad: Vec<usize> = doc.invalid_lines().collect();
        assert_eq!(bad, vec![3, 5]);
    }

    #[test]
    fn default_ini_seeds_hud_transparency_under_menu_transparency() {
        let generated = super::generate_default_ini();
        let menu_pos = generated
            .find("menu_transparency = 50\n")
            .expect("menu_transparency seeded");
        let hud_pos = generated
            .find("hud_transparency = 50\n")
            .expect("hud_transparency seeded");
        let lang_pos = generated
            .find("language = default\n")
            .expect("language seeded");
        assert!(menu_pos < hud_pos && hud_pos < lang_pos);

        let mut doc = IniDoc::from_str("[overlay]\n; keep\nmenu_transparency = 30\n");
        doc.upsert("hud_transparency", "50", TabPage::Overlay);
        let serialized = doc.to_ini_string();
        assert!(serialized.contains("; keep\nmenu_transparency = 30\nhud_transparency = 50\n"));
    }
}
