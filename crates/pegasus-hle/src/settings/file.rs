//! Comment-preserving INI parser and serializer for PegasusVI `settings.ini`.
//!
//! Stores raw source lines so F1 Settings Menu updates replace individual
//! `key = value` assignments in place while preserving user comments, section
//! ordering, and blank lines.

use std::fmt::Write as FmtWrite;

use pegasus_game::settings::{
    Page as TabPage, SETTINGS as ALL_SETTINGS, Setting as SettingSpec, When as ApplyWhen,
};

/// Parsed `key = value` record with its 1-based line number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IniEntry<'a> {
    pub(super) line_no: usize,
    pub(super) name: &'a str,
    pub(super) val: &'a str,
}

/// Line-oriented INI document backing `settings.ini`.
#[derive(Clone, Debug, Default)]
pub(super) struct IniDoc {
    rows: Vec<String>,
}

/// Maps a settings page to its canonical `[section]` header name.
pub(super) fn section_name(tab: TabPage) -> &'static str {
    match tab {
        TabPage::Display => "display",
        TabPage::Overlay => "overlay",
        TabPage::Graphics => "graphics",
        TabPage::Advanced => "advanced",
    }
}

/// Parses a single INI line into `(key, value)` if it is an assignment, stripping
/// trailing `;` or `#` inline comments.
fn split_assignment(raw: &str) -> Option<(&str, &str)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || matches!(trimmed.as_bytes()[0], b';' | b'#' | b'[') {
        return None;
    }
    let (lhs, rhs) = trimmed.split_once('=')?;
    let val = rhs.split([';', '#']).next().unwrap_or_default().trim();
    Some((lhs.trim(), val))
}

fn is_structural_line(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return true;
    }
    let first = trimmed.as_bytes()[0];
    if first == b';' || first == b'#' {
        return true;
    }
    first == b'[' && trimmed.ends_with(']')
}

impl IniDoc {
    /// Splits `src` into editable lines without altering user comments or formatting.
    pub(super) fn from_str(src: &str) -> Self {
        Self {
            rows: src.lines().map(ToOwned::to_owned).collect(),
        }
    }

    /// Yields 1-based line numbers that are neither blank, comments, section headers,
    /// nor valid `key = value` assignments.
    pub(super) fn invalid_lines(&self) -> impl Iterator<Item = usize> + '_ {
        self.rows.iter().enumerate().filter_map(|(idx, row)| {
            if is_structural_line(row) || split_assignment(row).is_some() {
                None
            } else {
                Some(idx + 1)
            }
        })
    }

    /// Iterates every valid `key = value` entry in file order.
    pub(super) fn pairs(&self) -> impl Iterator<Item = IniEntry<'_>> {
        self.rows.iter().enumerate().filter_map(|(idx, row)| {
            let (key, val) = split_assignment(row)?;
            Some(IniEntry {
                line_no: idx + 1,
                name: key,
                val,
            })
        })
    }

    /// Updates the last occurrence of `key` in place, or appends `key = value` to
    /// the end of `tab`'s `[section]` (creating that section if absent).
    pub(super) fn upsert(&mut self, key: &str, value: &str, tab: TabPage) {
        let formatted = format!("{key} = {value}");
        if let Some(existing_idx) = self
            .rows
            .iter()
            .rposition(|row| split_assignment(row).is_some_and(|(k, _)| k == key))
        {
            self.rows[existing_idx] = formatted;
            return;
        }

        let target_hdr = format!("[{}]", section_name(tab));
        if let Some(hdr_idx) = self.rows.iter().position(|row| row.trim() == target_hdr) {
            let next_hdr = self.rows[hdr_idx + 1..]
                .iter()
                .position(|row| row.trim().starts_with('['))
                .map_or(self.rows.len(), |rel| hdr_idx + 1 + rel);
            let insert_after = (hdr_idx + 1..next_hdr)
                .rev()
                .find(|&idx| split_assignment(&self.rows[idx]).is_some())
                .unwrap_or(hdr_idx);
            self.rows.insert(insert_after + 1, formatted);
        } else {
            self.rows.push(String::new());
            self.rows.push(target_hdr);
            self.rows.push(formatted);
        }
    }

    /// Serializes the document back to LF-terminated INI text.
    pub(super) fn to_ini_string(&self) -> String {
        let mut rendered = self.rows.join("\n");
        rendered.push('\n');
        rendered
    }
}

/// Formats the human-readable allowed values list for comments and diagnostics.
pub(super) fn describe_choices(spec: &SettingSpec) -> String {
    let choices = spec.choices;
    let ints: Option<Vec<i64>> = choices
        .iter()
        .map(|choice| {
            choice
                .text
                .parse::<i64>()
                .ok()
                .filter(|&num| (num as f64) == choice.value)
        })
        .collect();

    if let Some(nums) = ints
        && nums.len() > 4
        && nums.windows(2).all(|pair| pair[1] == pair[0] + 1)
    {
        let first = choices[0].text;
        let last = choices[choices.len() - 1].text;
        return format!("default, {first} to {last}");
    }

    let mut summary = String::from("default");
    for choice in choices {
        summary.push_str(", ");
        summary.push_str(choice.text);
    }
    summary
}

/// Formats English activation timing text for generated `settings.ini` comments.
pub(super) fn format_timing_en(timing: ApplyWhen) -> String {
    match timing {
        ApplyWhen::Now => String::from("Takes effect immediately."),
        ApplyWhen::Reset => {
            String::from("Takes effect immediately after rebuilding renderer resources.")
        }
        ApplyWhen::Start(reason) => format!("Takes effect on next launch ({reason})."),
    }
}

/// Localized activation timing string for the F1 Settings Menu footer.
pub(super) fn when_localized(timing: ApplyWhen) -> String {
    match timing {
        ApplyWhen::Now => pegasus_core::i18n::text("menu.effect.now").to_owned(),
        ApplyWhen::Reset => pegasus_core::i18n::text("menu.effect.reset").to_owned(),
        ApplyWhen::Start(reason) => {
            let localized = localize_start_reason(reason);
            pegasus_core::i18n::format("menu.effect.start", &[&localized])
        }
    }
}

fn localize_start_reason(reason: &str) -> &str {
    let i18n_key = match reason {
        "the title makes its window and back buffers at this size once, at start" => {
            "setting.start_reason.resolution"
        }
        "the title sets its console memory pools and base rendering profile once, at start" => {
            "setting.start_reason.console_profile"
        }
        "the title's ray tracing programs and dials are chosen once, at start" => {
            "setting.start_reason.full_rt"
        }
        "no hook of the condition of the settings manager's update" => {
            "setting.start_reason.no_update_hook"
        }
        "neither DLSS nor FSR is there, or no hook of the title's frame reset" => {
            "setting.start_reason.no_upscaler_or_reset"
        }
        "the title reads this setting once, at start" => "setting.start_reason.boot_only",
        "the title rebuilds these resources only on launch" => {
            "setting.start_reason.boot_resources"
        }
        _ => return reason,
    };
    pegasus_core::i18n::text(i18n_key)
}

/// Generates a fresh commented `settings.ini` with every setting initialized to `default`.
pub(super) fn generate_default_ini() -> String {
    let mut doc = String::from(
        "; PegasusVI settings file: graphics options for the title and PegasusVI layer controls.\n\
; \n\
; `default` leaves the title's own value (or PegasusVI's default for layer options).\n\
; The in-game Settings Menu (F1) edits the same options and writes changes here immediately\n\
; while preserving comments. Matching PEGASUS_* environment variables override this file.\n",
    );

    for tab in TabPage::ALL {
        doc.push('\n');
        let banner = match tab {
            TabPage::Display => "; Display, resolution, upscaling, frame generation, and pacing.\n",
            TabPage::Overlay => "; Performance HUD (F2) and UI display language.\n",
            TabPage::Graphics => "; Core visual quality settings (low, medium, high, ultra).\n",
            TabPage::Advanced => "; Fine-grained engine, ray-tracing, shadow, and LOD tunables.\n",
        };
        doc.push_str(banner);
        let _ = writeln!(doc, "[{}]", section_name(tab));

        for spec in ALL_SETTINGS.iter().filter(|item| item.page == tab) {
            let _ = writeln!(doc, "\n; {}. {}", spec.label, spec.about);
            let allowed = describe_choices(spec);
            let timing = format_timing_en(spec.when);
            match spec.env {
                Some(env_var) => {
                    let _ = writeln!(
                        doc,
                        "; Values: {allowed}. {timing} {env_var} overrides this entry."
                    );
                }
                None => {
                    let _ = writeln!(doc, "; Values: {allowed}. {timing}");
                }
            }
            let _ = writeln!(doc, "{} = default", spec.key);
        }
    }
    doc
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
