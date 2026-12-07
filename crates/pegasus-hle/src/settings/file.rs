//! The settings file: an ini of `key = value` lines under `[section]`
//! headers, with `;` or `#` comments. Kept as its lines, so that a value
//! changed from the menu replaces its one line and every comment stays.

use pegasus_game::settings::{Page, SETTINGS, Setting, When};

pub(super) struct File {
    lines: Vec<String>,
}

/// One `key = value` line: its number (from 1), the key and the value,
/// trimmed, without an inline comment.
pub(super) struct Entry<'a> {
    pub(super) line: usize,
    pub(super) key: &'a str,
    pub(super) value: &'a str,
}

/// A line's key and value, if it is a `key = value` line.
fn entry(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    if t.is_empty() || t.starts_with([';', '#', '[']) {
        return None;
    }
    let (key, value) = t.split_once('=')?;
    let value = value.split([';', '#']).next().unwrap_or("");
    Some((key.trim(), value.trim()))
}

/// The INI section header for a settings category tab.
pub(super) fn section(page: Page) -> &'static str {
    match page {
        Page::Display => "display",
        Page::Overlay => "overlay",
        Page::Graphics => "graphics",
        Page::Advanced => "advanced",
    }
}

impl File {
    pub(super) fn parse(text: &str) -> File {
        File {
            lines: text.lines().map(str::to_owned).collect(),
        }
    }

    /// Lines that are not entries, comments, blank or a section header.
    pub(super) fn strays(&self) -> impl Iterator<Item = usize> + '_ {
        self.lines.iter().enumerate().filter_map(|(i, l)| {
            let t = l.trim();
            let plain = t.is_empty()
                || t.starts_with([';', '#'])
                || (t.starts_with('[') && t.ends_with(']'));
            (!plain && entry(l).is_none()).then_some(i + 1)
        })
    }

    pub(super) fn entries(&self) -> impl Iterator<Item = Entry<'_>> {
        self.lines.iter().enumerate().filter_map(|(i, l)| {
            entry(l).map(|(key, value)| Entry {
                line: i + 1,
                key,
                value,
            })
        })
    }

    /// `key = value` in place of the key's last line; a key the file does
    /// not have goes at the end of its section, a section it does not have
    /// at the end of the file.
    pub(super) fn set(&mut self, key: &str, value: &str, page: Page) {
        let line = format!("{key} = {value}");
        if let Some(i) = self
            .lines
            .iter()
            .rposition(|l| entry(l).is_some_and(|(k, _)| k == key))
        {
            self.lines[i] = line;
            return;
        }
        let header = format!("[{}]", section(page));
        match self.lines.iter().position(|l| l.trim() == header) {
            Some(start) => {
                // After the section's last entry, or its header.
                let end = self.lines[start + 1..]
                    .iter()
                    .position(|l| l.trim().starts_with('['))
                    .map_or(self.lines.len(), |n| start + 1 + n);
                let after = (start + 1..end)
                    .rev()
                    .find(|&i| entry(&self.lines[i]).is_some())
                    .unwrap_or(start);
                self.lines.insert(after + 1, line);
            }
            None => {
                self.lines.push(String::new());
                self.lines.push(header);
                self.lines.push(line);
            }
        }
    }

    pub(super) fn text(&self) -> String {
        let mut text = self.lines.join("\n");
        text.push('\n');
        text
    }
}

/// The values an option takes, for its comment and for a warning.
pub(super) fn values(setting: &Setting) -> String {
    let numbers: Vec<Option<i64>> = setting
        .choices
        .iter()
        .map(|c| c.text.parse::<i64>().ok().filter(|&n| n as f64 == c.value))
        .collect();
    let consecutive = numbers.len() > 4
        && numbers.iter().all(Option::is_some)
        && numbers
            .windows(2)
            .all(|w| w[1].unwrap() == w[0].unwrap() + 1);
    if consecutive {
        return format!(
            "default, {} to {}",
            setting.choices[0].text,
            setting.choices[setting.choices.len() - 1].text
        );
    }
    let mut out = String::from("default");
    for c in setting.choices {
        out.push_str(", ");
        out.push_str(c.text);
    }
    out
}

/// When a change takes effect, as the file's comments say it (always English).
pub(super) fn when(when: When) -> String {
    match when {
        When::Now => "Takes effect at once.".into(),
        When::Reset => "Takes effect at once: the title makes its renderer's resources again.".into(),
        When::Start(why) => format!("Takes effect at the next start ({why})."),
    }
}

/// Localised version of [`when`] for the F1 settings menu.
pub(super) fn when_localized(when: When) -> String {
    match when {
        When::Now => pegasus_core::i18n::text("menu.effect.now").to_owned(),
        When::Reset => pegasus_core::i18n::text("menu.effect.reset").to_owned(),
        When::Start(why) => pegasus_core::i18n::format("menu.effect.start", &[&localize_start_reason(why)]),
    }
}

fn localize_start_reason(why: &str) -> &str {
    let key = match why {
        "the title makes its window and back buffers at this size once, at start" => "setting.start_reason.resolution",
        "the title sets its console memory pools and base rendering profile once, at start" => {
            "setting.start_reason.console_profile"
        }
        "the title's ray tracing programs and dials are chosen once, at start" => "setting.start_reason.full_rt",
        "no hook of the condition of the settings manager's update" => "setting.start_reason.no_update_hook",
        "neither DLSS nor FSR is there, or no hook of the title's frame reset" => "setting.start_reason.no_upscaler_or_reset",
        _ => return why,
    };
    pegasus_core::i18n::text(key)
}

/// The file as it is written when there is none: every option at its
/// default, which leaves the title's own values.
pub(super) fn default_text() -> String {
    let mut out = String::from(
        "; PegasusVI settings file: graphics options for the title and PegasusVI layer controls.
;
; `default` leaves the title's own value (or PegasusVI's default for layer options).
; The in-game Settings Menu (F1) edits the same options and writes changes here immediately
; while preserving comments. Matching PEGASUS_* environment variables override this file.
",
    );
    for page in Page::ALL {
        out.push('\n');
        match page {
            Page::Display => out.push_str("; Display, resolution, upscaling, frame generation, and pacing.\n"),
            Page::Overlay => out.push_str("; Performance HUD (F2) and UI display language.\n"),
            Page::Graphics => out.push_str("; Core visual quality settings (low, medium, high, ultra).\n"),
            Page::Advanced => out.push_str("; Fine-grained engine, ray-tracing, shadow, and LOD tunables.\n"),
        }
        out.push_str(&format!("[{}]\n", section(page)));
        for s in SETTINGS.iter().filter(|s| s.page == page) {
            out.push('\n');
            out.push_str(&format!("; {}. {}\n", s.label, s.about));
            let mut tail = format!("Values: {}. {}", values(s), when(s.when));
            if let Some(var) = s.env {
                tail.push_str(&format!(" {var} wins over it."));
            }
            out.push_str(&format!("; {tail}\n"));
            out.push_str(&format!("{} = default\n", s.key));
        }
    }
    out
}
