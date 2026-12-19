//! Profile selected before startup. The PS5 Pro graphics preset runs on
//! Series X hardware as far as the title's Xbox platform queries are concerned.

use std::sync::atomic::{AtomicU8, Ordering};

const GIB: usize = 1 << 30;

// Stable settings values, independent of the menu's display order.
const SERIES_X: u8 = 0;
const SERIES_S: u8 = 1;
const PS5_PRO: u8 = 2;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Console {
    #[default]
    SeriesX = SERIES_X,
    SeriesS = SERIES_S,
    Ps5Pro = PS5_PRO,
}

impl Console {
    /// Title memory in bytes: (GPU-optimal, standard). Series X in the
    /// advanced configuration; Series S has one range, counted as standard
    /// (7,776 MiB, the published console-mode figure).
    // shortcut: later system updates gave Series S titles more (amount not
    // published here); the title sizes nothing from this figure
    // (it goes by the device type), so update it if a title does.
    pub const fn title_memory(self) -> (usize, usize) {
        match self {
            Console::SeriesX | Console::Ps5Pro => (10 * GIB, 7 * GIB / 2),
            Console::SeriesS => (0, 7_776 << 20),
        }
    }

    /// Profile name for diagnostics and UI.
    pub const fn name(self) -> &'static str {
        match self {
            Self::SeriesX => "Xbox Series X",
            Self::SeriesS => "Xbox Series S",
            Self::Ps5Pro => "PlayStation5 Pro",
        }
    }

    /// Hardware form returned by XSystemGetAnalyticsInfo.
    pub const fn analytics_form(self) -> &'static str {
        match self {
            Self::SeriesX | Self::Ps5Pro => "Xbox Series X",
            Self::SeriesS => "Xbox Series S",
        }
    }

    pub const fn hud_label(self) -> &'static str {
        match self {
            Self::SeriesX => "SERIES X",
            Self::SeriesS => "SERIES S",
            Self::Ps5Pro => "PS5 PRO",
        }
    }

    pub const fn profile_id(self) -> &'static str {
        match self {
            Self::SeriesX => "series-x",
            Self::SeriesS => "series-s",
            Self::Ps5Pro => "ps5-pro",
        }
    }

    pub fn from_profile_id(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "x" | "series-x" | "series_x" | "series x" | "seriesx" | "xbox series x" => {
                Some(Self::SeriesX)
            }
            "1" | "s" | "series-s" | "series_s" | "series s" | "seriess" | "xbox series s" => {
                Some(Self::SeriesS)
            }
            "2" | "pro" | "ps5-pro" | "ps5_pro" | "ps5 pro" | "ps5pro" | "playstation5 pro"
            | "playstation 5 pro" => Some(Self::Ps5Pro),
            _ => None,
        }
    }

    pub const fn numeric_value(self) -> f64 {
        self as u8 as f64
    }

    const fn from_discriminant(raw: u8) -> Self {
        match raw {
            SERIES_S => Self::SeriesS,
            PS5_PRO => Self::Ps5Pro,
            _ => Self::SeriesX,
        }
    }
}

static CURRENT: AtomicU8 = AtomicU8::new(SERIES_X);

/// Set before the title starts.
pub fn set(console: Console) {
    CURRENT.store(console as u8, Ordering::Relaxed);
}

pub fn current() -> Console {
    Console::from_discriminant(CURRENT.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_ids_and_values_are_stable() {
        assert_eq!(Console::default(), Console::SeriesX);
        assert_eq!(Console::from_discriminant(u8::MAX), Console::SeriesX);
        for (profile, value, id, name, hud) in [
            (Console::SeriesX, 0, "series-x", "Xbox Series X", "SERIES X"),
            (Console::SeriesS, 1, "series-s", "Xbox Series S", "SERIES S"),
            (Console::Ps5Pro, 2, "ps5-pro", "PlayStation5 Pro", "PS5 PRO"),
        ] {
            assert_eq!(Console::from_discriminant(value), profile);
            assert_eq!(profile.numeric_value(), f64::from(value));
            assert_eq!(profile.profile_id(), id);
            assert_eq!(Console::from_profile_id(id), Some(profile));
            assert_eq!(Console::from_profile_id(&value.to_string()), Some(profile));
            assert_eq!(profile.name(), name);
            assert_eq!(profile.hud_label(), hud);
        }
    }

    #[test]
    fn profile_aliases_ignore_case_and_surrounding_spaces() {
        for alias in [
            " Pro ",
            "PS5_PRO",
            "ps5 pro",
            "PS5Pro",
            "PlayStation5 Pro",
            "PlayStation 5 Pro",
        ] {
            assert_eq!(Console::from_profile_id(alias), Some(Console::Ps5Pro));
        }
        assert_eq!(Console::from_profile_id("series_s"), Some(Console::SeriesS));
        assert_eq!(Console::from_profile_id("ps5"), None);
    }

    #[test]
    fn ps5_pro_preserves_series_x_hardware() {
        for profile in [Console::SeriesX, Console::Ps5Pro] {
            assert_eq!(profile.title_memory(), (10 * GIB, 7 * GIB / 2));
            assert_eq!(profile.analytics_form(), "Xbox Series X");
        }
        assert_eq!(Console::SeriesS.title_memory(), (0, 7_776 << 20));
        assert_eq!(Console::SeriesS.analytics_form(), "Xbox Series S");
    }
}
