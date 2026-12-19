//! Full RT (retired): kept as an always-off stub so `PEGMAN02` pipeline manifest
//! identity bytes remain unchanged (`0` production shader rebuilds) while stale
//! `full_rt = on` / `PEGASUS_FULL_RT=1` configs auto-heal silently to off.

use std::sync::OnceLock;

/// One selectable part of Full RT, stored as a bit in a [`Features`] mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Feature {
    Reflections = 0,
    Shadows = 1,
    Dials = 2,
    Budget = 3,
    Local = 4,
}

/// Bit mask of enabled [`Feature`]s.
type Features = u8;

impl Feature {
    const EVERY: [Feature; 5] = [
        Feature::Reflections,
        Feature::Shadows,
        Feature::Dials,
        Feature::Budget,
        Feature::Local,
    ];

    /// Everything but the SSR-less pre-pass twins.
    const DEFAULT: Features = Self::mask(&[
        Feature::Shadows,
        Feature::Dials,
        Feature::Budget,
        Feature::Local,
    ]);

    const fn bit(self) -> Features {
        1 << self as u8
    }

    const fn mask(list: &[Feature]) -> Features {
        let mut acc: Features = 0;
        let mut i = 0;
        while i < list.len() {
            acc |= list[i].bit();
            i += 1;
        }
        acc
    }

    /// The token `PEGASUS_FULL_RT_PARTS` uses for this feature.
    const fn token(self) -> &'static str {
        match self {
            Feature::Reflections => "reflections",
            Feature::Shadows => "shadows",
            Feature::Dials => "dials",
            Feature::Budget => "budget",
            Feature::Local => "local",
        }
    }

    /// The `pegasus_shader` Full RT rule bit this feature turns on, if it is a translator rule
    /// (`emit/by_hash/code_full_rt.rs`).
    #[cfg(test)]
    const fn translator_rule(self) -> u32 {
        match self {
            Feature::Budget => 1,
            Feature::Local => 2,
            _ => 0,
        }
    }
}

/// Parse a `PEGASUS_FULL_RT_PARTS` value. The list replaces the default set; a value naming no
/// known feature yields the default.
fn parse_features(spec: &str) -> Features {
    let picked = spec
        .split(',')
        .map(str::trim)
        .filter(|tok| !tok.is_empty())
        .filter_map(|tok| {
            Feature::EVERY
                .into_iter()
                .find(|f| f.token().eq_ignore_ascii_case(tok))
        })
        .fold(0, |m, f| m | f.bit());
    if picked == 0 {
        Feature::DEFAULT
    } else {
        picked
    }
}

/// The run's feature selection, read once from the environment.
fn features() -> Features {
    static SELECTED: OnceLock<Features> = OnceLock::new();
    *SELECTED.get_or_init(|| {
        parse_features(&pegasus_core::env::var("PEGASUS_FULL_RT_PARTS").unwrap_or_default())
    })
}

fn has(f: Feature) -> bool {
    features() & f.bit() != 0
}

/// Retired no-op: Full RT is permanently disabled so stale configs auto-heal safely.
pub fn ask(_on: bool) {}

/// Full RT is retired and always returns `false`.
pub fn on() -> bool {
    false
}

/// Full RT is retired and always returns `false`.
pub fn asked() -> bool {
    false
}

/// Historical RT quality dial list (unused while Full RT is retired; kept for regression tests).
#[cfg(test)]
const DIALS: &[(&str, f64)] = &[
    ("rt_directional_shadows", 1.0),
    ("rt_local_shadows", 1.0),
    ("rt_dynamic_shadows", 1.0),
    ("reflection_quality", 1.0),
    ("mirror_quality", 3.0),
    ("bvh_quality", 3.0),
];

/// Historical SSR-less pre-pass twins (unused while Full RT is retired).
#[cfg(test)]
const NON_SSR_TWINS: &[(&str, &str)] = &[
    ("7168dd781ca7efb9", "fd8393c7f4e0e3da"), // opaque surfaces
    ("edb8e66237fc38e6", "d2b169b82f67ec5b"), // alpha-tested surfaces
    ("11276d0c8bbe180a", "049459e0c78e0d50"), // water
];

/// Whether the forced RT quality settings apply this run (always `false`).
pub fn dials() -> bool {
    false
}

/// The Full RT state that shapes translated or replaced shaders, for the pipeline warm
/// manifest identity: `[latched, reflections, shadows, dials, budget, local]`.
/// Preserves the exact default-off byte vector `[0, 0, 1, 1, 1, 1]` so existing
/// `PEGMAN02` warm manifests remain valid with zero shader rebuilds.
pub(crate) type IdentityBytes = [u8; 1 + Feature::EVERY.len()];

/// See [`IdentityBytes`].
pub(crate) fn identity_bytes() -> IdentityBytes {
    let mut id = [0u8; 6];
    id[0] = 0;
    for f in Feature::EVERY {
        id[1 + f as usize] = has(f) as u8;
    }
    id
}

/// Full RT is retired; compute programs never remap to SSR-less twins.
pub(crate) fn twin(_hash: &str, _stage: &str) -> Option<&'static str> {
    None
}

/// Full RT is retired; `shader_replace` never picks `full-rt/` variants.
pub(crate) fn replacements() -> bool {
    false
}

/// Retired no-op counter.
pub(crate) fn twinned() {}

/// Retired status line (always empty).
pub fn status_text() -> String {
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_hash16(h: &str) -> bool {
        h.len() == 16
            && h.chars()
                .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
    }

    #[test]
    fn twin_table_is_a_well_formed_one_hop_mapping() {
        for (i, &(src, dst)) in NON_SSR_TWINS.iter().enumerate() {
            assert!(is_hash16(src) && is_hash16(dst), "{src} -> {dst}");
            assert_ne!(src, dst);
            assert!(NON_SSR_TWINS.iter().all(|&(s, _)| s != dst), "{dst} chains");
            assert!(
                NON_SSR_TWINS[i + 1..].iter().all(|&(s, _)| s != src),
                "{src} duplicated"
            );
        }
    }

    #[test]
    fn translator_rules_are_distinct_single_bits() {
        let rules: Vec<u32> = Feature::EVERY
            .iter()
            .map(|f| f.translator_rule())
            .filter(|&b| b != 0)
            .collect();
        assert_eq!(rules.len(), 2);
        assert!(rules.iter().all(|b| b.count_ones() == 1));
        assert_ne!(rules[0], rules[1]);
        assert_eq!(Feature::Budget.translator_rule(), 1);
        assert_eq!(Feature::Local.translator_rule(), 2);
        // identity_bytes() files each feature under its discriminant, so the two rule
        // carriers must stay parts 3 and 4, and EVERY must list the parts in that order.
        assert_eq!(Feature::Budget as usize, 3);
        assert_eq!(Feature::Local as usize, 4);
        for (slot, f) in Feature::EVERY.iter().enumerate() {
            assert_eq!(*f as usize, slot, "{}", f.token());
        }
        assert_eq!(Feature::EVERY[3].translator_rule(), 1);
        assert_eq!(Feature::EVERY[4].translator_rule(), 2);
        assert_eq!(pegasus_shader::emit::full_rt_stretches(&[]), 0);
    }

    #[test]
    fn feature_parsing_defaults_and_replacement_semantics() {
        let tokens: Vec<&str> = Feature::EVERY.iter().map(|f| f.token()).collect();
        assert_eq!(
            tokens,
            ["reflections", "shadows", "dials", "budget", "local"]
        );
        assert_eq!(Feature::DEFAULT & Feature::Reflections.bit(), 0);
        assert_eq!(Feature::DEFAULT.count_ones(), 4);
        for spec in ["", " ", "none of them", ","] {
            assert_eq!(parse_features(spec), Feature::DEFAULT, "{spec:?}");
        }
        assert_eq!(
            parse_features("shadows,dials,local,budget"),
            Feature::DEFAULT
        );
        let m = |l: &[Feature]| Feature::mask(l);
        assert_eq!(
            parse_features("shadows,dials,local"),
            m(&[Feature::Shadows, Feature::Dials, Feature::Local])
        );
        assert_eq!(parse_features(" Budget "), m(&[Feature::Budget]));
        assert_eq!(
            parse_features("reflections,dials"),
            m(&[Feature::Reflections, Feature::Dials])
        );
    }

    #[test]
    fn gi_dial_stays_user_controlled() {
        assert!(
            !DIALS
                .iter()
                .any(|&(k, _)| k == "global_illumination_quality")
        );
        assert!(!DIALS.iter().any(|&(k, _)| k == "rt_lod_light_shadows"));
        assert_eq!(DIALS.len(), 6);
    }

    #[test]
    fn dial_keys_are_unique() {
        let mut keys: Vec<&str> = DIALS.iter().map(|&(k, _)| k).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), DIALS.len());
    }

    #[test]
    fn full_rt_is_permanently_disabled_and_preserves_manifest_identity() {
        ask(true);
        assert!(!on());
        assert!(!asked());
        assert!(!dials());
        assert!(!replacements());
        assert_eq!(twin("7168dd781ca7efb9", "compute"), None);
        assert!(status_text().is_empty());
        assert_eq!(identity_bytes()[0], 0);
    }
}
