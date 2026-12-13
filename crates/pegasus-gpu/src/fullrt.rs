//! Full RT: an opt-in mode (`full_rt` in the settings file, `PEGASUS_FULL_RT`)
//! that removes the cost-saving shortcuts of the title's console ray tracing.
//!
//! The title's reflections, shadows and GI are hybrid techniques that mix a
//! traced path with screen-space data, shadow maps, sub-pixel ray rates and a
//! per-frame ray budget. Full RT swaps the cheap half for the traced half
//! wherever the title already ships a traced path and the result is better.
//!
//! The mode is made of independent features ([`Feature`]), selectable with
//! `PEGASUS_FULL_RT_PARTS` (comma list); without a selection the default set
//! ([`Feature::DEFAULT`]) is used:
//!
//! | name          | default | effect |
//! |---------------|---------|--------|
//! | `reflections` | no      | ray pre-pass programs run their non-SSR twin ([`NON_SSR_TWINS`]) |
//! | `shadows`     | yes     | our `shaders/replace/full-rt/` builds: every traced sun-shadow tile at the densest rate |
//! | `dials`       | yes     | the title's RT quality settings forced to their top values ([`DIALS`]) |
//! | `budget`      | yes     | translator rule: the reflection ray budget drops no ray |
//! | `local`       | yes     | translator rule: every traced local light shadow at one ray per pixel |
//!
//! `reflections` is opt-in only: the SSR march answers rays the RT structures
//! cannot (far shore reflections on water vanish without it).
//! `global_illumination_quality` is deliberately absent from [`DIALS`]: at
//! its top value the GI trace runs at output size, which the title's temporal
//! filters were never tuned for (trails behind every moving edge).
//!
//! The decision is latched once ([`on`]) before the title starts, since
//! programs are translated and pipelines built from boot on. When off, the
//! only cost is a flag check at translation and settings time.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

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

/// The user's latest request (settings file / menu / env); may differ from the latched state.
static REQUESTED: AtomicBool = AtomicBool::new(false);
/// The state latched for this run at the first [`on`] query.
static LATCHED: OnceLock<bool> = OnceLock::new();
/// Programs that took a Full RT variant this run (menu counter).
static VARIANTS_USED: AtomicU64 = AtomicU64::new(0);

/// Records the request for Full RT. Has no effect on the current run once [`on`] was queried.
pub fn ask(on: bool) {
    REQUESTED.store(on, Ordering::Relaxed);
}

/// Whether Full RT is active this run (latched at the first call).
pub fn on() -> bool {
    *LATCHED.get_or_init(|| {
        let enable = REQUESTED.load(Ordering::Relaxed);
        if enable {
            activate_translator_rules();
        }
        enable
    })
}

/// Hands the selected translator rules to `pegasus_shader`. Runs before any program is
/// translated (the latch happens during boot settings load).
fn activate_translator_rules() {
    let selected = features();
    let rule_bits = Feature::EVERY
        .into_iter()
        .filter(|f| selected & f.bit() != 0)
        .fold(0u32, |bits, f| bits | f.translator_rule());
    pegasus_shader::emit::set_full_rt(rule_bits);
    let names: Vec<&str> = Feature::EVERY
        .into_iter()
        .filter(|f| selected & f.bit() != 0)
        .map(Feature::token)
        .collect();
    tracing::info!(
        twins = NON_SSR_TWINS.len(),
        dials = DIALS.len(),
        parts = %names.join(","),
        "Full RT enabled for this session"
    );
}

/// The current request, which takes effect at the next start.
pub fn asked() -> bool {
    REQUESTED.load(Ordering::Relaxed)
}

/// Title settings forced while the `dials` feature is active: a key of
/// `pegasus_game::settings::SETTINGS` and its forced value.
pub const DIALS: &[(&str, f64)] = &[
    ("rt_directional_shadows", 1.0),
    ("rt_local_shadows", 1.0),
    ("rt_dynamic_shadows", 1.0),
    ("reflection_quality", 1.0),
    ("mirror_quality", 3.0),
    ("bvh_quality", 3.0),
];

/// Compute programs remapped by the `reflections` feature (16-hex BLAKE3 prefixes as logged):
/// the `CS_RayPrePass_*_SSR` variant to its pure-traced sibling with the same root layout.
/// The sun-shadow trace rate variants are NOT twins (tile storage depends on the list rate);
/// those are handled by the `shadows` replacements instead.
const NON_SSR_TWINS: &[(&str, &str)] = &[
    ("7168dd781ca7efb9", "fd8393c7f4e0e3da"), // opaque surfaces
    ("edb8e66237fc38e6", "d2b169b82f67ec5b"), // alpha-tested surfaces
    ("11276d0c8bbe180a", "049459e0c78e0d50"), // water
];

/// Whether the forced RT quality settings apply this run.
pub fn dials() -> bool {
    on() && has(Feature::Dials)
}

/// The Full RT state that shapes translated or replaced shaders, for the pipeline warm
/// manifest identity: `[latched, reflections, shadows, dials, budget, local]`.
pub(crate) type IdentityBytes = [u8; 1 + Feature::EVERY.len()];

/// See [`IdentityBytes`].
pub(crate) fn identity_bytes() -> IdentityBytes {
    let mut id = [0u8; 6];
    id[0] = on() as u8;
    for f in Feature::EVERY {
        id[1 + f as usize] = has(f) as u8;
    }
    id
}

/// The sibling program to translate in place of compute program `hash`, when the
/// `reflections` feature is active.
pub(crate) fn twin(hash: &str, stage: &str) -> Option<&'static str> {
    let wanted = stage == "compute" && on() && has(Feature::Reflections);
    if !wanted {
        return None;
    }
    NON_SSR_TWINS
        .iter()
        .find_map(|&(src, dst)| (src == hash).then_some(dst))
}

/// Whether `shader_replace` should pick a replacement's `full-rt/` build.
pub(crate) fn replacements() -> bool {
    on() && has(Feature::Shadows)
}

/// Counts one program that took a Full RT variant.
pub(crate) fn twinned() {
    VARIANTS_USED.fetch_add(1, Ordering::Relaxed);
}

/// The settings-menu status line (empty when Full RT is neither on nor requested).
pub fn status_text() -> String {
    menu_line(on(), asked(), VARIANTS_USED.load(Ordering::Relaxed))
}

fn menu_line(active: bool, requested: bool, used: u64) -> String {
    if active && requested {
        pegasus_core::i18n::format("status.full_rt_on", &[&used.to_string()])
    } else if active {
        pegasus_core::i18n::text("status.full_rt_off_next").to_owned()
    } else if requested {
        pegasus_core::i18n::text("status.full_rt_on_next").to_owned()
    } else {
        String::new()
    }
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
}
