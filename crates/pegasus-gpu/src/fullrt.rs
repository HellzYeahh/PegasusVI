//! Full RT (`full_rt` in the settings file, `PEGASUS_FULL_RT`; off unless
//! asked for): the title's ray tracing without the economies its console
//! build makes.
//!
//! The title's reflections, shadows and global illumination are hybrids: a
//! part of each is traced against the scene's structures, and a part is
//! taken from the screen, from raster shadow maps, from fewer rays than
//! pixels, or left out by a ray budget. Full RT takes the hybrid's cheaper
//! half out where the title itself has the traced path and the picture
//! is the better for it:
//!
//! - **Our replacements' Full RT builds** ([`replacements`]). The sun
//!   shadow's tile classification is ours already
//!   (`shaders/replace/rt_tile_classes.hlsli`); its Full RT build gives
//!   every traced tile the densest rate the title dispatches (one ray in
//!   two pixels) instead of one in four or eight. (The trace programs
//!   themselves are no twins: a tile's storage goes by its list's rate.)
//! - **Its local lights' shadows at a ray a pixel** (a rule of the
//!   translator's for Full RT, `pegasus_shader`
//!   `emit/by_hash/code_full_rt.rs`, switched on here). The local lights'
//!   shadow classification gives a light one ray in two, four or eight
//!   pixels by its share of the tile's lighting. Under Full RT a word of it
//!   is replaced before it is translated: every traced local light gets a
//!   ray a pixel.
//! - **Its dials** ([`DIALS`]). The title's ray tracing quality settings at
//!   their top values, put into its settings block over whatever the
//!   settings file holds (which is left as it is: off gives them back).
//!
//! Not among them, though the code for each is here and a run can name it
//! in `PEGASUS_FULL_RT_PARTS`:
//!
//! - **The reflections' ray budget lifted** (`budget`; the translator's
//!   other rules for Full RT). The title's ray budget leaves out up to
//!   three of four wanted reflection rays where a frame wants more than the
//!   console's budget; with the part no ray is left out for it. Measured on
//!   the sunset deck at a 2560x1440 scene: 4.4 times the rays traced, the
//!   trace's card time from 6 to 22 ms a frame, 27.1 frames a second down
//!   to 18.4, and in stills and behind a camera cut a picture not told from
//!   the one without it (the title fills the texels it leaves out from four
//!   rotating frames). `PEGASUS_FULL_RT_PARTS=shadows,dials,local,budget`
//!   is Full RT with it.
//! - **The reflections' ray pre-pass without its screen-space march**
//!   (`reflections`; [`twin`]). The title ships that pre-pass twice for
//!   each kind of surface on one binding interface, and the marching build
//!   can run its traced twin's code; but what the march answers from the
//!   screen is more than the ray tracing structures hold. Measured on the
//!   sunset deck: the water wants a third more rays and loses the far
//!   shore's reflection (its mean colour goes from (141,145,138) to
//!   (155,153,145)), and nothing else in the picture changes beyond what
//!   moves by itself.
//!
//! It is decided once, before the title starts ([`ask`]), because programs
//! are translated and pipelines made from the start on. Off costs one flag
//! load where a program is translated and one where the title applies its
//! settings: no pass, no memory, no pipeline and no translation differs.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

static ASKED: AtomicBool = AtomicBool::new(false);
static ON: OnceLock<bool> = OnceLock::new();

/// Programs that run their Full RT code in this run (a twin's, the
/// translator's rules for it, or our replacement's build for it), for the
/// menu's line.
static TWINNED: AtomicU64 = AtomicU64::new(0);

/// What the settings file or the environment asks for, given before the
/// title starts. After the first [`on`] it changes nothing in this run.
pub fn ask(on: bool) {
    ASKED.store(on, Relaxed);
}

/// Whether Full RT is on in this run: what was asked when this was first
/// called.
pub fn on() -> bool {
    *ON.get_or_init(|| {
        let on = ASKED.load(Relaxed);
        if on {
            // The translator's rules for Full RT apply from here on: before the title
            // starts, so before any program is translated.
            let rules = RULES.iter().filter(|(part, _)| parts()[*part]).fold(0, |mask, (_, bit)| mask | bit);
            pegasus_shader::emit::set_full_rt(rules);
            let chosen: Vec<&str> = PARTS.iter().zip(parts()).filter(|(_, on)| *on).map(|(name, _)| *name).collect();
            tracing::info!(
                twins = TWINS.len(),
                dials = DIALS.len(),
                parts = %chosen.join(","),
                "full ray tracing: on for this run, with the parts named"
            );
        }
        on
    })
}

/// What is asked for, whether or not this run has it (a change takes effect
/// at the next start).
pub fn asked() -> bool {
    ASKED.load(Relaxed)
}

/// The title's settings Full RT puts into its settings block while on: the
/// key of `pegasus_game::settings::SETTINGS` and the value.
pub const DIALS: &[(&str, f64)] = &[
    ("rt_directional_shadows", 3.0),
    ("rt_local_shadows", 3.0),
    ("rt_lod_light_shadows", 1.0),
    ("rt_dynamic_shadows", 1.0),
    ("reflection_quality", 3.0),
    ("mirror_quality", 3.0),
    ("global_illumination_quality", 3.0),
    ("bvh_quality", 3.0),
];

/// A program and the twin whose code it runs with the part `reflections`
/// (not one of Full RT's own, [`DEFAULT_PARTS`]): the first 16
/// hex digits of each container's BLAKE3, as the log names programs. Both
/// are compute programs with the same root parameters; the twin reads a
/// part of what the program reads and writes the same views.
const TWINS: &[(&str, &str)] = &[
    // The reflections' ray pre-pass with a screen-space march (`CS_RayPrePass_*_SSR`) runs
    // the one without (`CS_RayPrePass_*`): every reflection ray is then traced against the
    // scene's structures, none answered from the screen. The twins bind 36 of 42, 18 of 21
    // and 19 of 24 of their programs' views (not the depth pyramid and the last frame's
    // colour) and write the same eight.
    ("7168dd781ca7efb9", "fd8393c7f4e0e3da"), // opaque
    ("edb8e66237fc38e6", "d2b169b82f67ec5b"), // alpha
    ("11276d0c8bbe180a", "049459e0c78e0d50"), // water
    // Not twins, though their views are the same: the sun's shadow traces at one ray in two,
    // four and eight pixels (`CS_RTShadowTrace32TemporalHQ_OneOver{2,4,8}RPP_Tiled`) and the
    // one at a ray a pixel (`CS_RTShadowTrace32TemporalHQ_Tiled`). A tile's place in the
    // traced shadow's storage goes by the rate its list gives it: the one-ray program run over
    // the cheaper lists' tiles leaves lit 8 x 8 blocks along every shadow edge (tried). The
    // tiles' rates are raised where they are assigned instead ([`replacements`]).
];

/// The parts of Full RT, as `PEGASUS_FULL_RT_PARTS` names them.
const PARTS: [&str; 5] = ["reflections", "shadows", "dials", "budget", "local"];

/// The parts Full RT is made of when none is named: `shadows`, `dials` and
/// `local`. Not the reflections' ray budget (by far the costliest part, with
/// no gain seen in a picture) and not the pre-passes' twins (which lose the
/// water its far reflections): see the module's text.
const DEFAULT_PARTS: [bool; 5] = [false, true, true, false, true];

/// The bits of the translator's Full RT rules (`pegasus_shader`
/// `emit/by_hash/code_full_rt.rs`) for the parts `budget` (the reflections'
/// ray budget takes no ray away) and `local` (every traced local light's
/// shadow gets a ray a pixel).
const RULES: [(usize, u32); 2] = [(3, 1), (4, 2)];

/// The parts a `PEGASUS_FULL_RT_PARTS` of `text` asks for: the ones it
/// names, in place of Full RT's own (it adds none to them). Empty or naming
/// none of them: Full RT's own.
fn chosen(text: &str) -> [bool; 5] {
    let parts = PARTS.map(|part| text.split(',').any(|p| p.trim().eq_ignore_ascii_case(part)));
    if parts == [false; 5] { DEFAULT_PARTS } else { parts }
}

/// `PEGASUS_FULL_RT_PARTS`, to run Full RT with other parts than its own
/// three: a comma list of `shadows` (our replacement programs' builds for
/// Full RT), `dials`, `local` and `budget` (the translator's rules for Full
/// RT), and `reflections` (the pre-passes' twins). The list is the whole
/// set: `shadows,dials,local,budget` is Full RT with the reflections' ray
/// budget lifted as well, `dials` the dials alone.
fn parts() -> [bool; 5] {
    static CHOSEN: OnceLock<[bool; 5]> = OnceLock::new();
    *CHOSEN.get_or_init(|| chosen(&pegasus_core::env::var("PEGASUS_FULL_RT_PARTS").unwrap_or_default()))
}

/// Whether Full RT's dials are put into the title's settings in this run.
pub fn dials() -> bool {
    on() && parts()[2]
}

/// The twin of the compute program `hash` under Full RT, if it has one and
/// Full RT is on.
pub(crate) fn twin(hash: &str, stage: &str) -> Option<&'static str> {
    if stage != "compute" || !on() {
        return None;
    }
    if !parts()[0] {
        return None;
    }
    TWINS.iter().find(|(from, _)| *from == hash).map(|(_, to)| *to)
}

/// Whether a replacement program's build for Full RT is used in place of
/// its plain one (`crate::shader_replace`; the folder's `full-rt/`). There
/// are two: the programs that sort the sun's ray-traced shadow tiles into
/// the lists of its trace rates (one ray in two, four and eight pixels)
/// give every traced tile the first, the densest the title has
/// (`shaders/replace/rt_tile_classes.hlsli`).
pub(crate) fn replacements() -> bool {
    on() && parts()[1]
}

/// A program was translated as its twin, with stretches of its code
/// replaced by the translator's rules for Full RT, or given our
/// replacement's build for Full RT.
pub(crate) fn twinned() {
    TWINNED.fetch_add(1, Relaxed);
}

/// How Full RT stands, for the settings menu: a line, empty with nothing
/// to say.
pub fn status() -> String {
    match (on(), asked()) {
        (true, true) => pegasus_core::i18n::format("status.full_rt_on", &[&TWINNED.load(Relaxed).to_string()]),
        (true, false) => pegasus_core::i18n::text("status.full_rt_off_next").to_owned(),
        (false, true) => pegasus_core::i18n::text("status.full_rt_on_next").to_owned(),
        (false, false) => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn twins_are_well_formed_and_no_twin_has_a_twin() {
        let hex = |h: &str| h.len() == 16 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        for (from, to) in TWINS {
            assert!(hex(from) && hex(to), "{from} -> {to}");
            assert_ne!(from, to);
            assert!(!TWINS.iter().any(|(f, _)| f == to), "{to} is a twin and has one");
            assert_eq!(TWINS.iter().filter(|(f, _)| f == from).count(), 1, "{from} listed twice");
        }
    }

    #[test]
    fn the_parts_and_the_translators_rule_bits_agree() {
        assert_eq!(PARTS.len(), 5);
        for (part, bit) in RULES {
            assert!(part < PARTS.len() && bit.count_ones() == 1, "{part} {bit:#x}");
            assert_eq!(RULES.iter().filter(|(p, b)| *p == part || *b == bit).count(), 1);
        }
        // With no part asked for (as a run starts) no program has a stretch replaced.
        assert_eq!(pegasus_shader::emit::full_rt_stretches(&[]), 0);
    }

    #[test]
    fn the_ray_budget_and_the_pre_pass_twins_are_not_part_of_full_rt_unless_named() {
        assert_eq!(PARTS, ["reflections", "shadows", "dials", "budget", "local"]);
        assert_eq!(DEFAULT_PARTS, [false, true, true, false, true]);
        for text in ["", " ", "none of them", ","] {
            assert_eq!(chosen(text), DEFAULT_PARTS, "{text:?}");
        }
        // The list is the whole set: Full RT with the ray budget lifted names all four.
        assert_eq!(chosen("shadows,dials,local,budget"), [false, true, true, true, true]);
        assert_eq!(chosen(" Budget "), [false, false, false, true, false]);
        assert_eq!(chosen("reflections,dials"), [true, false, true, false, false]);
        // The budget's rules are still the translator's to apply for a run that names the part.
        assert!(RULES.contains(&(3, 1)) && RULES.contains(&(4, 2)));
    }

    #[test]
    fn dials_are_listed_once() {
        for (key, _) in DIALS {
            assert_eq!(DIALS.iter().filter(|(k, _)| k == key).count(), 1, "{key}");
        }
    }
}
