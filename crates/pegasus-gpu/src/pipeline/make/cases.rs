//! The plain decisions of pipeline building: switches, thread counts, wait
//! plans, residency, and the blob-only path.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use super::super::manifest::warm_decision as decide;
use super::super::manifest::{ManifestMode, WarmChoice};
use super::resident::{
    Commit, DRAWN_FLOOR, drawn_floor_for, keeps_variant, should_pause_retention, under_floor,
};
use super::settings::*;
use super::test_support::one_shader;
use super::*;

/// A stand-in for a built host pipeline.
const HOST: &str = "host pipeline";

#[test]
fn spare_commit_never_goes_below_zero() {
    let near = Commit {
        committed: 60 << 30,
        ceiling: 64 << 30,
    };
    assert_eq!(near.spare(), 4 << 30);
    let over = Commit {
        committed: 65 << 30,
        ceiling: 64 << 30,
    };
    assert_eq!(over.spare(), 0);
}

#[test]
fn only_an_unasked_blob_only_pipeline_is_let_go() {
    let base = Arc::new(Pending::new(vec![], None));
    let variant = Pending::quad_of(&base);
    for p in [&*base, &variant] {
        p.place.store(lanes::TAKEN, Ordering::Relaxed);
        assert!(!p.let_go_if_unasked(true), "resident");
        assert!(!p.released_warm.load(Ordering::Relaxed));
        assert_eq!(p.place.load(Ordering::Relaxed), lanes::TAKEN);

        p.first_ask.store(0, Ordering::Relaxed);
        assert!(!p.let_go_if_unasked(false), "asked for");
        assert_eq!(p.place.load(Ordering::Relaxed), lanes::TAKEN);

        p.first_ask.store(NOT_ASKED, Ordering::Relaxed);
        assert!(p.let_go_if_unasked(false));
        assert!(p.released_warm.load(Ordering::Relaxed));
        assert_eq!(p.place.load(Ordering::Relaxed), lanes::IDLE);
    }
}

#[test]
fn preload_needs_a_yes_word() {
    assert!(!preload_wanted(None));
    for no in ["0", "0 ", " 0", "", " ", "off", "OFF", "false", "no"] {
        assert!(!preload_wanted(Some(no)), "{no:?}");
    }
    for yes in ["1", " 1 ", "on", "True", "yes"] {
        assert!(preload_wanted(Some(yes)), "{yes:?}");
    }
}

#[test]
fn the_flush_limit_reads_a_trimmed_number() {
    assert_eq!(flush_seconds(None), DEFAULT_FLUSH_SECONDS);
    assert_eq!(flush_seconds(Some("30")), 30);
    assert_eq!(flush_seconds(Some("30 ")), 30);
    assert_eq!(flush_seconds(Some("soon")), DEFAULT_FLUSH_SECONDS);
}

#[test]
fn drawn_retention_is_on_unless_refused_and_has_a_commit_floor() {
    for on in [None, Some(""), Some("1"), Some("on")] {
        assert!(drawn_retention_wanted(on), "{on:?}");
    }
    for off in ["0", "off", "FALSE", " no "] {
        assert!(!drawn_retention_wanted(Some(off)), "{off:?}");
    }
    assert!(under_floor(DRAWN_FLOOR - 1));
    assert!(!under_floor(DRAWN_FLOOR));
    assert!(!under_floor(16 << 30));
    assert_eq!(drawn_floor_for(None), 1 << 30);
    assert_eq!(drawn_floor_for(Some(16 << 30)), 1 << 30);
    assert_eq!(drawn_floor_for(Some(24 << 30)), 1 << 30);
    assert_eq!(drawn_floor_for(Some(32 << 30)), 1536 << 20);
    assert_eq!(drawn_floor_for(Some(64 << 30)), 1536 << 20);
    // Transient pagefile-expansion dip (585 MiB commit spare with 8 GiB free RAM) must NOT pause!
    assert!(!should_pause_retention(
        585 << 20,
        Some(8 << 30),
        1 << 30,
        false
    ));
    // Hard commit ceiling (< 256 MiB even with abundant RAM) pauses, and recovers with 512 MiB hysteresis.
    assert!(should_pause_retention(
        200 << 20,
        Some(8 << 30),
        1 << 30,
        false
    ));
    assert!(should_pause_retention(
        500 << 20,
        Some(8 << 30),
        1 << 30,
        true
    ));
    assert!(!should_pause_retention(
        768 << 20,
        Some(8 << 30),
        1 << 30,
        true
    ));
    // Constrained physical RAM (< 3 GiB) pauses below proportional 1 GiB floor and resumes at 1.5 GiB.
    assert!(should_pause_retention(
        900 << 20,
        Some(2 << 30),
        1 << 30,
        false
    ));
    assert!(should_pause_retention(
        1200 << 20,
        Some(2 << 30),
        1 << 30,
        true
    ));
    assert!(!should_pause_retention(
        1536 << 20,
        Some(2 << 30),
        1 << 30,
        true
    ));
}

#[test]
fn the_wait_budget_defaults_to_1ms_and_supports_unbounded_opt_out() {
    // Default (unset, empty, or invalid): 1 ms per-frame cold PSO wait budget.
    for default_case in [None, Some(""), Some(" "), Some("-5"), Some("invalid")] {
        assert_eq!(
            wait_budget_from(default_case),
            Some(Duration::from_millis(DEFAULT_WAIT_BUDGET_MS)),
            "{default_case:?}"
        );
    }
    // Explicit opt-out restores unbounded blocking wait.
    for off in [
        "0",
        " 0 ",
        "off",
        "OFF",
        "false",
        "no",
        "unbounded",
        "infinite",
    ] {
        assert_eq!(wait_budget_from(Some(off)), None, "{off:?}");
    }
    assert_eq!(wait_budget_from(Some("1")), Some(Duration::from_millis(1)));
    assert_eq!(wait_budget_from(Some("8")), Some(Duration::from_millis(8)));
    assert_eq!(
        wait_budget_from(Some(" 12 ")),
        Some(Duration::from_millis(12))
    );

    // Bounded drop timeout defaults to 3000 ms and supports unbounded opt-out.
    assert_eq!(
        drop_timeout_from(None),
        Some(Duration::from_millis(DEFAULT_DROP_TIMEOUT_MS))
    );
    assert_eq!(drop_timeout_from(Some("0")), None);
    assert_eq!(drop_timeout_from(Some("off")), None);
    assert_eq!(
        drop_timeout_from(Some("1500")),
        Some(Duration::from_millis(1500))
    );
    assert!(!has_drop_timed_out(
        0,
        10_000,
        Some(Duration::from_millis(3_000))
    ));
    assert!(!has_drop_timed_out(
        100,
        3_099,
        Some(Duration::from_millis(3_000))
    ));
    assert!(has_drop_timed_out(
        100,
        3_100,
        Some(Duration::from_millis(3_000))
    ));
    assert!(!has_drop_timed_out(100, 999_999, None));
}

#[test]
fn smart_prewarm_tier_filters_cold_graphics_while_preserving_compute_drawn_and_preload() {
    assert_eq!(PrewarmTier::default(), PrewarmTier::Smart);
    assert_eq!(PrewarmTier::parse(None), PrewarmTier::Smart);
    assert_eq!(PrewarmTier::parse(Some("")), PrewarmTier::Smart);
    assert_eq!(PrewarmTier::parse(Some("full")), PrewarmTier::Full);
    assert_eq!(PrewarmTier::parse(Some("SMART")), PrewarmTier::Smart);
    assert_eq!(PrewarmTier::parse(Some("fast")), PrewarmTier::Fast);
    assert_eq!(PrewarmTier::parse(Some("off")), PrewarmTier::Off);
    assert_eq!(PrewarmTier::parse(Some("0")), PrewarmTier::Off);

    // Offline preload always promotes to Full so offline warmups cover 100% of catalog.
    assert_eq!(
        effective_prewarm_tier(PrewarmTier::Smart, true),
        PrewarmTier::Full
    );
    assert_eq!(
        effective_prewarm_tier(PrewarmTier::Off, true),
        PrewarmTier::Full
    );
    assert_eq!(
        effective_prewarm_tier(PrewarmTier::Smart, false),
        PrewarmTier::Smart
    );

    // Full: queues everything.
    assert!(should_prewarm_listed(
        PrewarmTier::Full,
        false,
        false,
        false,
        false
    ));
    // Smart (default, keep_all_graphics=false): queues compute, baked/lasting, and drawn;
    // defers cold never-drawn graphics pipelines to on-demand 1 ms background compile.
    assert!(should_prewarm_listed(
        PrewarmTier::Smart,
        true,
        true,
        false,
        false
    ));
    assert!(should_prewarm_listed(
        PrewarmTier::Smart,
        false,
        true,
        false,
        false
    ));
    assert!(should_prewarm_listed(
        PrewarmTier::Smart,
        false,
        false,
        true,
        false
    ));
    assert!(!should_prewarm_listed(
        PrewarmTier::Smart,
        false,
        false,
        false,
        false
    ));
    assert!(should_prewarm_listed(
        PrewarmTier::Smart,
        false,
        false,
        false,
        true
    ));
    // Fast: queues only compute and baked/lasting pipelines.
    assert!(should_prewarm_listed(
        PrewarmTier::Fast,
        true,
        true,
        false,
        false
    ));
    assert!(should_prewarm_listed(
        PrewarmTier::Fast,
        false,
        true,
        false,
        false
    ));
    assert!(!should_prewarm_listed(
        PrewarmTier::Fast,
        false,
        false,
        true,
        false
    ));
    // Off: queues nothing from startup catalog.
    assert!(!should_prewarm_listed(
        PrewarmTier::Off,
        true,
        true,
        true,
        true
    ));

    // Default keep_graphics_pipelines residency is false (drawn-only residency).
    assert!(!resident::keep_all_graphics());
}

#[test]
fn variants_skip_a_budget_and_a_lost_draw_ends_capping() {
    let cap = Some(Duration::from_millis(8));
    for loss_lasts in [false, true] {
        for variant in [false, true] {
            for lost in [false, true] {
                assert_eq!(
                    plan_wait(loss_lasts, variant, lost, None, true),
                    WaitPlan::Usual
                );
            }
        }
    }
    assert_eq!(plan_wait(true, false, false, cap, true), WaitPlan::Usual);
    assert_eq!(plan_wait(true, true, false, cap, true), WaitPlan::Usual);
    assert_eq!(plan_wait(false, true, false, cap, true), WaitPlan::NoWait);
    assert_eq!(plan_wait(false, true, true, cap, true), WaitPlan::NoWait);
    assert_eq!(
        plan_wait(false, false, false, cap, true),
        WaitPlan::Capped(Duration::from_millis(8))
    );
    assert_eq!(plan_wait(false, false, true, cap, true), WaitPlan::Usual);
}

#[test]
fn variants_are_waited_for_by_default_and_allow_explicit_opt_out() {
    // Default (unset) and yes/non-no values wait for quad mask variants.
    for on in [
        None,
        Some(""),
        Some("1"),
        Some("on"),
        Some("true"),
        Some("yes"),
    ] {
        assert!(quad_variants_waited_from(on), "{on:?}");
    }
    for off in ["0", "off", "FALSE", " no "] {
        assert!(!quad_variants_waited_from(Some(off)), "{off:?}");
    }

    // With default settings (no wait budget, quad variant wait enabled),
    // both primary and quad mask pipelines take unconditional WaitPlan::Usual.
    let default_quad_wait = quad_variants_waited_from(None);
    assert!(default_quad_wait);
    for loss_lasts in [false, true] {
        for variant in [false, true] {
            for lost in [false, true] {
                assert_eq!(
                    plan_wait(loss_lasts, variant, lost, None, default_quad_wait),
                    WaitPlan::Usual
                );
            }
        }
    }

    // Explicit opt-out (`PEGASUS_QUAD_VARIANT_WAIT=0`) still skips waiting for
    // non-lasting quad variants while keeping loss_lasts variants on WaitPlan::Usual.
    let cap = Some(Duration::from_millis(8));
    for budget in [None, cap] {
        for lost in [false, true] {
            assert_eq!(
                plan_wait(false, true, lost, budget, false),
                WaitPlan::NoWait
            );
            assert_eq!(plan_wait(true, true, lost, budget, false), WaitPlan::Usual);
        }
    }
    assert_eq!(plan_wait(false, false, false, None, false), WaitPlan::Usual);
    assert_eq!(plan_wait(true, false, false, None, false), WaitPlan::Usual);
    assert_eq!(
        plan_wait(false, false, false, cap, false),
        WaitPlan::Capped(Duration::from_millis(8))
    );
}

#[test]
fn wait_as_planned_caps_cold_graphics_to_1ms_and_waits_for_unbounded_or_timed_out() {
    // Default 1 ms budget defers a slow cold graphics PSO cleanly without blocking for 30 ms.
    let slow_gfx = one_shader("pixel", "cold_gfx_capped_1ms", 8);
    slow_gfx.place.store(lanes::TAKEN, Ordering::Relaxed);
    let t0 = std::time::Instant::now();
    wait_as_planned_with(
        &slow_gfx,
        10,
        Some(Duration::from_millis(1)),
        Some(Duration::from_millis(3_000)),
        true,
    );
    assert!(
        t0.elapsed() < Duration::from_millis(50),
        "1 ms capped wait must return promptly while background worker compiles"
    );
    assert!(slow_gfx.built.get().is_none());
    assert_ne!(slow_gfx.first_drop_ms.load(Ordering::Relaxed), 0);

    // Explicit unbounded opt-out (`per_frame_cap = None`) still waits unconditionally for quad variants.
    let base = one_shader("pixel", "quad_base_unbounded", 8);
    let variant = Arc::new(Pending::quad_of(&base));
    variant.place.store(lanes::TAKEN, Ordering::Relaxed);

    let worker_v = Arc::clone(&variant);
    let builder = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        let _ = worker_v.built.set(None);
        announce_built();
    });

    wait_as_planned_with(&variant, 1, None, Some(Duration::from_millis(3_000)), true);
    builder.join().expect("builder thread panicked");
    assert!(
        variant.built.get().is_some(),
        "unbounded opt-out must wait for quad mask variants to finish compiling"
    );
}

#[test]
fn steady_threads_follow_processors_within_memory() {
    let cases = [
        (12, Some(31), 9),
        (12, Some(32), 9),
        (24, Some(31), 12),
        (12, Some(15), 4),
        (12, Some(23), 6),
        (12, Some(63), 9),
        (12, None, 8),
        (32, Some(63), 16),
        (32, Some(127), 24),
        (64, Some(255), 24),
        (1, Some(7), 2),
        (4, Some(127), 3),
    ];
    for (logical, ram, expected) in cases {
        assert_eq!(steady_threads(logical, ram), expected, "{logical} {ram:?}");
    }
}

#[test]
fn the_hold_adds_threads_up_to_memory_and_they_retire_after() {
    let cases = [
        (12, Some(31), 12),
        (12, Some(15), 4),
        (12, Some(23), 6),
        (16, Some(31), 12),
        (32, Some(63), 16),
        (64, Some(255), 24),
        (1, None, 2),
    ];
    for (logical, ram, expected) in cases {
        assert_eq!(hold_threads(logical, ram), expected, "{logical} {ram:?}");
    }
    for (threads, memory) in [
        (1, None),
        (4, Some(7)),
        (12, Some(31)),
        (32, Some(127)),
        (128, Some(15)),
    ] {
        assert!(
            hold_threads(threads, memory) >= steady_threads(threads, memory),
            "{threads} {memory:?}"
        );
    }
    assert!(!retires(8, 9, false));
    assert!(!retires(9, 9, true));
    assert!(retires(9, 9, false));
    assert!(retires(11, 9, false));
}

#[test]
fn hold_priority_is_normal_only_when_asked() {
    assert!(normal_priority_in_hold(Some("normal")));
    assert!(normal_priority_in_hold(Some(" 1 ")));
    assert!(
        !normal_priority_in_hold(Some("other")),
        "default: below normal"
    );
    assert!(!normal_priority_in_hold(Some("Below")));
    assert!(!normal_priority_in_hold(None), "default: below normal");

    assert!(wants_normal_priority(true, true));
    assert!(!wants_normal_priority(false, true));
    assert!(!wants_normal_priority(true, false));
    assert!(!wants_normal_priority(false, false));
}

#[test]
fn a_preload_exits_once_the_writer_is_empty_or_time_is_up() {
    let secs = Duration::from_secs;
    assert!(!writer_drained(5, secs(0), secs(120)));
    assert!(!writer_drained(5, secs(119), secs(120)));
    assert!(writer_drained(5, secs(120), secs(120)));
    assert!(!writer_drained(0, Duration::from_millis(500), secs(120)));
    assert!(writer_drained(0, secs(1), secs(120)));
    assert!(writer_drained(0, secs(0), secs(0)));
}

#[test]
fn variants_stay_only_while_commit_allows() {
    assert!(keeps_variant(true, false));
    // Low commit headroom pauses their retention, as for drawn pipelines.
    assert!(!keeps_variant(true, true));
    assert!(!keeps_variant(false, false));
    assert!(!keeps_variant(false, true));
}

/// The manifest passes a pipeline over for its blob (blob-only decided
/// while nobody asked); a draw asking before the release makes the release
/// refuse, and it is built rather than left unbuilt for that draw.
#[test]
fn a_draw_asking_meanwhile_turns_a_pass_into_a_build() {
    let p = one_shader("pixel", "warm", 10);
    let blob_only = p.blob_only(false);
    assert!(blob_only);
    let skips = decide(ManifestMode::On, blob_only, true, true) == WarmChoice::Skip;
    assert!(skips);
    // A draw asks after the decision (`ready`).
    p.first_ask.store(3, Ordering::Relaxed);
    let outcome = settle_warm(
        skips,
        || panic!("a pipeline the manifest skipped was described"),
        || p.let_go_if_unasked(false),
        || Some(HOST),
    );
    assert_eq!(outcome, Settled::Done(Some(HOST)));
    assert!(!p.released_warm.load(Ordering::Relaxed), "not released");

    // Nobody asked: released, nothing built.
    let q = one_shader("pixel", "warm unasked", 10);
    let outcome = settle_warm(
        true,
        || panic!("undescribed"),
        || q.let_go_if_unasked(false),
        || -> Option<&str> { panic!("not built") },
    );
    assert_eq!(outcome, Settled::LetGo);
    assert!(q.released_warm.load(Ordering::Relaxed));
    assert_eq!(q.place.load(Ordering::Relaxed), lanes::IDLE);

    // The same when the blob on disk, not the manifest, caused the pass.
    let r = one_shader("pixel", "on disk", 10);
    let outcome = settle_warm(
        false,
        || {
            r.first_ask.store(4, Ordering::Relaxed);
            (None::<&str>, true)
        },
        || r.let_go_if_unasked(false),
        || Some(HOST),
    );
    assert_eq!(outcome, Settled::Done(Some(HOST)));
    // Built or refused without a pass: as described.
    assert_eq!(
        settle_warm(
            false,
            || (Some(1), false),
            || panic!("no release"),
            || panic!("no rebuild")
        ),
        Settled::Done(Some(1))
    );
    assert_eq!(
        settle_warm(
            false,
            || (None::<u8>, false),
            || panic!("no release"),
            || panic!("no rebuild")
        ),
        Settled::Done(None)
    );
}

/// A pass counts as one (and as a manifest skips if the manifest passed it)
/// only once released; refused because a draw asked, it counts as built.
#[test]
fn a_pass_is_counted_only_when_released() {
    for (skips, released, want) in [
        (true, true, (true, true)),
        (false, true, (true, false)),
        (true, false, (false, false)),
        (false, false, (false, false)),
    ] {
        assert_eq!(
            pass_counts(skips, released),
            want,
            "skips={skips} released={released}"
        );
    }
    let p = one_shader("pixel", "refused then built", 10);
    p.first_ask.store(1, Ordering::Relaxed);
    assert_eq!(
        settle_warm(
            true,
            || panic!("undescribed"),
            || p.let_go_if_unasked(false),
            || Some(1)
        ),
        Settled::Done(Some(1))
    );
}

/// A resident pipeline is never blob-only, so the manifest never passes it
/// over; with retention off it can be.
#[test]
fn the_manifest_never_passes_over_a_resident_pipeline() {
    let p = one_shader("pixel", "kept resident", 10);
    assert!(!p.blob_only(true));
    for switch in [ManifestMode::Off, ManifestMode::On, ManifestMode::Verify] {
        assert_eq!(
            decide(switch, p.blob_only(true), true, true),
            WarmChoice::Build,
            "{switch:?}"
        );
    }
    assert!(p.blob_only(false));
    assert_eq!(
        decide(ManifestMode::On, p.blob_only(false), true, true),
        WarmChoice::Skip
    );
}

#[test]
fn no_pipeline_including_glass_prepass_is_silently_skipped_by_default() {
    let glass = one_shader("pixel", "cad3ecfdcdcf2a7d", 16);
    assert_eq!(
        never_built(glass.prepare_stages()),
        None,
        "cad3ecfdcdcf2a7d must not be silently skipped on any GPU vendor by default"
    );
    assert_eq!(glass.prepare_exclusion(), None);

    let upper = one_shader("pixel", "CAD3ECFDCDCF2A7D", 16);
    assert_eq!(never_built(upper.prepare_stages()), None);
}
