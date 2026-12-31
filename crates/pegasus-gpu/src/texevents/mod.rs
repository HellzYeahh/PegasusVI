//! Host textures that follow the title's texture events.
//!
//! Two kinds of title texture are filled here rather than written by the
//! host (`crate::texture` holds those, apart from a writing lock of the
//! title's, `objects::lock_written`):
//!
//! **Placed textures** ([`registry`]). The title puts a texture in memory
//! and views it with device method 0x230. Its contents only change at a
//! title event: a view's creation (`tex_init_loaded_q`, `tex_create`), a
//! rewrite of the view at another first level, or the release of the
//! memory (a placed chunk's release, the pager's unmap, a mip handle's
//! release). At each 0x230 call ([`placed`]) the registry describes a host
//! texture holding exactly the shown levels, keyed by start address, or
//! refills the entry's own for the same description and level, and queues
//! its upload in event order. The bytes are read and detiled after the call
//! by a reader thread, or by the drain that gets there first ([`upload`]).
//! A submission puts the queued copies ahead of its lists ([`take_for_submission`],
//! `Host::texture_send`) and then makes the slots the events wrote; a slot
//! that showed the same texture at other levels keeps showing it until
//! every list that can read the slot is ordered after the new copy
//! ([`hold`]). Every host view of a registry record is the entry's texture
//! ([`lookup`]); no title memory is read for it. A release takes the entries
//! in the range out and nulls the slots showing them at the next drain.
//!
//! Mip handles (`crate::mips`) hold streamed levels outside title memory;
//! a handle's shown texture is a registry entry keyed by the handle, served
//! like any entry, its uploads and copies done by `crate::mips`. A texture
//! given to a handle before any drain sent its copies waits behind the
//! entry until one does ([`handle_shows`]). One host texture may be the
//! entry of several handles, or leave and come back under another.
//!
//! **Texture objects the title fills** ([`objects`]). Resource objects
//! created at an address, committed or in a heap, with no target, depth or
//! unordered-access flag, and textures made for views the title places over
//! such an object's memory, take their contents from the title's events:
//! filled whole at their making once an event said the memory is written,
//! and again at each event (the last Unmap after a writing lock, the video
//! player's write-back). A view of memory where such an object lies is not
//! the registry's ([`takes`]).
//!
//! Registry textures are created in the copy state and leave every drain
//! in their resting state ([`RegistryTexture::resting_state`]): shader read, plus copy source
//! for a loaded handle's. No title barrier reaches them and no list moves
//! them, except a loaded handle's texture under a title resource object
//! (`crate::resource` `at_handle`), which a list moves for a use its
//! resting state lacks and back before it closes (`HostList::own_use`).

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATES,
};

use crate::descriptor::View;

#[cfg(feature = "diagnostics")]
mod doubts;
mod hosted;
#[cfg(feature = "diagnostics")]
pub mod mips;
mod objects;
mod registry;
mod shape;
mod slots;
mod tally;
mod upload;

pub(crate) use self::hosted::{FirstNeed, RegistryTexture};
pub use self::objects::{VideoIdle, unlocking, video_skipped, video_written};
pub(crate) use self::objects::{
    bink_fullscreen_fmv_within, bink_written_within, object_created, object_made, object_mapped,
    object_released, object_told, object_unmapped,
};
#[cfg(feature = "diagnostics")]
pub(crate) use self::objects::{drawn_object, seen, serves};
pub use self::registry::unmapped;
pub(crate) use self::registry::{
    NoTexture, handle_released, handle_sent, handle_shows, left, lookup, ours, placed, placed_in,
    released, slot_writing, slot_written, slots_showing, takes,
};
#[cfg(feature = "diagnostics")]
pub(crate) use self::registry::{peek_ready, picked};
pub(crate) use self::shape::{LevelShape, handle_shape};
pub(crate) use self::slots::{
    Hold, clear_freed_held_overwrite, flips_took, freed_held, held_slots_due, hold, linger,
    linger_over, lingers_expired, not_held, not_shown, record_as_made, slot_freed, slot_made,
    slot_returning, tried, unshown,
};
pub(crate) use self::tally::count_slot_nulled;
// Types callers receive by value; kept nameable at their old paths.
#[cfg(feature = "diagnostics")]
pub(crate) use self::tally::{nulled_naming, report};
pub(crate) use self::upload::{
    DrainTake, object_uploads_waiting, promote_critical_upload, resting_shader_read,
    take_for_submission, upload_memory,
};
#[allow(unused_imports)]
pub(crate) use self::{
    objects::TitleObjectUpload, registry::RegistryAnswer, slots::LetThrough, upload::DrainedUpload,
};

/// The state registry textures rest in between drains: readable by every
/// shader stage.
const SHADER_READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0,
);

/// Diagnostics builds check uploads: an entry's bytes are hashed at its
/// upload and again, round robin, at each frame's first drain.
const fn hash_checks_on() -> bool {
    HASH_CHECKS
}
const HASH_CHECKS: bool = cfg!(feature = "diagnostics");

#[cfg(test)]
mod tests;

#[cfg(test)]
mod bink_gate_tests {
    use std::collections::BTreeSet;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::objects::{
        BINK_PLANE_ALPHA, BINK_PLANE_Y, MovieClass, bink_active_at, classify_bink_movie_planes,
        current_video_clock_ms, has_bink_alpha_plane, record_bink_writeback_clocks,
        select_luma_dims, set_bink_test_clocks,
    };
    use super::{bink_fullscreen_fmv_within, bink_written_within};

    static CLOCK_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn bink_active_at_respects_zero_and_window_bounds() {
        assert!(!bink_active_at(0, 100, 500));
        assert!(bink_active_at(100, 100, 500));
        assert!(bink_active_at(100, 600, 500));
        assert!(!bink_active_at(100, 601, 500));
    }

    #[test]
    fn tray14_census_515_clips_exact_131_suppress_384_keep_fg() {
        // Exhaustive 22 (width, height, has_alpha, count) buckets across all
        // 19 distinct resolutions in `movies.rpf` (515/515 clips, Tray 14 census).
        const CENSUS: [(u32, u32, bool, u32, MovieClass); 22] = [
            (1280, 720, false, 246, MovieClass::InWorldKeepFg),
            (1920, 1080, false, 116, MovieClass::FullscreenSuppressFg),
            (720, 1280, false, 67, MovieClass::InWorldKeepFg),
            (512, 512, true, 16, MovieClass::InWorldKeepFg),
            (2560, 1440, false, 14, MovieClass::FullscreenSuppressFg),
            (1920, 1080, true, 14, MovieClass::InWorldKeepFg),
            (1024, 1024, false, 10, MovieClass::InWorldKeepFg),
            (1024, 1024, true, 9, MovieClass::InWorldKeepFg),
            (512, 512, false, 7, MovieClass::InWorldKeepFg),
            (512, 256, false, 2, MovieClass::InWorldKeepFg),
            (2048, 558, false, 2, MovieClass::InWorldKeepFg),
            (2048, 512, false, 2, MovieClass::InWorldKeepFg),
            (1080, 1080, true, 1, MovieClass::InWorldKeepFg),
            (1024, 512, false, 1, MovieClass::InWorldKeepFg),
            (2048, 468, false, 1, MovieClass::InWorldKeepFg),
            (2048, 1024, false, 1, MovieClass::InWorldKeepFg),
            (512, 384, false, 1, MovieClass::InWorldKeepFg),
            (1407, 1600, false, 1, MovieClass::InWorldKeepFg),
            (1635, 720, false, 1, MovieClass::InWorldKeepFg),
            (1920, 850, false, 1, MovieClass::InWorldKeepFg),
            (1024, 768, false, 1, MovieClass::InWorldKeepFg),
            (3840, 2160, false, 1, MovieClass::FullscreenSuppressFg),
        ];

        let mut distinct_resolutions = BTreeSet::new();
        let mut total = 0u32;
        let mut alpha_total = 0u32;
        let mut suppress_raw = 0u32;
        let mut keep_raw = 0u32;
        let mut suppress_padded = 0u32;
        let mut keep_padded = 0u32;

        for (w, h, has_alpha, count, expected) in CENSUS {
            distinct_resolutions.insert((w, h));
            total += count;
            if has_alpha {
                alpha_total += count;
            }
            let raw_class = classify_bink_movie_planes(w, h, has_alpha);
            assert_eq!(
                raw_class, expected,
                "raw bucket ({w}x{h}, alpha={has_alpha})"
            );
            match raw_class {
                MovieClass::FullscreenSuppressFg => suppress_raw += count,
                MovieClass::InWorldKeepFg => keep_raw += count,
            }

            // Bink2 `BinkGetFrameBuffersInfo` (`RVA 0x3140`) aligns Y/A planes
            // to 32x16 for all KB2f..KB2n streams (1920x1080 -> 1920x1088).
            let ya_w = (w + 31) & !31;
            let ya_h = (h + 15) & !15;
            let padded_class = classify_bink_movie_planes(ya_w, ya_h, has_alpha);
            assert_eq!(
                padded_class, expected,
                "Bink2 YA-padded bucket ({w}x{h} -> {ya_w}x{ya_h}, alpha={has_alpha})"
            );
            match padded_class {
                MovieClass::FullscreenSuppressFg => suppress_padded += count,
                MovieClass::InWorldKeepFg => keep_padded += count,
            }
        }

        assert_eq!(distinct_resolutions.len(), 19);
        assert_eq!(total, 515);
        assert_eq!(alpha_total, 40);
        assert_eq!(suppress_raw, 131);
        assert_eq!(keep_raw, 384);
        assert_eq!(suppress_raw + keep_raw, 515);
        assert_eq!(suppress_padded, 131);
        assert_eq!(keep_padded, 384);
        assert_eq!(suppress_padded + keep_padded, 515);

        // Half-resolution chroma planes and degenerate dimensions never suppress FG.
        for (w, h) in [(0, 0), (960, 540), (960, 544), (1280, 720), (1920, 864)] {
            assert_eq!(
                classify_bink_movie_planes(w, h, false),
                MovieClass::InWorldKeepFg
            );
        }
        // Alpha wipes at QHD/UHD also stay InWorldKeepFg defensively.
        assert_eq!(
            classify_bink_movie_planes(2560, 1440, true),
            MovieClass::InWorldKeepFg
        );
        assert_eq!(
            classify_bink_movie_planes(3840, 2160, true),
            MovieClass::InWorldKeepFg
        );
    }

    #[test]
    fn alpha_plane_index_detection_matches_bink2_planeset() {
        assert_eq!(BINK_PLANE_Y, 0);
        assert_eq!(BINK_PLANE_ALPHA, 3);
        // Opaque Y/cR/cB
        assert!(!has_bink_alpha_plane(&[
            (0, 0x1000),
            (1, 0x2000),
            (2, 0x3000)
        ]));
        // Opaque Y/cR/cB/H (HDR without alpha)
        assert!(!has_bink_alpha_plane(&[
            (0, 0x1000),
            (1, 0x2000),
            (2, 0x3000),
            (4, 0x5000),
        ]));
        // Alpha-enabled Y/cR/cB/A (`BINKALPHA`, plane 3)
        assert!(has_bink_alpha_plane(&[
            (0, 0x1000),
            (1, 0x2000),
            (2, 0x3000),
            (3, 0x4000),
        ]));
        assert!(has_bink_alpha_plane(&[
            (0, 0x1000),
            (1, 0x2000),
            (2, 0x3000),
            (3, 0x4000),
            (4, 0x5000),
        ]));
        assert!(!has_bink_alpha_plane(&[]));
    }

    #[test]
    fn luma_dims_selection_prefers_live_title_object_and_fails_open() {
        // Live title object (`is_title == true`) beats stale placed view.
        assert_eq!(
            select_luma_dims(
                [(false, (1920, 1080)), (true, (1280, 720))].into_iter(),
                || None,
                || None,
            ),
            Some((1280, 720))
        );
        // Live title object without host copy (`resolve_title_fallback`) beats stale placed view.
        assert_eq!(
            select_luma_dims(
                [(false, (1920, 1080))].into_iter(),
                || Some((1280, 720)),
                || None,
            ),
            Some((1280, 720))
        );
        // Unanimous placed views (no title object) are accepted.
        assert_eq!(
            select_luma_dims(
                [(false, (1920, 1088)), (false, (1920, 1088))].into_iter(),
                || None,
                || None,
            ),
            Some((1920, 1088))
        );
        // Disagreeing placed views without a live title object fail open (`None`).
        assert_eq!(
            select_luma_dims(
                [(false, (1920, 1080)), (false, (1280, 720))].into_iter(),
                || None,
                || None,
            ),
            None
        );
        // Frame 0 placed-only texture uses single placed fallback; empty (`VIDEO_NOWHERE`) fails open.
        assert_eq!(
            select_luma_dims([].into_iter(), || None, || Some((2560, 1440))),
            Some((2560, 1440))
        );
        assert_eq!(select_luma_dims([].into_iter(), || None, || None), None);
    }

    #[test]
    fn fullscreen_fmv_clock_stays_independent_of_generic_bink_clock() {
        let any = AtomicU64::new(0);
        let fmv = AtomicU64::new(0);

        // In-world 720p TV stamps generic clock only; surgical FMV clock stays 0.
        assert_eq!(
            record_bink_writeback_clocks(&any, &fmv, 1000, Some((1280, 720)), false),
            MovieClass::InWorldKeepFg
        );
        assert_eq!(any.load(Relaxed), 1000);
        assert_eq!(fmv.load(Relaxed), 0);
        assert!(bink_active_at(any.load(Relaxed), 1100, 500));
        assert!(!bink_active_at(fmv.load(Relaxed), 1100, 500));

        // 1080p alpha HUD wipe stamps generic clock only; surgical FMV clock stays 0.
        assert_eq!(
            record_bink_writeback_clocks(&any, &fmv, 1200, Some((1920, 1088)), true),
            MovieClass::InWorldKeepFg
        );
        assert_eq!(any.load(Relaxed), 1200);
        assert_eq!(fmv.load(Relaxed), 0);

        // Unknown luma dims (`VIDEO_NOWHERE`) fails open: generic clock only.
        assert_eq!(
            record_bink_writeback_clocks(&any, &fmv, 1300, None, false),
            MovieClass::InWorldKeepFg
        );
        assert_eq!(any.load(Relaxed), 1300);
        assert_eq!(fmv.load(Relaxed), 0);

        // Opaque 1080p fullscreen FMV stamps both clocks.
        assert_eq!(
            record_bink_writeback_clocks(&any, &fmv, 2000, Some((1920, 1088)), false),
            MovieClass::FullscreenSuppressFg
        );
        assert_eq!(any.load(Relaxed), 2000);
        assert_eq!(fmv.load(Relaxed), 2000);
        assert!(bink_active_at(fmv.load(Relaxed), 2400, 500));

        // After the FMV ends, continuous in-world TVs advance `any` without re-arming `fmv`.
        assert_eq!(
            record_bink_writeback_clocks(&any, &fmv, 2600, Some((720, 1280)), false),
            MovieClass::InWorldKeepFg
        );
        assert!(bink_active_at(any.load(Relaxed), 2600, 500));
        assert!(!bink_active_at(fmv.load(Relaxed), 2600, 500));

        // Verify live `bink_written_within` vs `bink_fullscreen_fmv_within` APIs directly.
        let _guard = CLOCK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let now = current_video_clock_ms();
        let saved = set_bink_test_clocks(now, 0);
        assert!(bink_written_within(500));
        assert!(!bink_fullscreen_fmv_within(500));
        let _ = set_bink_test_clocks(now, now);
        assert!(bink_written_within(500));
        assert!(bink_fullscreen_fmv_within(500));
        let _ = set_bink_test_clocks(saved.0, saved.1);
    }
}
