//! `PresentX`: the title's frame shown in our window.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::framewaits::{self, Call};
use crate::object::{HRESULT, S_OK, This};
use crate::planes::classify_planes;
use crate::submitzones::{self, Place};
#[cfg(feature = "diagnostics")]
use crate::{copystat, passrec};
use crate::{reflex, resource};
use pegasus_tracy as tracy;

/// The bytes of one plane description.
const PLANE_BYTES: usize = 72;

/// One plane of a present as the title fills it (72 bytes, from
/// `frame_submit_thread_main`; `D3D12XBOX_PRESENT_PLANE_PARAMETERS` in the GDK's
/// `gen9/d3d12_xs.h`): the frame token, the plane's resources, the part of each
/// shown and where it goes on the screen, and its colour space (a
/// `DXGI_COLOR_SPACE_TYPE` at 0x28). The title shows one resource whole over the
/// whole screen (`crate::planes`), so only the count, the resources and the colour
/// space are read.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    _source_rect: *const u8,
    _screen_rect: *const u8,
    color_space: u32,
    _unread: [u32; 7],
}
const _: () = assert!(size_of::<Plane>() == PLANE_BYTES);
const _: () = assert!(std::mem::offset_of!(Plane, color_space) == 0x28);

impl Plane {
    /// The plane's first resource, if it names any.
    fn first(&self) -> Option<This> {
        if self.count == 0 || self.resources.is_null() {
            return None;
        }
        // SAFETY: the plane lists `count` resources.
        let res = unsafe { *self.resources };
        (!res.is_null()).then_some(res)
    }
}

/// How many frames have been presented.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Called after each present, on the presenting thread, once the host's
/// Present has returned. The input module uses it to time a change of pad
/// state to the presents that follow it.
static AFTER_PRESENT: OnceLock<fn()> = OnceLock::new();

/// Sets what runs after each present (the first call wins).
pub fn on_present(then: fn()) {
    let _ = AFTER_PRESENT.set(then);
}

/// How many frames have been presented.
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// `PresentX`: shows each plane's first resource in our window, the planes
/// after the first laid over it (`crate::planes`).
///
/// shortcut: each plane is shown whole over the whole window, whatever part
/// and placement its parameters give, and its source is expected in the
/// common state.
///
/// Before anything is shown, every queue's line is sent: first as far as its
/// waits allow, then the rest, past waits not met. On the console a queue at
/// a wait stays there, and a present posted behind it on that queue waits
/// with it. The one wait the title leaves to timing is its CPU gate: the
/// frame's graphics lists wait on the card for a word a write-back job
/// stores, and nothing on the title's CPU waits for that job before it posts
/// the present. Doing that faithfully would mean holding the present in the
/// line too and showing it from another thread once the line gets there.
/// The log shows when the forced pass passes a wait: "a present found a
/// queue waiting for a memory value" (the first 16) and "a present found a
/// submission still waiting" (once).
pub(super) extern "system" fn present(
    _: This,
    planes: u32,
    plane_list: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    tracy::title_thread_name("title: presents");
    let _zone = submitzones::enter(Place::Present);
    let _timing = framewaits::call(Call::Present);
    #[cfg(feature = "diagnostics")]
    {
        copystat::present_begins();
        passrec::present_begins();
    }
    super::line::release_at_present(crate::host::sending_ahead());
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    if cfg!(feature = "diagnostics") && frame.is_power_of_two() {
        draw_counts(frame);
    }
    crate::capture::frame_drew(frame, crate::draw::drawn());
    #[cfg(feature = "diagnostics")]
    if crate::capture::listed(frame) {
        crate::capture::dump_targets(frame);
    }
    if planes > 0 && !plane_list.is_null() {
        // SAFETY: the title passes `planes` live plane descriptions.
        let slice = unsafe { std::slice::from_raw_parts(plane_list, planes as usize) };
        let raw_planes: Vec<(Option<This>, u32)> = slice
            .iter()
            .map(|plane| (plane.first(), plane.color_space))
            .collect();
        let ordered = classify_planes(&raw_planes, crate::hdr::title_hdr_enabled());
        static SAID_HDR_SWAP: AtomicBool = AtomicBool::new(false);
        if ordered.hdr_swapped && !SAID_HDR_SWAP.swap(true, Ordering::Relaxed) {
            tracing::info!(
                subsystem = crate::hdr::HDR_IDENTITY,
                world_space = ordered.world.map_or(-1i64, |(_, cs)| i64::from(cs)),
                ui_space = ordered
                    .overlays
                    .first()
                    .map_or(-1i64, |&(_, cs)| i64::from(cs)),
                "present: normalized Xbox HDR two-plane order (plane 0 UI over plane 1 scene)"
            );
        }
        // Publish normalized logical `(world, ui)` color spaces to the compositor.
        crate::planes::note_plane_spaces(
            ordered.world.map(|(_, cs)| cs),
            ordered.overlays.first().map(|&(_, cs)| cs),
        );
        let world_pic = ordered
            .world
            .and_then(|(main, _)| resource::host_side(main).map(|(picture, _)| (main, picture)));
        let layered: Vec<_> = ordered
            .overlays
            .iter()
            .filter_map(|&(res, _)| resource::host_copy(res))
            .collect();
        if (world_pic.is_some() || !layered.is_empty())
            && let Some(device) = crate::host::host()
        {
            #[cfg(feature = "diagnostics")]
            if let Some((main, picture)) = &world_pic
                && crate::capture::listed(frame)
            {
                tracing::debug!(frame, resource = ?main, layouts = ?picture.barrier_ranges(), "present: the picture of a captured frame");
            }
            // Every submission queued for the submit thread reaches the D3D12
            // queue before Reflex marks the end of the frame's submissions.
            crate::pegasus_submit::drain();
            let latency_mark = reflex::present_begin();
            let shown =
                device.present(world_pic.as_ref().map(|(_, p)| p.as_ref()), &layered, frame);
            reflex::present_end(latency_mark);
            #[cfg(feature = "diagnostics")]
            {
                let primary_res = world_pic
                    .as_ref()
                    .map(|(main, _)| *main)
                    .or_else(|| ordered.overlays.first().map(|&(res, _)| res))
                    .unwrap_or(std::ptr::null());
                note_black_frame(frame, primary_res, shown);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = shown;
        }
    }
    #[cfg(feature = "diagnostics")]
    passrec::presented(frame);
    if let Some(&then) = AFTER_PRESENT.get() {
        then();
    }
    crate::diag_snapshot::on_present_completed(frame);
    // The profiler's frame runs from one present to the next.
    tracy::frame_mark();
    S_OK
}

/// Diagnostics, every power-of-two frame: draws and dispatches recorded and
/// run since the last such line, and later the shader cache's counts.
fn draw_counts(frame: u64) {
    let (draws, dispatches) = crate::list::take_counts();
    static LAST_DRAWN: AtomicU64 = AtomicU64::new(0);
    static LAST_DISPATCHED: AtomicU64 = AtomicU64::new(0);
    let delta = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
    let drawn = delta(&LAST_DRAWN, crate::draw::drawn());
    let dispatched = delta(&LAST_DISPATCHED, crate::draw::dispatched());
    tracing::debug!(
        frame,
        draws,
        drawn,
        dispatches,
        dispatched,
        "present: draws and dispatches recorded since the last line, and how many ran on the host"
    );
    if frame >= 256 {
        let (hits, misses) = crate::shader_cache::counts();
        tracing::debug!(
            hits,
            misses,
            "shaders: found in the cache and translated, so far"
        );
    }
}

/// Diagnostics: a black frame shown after one that was not, with what was
/// shown and the draws since; and six frames later the levels again, to
/// tell a fade from a single dropped frame.
#[cfg(feature = "diagnostics")]
fn note_black_frame(frame: u64, main: This, shown: Option<bool>) {
    /// The last frame's blackness, the draw count then, and black frames so far.
    static BEFORE: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    static RECHECK_AT: AtomicU64 = AtomicU64::new(0);
    let mut before = super::line::lock(&BEFORE);
    let drawn_so_far = crate::draw::drawn();
    let black = shown == Some(true);
    let this_frame = crate::draw::take_frame();
    let (was_black, drawn_then, mut black_frames) = *before;
    if black && !was_black {
        black_frames += 1;
        tracing::debug!(
            frame,
            resource = ?main,
            draws = drawn_so_far - drawn_then,
            copied = shown.is_some(),
            black_frames,
            levels = ?crate::capture::recent_levels(),
            "present: a black frame after one that was not"
        );
        for draw in this_frame {
            tracing::trace!("present: black frame {frame}, draw {draw}");
        }
        RECHECK_AT.store(frame + 6, Ordering::Relaxed);
    }
    if RECHECK_AT.load(Ordering::Relaxed) == frame {
        tracing::debug!(frame, levels = ?crate::capture::recent_levels(), "present: the levels six frames after a black frame");
    }
    *before = (black, drawn_so_far, black_frames);
}

#[cfg(test)]
mod present_plane_order_tests {
    use crate::object::This;
    use crate::planes::{OrderedPlanes, classify_planes, hdr_planes_swapped};

    const SDR_709: u32 = 0; // DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
    const SCRGB_LIN: u32 = 1; // DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
    const PQ_2020: u32 = 12; // DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020

    fn fake_res(tag: usize) -> This {
        tag as This
    }

    #[test]
    fn sdr_two_plane_keeps_world_then_ui() {
        let world = fake_res(0x1000);
        let ui = fake_res(0x2000);
        assert!(!hdr_planes_swapped(
            (Some(world), SDR_709),
            (Some(ui), SDR_709),
            false
        ));
        assert_eq!(
            classify_planes(&[(Some(world), SDR_709), (Some(ui), SDR_709)], false),
            OrderedPlanes {
                world: Some((world, SDR_709)),
                overlays: vec![(ui, SDR_709)],
                hdr_swapped: false,
            }
        );
    }

    #[test]
    fn hdr_two_plane_unswaps_plane0_ui_and_plane1_world() {
        let ui = fake_res(0x2000);
        let world = fake_res(0x1000);
        // Retail GTA VI HDR separate-UI path: plane[0] = 4K SDR UI, plane[1] = 1440p PQ world.
        assert!(hdr_planes_swapped(
            (Some(ui), SDR_709),
            (Some(world), PQ_2020),
            true
        ));
        assert_eq!(
            classify_planes(&[(Some(ui), SDR_709), (Some(world), PQ_2020)], true),
            OrderedPlanes {
                world: Some((world, PQ_2020)),
                overlays: vec![(ui, SDR_709)],
                hdr_swapped: true,
            }
        );
        // Self-describing PQ on plane[1] still unswaps even before HDR latch is set.
        assert_eq!(
            classify_planes(&[(Some(ui), SDR_709), (Some(world), PQ_2020)], false),
            OrderedPlanes {
                world: Some((world, PQ_2020)),
                overlays: vec![(ui, SDR_709)],
                hdr_swapped: true,
            }
        );
        // scRGB HDR on plane[1] also unswaps cleanly.
        assert_eq!(
            classify_planes(&[(Some(ui), SDR_709), (Some(world), SCRGB_LIN)], false),
            OrderedPlanes {
                world: Some((world, SCRGB_LIN)),
                overlays: vec![(ui, SDR_709)],
                hdr_swapped: true,
            }
        );
        // Both planes PQ (or both SDR) while title HDR mode is enabled still honors GDKX HDR order.
        assert_eq!(
            classify_planes(&[(Some(ui), PQ_2020), (Some(world), PQ_2020)], true),
            OrderedPlanes {
                world: Some((world, PQ_2020)),
                overlays: vec![(ui, PQ_2020)],
                hdr_swapped: true,
            }
        );
        assert_eq!(
            classify_planes(&[(Some(ui), SDR_709), (Some(world), SDR_709)], true),
            OrderedPlanes {
                world: Some((world, SDR_709)),
                overlays: vec![(ui, SDR_709)],
                hdr_swapped: true,
            }
        );
    }

    #[test]
    fn ui_only_and_empty_present_frames_never_drop_active_ui() {
        let ui = fake_res(0x2000);
        let world = fake_res(0x1000);
        // SDR UI-only (plane[0] empty, plane[1] UI).
        assert_eq!(
            classify_planes(&[(None, SDR_709), (Some(ui), SDR_709)], false),
            OrderedPlanes {
                world: None,
                overlays: vec![(ui, SDR_709)],
                hdr_swapped: false,
            }
        );
        // HDR UI-only (plane[0] UI, plane[1] empty).
        assert_eq!(
            classify_planes(&[(Some(ui), SDR_709), (None, 0)], true),
            OrderedPlanes {
                world: None,
                overlays: vec![(ui, SDR_709)],
                hdr_swapped: true,
            }
        );
        // Single plane and zero planes.
        assert_eq!(
            classify_planes(&[(Some(world), PQ_2020)], true),
            OrderedPlanes {
                world: Some((world, PQ_2020)),
                overlays: vec![],
                hdr_swapped: false,
            }
        );
        assert_eq!(
            classify_planes::<This>(&[], false),
            OrderedPlanes {
                world: None,
                overlays: vec![],
                hdr_swapped: false,
            }
        );
    }
}
