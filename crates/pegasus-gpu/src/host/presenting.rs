//! Showing the title's frames: the swap chain, made for the title's window and remade when the
//! window or the picture changes, and each present's list (copy or draw the planes into the back
//! buffer, the layer's panel, a capture) followed by `Present`.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::CloseHandle;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObjectEx};

use super::*;
use crate::dlssfg::xess;
use crate::{cardzones, dlssfg};

/// Only a pre-Present failure may consume the single native fallback.
/// An outstanding owner forbids any replacement on the same window.
fn with_native_retry(
    mut attempt: impl FnMut(&mut bool) -> Option<bool>,
    blocked: impl FnOnce() -> bool,
) -> Option<bool> {
    let mut retry = false;
    let first = attempt(&mut retry);
    if first.is_none() && retry && !blocked() {
        retry = false;
        return attempt(&mut retry);
    }
    first
}

/// A title texture's host copy.
type HostTexture = crate::resource::HostTexture;

/// Upper bound (ms) on waiting for a previous frame's `MAIN` GPU fence inside `Host::present`,
/// avoiding an indefinite stall if a TDR / device-removed fault occurs mid-frame.
const PRESENT_FENCE_WAIT_MS: u32 = 2_000;

/// Upper bound (ms) on waiting for the DXGI frame-latency waitable handle when the window is
/// visible and not minimized.
const WAITABLE_OBJECT_TIMEOUT_MS: u32 = 100;

/// Bounded FIFO of GPU completion fence values for frames already handed to the presentation
/// queue. Keeps CPU submission locked within `max_in_flight` GPU frames without starving the
/// card between consecutive frames.
#[derive(Default)]
struct PresentFencePacer {
    in_flight: VecDeque<u64>,
}

impl PresentFencePacer {
    fn prune(&mut self, completed: u64) {
        while self.in_flight.front().is_some_and(|&f| f <= completed) {
            self.in_flight.pop_front();
        }
    }

    /// Returns the `MAIN` GPU fence value the caller must wait for before presenting the next
    /// frame, or `None` when fewer than `max_in_flight` frames remain in flight (or when
    /// `max_in_flight == 0` disables fence pacing).
    fn fence_to_wait(&mut self, max_in_flight: usize, completed: u64) -> Option<u64> {
        self.prune(completed);
        if max_in_flight == 0 || self.in_flight.len() < max_in_flight {
            return None;
        }
        let target_idx = self.in_flight.len() - max_in_flight;
        self.in_flight.get(target_idx).copied()
    }

    /// Records the `MAIN` GPU fence value for a frame just handed to presentation.
    fn record_submitted(&mut self, fence: u64, completed: u64) {
        self.prune(completed);
        if fence == 0 {
            return;
        }
        if self.in_flight.back().is_some_and(|&last| last >= fence) {
            return;
        }
        while self.in_flight.len() >= 8 {
            self.in_flight.pop_front();
        }
        self.in_flight.push_back(fence);
    }

    fn clear(&mut self) {
        self.in_flight.clear();
    }
}

/// Parses `PEGASUS_MAX_FRAMES_IN_FLIGHT` (default `1`, clamped to `0..=3`; `0` disables
/// per-frame GPU completion fence pacing).
fn parse_max_frames_in_flight(raw: Option<&str>) -> usize {
    match raw.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(v) => v.min(3),
        None => 1,
    }
}

/// Maximum GPU frames allowed in flight behind `Present` before the render thread waits for
/// the oldest in-flight frame's `MAIN` completion fence.
fn max_frames_in_flight() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_MAX_FRAMES_IN_FLIGHT").ok();
        let val = parse_max_frames_in_flight(raw.as_deref());
        tracing::info!(
            max_frames_in_flight = val,
            "present: GPU fence frame pacing configured"
        );
        val
    })
}

/// The swap chain and what presenting into it needs.
pub(super) struct Presenter {
    // Field order matters. Release the last proxy reference before destroying
    // XeSS-FG, which in turn must be destroyed before XeLL and the DLLs.
    swap_chain: IDXGISwapChain3,
    xess: Option<xess::Session>,
    /// Waitable frame-latency handle returned by `GetFrameLatencyWaitableObject`, when the swap
    /// chain was created with `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT`.
    latency_waitable: Option<HANDLE>,
    /// Dedicated auto-reset Win32 event used for pacing against `Host::fences[MAIN]`.
    present_fence_event: Option<HANDLE>,
    /// In-flight `MAIN` GPU fences for non-FG presents.
    present_fences: PresentFencePacer,
    /// In-flight native `MAIN` GPU fences for FG presents (prevents CPU bursts into `dlssfg`).
    fg_render_fences: PresentFencePacer,
    /// The buffers' size and format.
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    /// The list of a present that is waited for.
    copy: HostList,
    /// With presents sent ahead ([`sending_ahead`]): one list per present in the air, each with the
    /// submission it last went out as. A list is used again once that one has finished.
    ahead: Vec<(HostList, u64)>,
    window: HWND,
    meter: Meter,
}

impl Drop for Presenter {
    fn drop(&mut self) {
        if let Some(handle) = self.latency_waitable.take() {
            // SAFETY: valid DXGI waitable latency handle owned by this Presenter.
            let _ = unsafe { CloseHandle(handle) };
        }
        if let Some(event) = self.present_fence_event.take() {
            // SAFETY: valid Win32 event handle owned by this Presenter.
            let _ = unsafe { CloseHandle(event) };
        }
    }
}

/// What [`SHOWN_IN`] holds while no swap chain shows in a window.
const NO_WINDOW: usize = 0;

/// Whether an on/off environment switch's text means on.
fn switch_on(text: &str) -> bool {
    let word = text.trim().to_ascii_lowercase();
    ["1", "on", "true"].contains(&word.as_str())
}

/// Whether `PEGASUS_DISPLAY_MODE` (trimmed, lower case) asks for borderless full screen.
fn asks_borderless(mode: &str) -> bool {
    const BORDERLESS: [&str; 5] = [
        "borderless",
        "borderless-fullscreen",
        "borderless_fullscreen",
        "fullscreen",
        "exclusive",
    ];
    BORDERLESS.contains(&mode)
}

/// Whether the swap-chain presenter should post `WM_APP_BORDERLESS` to the window thread.
/// Hidden windows (`PEGASUS_HIDDEN_WINDOW=1`) never enter borderless mode so `toggle_borderless`
/// cannot call `SetWindowPos(..., HWND_TOPMOST, ...)`.
fn should_post_borderless(hidden: bool, mode: &str) -> bool {
    !hidden && asks_borderless(mode)
}

/// Whether a swap chain of `width` by `height` is larger than the monitor `screen` in either
/// direction.
fn exceeds_monitor(width: u32, height: u32, screen: RECT) -> bool {
    let screen_width = (screen.right - screen.left).max(0) as u32;
    let screen_height = (screen.bottom - screen.top).max(0) as u32;
    width > screen_width || height > screen_height
}

/// Whether resizing an existing swap chain requires full retirement & recreation instead of
/// `ResizeBuffers`: DXGI forbids dropping `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING` during resize,
/// and presenting a tearing-enabled swap chain larger than its monitor (e.g. `2560x1440` boot
/// plane growing to `3840x2160` separate UI on a `2560x1440` monitor) blanks the display.
fn needs_recreate_for_oversize(
    dims_changed: bool,
    tearing_active: bool,
    now_too_big: bool,
) -> bool {
    dims_changed && tearing_active && now_too_big
}

/// Keep one ordered plane list for FG and the native path. Only the largest dimensions
/// are needed after this walk, even when they come from different planes.
fn picture_planes<T>(
    first: (u32, u32),
    over: impl Iterator<Item = (T, (u32, u32))>,
) -> ((u32, u32), Vec<T>) {
    let mut size = first;
    let mut laid = Vec::new();
    for (plane, (width, height)) in over {
        size.0 = size.0.max(width);
        size.1 = size.1.max(height);
        laid.push(plane);
    }
    (size, laid)
}

/// Chooses the host swap-chain buffer format for a present.
/// When a world plane is present its swap-compatible format drives the chain. On UI-only
/// frames (`world_fmt == None`), keep `R10G10B10A2_UNORM` while title HDR mode is enabled
/// so HDR10 displays never mode-bounce to SDR during startup, menus, or loading screens.
fn select_present_format(
    world_fmt: Option<DXGI_FORMAT>,
    first_overlay_fmt: Option<DXGI_FORMAT>,
    title_hdr_enabled: bool,
) -> Option<DXGI_FORMAT> {
    match (world_fmt, first_overlay_fmt) {
        (Some(wf), _) => Some(wf),
        (None, Some(_)) if title_hdr_enabled => Some(DXGI_FORMAT_R10G10B10A2_UNORM),
        (None, Some(of)) => Some(of),
        (None, None) => None,
    }
}

/// For presents sent ahead: how many of the lists' last submissions are still in the air
/// (after `finished`), and the first list free to use again, if any.
fn ahead_free(last_sent: impl Iterator<Item = u64>, finished: u64) -> (u64, Option<usize>) {
    let mut in_air = 0;
    let mut free = None;
    for (index, sent) in last_sent.enumerate() {
        if sent > finished {
            in_air += 1;
        } else if free.is_none() {
            free = Some(index);
        }
    }
    (in_air, free)
}

/// Whether `PEGASUS_HITCH_LOG` is on: then each frame whose interval is 36 ms or longer gets a
/// line with where the present's time went. Read once.
fn hitch_lines_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_HITCH_LOG")
            .ok()
            .is_some_and(|text| switch_on(&text))
    })
}

/// The planes laid over the first, each with the format the window reads it in; a plane in a
/// format no swap chain shows is left out (said once).
fn presentable_planes(
    over: &[std::sync::Arc<HostTexture>],
) -> impl Iterator<Item = (dlssfg::Over<'_>, (u32, u32))> {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    over.iter().filter_map(|held_plane| {
        // SAFETY: the plane's texture is alive.
        let plane_desc = unsafe { held_plane.texture.GetDesc() };
        match swap_format(plane_desc.Format) {
            Some(read_as) => Some((
                (held_plane.as_ref(), read_as),
                (plane_desc.Width as u32, plane_desc.Height),
            )),
            None => {
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        format = plane_desc.Format.0,
                        "present: a plane in this format is left out (said once)"
                    );
                }
                None
            }
        }
    })
}

/// Per-window present breakdown counters in microseconds (recorded only when `PEGASUS_CARD_TIMES=1`):
/// `[0] = pegasus_submit::drain, [1] = fence/waitable pace, [2] = execute_own/execute, [3] = DXGI Present`.
static PRESENT_BREAKDOWN_US: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

pub(crate) fn report_present_breakdown(denom: f64) {
    if denom <= 0.0 {
        return;
    }
    let drain = PRESENT_BREAKDOWN_US[0].swap(0, Ordering::Relaxed) as f64 / (denom * 1000.0);
    let pace = PRESENT_BREAKDOWN_US[1].swap(0, Ordering::Relaxed) as f64 / (denom * 1000.0);
    let submit = PRESENT_BREAKDOWN_US[2].swap(0, Ordering::Relaxed) as f64 / (denom * 1000.0);
    let dxgi = PRESENT_BREAKDOWN_US[3].swap(0, Ordering::Relaxed) as f64 / (denom * 1000.0);
    if drain == 0.0 && pace == 0.0 && submit == 0.0 && dxgi == 0.0 {
        return;
    }
    tracing::info!(
        "present breakdown (PEGASUS_CARD_TIMES), per frame over {denom:.0} frames: \
         drain={drain:.3} ms, pace={pace:.3} ms, submit={submit:.3} ms, dxgi={dxgi:.3} ms"
    );
}

/// Where a present's time went, for the hitch line (`PEGASUS_HITCH_LOG`), in microseconds.
#[derive(Default)]
struct PresentTimes {
    pace: u64,
    panel: u64,
    submit: u64,
    dxgi: u64,
    meter: u64,
}

/// Logs a hitch line when the time since the previous present was 36 ms or longer.
fn hitch_line(entered: Instant, times: &PresentTimes, frame: u64, in_air: u64, read_now: bool) {
    static PREVIOUS_END: Mutex<Option<Instant>> = Mutex::new(None);
    let ended = Instant::now();
    let previous = PREVIOUS_END
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .replace(ended);
    let since_previous = previous.map_or(0, |at| ended.duration_since(at).as_micros() as u64);
    let in_present = entered.elapsed().as_micros() as u64;
    if since_previous < 36_000 {
        return;
    }
    let ms = |micros: u64| micros as f64 / 1000.0;
    tracing::info!(
        frame,
        interval_ms = format_args!("{:.2}", ms(since_previous)),
        present_ms = format_args!("{:.2}", ms(in_present)),
        pace_ms = format_args!("{:.2}", ms(times.pace)),
        overlay_ms = format_args!("{:.2}", ms(times.panel)),
        exec_ms = format_args!("{:.2}", ms(times.submit)),
        dxgi_ms = format_args!("{:.2}", ms(times.dxgi)),
        meter_ms = format_args!("{:.2}", ms(times.meter)),
        air = in_air,
        read_now,
        "hitch: a frame interval of 36 ms or more"
    );
}

impl Host {
    /// Waits until `self.fences[MAIN]` reaches `target` so the CPU cannot race multiple frames
    /// ahead of the GPU into the flip queue. Fast-paths locklessly when the fence already passed.
    fn wait_for_main_fence(&self, target: u64, event: Option<HANDLE>) {
        if target == 0 {
            return;
        }
        let fence = &self.fences[crate::queues::MAIN];
        // SAFETY: `fences[MAIN]` lives for the entire `Host` lifetime.
        if unsafe { fence.GetCompletedValue() } >= target {
            return;
        }
        let _zone = pegasus_tracy::zone!("present: pace GPU completion fence");
        if let Some(ev) = event {
            // SAFETY: live D3D12 fence and Presenter's dedicated auto-reset event handle.
            if unsafe { fence.SetEventOnCompletion(target, ev) }.is_ok() {
                // SAFETY: `ev` is a valid Win32 event handle.
                unsafe {
                    WaitForSingleObject(ev, PRESENT_FENCE_WAIT_MS);
                }
                return;
            }
        }
        let deadline = Instant::now() + Duration::from_millis(u64::from(PRESENT_FENCE_WAIT_MS));
        // SAFETY: live fence queried within bounded timeout.
        while unsafe { fence.GetCompletedValue() } < target && Instant::now() < deadline {
            std::thread::yield_now();
        }
    }
    /// Shows `shown` (the world plane, or `None` on UI-only frames such as startup/menus),
    /// as frame `frame` (saved if captures are on), with the planes `over` laid over it in
    /// their order (`crate::planes`). The window's picture takes the size of the largest.
    /// The title has handed them all to the display, which on the host is the common layout
    /// (`crate::barriers`): the copy and the draws read them there, bracketed like the layer's
    /// own at a submission when they are elsewhere. `None` when nothing was shown; otherwise,
    /// in diagnostics builds, whether the frame was black.
    pub(crate) fn present(
        &self,
        shown: Option<&HostTexture>,
        over: &[std::sync::Arc<HostTexture>],
        frame: u64,
    ) -> Option<bool> {
        // Retry only errors detected before DXGI Present. Each attempt owns
        // its own locals, so no back-buffer reference crosses retirement.
        with_native_retry(
            |retry| self.present_once(shown, over, frame, retry),
            xess::retirement_blocked,
        )
    }

    fn present_once(
        &self,
        shown: Option<&HostTexture>,
        over: &[std::sync::Arc<HostTexture>],
        frame: u64,
        retry: &mut bool,
    ) -> Option<bool> {
        let _zone = pegasus_tracy::zone!("present: the copy and Present");
        static SAID_PLANES: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        let log_sizes = !over.is_empty() && !SAID_PLANES.load(Ordering::Relaxed);
        let mut laid_sizes = Vec::new();
        let presentable_over: Vec<_> = presentable_planes(over)
            .inspect(|&(_, size)| {
                if log_sizes {
                    laid_sizes.push(size);
                }
            })
            .collect();

        let active_world = shown.and_then(|world| {
            // SAFETY: the texture is alive.
            let desc = unsafe { world.texture.GetDesc() };
            match swap_format(desc.Format) {
                Some(fmt) => Some((world, (desc.Width as u32, desc.Height), fmt)),
                None => {
                    tracing::warn!(
                        format = desc.Format.0,
                        "present: no swap chain shows a world picture in this format"
                    );
                    None
                }
            }
        });

        let first_overlay_fmt = presentable_over.first().map(|&((_, fmt), _)| fmt);
        let format = select_present_format(
            active_world.map(|(_, _, fmt)| fmt),
            first_overlay_fmt,
            crate::hdr::title_hdr_enabled(),
        )?;
        let first_size = match active_world {
            Some((_, size, _)) => size,
            None => presentable_over.first()?.1,
        };
        let ((width, height), laid) = picture_planes(first_size, presentable_over.into_iter());
        if !laid_sizes.is_empty() && !SAID_PLANES.swap(true, Ordering::Relaxed) {
            let picture_size_now = (width, height);
            tracing::debug!(
                first = ?first_size,
                has_world = active_world.is_some(),
                over = ?laid_sizes,
                picture = ?picture_size_now,
                frame,
                "present: the title presents several planes; the later ones are blended \
                 over the first"
            );
        }

        let mut held = self
            .presenter
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.drop_swap_chain_of_dead_window(&mut held, frame)?;
        let previous = held.as_ref().and_then(|p| p.xess.as_ref().map(|s| s.key));
        if held.is_none() && xess::retirement_blocked() {
            return None;
        }
        // Peek upscaler guides non-destructively before `xess::Frame::prepare` or `dlssfg::present`
        // consumes `READY_INPUTS`; zero overhead when DLSS Neural Rendering is OFF.
        let nr_guides = crate::dlssnr::is_requested()
            .then(crate::dlssfg::peek_ready_inputs)
            .flatten();
        let mut plan = xess::Frame::prepare(previous, [width, height], format);
        // Start XeLL on native DXGI. Keep the context alive through the
        // matched submission that initializes the proxy, including hot entry.
        let new_latency = previous.is_none()
            && (plan.key.is_some() || xess::latency::active())
            && xess::warm_key() != plan.key;
        if new_latency {
            let _submission = self.submitted.lock().unwrap_or_else(|p| p.into_inner());
            if let Err(reason) = self
                .xess_idle()
                .and_then(|()| xess::change_warm(self, plan.key))
            {
                xess::fail(reason);
                plan.key = None;
            }
        }
        plan.choose_chain(previous, new_latency);
        let mut reuse = None;
        let oversize_recreate = held.as_ref().is_some_and(|p| {
            let dims_changed = (p.width, p.height) != (width, height);
            let tearing_active = TEARING.load(Ordering::Relaxed);
            // SAFETY: `p.window` was verified alive above.
            let now_too_big = dims_changed
                && tearing_active
                && unsafe { larger_than_monitor(p.window, width, height) };
            needs_recreate_for_oversize(dims_changed, tearing_active, now_too_big)
        });
        if (previous != plan.key || (oversize_recreate && !xess::retirement_blocked()))
            && held.is_some()
        {
            // Never hand the existing chain to an SDK that consumes the
            // application's reference. Also recreate when a tearing-enabled chain
            // grows larger than its monitor so ALLOW_TEARING is cleanly dropped.
            if oversize_recreate {
                tracing::info!(
                    width,
                    height,
                    frame,
                    "swap chain: recreating without tearing after growing beyond monitor size"
                );
            }
            reuse = held.as_ref().map(|p| p.window);
            self.retire_presenter(&mut held)?;
        }
        if held.is_none() {
            match self.presenter(width, height, format, reuse, plan.key) {
                Ok(made) => {
                    PRESENT_SIZE[0].store(width, Ordering::Relaxed);
                    PRESENT_SIZE[1].store(height, Ordering::Relaxed);
                    *held = Some(made);
                }
                Err(error) => {
                    tracing::warn!(%error, "swap chain: could not be made");
                    return None;
                }
            }
        }
        let presenter = held.as_mut()?;
        if (presenter.width, presenter.height, presenter.format) != (width, height, format) {
            if !self.resize_swap_chain(presenter, width, height, format, frame) {
                return None;
            }
        }
        // Compute copy eligibility AFTER swap-chain creation/resize so `world_copy_ok()` observes
        // the live `hdr::hdr_active()` state on frame 1 and format transitions.
        let viewport = crate::planes::aspect_viewport([width, height]);
        let copied_whole = active_world.is_some_and(|(_, world_size, _)| {
            world_size == (width, height)
                && !crate::planes::exposure_active()
                && crate::planes::world_copy_ok()
                && viewport.is_none()
        });

        // Frame generation shows the frame itself, after the frames it generates ahead of it,
        // unless the frame is read back right away.
        let diag_now = crate::diag_snapshot::is_recording_present(frame);
        let capture_now = crate::capture::wanted(frame);
        let saved_now = capture_now || diag_now;
        let read_now = saved_now || crate::capture::listed(frame);
        let track_breakdown = cardzones::times();
        let drain_t0 = track_breakdown.then(Instant::now);
        crate::pegasus_submit::drain();
        if let Some(t0) = drain_t0 {
            PRESENT_BREAKDOWN_US[0].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let max_in_flight = max_frames_in_flight();
        let native_render_fence = self.signalled[crate::queues::MAIN].load(Ordering::Acquire);
        let send_ahead = !read_now && sending_ahead();
        if active_world.is_some()
            && presenter.xess.is_none()
            && dlssfg::extra_frames() > 0
            && send_ahead
        {
            // Pace native frame arrival into FG against the previous native frame's GPU completion
            // so CPU bursts never flush/drop generated frames or skew FG's interval smoothing.
            // SAFETY: `fences[MAIN]` is live for the lifetime of `Host`.
            let completed = unsafe { self.fences[crate::queues::MAIN].GetCompletedValue() };
            if let Some(wait_fence) = presenter
                .fg_render_fences
                .fence_to_wait(max_in_flight, completed)
            {
                self.wait_for_main_fence(wait_fence, presenter.present_fence_event);
            }
        }
        let nr_world = if let Some((world, world_size, _)) = active_world {
            // Always consume the one-plane HUD-less snapshot once per Present so stale copies never
            // leak across frames; both DLSSNR and DLSS-G/FSR-FG share this frame's snapshot cleanly.
            let hudless_tex = crate::hudless::presented(&world.texture);
            let nr_world = crate::dlssnr::evaluate_world(
                self,
                world,
                &laid,
                hudless_tex.as_ref(),
                nr_guides.as_ref(),
                world_size,
                format,
                frame,
            );
            let generated = crate::dlssfg::present(
                self,
                &presenter.swap_chain,
                world,
                &laid,
                [world_size.0, world_size.1],
                [width, height],
                format,
                read_now,
                plan.target,
                nr_world.as_ref().map(|nr| &nr.world_tex),
                hudless_tex,
            );
            if generated {
                presenter.present_fences.clear();
                // SAFETY: `fences[MAIN]` is live for the lifetime of `Host`.
                let completed = unsafe { self.fences[crate::queues::MAIN].GetCompletedValue() };
                presenter
                    .fg_render_fences
                    .record_submitted(native_render_fence, completed);
                presenter.meter.frame(presenter.window);
                return Some(false);
            }
            nr_world
        } else {
            None
        };
        if nr_guides.is_some() {
            crate::dlssfg::discard_ready_inputs();
        }
        presenter.fg_render_fences.clear();

        let hitch_lines = hitch_lines_on();
        let entered = hitch_lines.then(Instant::now);
        let mut times = PresentTimes::default();
        let timed = |on: bool| on.then(Instant::now);
        let micros_since = |start: Option<Instant>| start.map(|at| at.elapsed().as_micros() as u64);
        // SAFETY: our swap chain and lists, and live textures.
        unsafe {
            if send_ahead && presenter.xess.is_none() && !xess::latency::active() {
                let pace_started = timed(hitch_lines || track_breakdown);
                let completed = self.fences[crate::queues::MAIN].GetCompletedValue();
                if let Some(wait_fence) = presenter
                    .present_fences
                    .fence_to_wait(max_in_flight, completed)
                {
                    self.wait_for_main_fence(wait_fence, presenter.present_fence_event);
                }
                // Wait on DXGI's frame-latency waitable object before acquiring the next back
                // buffer (only when the window is visible/unminimized and NVAPI Reflex tick sleep
                // is not independently throttling presents). Works uniformly across NVIDIA, AMD,
                // and Intel GPUs.
                if let Some(waitable) = presenter.latency_waitable
                    && !crate::reflex::tick_sleep_active()
                    && !hidden_window_on()
                    && !IsIconic(presenter.window).as_bool()
                {
                    let _zone = pegasus_tracy::zone!("present: DXGI waitable latency");
                    WaitForSingleObjectEx(waitable, WAITABLE_OBJECT_TIMEOUT_MS, false);
                }
                if let Some(micros) = micros_since(pace_started) {
                    if hitch_lines {
                        times.pace = micros;
                    }
                    if track_breakdown {
                        PRESENT_BREAKDOWN_US[1].fetch_add(micros, Ordering::Relaxed);
                    }
                }
            }
            let back_index = presenter.swap_chain.GetCurrentBackBufferIndex();
            let back_buffer = match presenter.swap_chain.GetBuffer::<ID3D12Resource>(back_index) {
                Ok(buffer) => buffer,
                Err(error) => {
                    if presenter.xess.is_some() {
                        xess::fail(format!("XeSS-FG GetBuffer({back_index}): {error}"));
                        *retry = true;
                    }
                    return None;
                }
            };
            // Sent ahead ([`sending_ahead`]) unless the frame is read back right away (saved or listed):
            // then a list of its own, one whose last submission has finished or a new one.
            let mut in_air = 0;
            let ahead_index = if send_ahead {
                let finished = FINISHED.load(Ordering::Acquire);
                let last_sent = presenter.ahead.iter().map(|(_, sent)| *sent);
                let (air, free) = ahead_free(last_sent, finished);
                in_air = air;
                free.or_else(|| {
                    let fresh = self.new_list().ok()?;
                    fresh.close();
                    presenter.ahead.push((fresh, 0));
                    Some(presenter.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match ahead_index {
                Some(index) => &presenter.ahead[index].0,
                None => &presenter.copy,
            };
            copy.reset();
            let list = &copy.list;
            // F10 forces synchronous execute. Use adjacent marks on that list, resolved once
            // by copy.close() and landed by submit. A sent-ahead copy only lands layer records.
            let mark = |label: &'static str| {
                if diag_now {
                    cardzones::own_on(list, &copy.card_zones, label);
                }
            };
            if diag_now {
                debug_assert!(ahead_index.is_none());
                mark("layer: present prepare");
            } else {
                cardzones::layer(list, false, "layer: the present's copy");
            }
            let world_source: Option<&ID3D12Resource> = active_world
                .map(|(world, _, _)| nr_world.as_ref().map_or(&world.texture, |nr| &nr.world_tex));
            let first_access = if copied_whole {
                crate::barriers::ACCESS_COPY_SOURCE
            } else {
                crate::barriers::ACCESS_SHADER_RESOURCE
            };
            let (mut into_reads, mut out_of_reads) = match active_world {
                Some((world, _, _)) if nr_world.is_none() => {
                    crate::barriers::bracket(world, first_access)
                }
                _ => (Vec::new(), Vec::new()),
            };
            for &(texture, ..) in &laid {
                let same_as_world_srv = active_world.is_some_and(|(world, _, _)| {
                    nr_world.is_none()
                        && std::ptr::eq(world, texture)
                        && first_access == crate::barriers::ACCESS_SHADER_RESOURCE
                });
                if same_as_world_srv {
                    continue;
                }
                let (into, out_of) =
                    crate::barriers::bracket(texture, crate::barriers::ACCESS_SHADER_RESOURCE);
                into_reads.extend(into);
                out_of_reads.extend(out_of);
            }
            if !into_reads.is_empty() {
                crate::barriers::record_textures_v7(copy.d3d_list_v7(), &into_reads);
            }

            // The picture: the world plane (if present), then the UI/overlay planes over it.
            // When planes are drawn, a saved frame is read from the composed back buffer.
            let planes_drawn = !copied_whole || !laid.is_empty();
            let mut back_state = D3D12_RESOURCE_STATE_PRESENT;
            let move_back = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                let from = std::mem::replace(state, next);
                list.ResourceBarrier(&[transition(&back_buffer, from, next)]);
            };
            if copied_whole && let Some(world_src) = world_source {
                move_back(&mut back_state, D3D12_RESOURCE_STATE_COPY_DEST);
                mark("layer: present CopyResource");
                list.CopyResource(&back_buffer, world_src);
            }
            if planes_drawn {
                mark("layer: present planes");
                move_back(&mut back_state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                let target_size = [width, height];
                if !copied_whole && let Some(world_src) = world_source {
                    let drew_world = crate::planes::record_with_viewport(
                        self,
                        list,
                        &back_buffer,
                        target_size,
                        format,
                        world_src,
                        format,
                        false,
                        viewport,
                    );
                    if !drew_world {
                        static WARNED_PLANE_FALLBACK: std::sync::atomic::AtomicBool =
                            std::sync::atomic::AtomicBool::new(false);
                        if !WARNED_PLANE_FALLBACK.swap(true, Ordering::Relaxed) {
                            tracing::error!(
                                first_w = first_size.0,
                                first_h = first_size.1,
                                width,
                                height,
                                format = format.0,
                                "present: plane compositor unavailable for scaled world plane; falling back to CopyTextureRegion"
                            );
                        }
                        move_back(&mut back_state, D3D12_RESOURCE_STATE_COPY_DEST);
                        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(world_src),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                SubresourceIndex: 0,
                            },
                        };
                        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&back_buffer),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                SubresourceIndex: 0,
                            },
                        };
                        let src_box = D3D12_BOX {
                            left: 0,
                            top: 0,
                            front: 0,
                            right: first_size.0.min(width),
                            bottom: first_size.1.min(height),
                            back: 1,
                        };
                        list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, Some(&src_box));
                        if !laid.is_empty() {
                            move_back(&mut back_state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                        }
                    }
                }
                let mut need_clear_back = world_source.is_none();
                for &(texture, read_as) in &laid {
                    let drew_overlay = crate::planes::record_with_viewport_ex(
                        self,
                        list,
                        &back_buffer,
                        target_size,
                        format,
                        &texture.texture,
                        read_as,
                        true,
                        viewport,
                        need_clear_back,
                    );
                    need_clear_back = false;
                    if !drew_overlay {
                        static WARNED_OVERLAY_DROP: std::sync::atomic::AtomicBool =
                            std::sync::atomic::AtomicBool::new(false);
                        if !WARNED_OVERLAY_DROP.swap(true, Ordering::Relaxed) {
                            let ov_desc = texture.texture.GetDesc();
                            tracing::error!(
                                overlay_w = ov_desc.Width,
                                overlay_h = ov_desc.Height,
                                overlay_fmt = ov_desc.Format.0,
                                read_as = read_as.0,
                                width,
                                height,
                                target_fmt = format.0,
                                "present: plane compositor failed for UI/overlay plane (said once)"
                            );
                        }
                    }
                }
            }
            crate::overlay::note_output_size(width, height);
            let panel_shown = crate::overlay::menu_visible();
            if panel_shown {
                mark("layer: present overlay");
            }
            if let Some((from, to)) = closing_steps(back_state, panel_shown).for_panel {
                debug_assert_eq!(from, back_state);
                move_back(&mut back_state, to);
            }
            // The layer's panel over the frame, when it shows (drawn before a capture reads it).
            let panel_started = timed(hitch_lines);
            let panel = match panel_shown {
                true => crate::overlay::record(self, list, &back_buffer, format, width, height),
                false => None,
            };
            if let Some(micros) = micros_since(panel_started) {
                times.panel = micros;
            }
            let read_backbuffer = planes_drawn || panel.is_some() || world_source.is_none();
            let saved_copy = saved_now
                .then(|| match (read_backbuffer, world_source) {
                    (true, _) | (false, None) => {
                        mark("layer: present capture back buffer");
                        move_back(&mut back_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
                        crate::capture::read_back(&self.device, list, &back_buffer)
                    }
                    (false, Some(world_src)) => {
                        mark("layer: present capture source");
                        crate::capture::read_back(&self.device, list, world_src)
                    }
                })
                .flatten();
            #[cfg(feature = "diagnostics")]
            mark("layer: present diagnostic probes");
            #[cfg(feature = "diagnostics")]
            let probe = match (ahead_index, world_source) {
                (None, Some(world_src)) => crate::capture::probe(&self.device, list, world_src),
                _ => None,
            };
            // Diagnostics: the pass recorder's flash detector reads rows of the frame.
            #[cfg(feature = "diagnostics")]
            let flash_rows =
                world_source.is_some_and(|world_src| crate::passrec::rows(list, world_src, frame));
            if diag_now && !out_of_reads.is_empty() {
                mark("layer: present restore sources");
            }
            if !out_of_reads.is_empty() {
                crate::barriers::record_textures_v7(copy.d3d_list_v7(), &out_of_reads);
            }
            let diag_kept = if diag_now {
                mark("layer: present diagnostic targets");
                crate::diag_snapshot::record_present_targets(frame, &self.device, list)
            } else {
                Vec::new()
            };
            // Readback allocation can fail after moving the back buffer to
            // COPY_SOURCE. Close from the recorded state even on that path.
            if let Some((from, to)) = closing_steps(back_state, false).for_present {
                mark("layer: present transition to PRESENT");
                list.ResourceBarrier(&[transition(&back_buffer, from, to)]);
            }
            if !diag_now {
                cardzones::layer_close(list);
            }
            copy.close();

            let submit_started = timed(hitch_lines || track_breakdown);
            let (sent_as, present_fence) = match ahead_index {
                Some(index) => {
                    let read_textures = active_world
                        .filter(|_| nr_world.is_none())
                        .map(|(world, _, _)| std::ptr::from_ref(world) as usize)
                        .into_iter()
                        .chain(
                            laid.iter()
                                .map(|&(texture, ..)| std::ptr::from_ref(texture) as usize),
                        );
                    let (submission, fence) = self.execute_own(copy, read_textures);
                    presenter.ahead[index].1 = submission;
                    (submission, fence)
                }
                None => {
                    self.execute(std::slice::from_ref(&copy));
                    presenter.present_fences.clear();
                    (0, 0)
                }
            };
            if let Some(micros) = micros_since(submit_started) {
                if hitch_lines {
                    times.submit = micros;
                }
                if track_breakdown {
                    PRESENT_BREAKDOWN_US[2].fetch_add(micros, Ordering::Relaxed);
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::rows_sent(flash_rows, sent_as);
            if let Some(panel_resource) = panel {
                // Kept until the list that copies from it has run.
                retire(panel_resource);
            }
            if let Some(nr) = nr_world {
                // Kept until the list that copies or composites from it has run.
                retire(nr.world_tex);
            }
            if diag_now {
                if let Some((buffer, placed)) = &saved_copy {
                    let fp = placed.Footprint;
                    tracing::info!(
                        frame,
                        first_w = first_size.0,
                        first_h = first_size.1,
                        output_w = width,
                        output_h = height,
                        over_planes = laid.len(),
                        aspect_fit = viewport.is_some(),
                        copied_whole,
                        read_backbuffer,
                        read_w = fp.Width,
                        read_h = fp.Height,
                        format = fp.Format.0,
                        pitch_bytes = fp.RowPitch,
                        buffer_bytes = buffer.GetDesc().Width,
                        "diag_snapshot: display readback"
                    );
                }
                crate::diag_snapshot::finalize_present(
                    frame,
                    saved_copy.as_ref().map(|(b, fp)| (b, fp)),
                );
            }
            drop(diag_kept);
            if capture_now && let Some((buffer, footprint)) = saved_copy {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            {
                let _zone = pegasus_tracy::zone!("present: swap chain Present");
                let called_at = Instant::now();
                let chain = &presenter.swap_chain;
                let present = || chain.Present(0, present_flags());
                let hr = if let Some(proxy) = presenter.xess.as_mut() {
                    // The snapshot is private and absent from the guest texture
                    // hazard ledger. Order a compute producer explicitly after
                    // queued packets and split lists have reached their queues.
                    crate::pegasus_submit::drain();
                    if plan.compute_input() {
                        let compute =
                            self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire);
                        self.order(crate::queues::MAIN, compute, crate::queues::WHY_SHARED);
                    }
                    // The F2 HUD is part of the composed image. Only bypass for
                    // interactive menus (F1 Settings / F5 Trainer), readbacks or unmatched scene geometry.
                    let bypass = if read_now {
                        Some(xess::Bypass::Readback)
                    } else if panel_shown
                        && (crate::overlay::live_menu_rect().is_some()
                            || crate::overlay::mod_overlay_rect().is_some())
                    {
                        Some(xess::Bypass::Menu)
                    } else if active_world.is_none()
                        || first_size != (width, height)
                        || viewport.is_some()
                    {
                        Some(xess::Bypass::Geometry)
                    } else {
                        None
                    };
                    let Some(hr) =
                        proxy.present(&self.queues[crate::queues::MAIN], plan, bypass, present)
                    else {
                        *retry = true;
                        return None;
                    };
                    hr
                } else if xess::latency::active() {
                    xess::latency::native_present(plan.id, present)
                } else {
                    present()
                };
                note_present_result(hr);
                let in_dxgi = called_at.elapsed();
                let dxgi_us = in_dxgi.as_micros() as u64;
                if hitch_lines {
                    times.dxgi = dxgi_us;
                }
                if track_breakdown {
                    PRESENT_BREAKDOWN_US[3].fetch_add(dxgi_us, Ordering::Relaxed);
                }
                if sent_as != 0 && presenter.xess.is_none() {
                    let completed = self.fences[crate::queues::MAIN].GetCompletedValue();
                    presenter
                        .present_fences
                        .record_submitted(present_fence, completed);
                    note_present_sent(sent_as, in_air, in_dxgi);
                }
            }
            let meter_started = timed(hitch_lines);
            presenter.meter.frame(presenter.window);
            if let Some(micros) = micros_since(meter_started) {
                times.meter = micros;
            }
            if let Some(entered) = entered {
                hitch_line(entered, &times, frame, in_air, read_now);
            }
            if self.messages.is_some() {
                self.log_messages();
            }
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|rows| crate::capture::black(&rows)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    /// Probe and roll back the temporary XeLL context under the same GPU
    /// exclusion as live initialization, including a first request from F1.
    pub(crate) fn probe_xess_fg(&self) -> Result<u32, String> {
        let _submission = self.submitted.lock().unwrap_or_else(|p| p.into_inner());
        self.xess_idle()?;
        xess::probe_idle(self)
    }

    /// The proxy submits work *after* the normal present-copy fence. At
    /// ownership changes cover MAIN, async compute and uploads independently.
    /// Never advance the host's shared publication counters with private work.
    fn xess_idle(&self) -> Result<(), String> {
        crate::pegasus_submit::drain();
        // ASYNC_RT has a separate queue. Join its pending fence to MAIN
        // before placing the bounded private tail fence below.
        crate::pegasus_async::direct_wait_pending(
            &self.queues[crate::queues::MAIN],
            crate::queues::MAIN,
        );
        let deadline = Instant::now() + Duration::from_millis(u64::from(PRESENT_FENCE_WAIT_MS));
        for queue in self.queues.iter().chain(std::iter::once(&self.copy_queue)) {
            use windows::Win32::Graphics::Direct3D12::{D3D12_FENCE_FLAG_NONE, ID3D12Fence};
            // SAFETY: private, monotonic one-shot fence on a live host queue.
            unsafe {
                let fence = self
                    .device
                    .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
                    .map_err(|e| e.to_string())?;
                queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
                loop {
                    match fence.GetCompletedValue() {
                        1 => break,
                        u64::MAX => return Err("XeSS-FG device removed".into()),
                        _ if Instant::now() >= deadline => {
                            return Err("XeSS-FG queue drain timed out".into());
                        }
                        _ => std::thread::sleep(Duration::from_micros(200)),
                    }
                }
            }
        }
        Ok(())
    }

    fn retire_presenter(&self, held: &mut Option<Presenter>) -> Option<()> {
        settle_now(WHY_SYNC);
        dlssfg::release_before_resize();
        crate::dlssnr::release_before_resize();
        let _submission = self.submitted.lock().unwrap_or_else(|p| p.into_inner());
        if let Err(reason) = self.xess_idle() {
            xess::fail(reason);
            return None; // leave every reference pinned until a successful drain
        }
        let proxy = if let Some(session) = held.as_mut().and_then(|p| p.xess.as_mut()) {
            if !session.ready_to_retire() {
                xess::fail("XeLL callbacks still active, deferring proxy retirement".into());
                return None;
            }
            true
        } else {
            false
        };
        *held = None;
        if proxy {
            xess::release();
            if xess::retirement_blocked() {
                SHOWN_IN.store(NO_WINDOW, Ordering::Release);
                return None;
            }
        }
        Some(())
    }

    pub(crate) fn shutdown_xess_fg(&self) {
        xess::shutdown();
        let mut held = self.presenter.lock().unwrap_or_else(|p| p.into_inner());
        if held.as_ref().is_some_and(|p| p.xess.is_some()) {
            let _ = self.retire_presenter(&mut held);
        }
        if xess::warm_key().is_some() {
            let _submission = self.submitted.lock().unwrap_or_else(|p| p.into_inner());
            if let Err(reason) = self
                .xess_idle()
                .and_then(|()| xess::change_warm(self, None))
            {
                xess::fail(reason);
            }
        }
    }

    /// Forgets the swap chain when its window was destroyed. The window it was made for can go
    /// after it (#1325: the title's first window went at frame 3 and another took its place);
    /// presents to a dead window show nothing and the visible one stayed white, so the next
    /// present makes a swap chain for the current window.
    fn drop_swap_chain_of_dead_window(
        &self,
        held: &mut Option<Presenter>,
        frame: u64,
    ) -> Option<()> {
        let Some(old) = held.as_ref() else {
            return Some(());
        };
        if window_alive(old.window) {
            return Some(());
        }
        tracing::warn!(
            hwnd = format_args!("{:p}", old.window.0),
            frame,
            "swap chain: its window is gone; making it again for the title's current window"
        );
        // As before a resize: nothing of ours may still hold a back buffer.
        if old.xess.is_some() {
            self.retire_presenter(held)?;
        } else {
            settle_now(WHY_SYNC);
            dlssfg::release_before_resize();
            crate::dlssnr::release_before_resize();
        }
        // Until a swap chain is made for another window, the helpers that look for the shown
        // window find none.
        SHOWN_IN.store(NO_WINDOW, Ordering::Release);
        *held = None;
        Some(())
    }

    /// Makes the swap chain's buffers again at another size or format; `false` when that failed.
    fn resize_swap_chain(
        &self,
        presenter: &mut Presenter,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        frame: u64,
    ) -> bool {
        // Presents sent ahead hold back buffers until they have run.
        settle_now(WHY_SYNC);
        dlssfg::release_before_resize();
        crate::dlssnr::release_before_resize();
        if let Some(proxy) = presenter.xess.as_mut() {
            let _submission = self.submitted.lock().unwrap_or_else(|p| p.into_inner());
            if let Err(reason) = self.xess_idle().and_then(|()| proxy.reset()) {
                xess::fail(reason);
                return false;
            }
        }
        presenter.present_fences.clear();
        presenter.fg_render_fences.clear();
        let chain = &presenter.swap_chain;
        let flags = swap_chain_flags();
        // SAFETY: no back buffer is held; every submission has been waited for.
        let remade = unsafe { chain.ResizeBuffers(BUFFERS, width, height, format, flags) };
        if let Err(error) = remade {
            if presenter.xess.is_some() {
                xess::fail(format!("XeSS-FG resize: {error}"));
            }
            tracing::warn!(%error, width, height, "swap chain: could not be resized");
            return false;
        }
        presenter.width = width;
        presenter.height = height;
        presenter.format = format;
        // SAFETY: `presenter.window` is a live HWND verified by `drop_swap_chain_of_dead_window`.
        let oversized_now = unsafe { larger_than_monitor(presenter.window, width, height) };
        let was_oversized = OVERSIZED_SWAPCHAIN.swap(oversized_now, Ordering::Relaxed);
        if oversized_now && !was_oversized {
            dispatch_startup_display_mode(presenter.window);
        }
        PRESENT_SIZE[0].store(width, Ordering::Relaxed);
        PRESENT_SIZE[1].store(height, Ordering::Relaxed);
        crate::hdr::apply_swap_chain(&presenter.swap_chain, format);
        tracing::info!(
            width,
            height,
            format = format.0,
            frame,
            "swap chain: buffers made again at another size or format"
        );
        self.log_video_memory("right after the swap chain's buffers were made again");
        true
    }

    /// Makes the swap chain, for the title's window or else a window of ours.
    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        reuse: Option<HWND>,
        key: Option<xess::Key>,
    ) -> windows::core::Result<Presenter> {
        let shown_in = match reuse.or_else(title_window) {
            Some(title_made) => title_made,
            None => window(width, height)?,
        };
        self.log_video_memory("right before the swap chain is made");
        // SAFETY: object creation and queries for our window, with live arguments.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            // Presents not held to the screen's refresh, where the system offers them
            // ([`TEARING`]).
            let mut tearing_offered = windows::core::BOOL(0);
            let tearing_asked = factory.cast::<IDXGIFactory5>().and_then(|newer| {
                newer.CheckFeatureSupport(
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    std::ptr::from_mut(&mut tearing_offered).cast(),
                    size_of::<windows::core::BOOL>() as u32,
                )
            });
            let tearing_refused = pegasus_core::env::var("PEGASUS_NO_TEARING")
                .ok()
                .is_some_and(|text| switch_on(&text));
            // A swap chain larger than its monitor (say 3840x2160 on a 2560x1440 DSC screen)
            // presents nothing after Alt+Enter with tearing allowed: no tearing then.
            let too_big = larger_than_monitor(shown_in, width, height);
            OVERSIZED_SWAPCHAIN.store(too_big, Ordering::Relaxed);
            let tearing =
                !tearing_refused && !too_big && tearing_asked.is_ok() && tearing_offered.as_bool();
            TEARING.store(tearing, Ordering::Relaxed);
            let waitable_refused = pegasus_core::env::var("PEGASUS_NO_WAITABLE_SWAPCHAIN")
                .ok()
                .is_some_and(|text| switch_on(&text));
            let graphics_queue = &self.queues[crate::queues::MAIN];
            let make_desc = |flags: DXGI_SWAP_CHAIN_FLAG| DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                BufferCount: BUFFERS,
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: flags.0 as u32,
                ..Default::default()
            };
            // Finish fallible host setup before publishing a proxy.
            let copy = self.new_list()?;
            copy.close();
            let proxy = key.and_then(|key| {
                let _submission = self.submitted.lock().unwrap_or_else(|p| p.into_inner());
                self.xess_idle()
                    .and_then(|()| {
                        xess::Session::create(
                            self,
                            key,
                            shown_in,
                            &make_desc(swap_chain_flags_for(tearing, false)),
                            graphics_queue,
                            &factory,
                        )
                    })
                    .map_err(xess::fail)
                    .ok()
            });
            // A partial init may already own the native swap chain. No
            // replacement is legal until Intel has actually released it.
            if xess::retirement_blocked() {
                return Err(windows::core::Error::from_hresult(
                    windows::Win32::Foundation::E_FAIL,
                ));
            }
            let mut xess = None;
            let (swap_chain, waitable_created) = if let Some((chain, session)) = proxy {
                xess = Some(session);
                (chain, false)
            } else if !waitable_refused {
                let waitable_desc = make_desc(swap_chain_flags_for(tearing, true));
                match factory.CreateSwapChainForHwnd(
                    graphics_queue,
                    shown_in,
                    &waitable_desc,
                    None,
                    None,
                ) {
                    Ok(chain) => (chain.cast::<IDXGISwapChain3>()?, true),
                    Err(err) => {
                        tracing::info!(
                            error = %err,
                            "swap chain: waitable latency flag rejected; falling back without it"
                        );
                        let plain_desc = make_desc(swap_chain_flags_for(tearing, false));
                        let chain = factory
                            .CreateSwapChainForHwnd(
                                graphics_queue,
                                shown_in,
                                &plain_desc,
                                None,
                                None,
                            )?
                            .cast::<IDXGISwapChain3>()?;
                        (chain, false)
                    }
                }
            } else {
                let plain_desc = make_desc(swap_chain_flags_for(tearing, false));
                let chain = factory
                    .CreateSwapChainForHwnd(graphics_queue, shown_in, &plain_desc, None, None)?
                    .cast::<IDXGISwapChain3>()?;
                (chain, false)
            };
            // Store the exact flag actually accepted at creation so every ResizeBuffers matches it.
            WAITABLE_SWAPCHAIN.store(waitable_created, Ordering::Relaxed);
            let latency_waitable = if waitable_created {
                if let Err(err) = swap_chain.SetMaximumFrameLatency(MAX_SWAPCHAIN_LATENCY) {
                    tracing::warn!(
                        error = %err,
                        latency = MAX_SWAPCHAIN_LATENCY,
                        "swap chain: SetMaximumFrameLatency failed"
                    );
                }
                let handle = swap_chain.GetFrameLatencyWaitableObject();
                (!handle.is_invalid() && !handle.0.is_null()).then_some(handle)
            } else {
                None
            };
            let present_fence_event = CreateEventW(None, false, false, None).ok();
            crate::hdr::apply_swap_chain(&swap_chain, format);
            // DXGI's own Alt+Enter puts the swap chain in its full-screen state, where a flip
            // model swap chain presents nothing until its buffers are made again for the screen,
            // while ours follow the title's picture. The layer handles the key itself
            // ([`alt_enter`]). The association counts on the factory the swap chain names as
            // its parent.
            let parent_factory = swap_chain.GetParent::<IDXGIFactory1>();
            let association = parent_factory
                .and_then(|parent| parent.MakeWindowAssociation(shown_in, DXGI_MWA_NO_ALT_ENTER));
            if let Err(refused) = association {
                tracing::warn!(
                    error = %refused,
                    "window: Alt+Enter is still DXGI's (its full-screen state shows nothing)"
                );
            }
            SHOWN_IN.store(shown_in.0 as usize, Ordering::Release);
            // Apply startup display mode (`PEGASUS_DISPLAY_MODE`) asynchronously on the window
            // thread so the render thread never blocks waiting on the UI message pump.
            dispatch_startup_display_mode(shown_in);
            tracing::info!(
                width,
                height,
                format = format.0,
                buffers = BUFFERS,
                tearing,
                waitable = latency_waitable.is_some(),
                max_latency = if waitable_created {
                    MAX_SWAPCHAIN_LATENCY
                } else {
                    0
                },
                "swap chain: made for a window"
            );
            self.log_video_memory("right after the swap chain is made");
            Ok(Presenter {
                swap_chain,
                xess,
                latency_waitable,
                present_fence_event,
                present_fences: PresentFencePacer::default(),
                fg_render_fences: PresentFencePacer::default(),
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                window: shown_in,
                meter: Meter::start(),
            })
        }
    }
}

/// Whether a swap chain of `width` by `height` is larger than the monitor `window` is on,
/// measured in the monitor's own pixels as the swap chain's are, whatever the process declared
/// about DPI (a process that declared nothing is told a monitor scaled by its DPI). `false`
/// when the monitor cannot be read.
///
/// # Safety
/// `window` must be a window handle.
unsafe fn larger_than_monitor(window: HWND, width: u32, height: u32) -> bool {
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
    };
    #[link(name = "user32", kind = "dylib")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(dpi_context: isize) -> isize;
    }
    /// The value of `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
    const PER_MONITOR_AWARE_V2: isize = -4;
    let mut monitor = MONITORINFO {
        cbSize: size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: a thread setting put back below; a monitor query into a sized structure.
    let read = unsafe {
        let before = SetThreadDpiAwarenessContext(PER_MONITOR_AWARE_V2);
        let read = GetMonitorInfoW(
            MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST),
            &mut monitor,
        )
        .as_bool();
        if before != 0 {
            SetThreadDpiAwarenessContext(before);
        }
        read
    };
    read && exceeds_monitor(width, height, monitor.rcMonitor)
}

fn dispatch_startup_display_mode(window: HWND) {
    use windows::Win32::Foundation::{LPARAM, WPARAM};
    use windows::Win32::UI::WindowsAndMessaging::PostMessageW;

    let is_hidden = hidden_window_on();
    let requested_mode = pegasus_core::env::var("PEGASUS_DISPLAY_MODE")
        .map(|raw| raw.trim().to_ascii_lowercase())
        .unwrap_or_default();

    if should_post_borderless(is_hidden, &requested_mode) {
        // SAFETY: `window` is a valid HWND owned by the window message thread.
        let _ = unsafe { PostMessageW(Some(window), WM_APP_BORDERLESS, WPARAM(0), LPARAM(0)) };
        tracing::info!(
            requested_mode = %requested_mode,
            "display mode: queued borderless full-screen transition on window thread"
        );
    } else if is_hidden {
        tracing::info!("window: hidden presentation mode active (PEGASUS_HIDDEN_WINDOW=1)");
    }
}

#[cfg(test)]
mod presenting_unit_tests {
    use super::*;

    #[test]
    fn proxy_failure_retries_once_and_never_after_present_or_blocked_retirement() {
        for (first, request, blocked, expected) in [
            (None, true, false, 2),
            (None, false, false, 1),
            (None, true, true, 1),
            (Some(false), true, false, 1),
        ] {
            let mut calls = 0;
            let result = with_native_retry(
                |retry| {
                    calls += 1;
                    *retry = request;
                    first
                },
                || blocked,
            );
            assert_eq!(calls, expected);
            assert_eq!(result, first);
        }
    }

    #[test]
    fn switches_read_one_on_and_true() {
        for on in ["1", "on", "true", " ON ", "True\n"] {
            assert!(switch_on(on), "{on:?}");
        }
        for off in ["", "0", "off", "false", "yes", "2"] {
            assert!(!switch_on(off), "{off:?}");
        }
    }

    #[test]
    fn display_modes_that_ask_for_borderless() {
        for mode in [
            "borderless",
            "borderless-fullscreen",
            "borderless_fullscreen",
            "fullscreen",
            "exclusive",
        ] {
            assert!(asks_borderless(mode), "{mode}");
        }
        for mode in ["", "windowed", "window", "Borderless"] {
            assert!(!asks_borderless(mode), "{mode}");
        }
        assert!(should_post_borderless(false, "borderless"));
        assert!(!should_post_borderless(true, "borderless"));
        assert!(!should_post_borderless(true, "fullscreen"));
        assert!(!should_post_borderless(false, "windowed"));
    }

    #[test]
    fn swap_chain_against_monitor() {
        let screen = RECT {
            left: 2560,
            top: 0,
            right: 5120,
            bottom: 1440,
        };
        assert!(!exceeds_monitor(2560, 1440, screen));
        assert!(!exceeds_monitor(1920, 1080, screen));
        assert!(exceeds_monitor(3840, 2160, screen));
        assert!(exceeds_monitor(2561, 1440, screen));
        assert!(exceeds_monitor(2560, 1441, screen));
        // A rectangle turned inside out counts as no room at all.
        let inverted = RECT {
            left: 10,
            top: 10,
            right: 0,
            bottom: 0,
        };
        assert!(exceeds_monitor(1, 1, inverted));
        assert!(!exceeds_monitor(0, 0, inverted));

        // Growing a tearing-enabled swap chain beyond its monitor (e.g. 2560x1440 world + 4K UI)
        // must trigger retirement & recreation instead of ResizeBuffers so ALLOW_TEARING is dropped.
        assert!(needs_recreate_for_oversize(true, true, true));
        assert!(!needs_recreate_for_oversize(false, true, true));
        assert!(!needs_recreate_for_oversize(true, false, true));
        assert!(!needs_recreate_for_oversize(true, true, false));
    }

    #[test]
    fn picture_takes_the_largest_plane() {
        let (size, empty) = picture_planes::<u32>((1920, 1080), std::iter::empty());
        assert_eq!(size, (1920, 1080));
        assert!(empty.is_empty());
        assert_eq!(empty.capacity(), 0);
        let laid = [(0, (2560, 1080)), (1, (1280, 1440))];
        let size = |first| picture_planes(first, laid.into_iter()).0;
        assert_eq!(size((1920, 1080)), (2560, 1440));
        assert_eq!(size((3840, 2160)), (3840, 2160));
    }

    #[test]
    fn picture_keeps_plane_order_formats_and_repeated_textures() {
        let planes = [
            ((7, 28), (2560, 1080)),
            ((2, 87), (1280, 1440)),
            ((7, 29), (640, 480)),
        ];
        let (size, laid) = picture_planes((1920, 1080), planes.into_iter());
        assert_eq!(size, (2560, 1440));
        assert_eq!(laid, [(7, 28), (2, 87), (7, 29)]);
    }

    #[test]
    fn lists_ahead_free_once_their_submission_finished() {
        let free = |sent: &[u64], finished| ahead_free(sent.iter().copied(), finished);
        assert_eq!(free(&[], 10), (0, None));
        // 12 and 15 are still in the air; the list last sent as 9 is free.
        assert_eq!(free(&[12, 9, 15], 10), (2, Some(1)));
        // The first free one is taken; a list never sent (0) is free.
        assert_eq!(free(&[0, 4, 11], 10), (1, Some(0)));
        assert_eq!(free(&[11, 12], 10), (2, None));
        // Finished exactly at its value counts as finished.
        assert_eq!(free(&[10], 10), (0, Some(0)));
        assert_eq!(free(&[15, 10, 12, 9, 14], 10), (3, Some(1)));
    }

    #[test]
    fn present_fence_pacer_bounds_in_flight_frames_without_starving() {
        let mut pacer = PresentFencePacer::default();
        // Frame 1: nothing in flight -> no wait; record fence 10.
        assert_eq!(pacer.fence_to_wait(1, 0), None);
        pacer.record_submitted(10, 0);

        // Frame 2 (GPU still at 5): must wait for fence 10 so CPU cannot build a burst queue.
        assert_eq!(pacer.fence_to_wait(1, 5), Some(10));
        // Once fence 10 finishes, recording fence 20 prunes 10 and leaves only 20.
        pacer.record_submitted(20, 10);
        assert_eq!(pacer.fence_to_wait(1, 15), Some(20));

        // CPU-bound fast path: fence 20 already completed -> zero wait.
        assert_eq!(pacer.fence_to_wait(1, 20), None);

        // Deeper queue depth (max_in_flight = 2): allows 2 frames queued before waiting on oldest.
        pacer.record_submitted(30, 20);
        assert_eq!(pacer.fence_to_wait(2, 20), None);
        pacer.record_submitted(40, 20);
        assert_eq!(pacer.fence_to_wait(2, 20), Some(30));

        // Disabled mode (max_in_flight = 0): never waits.
        assert_eq!(pacer.fence_to_wait(0, 20), None);

        // Clear resets state cleanly (FG toggles, swap-chain resize, synchronous fallback).
        pacer.clear();
        assert_eq!(pacer.fence_to_wait(1, 20), None);
    }

    #[test]
    fn parse_max_frames_in_flight_defaults_to_one_and_clamps() {
        assert_eq!(parse_max_frames_in_flight(None), 1);
        assert_eq!(parse_max_frames_in_flight(Some("")), 1);
        assert_eq!(parse_max_frames_in_flight(Some("invalid")), 1);
        assert_eq!(parse_max_frames_in_flight(Some("0")), 0);
        assert_eq!(parse_max_frames_in_flight(Some(" 1 ")), 1);
        assert_eq!(parse_max_frames_in_flight(Some("2")), 2);
        assert_eq!(parse_max_frames_in_flight(Some("3")), 3);
        assert_eq!(parse_max_frames_in_flight(Some("99")), 3);
    }

    #[test]
    fn select_present_format_keeps_world_format_and_preserves_hdr10_on_ui_only_frames() {
        let rgba8 = DXGI_FORMAT_R8G8B8A8_UNORM;
        let rgb10 = DXGI_FORMAT_R10G10B10A2_UNORM;
        // World present: always honors world format (SDR or HDR10).
        assert_eq!(
            select_present_format(Some(rgba8), Some(rgba8), false),
            Some(rgba8)
        );
        assert_eq!(
            select_present_format(Some(rgb10), Some(rgba8), true),
            Some(rgb10)
        );
        assert_eq!(select_present_format(Some(rgb10), None, true), Some(rgb10));
        // UI-only frames (world absent): SDR uses UI format; HDR keeps 10-bit to prevent flicker.
        assert_eq!(select_present_format(None, Some(rgba8), false), Some(rgba8));
        assert_eq!(select_present_format(None, Some(rgba8), true), Some(rgb10));
        // No presentable planes at all.
        assert_eq!(select_present_format(None, None, false), None);
        assert_eq!(select_present_format(None, None, true), None);
    }
}
