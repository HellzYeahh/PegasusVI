//! Showing the title's frames: the swap chain, made for the title's window and remade when the
//! window or the picture changes, and each present's list (copy or draw the planes into the back
//! buffer, the layer's panel, a capture) followed by `Present`.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::CloseHandle;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObjectEx};

use super::*;
use crate::{cardzones, dlssfg};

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
    swap_chain: IDXGISwapChain3,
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

/// A plane laid over the first: its texture, the format it is read in, its width and height.
type LaidPlane<'a> = (&'a HostTexture, DXGI_FORMAT, u32, u32);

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

/// The picture's size: the largest width and height among the first plane (`first`) and the
/// planes laid over it (`laid`).
fn picture_size(first: (u32, u32), laid: impl Iterator<Item = (u32, u32)>) -> (u32, u32) {
    let mut size = first;
    for (width, height) in laid {
        size.0 = size.0.max(width);
        size.1 = size.1.max(height);
    }
    size
}

/// For presents sent ahead: how many of the lists' last submissions are still in the air
/// (after `finished`), and the first list free to use again, if any.
fn ahead_free(last_sent: impl Iterator<Item = u64> + Clone, finished: u64) -> (u64, Option<usize>) {
    let in_air = last_sent.clone().filter(|&sent| sent > finished).count() as u64;
    let free = last_sent.into_iter().position(|sent| sent <= finished);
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
fn presentable_planes(over: &[std::sync::Arc<HostTexture>]) -> Vec<LaidPlane<'_>> {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let mut laid = Vec::new();
    for held_plane in over {
        // SAFETY: the plane's texture is alive.
        let plane_desc = unsafe { held_plane.texture.GetDesc() };
        match swap_format(plane_desc.Format) {
            Some(read_as) => laid.push((
                &**held_plane,
                read_as,
                plane_desc.Width as u32,
                plane_desc.Height,
            )),
            None => {
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        format = plane_desc.Format.0,
                        "present: a plane in this format is left out (said once)"
                    );
                }
            }
        }
    }
    laid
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
    /// Shows `shown`, a title texture's host copy, as frame `frame` (saved if captures are on),
    /// with the planes `over` laid over it in their order (`crate::planes`). The window's picture
    /// takes the size of the largest. The title has handed them all to the display, which on the
    /// host is the common layout (`crate::barriers`): the copy and the draws read them there,
    /// bracketed like the layer's own at a submission when they are elsewhere. `None` when
    /// nothing was shown; otherwise, in diagnostics builds, whether the frame was black.
    pub(crate) fn present(
        &self,
        shown: &HostTexture,
        over: &[std::sync::Arc<HostTexture>],
        frame: u64,
    ) -> Option<bool> {
        let _zone = pegasus_tracy::zone!("present: the copy and Present");
        let source = &shown.texture;
        // SAFETY: the texture is alive.
        let source_desc = unsafe { source.GetDesc() };
        let Some(format) = swap_format(source_desc.Format) else {
            tracing::warn!(
                format = source_desc.Format.0,
                "present: no swap chain shows a picture in this format"
            );
            return None;
        };
        let laid = presentable_planes(over);
        let first_size = (source_desc.Width as u32, source_desc.Height);
        let (width, height) = picture_size(first_size, laid.iter().map(|&(_, _, w, h)| (w, h)));
        // The first plane is copied when it has the picture's size and no exposure adjustment
        // or aspect correction applies; otherwise `planes` draws it.
        let copied_whole = first_size == (width, height)
            && !crate::planes::exposure_active()
            && crate::planes::aspect_viewport([width, height]).is_none();
        if !laid.is_empty() {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                let picture_size_now = (width, height);
                let laid_sizes: Vec<(u32, u32)> = laid.iter().map(|&(_, _, w, h)| (w, h)).collect();
                tracing::debug!(
                    first = ?first_size,
                    over = ?laid_sizes,
                    picture = ?picture_size_now,
                    frame,
                    "present: the title presents several planes; the later ones are blended \
                     over the first"
                );
            }
        }

        let mut held = self
            .presenter
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.drop_swap_chain_of_dead_window(&mut held, frame);
        if held.is_none() {
            match self.presenter(width, height, format) {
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

        // Frame generation shows the frame itself, after the frames it generates ahead of it,
        // unless the frame is read back right away.
        let diag_now = crate::diag_snapshot::is_recording_present(frame);
        let capture_now = crate::capture::wanted(frame);
        let saved_now = capture_now || diag_now;
        let read_now = saved_now || crate::capture::listed(frame);
        let generation_planes: Vec<crate::dlssfg::Over> = laid
            .iter()
            .map(|&(texture, read_as, _, _)| (texture, read_as))
            .collect();
        crate::pegasus_submit::drain();
        let max_in_flight = max_frames_in_flight();
        let native_render_fence = self.signalled[crate::queues::MAIN].load(Ordering::Acquire);
        if dlssfg::extra_frames() > 0 && sending_ahead() && !read_now {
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
        let generated = crate::dlssfg::present(
            self,
            &presenter.swap_chain,
            shown,
            &generation_planes,
            [first_size.0, first_size.1],
            [width, height],
            format,
            read_now,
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
        presenter.fg_render_fences.clear();

        let hitch_lines = hitch_lines_on();
        let entered = hitch_lines.then(Instant::now);
        let mut times = PresentTimes::default();
        let timed = |on: bool| on.then(Instant::now);
        let micros_since = |start: Option<Instant>| start.map(|at| at.elapsed().as_micros() as u64);
        // SAFETY: our swap chain and lists, and live textures.
        unsafe {
            if sending_ahead() && !read_now {
                let pace_started = timed(hitch_lines);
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
                    times.pace = micros;
                }
            }
            let back_index = presenter.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back_buffer) = presenter.swap_chain.GetBuffer::<ID3D12Resource>(back_index)
            else {
                return None;
            };
            // Sent ahead ([`sending_ahead`]) unless the frame is read back right away (saved or listed):
            // then a list of its own, one whose last submission has finished or a new one.
            let mut in_air = 0;
            let ahead_index = if sending_ahead() && !read_now {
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
            // The copy's card time under its own name; it goes with the submission made of it
            // below (`crate::cardzones::layer`).
            cardzones::layer(list, false, "layer: the present's copy");
            let first_access = if copied_whole {
                crate::barriers::ACCESS_COPY_SOURCE
            } else {
                crate::barriers::ACCESS_SHADER_RESOURCE
            };
            let (mut into_reads, mut out_of_reads) = crate::barriers::bracket(shown, first_access);
            for &(texture, ..) in &laid {
                let (into, out_of) =
                    crate::barriers::bracket(texture, crate::barriers::ACCESS_SHADER_RESOURCE);
                into_reads.extend(into);
                out_of_reads.extend(out_of);
            }
            crate::barriers::record_textures(list, &into_reads);

            // The picture: the first plane, then the others over it. When planes are drawn, a
            // saved frame is read from the picture.
            let planes_drawn = !copied_whole || !laid.is_empty();
            let mut back_state = D3D12_RESOURCE_STATE_PRESENT;
            let move_back = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                let from = std::mem::replace(state, next);
                list.ResourceBarrier(&[transition(&back_buffer, from, next)]);
            };
            if copied_whole {
                move_back(&mut back_state, D3D12_RESOURCE_STATE_COPY_DEST);
                list.CopyResource(&back_buffer, source);
            }
            if planes_drawn {
                move_back(&mut back_state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                let target_size = [width, height];
                if !copied_whole {
                    crate::planes::record(
                        self,
                        list,
                        &back_buffer,
                        target_size,
                        format,
                        source,
                        format,
                        false,
                    );
                }
                for &(texture, read_as, ..) in &laid {
                    crate::planes::record(
                        self,
                        list,
                        &back_buffer,
                        target_size,
                        format,
                        &texture.texture,
                        read_as,
                        true,
                    );
                }
            }
            crate::overlay::note_output_size(width, height);
            let panel_shown = crate::overlay::menu_visible();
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
            let saved_copy = saved_now
                .then(|| match planes_drawn || panel.is_some() {
                    true => {
                        move_back(&mut back_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
                        crate::capture::read_back(&self.device, list, &back_buffer)
                    }
                    false => crate::capture::read_back(&self.device, list, source),
                })
                .flatten();
            #[cfg(feature = "diagnostics")]
            let probe = match ahead_index {
                Some(_) => None,
                None => crate::capture::probe(&self.device, list, source),
            };
            // Diagnostics: the pass recorder's flash detector reads rows of the frame.
            #[cfg(feature = "diagnostics")]
            let flash_rows = crate::passrec::rows(list, source, frame);
            crate::barriers::record_textures(list, &out_of_reads);
            let diag_kept = if diag_now {
                crate::diag_snapshot::record_present_targets(frame, &self.device, list)
            } else {
                Vec::new()
            };
            // Readback allocation can fail after moving the back buffer to
            // COPY_SOURCE. Close from the recorded state even on that path.
            if let Some((from, to)) = closing_steps(back_state, false).for_present {
                list.ResourceBarrier(&[transition(&back_buffer, from, to)]);
            }
            cardzones::layer_close(list);
            copy.close();

            let submit_started = timed(hitch_lines);
            let (sent_as, present_fence) = match ahead_index {
                Some(index) => {
                    let read_textures = std::iter::once(std::ptr::from_ref(shown) as usize).chain(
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
                times.submit = micros;
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::rows_sent(flash_rows, sent_as);
            if let Some(panel_resource) = panel {
                // Kept until the list that copies from it has run.
                retire(panel_resource);
            }
            if diag_now {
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
                note_present_result(presenter.swap_chain.Present(0, present_flags()));
                let in_dxgi = called_at.elapsed();
                if hitch_lines {
                    times.dxgi = in_dxgi.as_micros() as u64;
                }
                if sent_as != 0 {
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

    /// Forgets the swap chain when its window was destroyed. The window it was made for can go
    /// after it (#1325: the title's first window went at frame 3 and another took its place);
    /// presents to a dead window show nothing and the visible one stayed white, so the next
    /// present makes a swap chain for the current window.
    fn drop_swap_chain_of_dead_window(&self, held: &mut Option<Presenter>, frame: u64) {
        let Some(old) = held.as_ref() else {
            return;
        };
        if window_alive(old.window) {
            return;
        }
        tracing::warn!(
            hwnd = format_args!("{:p}", old.window.0),
            frame,
            "swap chain: its window is gone; making it again for the title's current window"
        );
        // As before a resize: nothing of ours may still hold a back buffer.
        settle_now(WHY_SYNC);
        dlssfg::release_before_resize();
        // Until a swap chain is made for another window, the helpers that look for the shown
        // window find none.
        SHOWN_IN.store(NO_WINDOW, Ordering::Release);
        *held = None;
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
        presenter.present_fences.clear();
        presenter.fg_render_fences.clear();
        let chain = &presenter.swap_chain;
        let flags = swap_chain_flags();
        // SAFETY: no back buffer is held; every submission has been waited for.
        let remade = unsafe { chain.ResizeBuffers(BUFFERS, width, height, format, flags) };
        if let Err(error) = remade {
            tracing::warn!(%error, width, height, "swap chain: could not be resized");
            return false;
        }
        presenter.width = width;
        presenter.height = height;
        presenter.format = format;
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
    ) -> windows::core::Result<Presenter> {
        let shown_in = match title_window() {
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
            let (swap_chain, waitable_created) = if !waitable_refused {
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
            // The display mode asked at start (`PEGASUS_DISPLAY_MODE=borderless|fullscreen|
            // windowed`) is posted to the window's thread, never applied from here: the render
            // thread must not wait on the window's message loop (issue #31, Wine PR #23).
            let hidden = hidden_window_on();
            let display_mode = pegasus_core::env::var("PEGASUS_DISPLAY_MODE")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if should_post_borderless(hidden, &display_mode) {
                let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                    Some(shown_in),
                    WM_APP_BORDERLESS,
                    windows::Win32::Foundation::WPARAM(0),
                    windows::Win32::Foundation::LPARAM(0),
                );
                tracing::info!(
                    mode = %display_mode,
                    "display mode: borderless full screen posted to the window's thread"
                );
            } else if hidden {
                tracing::info!("window: hidden mode active (PEGASUS_HIDDEN_WINDOW=1)");
            }
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(
                width,
                height,
                format = format.0,
                buffers = BUFFERS,
                tearing,
                waitable = latency_waitable.is_some(),
                max_latency = if waitable_created { MAX_SWAPCHAIN_LATENCY } else { 0 },
                "swap chain: made for a window"
            );
            self.log_video_memory("right after the swap chain is made");
            Ok(Presenter {
                swap_chain,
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

#[cfg(test)]
mod tests {
    use super::*;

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
    }

    #[test]
    fn picture_takes_the_largest_plane() {
        assert_eq!(picture_size((1920, 1080), std::iter::empty()), (1920, 1080));
        let laid = [(2560, 1080), (1280, 1440)];
        assert_eq!(picture_size((1920, 1080), laid.into_iter()), (2560, 1440));
        assert_eq!(picture_size((3840, 2160), laid.into_iter()), (3840, 2160));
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
}
