//! Clean-room PegasusVI 1-Key (`F10`) Black-Box Forensic Snapshot engine.
//!
//! Zero-overhead when idle (`AtomicU8::load(Ordering::Relaxed)` ~0.5 ns).
//! When triggered via `F10` (or `PEGASUS_DIAG_SNAPSHOT_AT_S=<sec>` for automated tests):
//! 1. Arms at the next frame boundary (`IDLE -> ARMED -> RECORDING`), enabling
//!    1-frame hardware GPU pass timestamps (`cardzones`), per-pass shader/RT/DS/UAV
//!    metadata, and barrier-safe intermediate render target readbacks (`pre_upscale_color`,
//!    `depth`, `shadow_atlas` / `local_shadow_mask`, and active DLSS-RR guides).
//! 2. Optionally fires a dynamic 1-frame PIX `.wpix` capture if `WinPixGpuCapturer.dll`
//!    is already loaded in-process.
//! 3. Immediately auto-disarms after Present (`RECORDING -> FINALIZING -> IDLE`) so
//!    subsequent frames incur zero ongoing `CARD_TIMES` or readback overhead.
//! 4. Offloads all PNG encoding (lossless native-res `frame_4k.png` + intermediate
//!    `targets/*.png`) and JSON/CSV/TXT writes to a dedicated background thread, then
//!    displays a crisp 3-second Obsidian & Gold HUD toast.

pub(crate) mod json;
pub(crate) mod passes;
mod pix_capture;
pub mod state;
pub(crate) mod targets;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common as dxgi;

pub use state::{AppStateSnapshot, HleStateSnapshot, register_app_provider, register_hle_provider};

/// Hot-path state machine read via a single relaxed atomic load (`~0.5 ns` when `IDLE`).
const STATE_IDLE: u8 = 0;
const STATE_ARMED: u8 = 1;
/// 1-frame pipeline lead-in so RAGE's pre-recording worker threads start recording
/// Frame N+2 with `is_recording() == true` from its very first command list.
const STATE_WARMING: u8 = 2;
const STATE_RECORDING: u8 = 3;
const STATE_FINALIZING: u8 = 4;

static STATE: AtomicU8 = AtomicU8::new(STATE_IDLE);
static TARGET_PRESENT_FRAME: AtomicU64 = AtomicU64::new(0);
static CSM_SKIPPED_BEFORE_FRAME: AtomicU64 = AtomicU64::new(0);
static LAST_TRIGGER_MS: AtomicU64 = AtomicU64::new(0);

/// Double-tap cooldown for `F10` in milliseconds (1.5 s).
const COOLDOWN_MS: u64 = 1_500;

/// Rolling 300-frame frametime ring buffer capacity (fixed-size, zero per-frame allocation).
pub(crate) const FRAMETIME_RING_CAP: usize = 300;

/// Single frame entry inside the always-on 300-frame rolling frametime ring buffer.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FrameSample {
    pub(crate) frame_idx: u64,
    pub(crate) dt_ms: f32,
    pub(crate) draws: u32,
    pub(crate) dropped: u32,
    /// Active GPU time in ms if known (`f32::NAN` when unknown).
    pub(crate) active_gpu_ms: f32,
}

struct FrametimeRing {
    buf: [FrameSample; FRAMETIME_RING_CAP],
    next: usize,
    len: usize,
}

impl FrametimeRing {
    const fn new() -> Self {
        Self {
            buf: [FrameSample {
                frame_idx: 0,
                dt_ms: 0.0,
                draws: 0,
                dropped: 0,
                active_gpu_ms: f32::NAN,
            }; FRAMETIME_RING_CAP],
            next: 0,
            len: 0,
        }
    }

    fn push(&mut self, sample: FrameSample) {
        self.buf[self.next] = sample;
        self.next += 1;
        if self.next >= FRAMETIME_RING_CAP {
            self.next = 0;
        }
        if self.len < FRAMETIME_RING_CAP {
            self.len += 1;
        }
    }

    fn snapshot(&self) -> Vec<FrameSample> {
        let mut out = Vec::with_capacity(self.len);
        if self.len < FRAMETIME_RING_CAP {
            out.extend_from_slice(&self.buf[..self.len]);
        } else {
            out.extend_from_slice(&self.buf[self.next..]);
            out.extend_from_slice(&self.buf[..self.next]);
        }
        out
    }
}

static FRAMETIME_RING: Mutex<FrametimeRing> = Mutex::new(FrametimeRing::new());

/// Records one presented frame sample into the always-on 300-frame rolling ring buffer.
/// Zero heap allocation.
pub(crate) fn record_frame_sample(
    frame_idx: u64,
    dt_ms: f32,
    draws: u32,
    dropped: u32,
    active_gpu_ms: f32,
) {
    let mut ring = FRAMETIME_RING.lock().unwrap_or_else(|p| p.into_inner());
    ring.push(FrameSample {
        frame_idx,
        dt_ms,
        draws,
        dropped,
        active_gpu_ms,
    });
}

fn snapshot_frametimes() -> Vec<FrameSample> {
    FRAMETIME_RING
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .snapshot()
}

/// Formats the 300-frame rolling history as `frametimes.csv`.
pub(crate) fn format_frametimes_csv(samples: &[FrameSample]) -> String {
    let mut out = String::with_capacity(samples.len() * 44 + 64);
    out.push_str("frame_idx,dt_ms,draws,dropped,active_gpu_ms\n");
    for s in samples {
        if s.active_gpu_ms.is_finite() {
            let _ = writeln!(
                out,
                "{},{:.3},{},{},{:.3}",
                s.frame_idx, s.dt_ms, s.draws, s.dropped, s.active_gpu_ms
            );
        } else {
            let _ = writeln!(
                out,
                "{},{:.3},{},{},",
                s.frame_idx, s.dt_ms, s.draws, s.dropped
            );
        }
    }
    out
}

/// Fast-path check (`~0.5 ns` when idle): true strictly while warming or recording the snapshot frame.
#[inline(always)]
pub(crate) fn is_recording() -> bool {
    let s = STATE.load(Ordering::Relaxed);
    s == STATE_WARMING || s == STATE_RECORDING
}

/// True when `frame_idx` is the exact present frame being captured by `F10`.
#[inline(always)]
pub(crate) fn is_recording_present(frame_idx: u64) -> bool {
    STATE.load(Ordering::Relaxed) == STATE_RECORDING
        && TARGET_PRESENT_FRAME.load(Ordering::Relaxed) == frame_idx
}

/// Monotonic milliseconds since first trigger check (for 1.5 s double-tap cooldown).
fn monotonic_ms() -> u64 {
    static BOOT: OnceLock<Instant> = OnceLock::new();
    BOOT.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Arms a 1-frame Black-Box Forensic Snapshot (`F10` hotkey entry point).
/// Applies a 1.5-second cooldown against accidental double-taps and returns `true`
/// if armed.
pub fn on_key() -> bool {
    trigger_with_source("F10")
}

fn trigger_with_source(source: &'static str) -> bool {
    let now_ms = monotonic_ms().max(1);
    let prev_ms = LAST_TRIGGER_MS.load(Ordering::Relaxed);
    if prev_ms != 0 && now_ms.saturating_sub(prev_ms) < COOLDOWN_MS {
        return false;
    }
    if STATE
        .compare_exchange(STATE_IDLE, STATE_ARMED, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return false;
    }
    LAST_TRIGGER_MS.store(now_ms, Ordering::Relaxed);
    tracing::info!(
        source,
        presented = crate::queue::presented(),
        "diag_snapshot: armed 1-frame forensic capture for next frame"
    );
    true
}

/// Optional automated trigger `PEGASUS_DIAG_SNAPSHOT_AT_S=<sec>` (counted once
/// pipeline warmup completes, matching `bench_gate` post-pipelines timeline).
/// Single relaxed load when unset.
pub(crate) fn poll_scheduled_trigger() {
    static SCHEDULE_S: OnceLock<u64> = OnceLock::new();
    static FIRED: AtomicU8 = AtomicU8::new(0);
    static POST_WARMUP_START: Mutex<Option<Instant>> = Mutex::new(None);

    let secs = *SCHEDULE_S.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_DIAG_SNAPSHOT_AT_S")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0)
    });
    if secs == 0 || FIRED.load(Ordering::Relaxed) != 0 {
        return;
    }
    if crate::pipeline::input_held() {
        return;
    }
    let elapsed = {
        let mut guard = POST_WARMUP_START.lock().unwrap_or_else(|p| p.into_inner());
        guard.get_or_insert_with(Instant::now).elapsed()
    };
    if elapsed >= Duration::from_secs(secs)
        && FIRED
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    {
        trigger_with_source("PEGASUS_DIAG_SNAPSHOT_AT_S");
    }
}

/// Resolves the root directory where `diag_<YYYYMMDD_HHMMSS>_f<frame>/` bundles are saved:
/// uses `PEGASUS_CAPTURE` if set, otherwise `<exe_dir>/../captures/`.
pub(crate) fn resolve_captures_root() -> PathBuf {
    if let Some(dir) = pegasus_core::env::var_os("PEGASUS_CAPTURE")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    {
        return dir;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        if let Some(runtime_root) = exe_dir.parent() {
            return runtime_root.join("captures");
        }
        return exe_dir.join("captures");
    }
    PathBuf::from("captures")
}

/// Active metadata for the frame currently being recorded (`STATE_RECORDING`).
struct ActiveCapture {
    bundle_name: String,
    bundle_dir: PathBuf,
    pix_wpix: Option<String>,
}

static ACTIVE_CAPTURE: Mutex<Option<ActiveCapture>> = Mutex::new(None);

/// Called at the very end of `PresentX` (`queue/present.rs`).
///
/// Uses a clean 1-frame lead-in (`ARMED -> WARMING -> RECORDING`) to account for
/// RAGE's pipelined worker threads (which record Frame N+1's command lists before
/// Present N completes):
/// - End of Frame N (`ARMED -> WARMING`): enables `is_recording()` with zero stall
///   so every Frame N+2 worker command list records timestamps, pass metadata, and
///   intermediate target readbacks from its very first draw/dispatch.
/// - End of Frame N+1 (`WARMING -> RECORDING`): drains & settles Frame N+1, clears
///   Frame N+1's landed passes and landed warmup readbacks (preserving already-recorded
///   unlanded Frame N+2 readbacks), optionally triggers 1-frame PIX `.wpix` capture,
///   and arms Present N+2 for synchronous capture + finalization.
pub(crate) fn on_present_completed(present_frame: u64) {
    poll_scheduled_trigger();
    match STATE.load(Ordering::Acquire) {
        STATE_ARMED => {
            passes::clear();
            targets::clear();
            TARGET_PRESENT_FRAME.store(present_frame.saturating_add(2), Ordering::Release);
            STATE.store(STATE_WARMING, Ordering::Release);
            tracing::info!(
                present_frame,
                target_frame = present_frame.saturating_add(2),
                "diag_snapshot: warming 1-frame pipeline lead-in for full pass + target X-Ray"
            );
        }
        STATE_WARMING => {
            // Retire all Frame N+1 flights so every pass/readback from Frame N+1 has landed.
            crate::pegasus_submit::drain();
            crate::host::settle_for_diag_snapshot();

            // Discard Frame N+1's landed passes and landed readbacks while retaining any
            // Frame N+2 target readbacks already recorded on worker threads (not yet landed).
            passes::clear();
            targets::discard_landed();

            let next_present = present_frame.saturating_add(1);
            let stamp = state::format_utc_folder_stamp();
            let bundle_name = format!("diag_{stamp}_f{next_present}");
            let bundle_dir = resolve_captures_root().join(&bundle_name);
            let pix_wpix = pix_capture::try_capture_next_frame(&bundle_dir.join("frame.wpix"));

            let csm_now = crate::csm_stagger::snapshot();
            CSM_SKIPPED_BEFORE_FRAME.store(
                csm_now.skipped_c2.saturating_add(csm_now.skipped_c3),
                Ordering::Relaxed,
            );
            *ACTIVE_CAPTURE.lock().unwrap_or_else(|p| p.into_inner()) = Some(ActiveCapture {
                bundle_name,
                bundle_dir,
                pix_wpix,
            });
            TARGET_PRESENT_FRAME.store(next_present, Ordering::Release);
            STATE.store(STATE_RECORDING, Ordering::Release);
            tracing::info!(
                target_frame = next_present,
                "diag_snapshot: recording 1-frame X-Ray (timestamps + passes + targets + 4K PNG)"
            );
        }
        _ => {}
    }
}

/// Records present-time barrier-safe target readbacks (`shadow_atlas`, fallback `depth`)
/// onto `Host::present`'s synchronous copy list when capturing `frame_idx`.
pub(crate) fn record_present_targets(
    frame_idx: u64,
    device: &ID3D12Device,
    cmd: &ID3D12GraphicsCommandList,
) -> Vec<Arc<crate::resource::HostTexture>> {
    if !is_recording_present(frame_idx) {
        return Vec::new();
    }
    targets::record_present_time_readbacks(device, cmd)
}

/// Owned native-resolution backbuffer frame pixels ready for off-thread lossless PNG encoding.
struct NativeBackbufferFrame {
    width: u32,
    height: u32,
    row_pitch: usize,
    format: dxgi::DXGI_FORMAT,
    bytes: Vec<u8>,
}

/// Complete owned payload written by the background `pegasus-diag-writer` thread.
struct WriteJob {
    bundle_name: String,
    bundle_dir: PathBuf,
    frame_idx: u64,
    backbuffer: Option<NativeBackbufferFrame>,
    passes: Vec<passes::LandedPass>,
    pass_ctx: passes::PassFrameContext,
    captured_targets: Vec<targets::CapturedTargetBytes>,
    skipped_targets: Vec<targets::TargetManifestEntry>,
    state: state::CapturedState,
    frametimes: Vec<FrameSample>,
    tail_log: Vec<String>,
}

/// Called in `Host::present` right AFTER synchronous `self.execute(...)` retires the
/// captured frame's GPU work (and all earlier Frame N flights have landed).
/// Immediately disarms `STATE_RECORDING` so the next frame has zero overhead, copies
/// mapped readback buffers on CPU, releases GPU readback resources, and dispatches
/// all file writing + PNG encoding to the background worker thread.
pub(crate) fn finalize_present(
    frame_idx: u64,
    backbuffer_rb: Option<(&ID3D12Resource, &D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
) {
    if !is_recording_present(frame_idx) {
        return;
    }
    // Auto-disarm immediately so Frame N+1 incurs zero timestamp/pass/target overhead.
    STATE.store(STATE_FINALIZING, Ordering::Release);

    let active = ACTIVE_CAPTURE
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .take();
    let Some(active) = active else {
        STATE.store(STATE_IDLE, Ordering::Release);
        return;
    };

    // Extract native-resolution backbuffer bytes while GPU readback is retired.
    let backbuffer = backbuffer_rb.and_then(|(rb, fp)| {
        let info = fp.Footprint;
        let pitch = info.RowPitch as usize;
        let len = pitch.saturating_mul(info.Height as usize);
        if len == 0 {
            return None;
        }
        let mut ptr = std::ptr::null_mut();
        // SAFETY: synchronous `Host::execute` completed before calling `finalize_present`.
        unsafe {
            if rb.Map(0, None, Some(&mut ptr)).is_err() || ptr.is_null() {
                return None;
            }
            let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), len).to_vec();
            rb.Unmap(0, None);
            Some(NativeBackbufferFrame {
                width: info.Width,
                height: info.Height,
                row_pitch: pitch,
                format: info.Format,
                bytes,
            })
        }
    });

    // Collect intermediate target readbacks, landed GPU passes, state, frametimes, and tail log.
    let (captured_targets, skipped_targets) = targets::collect_completed_readbacks();
    let landed_passes = passes::take_all();
    let csm_now = crate::csm_stagger::snapshot();
    let csm_before = CSM_SKIPPED_BEFORE_FRAME.load(Ordering::Relaxed);
    let csm_delta = csm_now
        .skipped_c2
        .saturating_add(csm_now.skipped_c3)
        .saturating_sub(csm_before);
    let pass_csm_sum: u64 = landed_passes
        .iter()
        .map(|p| u64::from(p.meta.csm_skipped_draws))
        .sum();
    let csm_skipped_frame = if pass_csm_sum > 0 {
        pass_csm_sum
    } else {
        csm_delta
    };
    let omm_pol = crate::rt::omm_policy_snapshot();
    let pass_ctx = passes::PassFrameContext {
        frame_idx,
        csm_stagger_skipped_frame: csm_skipped_frame,
        omm_active: omm_pol.omm_enabled,
        omm_force_opaque: omm_pol.force_opaque_enabled,
    };

    let state = state::capture_state(frame_idx, active.pix_wpix);
    let frametimes = snapshot_frametimes();
    let tail_log = pegasus_core::logging::tail_lines();

    // Return state machine to IDLE immediately; background writer owns all remaining work.
    STATE.store(STATE_IDLE, Ordering::Release);

    enqueue_write_job(WriteJob {
        bundle_name: active.bundle_name,
        bundle_dir: active.bundle_dir,
        frame_idx,
        backbuffer,
        passes: landed_passes,
        pass_ctx,
        captured_targets,
        skipped_targets,
        state,
        frametimes,
        tail_log,
    });
}

struct WriterQueue {
    jobs: Mutex<Vec<WriteJob>>,
    wake: Condvar,
}

fn writer_queue() -> &'static Arc<WriterQueue> {
    static QUEUE: OnceLock<Arc<WriterQueue>> = OnceLock::new();
    QUEUE.get_or_init(|| {
        let q = Arc::new(WriterQueue {
            jobs: Mutex::new(Vec::new()),
            wake: Condvar::new(),
        });
        let bg = Arc::clone(&q);
        let _ = std::thread::Builder::new()
            .name(String::from("pegasus-diag-writer"))
            .spawn(move || writer_loop(bg));
        q
    })
}

fn enqueue_write_job(job: WriteJob) {
    let q = writer_queue();
    q.jobs.lock().unwrap_or_else(|p| p.into_inner()).push(job);
    q.wake.notify_one();
}

fn writer_loop(q: Arc<WriterQueue>) {
    loop {
        let job = {
            let mut guard = q.jobs.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if !guard.is_empty() {
                    break guard.remove(0);
                }
                guard = q.wake.wait(guard).unwrap_or_else(|p| p.into_inner());
            }
        };
        write_bundle(job);
    }
}

fn encode_native_backbuffer_png(frame: &NativeBackbufferFrame) -> Option<Vec<u8>> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 {
        return None;
    }
    match frame.format {
        dxgi::DXGI_FORMAT_R8G8B8A8_UNORM
        | dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | dxgi::DXGI_FORMAT_B8G8R8A8_UNORM
        | dxgi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => {
            let is_bgra = matches!(
                frame.format,
                dxgi::DXGI_FORMAT_B8G8R8A8_UNORM | dxgi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
            );
            let mut scanlines = Vec::with_capacity((w * 3 + 1) * h);
            for y in 0..h {
                scanlines.push(0u8);
                let row = &frame.bytes[y * frame.row_pitch..];
                for x in 0..w {
                    let px = &row[x * 4..x * 4 + 3];
                    if is_bgra {
                        scanlines.extend_from_slice(&[px[2], px[1], px[0]]);
                    } else {
                        scanlines.extend_from_slice(px);
                    }
                }
            }
            Some(crate::capture::encode_rgb8_png(
                frame.width,
                frame.height,
                &scanlines,
            ))
        }
        other => {
            // Supports HDR10 (`R10G10B10A2_UNORM`) and scRGB (`R16G16B16A16_FLOAT`) swap chains!
            let pic = crate::capture::texels::picture(
                other.0 as u32,
                w,
                h,
                frame.row_pitch,
                &frame.bytes,
            )?;
            let mut scanlines = Vec::with_capacity((w * 3 + 1) * h);
            for y in 0..h {
                scanlines.push(0u8);
                let row_off = y * w * 4;
                for x in 0..w {
                    let p = row_off + x * 4;
                    scanlines.extend_from_slice(&pic.rgba[p..p + 3]);
                }
            }
            Some(crate::capture::encode_rgb8_png(
                frame.width,
                frame.height,
                &scanlines,
            ))
        }
    }
}

fn write_file_logged(path: &Path, bytes: &[u8]) -> bool {
    match std::fs::write(path, bytes) {
        Ok(()) => true,
        Err(err) => {
            tracing::warn!(path = %path.display(), %err, "diag_snapshot: file write failed");
            false
        }
    }
}

fn write_bundle(job: WriteJob) {
    let started = Instant::now();
    let targets_dir = job.bundle_dir.join("targets");
    if let Err(err) = std::fs::create_dir_all(&targets_dir) {
        tracing::warn!(
            path = %job.bundle_dir.display(),
            %err,
            "diag_snapshot: unable to create snapshot directory"
        );
        return;
    }

    // 1. Native lossless output PNG (`frame_4k.png`)
    let mut frame_dims = (0u32, 0u32);
    let mut wrote_frame = false;
    if let Some(bb) = &job.backbuffer {
        frame_dims = (bb.width, bb.height);
        if let Some(png) = encode_native_backbuffer_png(bb) {
            wrote_frame = write_file_logged(&job.bundle_dir.join("frame_4k.png"), &png);
        }
    }

    // 2. 1-Frame GPU Pass X-Ray (`passes.json` & `passes.txt`)
    let passes_json = passes::format_passes_json(&job.passes, &job.pass_ctx);
    let passes_txt = passes::format_passes_txt(&job.passes, &job.pass_ctx);
    write_file_logged(&job.bundle_dir.join("passes.json"), passes_json.as_bytes());
    write_file_logged(&job.bundle_dir.join("passes.txt"), passes_txt.as_bytes());

    // 3. Intermediate render target previews (`targets/*.png` + `targets_manifest.json`)
    let mut manifest = Vec::with_capacity(job.captured_targets.len() + job.skipped_targets.len());
    let mut targets_written = 0usize;
    for target in &job.captured_targets {
        let rel = format!("targets/{}.png", target.name);
        let full = targets_dir.join(format!("{}.png", target.name));
        if let Some(png) = targets::encode_target_preview_png(target)
            && write_file_logged(&full, &png)
        {
            targets_written += 1;
            manifest.push(targets::TargetManifestEntry {
                name: target.name.to_owned(),
                file: Some(rel),
                format: Some(target.format_name.clone()),
                width: target.width,
                height: target.height,
                status: "captured",
                reason: None,
            });
        } else {
            manifest.push(targets::TargetManifestEntry {
                name: target.name.to_owned(),
                file: None,
                format: Some(target.format_name.clone()),
                width: target.width,
                height: target.height,
                status: "skipped",
                reason: Some(String::from("preview_encode_unsupported_format")),
            });
        }
    }
    manifest.extend(job.skipped_targets);
    let manifest_json = targets::format_manifest_json(job.frame_idx, &manifest);
    write_file_logged(
        &job.bundle_dir.join("targets_manifest.json"),
        manifest_json.as_bytes(),
    );

    // 4. `state.json`, `frametimes.csv`, `tail.log`
    let state_json = state::format_state_json(&job.state);
    write_file_logged(&job.bundle_dir.join("state.json"), state_json.as_bytes());

    let csv = format_frametimes_csv(&job.frametimes);
    write_file_logged(&job.bundle_dir.join("frametimes.csv"), csv.as_bytes());

    let mut tail_body = job.tail_log.join("\n");
    if !tail_body.is_empty() {
        tail_body.push('\n');
    }
    write_file_logged(&job.bundle_dir.join("tail.log"), tail_body.as_bytes());

    let elapsed_ms = started.elapsed().as_millis();
    let res_tag = if frame_dims.0 >= 3840 {
        "4K PNG".to_owned()
    } else if frame_dims.0 > 0 {
        format!("{}x{} PNG", frame_dims.0, frame_dims.1)
    } else {
        "PNG".to_owned()
    };
    let toast_detail = format!(
        "{} ({res_tag} + {} passes + {} targets)",
        job.bundle_name,
        job.passes.len(),
        targets_written
    );
    crate::overlay::show_toast(
        "DIAGNOSTIC SNAPSHOT SAVED",
        &toast_detail,
        Duration::from_secs(3),
    );

    tracing::info!(
        bundle = %job.bundle_name,
        dir = %job.bundle_dir.display(),
        frame = job.frame_idx,
        frame_png = wrote_frame,
        frame_w = frame_dims.0,
        frame_h = frame_dims.1,
        passes = job.passes.len(),
        targets = targets_written,
        frametimes = job.frametimes.len(),
        tail_lines = job.tail_log.len(),
        write_ms = elapsed_ms,
        toast = %toast_detail,
        "diag_snapshot: forensic bundle saved"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frametime_ring_wraps_at_300_preserving_order() {
        let mut ring = FrametimeRing::new();
        assert!(ring.snapshot().is_empty());
        for i in 1..=350u64 {
            ring.push(FrameSample {
                frame_idx: i,
                dt_ms: 16.0 + (i % 5) as f32 * 0.25,
                draws: 8000 + i as u32,
                dropped: 0,
                active_gpu_ms: if i % 2 == 0 { 11.5 } else { f32::NAN },
            });
        }
        let snap = ring.snapshot();
        assert_eq!(snap.len(), FRAMETIME_RING_CAP);
        assert_eq!(snap[0].frame_idx, 51);
        assert_eq!(snap[FRAMETIME_RING_CAP - 1].frame_idx, 350);

        let csv = format_frametimes_csv(&snap);
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines[0], "frame_idx,dt_ms,draws,dropped,active_gpu_ms");
        assert_eq!(lines.len(), FRAMETIME_RING_CAP + 1);
        assert!(lines[1].starts_with("51,"));
        assert!(lines[FRAMETIME_RING_CAP].ends_with(",11.500"));
    }

    #[test]
    fn backbuffer_png_encoder_handles_bgra_and_r10g10b10a2() {
        let bgra = NativeBackbufferFrame {
            width: 4,
            height: 2,
            row_pitch: 16,
            format: dxgi::DXGI_FORMAT_B8G8R8A8_UNORM,
            bytes: vec![0x40; 32],
        };
        let png = encode_native_backbuffer_png(&bgra).expect("bgra png");
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

        let hdr10 = NativeBackbufferFrame {
            width: 4,
            height: 2,
            row_pitch: 16,
            format: dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
            bytes: vec![0xFF; 32],
        };
        let png_hdr = encode_native_backbuffer_png(&hdr10).expect("hdr10 png");
        assert!(png_hdr.starts_with(b"\x89PNG\r\n\x1a\n"));
    }
}
