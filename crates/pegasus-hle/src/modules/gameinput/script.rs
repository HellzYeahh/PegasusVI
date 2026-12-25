//! Deterministic scripted gamepad playback for automated PegasusVI runs.
//!
//! Configured via `PEGASUS_INPUT_SCRIPT=<path>`. When loaded, host pad slot 0
//! is guaranteed connected and overlays timed or frame-indexed script actions
//! onto whatever physical pad (if any) occupies slot 0.
//!
//! Script grammar (one directive per line, `#` starts a comment):
//! - `<seconds>s` or `f<frame>` specifies when the directive fires.
//! - `press <button> [<ms>]`: press and release after `<ms>` (default 150 ms).
//! - `down <button>` / `up <button>`: latch or release a button bit.
//! - `stick <l|r> <x> <y>`: override stick axes in `[-1.0, 1.0]` (`0 0` restores host).
//! - `trigger <l|r> <v>`: override trigger in `[0.0, 1.0]` (`0` restores host).
//! - `prompts <auto|pc|xbox|playstation>`: switch live button prompt preference.
//! - `device <kbm|xbox|playstation>`: simulate active input device for `Auto` prompt mode.
//! - `mouse <dx_cps> <dy_cps>`: continuous synthetic 1 kHz mouse look sweep (`0 0` stops).
//! - `menu <open|frame_warp|close>`: open/close F1 Settings Menu for automated verification.
//!
//! Directives that come due at the same poll run in file order.

use std::collections::VecDeque;
use std::fmt;
use std::path::PathBuf;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, RumbleSink, Source, UP, VIEW, X, Y,
};

const DEFAULT_PULSE_MS: u64 = 150;
const WINDOWS_TO_UNIX_EPOCH_SECS: u64 = 11_644_473_600;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HandSide {
    Left,
    Right,
}

impl HandSide {
    fn from_token(token: &str) -> Result<Self, String> {
        match token.as_bytes() {
            [b'l' | b'L'] => Ok(Self::Left),
            [b'r' | b'R'] => Ok(Self::Right),
            _ => Err(format!("invalid side `{token}` (expected `l` or `r`)")),
        }
    }

    const fn tag(self) -> &'static str {
        match self {
            Self::Left => "l",
            Self::Right => "r",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TriggerPoint {
    AtElapsed(Duration),
    AtFrame(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceKind {
    Kbm,
    Xbox,
    PlayStation,
}

impl DeviceKind {
    fn from_token(token: &str) -> Result<Self, String> {
        match token.to_ascii_lowercase().as_str() {
            "kbm" | "mnk" | "pc" | "keyboard" => Ok(Self::Kbm),
            "xbox" => Ok(Self::Xbox),
            "playstation" | "ps" | "dualsense" => Ok(Self::PlayStation),
            _ => Err(format!(
                "invalid device `{token}` (expected `kbm`, `xbox`, or `playstation`)"
            )),
        }
    }

    const fn tag(self) -> &'static str {
        match self {
            Self::Kbm => "kbm",
            Self::Xbox => "xbox",
            Self::PlayStation => "playstation",
        }
    }
}

static SYNTH_MOUSE_ACTIVE: AtomicBool = AtomicBool::new(false);
static SYNTH_RATE_X_BITS: AtomicU32 = AtomicU32::new(0);
static SYNTH_RATE_Y_BITS: AtomicU32 = AtomicU32::new(0);
static SYNTH_PUMP_ONCE: Once = Once::new();

/// Returns `true` while an active `PEGASUS_INPUT_SCRIPT` `mouse` sweep directive is running.
#[inline]
pub(crate) fn synth_mouse_active() -> bool {
    SYNTH_MOUSE_ACTIVE.load(Ordering::Acquire)
}

fn ensure_synth_mouse_pump() {
    SYNTH_PUMP_ONCE.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("pegasus-script-mouse".into())
            .spawn(|| {
                let mut frac_x = 0.0_f64;
                let mut frac_y = 0.0_f64;
                let mut prev = Instant::now();
                loop {
                    if !SYNTH_MOUSE_ACTIVE.load(Ordering::Acquire) {
                        frac_x = 0.0;
                        frac_y = 0.0;
                        std::thread::sleep(Duration::from_millis(10));
                        prev = Instant::now();
                        continue;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                    let now = Instant::now();
                    let dt = now.duration_since(prev).as_secs_f64().min(0.05);
                    prev = now;
                    if !pegasus_core::warp_input::is_gameplay_camera_active() {
                        frac_x = 0.0;
                        frac_y = 0.0;
                        continue;
                    }
                    let rx = f64::from(f32::from_bits(SYNTH_RATE_X_BITS.load(Ordering::Relaxed)));
                    let ry = f64::from(f32::from_bits(SYNTH_RATE_Y_BITS.load(Ordering::Relaxed)));
                    frac_x += rx * dt;
                    frac_y += ry * dt;
                    let ix = frac_x.trunc() as i64;
                    let iy = frac_y.trunc() as i64;
                    frac_x -= ix as f64;
                    frac_y -= iy as f64;
                    if (ix | iy) != 0 {
                        pegasus_core::warp_input::push_raw_mouse_delta(ix, iy);
                        crate::mousehook::add_motion_i64(ix, iy);
                    }
                }
            });
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MenuActionMode {
    Open,
    FrameWarp,
    Close,
}

impl MenuActionMode {
    fn from_token(token: &str) -> Result<Self, String> {
        match token.to_ascii_lowercase().as_str() {
            "open" | "display" => Ok(Self::Open),
            "frame_warp" | "warp" => Ok(Self::FrameWarp),
            "close" | "hide" => Ok(Self::Close),
            _ => Err(format!(
                "invalid menu mode `{token}` (expected `open`, `frame_warp`, or `close`)"
            )),
        }
    }

    const fn tag(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::FrameWarp => "frame_warp",
            Self::Close => "close",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ScriptAction {
    Pulse { mask: u32, hold: Duration },
    Hold(u32),
    Release(u32),
    Stick { side: HandSide, x: f32, y: f32 },
    Trigger { side: HandSide, value: f32 },
    SetPrompts(pegasus_game::prompts::PromptPreference),
    SetDevice(DeviceKind),
    MouseSweep { dx_cps: f32, dy_cps: f32 },
    SetMenu(MenuActionMode),
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ScriptEntry {
    trigger: TriggerPoint,
    action: ScriptAction,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ScriptParseError {
    line: usize,
    reason: String,
}

impl fmt::Display for ScriptParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.reason)
    }
}

fn resolve_button_mask(token: &str) -> Result<u32, String> {
    match token.to_ascii_uppercase().as_str() {
        "A" => Ok(A),
        "B" => Ok(B),
        "X" => Ok(X),
        "Y" => Ok(Y),
        "MENU" => Ok(MENU),
        "VIEW" => Ok(VIEW),
        "UP" => Ok(UP),
        "DOWN" => Ok(DOWN),
        "LEFT" => Ok(LEFT),
        "RIGHT" => Ok(RIGHT),
        "LEFT_SHOULDER" => Ok(LEFT_SHOULDER),
        "RIGHT_SHOULDER" => Ok(RIGHT_SHOULDER),
        "LEFT_STICK" => Ok(LEFT_STICK),
        "RIGHT_STICK" => Ok(RIGHT_STICK),
        _ => Err(format!("unrecognized gamepad button `{token}`")),
    }
}

fn format_button_mask(mask: u32) -> &'static str {
    match mask {
        A => "A",
        B => "B",
        X => "X",
        Y => "Y",
        MENU => "MENU",
        VIEW => "VIEW",
        UP => "UP",
        DOWN => "DOWN",
        LEFT => "LEFT",
        RIGHT => "RIGHT",
        LEFT_SHOULDER => "LEFT_SHOULDER",
        RIGHT_SHOULDER => "RIGHT_SHOULDER",
        LEFT_STICK => "LEFT_STICK",
        RIGHT_STICK => "RIGHT_STICK",
        _ => "UNKNOWN",
    }
}

impl fmt::Display for ScriptAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Pulse { mask, hold } => {
                write!(
                    f,
                    "press {} ({} ms)",
                    format_button_mask(mask),
                    hold.as_millis()
                )
            }
            Self::Hold(mask) => write!(f, "down {}", format_button_mask(mask)),
            Self::Release(mask) => write!(f, "up {}", format_button_mask(mask)),
            Self::Stick { side, x, y } => write!(f, "stick {} {x} {y}", side.tag()),
            Self::Trigger { side, value } => write!(f, "trigger {} {value}", side.tag()),
            Self::SetPrompts(pref) => write!(f, "prompts {}", pref.as_str()),
            Self::SetDevice(dev) => write!(f, "device {}", dev.tag()),
            Self::MouseSweep { dx_cps, dy_cps } => write!(f, "mouse {dx_cps} {dy_cps}"),
            Self::SetMenu(mode) => write!(f, "menu {}", mode.tag()),
        }
    }
}

fn parse_trigger_token(token: &str) -> Result<TriggerPoint, String> {
    if let Some(frame_str) = token.strip_prefix('f') {
        let frame =
            str::parse::<u64>(frame_str).map_err(|_| format!("invalid frame index `{token}`"))?;
        return Ok(TriggerPoint::AtFrame(frame));
    }
    if let Some(secs_str) = token.strip_suffix('s') {
        let secs = str::parse::<f64>(secs_str)
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .and_then(|v| Duration::try_from_secs_f64(v).ok())
            .ok_or_else(|| format!("invalid timestamp `{token}`"))?;
        return Ok(TriggerPoint::AtElapsed(secs));
    }
    Err(format!(
        "invalid trigger `{token}` (expected `<sec>s` or `f<frame>`)"
    ))
}

fn parse_bounded_axis(token: &str, min_val: f32) -> Result<f32, String> {
    token
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v >= min_val && *v <= 1.0)
        .ok_or_else(|| format!("axis value `{token}` outside [{min_val}, 1.0]"))
}

fn parse_action_tokens(tokens: &[&str]) -> Result<ScriptAction, String> {
    match tokens {
        ["press", btn] => Ok(ScriptAction::Pulse {
            mask: resolve_button_mask(btn)?,
            hold: Duration::from_millis(DEFAULT_PULSE_MS),
        }),
        ["press", btn, duration_ms] => {
            let ms = str::parse::<u64>(duration_ms)
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("invalid hold duration `{duration_ms}` ms"))?;
            Ok(ScriptAction::Pulse {
                mask: resolve_button_mask(btn)?,
                hold: Duration::from_millis(ms),
            })
        }
        ["down", btn] => Ok(ScriptAction::Hold(resolve_button_mask(btn)?)),
        ["up", btn] => Ok(ScriptAction::Release(resolve_button_mask(btn)?)),
        ["stick", side, x, y] => Ok(ScriptAction::Stick {
            side: HandSide::from_token(side)?,
            x: parse_bounded_axis(x, -1.0)?,
            y: parse_bounded_axis(y, -1.0)?,
        }),
        ["trigger", side, val] => Ok(ScriptAction::Trigger {
            side: HandSide::from_token(side)?,
            value: parse_bounded_axis(val, 0.0)?,
        }),
        ["prompts", mode] => pegasus_game::prompts::PromptPreference::parse(mode)
            .map(ScriptAction::SetPrompts)
            .ok_or_else(|| {
                format!("invalid prompts mode `{mode}` (expected auto, pc, xbox, or playstation)")
            }),
        ["device", dev] => Ok(ScriptAction::SetDevice(DeviceKind::from_token(dev)?)),
        ["mouse", dx, dy] => {
            let parse_rate = |tok: &str| -> Result<f32, String> {
                tok.parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite() && v.abs() <= 50_000.0)
                    .ok_or_else(|| format!("mouse rate `{tok}` outside [-50000, 50000] counts/sec"))
            };
            Ok(ScriptAction::MouseSweep {
                dx_cps: parse_rate(dx)?,
                dy_cps: parse_rate(dy)?,
            })
        }
        ["menu", mode] => Ok(ScriptAction::SetMenu(MenuActionMode::from_token(mode)?)),
        _ => Err(String::from(
            "unknown directive (supported: press, down, up, stick, trigger, prompts, device, mouse, menu)",
        )),
    }
}

fn parse_script(content: &str) -> Result<Vec<ScriptEntry>, ScriptParseError> {
    let mut entries = Vec::new();
    for (idx, raw_line) in content.lines().enumerate() {
        let stripped = raw_line.split('#').next().unwrap_or("");
        let mut iter = stripped.split_whitespace();
        let Some(head) = iter.next() else {
            continue;
        };
        let tail: Vec<&str> = iter.collect();
        let line = idx + 1;
        let trigger =
            parse_trigger_token(head).map_err(|reason| ScriptParseError { line, reason })?;
        let action =
            parse_action_tokens(&tail).map_err(|reason| ScriptParseError { line, reason })?;
        entries.push(ScriptEntry { trigger, action });
    }
    Ok(entries)
}

#[derive(Clone, Copy, Debug)]
struct ActivePulse {
    release_at: Instant,
    mask: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct OverlayPad {
    held_buttons: u32,
    left_stick: Option<(f32, f32)>,
    right_stick: Option<(f32, f32)>,
    left_trigger: Option<f32>,
    right_trigger: Option<f32>,
}

impl OverlayPad {
    fn compose(&self, mut composed: PadState) -> PadState {
        composed.buttons |= self.held_buttons;
        if let Some(lt) = self.left_trigger {
            composed.left_trigger = lt;
        }
        if let Some(rt) = self.right_trigger {
            composed.right_trigger = rt;
        }
        if let Some((lx, ly)) = self.left_stick {
            composed.left_x = lx;
            composed.left_y = ly;
        }
        if let Some((rx, ry)) = self.right_stick {
            composed.right_x = rx;
            composed.right_y = ry;
        }
        composed
    }
}

/// Dual-queue scheduler separating wall-clock directives from frame-indexed
/// directives while preserving exact file order on simultaneous ties.
struct ScriptTimeline {
    origin: Instant,
    timed_queue: VecDeque<(Duration, usize, ScriptAction)>,
    frame_queue: VecDeque<(u64, usize, ScriptAction)>,
    pulses: Vec<ActivePulse>,
    overlay: OverlayPad,
}

impl ScriptTimeline {
    fn new(origin: Instant, entries: Vec<ScriptEntry>) -> Self {
        let mut timed = Vec::new();
        let mut framed = Vec::new();
        for (seq, entry) in entries.into_iter().enumerate() {
            match entry.trigger {
                TriggerPoint::AtElapsed(at) => timed.push((at, seq, entry.action)),
                TriggerPoint::AtFrame(frame) => framed.push((frame, seq, entry.action)),
            }
        }
        timed.sort_by_key(|&(at, seq, _)| (at, seq));
        framed.sort_by_key(|&(frame, seq, _)| (frame, seq));
        Self {
            origin,
            timed_queue: timed.into(),
            frame_queue: framed.into(),
            pulses: Vec::new(),
            overlay: OverlayPad::default(),
        }
    }

    fn advance_at(&mut self, now: Instant, current_frame: u64) {
        // Release expired pulses before firing newly due directives so a pulse
        // triggered during this tick always survives at least one reading.
        let held = &mut self.overlay.held_buttons;
        self.pulses.retain(|pulse| {
            if pulse.release_at <= now {
                *held &= !pulse.mask;
                false
            } else {
                true
            }
        });

        let elapsed = now.saturating_duration_since(self.origin);
        // Every directive that has come due by this poll runs in file order,
        // regardless of whether it arrived via elapsed time or frame index.
        let mut due: Vec<(usize, ScriptAction)> = Vec::new();
        while let Some(&(at, _, _)) = self.timed_queue.front() {
            if elapsed < at {
                break;
            }
            if let Some((_, seq, action)) = self.timed_queue.pop_front() {
                due.push((seq, action));
            }
        }
        while let Some(&(frame, _, _)) = self.frame_queue.front() {
            if current_frame < frame {
                break;
            }
            if let Some((_, seq, action)) = self.frame_queue.pop_front() {
                due.push((seq, action));
            }
        }
        due.sort_unstable_by_key(|&(seq, _)| seq);
        for (_, action) in due {
            tracing::debug!(
                frame = current_frame,
                elapsed_s = format_args!("{:.2}", elapsed.as_secs_f64()),
                %action,
                "scripted input: executing directive"
            );
            self.apply_action(action, now);
        }
    }

    fn apply_action(&mut self, action: ScriptAction, now: Instant) {
        match action {
            ScriptAction::Pulse { mask, hold } => {
                self.overlay.held_buttons |= mask;
                self.pulses.push(ActivePulse {
                    release_at: now + hold,
                    mask,
                });
            }
            ScriptAction::Hold(mask) => {
                self.overlay.held_buttons |= mask;
            }
            ScriptAction::Release(mask) => {
                self.overlay.held_buttons &= !mask;
            }
            ScriptAction::Stick { side, x, y } => {
                let target = if x == 0.0 && y == 0.0 {
                    None
                } else {
                    Some((x, y))
                };
                match side {
                    HandSide::Left => self.overlay.left_stick = target,
                    HandSide::Right => self.overlay.right_stick = target,
                }
            }
            ScriptAction::Trigger { side, value } => {
                let target = if value == 0.0 { None } else { Some(value) };
                match side {
                    HandSide::Left => self.overlay.left_trigger = target,
                    HandSide::Right => self.overlay.right_trigger = target,
                }
            }
            ScriptAction::SetPrompts(pref) => {
                #[cfg(windows)]
                pegasus_game::prompts::hook::set_preference(pref);
                #[cfg(not(windows))]
                let _ = pref;
            }
            ScriptAction::SetDevice(dev) => {
                #[cfg(windows)]
                match dev {
                    DeviceKind::Kbm => pegasus_game::prompts::hook::set_active_input(false, false),
                    DeviceKind::Xbox => pegasus_game::prompts::hook::set_active_input(true, false),
                    DeviceKind::PlayStation => {
                        pegasus_game::prompts::hook::set_active_input(true, true)
                    }
                }
                #[cfg(not(windows))]
                let _ = dev;
            }
            ScriptAction::MouseSweep { dx_cps, dy_cps } => {
                let active = dx_cps.abs() > 0.0 || dy_cps.abs() > 0.0;
                SYNTH_RATE_X_BITS.store(dx_cps.to_bits(), Ordering::Relaxed);
                SYNTH_RATE_Y_BITS.store(dy_cps.to_bits(), Ordering::Relaxed);
                SYNTH_MOUSE_ACTIVE.store(active, Ordering::Release);
                if active {
                    ensure_synth_mouse_pump();
                }
            }
            ScriptAction::SetMenu(mode) => {
                let target = match mode {
                    MenuActionMode::Open => Some(false),
                    MenuActionMode::FrameWarp => Some(true),
                    MenuActionMode::Close => None,
                };
                crate::settings::set_script_menu_view(target);
            }
        }
    }

    fn compose(&self, host: PadState) -> PadState {
        self.overlay.compose(host)
    }
}

struct ScriptSource {
    inner: Box<dyn Source>,
    timeline: ScriptTimeline,
}

impl Source for ScriptSource {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        let physical = self.inner.pad(slot);
        if slot == 0 {
            self.timeline
                .advance_at(Instant::now(), pegasus_gpu::frame::frame_index());
            Some(self.timeline.compose(physical.unwrap_or_default()))
        } else {
            physical
        }
    }

    fn keys(&mut self) -> Vec<KeyState> {
        self.inner.keys()
    }

    fn create_rumble_sink(&self) -> RumbleSink {
        self.inner.create_rumble_sink()
    }
}

#[cfg(windows)]
fn resolve_process_origin() -> Instant {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};

    let mut created = FILETIME::default();
    let mut exited = FILETIME::default();
    let mut kernel_time = FILETIME::default();
    let mut user_time = FILETIME::default();
    // SAFETY: `GetCurrentProcess` returns a valid pseudo-handle; all FILETIME pointers are writable.
    let ok = unsafe {
        let proc_handle = GetCurrentProcess();
        GetProcessTimes(
            proc_handle,
            &mut created,
            &mut exited,
            &mut kernel_time,
            &mut user_time,
        ) != 0
    };
    let anchor = Instant::now();
    if !ok {
        tracing::warn!("scripted input: GetProcessTimes failed; anchoring script clock to now");
        return anchor;
    }

    let ticks_100ns = (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime);
    if ticks_100ns == 0 {
        tracing::warn!("scripted input: zero creation FILETIME; anchoring script clock to now");
        return anchor;
    }
    let created_since_1601 = Duration::from_nanos(ticks_100ns.saturating_mul(100));
    let unix_elapsed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let wall_since_1601 =
        unix_elapsed.saturating_add(Duration::from_secs(WINDOWS_TO_UNIX_EPOCH_SECS));

    match wall_since_1601
        .checked_sub(created_since_1601)
        .and_then(|age| anchor.checked_sub(age))
    {
        Some(origin) => origin,
        None => {
            tracing::warn!("scripted input: clock skew computing process age; anchoring to now");
            anchor
        }
    }
}

#[cfg(not(windows))]
fn resolve_process_origin() -> Instant {
    Instant::now()
}

/// Wraps `inner` with scripted playback on slot 0 when `PEGASUS_INPUT_SCRIPT`
/// points to a valid script file; returns `inner` unchanged otherwise.
pub(super) fn attach(inner: Box<dyn Source>) -> Box<dyn Source> {
    let Some(raw_path) =
        pegasus_core::env::var_os("PEGASUS_INPUT_SCRIPT").filter(|v| !v.is_empty())
    else {
        return inner;
    };
    let script_path = PathBuf::from(raw_path);
    let content = match std::fs::read_to_string(&script_path) {
        Ok(raw_script) => raw_script,
        Err(err) => {
            tracing::warn!(
                path = %script_path.display(),
                error = %err,
                "scripted input: unable to read script file; running live input only"
            );
            return inner;
        }
    };
    let entries = match parse_script(&content) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::warn!(
                path = %script_path.display(),
                %err,
                "scripted input: rejected malformed script; running live input only"
            );
            return inner;
        }
    };
    let origin = resolve_process_origin();
    tracing::info!(
        path = %script_path.display(),
        directives = entries.len(),
        process_age_s = format_args!("{:.1}", origin.elapsed().as_secs_f64()),
        "scripted input: active on host pad slot 0"
    );
    let timeline = ScriptTimeline::new(origin, entries);
    Box::new(ScriptSource { inner, timeline })
}

#[cfg(test)]
mod script_unit_tests {
    use std::time::{Duration, Instant};

    use super::{
        A, B, DEFAULT_PULSE_MS, HandSide, LEFT_SHOULDER, MENU, PadState, ScriptAction, ScriptEntry,
        ScriptTimeline, TriggerPoint, X, parse_script,
    };

    #[test]
    fn directives_due_at_one_poll_run_in_file_order() {
        let poll_once = |text: &str, age: Duration, frame: u64| {
            let now = Instant::now();
            let mut timeline = ScriptTimeline::new(now - age, parse_script(text).unwrap());
            timeline.advance_at(now, frame);
            timeline.compose(PadState::default())
        };
        // `down a` comes later in time but earlier in the file: `up a` wins.
        let pad = poll_once("2s down a\n1s up a\n", Duration::from_secs(3), 0);
        assert_eq!(pad.buttons, 0);
        let pad = poll_once("1s up a\n2s down a\n", Duration::from_secs(3), 0);
        assert_eq!(pad.buttons, A);
        // Frame and time directives interleave by line, not by queue.
        let mixed = "0s press b 100\n0.5s trigger r 0.75\nf0 down a\n0s down a\n0s down x\nf0 up x\n0s trigger r 0\n";
        let pad = poll_once(mixed, Duration::from_millis(1250), 0);
        assert_eq!(pad.buttons, A | B);
        assert_eq!(pad.right_trigger, 0.0);
        // Only due directives run; the rest wait for their moment.
        let late = "1s down up\n1.5s stick l 0 0\n9s up a\nf999999 stick l 0.5 0.5\n0.5s up up\n1.5s up x\n";
        let pad = poll_once(late, Duration::from_secs(3), 0);
        assert_eq!(pad.buttons, 0);
    }

    #[test]
    fn parses_all_directives_comments_and_case_insensitivity() {
        let text = "\
            # header comment\n\
            \n\
            1.5s press a\n\
            f10 press menu 250 # custom hold\n\
            2s down left_shoulder\n\
            3s up LEFT_SHOULDER\n\
            f20 stick L -0.5 0.75\n\
            f30 trigger R 0.9\n\
            4s mouse 1200 -50\n\
            5s menu frame_warp\n\
            6s menu close\n";
        let entries = parse_script(text).expect("valid script");
        assert_eq!(entries.len(), 9);
        assert_eq!(
            entries[0],
            ScriptEntry {
                trigger: TriggerPoint::AtElapsed(Duration::from_millis(1500)),
                action: ScriptAction::Pulse {
                    mask: A,
                    hold: Duration::from_millis(DEFAULT_PULSE_MS),
                },
            }
        );
        assert_eq!(
            entries[1],
            ScriptEntry {
                trigger: TriggerPoint::AtFrame(10),
                action: ScriptAction::Pulse {
                    mask: MENU,
                    hold: Duration::from_millis(250),
                },
            }
        );
        assert_eq!(entries[2].action, ScriptAction::Hold(LEFT_SHOULDER));
        assert_eq!(entries[3].action, ScriptAction::Release(LEFT_SHOULDER));
        assert_eq!(
            entries[4].action,
            ScriptAction::Stick {
                side: HandSide::Left,
                x: -0.5,
                y: 0.75,
            }
        );
        assert_eq!(
            entries[5].action,
            ScriptAction::Trigger {
                side: HandSide::Right,
                value: 0.9,
            }
        );
    }

    #[test]
    fn rejects_invalid_lines_with_exact_line_number() {
        let bad_btn = parse_script("1s press A\n2s down NOPE\n").unwrap_err();
        assert_eq!(bad_btn.line, 2);

        let bad_hold = parse_script("1s press A 0\n").unwrap_err();
        assert_eq!(bad_hold.line, 1);

        let bad_trigger_range = parse_script("# ok\n\n0.5s trigger l -0.1\n").unwrap_err();
        assert_eq!(bad_trigger_range.line, 3);

        let bad_time = parse_script("-1s down A\n").unwrap_err();
        assert_eq!(bad_time.line, 1);
    }

    #[test]
    fn timeline_preserves_file_order_across_mixed_time_and_frame_triggers() {
        // Directive 1 (frame 5) sets A down; Directive 2 (1s) sets A up.
        // If both become due on the same poll, file order must leave A up.
        let entries = parse_script("f5 down A\n1s up A\n").expect("valid");
        let t0 = Instant::now();
        let mut tl = ScriptTimeline::new(t0, entries);
        tl.advance_at(t0 + Duration::from_secs(2), 10);
        assert_eq!(tl.compose(PadState::default()).buttons, 0);

        // Reversed order: up then down leaves A down.
        let entries_rev = parse_script("1s up A\nf5 down A\n").expect("valid");
        let mut tl_rev = ScriptTimeline::new(t0, entries_rev);
        tl_rev.advance_at(t0 + Duration::from_secs(2), 10);
        assert_eq!(tl_rev.compose(PadState::default()).buttons, A);
    }

    #[test]
    fn pulse_expires_and_stick_or_trigger_zero_restores_host() {
        let text = "\
            0.1s press B 100\n\
            0.1s stick l 0.8 -0.4\n\
            0.1s trigger r 0.6\n\
            0.3s stick l 0 0\n\
            0.3s trigger r 0\n";
        let t0 = Instant::now();
        let mut tl = ScriptTimeline::new(t0, parse_script(text).expect("valid"));

        let host = PadState {
            buttons: X,
            left_x: -0.25,
            left_y: 0.5,
            right_trigger: 0.2,
            ..Default::default()
        };

        tl.advance_at(t0 + Duration::from_millis(100), 1);
        let merged = tl.compose(host);
        assert_eq!(merged.buttons, X | B);
        assert_eq!((merged.left_x, merged.left_y), (0.8, -0.4));
        assert_eq!(merged.right_trigger, 0.6);

        // Pulse expires at t0 + 200ms.
        tl.advance_at(t0 + Duration::from_millis(200), 2);
        assert_eq!(tl.compose(host).buttons, X);

        // Zero stick and zero trigger restore host axes at t0 + 300ms.
        tl.advance_at(t0 + Duration::from_millis(300), 3);
        let restored = tl.compose(host);
        assert_eq!((restored.left_x, restored.left_y), (-0.25, 0.5));
        assert_eq!(restored.right_trigger, 0.2);
    }

    #[test]
    fn parses_prompts_and_device_directives_and_rejects_invalid_values() {
        let parsed = parse_script(
            "1s prompts pc\n2s prompts playstation\n3s prompts xbox\n4s prompts auto\n5s device kbm\n6s device xbox\n7s device ps\n",
        )
        .expect("valid prompt and device directives");
        assert_eq!(parsed.len(), 7);
        assert!(parse_script("1s prompts gamecube\n").is_err());
        assert!(parse_script("1s device n64\n").is_err());
    }
}
