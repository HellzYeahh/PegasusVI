//! Prepare Game worker and the line protocol shared with the runtime.
//! Only typed progress and fixed user-facing messages reach the window.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, Command};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

use crate::runtime::{self, LauncherConfig};
use crate::settings_io::QuickSettings;

/// Pre-warming depth tier offered for fresh setups (`Smart` default; full pre-warmed caches
/// remain 100% compatible across all tiers).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrewarmTier {
    Full,
    #[default]
    Smart,
    Fast,
    Off,
}

#[allow(dead_code)]
impl PrewarmTier {
    pub const ALL: [Self; 4] = [Self::Full, Self::Smart, Self::Fast, Self::Off];

    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("full" | "all") => Self::Full,
            Some("fast" | "minimal" | "compute") => Self::Fast,
            Some("off" | "none" | "0" | "false" | "no") => Self::Off,
            _ => Self::Smart,
        }
    }

    pub const fn as_env(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Smart => "smart",
            Self::Fast => "fast",
            Self::Off => "off",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Full => "Full (all shaders & pipelines)",
            Self::Smart => "Smart (compute + drawn + baked)",
            Self::Fast => "Fast (compute + baked only)",
            Self::Off => "Off (compile lazily on demand)",
        }
    }
}

/// Maximum isolated stale local recipes tolerated on a full catalog (`>= 100` entries)
/// so a single stale `created-pipelines.bin` entry (`99672/99672 · 1 failed`) never fails
/// `Prepare Game`, while small plans and systemic failures still report `Partial`.
pub const fn max_tolerable_recipe_skips(total: u64) -> u64 {
    if total < 100 {
        0
    } else {
        let tenth_pct = total / 1000;
        if tenth_pct == 0 {
            1
        } else if tenth_pct > 32 {
            32
        } else {
            tenth_pct
        }
    }
}

/// Returns `true` when a `partial ... build_failed` report represents an otherwise complete
/// full-catalog prepare with only isolated stale recipe skip(s) within tolerance.
pub const fn is_resilient_stale_skip(
    wire_phase: &str,
    done: u64,
    total: u64,
    failed: u64,
    token: &str,
) -> bool {
    let valid_phase = matches!(wire_phase.as_bytes(), b"pipelines" | b"flush");
    let build_failed = matches!(token.as_bytes(), b"build_failed");
    valid_phase
        && build_failed
        && total >= 100
        && done == total
        && failed > 0
        && failed <= max_tolerable_recipe_skips(total)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Control {
    Pause,
    Resume,
    Cancel,
}

impl Control {
    fn send(self, input: &mut impl Write) -> io::Result<()> {
        input.write_all(match self {
            Self::Pause => b"pause\n",
            Self::Resume => b"resume\n",
            Self::Cancel => b"cancel\n",
        })?;
        input.flush()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Ready,
    Partial(&'static str),
    Cancelled,
    Failed(&'static str),
}

impl Outcome {
    pub fn notice(self) -> String {
        match self {
            Self::Ready => "Ready to Play · Shaders and listed pipelines saved".into(),
            Self::Partial(reason) => format!("Partially prepared · {reason}"),
            Self::Cancelled => "Cancelled · Prepare again to reuse saved work".into(),
            Self::Failed(reason) => format!("Preparation failed · {reason}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    phase: &'static str,
    done: u64,
    total: u64,
    failed: u64,
    pub paused: bool,
}

impl Progress {
    pub fn fraction(self) -> Option<f32> {
        (self.total != 0).then(|| self.done as f32 / self.total as f32)
    }

    pub fn counts(self) -> String {
        let mut text = format!("{} · {}", self.phase, self.done);
        if self.total != 0 {
            text.push_str(&format!(" / {}", self.total));
        }
        if self.failed != 0 {
            text.push_str(&format!(" · {} failed", self.failed));
        }
        text
    }
}

#[derive(Debug, Default)]
pub struct View {
    pub progress: Option<Progress>,
    pub outcome: Option<Outcome>,
    pub pending: Option<Control>,
}

impl View {
    pub fn begin() -> Self {
        Self {
            progress: Some(Progress {
                phase: "Checking install",
                done: 0,
                total: 0,
                failed: 0,
                paused: false,
            }),
            ..Self::default()
        }
    }

    pub fn active(&self) -> bool {
        self.progress.is_some() && self.outcome.is_none()
    }

    pub fn allows(&self, control: Control) -> bool {
        self.active()
            && match control {
                Control::Cancel => self.pending != Some(Control::Cancel),
                Control::Pause | Control::Resume => {
                    self.pending.is_none()
                        && self
                            .progress
                            .is_some_and(|p| p.paused == (control == Control::Resume))
                }
            }
    }

    pub fn update(&mut self, progress: Progress) {
        if matches!(
            (self.pending, progress.paused),
            (Some(Control::Pause), true) | (Some(Control::Resume), false)
        ) {
            self.pending = None;
        }
        self.progress = Some(progress);
    }

    pub fn status(&self) -> String {
        if let Some(outcome) = self.outcome {
            return outcome.notice();
        }
        let Some(p) = self.progress else {
            return "Prepare shaders and pipelines before you play.".into();
        };
        let state = match self.pending {
            Some(Control::Pause) => "Pausing",
            Some(Control::Resume) => "Resuming",
            Some(Control::Cancel) => "Cancelling",
            None if p.paused => "Paused",
            None => "Preparing",
        };
        format!("{state} · {}", p.counts())
    }
}

fn reason(token: &str) -> &'static str {
    match token {
        "invalid_install" => "Locate the game files",
        "unsupported_build" => "Unsupported game version",
        "invalid_catalog" => "Check the pipeline catalog",
        "no_catalog" => "No pipeline catalog found",
        "local_only" => "Only local pipelines were available",
        "incomplete_catalog" => "Incomplete pipeline catalog",
        "missing_shaders" => "Some shaders are missing",
        "no_shaders" => "No supported shaders found",
        "scan_failed" => "Could not read game shaders",
        "cache_unavailable" => "Cache unavailable",
        "device_unavailable" => "Graphics device unavailable",
        "worker_failed" => "Worker stopped unexpectedly",
        "write_failed" => "Could not save the cache",
        "overrides_failed" => "Check shader replacements",
        "build_failed" => "Some shaders or pipelines failed",
        "runtime_excluded" => "Runtime policy skipped some pipelines",
        "busy" | "in_use" => "Cache in use. Close other sessions and retry",
        _ => "Check the installation and retry",
    }
}

const PREFIX: &[u8] = b"PEGASUS_PREPARE_V1";
const INVALID: Outcome = Outcome::Failed("Missing or inconsistent runtime report");

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) fn example_progress(paused: bool) -> Progress {
    let mut p = parse(b"PEGASUS_PREPARE_V1 running pipelines 325 500 0 ok")
        .expect("synthetic protocol frame")
        .progress;
    p.paused = paused;
    p
}

struct Frame {
    progress: Progress,
    terminal: Option<(Outcome, i32)>,
}

fn parse(line: &[u8]) -> Option<Frame> {
    let mut parts = std::str::from_utf8(line).ok()?.split(' ');
    let number = |s: &str| {
        s.bytes()
            .all(|b| b.is_ascii_digit())
            .then(|| s.parse::<u64>().ok())
            .flatten()
    };
    if parts.next()?.as_bytes() != PREFIX {
        return None;
    }
    let state = parts.next()?;
    let wire_phase = parts.next()?;
    let phase = match wire_phase {
        "validate" => "Checking install",
        "scan" => "Finding shaders",
        "shaders" => "Translating shaders",
        "pipelines" => "Building pipelines",
        "flush" => "Saving and verifying",
        _ => return None,
    };
    let done = number(parts.next()?)?;
    let total = number(parts.next()?)?;
    let failed = number(parts.next()?)?;
    let token = parts.next()?;
    if parts.next().is_some()
        || failed > done
        || (total > 0 && done > total)
        || token.is_empty()
        || !token.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')
    {
        return None;
    }
    let terminal = match state {
        "running" | "paused" if token == "ok" => None,
        "complete" => {
            // Only the final verification of persisted output establishes readiness.
            if wire_phase != "flush" || total == 0 || done != total || failed != 0 || token != "ok"
            {
                return None;
            }
            Some((Outcome::Ready, 0))
        }
        "partial" => {
            if is_resilient_stale_skip(wire_phase, done, total, failed, token) {
                Some((Outcome::Ready, 3))
            } else {
                Some((Outcome::Partial(reason(token)), 3))
            }
        }
        "cancelled" => Some((Outcome::Cancelled, 4)),
        "error" => Some((Outcome::Failed(reason(token)), 1)),
        _ => return None,
    };
    Some(Frame {
        progress: Progress {
            phase,
            done,
            total,
            failed,
            paused: state == "paused",
        },
        terminal,
    })
}

#[derive(Default)]
struct Report {
    terminal: Option<(Outcome, i32)>,
    invalid: bool,
}

impl Report {
    fn finish(self, exit: Option<i32>) -> Outcome {
        match (self.terminal, exit) {
            (Some((outcome, expected)), Some(code))
                if !self.invalid && (code == expected || (expected == 1 && code == 2)) =>
            {
                outcome
            }
            _ => INVALID,
        }
    }
}

// Bound memory even when a diagnostic is huge. Drain the entire stream,
// including after a terminal frame, so a conflicting result fails closed.
fn read_report(mut stdout: impl BufRead, mut progress: impl FnMut(Progress)) -> io::Result<Report> {
    let mut result = Report::default();
    let mut line = Vec::new();
    loop {
        line.clear();
        if (&mut stdout).take(512).read_until(b'\n', &mut line)? == 0 {
            return Ok(result);
        }
        if line.last() != Some(&b'\n') {
            result.invalid |= line.starts_with(PREFIX);
            stdout.skip_until(b'\n')?;
            continue;
        }
        if !line.starts_with(PREFIX) {
            continue;
        }
        line.pop();
        if line.last() == Some(&b'\r') {
            line.pop();
        }
        match parse(&line) {
            Some(frame) if result.terminal.is_none() => {
                progress(frame.progress);
                result.terminal = frame.terminal;
            }
            _ => result.invalid = true,
        }
    }
}

pub fn run(
    root: &Path,
    config: &LauncherConfig,
    settings: &QuickSettings,
    controls: Receiver<Control>,
    progress: impl FnMut(Progress) + Send,
) -> Outcome {
    let Ok(mut cmd) = runtime::prepare_command(root, config, settings) else {
        return Outcome::Failed("Locate the game and check the runtime");
    };
    if ["cache", "data", "logs"]
        .iter()
        .any(|dir| std::fs::create_dir_all(root.join(dir)).is_err())
    {
        return Outcome::Failed("Cache or data folder unavailable");
    }
    let log_path = root.join("logs").join("prepare.log");
    drive(&mut cmd, Some(&log_path), controls, progress)
        .unwrap_or(Outcome::Failed("Could not run preparation"))
}

fn drive(
    cmd: &mut Command,
    stderr_log_path: Option<&Path>,
    controls: Receiver<Control>,
    progress: impl FnMut(Progress) + Send,
) -> io::Result<Outcome> {
    let mut child = cmd.spawn()?;
    let stdout = child.stdout.take().expect("piped stdout");
    let mut stderr = child.stderr.take().expect("piped stderr");
    let log_file = stderr_log_path.and_then(|p| std::fs::File::create(p).ok());
    std::thread::scope(|scope| {
        let result = (|| {
            let diagnostics = std::thread::Builder::new().spawn_scoped(scope, move || {
                if let Some(mut f) = log_file {
                    io::copy(&mut stderr, &mut f)
                } else {
                    io::copy(&mut stderr, &mut io::sink())
                }
            })?;
            let output = std::thread::Builder::new()
                .spawn_scoped(scope, move || read_report(BufReader::new(stdout), progress))?;
            let code = supervise(&mut child, controls)?;
            diagnostics
                .join()
                .map_err(|_| io::Error::other("stderr worker"))??;
            let report = output
                .join()
                .map_err(|_| io::Error::other("stdout worker"))??;
            Ok(report.finish(code))
        })();
        // Reap our own child on setup or transport failure. Normal cancellation
        // always lets the backend drain outstanding writes before exit.
        if result.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }
        result
    })
}

fn supervise(child: &mut Child, controls: Receiver<Control>) -> io::Result<Option<i32>> {
    let mut input = child.stdin.take().expect("piped stdin");
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(status.code());
        }
        let control = match controls.recv_timeout(Duration::from_millis(60)) {
            Ok(control) => control,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => Control::Cancel,
        };
        // A command may race a normal exit. The final frame and exit code
        // remain authoritative even if the backend already closed its pipe.
        if control.send(&mut input).is_err() || control == Control::Cancel {
            drop(input);
            return Ok(child.wait()?.code());
        }
    }
}
