//! Window-side ownership of the asynchronous Prepare Game worker.

use super::{Control, Outcome, ToastTone, WM_APP_WORKER, WindowApp, WorkerEvent};
use crate::runtime::{pegasus_exe_path, settings_ini_path};
use crate::settings_io::load_quick_settings;
use crate::shaders::prepare::{self, View};
use crate::ui::LauncherState;
use std::path::PathBuf;
use std::process::Child;
use std::sync::mpsc;
use std::time::SystemTime;
use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::UI::WindowsAndMessaging::PostMessageW;

// Compare what the worker actually used, including settings outside Quick
// Settings. Read on launch, focus and completion, never in the paint path.
#[derive(PartialEq, Eq)]
pub(super) struct Inputs {
    title: PathBuf,
    title_time: SystemTime,
    runner_time: SystemTime,
    ini: Option<Vec<u8>>,
    debug: bool,
}

impl Inputs {
    pub(super) fn capture(state: &LauncherState) -> Option<Self> {
        let root = &state.runtime_root;
        let title = state.config.title_exe()?;
        let ini = match std::fs::read(settings_ini_path(root)) {
            Ok(bytes) => Some(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(_) => return None,
        };
        Some(Self {
            title_time: title.metadata().ok()?.modified().ok()?,
            runner_time: pegasus_exe_path(root).metadata().ok()?.modified().ok()?,
            title,
            ini,
            debug: state.config.d3d12_debug,
        })
    }

    fn current(&self, state: &LauncherState) -> bool {
        Self::capture(state).as_ref() == Some(self)
    }

    fn checked(outcome: Outcome, started: Option<&Self>, state: &LauncherState) -> Outcome {
        if outcome == Outcome::Ready && !started.is_some_and(|inputs| inputs.current(state)) {
            Outcome::Partial("Settings or game files changed. Prepare again")
        } else {
            outcome
        }
    }
}

pub(super) fn notify(hwnd: usize, tx: &mpsc::Sender<WorkerEvent>, event: WorkerEvent) {
    if tx.send(event).is_ok() {
        // No pointer or shared state is passed through the message queue.
        unsafe {
            let _ = PostMessageW(
                Some(HWND(hwnd as *mut _)),
                WM_APP_WORKER,
                WPARAM(0),
                LPARAM(0),
            );
        }
    }
}

impl WindowApp {
    pub(super) fn refresh_settings(&mut self) {
        let settings = load_quick_settings(&settings_ini_path(&self.state.runtime_root));
        if self.state.quick_settings != settings
            || (self.state.prepare.outcome == Some(Outcome::Ready)
                && !self
                    .prepare_inputs
                    .as_ref()
                    .is_some_and(|inputs| inputs.current(&self.state)))
        {
            self.state.invalidate_preparation();
        }
        self.state.quick_settings = settings;
        self.generator_request = super::generator_request(&self.state);
    }

    pub(super) fn track_game(&mut self, mut game: Child) {
        self.state.game_running = true;
        let tx = self.tx.clone();
        let hwnd = self.hwnd.0 as usize;
        // Keep conflicting actions disabled if the process cannot be observed.
        let _ = std::thread::Builder::new()
            .name("launcher-play".into())
            .spawn(move || {
                if game.wait().is_ok() {
                    notify(hwnd, &tx, WorkerEvent::GameExited);
                }
            });
    }

    pub(super) fn start_prepare(&mut self) {
        self.refresh_settings();
        self.prepare_inputs = Inputs::capture(&self.state);
        let (tx, rx) = mpsc::channel();
        let events = self.tx.clone();
        let hwnd = self.hwnd.0 as usize;
        let root = self.state.runtime_root.clone();
        let config = self.state.config.clone();
        let settings = self.state.quick_settings.clone();
        self.prepare_tx = Some(tx);
        self.state.prepare = View::begin();
        self.state.prewarm = Default::default();
        self.state.set_toast(
            ToastTone::Info,
            "Preparing game · Browse any tab while you wait",
        );
        let worker = std::thread::Builder::new()
            .name("launcher-prepare".into())
            .spawn(move || {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    prepare::run(&root, &config, &settings, rx, |p| {
                        notify(hwnd, &events, WorkerEvent::Preparing(p));
                    })
                }))
                .unwrap_or(Outcome::Failed("Preparation worker stopped unexpectedly"));
                notify(hwnd, &events, WorkerEvent::Prepared(outcome));
            });
        if worker.is_err() {
            self.finish_prepare(Outcome::Failed("Could not start the worker"));
        }
        self.invalidate();
    }

    pub(super) fn control_prepare(&mut self, control: Control) {
        if self.state.prepare.allows(control)
            && self
                .prepare_tx
                .as_ref()
                .is_some_and(|tx| tx.send(control).is_ok())
        {
            self.state.prepare.pending = Some(control);
            self.invalidate();
        }
    }

    pub(super) fn finish_prepare(&mut self, outcome: Outcome) {
        let outcome = Inputs::checked(outcome, self.prepare_inputs.as_ref(), &self.state);
        self.prepare_tx = None;
        self.state.prepare.pending = None;
        self.state.prepare.outcome = Some(outcome);
        let tone = match outcome {
            Outcome::Ready => ToastTone::Success,
            Outcome::Partial(_) => ToastTone::Warning,
            Outcome::Cancelled => ToastTone::Info,
            Outcome::Failed(_) => ToastTone::Error,
        };
        self.state.set_toast(tone, outcome.notice());
        if !self.state.closing && !matches!(outcome, Outcome::Failed(_)) {
            self.spawn_shader_stats_refresh();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::preview::tests::fixture;
    use std::fs;

    #[test]
    fn changed_or_unknown_inputs_never_keep_ready() {
        let root = std::env::temp_dir().join(format!("launcher-inputs-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let rt = root.join("runtime");
        fs::create_dir(&rt).unwrap();
        let mut state = fixture(rt.clone());
        state.config.game_dir = Some(rt.clone());
        assert_eq!(
            Inputs::checked(Outcome::Cancelled, None, &state),
            Outcome::Cancelled
        );
        assert_ne!(
            Inputs::checked(Outcome::Ready, None, &state),
            Outcome::Ready
        );

        fs::create_dir(rt.join("bin")).unwrap();
        fs::write(pegasus_exe_path(&rt), b"fixture").unwrap();
        fs::write(rt.join("game_scarlett_master.exe"), b"fixture").unwrap();
        let initial = Inputs::capture(&state).unwrap();
        let result = |s: &LauncherState| Inputs::checked(Outcome::Ready, Some(&initial), s);
        assert_eq!(result(&state), Outcome::Ready);
        state.config.d3d12_debug = !state.config.d3d12_debug;
        assert_ne!(result(&state), Outcome::Ready);
        state.config.d3d12_debug = !state.config.d3d12_debug;
        let ini = settings_ini_path(&rt);
        fs::create_dir_all(ini.parent().unwrap()).unwrap();
        fs::write(&ini, b"[graphics]").unwrap();
        assert_ne!(result(&state), Outcome::Ready);
        fs::remove_file(&ini).unwrap();
        assert_eq!(result(&state), Outcome::Ready);
        fs::write(root.join("game_scarlett_master.exe"), b"fixture").unwrap();
        state.config.game_dir = Some(root.clone());
        assert_ne!(result(&state), Outcome::Ready);
        state.prepare.outcome = Some(Outcome::Ready);
        state.set_toast(ToastTone::Success, Outcome::Ready.notice());
        state.invalidate_preparation();
        assert!(state.prepare.outcome.is_none());
        assert_ne!(state.toast_text, Outcome::Ready.notice());
        fs::remove_dir_all(root).unwrap();
    }
}
