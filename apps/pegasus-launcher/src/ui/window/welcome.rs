//! Modal input and background jobs. No network activity on entry or completion.
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    VK_ESCAPE, VK_NEXT, VK_PRIOR, VK_RETURN, VK_SPACE, VK_TAB,
};
use windows::Win32::UI::WindowsAndMessaging::PostMessageW;

use super::{WM_APP_WORKER, WindowApp, WorkerEvent};
use crate::first_run::{SetupStatus, reserve_runner};
use crate::health;
use crate::runtime::format_bytes;
use crate::saves_mods::{self, MigrateReport, MigrationPreview};
use crate::ui::setup::{Action, Job, upscaler_step_plan};
use crate::ui::{ActionId, LauncherState, Tab, ToastTone};
use crate::updater::dlss_packs::{self, InstallReport, Pack};

pub(super) enum Event {
    Progress(String, f32),
    Review(Box<MigrationPreview>),
    Imported(MigrateReport),
    Installed(InstallReport, &'static [Pack]),
    Failed(String),
}

impl LauncherState {
    pub(in crate::ui) fn open_setup(&mut self) {
        self.setup.open = true;
        self.set_toast(ToastTone::Info,
            "Step 02 installs verified upscaler packs from GTAHub when needed. Reopen Easy Setup anytime from the sidebar.");
    }

    pub(in crate::ui) fn focused_setup_action(&self) -> Option<ActionId> {
        let action = self.setup.focus.as_ref()?;
        (self.setup.visible() && self.allows(action)).then(|| action.clone())
    }

    /// Return true only for the explicit Prepare Game button, after dismissing
    /// the modal. Finish, Skip and the window close path never start a job.
    pub(in crate::ui) fn close_setup(&mut self, action: Action) -> bool {
        if !matches!(action, Action::Skip | Action::Finish | Action::Prepare)
            || !self.allows(&ActionId::Setup(action))
        {
            return false;
        }
        let skipped = action == Action::Skip;
        self.config.setup = if skipped {
            SetupStatus::Skipped
        } else {
            SetupStatus::Finished
        };
        self.setup = Default::default();
        if self.config.save(&self.runtime_root).is_err() {
            self.set_toast(ToastTone::Warning,
                "Could not save setup. Check folder permissions, then choose Prepare Game from Play.");
            return false;
        }
        if action == Action::Prepare {
            self.active_tab = Tab::Shaders;
            self.scroll_y[Tab::Shaders.index()] = 0.0;
            return true;
        }
        if skipped {
            self.set_toast(
                ToastTone::Info,
                "Setup skipped. Reopen Easy Setup in the sidebar at any time.",
            );
        } else {
            self.set_toast(
                ToastTone::Success,
                "Setup complete. Reopen Easy Setup in the sidebar at any time.",
            );
        }
        false
    }
}

impl WindowApp {
    pub(super) fn reset_setup_input(&mut self) {
        self.hits.clear();
        self.motion.hover = None;
        self.motion.down = None;
        self.state.setup.focus = None;
        self.pressed = None;
        self.invalidate();
    }

    pub(super) fn setup_key(&mut self, key: u16) {
        let setup = &mut self.state.setup;
        if key == VK_ESCAPE.0 {
            let a = if setup.preview.is_some() {
                Action::Back
            } else if setup.job.is_some() {
                Action::Cancel
            } else {
                Action::Skip
            };
            self.handle_action(ActionId::Setup(a));
        } else if key == VK_NEXT.0 || key == VK_PRIOR.0 {
            self.handle_action(ActionId::Setup(if key == VK_NEXT.0 {
                Action::Next
            } else {
                Action::Previous
            }));
        } else if key == VK_TAB.0 {
            let mut hits = self.hits.iter().filter(|h| h.enabled).cycle();
            if let Some(focus) = &setup.focus {
                hits.by_ref()
                    .take(self.hits.len())
                    .find(|h| h.action == *focus);
            }
            setup.focus = hits.next().map(|h| h.action.clone());
            self.invalidate();
        } else if (key == VK_RETURN.0 || key == VK_SPACE.0)
            && let Some(action) = self.state.focused_setup_action()
        {
            if let Some(i) = self
                .hits
                .iter()
                .position(|hit| hit.enabled && hit.action == action)
            {
                self.motion.tap(i, std::time::Instant::now());
            }
            self.handle_action(action);
        }
    }

    pub(super) fn handle_setup(&mut self, action: Action) {
        match action {
            Action::Skip | Action::Finish | Action::Prepare => {
                if self.state.close_setup(action) {
                    self.handle_action(ActionId::PrepareGame);
                }
            }
            Action::ViewFiles | Action::Next | Action::Previous => {
                self.state.setup.browse_files(action)
            }
            Action::Back if self.state.setup.file_page.is_some() => {
                self.state.setup.browse_files(action)
            }
            Action::Back => {
                self.state.setup.preview = None;
                self.state
                    .set_toast(ToastTone::Info, "Import cancelled. No saves changed.");
            }
            Action::Confirm => {
                if let Some(preview) = self.state.setup.preview.take() {
                    self.start_setup_job(
                        Job::Import,
                        "Importing and verifying saves…",
                        move |root, _| {
                            let _runner = reserve_runner(&root)?;
                            saves_mods::apply_migration(&preview, &root).map(Event::Imported)
                        },
                    );
                }
            }
            Action::Install => {
                self.update_cancel.store(false, Ordering::Relaxed);
                let cancel = Arc::clone(&self.update_cancel);
                let plan = upscaler_step_plan(
                    self.state.hardware.gpu_vendor,
                    self.state.health.dlss,
                    self.state.health.fsr,
                    self.state.health.xess,
                    false,
                );
                let packs = plan.packs;
                let intro = match packs {
                    [Pack::AmdFsr] => "Checking official AMD FSR package…",
                    [Pack::IntelXess] => "Checking official Intel XeSS package…",
                    [Pack::Nr] => "Checking official DLSS 5 Neural Rendering package…",
                    _ => "Checking the latest official upscaler packages…",
                };
                self.start_setup_job(Job::Download, intro, move |root, send| {
                    let _runner = reserve_runner(&root)?;
                    dlss_packs::install_packs(&root, packs, &cancel, |status, progress| {
                        send(Event::Progress(status.to_owned(), progress));
                    })
                    .map(|report| Event::Installed(report, packs))
                });
            }
            Action::Cancel => self.cancel_setup_download(),
        }
        self.reset_setup_input();
    }

    pub(super) fn cancel_setup_download(&mut self) {
        if self.state.setup.job == Some(Job::Download) {
            self.update_cancel.store(true, Ordering::Relaxed);
            self.state.setup.job = Some(Job::Cancelling);
            self.state.set_toast(
                ToastTone::Info,
                "Cancelling download. Wait for setup to finish safely.",
            );
            self.reset_setup_input();
        }
    }

    pub(super) fn preview_saves(&mut self, source: PathBuf) {
        self.start_setup_job(
            Job::Preview,
            "Reading save files. No changes yet…",
            move |root, _| {
                saves_mods::preview_migration(&source, &root)
                    .map(|preview| Event::Review(Box::new(preview)))
            },
        );
    }

    fn start_setup_job(
        &mut self,
        job: Job,
        message: &str,
        work: impl FnOnce(PathBuf, &dyn Fn(Event)) -> anyhow::Result<Event> + Send + 'static,
    ) {
        if matches!(job, Job::Download | Job::Import) {
            self.state.invalidate_preparation();
        }
        self.state.setup.job = Some(job);
        self.state.setup.progress = 0.0;
        self.state.set_toast(ToastTone::Info, message);
        self.reset_setup_input();
        let root = self.state.runtime_root.clone();
        let tx = self.tx.clone();
        let hwnd = self.hwnd.0 as usize;
        let started = std::thread::Builder::new()
            .name("launcher-setup".into())
            .spawn(move || {
                let send = |event| {
                    if tx.send(WorkerEvent::Setup(event)).is_ok() {
                        // SAFETY: HWND is only a message destination. No pointer crosses the queue.
                        unsafe {
                            let _ = PostMessageW(
                                Some(HWND(hwnd as *mut _)),
                                WM_APP_WORKER,
                                WPARAM(0),
                                LPARAM(0),
                            );
                        }
                    }
                };
                let result =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(root, &send)));
                send(match result {
                    Ok(Ok(event)) => event,
                    Ok(Err(e)) => Event::Failed(e.to_string()),
                    Err(_) => Event::Failed(
                        "Setup stopped unexpectedly. Check your files before retrying.".into(),
                    ),
                });
            });
        if started.is_err() {
            self.on_setup_event(Event::Failed(
                "Could not start the setup task. Try again.".into(),
            ));
        }
    }

    pub(super) fn on_setup_event(&mut self, event: Event) {
        if let Event::Progress(status, fraction) = event {
            if self.state.setup.job == Some(Job::Download) {
                self.state.setup.progress = fraction.clamp(0.0, 1.0);
                self.state.set_toast(ToastTone::Info, status);
            }
            return;
        }
        let job = self.state.setup.job.take();
        if matches!(job, Some(Job::Download | Job::Cancelling)) {
            self.state.refresh_upscaler_flags();
            self.state.health = health::run_health_checks(
                &self.state.runtime_root,
                &self.state.config,
                &self.state.hardware,
            );
        } else if job == Some(Job::Import) {
            self.state.saves = saves_mods::inspect_saves(&self.state.runtime_root);
        }
        match event {
            Event::Review(preview) => {
                self.state.setup.preview = Some(*preview);
                self.state.set_toast(
                    ToastTone::Info,
                    "Check the folders above. No files will change until you confirm.",
                );
            }
            Event::Imported(rep) => self.state.set_toast(
                ToastTone::Success,
                format!(
                    "Imported {} files ({}) · {} SHA-256 verified.{}",
                    rep.files_copied,
                    format_bytes(rep.bytes_copied),
                    rep.sha256_verified,
                    if rep.backup_dir.is_some() {
                        " Previous saves backed up."
                    } else {
                        ""
                    }
                ),
            ),
            Event::Installed(report, packs) => self
                .state
                .set_toast(ToastTone::Success, pack_status(report, packs)),
            Event::Failed(message) => self.state.set_toast(ToastTone::Error, message),
            Event::Progress(..) => unreachable!(),
        }
        self.reset_setup_input();
    }
}

fn pack_status(report: InstallReport, requested: &[Pack]) -> String {
    let status = |installed| {
        if installed {
            "installed"
        } else {
            "not published"
        }
    };
    match requested {
        [Pack::AmdFsr] => {
            if report.amd_fsr {
                "AMD FSR 3.1/4 + FG installed & SHA-256 verified (bin\\fsr\\)".to_owned()
            } else {
                "AMD FSR pack not published in latest release".to_owned()
            }
        }
        [Pack::IntelXess] => {
            if report.intel_xess {
                "Intel XeSS 3.0.2 (SR + FG + XeLL) installed & SHA-256 verified (bin\\xess\\)"
                    .to_owned()
            } else {
                "Intel XeSS pack not published in latest release".to_owned()
            }
        }
        [Pack::Nr] => {
            if report.nr {
                "NVIDIA DLSS 5 NR installed & SHA-256 verified (bin\\dlss\\)".to_owned()
            } else {
                "DLSS 5 NR not published in latest release".to_owned()
            }
        }
        _ => format!(
            "SR + FG {}   ·   RR {}   ·   DLSS 5 NR {}",
            status(report.sr_fg),
            status(report.rr),
            status(report.nr)
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_nr_is_never_reported_as_installed() {
        let status = pack_status(
            InstallReport {
                sr_fg: true,
                rr: true,
                nr: false,
                amd_fsr: false,
                intel_xess: false,
            },
            &Pack::DLSS,
        );
        assert!(status.contains("SR + FG installed"));
        assert!(status.contains("RR installed"));
        assert!(status.contains("DLSS 5 NR not published"));
        assert!(!status.contains("NR installed"));

        let fsr_ok = pack_status(
            InstallReport {
                amd_fsr: true,
                ..Default::default()
            },
            &[Pack::AmdFsr],
        );
        assert!(fsr_ok.contains("AMD FSR 3.1/4 + FG installed"));

        let xess_ok = pack_status(
            InstallReport {
                intel_xess: true,
                ..Default::default()
            },
            &[Pack::IntelXess],
        );
        assert!(xess_ok.contains("Intel XeSS 3.0.2"));
    }
}
