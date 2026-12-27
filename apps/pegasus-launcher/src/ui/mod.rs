//! Shared launcher UI state model, navigation tabs, hit-tested actions, and rendering modules.

mod motion;
pub mod preview;
pub mod render;
mod setup;
pub mod widgets;
pub mod window;

use std::path::PathBuf;

use windows::Win32::Graphics::Direct2D::Common::D2D_RECT_F;

use crate::crash_doctor::{self, DoctorAction, DoctorReport};
use crate::diagnostics::{self, DossierSummary};
use crate::hardware::HardwareProfile;
use crate::health::{self, HealthAction, HealthReport};
use crate::runtime::{LauncherConfig, settings_ini_path};
use crate::saves_mods::{self, ModItem, SaveSlotSummary};
use crate::settings_io::{
    self, ConsoleProfile, FrameGenPreset, HudMode, InquisitorSensitivity, Provider, QuickEdit,
    QuickSettings,
};
use crate::shaders::prepare::{Control, View};
use crate::shaders::{self, PrewarmProgress, ShaderCacheStats};
use crate::updater::{self, ReleaseInfo, RollbackSnapshot};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Play,
    Health,
    Shaders,
    ModsSaves,
    Diagnostics,
    CrashDoctor,
    Updates,
}

impl Tab {
    pub const ALL: [Self; 7] = [
        Self::Play,
        Self::Health,
        Self::Shaders,
        Self::ModsSaves,
        Self::Diagnostics,
        Self::CrashDoctor,
        Self::Updates,
    ];

    pub fn nav_label(self) -> &'static str {
        match self {
            Self::Play => "PLAY",
            Self::Health => "PC HEALTH",
            Self::Shaders => "SHADERS",
            Self::ModsSaves => "MODS & SAVES",
            Self::Diagnostics => "DIAGNOSTICS",
            Self::CrashDoctor => "CRASH DOCTOR",
            Self::Updates => "UPDATES",
        }
    }

    pub fn header_title(self) -> &'static str {
        match self {
            Self::Play => "Play & Quick Configuration",
            Self::Health => "PC Health & 1-Click Auto-Fix",
            Self::Shaders => "Prepare Game",
            Self::ModsSaves => "Save Migrator & Mod Manager",
            Self::Diagnostics => "Diagnostics, Watchdog & Forensic Telemetry",
            Self::CrashDoctor => "Plain-English Crash Doctor",
            Self::Updates => "GTAHub Releases, Upscaler Packs & Rollback",
        }
    }

    pub fn header_subtitle(self) -> &'static str {
        match self {
            Self::Play => {
                "Losslessly synced with data\\7952987A\\settings.ini · Native Win32 + Direct2D"
            }
            Self::Health => {
                "Live DXGI, D3D12 ReBAR, CPUID CLZERO, Agility SDK 1.621.0 & driver checks"
            }
            Self::Shaders => "Local shader translation and pipeline preparation",
            Self::ModsSaves => {
                "SHA-256 verified backup-first save migration & non-destructive mod toggling"
            }
            Self::Diagnostics => {
                "Opt-in Inquisitor root-cause watchdog, Augur Sentinel, F2 HUD, D3D12 debug & autopsy dossiers"
            }
            Self::CrashDoctor => {
                "Automatic log analysis with privacy-scrubbed clipboard diagnostic export"
            }
            Self::Updates => {
                "On-demand GTAHub API checks, SHA-256 verified downloads & atomic rollback"
            }
        }
    }

    pub fn index(self) -> usize {
        match self {
            Self::Play => 0,
            Self::Health => 1,
            Self::Shaders => 2,
            Self::ModsSaves => 3,
            Self::Diagnostics => 4,
            Self::CrashDoctor => 5,
            Self::Updates => 6,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToastTone {
    Info,
    Success,
    Warning,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActionId {
    SelectTab(Tab),
    EasySetup,
    Setup(setup::Action),
    LaunchGame,
    LocateGame,
    OpenRuntimeFolder,
    OpenSettingsIni,
    SetConsoleProfile(ConsoleProfile),
    RestoreConsoleParity,
    SetUpscaler(Provider),
    SetScale(&'static str),
    SetGenerator(Provider),
    SetFrameGen(FrameGenPreset),
    ToggleHighVramResident,
    ToggleVisualSentinel,
    ToggleInquisitorMode,
    ToggleInquisitorPause,
    SetInquisitorSensitivity(InquisitorSensitivity),
    ResetAllDiagnostics,
    RefreshDiagnostics,
    OpenCapturesFolder,
    OpenLatestVerdict,
    CopyLatestVerdict,
    SetHudMode(HudMode),
    SetMenuTransparency(u8),
    SetHudTransparency(u8),
    ToggleSkipIntro,
    ToggleD3d12Debug,
    RescanHealth,
    RunHealthAction(HealthAction),
    PrepareGame,
    PrepareControl(Control),
    StartPrewarm,
    CancelPrewarm,
    RefreshShaderStats,
    ClearShaderCache,
    OpenCacheFolder,
    BackupCurrentSaves,
    PickAndMigrateSaves,
    MigrateDetectedSource(usize),
    OpenSavesFolder,
    RefreshModsSaves,
    OpenModsFolder,
    ToggleMod(usize),
    RescanCrashLogs,
    ClearCrashHistory,
    CopySafeReport,
    OpenLogsFolder,
    RunDoctorAction(DoctorAction),
    CheckUpdates,
    InstallLatestRelease,
    InstallDlssSrFg,
    InstallDlssRr,
    InstallDlssNr,
    InstallAmdFsr,
    InstallIntelXess,
    CancelUpdateJob,
    CreateRollbackSnapshot,
    RestoreSnapshot(usize),
    OpenRollbackFolder,
}

impl ActionId {
    // Direct CLI sessions are outside the launcher's child tracking.
    fn requires_idle_runtime(&self) -> bool {
        use ActionId::*;
        !matches!(
            self,
            SelectTab(_)
                | PrepareControl(_)
                | CancelPrewarm
                | CancelUpdateJob
                | OpenRuntimeFolder
                | OpenCacheFolder
                | OpenLogsFolder
                | OpenModsFolder
                | OpenSavesFolder
                | OpenRollbackFolder
                | OpenCapturesFolder
                | OpenLatestVerdict
                | CopyLatestVerdict
                | RefreshDiagnostics
                | CopySafeReport
                | Setup(
                    setup::Action::Cancel
                        | setup::Action::Back
                        | setup::Action::Skip
                        | setup::Action::Finish
                        | setup::Action::ViewFiles
                        | setup::Action::Next
                        | setup::Action::Previous
                )
        )
    }
}

#[derive(Debug, Clone)]
pub struct HitBox {
    pub rect: D2D_RECT_F,
    pub action: ActionId,
    pub enabled: bool,
}

impl HitBox {
    fn pick(hits: &[Self], (px, py): (i32, i32), dpi: f32) -> Option<usize> {
        let scale = (dpi / 96.0).max(1.0);
        hits.iter()
            .rposition(|hit| hit.contains(px as f32 / scale, py as f32 / scale))
    }

    pub fn contains(&self, x: f32, y: f32) -> bool {
        self.enabled
            && x >= self.rect.left
            && x <= self.rect.right
            && y >= self.rect.top
            && y <= self.rect.bottom
    }
}

#[derive(Debug, Clone, Default)]
pub struct UpdateUiState {
    pub checking: bool,
    pub downloading: bool,
    pub status_line: String,
    pub progress: f32,
    pub releases: Vec<ReleaseInfo>,
    pub latest_checked_display: Option<String>,
    pub last_error: Option<String>,
    pub snapshots: Vec<RollbackSnapshot>,
    pub has_dlss_srfg: bool,
    pub has_dlss_rr: bool,
    pub has_dlss_nr: bool,
    pub has_amd_fsr: bool,
    pub has_intel_xess: bool,
}

/// Complete immutable-friendly UI state rendered by Direct2D.
pub struct LauncherState {
    pub runtime_root: PathBuf,
    pub active_tab: Tab,
    pub scroll_y: [f32; Tab::ALL.len()],
    pub max_scroll_y: [f32; Tab::ALL.len()],

    pub setup: setup::Setup,
    pub config: LauncherConfig,
    pub quick_settings: QuickSettings,
    pub hardware: HardwareProfile,
    pub health: HealthReport,
    pub shaders: ShaderCacheStats,
    pub prepare: View,
    pub game_running: bool,
    pub closing: bool,
    pub snapshot_busy: bool,
    pub prewarm: PrewarmProgress,
    pub confirm_clear_cache: bool,
    pub saves: SaveSlotSummary,
    pub mods: Vec<ModItem>,
    pub diagnostics: DossierSummary,
    pub doctor: DoctorReport,
    pub updates: UpdateUiState,

    pub toast_text: String,
    pub toast_tone: ToastTone,
    pub busy_label: Option<String>,
}

impl LauncherState {
    pub fn load_initial(runtime_root: PathBuf) -> Self {
        let hardware = HardwareProfile::probe(&runtime_root);
        Self::with_hardware(runtime_root, hardware)
    }

    fn with_hardware(runtime_root: PathBuf, hardware: HardwareProfile) -> Self {
        let config = LauncherConfig::load(&runtime_root);
        let ini_path = settings_ini_path(&runtime_root);
        let quick_settings = settings_io::load_quick_settings(&ini_path);
        let health = health::run_health_checks(&runtime_root, &config, &hardware);
        let shaders = shaders::inspect_shader_cache(&runtime_root);
        let saves = saves_mods::inspect_saves(&runtime_root);
        let mods = saves_mods::scan_mods(&runtime_root);
        let diagnostics = diagnostics::scan_captures(&runtime_root, config.game_dir.as_deref());
        let doctor = crash_doctor::analyze_runtime_logs_for_vendor(
            &runtime_root,
            config.game_dir.as_deref(),
            Some(hardware.gpu_vendor),
        );
        let snapshots = updater::list_rollback_snapshots(&runtime_root);

        let has_dlss_srfg = health.dlss.sr_fg_ready();
        let has_dlss_rr = health.dlss.rr;
        let has_dlss_nr = health.dlss.nr;
        let has_amd_fsr = health.fsr.complete();
        let has_intel_xess = health.xess.complete();

        let last_chk = if config.last_update_check.is_empty() {
            None
        } else {
            Some(config.last_update_check.clone())
        };

        let updates = UpdateUiState {
            status_line:
                "Ready — Click 'Check for Updates' to query GTAHub (zero background telemetry)."
                    .to_owned(),
            latest_checked_display: last_chk,
            snapshots,
            has_dlss_srfg,
            has_dlss_rr,
            has_dlss_nr,
            has_amd_fsr,
            has_intel_xess,
            ..Default::default()
        };

        let toast_text = format!(
            "PegasusVI v{} ready · {} · {}",
            pegasus_core::VERSION,
            hardware.short_gpu_badge(),
            hardware.vram_tier.badge_label()
        );

        Self {
            runtime_root,
            setup: setup::Setup::default(),
            active_tab: Tab::Play,
            scroll_y: [0.0; Tab::ALL.len()],
            max_scroll_y: [0.0; Tab::ALL.len()],
            config,
            quick_settings,
            hardware,
            health,
            shaders,
            prepare: View::default(),
            game_running: false,
            closing: false,
            snapshot_busy: false,
            prewarm: PrewarmProgress::default(),
            confirm_clear_cache: false,
            saves,
            mods,
            diagnostics,
            doctor,
            updates,
            toast_text,
            toast_tone: ToastTone::Info,
            busy_label: None,
        }
    }

    fn displayed_game_dir(&self) -> Option<&std::path::Path> {
        self.config.game_dir.as_deref().map(|dir| {
            // Software fixture screenshots must never include host directories.
            if cfg!(test) {
                std::path::Path::new(r"<drive>\Games\Example")
            } else {
                dir
            }
        })
    }

    // A fresh on-disk manifest is enough to foreground Play for a returning
    // player. Only the worker's final checked report can say "Ready".
    fn prefer_play(&self) -> bool {
        !self.prepare.active()
            && !self.prewarm.running
            && !self.game_running
            && self.config.title_exe().is_some()
            && match self.prepare.outcome {
                Some(outcome) => outcome == crate::shaders::prepare::Outcome::Ready,
                None => {
                    self.shaders.freshness == crate::shaders::CacheFreshness::WarmAndFresh
                        && self.shaders.manifest_entries > 0
                }
            }
    }

    fn prepare_status(&self) -> String {
        if self.game_running {
            "Game running · Close the game to prepare or change settings.".into()
        } else if self.prewarm.running {
            "Legacy warm-up · Game running in the background".into()
        } else if !self.prepare.active() && self.config.title_exe().is_none() {
            "Locate the game to prepare shaders or play.".into()
        } else if self.prepare.outcome.is_none() && self.prefer_play() {
            "Warm cache · You can prepare again from Shaders.".into()
        } else {
            self.prepare.status()
        }
    }

    fn can_open_setup(&self) -> bool {
        self.allows(&ActionId::EasySetup)
    }

    // All hit tests and dispatch paths (including shortcuts and stale mouse hits)
    // use the same gate. A modal owns the entire surface, even during a job.
    pub fn allows(&self, action: &ActionId) -> bool {
        if self.closing || !self.setup.allows(action) {
            return false;
        }
        if matches!(action, ActionId::CancelPrewarm) {
            return self.prewarm.running;
        }
        if matches!(action, ActionId::CancelUpdateJob) {
            return self.updates.downloading || self.updates.checking;
        }
        if !allows_action(
            action,
            &self.prepare,
            self.game_running || self.prewarm.running,
            self.updates.checking || self.updates.downloading || self.snapshot_busy,
            self.busy_label.is_some(),
        ) {
            return false;
        }
        match action {
            ActionId::PrepareGame
            | ActionId::LaunchGame
            | ActionId::StartPrewarm
            | ActionId::Setup(setup::Action::Prepare) => self.config.title_exe().is_some(),
            ActionId::ResetAllDiagnostics => self.any_diagnostic_armed(),
            ActionId::OpenLatestVerdict => self.diagnostics.verdict_file.is_some(),
            ActionId::CopyLatestVerdict => self.diagnostics.has_dossier(),
            _ => true,
        }
    }

    /// Returns `true` when any diagnostic/debugging lever or telemetry HUD is armed.
    pub fn any_diagnostic_armed(&self) -> bool {
        self.quick_settings.inquisitor_mode
            || self.quick_settings.inquisitor_pause
            || self.quick_settings.visual_sentinel
            || self.config.d3d12_debug
            || self.quick_settings.hud_mode != HudMode::Off
    }

    /// Turns OFF every diagnostic, watchdog, sentinel, HUD, and D3D12 debug lever atomically
    /// across both `settings.ini` and `pegasus-launcher.ini` for zero-overhead default play.
    pub fn reset_all_diagnostics(&mut self) -> anyhow::Result<()> {
        let ini = settings_ini_path(&self.runtime_root);
        let res = settings_io::save_quick_setting(&ini, QuickEdit::ResetAllDiagnostics)?;
        self.quick_settings = res.settings;
        self.config.d3d12_debug = false;
        let _ = self.config.save(&self.runtime_root);
        self.invalidate_preparation();
        Ok(())
    }

    pub fn refresh_diagnostics(&mut self) {
        self.diagnostics =
            diagnostics::scan_captures(&self.runtime_root, self.config.game_dir.as_deref());
    }

    // Closing the launcher leaves a separately launched game alone. Workers
    // that own files or child pipes must drain before their window goes away.
    fn worker_active(&self) -> bool {
        self.setup.job.is_some()
            || self.prepare.active()
            || self.prewarm.running
            || self.updates.checking
            || self.updates.downloading
            || self.snapshot_busy
            || self.busy_label.is_some()
    }

    fn invalidate_preparation(&mut self) {
        if !self.prepare.active() {
            if self
                .prepare
                .outcome
                .is_some_and(|o| o.notice() == self.toast_text)
            {
                self.set_toast(
                    ToastTone::Info,
                    "Run Prepare Game again for the current settings.",
                );
            }
            self.prepare = View::default();
        }
    }

    pub fn set_toast(&mut self, tone: ToastTone, msg: impl Into<String>) {
        self.toast_tone = tone;
        self.toast_text = msg.into();
    }

    pub fn refresh_upscaler_flags(&mut self) {
        let dlss = health::DlssFiles::inspect(&self.runtime_root);
        let fsr = health::FsrFiles::inspect(&self.runtime_root);
        let xess = health::XessFiles::inspect(&self.runtime_root);
        self.health.dlss = dlss;
        self.health.fsr = fsr;
        self.health.xess = xess;
        self.updates.has_dlss_srfg = dlss.sr_fg_ready();
        self.updates.has_dlss_rr = dlss.rr;
        self.updates.has_dlss_nr = dlss.nr;
        self.updates.has_amd_fsr = fsr.complete();
        self.updates.has_intel_xess = xess.complete();
    }

    pub fn current_scroll(&self) -> f32 {
        self.scroll_y[self.active_tab.index()]
    }

    pub fn scroll_by(&mut self, delta: f32) {
        let idx = self.active_tab.index();
        let max = self.max_scroll_y[idx].max(0.0);
        self.scroll_y[idx] = (self.scroll_y[idx] + delta).clamp(0.0, max);
    }

    pub fn latest_release(&self) -> Option<&ReleaseInfo> {
        updater::select_latest_release(&self.updates.releases)
    }

    pub fn has_newer_release(&self) -> bool {
        self.latest_release()
            .is_some_and(|r| updater::is_newer_version(&r.tag_name, pegasus_core::VERSION))
    }
}

fn allows_action(
    action: &ActionId,
    prepare: &View,
    playing: bool,
    updating: bool,
    busy: bool,
) -> bool {
    use ActionId::*;
    if let PrepareControl(control) = action {
        return prepare.allows(*control);
    }
    if prepare.active() || playing || updating || busy {
        return matches!(
            action,
            SelectTab(_)
                | OpenRuntimeFolder
                | OpenLogsFolder
                | OpenModsFolder
                | OpenSavesFolder
                | OpenRollbackFolder
                | OpenCapturesFolder
                | OpenLatestVerdict
                | CopyLatestVerdict
                | RefreshDiagnostics
                | CopySafeReport
        );
    }
    true
}

#[cfg(test)]
mod prepare_tests {
    use super::*;
    use ActionId::*;

    #[test]
    fn preparing_allows_navigation_and_controls_but_blocks_conflicting_actions() {
        let active = View::begin();
        let allowed = |action| allows_action(&action, &active, false, false, false);
        for tab in Tab::ALL {
            assert!(allowed(SelectTab(tab)));
        }
        assert!(allowed(PrepareControl(Control::Pause)));
        assert!(allowed(PrepareControl(Control::Cancel)));
        assert!(!allowed(PrepareControl(Control::Resume)));
        for action in [
            LaunchGame,
            PrepareGame,
            StartPrewarm,
            LocateGame,
            ToggleD3d12Debug,
            SetConsoleProfile(ConsoleProfile::SeriesS),
            RestoreConsoleParity,
            RefreshShaderStats,
            ClearShaderCache,
            CheckUpdates,
            InstallLatestRelease,
            InstallDlssSrFg,
            InstallDlssRr,
            InstallDlssNr,
            InstallAmdFsr,
            InstallIntelXess,
            RestoreSnapshot(0),
            CreateRollbackSnapshot,
        ] {
            assert!(!allowed(action));
        }
    }

    #[test]
    fn conflicting_workers_block_start_in_both_directions() {
        let idle = View::default();
        for action in [PrepareGame, LaunchGame, ClearShaderCache, StartPrewarm] {
            assert!(allows_action(&action, &idle, false, false, false));
            assert!(!allows_action(&action, &idle, true, false, false));
            assert!(!allows_action(&action, &idle, false, true, false));
        }
        assert!(!allows_action(&PrepareGame, &idle, false, false, true));
    }

    #[test]
    fn diagnostics_tab_exists_and_reset_all_clears_every_diagnostic_lever() {
        use crate::diagnostics::DossierKind;
        assert_eq!(Tab::ALL.len(), 7);
        assert_eq!(Tab::ALL[4], Tab::Diagnostics);
        assert_eq!(Tab::Diagnostics.nav_label(), "DIAGNOSTICS");

        let root = std::env::temp_dir().join(format!(
            "pegasus-launcher-reset-diag-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let mut state = preview::tests::fixture(root.clone());
        assert!(!state.any_diagnostic_armed());
        assert!(!state.allows(&ResetAllDiagnostics));

        state.quick_settings.inquisitor_mode = true;
        state.quick_settings.inquisitor_pause = true;
        state.quick_settings.visual_sentinel = true;
        state.quick_settings.hud_mode = HudMode::Extended;
        state.config.d3d12_debug = true;
        assert!(state.any_diagnostic_armed());
        assert!(state.allows(&ResetAllDiagnostics));

        state.reset_all_diagnostics().unwrap();
        assert!(!state.any_diagnostic_armed());
        assert!(!state.quick_settings.inquisitor_mode);
        assert!(!state.quick_settings.inquisitor_pause);
        assert!(!state.quick_settings.visual_sentinel);
        assert_eq!(state.quick_settings.hud_mode, HudMode::Off);
        assert!(!state.config.d3d12_debug);
        assert!(!state.allows(&ResetAllDiagnostics));

        // Verify persisted state on disk matches clean OFF defaults.
        let reloaded_qs = settings_io::load_quick_settings(&settings_ini_path(&root));
        let reloaded_cfg = LauncherConfig::load(&root);
        assert!(!reloaded_qs.inquisitor_mode);
        assert!(!reloaded_qs.inquisitor_pause);
        assert!(!reloaded_qs.visual_sentinel);
        assert_eq!(reloaded_qs.hud_mode, HudMode::Off);
        assert!(!reloaded_cfg.d3d12_debug);
        assert_eq!(state.diagnostics.kind, DossierKind::None);

        let _ = std::fs::remove_dir_all(&root);
    }
}
