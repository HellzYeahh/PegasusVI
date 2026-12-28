//! Shared launcher UI state model, navigation tabs, hit-tested actions, and rendering modules.

mod motion;
pub mod preview;
pub mod render;
mod setup;
pub mod widgets;
pub mod window;

use std::path::PathBuf;

use pegasus_hyperion::{BakeScope, CompressionLevel, PgtxCodec};
use windows::Win32::Graphics::Direct2D::Common::D2D_RECT_F;

use crate::crash_doctor::{self, DoctorAction, DoctorReport};
use crate::diagnostics::{self, DossierSummary};
use crate::hardware::HardwareProfile;
use crate::health::{self, HealthAction, HealthReport};
use crate::hyperion::{self, BakeProgressFrame, HyperionPackStatus};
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
            Self::Shaders => {
                "Shader preparation & optional native PC texture packs (Project Hyperion)"
            }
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
    HyperionStartBake,
    PromptNativeRenderBake,
    ConfirmNativeRenderBake,
    CancelNativeRenderBake,
    HyperionPauseResume,
    HyperionCancel,
    HyperionVerify,
    HyperionRefresh,
    HyperionClearPacks,
    HyperionOpenFolder,
    HyperionPickFolder,
    HyperionResetFolder,
    HyperionSetCodec(PgtxCodec),
    HyperionSetScope(BakeScope),
    HyperionInstallDirectStorage,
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
                | HyperionPauseResume
                | HyperionCancel
                | HyperionOpenFolder
                | HyperionRefresh
                | PromptNativeRenderBake
                | CancelNativeRenderBake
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeBakePrompt {
    pub from_setup: bool,
    pub codec: PgtxCodec,
    pub scope: BakeScope,
    pub level: CompressionLevel,
    pub total_archives: usize,
    pub remaining_archives: usize,
    pub estimated_bytes: u64,
    pub available_disk_bytes: Option<u64>,
    pub sufficient_space: bool,
    pub packs_dir: PathBuf,
    pub dstorage_gpu: bool,
}

impl NativeBakePrompt {
    #[must_use]
    pub fn from_status(status: &HyperionPackStatus, codec: PgtxCodec, from_setup: bool) -> Self {
        let remaining_archives = status.total_archives.saturating_sub(status.ready_archives);
        let dstorage_gpu = matches!(codec, PgtxCodec::Zstd | PgtxCodec::GDeflate)
            && status.dstorage_ready
            && match codec {
                PgtxCodec::Zstd => !status.dstorage_probed || status.ds_zstd_ready,
                PgtxCodec::GDeflate => !status.dstorage_probed || status.ds_gdeflate_ready,
                _ => false,
            };
        Self {
            from_setup,
            codec,
            scope: BakeScope::All,
            level: CompressionLevel::Default,
            total_archives: status.total_archives,
            remaining_archives,
            estimated_bytes: status.disk.estimated_required_bytes,
            available_disk_bytes: status.disk.available_disk_bytes,
            sufficient_space: status.disk.sufficient_space,
            packs_dir: status.packs_dir.clone(),
            dstorage_gpu,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HyperionUiState {
    pub status: HyperionPackStatus,
    pub selected_codec: PgtxCodec,
    pub selected_scope: BakeScope,
    pub selected_level: CompressionLevel,
    pub running: bool,
    pub verifying: bool,
    pub paused: bool,
    pub installing_ds: bool,
    pub ds_progress: f32,
    pub confirm_clear: bool,
    pub last_frame: Option<BakeProgressFrame>,
    pub status_line: String,
    pub native_bake_prompt: Option<NativeBakePrompt>,
}

impl HyperionUiState {
    pub fn from_status(mut status: HyperionPackStatus) -> Self {
        let selected_codec = hyperion::default_native_bake_codec(&status);
        status.reestimate_disk(selected_codec);
        let status_line = status.badge.summary().to_owned();
        Self {
            status,
            selected_codec,
            selected_scope: BakeScope::All,
            selected_level: CompressionLevel::Default,
            running: false,
            verifying: false,
            paused: false,
            installing_ds: false,
            ds_progress: 0.0,
            confirm_clear: false,
            last_frame: None,
            status_line,
            native_bake_prompt: None,
        }
    }

    #[must_use]
    pub const fn is_busy(&self) -> bool {
        self.running || self.verifying || self.installing_ds
    }

    #[must_use]
    pub const fn selected_codec_needs_dstorage(&self) -> bool {
        matches!(self.selected_codec, PgtxCodec::GDeflate | PgtxCodec::Zstd)
    }

    #[must_use]
    pub fn selected_codec_supported(&self) -> bool {
        match self.selected_codec {
            PgtxCodec::Zlib | PgtxCodec::Uncompressed => true,
            PgtxCodec::GDeflate => {
                self.status.dstorage_ready
                    && (!self.status.dstorage_probed || self.status.ds_gdeflate_ready)
            }
            PgtxCodec::Zstd => {
                self.status.dstorage_ready
                    && (!self.status.dstorage_probed || self.status.ds_zstd_ready)
            }
        }
    }

    #[must_use]
    pub fn can_clear(&self) -> bool {
        self.status.disk.existing_pack_bytes > 0
            || self.status.manifest_updated_unix_secs.is_some()
            || self.status.corrupt_archives > 0
    }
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
    pub hyperion: HyperionUiState,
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
        let hyperion_status = hyperion::scan_pack_status(
            &runtime_root,
            config.game_dir.as_deref(),
            config.configured_hyperion_packs_dir(),
            PgtxCodec::GDeflate,
            BakeScope::All,
        );
        let hyperion = HyperionUiState::from_status(hyperion_status);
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
            hyperion,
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

    pub(super) fn displayed_hyperion_packs_dir(&self) -> std::borrow::Cow<'_, std::path::Path> {
        if cfg!(test) {
            if self.config.configured_hyperion_packs_dir().is_some() {
                std::borrow::Cow::Borrowed(std::path::Path::new(r"<drive>\Packs\Hyperion"))
            } else {
                std::borrow::Cow::Borrowed(std::path::Path::new(r"<runtime>\cache\hyperion\packs"))
            }
        } else {
            std::borrow::Cow::Borrowed(self.hyperion.status.packs_dir.as_path())
        }
    }

    pub(super) fn displayed_native_bake_packs_dir<'a>(
        &'a self,
        prompt: &'a NativeBakePrompt,
    ) -> std::borrow::Cow<'a, std::path::Path> {
        if cfg!(test) && !prompt.packs_dir.to_string_lossy().starts_with('<') {
            self.displayed_hyperion_packs_dir()
        } else {
            std::borrow::Cow::Borrowed(prompt.packs_dir.as_path())
        }
    }

    #[must_use]
    pub fn has_modal(&self) -> bool {
        self.hyperion.native_bake_prompt.is_some() || self.setup.visible()
    }

    pub fn prompt_native_render_bake(&mut self) -> bool {
        if self.config.title_exe().is_none() {
            let msg = if self.setup.open {
                "Locate game_scarlett_master.exe in Step 01 first before starting Native Render Bake."
            } else {
                "Locate game_scarlett_master.exe first before starting Native Render Bake."
            };
            self.set_toast(ToastTone::Warning, msg);
            return false;
        }
        if self.game_running || self.prewarm.running {
            self.set_toast(
                ToastTone::Warning,
                "Close the running game before starting Native Render Bake.",
            );
            return false;
        }
        if self.hyperion.is_busy() {
            self.set_toast(
                ToastTone::Warning,
                "A texture pack or DirectStorage job is already running.",
            );
            return false;
        }
        if self.prepare.active() {
            self.set_toast(
                ToastTone::Warning,
                "Wait for Prepare Game to finish or cancel it before starting Native Render Bake.",
            );
            return false;
        }

        let initial_codec = hyperion::default_native_bake_codec(&self.hyperion.status);
        let mut fresh = hyperion::scan_pack_status(
            &self.runtime_root,
            self.config.game_dir.as_deref(),
            self.config.configured_hyperion_packs_dir(),
            initial_codec,
            BakeScope::All,
        );
        let codec = hyperion::default_native_bake_codec(&fresh);
        if codec != initial_codec {
            fresh.reestimate_disk(codec);
        }
        let prompt = NativeBakePrompt::from_status(&fresh, codec, self.setup.open);
        self.hyperion.native_bake_prompt = Some(prompt);
        true
    }

    pub fn cancel_native_render_bake(&mut self) -> bool {
        if let Some(prompt) = self.hyperion.native_bake_prompt.take() {
            if prompt.from_setup {
                self.set_toast(
                    ToastTone::Info,
                    "Native Render Bake cancelled. Continue Easy Setup or reopen anytime.",
                );
            } else {
                self.set_toast(ToastTone::Info, "Native Render Bake cancelled.");
            }
            return true;
        }
        false
    }

    pub fn confirm_native_render_bake(&mut self) -> bool {
        if !self.allows(&ActionId::ConfirmNativeRenderBake) {
            return false;
        }
        let Some(prompt) = self.hyperion.native_bake_prompt.take() else {
            return false;
        };
        self.hyperion.selected_scope = prompt.scope;
        self.hyperion.selected_codec = prompt.codec;
        self.hyperion.selected_level = prompt.level;
        self.refresh_hyperion_status();

        if prompt.from_setup && self.setup.open {
            self.config.setup = crate::first_run::SetupStatus::Finished;
            self.setup = setup::Setup::default();
            let _ = self.config.save(&self.runtime_root);
        }

        self.active_tab = Tab::Shaders;
        let idx = Tab::Shaders.index();
        let target = render::HYPERION_CARD_SCROLL_Y;
        self.scroll_y[idx] = if self.max_scroll_y[idx] > 0.0 {
            target.min(self.max_scroll_y[idx])
        } else {
            target
        };
        true
    }

    pub fn refresh_hyperion_status(&mut self) {
        let status = hyperion::scan_pack_status(
            &self.runtime_root,
            self.config.game_dir.as_deref(),
            self.config.configured_hyperion_packs_dir(),
            self.hyperion.selected_codec,
            self.hyperion.selected_scope,
        );
        self.hyperion.status = status;
        if !self.hyperion.is_busy() {
            self.hyperion.status_line = self.hyperion.status.badge.summary().to_owned();
        }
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
        if self.closing {
            return false;
        }
        if self.hyperion.native_bake_prompt.is_some() {
            return match action {
                ActionId::CancelNativeRenderBake => true,
                ActionId::ConfirmNativeRenderBake => {
                    !self.game_running
                        && !self.prewarm.running
                        && !self.prepare.active()
                        && !self.hyperion.is_busy()
                        && self.config.title_exe().is_some()
                }
                _ => false,
            };
        }
        if matches!(
            action,
            ActionId::ConfirmNativeRenderBake | ActionId::CancelNativeRenderBake
        ) {
            return false;
        }
        if !self.setup.allows(action) {
            return false;
        }
        if matches!(action, ActionId::CancelPrewarm) {
            return self.prewarm.running;
        }
        if matches!(action, ActionId::CancelUpdateJob) {
            return self.updates.downloading || self.updates.checking;
        }
        if matches!(action, ActionId::HyperionPauseResume) {
            return self.hyperion.running;
        }
        if matches!(action, ActionId::HyperionCancel) {
            return self.hyperion.is_busy();
        }
        if !allows_action(
            action,
            &self.prepare,
            self.game_running || self.prewarm.running,
            self.updates.checking || self.updates.downloading || self.snapshot_busy,
            self.busy_label.is_some() || self.hyperion.is_busy(),
        ) {
            return false;
        }
        match action {
            ActionId::PrepareGame
            | ActionId::LaunchGame
            | ActionId::StartPrewarm
            | ActionId::HyperionVerify
            | ActionId::Setup(setup::Action::Prepare) => self.config.title_exe().is_some(),
            ActionId::HyperionStartBake => {
                self.config.title_exe().is_some()
                    && self.hyperion.status.disk.sufficient_space
                    && self.hyperion.selected_codec_supported()
            }
            ActionId::HyperionClearPacks => self.hyperion.can_clear(),
            ActionId::HyperionResetFolder => self.config.configured_hyperion_packs_dir().is_some(),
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
            || self.hyperion.is_busy()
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
                | HyperionOpenFolder
                | HyperionRefresh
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

    #[test]
    fn hyperion_action_gating_respects_idle_baking_ds_and_zero_bake_play() {
        let root = std::env::temp_dir().join(format!(
            "pegasus-launcher-hyperion-gate-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("game_scarlett_master.exe"), b"fixture").unwrap();

        let mut state = preview::tests::fixture(root.clone());
        // Zero-bake instant play is never blocked when packs are absent.
        assert_eq!(state.hyperion.status.badge, hyperion::PackBadge::Absent);
        assert!(state.allows(&LaunchGame));
        assert!(state.allows(&PrepareGame));
        // Without DirectStorage DLLs, default codec is Zlib and Bake is enabled!
        assert!(!state.hyperion.status.dstorage_ready);
        assert_eq!(state.hyperion.selected_codec, PgtxCodec::Zlib);
        assert!(state.allows(&HyperionStartBake));
        assert!(state.allows(&HyperionInstallDirectStorage));
        assert!(!state.allows(&HyperionPauseResume));
        assert!(!state.allows(&HyperionCancel));
        assert!(!state.allows(&HyperionResetFolder));

        // Selecting GDeflate without DirectStorage disables StartBake until DS 1.4.0 is installed.
        state.hyperion.selected_codec = PgtxCodec::GDeflate;
        assert!(!state.allows(&HyperionStartBake));
        assert!(state.allows(&HyperionInstallDirectStorage));
        assert!(state.allows(&LaunchGame));

        // While baking, Pause/Cancel/Refresh/OpenFolder stay enabled; conflicting mutations are blocked.
        state.hyperion.running = true;
        assert!(state.worker_active());
        assert!(state.allows(&HyperionPauseResume));
        assert!(state.allows(&HyperionCancel));
        assert!(state.allows(&HyperionRefresh));
        assert!(state.allows(&HyperionOpenFolder));
        assert!(!state.allows(&LaunchGame));
        assert!(!state.allows(&HyperionStartBake));
        assert!(!state.allows(&HyperionClearPacks));
        assert!(!state.allows(&HyperionInstallDirectStorage));

        // Verify requires_idle_runtime discipline.
        assert!(!HyperionPauseResume.requires_idle_runtime());
        assert!(!HyperionCancel.requires_idle_runtime());
        assert!(!HyperionOpenFolder.requires_idle_runtime());
        assert!(!HyperionRefresh.requires_idle_runtime());
        assert!(HyperionStartBake.requires_idle_runtime());
        assert!(HyperionClearPacks.requires_idle_runtime());
        assert!(HyperionInstallDirectStorage.requires_idle_runtime());
        assert!(ConfirmNativeRenderBake.requires_idle_runtime());
        assert!(!PromptNativeRenderBake.requires_idle_runtime());
        assert!(!CancelNativeRenderBake.requires_idle_runtime());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn native_render_bake_prompt_gates_cancels_and_confirms_cleanly() {
        use crate::first_run::SetupStatus;

        let root = std::env::temp_dir().join(format!(
            "pegasus-launcher-native-bake-prompt-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("bin")).unwrap();

        // 1. Without game_scarlett_master.exe -> warning toast, modal stays closed.
        let mut state = preview::tests::fixture(root.clone());
        state.config.game_dir = None;
        assert!(!state.allows(&ConfirmNativeRenderBake));
        assert!(!state.allows(&CancelNativeRenderBake));
        assert!(state.allows(&PromptNativeRenderBake));
        assert!(!state.prompt_native_render_bake());
        assert!(state.hyperion.native_bake_prompt.is_none());
        assert_eq!(state.toast_tone, ToastTone::Warning);

        // 2. Add title exe + synthetic archive + DS DLL pair -> opens prompt with live estimate & Zstd default.
        let game_dir = root.join("game");
        let ttdb_dir = game_dir.join("data").join("ttdb").join("terrain");
        std::fs::create_dir_all(&ttdb_dir).unwrap();
        std::fs::write(game_dir.join("game_scarlett_master.exe"), b"fixture").unwrap();
        std::fs::write(ttdb_dir.join("ttdb_terrain_0_7.ttpf"), vec![0u8; 64 * 1024]).unwrap();
        std::fs::write(root.join("bin/dstorage.dll"), b"FAKE_NOT_PE").unwrap();
        std::fs::write(root.join("bin/dstoragecore.dll"), b"FAKE_NOT_PE").unwrap();
        state.config.game_dir = Some(game_dir.clone());
        state.hyperion.selected_codec = PgtxCodec::Uncompressed;
        state.hyperion.selected_scope = BakeScope::HotDriving;

        // While game is running or prepare is active, prompt is guarded.
        state.game_running = true;
        assert!(!state.allows(&PromptNativeRenderBake));
        assert!(!state.prompt_native_render_bake());
        state.game_running = false;
        state.prepare = View::begin();
        assert!(!state.prompt_native_render_bake());
        state.prepare = View::default();

        // Open prompt from Tab::Play.
        assert!(state.prompt_native_render_bake());
        assert!(state.has_modal());
        let p = state.hyperion.native_bake_prompt.as_ref().unwrap();
        assert!(!p.from_setup);
        assert_eq!(p.codec, PgtxCodec::Zstd);
        assert_eq!(p.scope, BakeScope::All);
        assert_eq!(p.level, CompressionLevel::Default);
        assert_eq!(p.total_archives, 1);
        assert_eq!(p.remaining_archives, 1);
        assert!(p.estimated_bytes > 0);
        assert!(p.dstorage_gpu);

        // While modal is open, ONLY Confirm and Cancel are allowed; tabs/Launch/EasySetup blocked.
        assert!(state.allows(&ConfirmNativeRenderBake));
        assert!(state.allows(&CancelNativeRenderBake));
        for blocked in [
            LaunchGame,
            PrepareGame,
            EasySetup,
            SelectTab(Tab::Play),
            SelectTab(Tab::Shaders),
            PromptNativeRenderBake,
            HyperionStartBake,
        ] {
            assert!(
                !state.allows(&blocked),
                "{blocked:?} must be blocked while prompt is open"
            );
        }

        // Cancel from Tab::Play returns cleanly without mutating selected codec/scope or disk.
        assert!(state.cancel_native_render_bake());
        assert!(state.hyperion.native_bake_prompt.is_none());
        assert!(!state.has_modal());
        assert_eq!(state.active_tab, Tab::Play);
        assert_eq!(state.hyperion.selected_codec, PgtxCodec::Uncompressed);
        assert_eq!(state.hyperion.selected_scope, BakeScope::HotDriving);
        assert!(!root.join("pegasus-launcher.ini").exists());

        // 3. Open prompt from inside Easy Setup -> Cancel keeps Easy Setup open!
        state.open_setup();
        assert!(state.allows(&PromptNativeRenderBake));
        assert!(state.prompt_native_render_bake());
        assert!(
            state
                .hyperion
                .native_bake_prompt
                .as_ref()
                .unwrap()
                .from_setup
        );
        assert!(!state.allows(&Setup(setup::Action::Finish)));
        assert!(state.allows(&CancelNativeRenderBake));
        assert!(state.allows(&ConfirmNativeRenderBake));
        assert!(state.cancel_native_render_bake());
        assert!(state.setup.open);
        assert!(state.setup.visible());

        // 4. Open again from Easy Setup -> Confirm applies defaults, closes Easy Setup, switches to Shaders & scrolls!
        assert!(state.prompt_native_render_bake());
        assert!(state.confirm_native_render_bake());
        assert!(state.hyperion.native_bake_prompt.is_none());
        assert!(!state.setup.visible());
        assert_eq!(state.config.setup, SetupStatus::Finished);
        assert_eq!(state.active_tab, Tab::Shaders);
        assert!(state.scroll_y[Tab::Shaders.index()] > 0.0);
        assert_eq!(state.hyperion.selected_codec, PgtxCodec::Zstd);
        assert_eq!(state.hyperion.selected_scope, BakeScope::All);
        assert_eq!(state.hyperion.selected_level, CompressionLevel::Default);

        let _ = std::fs::remove_dir_all(&root);
    }
}
