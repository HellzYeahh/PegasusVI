//! Shared launcher UI state model, navigation tabs, hit-tested actions, and rendering modules.

pub mod preview;
pub mod render;
pub mod widgets;
pub mod window;

use std::path::PathBuf;

use windows::Win32::Graphics::Direct2D::Common::D2D_RECT_F;

use crate::crash_doctor::{self, DoctorAction, DoctorReport};
use crate::hardware::HardwareProfile;
use crate::health::{self, HealthAction, HealthReport};
use crate::runtime::{LauncherConfig, settings_ini_path};
use crate::saves_mods::{self, ModItem, SaveSlotSummary};
use crate::settings_io::{self, ConsoleProfile, FrameGenPreset, HudMode, Provider, QuickSettings};
use crate::shaders::{self, PrewarmProgress, ShaderCacheStats};
use crate::updater::{self, ReleaseInfo, RollbackSnapshot};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Play,
    Health,
    Shaders,
    ModsSaves,
    CrashDoctor,
    Updates,
}

impl Tab {
    pub const ALL: [Self; 6] = [
        Self::Play,
        Self::Health,
        Self::Shaders,
        Self::ModsSaves,
        Self::CrashDoctor,
        Self::Updates,
    ];

    pub fn nav_label(self) -> &'static str {
        match self {
            Self::Play => "PLAY",
            Self::Health => "PC HEALTH",
            Self::Shaders => "SHADERS",
            Self::ModsSaves => "MODS & SAVES",
            Self::CrashDoctor => "CRASH DOCTOR",
            Self::Updates => "UPDATES",
        }
    }

    pub fn header_title(self) -> &'static str {
        match self {
            Self::Play => "Play & Quick Configuration",
            Self::Health => "PC Health & 1-Click Auto-Fix",
            Self::Shaders => "Offline Shader Cache Pre-Warmer",
            Self::ModsSaves => "Save Migrator & Mod Manager",
            Self::CrashDoctor => "Plain-English Crash Doctor",
            Self::Updates => "GTAHub Releases, DLSS & Rollback",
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
                "Commit-aware warm manifest inspection & silent background pipeline warming"
            }
            Self::ModsSaves => {
                "SHA-256 verified backup-first save migration & non-destructive mod toggling"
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
            Self::CrashDoctor => 4,
            Self::Updates => 5,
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
    LaunchGame,
    LocateGame,
    OpenRuntimeFolder,
    OpenSettingsIni,
    SetConsoleProfile(ConsoleProfile),
    SetUpscaler(Provider),
    SetScale(&'static str),
    SetGenerator(Provider),
    SetFrameGen(FrameGenPreset),
    ToggleHighVramResident,
    SetHudMode(HudMode),
    ToggleSkipIntro,
    ToggleD3d12Debug,
    RescanHealth,
    RunHealthAction(HealthAction),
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
    CopySafeReport,
    OpenLogsFolder,
    RunDoctorAction(DoctorAction),
    CheckUpdates,
    InstallLatestRelease,
    InstallDlssSrFg,
    InstallDlssRr,
    CancelUpdateJob,
    CreateRollbackSnapshot,
    RestoreSnapshot(usize),
    OpenRollbackFolder,
}

#[derive(Debug, Clone)]
pub struct HitBox {
    pub rect: D2D_RECT_F,
    pub action: ActionId,
    pub enabled: bool,
}

impl HitBox {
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
}

/// Complete immutable-friendly UI state rendered by Direct2D.
pub struct LauncherState {
    pub runtime_root: PathBuf,
    pub active_tab: Tab,
    pub hovered_action: Option<ActionId>,
    pub scroll_y: [f32; 6],
    pub max_scroll_y: [f32; 6],

    pub config: LauncherConfig,
    pub quick_settings: QuickSettings,
    pub hardware: HardwareProfile,
    pub health: HealthReport,
    pub shaders: ShaderCacheStats,
    pub prewarm: PrewarmProgress,
    pub confirm_clear_cache: bool,
    pub saves: SaveSlotSummary,
    pub mods: Vec<ModItem>,
    pub doctor: DoctorReport,
    pub updates: UpdateUiState,

    pub toast_text: String,
    pub toast_tone: ToastTone,
    pub busy_label: Option<String>,
}

impl LauncherState {
    pub fn load_initial(runtime_root: PathBuf) -> Self {
        let config = LauncherConfig::load(&runtime_root);
        let ini_path = settings_ini_path(&runtime_root);
        let quick_settings = settings_io::load_quick_settings(&ini_path);
        let hardware = HardwareProfile::probe(&runtime_root);
        let health = health::run_health_checks(&runtime_root, &config, &hardware);
        let shaders = shaders::inspect_shader_cache(&runtime_root);
        let saves = saves_mods::inspect_saves(&runtime_root);
        let mods = saves_mods::scan_mods(&runtime_root);
        let doctor = crash_doctor::analyze_runtime_logs(&runtime_root, config.game_dir.as_deref());
        let snapshots = updater::list_rollback_snapshots(&runtime_root);

        let dlss_dir = runtime_root.join("bin").join("dlss");
        let has_dlss_srfg =
            dlss_dir.join("nvngx_dlss.dll").is_file() && dlss_dir.join("nvngx_dlssg.dll").is_file();
        let has_dlss_rr = dlss_dir.join("nvngx_dlssd.dll").is_file();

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
            active_tab: Tab::Play,
            hovered_action: None,
            scroll_y: [0.0; 6],
            max_scroll_y: [0.0; 6],
            config,
            quick_settings,
            hardware,
            health,
            shaders,
            prewarm: PrewarmProgress::default(),
            confirm_clear_cache: false,
            saves,
            mods,
            doctor,
            updates,
            toast_text,
            toast_tone: ToastTone::Info,
            busy_label: None,
        }
    }

    pub fn set_toast(&mut self, tone: ToastTone, msg: impl Into<String>) {
        self.toast_tone = tone;
        self.toast_text = msg.into();
    }

    pub fn refresh_dlss_flags(&mut self) {
        let dlss_dir = self.runtime_root.join("bin").join("dlss");
        self.updates.has_dlss_srfg =
            dlss_dir.join("nvngx_dlss.dll").is_file() && dlss_dir.join("nvngx_dlssg.dll").is_file();
        self.updates.has_dlss_rr = dlss_dir.join("nvngx_dlssd.dll").is_file();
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
        self.updates
            .releases
            .iter()
            .find(|r| !r.prerelease)
            .or_else(|| self.updates.releases.first())
    }

    pub fn has_newer_release(&self) -> bool {
        self.latest_release()
            .is_some_and(|r| updater::is_newer_version(&r.tag_name, pegasus_core::VERSION))
    }
}
