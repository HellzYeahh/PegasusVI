//! Shared launcher UI state model, navigation tabs, hit-tested actions, and rendering modules.

mod golden_sky;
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
use crate::hyperion::{self, BakeProgressFrame, HyperionBakeMode, HyperionPackStatus};
use crate::runtime::{LauncherConfig, settings_ini_path};
use crate::saves_mods::{self, ModItem, SaveSlotSummary};
use crate::settings_io::{
    self, ConsoleProfile, FrameGenPreset, HudMode, InquisitorSensitivity, Provider, QuickEdit,
    QuickSettings, SolariusGiMode,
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
            Self::Play => "Play",
            Self::Health => "PC check",
            Self::Shaders => "Prepare game",
            Self::ModsSaves => "Saves & mods",
            Self::Diagnostics => "Diagnostics",
            Self::CrashDoctor => "Crash help",
            Self::Updates => "Updates",
        }
    }

    pub fn header_subtitle(self) -> &'static str {
        match self {
            Self::Play => "Choose how the game looks and check your PC.",
            Self::Health => "Check your hardware, drivers and missing files.",
            Self::Shaders => "Build shaders before you play. Texture packs are optional.",
            Self::ModsSaves => "Back up your saves, import progress or turn mods on and off.",
            Self::Diagnostics => {
                "Use these tools to investigate a problem. Leave the heavier checks off during regular play."
            }
            Self::CrashDoctor => "See what went wrong and what to try next.",
            Self::Updates => "Check GTAHub for updates, add upscalers or restore a backup.",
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
pub enum QuickPage {
    Graphics,
    Upscaling,
    FrameGeneration,
    All,
}

impl QuickPage {
    const ALL: [Self; 4] = [
        Self::Graphics,
        Self::Upscaling,
        Self::FrameGeneration,
        Self::All,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Graphics => "Graphics preset",
            Self::Upscaling => "Upscaling",
            Self::FrameGeneration => "Frame generation",
            Self::All => "All options",
        }
    }

    fn hint(self) -> &'static str {
        match self {
            Self::Graphics => "Choose a console look. Restore removes custom graphics overrides.",
            Self::Upscaling => "Choose a method and balance image quality against speed.",
            Self::FrameGeneration => {
                "Add extra frames for smoother motion. Off uses real frames only."
            }
            Self::All => {
                "Auto-save is on. Change graphics and startup settings, or scroll down for your PC details."
            }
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
    PreparationDetails,
    ViewTexturePacks,
    QuickOptions(QuickPage),
    OpenPicker(Box<ActionId>, usize),
    ClosePicker,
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
    SetSolariusGi(SolariusGiMode),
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
    HyperionSetLearning(bool),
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
    HyperionSetBakeMode(HyperionBakeMode),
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
                | PreparationDetails
                | ViewTexturePacks
                | QuickOptions(_)
                | OpenPicker(..)
                | ClosePicker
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
    pub bake_mode: HyperionBakeMode,
    pub total_archives: usize,
    pub remaining_archives: usize,
    pub estimated_bytes: u64,
    pub available_disk_bytes: Option<u64>,
    pub sufficient_space: bool,
    pub packs_dir: PathBuf,
    pub pieces_dir: PathBuf,
    pub pieces_pack_count: usize,
    pub pieces_entry_count: u64,
    pub pieces_existing_bytes: u64,
    pub pieces_corrupt_packs: usize,
    pub pieces_staged_files: usize,
    pub pieces_additional_bytes: u64,
    pub dstorage_gpu: bool,
}

impl NativeBakePrompt {
    #[must_use]
    pub fn from_status(
        status: &HyperionPackStatus,
        codec: PgtxCodec,
        bake_mode: HyperionBakeMode,
        from_setup: bool,
    ) -> Self {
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
            bake_mode,
            total_archives: status.total_archives,
            remaining_archives,
            estimated_bytes: status.disk.estimated_required_bytes,
            available_disk_bytes: status.disk.available_disk_bytes,
            sufficient_space: status.sufficient_space_for(bake_mode),
            packs_dir: status.packs_dir.clone(),
            pieces_dir: status.pieces.pieces_dir.clone(),
            pieces_pack_count: status.pieces.pack_count,
            pieces_entry_count: status.pieces.entry_count,
            pieces_existing_bytes: status.pieces.existing_bytes,
            pieces_corrupt_packs: status.pieces.corrupt_packs,
            pieces_staged_files: status.pieces.staged_capture_files,
            pieces_additional_bytes: status.pieces.estimate.additional_bytes_needed,
            dstorage_gpu,
        }
    }

    /// Combined estimated additional bytes required for the currently selected [`HyperionBakeMode`].
    #[must_use]
    pub const fn total_estimated_bytes(&self) -> u64 {
        match self.bake_mode {
            HyperionBakeMode::TexturesOnly => self.estimated_bytes,
            HyperionBakeMode::TexturesAndPieces => self
                .estimated_bytes
                .saturating_add(self.pieces_additional_bytes),
        }
    }

    /// Recomputes `sufficient_space` for `mode` (preserving 1 GiB safety reserve).
    pub fn set_bake_mode(&mut self, mode: HyperionBakeMode) {
        const DISK_HEADROOM_BYTES: u64 = 1u64 << 30;
        self.bake_mode = mode;
        let needed = self.total_estimated_bytes();
        self.sufficient_space = if needed == 0 {
            true
        } else {
            self.available_disk_bytes
                .is_none_or(|avail| avail >= needed.saturating_add(DISK_HEADROOM_BYTES))
        };
    }
}

#[derive(Debug, Clone)]
pub struct HyperionUiState {
    pub status: HyperionPackStatus,
    pub selected_codec: PgtxCodec,
    pub selected_scope: BakeScope,
    pub selected_level: CompressionLevel,
    pub bake_mode: HyperionBakeMode,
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
    fn record_progress(&mut self, frame: BakeProgressFrame) {
        use hyperion::BakeEventKind;
        // A texture-only completion can arrive after the geometry verdict.
        if frame.event == BakeEventKind::Complete
            && self.last_frame.as_ref().is_some_and(|last| {
                matches!(
                    last.event,
                    BakeEventKind::PiecesSkipped
                        | BakeEventKind::PiecesVerified
                        | BakeEventKind::Error
                        | BakeEventKind::Cancelled
                )
            })
        {
            return;
        }
        self.observe_verification(&frame);
        self.paused = frame.paused;
        self.status_line = frame.status_line();
        self.last_frame = Some(frame);
    }

    fn observe_verification(&mut self, frame: &BakeProgressFrame) {
        if frame.verification_version > self.status.pieces.version
            && let Some(healthy) = frame.pieces_healthy
        {
            self.status.pieces.version = frame.verification_version;
            self.status.pieces.verification_failed =
                !healthy || frame.pieces_corrupt.unwrap_or(0) != 0;
        }
    }

    /// The scan paired with a bake or verify only checks indexes. Keep
    /// its explicit failure even if the CLI could not write the marker.
    /// Independent refreshes still pick up a successful external reverify.
    fn apply_completion_scan(&mut self, mut status: HyperionPackStatus) {
        if status.pieces.pieces_dir == self.status.pieces.pieces_dir {
            status.pieces.verification_failed |= self.status.pieces.verification_failed;
        }
        self.apply_scan(status);
    }

    fn apply_scan(&mut self, status: HyperionPackStatus) {
        if status.pieces.version > self.status.pieces.version {
            self.status = status;
        }
    }

    pub fn from_status(mut status: HyperionPackStatus) -> Self {
        let selected_codec = hyperion::default_native_bake_codec(&status);
        status.reestimate_disk(selected_codec);
        let status_line = status.native_summary();
        Self {
            status,
            selected_codec,
            selected_scope: BakeScope::All,
            selected_level: CompressionLevel::Default,
            bake_mode: HyperionBakeMode::TexturesOnly,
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
            || self.status.pieces.pack_count > 0
            || self.status.pieces.existing_bytes > 0
            || self.status.pieces.corrupt_packs > 0
    }
}

/// Complete immutable-friendly UI state rendered by Direct2D.
pub struct LauncherState {
    pub runtime_root: PathBuf,
    pub active_tab: Tab,
    pub quick_page: Option<QuickPage>,
    pub picker: Option<(ActionId, usize)>,
    pub scroll_y: [f32; Tab::ALL.len()],
    pub max_scroll_y: [f32; Tab::ALL.len()],

    pub setup: setup::Setup,
    pub config: LauncherConfig,
    // Live paints reuse this snapshot. Dispatch always probes the current file.
    display_title: Option<bool>,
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

    fn load_for_window(runtime_root: PathBuf) -> Self {
        // Overlap DXGI and driver checks with cache, pack and save inventories.
        // Join before accepting input so every gate sees one complete snapshot.
        let config = LauncherConfig::load(&runtime_root);
        std::thread::scope(|scope| {
            let check = || {
                let hw = HardwareProfile::probe_for_window(&runtime_root);
                let report = health::run_health_checks(&runtime_root, &config, &hw);
                (hw, report)
            };
            let probe = std::thread::Builder::new().spawn_scoped(scope, check);
            Self::assemble(runtime_root.clone(), config.clone(), || match probe {
                Ok(worker) => worker
                    .join()
                    .unwrap_or_else(|e| std::panic::resume_unwind(e)),
                Err(_) => check(),
            })
        })
    }

    fn finish_rebar(&mut self, result: Option<bool>) {
        // A full rescan replaces the profile and owns its own result, even if
        // support was unavailable. Never replace newer scan results or UI state.
        if self.hardware.pending_rebar.take().is_some() {
            self.hardware.rebar_gpu_upload = result;
            self.health.refresh_rebar(&self.hardware);
        }
    }

    fn with_hardware(runtime_root: PathBuf, hardware: HardwareProfile) -> Self {
        let config = LauncherConfig::load(&runtime_root);
        let health = health::run_health_checks(&runtime_root, &config, &hardware);
        Self::assemble(runtime_root, config, || (hardware, health))
    }

    fn assemble(
        runtime_root: PathBuf,
        config: LauncherConfig,
        finish_checks: impl FnOnce() -> (HardwareProfile, HealthReport),
    ) -> Self {
        let quick_settings = settings_io::load_quick_settings(&settings_ini_path(&runtime_root));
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
        let snapshots = updater::list_rollback_snapshots(&runtime_root);
        let (hardware, health) = finish_checks();
        let doctor = crash_doctor::analyze_runtime_logs_for_vendor(
            &runtime_root,
            config.game_dir.as_deref(),
            Some(hardware.gpu_vendor),
        );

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
                "Choose Check for Updates to find a newer version or optional graphics packs."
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
            quick_page: None,
            picker: None,
            scroll_y: [0.0; Tab::ALL.len()],
            max_scroll_y: [0.0; Tab::ALL.len()],
            config,
            display_title: None,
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
        if !self.allows(&ActionId::PromptNativeRenderBake) {
            return false;
        }
        if self.config.title_exe().is_none() {
            let msg = if self.setup.open {
                "Locate game_scarlett_master.exe in Step 01 first before starting Full Native Prepare."
            } else {
                "Locate game_scarlett_master.exe first before starting Full Native Prepare."
            };
            self.set_toast(ToastTone::Warning, msg);
            return false;
        }
        if self.game_running || self.prewarm.running {
            self.set_toast(
                ToastTone::Warning,
                "Close the running game before starting Full Native Prepare.",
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
                "Wait for Prepare Game to finish or cancel it before starting Full Native Prepare.",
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
        let default_mode = if fresh.can_offer_learning()
            || (fresh.textures_ready() && fresh.needs_native_preparation())
        {
            HyperionBakeMode::TexturesAndPieces
        } else {
            self.hyperion.bake_mode
        };
        let prompt = NativeBakePrompt::from_status(&fresh, codec, default_mode, self.setup.open);
        self.hyperion.native_bake_prompt = Some(prompt);
        true
    }

    pub fn cancel_native_render_bake(&mut self) -> bool {
        if let Some(prompt) = self.hyperion.native_bake_prompt.take() {
            if prompt.from_setup {
                self.set_toast(
                    ToastTone::Info,
                    "Full Native Prepare cancelled. Continue Easy Setup or reopen anytime.",
                );
            } else {
                self.set_toast(ToastTone::Info, "Full Native Prepare cancelled.");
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
        self.hyperion.bake_mode = prompt.bake_mode;
        self.refresh_hyperion_status();

        if prompt.from_setup && self.setup.open {
            self.config.setup = crate::first_run::SetupStatus::Finished;
            self.setup = setup::Setup::default();
            let _ = self.config.save(&self.runtime_root);
        }

        self.select_tab(Tab::Shaders, Some(render::HYPERION_CARD_SCROLL_Y));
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
        self.hyperion.apply_scan(status);
        if !self.hyperion.is_busy() {
            self.hyperion.status_line = self.hyperion.status.native_summary();
        }
    }

    fn refresh_display_title(&mut self) {
        self.display_title = Some(self.config.title_exe().is_some());
    }

    fn display_has_title(&self) -> bool {
        self.display_title
            .unwrap_or_else(|| self.config.title_exe().is_some())
    }

    // A fresh on-disk manifest is enough to foreground Play for a returning
    // player. Only the worker's final checked report can say "Ready".
    fn prefer_play(&self) -> bool {
        !self.prepare.active()
            && !self.prewarm.running
            && !self.game_running
            && self.display_has_title()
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
        } else if !self.prepare.active() && !self.display_has_title() {
            "Locate the game to prepare shaders or play.".into()
        } else if self.prepare.outcome.is_none() && self.prefer_play() {
            "Shader cache found. Use Prepare game to refresh it.".into()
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
        self.allows_with(action, || self.config.title_exe().is_some())
    }

    fn display_allows(&self, action: &ActionId) -> bool {
        self.allows_with(action, || self.display_has_title())
    }

    fn allows_with(&self, action: &ActionId, has_title: impl Fn() -> bool) -> bool {
        if self.closing {
            return false;
        }
        if let Some(prompt) = self.hyperion.native_bake_prompt.as_ref() {
            return match action {
                ActionId::CancelNativeRenderBake | ActionId::HyperionSetBakeMode(_) => true,
                ActionId::ConfirmNativeRenderBake => {
                    let needs_disk = prompt.remaining_archives > 0
                        || (prompt.bake_mode.include_pieces() && prompt.pieces_staged_files > 0);
                    !self.game_running
                        && !self.prewarm.running
                        && !self.prepare.active()
                        && !self.hyperion.is_busy()
                        && has_title()
                        && (!needs_disk || prompt.sufficient_space)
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
        if let ActionId::OpenPicker(first, _) = action {
            return self.allows_with(first, has_title);
        }
        if *action == ActionId::ClosePicker {
            return self.picker.is_some();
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
            ActionId::PromptNativeRenderBake => {
                self.setup.open
                    || !self.play_home()
                    || self.hyperion.status.needs_native_preparation()
                    || self.hyperion.status.can_offer_learning()
            }
            ActionId::PrepareGame
            | ActionId::LaunchGame
            | ActionId::StartPrewarm
            | ActionId::HyperionVerify
            | ActionId::Setup(setup::Action::Prepare) => has_title(),
            ActionId::HyperionStartBake => {
                has_title()
                    && self
                        .hyperion
                        .status
                        .sufficient_space_for(self.hyperion.bake_mode)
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

    fn play_home(&self) -> bool {
        self.active_tab == Tab::Play && self.quick_page.is_none()
    }

    fn launch_shortcut(&self, hits: &[HitBox]) -> Option<usize> {
        if !self.play_home() || self.picker.is_some() || !self.allows(&ActionId::LaunchGame) {
            return None;
        }
        hits.iter()
            .rposition(|h| h.enabled && h.action == ActionId::LaunchGame)
    }

    fn select_tab(&mut self, tab: Tab, scroll: Option<f32>) {
        if tab == Tab::Play {
            self.show_play(None);
            return;
        }
        self.active_tab = tab;
        self.quick_page = None;
        // A shortcut supplies a destination. Ordinary tabs keep their scroll history.
        // The next full layout clamps it to the current viewport, including after a resize.
        if let Some(position) = scroll {
            self.scroll_y[tab.index()] = position;
        }
    }

    fn show_play(&mut self, page: Option<QuickPage>) {
        self.active_tab = Tab::Play;
        self.quick_page = page;
        self.picker = None;
        self.scroll_y[Tab::Play.index()] = 0.0;
        self.max_scroll_y[Tab::Play.index()] = 0.0;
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
                | PreparationDetails
                | ViewTexturePacks
                | QuickOptions(_)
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
    #[ignore = "timing only; run alone with isolated TEMP and LOCALAPPDATA, no game environment"]
    fn time_startup_scans() {
        use std::{env, fs, time::Instant};
        let temp = env::temp_dir();
        assert_eq!(
            env::var_os("LOCALAPPDATA").map(PathBuf::from).as_ref(),
            Some(&temp)
        );
        assert!(env::var_os("PEGASUS_GAME_DIR").is_none());
        let parent = temp.join(format!("launcher-startup-{}", std::process::id()));
        fs::create_dir(&parent).unwrap();
        let root = parent.join("runtime");
        fs::create_dir(&root).unwrap();
        for files in [0, 4096] {
            if files > 0 {
                let cache = root.join("cache/shaders");
                fs::create_dir_all(&cache).unwrap();
                for i in 0..files {
                    fs::write(cache.join(i.to_string()), []).unwrap();
                }
            }
            let start = Instant::now();
            let mut window = LauncherState::load_for_window(root.clone());
            let first = start.elapsed();
            assert!(window.hardware.rebar_gpu_upload.is_none());
            assert!(window.config.game_dir.is_none());
            assert_eq!(window.shaders.cache_file_count, files);
            assert!(!window.worker_active() && !window.game_running);
            assert!(!window.allows(&LaunchGame));
            let hw = window.hardware.clone();
            let start = Instant::now();
            window.finish_rebar(std::thread::spawn(move || hw.probe_rebar()).join().unwrap());
            let advisory = start.elapsed();
            let start = Instant::now();
            let full = LauncherState::load_initial(root.clone());
            let serial = start.elapsed();
            eprintln!(
                "files={files} window={first:.2?} deferred={advisory:.2?} serial={serial:.2?}"
            );
            assert!(window.config == full.config && window.quick_settings == full.quick_settings);
            assert_eq!(window.hardware.gpu_vendor, full.hardware.gpu_vendor);
            assert_eq!(window.hardware.vram_tier, full.hardware.vram_tier);
            assert_eq!(
                window.hardware.rebar_gpu_upload,
                full.hardware.rebar_gpu_upload
            );
            assert_eq!(window.shaders.freshness, full.shaders.freshness);
            assert_eq!(window.hyperion.selected_codec, full.hyperion.selected_codec);
            assert!(
                window.health.items.iter().map(|item| &item.summary).eq(full
                    .health
                    .items
                    .iter()
                    .map(|item| &item.summary))
            );
            assert!(
                !settings_ini_path(&root).exists() && !root.join("pegasus-launcher.ini").exists()
            );
        }
        fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn deferred_rebar_updates_only_the_advisory_once() {
        let mut state = preview::tests::fixture(std::env::temp_dir().join("startup-tests/empty"));
        state.hardware.pending_rebar = Some(Default::default());
        state.select_tab(Tab::Diagnostics, Some(36.0));
        state.set_toast(ToastTone::Warning, "Newer message");
        state.busy_label = Some("Another task".into());
        let before = state.health.clone();
        state.finish_rebar(Some(true));
        assert!(state.hardware.pending_rebar.is_none());
        assert_eq!(state.hardware.rebar_gpu_upload, Some(true));
        let changes: Vec<_> = state
            .health
            .items
            .iter()
            .zip(&before.items)
            .filter(|(new, old)| new.summary != old.summary)
            .collect();
        assert_eq!(changes.len(), 1);
        assert!(changes[0].0.summary.contains("ReBAR GPU_UPLOAD ON"));
        assert_eq!(state.health.ok_count, before.ok_count);
        assert_eq!(state.health.warn_count, before.warn_count);
        assert_eq!(state.active_tab, Tab::Diagnostics);
        assert_eq!(state.current_scroll(), 36.0);
        assert_eq!(state.toast_text, "Newer message");
        assert_eq!(state.busy_label.as_deref(), Some("Another task"));
        state.finish_rebar(Some(false));
        assert_eq!(state.hardware.rebar_gpu_upload, Some(true));
        // A newer manual rescan owns the result, including an unknown one.
        state.hardware.rebar_gpu_upload = None;
        state.health = before;
        state.finish_rebar(Some(false));
        assert_eq!(state.hardware.rebar_gpu_upload, None);
        assert!(
            state
                .health
                .items
                .iter()
                .any(|item| item.summary.contains("ReBAR N/A"))
        );
    }

    #[test]
    fn preparation_shortcuts_override_only_the_requested_scroll_position() {
        let mut state = preview::tests::fixture(std::env::temp_dir().join("navigation-fixture"));
        state.select_tab(Tab::Shaders, Some(83.0));
        state.select_tab(Tab::Health, Some(14.0));
        state.select_tab(Tab::Shaders, None);
        assert_eq!(state.current_scroll(), 83.0);
        state.show_play(Some(QuickPage::All));
        state.select_tab(Tab::Shaders, Some(render::HYPERION_CARD_SCROLL_Y));
        assert_eq!(state.current_scroll(), render::HYPERION_CARD_SCROLL_Y);
        assert_eq!(state.quick_page, None);
        state.select_tab(Tab::Shaders, Some(0.0));
        assert_eq!(state.current_scroll(), 0.0);
        state.select_tab(Tab::Health, None);
        assert_eq!(state.current_scroll(), 14.0);
    }

    #[test]
    fn preparing_allows_navigation_and_controls_but_blocks_conflicting_actions() {
        let active = View::begin();
        let allowed = |action| allows_action(&action, &active, false, false, false);
        for tab in Tab::ALL {
            assert!(allowed(SelectTab(tab)));
        }
        for shortcut in [PreparationDetails, ViewTexturePacks] {
            assert!(!shortcut.requires_idle_runtime());
            assert!(allowed(shortcut));
        }
        for page in QuickPage::ALL {
            assert!(allowed(QuickOptions(page)));
            assert!(!QuickOptions(page).requires_idle_runtime());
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
            SetSolariusGi(SolariusGiMode::High),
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
        assert_eq!(Tab::Diagnostics.nav_label(), "Diagnostics");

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
    fn enter_requires_an_enabled_home_hit_and_respects_paused_work() {
        let root = std::env::temp_dir().join(format!("launcher-keys-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        std::fs::write(root.join("game_scarlett_master.exe"), b"fixture").unwrap();
        let mut state = preview::tests::fixture(root.clone());
        let mut hits = [HitBox {
            rect: widgets::rect_wh(20.0, 20.0, 80.0, 32.0),
            action: LaunchGame,
            enabled: false,
        }];
        assert_eq!(state.launch_shortcut(&[]), None);
        assert_eq!(state.launch_shortcut(&hits), None);
        hits[0].enabled = true;
        assert_eq!(state.launch_shortcut(&hits), Some(0));
        let title = state.config.game_dir.take();
        state.display_title = Some(true);
        assert!(state.display_allows(&LaunchGame));
        assert!(!state.allows(&LaunchGame));
        assert_eq!(state.launch_shortcut(&hits), None);
        state.config.game_dir = title;
        state.refresh_display_title();
        for page in QuickPage::ALL {
            state.show_play(Some(page));
            assert_eq!(state.launch_shortcut(&hits), None);
        }
        let trigger = OpenPicker(Box::new(ToggleSkipIntro), 0);
        assert!(state.allows(&trigger));
        state.picker = Some((ToggleSkipIntro, 0));
        assert!(state.allows(&ClosePicker));
        state.scroll_y[0] = 42.0;
        state.show_play(None);
        assert_eq!(state.current_scroll(), 0.0);
        assert!(!state.allows(&ClosePicker));
        state.open_setup();
        assert_eq!(state.launch_shortcut(&hits), None);
        assert!(!state.allows(&QuickOptions(QuickPage::All)));
        assert!(!state.allows(&trigger));
        state.setup.open = false;
        state.prepare = View::begin();
        state.prepare.progress.as_mut().unwrap().paused = true;
        assert_eq!(state.launch_shortcut(&hits), None);
        assert!(state.allows(&PrepareControl(Control::Resume)));
        assert!(!state.allows(&trigger));
        assert!(state.allows(&SelectTab(Tab::Shaders)));
        assert!(!state.allows(&PrepareControl(Control::Pause)));
        assert!(!state.allows(&PromptNativeRenderBake));
        std::fs::remove_dir_all(root).unwrap();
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
    fn hyperion_completion_keeps_skips_and_failures_visible_with_old_textures() {
        use hyperion::{BakeEventKind, parse_progress_line};
        let mut state =
            preview::tests::fixture(std::env::temp_dir().join("launcher-completion-fixture"));
        let job = &mut state.hyperion;
        job.status.badge = hyperion::PackBadge::Ready;
        job.status.scope = BakeScope::All;
        job.status.ready_archives = 57;
        job.status.total_archives = 57;
        let skipped = parse_progress_line(r#"{"event":"pieces_skipped"}"#).unwrap();
        let complete = parse_progress_line(r#"{"event":"complete","phase":"done","archives_done":57,"archives_total":57,"textures_done":9,"textures_total":9,"bytes_written":1,"skipped":0,"paused":false,"current_archive":"","message":"Ready"}"#).unwrap();
        for event in [
            BakeEventKind::PiecesSkipped,
            BakeEventKind::Cancelled,
            BakeEventKind::Error,
        ] {
            let mut f = skipped.clone();
            f.event = event;
            job.last_frame = None;
            job.record_progress(f.clone());
            let verdict = job.status_line.clone();
            job.record_progress(complete.clone());
            assert_eq!(job.status_line, verdict);
            assert_eq!(job.last_frame.as_ref().unwrap().event, event);
        }
        assert_eq!(
            job.status.native_summary(),
            "Textures ready 57/57 · No geometry captured"
        );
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

        // While modal is open, ONLY Confirm, Cancel, and BakeMode toggle are allowed; tabs/Launch/EasySetup blocked.
        assert!(state.allows(&ConfirmNativeRenderBake));
        assert!(state.allows(&CancelNativeRenderBake));
        assert!(state.allows(&HyperionSetBakeMode(HyperionBakeMode::TexturesOnly)));
        assert!(state.allows(&HyperionSetBakeMode(HyperionBakeMode::TexturesAndPieces)));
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

        // Default bake mode is TexturesOnly; without staged captures geometry estimate is 0 B,
        // and with staged captures switching to TexturesAndPieces adds real geometry estimate.
        {
            let p_mut = state.hyperion.native_bake_prompt.as_mut().unwrap();
            assert_eq!(p_mut.bake_mode, HyperionBakeMode::TexturesOnly);
            let tex_only_est = p_mut.total_estimated_bytes();
            assert_eq!(p_mut.pieces_additional_bytes, 0);
            p_mut.pieces_staged_files = 1;
            p_mut.pieces_additional_bytes = 65_536;
            p_mut.set_bake_mode(HyperionBakeMode::TexturesAndPieces);
            assert_eq!(p_mut.bake_mode, HyperionBakeMode::TexturesAndPieces);
            assert_eq!(p_mut.total_estimated_bytes(), tex_only_est + 65_536);
        }

        // Cancel from Tab::Play returns cleanly without mutating selected codec/scope/bake_mode or disk.
        assert!(state.cancel_native_render_bake());
        assert!(state.hyperion.native_bake_prompt.is_none());
        assert!(!state.has_modal());
        // Outside modal, HyperionSetBakeMode respects the idle runtime guard just like codec/scope.
        assert!(state.allows(&HyperionSetBakeMode(HyperionBakeMode::TexturesAndPieces)));
        state.game_running = true;
        assert!(!state.allows(&HyperionSetBakeMode(HyperionBakeMode::TexturesAndPieces)));
        state.game_running = false;
        // Presence of `.pgpc` packs enables `can_clear()` even when `.pgtx` packs are absent.
        assert!(!state.hyperion.can_clear());
        state.hyperion.status.pieces.pack_count = 1;
        assert!(state.hyperion.can_clear());
        state.hyperion.status.pieces.pack_count = 0;
        assert_eq!(state.active_tab, Tab::Play);
        assert_eq!(state.hyperion.selected_codec, PgtxCodec::Uncompressed);
        assert_eq!(state.hyperion.selected_scope, BakeScope::HotDriving);
        assert_eq!(state.hyperion.bake_mode, HyperionBakeMode::TexturesOnly);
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

        // 4. Open again from Easy Setup, opt into Geometry Pieces -> Confirm applies mode + defaults!
        assert!(state.prompt_native_render_bake());
        state
            .hyperion
            .native_bake_prompt
            .as_mut()
            .unwrap()
            .set_bake_mode(HyperionBakeMode::TexturesAndPieces);
        assert!(state.confirm_native_render_bake());
        assert!(state.hyperion.native_bake_prompt.is_none());
        assert!(!state.setup.visible());
        assert_eq!(state.config.setup, SetupStatus::Finished);
        assert_eq!(state.active_tab, Tab::Shaders);
        assert!(state.scroll_y[Tab::Shaders.index()] > 0.0);
        assert_eq!(state.hyperion.selected_codec, PgtxCodec::Zstd);
        assert_eq!(state.hyperion.selected_scope, BakeScope::All);
        assert_eq!(state.hyperion.selected_level, CompressionLevel::Default);
        assert_eq!(
            state.hyperion.bake_mode,
            HyperionBakeMode::TexturesAndPieces
        );

        // Texture-only installations without staged captures have no pending work.
        state.show_play(None);
        state.hyperion.status.scope = BakeScope::All;
        state.hyperion.status.badge = hyperion::PackBadge::Partial;
        assert!(!state.hyperion.status.is_full_native_ready());
        assert!(state.allows(&PromptNativeRenderBake));

        state.hyperion.status.badge = hyperion::PackBadge::Ready;
        state.hyperion.status.pieces.pack_count = 0;
        state.hyperion.status.pieces.corrupt_packs = 0;
        state.hyperion.status.pieces.staged_capture_files = 0;
        state
            .hyperion
            .status
            .pieces
            .estimate
            .additional_bytes_needed = 0;
        assert!(state.hyperion.status.textures_ready());
        assert!(!state.hyperion.status.is_full_native_ready());
        assert!(state.allows(&PromptNativeRenderBake));
        assert!(state.allows(&HyperionSetLearning(true)));
        state.hyperion.status.pieces.learning_enabled = true;
        assert!(state.allows(&HyperionSetLearning(false)));
        assert!(!state.allows(&PromptNativeRenderBake));
        assert!(!state.prompt_native_render_bake());
        state.game_running = true;
        assert!(!state.allows(&HyperionSetLearning(false)));
        state.game_running = false;

        state.hyperion.status.pieces.staged_capture_files = 3;
        state
            .hyperion
            .status
            .pieces
            .estimate
            .additional_bytes_needed = 4 << 20;
        assert!(!state.hyperion.status.is_full_native_ready());
        assert!(state.allows(&PromptNativeRenderBake));

        state.hyperion.status.pieces.pack_count = 51;
        state.hyperion.status.pieces.entry_count = 30;
        state.hyperion.status.pieces.covered_capture_files = 3;
        state
            .hyperion
            .status
            .pieces
            .estimate
            .additional_bytes_needed = 0;
        assert!(state.hyperion.status.is_full_native_ready());
        assert!(!state.allows(&PromptNativeRenderBake));

        let from_index = state.hyperion.status.clone();
        let failed = hyperion::parse_progress_line(r#"{"event":"pieces_verified","healthy":false,"corrupt_packs":0,"total_entries":30,"verified_entries":0}"#).unwrap();
        state.hyperion.observe_verification(&failed);
        state.hyperion.apply_scan(from_index.clone());
        assert!(!state.hyperion.status.is_full_native_ready());
        assert!(state.allows(&PromptNativeRenderBake));
        let verified = hyperion::parse_progress_line(r#"{"event":"pieces_verified","healthy":true,"total_entries":30,"verified_entries":30}"#).unwrap();
        state.hyperion.observe_verification(&verified);
        state.hyperion.apply_scan(from_index);
        assert!(state.hyperion.status.is_full_native_ready());

        let mut obsolete = state.hyperion.status.clone();
        obsolete.pieces.verification_failed = true;
        let mut external_repair = state.hyperion.status.clone();
        let later_failure =
            hyperion::parse_progress_line(r#"{"event":"pieces_verified","healthy":false}"#)
                .unwrap();
        state.hyperion.observe_verification(&later_failure);
        assert!(!state.hyperion.status.is_full_native_ready());
        // The verifier could not persist its marker. Its own completion scan
        // has matching indexes but cannot negate the explicit failure.
        let mut completion = external_repair.clone();
        completion.pieces.version = hyperion::next_scan_version();
        state.hyperion.apply_completion_scan(completion);
        assert!(!state.hyperion.status.is_full_native_ready());
        external_repair.pieces.version = hyperion::next_scan_version();
        state.hyperion.apply_scan(external_repair);
        state.hyperion.apply_scan(obsolete);
        state.hyperion.observe_verification(&later_failure);
        assert!(state.hyperion.status.is_full_native_ready());

        state.hyperion.status.pieces.corrupt_packs = 1;
        assert!(!state.hyperion.status.is_full_native_ready());
        assert!(state.allows(&PromptNativeRenderBake));

        let _ = std::fs::remove_dir_all(&root);
    }
}
