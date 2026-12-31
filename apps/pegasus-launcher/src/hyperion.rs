//! Clean-room Launcher backend for optional native PC texture packs (`.pgtx`)
//! and Windows DirectStorage `1.4.0` streaming readiness.
//!
//! Provides a self-contained status scanner, codec- & scope-aware real disk-space
//! estimator, NDJSON progress parser for `pegasus.exe bake-packs`, safe pack cleanup,
//! and spawn/pause/resume/cancel/verify session handle wired into the Shaders tab.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};

use anyhow::{Context, Result, bail};
use pegasus_hyperion::{
    ArchiveBakeStatus, BakeScope, CompressionLevel, DsCodecModule, HyperionManifest,
    MANIFEST_FILENAME, PgpcCodec, PgtxCodec, PgtxPack, PieceBakeEstimate, PiecePackStore,
    discover_game_archives_filtered, discover_rpf9_archives,
};
use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows_core::PCWSTR;

use crate::json;
use crate::runtime::{path_is_unsafe_reparse, pegasus_exe_path};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const DISK_HEADROOM_BYTES: u64 = 1u64 << 30; // 1 GiB safety reserve

/// User-facing status badge for optional native PC texture packs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackBadge {
    /// Zero-bake instant play active (no texture packs generated yet).
    Absent,
    /// Some archives are baked; remaining archives can be resumed anytime.
    Partial,
    /// All discovered archives are baked and verified ready for fast GPU loading.
    Ready,
    /// Source archives changed since packs were baked; refresh recommended.
    Stale,
    /// One or more `.pgtx` packs failed integrity validation and should be rebuilt.
    Corrupt,
}

impl PackBadge {
    /// Compact uppercase badge label for the Launcher status pill.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Absent => "OPTIONAL (INSTANT PLAY)",
            Self::Partial => "PARTIAL (RESUMABLE)",
            Self::Ready => "READY",
            Self::Stale => "REFRESH RECOMMENDED",
            Self::Corrupt => "REBUILD NEEDED",
        }
    }

    /// Concise player-facing helper description.
    #[must_use]
    pub const fn summary(self) -> &'static str {
        match self {
            Self::Absent => {
                "Zero-bake instant play active. Optional texture packs can speed up streaming."
            }
            Self::Partial => {
                "Texture pack build paused or incomplete. Resume anytime to finish remaining files."
            }
            Self::Ready => {
                "Optional PC texture packs are verified and ready for high-speed streaming."
            }
            Self::Stale => {
                "Game files changed since texture packs were built. Run resume to update changed packs."
            }
            Self::Corrupt => {
                "One or more texture pack files failed integrity checks. Run resume to repair them."
            }
        }
    }
}

/// Conservative output-size percentage multiplier relative to source archive bytes for `codec`.
///
/// - `GDeflate` / `Zlib`: `~1.08×` (~62 GiB All / ~36 GiB City Core / ~26 GiB Hot Driving)
/// - `Zstd`: `~0.96×` (~55 GiB All / ~32 GiB City Core)
/// - `Uncompressed`: `~2.65×` (~155 GiB All / ~110 GiB City Core)
#[must_use]
pub const fn codec_size_multiplier_pct(codec: PgtxCodec) -> u64 {
    match codec {
        PgtxCodec::GDeflate | PgtxCodec::Zlib => 108,
        PgtxCodec::Zstd => 96,
        PgtxCodec::Uncompressed => 265,
    }
}

/// Estimates required output disk bytes for `remaining_source_bytes` using `codec`.
#[must_use]
pub fn estimate_required_bytes(remaining_source_bytes: u64, codec: PgtxCodec) -> u64 {
    let pct = codec_size_multiplier_pct(codec);
    ((u128::from(remaining_source_bytes) * u128::from(pct)).div_ceil(100)) as u64
}

/// Disk space estimate for optional PC texture pack storage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiskSpaceEstimate {
    /// Total bytes of discovered source archives matching the active scope in `game_dir`.
    pub source_bytes: u64,
    /// Source bytes of archives still needing to be baked/rebuilt in the active scope.
    pub remaining_source_bytes: u64,
    /// Conservative estimated additional disk bytes needed to complete baking for the active codec.
    pub estimated_required_bytes: u64,
    /// Bytes already occupied by existing `.pgtx` files in `packs_dir`.
    pub existing_pack_bytes: u64,
    /// Free bytes available to the current user on the target volume (`None` if unavailable).
    pub available_disk_bytes: Option<u64>,
    /// `true` when available disk space covers `estimated_required_bytes` (with 1 GiB safety margin).
    pub sufficient_space: bool,
}

impl DiskSpaceEstimate {
    /// Formats a byte count cleanly into GiB/MiB/KiB for Launcher display.
    #[must_use]
    pub fn format_bytes(bytes: u64) -> String {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        const MIB: f64 = 1024.0 * 1024.0;
        const KIB: f64 = 1024.0;
        if bytes as f64 >= GIB {
            format!("{:.2} GiB", bytes as f64 / GIB)
        } else if bytes as f64 >= MIB {
            format!("{:.1} MiB", bytes as f64 / MIB)
        } else if bytes as f64 >= KIB {
            format!("{:.1} KiB", bytes as f64 / KIB)
        } else {
            format!("{bytes} B")
        }
    }

    /// Recomputes `estimated_required_bytes` and `sufficient_space` for a new `codec` without rescanning disk.
    pub fn update_for_codec(&mut self, codec: PgtxCodec) {
        self.estimated_required_bytes = estimate_required_bytes(self.remaining_source_bytes, codec);
        self.sufficient_space = if self.estimated_required_bytes == 0 {
            true
        } else {
            self.available_disk_bytes.is_none_or(|avail| {
                avail
                    >= self
                        .estimated_required_bytes
                        .saturating_add(DISK_HEADROOM_BYTES)
            })
        };
    }
}

/// Detected DirectStorage DLL & codec availability for a PegasusVI runtime root.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DirectStorageStatus {
    pub dstorage_dll: bool,
    pub dstorage_core_dll: bool,
    /// `true` when BOTH `dstorage.dll` and `dstoragecore.dll` exist side-by-side.
    pub pair_present: bool,
    /// `true` when live PE probing of `dstorage.dll` succeeded (`DStorageCreateCompressionCodec` loaded).
    pub probed: bool,
    pub gpu_gdeflate: bool,
    pub gpu_zstd: bool,
}

/// Opt-in Native Render Bake mode controlling whether DirectStorage `.pgpc`
/// geometry piece packs are included alongside `.pgtx` texture packs.
///
/// Zero-Bake instant play stays the default when unbaked (`0 B`); when baking,
/// `TexturesOnly` is the default mode and `TexturesAndPieces` is strictly opt-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HyperionBakeMode {
    /// Default bake mode: converts `.pgtx` textures only (`0 B` geometry tax).
    #[default]
    TexturesOnly,
    /// Opt-in bake mode: converts `.pgtx` textures + `.pgpc` DirectStorage geometry pieces.
    TexturesAndPieces,
}

impl HyperionBakeMode {
    /// Returns `true` when optional `.pgpc` geometry packs are enabled for this bake mode.
    #[must_use]
    pub const fn include_pieces(self) -> bool {
        matches!(self, Self::TexturesAndPieces)
    }

    /// Localized user-facing mode label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::TexturesOnly => pegasus_core::i18n::text("hyperion.bake_mode.textures_only"),
            Self::TexturesAndPieces => {
                pegasus_core::i18n::text("hyperion.bake_mode.textures_and_pieces")
            }
        }
    }
}

/// Fast read-only readiness status for 100% offline RPF9 geometry/CPU-LZ4/BVH-facts baking.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Rpf9OfflineReadiness {
    pub retail_exe_present: bool,
    pub rpf_archive_count: usize,
    pub rpf_total_bytes: u64,
    pub cpu_lz4_pack_count: usize,
    pub bvh_facts_pack_count: usize,
    /// `true` when retail `game_scarlett_master.exe` + `.rpf` archives are present for opt-in offline baking.
    pub offline_bake_available: bool,
}

/// Scans `game_dir` and `pieces_dir` strictly read-only (metadata only) to report
/// opt-in offline RPF9 geometry/CPU-LZ4/BVH-facts readiness for the Launcher UI.
#[must_use]
pub fn scan_rpf9_offline_readiness(
    game_dir: Option<&Path>,
    pieces_dir: &Path,
) -> Rpf9OfflineReadiness {
    let mut out = Rpf9OfflineReadiness::default();
    if let Some(gd) = game_dir.filter(|d| d.is_dir()) {
        let corpus = discover_rpf9_archives(gd);
        out.retail_exe_present = corpus.retail_exe_path.is_some();
        out.rpf_archive_count = corpus.archive_paths.len();
        out.rpf_total_bytes = corpus.total_bytes;
        out.offline_bake_available = out.retail_exe_present && out.rpf_archive_count > 0;
    }
    if let Ok(rd) = fs::read_dir(pieces_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                if ext.eq_ignore_ascii_case("pglz") {
                    out.cpu_lz4_pack_count += 1;
                } else if ext.eq_ignore_ascii_case("pgbf") {
                    out.bvh_facts_pack_count += 1;
                }
            }
        }
    }
    out
}

/// Scanned on-disk status and disk estimate for optional `.pgpc` geometry piece packs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HyperionPiecesStatus {
    pub version: u64,
    pub pieces_dir: PathBuf,
    pub learning_enabled: bool,
    pub pack_count: usize,
    pub entry_count: u64,
    pub existing_bytes: u64,
    pub corrupt_packs: usize,
    pub verification_failed: bool,
    pub staged_capture_files: usize,
    pub covered_capture_files: usize,
    pub staged_capture_bytes: u64,
    pub estimate: PieceBakeEstimate,
    pub offline_rpf9: Rpf9OfflineReadiness,
}

impl HyperionPiecesStatus {
    #[must_use]
    pub fn installed(&self) -> bool {
        self.pack_count > 0 && self.entry_count > 0
    }

    #[must_use]
    pub fn offline_companions_installed(&self) -> bool {
        self.offline_rpf9.cpu_lz4_pack_count > 0 || self.offline_rpf9.bvh_facts_pack_count > 0
    }

    #[must_use]
    pub fn can_bake_rpf9_offline(&self) -> bool {
        self.offline_rpf9.offline_bake_available
    }

    #[must_use]
    pub fn failed(&self) -> bool {
        self.corrupt_packs > 0 || self.verification_failed
    }

    #[must_use]
    pub fn needs_bake(&self) -> bool {
        self.staged_capture_files > 0
            && (!self.installed()
                || self.failed()
                || self.covered_capture_files < self.staged_capture_files)
    }

    #[must_use]
    pub fn summary(&self) -> &'static str {
        if self.failed() {
            "Geometry check failed"
        } else if self.needs_bake() {
            if self.installed() {
                "Geometry partial"
            } else {
                "Geometry pending"
            }
        } else if self.staged_capture_files > 0 {
            "Captures baked"
        } else if self.installed() {
            "Geometry installed"
        } else if self.learning_enabled {
            "Awaiting geometry"
        } else if self.pack_count > 0 {
            "Geometry not baked"
        } else {
            "No geometry captured"
        }
    }
}

/// Default location of optional Hyperion `.pgpc` geometry piece packs under `runtime_root`.
#[must_use]
pub fn default_pieces_dir(runtime_root: &Path) -> PathBuf {
    runtime_root.join("cache").join("hyperion").join("pieces")
}

/// Order scans by start and verification by receipt, independently of UI delivery.
pub(crate) fn next_scan_version() -> u64 {
    static VERSION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    VERSION.fetch_add(1, Ordering::Relaxed)
}

/// Scans `cache/hyperion/pieces/` cleanly via `PiecePackStore::open_optional` (`0 ms` when absent)
/// and inspects `<pieces_dir>/captures` to compute a real staged-corpus `PieceBakeEstimate`.
#[must_use]
pub fn scan_pieces_status(runtime_root: &Path, codec: PgtxCodec) -> HyperionPiecesStatus {
    scan_pieces_at(runtime_root, None, codec, next_scan_version())
}

/// Scans `cache/hyperion/pieces/` AND preserves `offline_rpf9` readiness against `game_dir`
/// (used on `GameExited` so closing the title does not clobber offline-bake readiness).
#[must_use]
pub fn scan_pieces_status_for_game(
    runtime_root: &Path,
    game_dir: Option<&Path>,
    codec: PgtxCodec,
) -> HyperionPiecesStatus {
    scan_pieces_at(runtime_root, game_dir, codec, next_scan_version())
}

fn scan_pieces_at(
    runtime_root: &Path,
    game_dir: Option<&Path>,
    codec: PgtxCodec,
    version: u64,
) -> HyperionPiecesStatus {
    let pieces_dir = default_pieces_dir(runtime_root);
    let captures_dir = pieces_dir.join("captures");
    let pcodec = PgpcCodec::from_pgtx_preference(codec);
    let store =
        PiecePackStore::open_optional(&pieces_dir).unwrap_or_else(|_| PiecePackStore::empty());
    let (staged, covered_capture_files) = store.capture_coverage(&captures_dir);
    let estimate = store.staged_estimate(pcodec, staged, covered_capture_files);
    let offline_rpf9 = scan_rpf9_offline_readiness(game_dir, &pieces_dir);
    HyperionPiecesStatus {
        version,
        learning_enabled: pieces_dir.join("learn.enabled").is_file(),
        verification_failed: pieces_dir
            .join(pegasus_hyperion::pieces::PIECES_VERIFICATION_FAILED)
            .try_exists()
            .unwrap_or(true),
        pieces_dir,
        pack_count: store.pack_count(),
        entry_count: store.total_entries(),
        existing_bytes: store.total_bytes(),
        corrupt_packs: store.corrupt_files().len(),
        staged_capture_files: staged.file_count,
        covered_capture_files,
        staged_capture_bytes: staged.total_bytes,
        estimate,
        offline_rpf9,
    }
}

/// Complete scanned status of optional PC texture packs and DirectStorage DLL availability.
#[derive(Debug, Clone)]
pub struct HyperionPackStatus {
    pub badge: PackBadge,
    pub packs_dir: PathBuf,
    pub dstorage_ready: bool,
    pub dstorage_dll_present: bool,
    pub dstorage_core_present: bool,
    pub dstorage_probed: bool,
    pub ds_gdeflate_ready: bool,
    pub ds_zstd_ready: bool,
    pub scope: BakeScope,
    pub total_archives: usize,
    pub ready_archives: usize,
    pub partial_or_pending_archives: usize,
    pub stale_archives: usize,
    pub corrupt_archives: usize,
    pub total_entries: u64,
    pub disk: DiskSpaceEstimate,
    pub pieces: HyperionPiecesStatus,
    pub manifest_updated_unix_secs: Option<u64>,
}

impl HyperionPackStatus {
    /// Updates disk space estimates cleanly when the user toggles codecs in the UI.
    pub fn reestimate_disk(&mut self, codec: PgtxCodec) {
        self.disk.update_for_codec(codec);
        let pcodec = PgpcCodec::from_pgtx_preference(codec);
        let captures_dir = self.pieces.pieces_dir.join("captures");
        self.pieces.estimate = PieceBakeEstimate::for_launcher_staged(
            pcodec,
            Some(&self.pieces.pieces_dir),
            Some(&captures_dir),
        );
    }

    /// Total estimated additional disk bytes needed for the chosen `mode`.
    #[must_use]
    pub fn effective_required_bytes(&self, mode: HyperionBakeMode) -> u64 {
        match mode {
            HyperionBakeMode::TexturesOnly => self.disk.estimated_required_bytes,
            HyperionBakeMode::TexturesAndPieces => self
                .disk
                .estimated_required_bytes
                .saturating_add(self.pieces.estimate.additional_bytes_needed),
        }
    }

    /// Returns `true` when available disk space covers `mode` (with 1 GiB safety margin).
    #[must_use]
    pub fn sufficient_space_for(&self, mode: HyperionBakeMode) -> bool {
        let needed = self.effective_required_bytes(mode);
        if needed == 0 {
            return true;
        }
        self.disk
            .available_disk_bytes
            .is_none_or(|avail| avail >= needed.saturating_add(DISK_HEADROOM_BYTES))
    }

    /// Returns `true` when DirectStorage `1.4.0` (both DLLs + Zstd/GDeflate support when probed) is ready.
    #[must_use]
    pub fn is_ds_1_4_ready(&self) -> bool {
        self.dstorage_ready
            && (!self.dstorage_probed || (self.ds_gdeflate_ready && self.ds_zstd_ready))
    }

    /// All discovered textures are prepared. Optional geometry has its own state.
    #[must_use]
    pub fn textures_ready(&self) -> bool {
        self.scope == BakeScope::All && self.badge == PackBadge::Ready
    }

    #[must_use]
    pub fn needs_native_preparation(&self) -> bool {
        !self.textures_ready() || self.pieces.needs_bake()
    }

    /// With no captures the user can still opt into recording without a texture rebake.
    #[must_use]
    pub fn can_offer_learning(&self) -> bool {
        self.textures_ready()
            && !self.pieces.learning_enabled
            && !self.pieces.failed()
            && !self.pieces.installed()
            && self.pieces.staged_capture_files == 0
    }

    #[must_use]
    pub fn is_full_native_ready(&self) -> bool {
        !self.needs_native_preparation() && self.pieces.staged_capture_files > 0
    }

    #[must_use]
    pub fn native_label(&self) -> &'static str {
        if !self.textures_ready() {
            "Full Native Prepare"
        } else if self.pieces.needs_bake() {
            if self.pieces.failed() {
                "Repair geometry"
            } else {
                "Bake geometry"
            }
        } else if self.is_full_native_ready() {
            "Textures + captures"
        } else {
            "Textures ready"
        }
    }

    /// Use disk coverage for a successful job. The CLI's generic completion
    /// event only describes textures and cannot establish geometry readiness.
    #[must_use]
    pub fn native_summary(&self) -> String {
        let label = match self.badge {
            PackBadge::Ready if self.textures_ready() => "Textures ready",
            PackBadge::Ready => "Selected textures ready",
            _ if !self.pieces.learning_enabled
                && !self.pieces.failed()
                && !self.pieces.installed()
                && !self.pieces.needs_bake() =>
            {
                return self.badge.summary().to_owned();
            }
            PackBadge::Absent => "Optional textures",
            PackBadge::Partial => "Textures incomplete",
            PackBadge::Stale => "Refresh textures",
            PackBadge::Corrupt => "Repair textures",
        };
        let learning = if self.pieces.learning_enabled {
            " · Learning on"
        } else {
            ""
        };
        format!(
            "{label} {}/{} · {}{learning}",
            self.ready_archives,
            self.total_archives,
            self.pieces.summary()
        )
    }
}

/// Selects the recommended automatic codec for Native Render Bake based on DirectStorage readiness:
/// - DirectStorage 1.4.0 GPU `Zstd` (`~55 GiB`, smallest footprint) when available or unprobed pair
/// - DirectStorage GPU `GDeflate` (`~62 GiB`) when DS pair is ready with GDeflate support
/// - Cross-vendor zero-DLL `Zlib` (`~62 GiB`) otherwise
#[must_use]
pub const fn default_native_bake_codec(status: &HyperionPackStatus) -> PgtxCodec {
    if status.dstorage_ready && (!status.dstorage_probed || status.ds_zstd_ready) {
        PgtxCodec::Zstd
    } else if status.dstorage_ready && (!status.dstorage_probed || status.ds_gdeflate_ready) {
        PgtxCodec::GDeflate
    } else {
        PgtxCodec::Zlib
    }
}

/// Default location of optional Hyperion `.pgtx` packs under `runtime_root`.
#[must_use]
pub fn default_packs_dir(runtime_root: &Path) -> PathBuf {
    runtime_root.join("cache").join("hyperion").join("packs")
}

fn has_pe_mz_magic(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 2];
    f.read_exact(&mut magic).is_ok() && magic == *b"MZ"
}

/// Checks whether BOTH `dstorage.dll` AND `dstoragecore.dll` exist in `bin\`, beside `pegasus.exe`,
/// or in `runtime_root`, and safely probes GPU `GDeflate` + `Zstd` codec instantiation when valid PE DLLs exist.
#[must_use]
pub fn detect_dstorage_status(runtime_root: &Path) -> DirectStorageStatus {
    let mut dirs: Vec<PathBuf> = Vec::with_capacity(3);
    if let Some(exe_dir) = pegasus_exe_path(runtime_root).parent() {
        dirs.push(exe_dir.to_path_buf());
    }
    let bin_dir = runtime_root.join("bin");
    if !dirs.contains(&bin_dir) {
        dirs.push(bin_dir);
    }
    let root_buf = runtime_root.to_path_buf();
    if !dirs.contains(&root_buf) {
        dirs.push(root_buf);
    }

    let mut status = DirectStorageStatus::default();
    let mut pair_dir: Option<PathBuf> = None;

    for dir in &dirs {
        let has_ds = dir.join("dstorage.dll").is_file();
        let has_core = dir.join("dstoragecore.dll").is_file();
        status.dstorage_dll |= has_ds;
        status.dstorage_core_dll |= has_core;
        if has_ds && has_core && pair_dir.is_none() {
            status.pair_present = true;
            pair_dir = Some(dir.clone());
        }
    }

    if let Some(dir) = pair_dir {
        let ds_path = dir.join("dstorage.dll");
        let core_path = dir.join("dstoragecore.dll");
        // Verify PE MZ magic before calling LoadLibrary so synthetic/truncated files never trigger OS dialogs.
        if has_pe_mz_magic(&ds_path)
            && has_pe_mz_magic(&core_path)
            && let Ok(module) = DsCodecModule::load_from_path(&ds_path)
        {
            status.probed = true;
            status.gpu_gdeflate = module.create_codec(PgtxCodec::GDeflate, 1).is_ok();
            status.gpu_zstd = module.create_codec(PgtxCodec::Zstd, 1).is_ok();
        }
    }

    status
}

/// Queries available free bytes on the volume containing `path` (or its nearest existing ancestor).
pub fn query_available_disk_bytes(path: &Path) -> Option<u64> {
    let mut probe = path;
    while !probe.exists() {
        probe = probe.parent()?;
    }
    let mut wide: Vec<u16> = probe.as_os_str().encode_wide().collect();
    wide.push(0);
    let mut free_avail = 0u64;
    let mut total_bytes = 0u64;
    let mut total_free = 0u64;
    // SAFETY: `wide` is NUL-terminated UTF-16 and output pointers are valid stack locals.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            PCWSTR(wide.as_ptr()),
            Some(&mut free_avail),
            Some(&mut total_bytes),
            Some(&mut total_free),
        )
    };
    ok.is_ok().then_some(free_avail)
}

/// Scans `packs_dir` (and optional `game_dir`) for the selected `(codec, scope)` to classify
/// optional PC texture pack state cleanly without mutating disk or reading full texture payloads.
#[must_use]
pub fn scan_pack_status(
    runtime_root: &Path,
    game_dir: Option<&Path>,
    packs_dir_override: Option<&Path>,
    codec: PgtxCodec,
    scope: BakeScope,
) -> HyperionPackStatus {
    let version = next_scan_version();
    let packs_dir = packs_dir_override
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| default_packs_dir(runtime_root));
    let ds = detect_dstorage_status(runtime_root);

    let discovered = game_dir
        .filter(|d| d.is_dir())
        .and_then(|d| discover_game_archives_filtered(d, scope, None).ok())
        .unwrap_or_default();
    let manifest = HyperionManifest::load_optional(&packs_dir).ok().flatten();

    let source_bytes: u64 = discovered.iter().map(|a| a.size_bytes).sum();
    let mut remaining_source_bytes = 0u64;
    let mut existing_pack_bytes = 0u64;
    let mut ready_archives = 0usize;
    let mut partial_or_pending_archives = 0usize;
    let mut corrupt_archives = 0usize;
    let mut stale_archives = 0usize;
    let mut total_entries = 0u64;

    if !discovered.is_empty() {
        for archive in &discovered {
            let manifest_entry = manifest
                .as_ref()
                .and_then(|m| m.find_archive(&archive.archive_name));
            let pack_name = manifest_entry
                .map(|e| e.pack_file.clone())
                .unwrap_or_else(|| archive.pack_filename());
            let pack_path = packs_dir.join(&pack_name);

            if !pack_path.is_file() {
                partial_or_pending_archives += 1;
                remaining_source_bytes = remaining_source_bytes.saturating_add(archive.size_bytes);
                continue;
            }

            match PgtxPack::open(&pack_path) {
                Ok(pack) => {
                    existing_pack_bytes =
                        existing_pack_bytes.saturating_add(pack.header().total_file_size);
                    total_entries =
                        total_entries.saturating_add(u64::from(pack.header().entry_count));

                    let manifest_size_mismatch =
                        manifest_entry.is_some_and(|e| e.source_size_bytes != archive.size_bytes);
                    let manifest_incomplete =
                        manifest_entry.is_some_and(|e| e.status != ArchiveBakeStatus::Complete);

                    if manifest_size_mismatch {
                        stale_archives += 1;
                        remaining_source_bytes =
                            remaining_source_bytes.saturating_add(archive.size_bytes);
                    } else if manifest_incomplete {
                        partial_or_pending_archives += 1;
                        remaining_source_bytes =
                            remaining_source_bytes.saturating_add(archive.size_bytes);
                    } else {
                        ready_archives += 1;
                    }
                }
                Err(_) => {
                    corrupt_archives += 1;
                    remaining_source_bytes =
                        remaining_source_bytes.saturating_add(archive.size_bytes);
                }
            }
        }
    } else if let Some(ref m) = manifest {
        for entry in &m.archives {
            if !scope.matches_archive(&entry.archive_name) {
                continue;
            }
            let pack_path = packs_dir.join(&entry.pack_file);
            if !pack_path.is_file() {
                partial_or_pending_archives += 1;
                remaining_source_bytes =
                    remaining_source_bytes.saturating_add(entry.source_size_bytes);
                continue;
            }
            match PgtxPack::open(&pack_path) {
                Ok(pack) => {
                    existing_pack_bytes =
                        existing_pack_bytes.saturating_add(pack.header().total_file_size);
                    total_entries =
                        total_entries.saturating_add(u64::from(pack.header().entry_count));
                    if entry.status == ArchiveBakeStatus::Complete {
                        ready_archives += 1;
                    } else {
                        partial_or_pending_archives += 1;
                        remaining_source_bytes =
                            remaining_source_bytes.saturating_add(entry.source_size_bytes);
                    }
                }
                Err(_) => {
                    corrupt_archives += 1;
                    remaining_source_bytes =
                        remaining_source_bytes.saturating_add(entry.source_size_bytes);
                }
            }
        }
    }

    let total_archives = if !discovered.is_empty() {
        discovered.len()
    } else {
        manifest.as_ref().map_or(0, |m| {
            m.archives
                .iter()
                .filter(|e| scope.matches_archive(&e.archive_name))
                .count()
        })
    };

    let badge = if corrupt_archives > 0 {
        PackBadge::Corrupt
    } else if total_archives == 0 || (ready_archives == 0 && stale_archives == 0) {
        PackBadge::Absent
    } else if stale_archives > 0 {
        PackBadge::Stale
    } else if ready_archives == total_archives && partial_or_pending_archives == 0 {
        PackBadge::Ready
    } else {
        PackBadge::Partial
    };

    let available_disk_bytes = query_available_disk_bytes(&packs_dir);
    let mut disk = DiskSpaceEstimate {
        source_bytes,
        remaining_source_bytes,
        estimated_required_bytes: 0,
        existing_pack_bytes,
        available_disk_bytes,
        sufficient_space: true,
    };
    disk.update_for_codec(codec);

    let pieces = scan_pieces_at(runtime_root, game_dir, codec, version);

    HyperionPackStatus {
        badge,
        packs_dir,
        dstorage_ready: ds.pair_present,
        dstorage_dll_present: ds.dstorage_dll,
        dstorage_core_present: ds.dstorage_core_dll,
        dstorage_probed: ds.probed,
        ds_gdeflate_ready: ds.gpu_gdeflate,
        ds_zstd_ready: ds.gpu_zstd,
        scope,
        total_archives,
        ready_archives,
        partial_or_pending_archives,
        stale_archives,
        corrupt_archives,
        total_entries,
        disk,
        pieces,
        manifest_updated_unix_secs: manifest.map(|m| m.updated_unix_secs),
    }
}

/// Structured event category emitted on stdout by `pegasus.exe bake-packs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BakeEventKind {
    Progress,
    Paused,
    Complete,
    Checked,
    PiecesVerified,
    PiecesBaked,
    PiecesSkipped,
    Cancelled,
    Cleaned,
    Error,
}

/// One parsed NDJSON progress frame from `pegasus.exe bake-packs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BakeProgressFrame {
    pub event: BakeEventKind,
    pub verification_version: u64,
    pub phase: String,
    pub archives_done: u64,
    pub archives_total: u64,
    pub textures_done: u64,
    pub textures_total: u64,
    pub bytes_written: u64,
    pub skipped: u64,
    pub skipped_unsupported: u64,
    pub paused: bool,
    pub dstorage_gpu: bool,
    pub codec: Option<PgtxCodec>,
    pub scope: Option<BakeScope>,
    pub current_archive: String,
    pub message: String,
    /// Present only on `Checked` frames.
    pub check_ready: Option<bool>,
    /// Present only on `Checked` frames.
    pub missing_or_stale: Option<u64>,
    /// Present only on `Checked` frames.
    pub corrupt: Option<u64>,
    /// Present on `PiecesVerified` frames (or merged into `Checked` after `--check --include-pieces`).
    pub pieces_healthy: Option<bool>,
    /// Total `.pgpc` packs inspected during pieces verification.
    pub pieces_packs: Option<u64>,
    /// Corrupt `.pgpc` packs found during pieces verification.
    pub pieces_corrupt: Option<u64>,
    /// Verified `.pgpc` entries found during pieces verification.
    pub pieces_entries: Option<u64>,
}

fn format_thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn archive_basename(name: &str) -> &str {
    name.rsplit(['/', '\\']).next().unwrap_or(name)
}

impl BakeProgressFrame {
    /// Progress fraction in `[0.0, 1.0]`, or `None` when total archive count is unknown yet.
    #[must_use]
    pub fn fraction(&self) -> Option<f32> {
        if self.event == BakeEventKind::Complete {
            return Some(1.0);
        }
        (self.archives_total > 0)
            .then(|| (self.archives_done as f32 / self.archives_total as f32).clamp(0.0, 1.0))
    }

    /// Returns `true` when this frame marks the end of the child bake process.
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        matches!(
            self.event,
            BakeEventKind::Complete
                | BakeEventKind::Checked
                | BakeEventKind::PiecesVerified
                | BakeEventKind::Cancelled
                | BakeEventKind::Cleaned
                | BakeEventKind::Error
        )
    }

    /// Merges a `PiecesVerified` verification outcome into a texture `Checked` frame so that
    /// corrupt `.pgpc` geometry packs ALWAYS fail overall verification cleanly.
    pub fn merge_pieces_verify(&mut self, pieces: &BakeProgressFrame) {
        self.verification_version = pieces.verification_version;
        self.pieces_healthy = pieces.pieces_healthy;
        self.pieces_packs = pieces.pieces_packs;
        self.pieces_corrupt = pieces.pieces_corrupt;
        self.pieces_entries = pieces.pieces_entries;
        let pieces_bad =
            pieces.pieces_healthy == Some(false) || pieces.pieces_corrupt.unwrap_or(0) > 0;
        if pieces_bad {
            self.check_ready = Some(false);
        }
    }

    /// Concise user-facing progress status line for the Launcher UI.
    #[must_use]
    pub fn status_line(&self) -> String {
        match self.event {
            BakeEventKind::Complete => format!(
                "Texture bake complete · {} packs · {} mips · {} ({} skipped)",
                self.archives_done,
                format_thousands(self.textures_done),
                DiskSpaceEstimate::format_bytes(self.bytes_written),
                self.skipped,
            ),
            BakeEventKind::Checked => {
                let pieces_corrupt = self.pieces_corrupt.unwrap_or(0);
                let pieces_bad = self.pieces_healthy == Some(false) || pieces_corrupt > 0;
                if self.check_ready == Some(true) && !pieces_bad {
                    if let Some(pp) = self
                        .pieces_packs
                        .filter(|&n| n > 0 && self.pieces_entries.unwrap_or(0) > 0)
                    {
                        format!(
                            "Verified · {}/{} texture packs + {pp} geometry pack(s) ready ({} mips)",
                            self.archives_done,
                            self.archives_total,
                            format_thousands(self.textures_done),
                        )
                    } else {
                        format!(
                            "Verified · {}/{} packs ready ({} mips)",
                            self.archives_done,
                            self.archives_total,
                            format_thousands(self.textures_done),
                        )
                    }
                } else if pieces_bad && pieces_corrupt == 0 {
                    format!(
                        "{} / {} texture packs · Geometry verification incomplete",
                        self.archives_done, self.archives_total
                    )
                } else if pieces_bad {
                    format!(
                        "Rebuild needed · {}/{} texture packs · {} corrupt geometry (.pgpc) pack(s)",
                        self.archives_done,
                        self.archives_total,
                        pieces_corrupt.max(1),
                    )
                } else if self.corrupt.unwrap_or(0) > 0 {
                    format!(
                        "Rebuild needed · {}/{} ready · {} corrupt",
                        self.archives_done,
                        self.archives_total,
                        self.corrupt.unwrap_or(0),
                    )
                } else {
                    format!(
                        "Incomplete · {}/{} packs ready",
                        self.archives_done, self.archives_total
                    )
                }
            }
            BakeEventKind::PiecesVerified => {
                let corrupt = self.pieces_corrupt.unwrap_or(0);
                if self.pieces_healthy == Some(false) && corrupt == 0 {
                    "Geometry verification incomplete · Check codec availability".to_owned()
                } else if self.pieces_healthy == Some(true) && self.pieces_entries.unwrap_or(0) == 0
                {
                    "Geometry not baked".to_owned()
                } else if self.pieces_healthy == Some(true) && corrupt == 0 {
                    format!(
                        "Verified · {} geometry (.pgpc) pack(s) ready ({} pieces)",
                        self.pieces_packs.unwrap_or(0),
                        format_thousands(self.pieces_entries.unwrap_or(0)),
                    )
                } else {
                    format!(
                        "Rebuild needed · {} corrupt geometry (.pgpc) pack(s)",
                        corrupt.max(1),
                    )
                }
            }
            BakeEventKind::PiecesBaked if self.pieces_entries.unwrap_or(0) == 0 => {
                "Geometry not baked".to_owned()
            }
            BakeEventKind::PiecesBaked => format!(
                "Baked geometry pack · {} pieces · {}",
                format_thousands(self.pieces_entries.unwrap_or(0)),
                DiskSpaceEstimate::format_bytes(self.bytes_written),
            ),
            BakeEventKind::PiecesSkipped => "Geometry not baked · No captures staged".to_owned(),
            BakeEventKind::Cancelled => {
                "Cancelled · Finished packs saved, resume anytime".to_owned()
            }
            BakeEventKind::Cleaned => format!(
                "Cleared · {} file(s) removed ({} freed)",
                self.archives_done,
                DiskSpaceEstimate::format_bytes(self.bytes_written),
            ),
            BakeEventKind::Error if self.phase == "bake_pieces" => {
                format!("Geometry bake error · {}", self.message)
            }
            BakeEventKind::Error => format!("Texture pack error · {}", self.message),
            BakeEventKind::Paused => format!(
                "Paused · {}/{} packs · {}",
                self.archives_done,
                self.archives_total,
                DiskSpaceEstimate::format_bytes(self.bytes_written),
            ),
            BakeEventKind::Progress => {
                if self.archives_total == 0 {
                    "Scanning game texture archives…".to_owned()
                } else if self.current_archive.is_empty() {
                    format!(
                        "Building packs · {}/{} · {} mips · {}",
                        self.archives_done,
                        self.archives_total,
                        format_thousands(self.textures_done),
                        DiskSpaceEstimate::format_bytes(self.bytes_written)
                    )
                } else {
                    format!(
                        "Building {} · {}/{} · {} mips · {}",
                        archive_basename(&self.current_archive),
                        self.archives_done,
                        self.archives_total,
                        format_thousands(self.textures_done),
                        DiskSpaceEstimate::format_bytes(self.bytes_written)
                    )
                }
            }
        }
    }
}

/// Parses one NDJSON line printed by `pegasus.exe bake-packs` using the Launcher's zero-dep JSON parser.
#[must_use]
pub fn parse_progress_line(line: &str) -> Option<BakeProgressFrame> {
    let trimmed = line.trim();
    if !trimmed.starts_with('{') {
        return None;
    }
    let val = json::parse(trimmed).ok()?;
    let ev_name = val.get("event")?.as_str()?;
    match ev_name {
        "pieces_verified" => {
            let healthy = val.get("healthy").and_then(json::JsonValue::as_bool)?;
            let packs_total = val
                .get("packs_total")
                .and_then(json::JsonValue::as_u64)
                .unwrap_or(0);
            let corrupt_packs = val
                .get("corrupt_packs")
                .and_then(json::JsonValue::as_u64)
                .unwrap_or(0);
            let verified_entries = val
                .get("verified_entries")
                .and_then(json::JsonValue::as_u64)
                .unwrap_or(0);
            let total_entries = val
                .get("total_entries")
                .and_then(json::JsonValue::as_u64)
                .unwrap_or(verified_entries);
            let healthy = healthy && total_entries == verified_entries && corrupt_packs == 0;
            let total_bytes = val
                .get("total_bytes")
                .and_then(json::JsonValue::as_u64)
                .unwrap_or(0);
            let message = val
                .get("message")
                .and_then(json::JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            return Some(BakeProgressFrame {
                event: BakeEventKind::PiecesVerified,
                verification_version: next_scan_version(),
                phase: val
                    .get("phase")
                    .and_then(json::JsonValue::as_str)
                    .unwrap_or("verify")
                    .to_owned(),
                archives_done: val
                    .get("valid_packs")
                    .and_then(json::JsonValue::as_u64)
                    .unwrap_or_else(|| packs_total.saturating_sub(corrupt_packs)),
                archives_total: packs_total,
                textures_done: verified_entries,
                textures_total: total_entries,
                bytes_written: total_bytes,
                skipped: 0,
                skipped_unsupported: 0,
                paused: false,
                dstorage_gpu: false,
                codec: None,
                scope: None,
                current_archive: String::new(),
                message,
                check_ready: Some(healthy && corrupt_packs == 0),
                missing_or_stale: None,
                corrupt: Some(corrupt_packs),
                pieces_healthy: Some(healthy),
                pieces_packs: Some(packs_total),
                pieces_corrupt: Some(corrupt_packs),
                pieces_entries: Some(verified_entries),
            });
        }
        "pieces_baked" | "pieces_complete" => {
            let entries = val
                .get("entries")
                .and_then(json::JsonValue::as_u64)
                .unwrap_or(0);
            let file_bytes = val
                .get("file_bytes")
                .and_then(json::JsonValue::as_u64)
                .unwrap_or(0);
            return Some(BakeProgressFrame {
                event: BakeEventKind::PiecesBaked,
                verification_version: 0,
                phase: val
                    .get("phase")
                    .and_then(json::JsonValue::as_str)
                    .unwrap_or("bake")
                    .to_owned(),
                archives_done: 0,
                archives_total: 0,
                textures_done: 0,
                textures_total: 0,
                bytes_written: file_bytes,
                skipped: 0,
                skipped_unsupported: 0,
                paused: false,
                dstorage_gpu: false,
                codec: None,
                scope: None,
                current_archive: String::new(),
                message: val
                    .get("message")
                    .and_then(json::JsonValue::as_str)
                    .unwrap_or("ok")
                    .to_owned(),
                check_ready: None,
                missing_or_stale: None,
                corrupt: None,
                pieces_healthy: Some(true),
                pieces_packs: Some(1),
                pieces_corrupt: Some(0),
                pieces_entries: Some(entries),
            });
        }
        "pieces_skipped" => {
            return Some(BakeProgressFrame {
                event: BakeEventKind::PiecesSkipped,
                verification_version: 0,
                phase: val
                    .get("phase")
                    .and_then(json::JsonValue::as_str)
                    .unwrap_or("bake")
                    .to_owned(),
                archives_done: 0,
                archives_total: 0,
                textures_done: 0,
                textures_total: 0,
                bytes_written: 0,
                skipped: 0,
                skipped_unsupported: 0,
                paused: false,
                dstorage_gpu: false,
                codec: None,
                scope: None,
                current_archive: String::new(),
                message: val
                    .get("message")
                    .and_then(json::JsonValue::as_str)
                    .unwrap_or("no_staged_captures")
                    .to_owned(),
                check_ready: None,
                missing_or_stale: None,
                corrupt: None,
                pieces_healthy: Some(true),
                pieces_packs: Some(0),
                pieces_corrupt: Some(0),
                pieces_entries: Some(0),
            });
        }
        "error" => {
            let message = val
                .get("message")
                .and_then(json::JsonValue::as_str)?
                .to_owned();
            return Some(BakeProgressFrame {
                event: BakeEventKind::Error,
                verification_version: 0,
                phase: val
                    .get("phase")
                    .and_then(json::JsonValue::as_str)
                    .unwrap_or("error")
                    .to_owned(),
                archives_done: val
                    .get("archives_done")
                    .and_then(json::JsonValue::as_u64)
                    .unwrap_or(0),
                archives_total: val
                    .get("archives_total")
                    .and_then(json::JsonValue::as_u64)
                    .unwrap_or(0),
                textures_done: val
                    .get("textures_done")
                    .and_then(json::JsonValue::as_u64)
                    .unwrap_or(0),
                textures_total: val
                    .get("textures_total")
                    .and_then(json::JsonValue::as_u64)
                    .unwrap_or(0),
                bytes_written: val
                    .get("bytes_written")
                    .and_then(json::JsonValue::as_u64)
                    .unwrap_or(0),
                skipped: val
                    .get("skipped")
                    .and_then(json::JsonValue::as_u64)
                    .unwrap_or(0),
                skipped_unsupported: val
                    .get("skipped_unsupported")
                    .and_then(json::JsonValue::as_u64)
                    .unwrap_or(0),
                paused: val
                    .get("paused")
                    .and_then(json::JsonValue::as_bool)
                    .unwrap_or(false),
                dstorage_gpu: val
                    .get("dstorage_gpu")
                    .and_then(json::JsonValue::as_bool)
                    .unwrap_or(false),
                codec: val
                    .get("codec")
                    .and_then(json::JsonValue::as_str)
                    .and_then(PgtxCodec::parse_name),
                scope: val
                    .get("scope")
                    .and_then(json::JsonValue::as_str)
                    .and_then(BakeScope::parse_name),
                current_archive: val
                    .get("current_archive")
                    .and_then(json::JsonValue::as_str)
                    .unwrap_or("")
                    .to_owned(),
                message,
                check_ready: None,
                missing_or_stale: None,
                corrupt: None,
                pieces_healthy: None,
                pieces_packs: None,
                pieces_corrupt: None,
                pieces_entries: None,
            });
        }
        _ => {}
    }
    let event = match ev_name {
        "progress" => BakeEventKind::Progress,
        "paused" => BakeEventKind::Paused,
        "complete" => BakeEventKind::Complete,
        "checked" => BakeEventKind::Checked,
        "cancelled" => BakeEventKind::Cancelled,
        "cleaned" => BakeEventKind::Cleaned,
        _ => return None,
    };
    Some(BakeProgressFrame {
        event,
        verification_version: 0,
        phase: val.get("phase")?.as_str()?.to_owned(),
        archives_done: val.get("archives_done")?.as_u64()?,
        archives_total: val.get("archives_total")?.as_u64()?,
        textures_done: val.get("textures_done")?.as_u64()?,
        textures_total: val.get("textures_total")?.as_u64()?,
        bytes_written: val.get("bytes_written")?.as_u64()?,
        skipped: val.get("skipped")?.as_u64()?,
        skipped_unsupported: val
            .get("skipped_unsupported")
            .and_then(json::JsonValue::as_u64)
            .unwrap_or(0),
        paused: val.get("paused")?.as_bool()?,
        dstorage_gpu: val
            .get("dstorage_gpu")
            .and_then(json::JsonValue::as_bool)
            .unwrap_or(false),
        codec: val
            .get("codec")
            .and_then(json::JsonValue::as_str)
            .and_then(PgtxCodec::parse_name),
        scope: val
            .get("scope")
            .and_then(json::JsonValue::as_str)
            .and_then(BakeScope::parse_name),
        current_archive: val.get("current_archive")?.as_str()?.to_owned(),
        message: val.get("message")?.as_str()?.to_owned(),
        check_ready: val.get("ready").and_then(json::JsonValue::as_bool),
        missing_or_stale: val
            .get("missing_or_stale")
            .and_then(json::JsonValue::as_u64),
        corrupt: val.get("corrupt").and_then(json::JsonValue::as_u64),
        pieces_healthy: None,
        pieces_packs: None,
        pieces_corrupt: None,
        pieces_entries: None,
    })
}

/// Cooperative stdin control commands understood by `pegasus.exe bake-packs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BakeControl {
    Pause,
    Resume,
    Cancel,
}

impl BakeControl {
    #[must_use]
    pub const fn wire_command(self) -> &'static [u8] {
        match self {
            Self::Pause => b"pause\n",
            Self::Resume => b"resume\n",
            Self::Cancel => b"cancel\n",
        }
    }
}

/// Live handle to a background `pegasus.exe bake-packs` child process driven by the Launcher UI.
pub struct BakeSessionHandle {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<BakeProgressFrame>,
    running: Arc<AtomicBool>,
}

fn configure_bake_command(runtime_root: &Path, exe: &Path) -> Command {
    let mut cmd = Command::new(exe);
    cmd.current_dir(runtime_root)
        .env("PEGASUS_CACHE_DIR", runtime_root.join("cache"))
        .env("PEGASUS_DATA_DIR", runtime_root.join("data"))
        .creation_flags(CREATE_NO_WINDOW);
    cmd
}

/// Use the same marker writer and safety checks as the standalone CLI.
pub fn set_learning(runtime_root: &Path, enabled: bool) -> Result<()> {
    let dir = default_pieces_dir(runtime_root);
    let output = configure_bake_command(runtime_root, &pegasus_exe_path(runtime_root))
        .args([
            "hyperion",
            "learning",
            if enabled { "on" } else { "off" },
            "--pieces-dir",
        ])
        .arg(&dir)
        .output()
        .context("Could not start the geometry learning command")?;
    if !output.status.success() || dir.join("learn.enabled").try_exists()? != enabled {
        bail!(
            "Could not change geometry learning. Check the runtime version and cache permissions."
        );
    }
    Ok(())
}

impl BakeSessionHandle {
    /// Spawns `pegasus.exe bake-packs` in a hidden window with piped stdin control and NDJSON stdout stream.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        runtime_root: &Path,
        game_dir: &Path,
        out_dir: &Path,
        codec: PgtxCodec,
        scope: BakeScope,
        level: CompressionLevel,
        resume: bool,
    ) -> Result<Self> {
        Self::spawn_with_pieces(
            runtime_root,
            game_dir,
            out_dir,
            codec,
            scope,
            level,
            resume,
            false,
            None,
        )
    }

    /// Spawns `pegasus.exe bake-packs` with optional `--include-pieces` DirectStorage geometry support.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_with_pieces(
        runtime_root: &Path,
        game_dir: &Path,
        out_dir: &Path,
        codec: PgtxCodec,
        scope: BakeScope,
        level: CompressionLevel,
        resume: bool,
        include_pieces: bool,
        pieces_dir: Option<&Path>,
    ) -> Result<Self> {
        let exe = pegasus_exe_path(runtime_root);
        if !exe.is_file() {
            bail!("pegasus.exe not found at {}", exe.display());
        }
        let mut cmd = configure_bake_command(runtime_root, &exe);
        cmd.env("PEGASUS_GAME_DIR", game_dir)
            .arg("bake-packs")
            .arg("--game-dir")
            .arg(game_dir)
            .arg("--out-dir")
            .arg(out_dir)
            .arg("--codec")
            .arg(codec.as_str())
            .arg("--scope")
            .arg(scope.as_str())
            .arg("--level")
            .arg(level.as_str());
        if resume {
            cmd.arg("--resume");
        }
        if include_pieces {
            cmd.arg("--include-pieces");
            if let Some(pdir) = pieces_dir {
                cmd.arg("--pieces-dir").arg(pdir);
            }
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        Self::from_command(cmd, &exe)
    }

    /// Spawns opt-in 100% offline RPF9 geometry/CPU-LZ4/BVH-facts baking via
    /// `pegasus.exe hyperion bake-pieces --game-dir <dir> --rpf-offline`.
    pub fn spawn_rpf9_offline_bake(
        runtime_root: &Path,
        game_dir: &Path,
        pieces_dir: Option<&Path>,
        codec: PgpcCodec,
        level: CompressionLevel,
    ) -> Result<Self> {
        let exe = pegasus_exe_path(runtime_root);
        if !exe.is_file() {
            bail!("pegasus.exe not found at {}", exe.display());
        }
        let mut cmd = configure_bake_command(runtime_root, &exe);
        cmd.env("PEGASUS_GAME_DIR", game_dir)
            .args(["hyperion", "bake-pieces", "--rpf-offline", "--game-dir"])
            .arg(game_dir)
            .arg("--codec")
            .arg(codec.as_str())
            .arg("--level")
            .arg(level.as_str());
        if let Some(pdir) = pieces_dir {
            cmd.arg("--pieces-dir").arg(pdir);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        Self::from_command(cmd, &exe)
    }

    /// Spawns `pegasus.exe bake-packs --check` in a hidden window emitting NDJSON verification status.
    pub fn spawn_verify(
        runtime_root: &Path,
        game_dir: &Path,
        out_dir: &Path,
        scope: BakeScope,
    ) -> Result<Self> {
        Self::spawn_verify_with_pieces(runtime_root, game_dir, out_dir, scope, false, None)
    }

    /// Spawns `pegasus.exe bake-packs --check` optionally verifying `.pgpc` geometry packs too.
    pub fn spawn_verify_with_pieces(
        runtime_root: &Path,
        game_dir: &Path,
        out_dir: &Path,
        scope: BakeScope,
        include_pieces: bool,
        pieces_dir: Option<&Path>,
    ) -> Result<Self> {
        let exe = pegasus_exe_path(runtime_root);
        if !exe.is_file() {
            bail!("pegasus.exe not found at {}", exe.display());
        }
        let mut cmd = configure_bake_command(runtime_root, &exe);
        cmd.env("PEGASUS_GAME_DIR", game_dir)
            .arg("bake-packs")
            .arg("--game-dir")
            .arg(game_dir)
            .arg("--out-dir")
            .arg(out_dir)
            .arg("--scope")
            .arg(scope.as_str())
            .arg("--check");
        if include_pieces {
            cmd.arg("--include-pieces");
            if let Some(pdir) = pieces_dir {
                cmd.arg("--pieces-dir").arg(pdir);
            }
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        Self::from_command(cmd, &exe)
    }

    fn from_command(mut cmd: Command, exe: &Path) -> Result<Self> {
        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to launch {}", exe.display()))?;
        let stdin = child.stdin.take();
        let stdout = child
            .stdout
            .take()
            .context("bake-packs child stdout was not piped")?;

        let (tx, rx) = mpsc::channel();
        let running = Arc::new(AtomicBool::new(true));
        let running_clone = Arc::clone(&running);

        std::thread::Builder::new()
            .name("launcher-hyperion-reader".into())
            .spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines().map_while(std::result::Result::ok) {
                    if let Some(frame) = parse_progress_line(&line)
                        && tx.send(frame).is_err()
                    {
                        break;
                    }
                }
                running_clone.store(false, Ordering::Release);
            })
            .context("failed to spawn bake progress reader thread")?;

        Ok(Self {
            child,
            stdin,
            rx,
            running,
        })
    }

    /// Sends a cooperative `pause`, `resume`, or `cancel` command to the running baker.
    pub fn send_control(&mut self, control: BakeControl) -> Result<()> {
        let Some(stdin) = self.stdin.as_mut() else {
            bail!("baker control channel closed");
        };
        stdin.write_all(control.wire_command())?;
        stdin.flush()?;
        if control == BakeControl::Cancel {
            self.stdin = None;
        }
        Ok(())
    }

    /// Drains all currently queued progress frames without blocking the UI thread.
    #[must_use]
    pub fn drain_progress(&self) -> Vec<BakeProgressFrame> {
        let mut frames = Vec::new();
        while let Ok(frame) = self.rx.try_recv() {
            frames.push(frame);
        }
        frames
    }

    /// Returns `true` while the stdout progress stream is still open.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    /// Waits for child exit and returns its numeric exit code if available.
    pub fn wait(&mut self) -> Result<Option<i32>> {
        self.stdin = None;
        let status = self.child.wait()?;
        self.running.store(false, Ordering::Release);
        Ok(status.code())
    }
}

impl Drop for BakeSessionHandle {
    fn drop(&mut self) {
        let _ = self.send_control(BakeControl::Cancel);
        let _ = self.child.try_wait();
    }
}

/// Safely removes only `.pgtx` files, temporary `.pgtx.tmp.*` artifacts, and `hyperion-packs.json`
/// inside `out_dir`, refusing symlinks/junctions, subdirectories, or foreign files.
fn clean_packs_dir_safe(out_dir: &Path) -> Result<(usize, u64)> {
    if !out_dir.exists() {
        return Ok((0, 0));
    }
    let meta = fs::symlink_metadata(out_dir)?;
    if !meta.is_dir() || path_is_unsafe_reparse(out_dir, &meta) {
        bail!(
            "Refusing to clear {}: path is not a regular directory",
            out_dir.display()
        );
    }

    let mut targets: Vec<(PathBuf, u64)> = Vec::new();
    let mut saw_hyperion_artifact = false;

    for entry_res in fs::read_dir(out_dir)? {
        let entry = entry_res?;
        let path = entry.path();
        let entry_meta = fs::symlink_metadata(&path)?;
        if entry_meta.is_dir() || path_is_unsafe_reparse(&path, &entry_meta) {
            bail!(
                "Refusing to clear {}: contains unexpected directory or link '{}'",
                out_dir.display(),
                path.display()
            );
        }
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let is_pgtx = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("pgtx"));
        let is_manifest = name_str.eq_ignore_ascii_case(MANIFEST_FILENAME);
        let is_temp_pgtx = name_str.starts_with('.')
            && (name_str.contains(".pgtx.tmp.") || name_str.contains(".pgtx.payload.tmp."));

        if is_pgtx || is_manifest || is_temp_pgtx {
            if is_pgtx || is_manifest {
                saw_hyperion_artifact = true;
            }
            targets.push((path, entry_meta.len()));
        } else {
            bail!(
                "Refusing to clear {}: contains non-Hyperion file '{}'",
                out_dir.display(),
                name_str
            );
        }
    }

    if targets.is_empty() {
        return Ok((0, 0));
    }

    let dir_name_looks_like_packs = out_dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| {
            let l = n.to_ascii_lowercase();
            l.contains("pack") || l.contains("hyperion")
        });
    if !saw_hyperion_artifact && !dir_name_looks_like_packs {
        bail!(
            "Refusing to clear {}: directory does not appear to be a Hyperion packs directory",
            out_dir.display()
        );
    }

    let mut removed_files = 0usize;
    let mut freed_bytes = 0u64;
    for (path, len) in targets {
        fs::remove_file(&path)?;
        removed_files += 1;
        freed_bytes = freed_bytes.saturating_add(len);
    }
    Ok((removed_files, freed_bytes))
}

/// Safely removes only `.pgpc` pack files and `.pgpc.tmp.*` temp files inside `pieces_dir`,
/// refusing symlinks/junctions, foreign files, or unexpected subdirectories (preserving regular `captures/`).
fn clean_pieces_dir_safe(pieces_dir: &Path) -> Result<(usize, u64)> {
    if !pieces_dir.try_exists()? {
        return Ok((0, 0));
    }
    for dir in std::path::absolute(pieces_dir)?.ancestors() {
        let meta = fs::symlink_metadata(dir)?;
        if !meta.is_dir() || path_is_unsafe_reparse(dir, &meta) {
            bail!("Refusing to clear unsafe geometry path {}", dir.display());
        }
    }
    let mut targets: Vec<(PathBuf, u64)> = Vec::new();
    let mut saw_pgpc = false;
    let mut failure_marker = None;
    for entry_res in fs::read_dir(pieces_dir)? {
        let entry = entry_res?;
        let path = entry.path();
        let entry_meta = fs::symlink_metadata(&path)?;
        if path_is_unsafe_reparse(&path, &entry_meta) {
            bail!(
                "Refusing to clear {}: contains unexpected link '{}'",
                pieces_dir.display(),
                path.display()
            );
        }
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if entry_meta.is_dir() {
            if name_str.eq_ignore_ascii_case("captures") {
                continue;
            }
            bail!(
                "Refusing to clear {}: contains unexpected directory '{}'",
                pieces_dir.display(),
                path.display()
            );
        }
        let is_piece_artifact = path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
            e.eq_ignore_ascii_case("pgpc")
                || e.eq_ignore_ascii_case("pglz")
                || e.eq_ignore_ascii_case("pgbf")
        });
        let is_tmp = name_str.starts_with('.')
            && (name_str.contains(".pgpc.tmp.")
                || name_str.contains(".pglz.tmp.")
                || name_str.contains(".pgbf.tmp."));
        if matches!(
            name_str.as_ref(),
            "learn.enabled" | pegasus_hyperion::pieces::PIECES_VERIFICATION_FAILED
        ) && entry_meta.is_file()
            && entry_meta.len() == 0
        {
            if name_str == pegasus_hyperion::pieces::PIECES_VERIFICATION_FAILED {
                failure_marker = Some(path);
            }
            continue;
        }
        if is_piece_artifact || is_tmp {
            if is_piece_artifact {
                saw_pgpc = true;
            }
            targets.push((path, entry_meta.len()));
        } else {
            bail!(
                "Refusing to clear {}: contains non-Hyperion file '{}'",
                pieces_dir.display(),
                name_str
            );
        }
    }
    if targets.is_empty() && failure_marker.is_none() {
        return Ok((0, 0));
    }
    let dir_name_ok = pieces_dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| {
            let l = n.to_ascii_lowercase();
            l.contains("piece") || l.contains("hyperion")
        });
    if !saw_pgpc && !dir_name_ok {
        bail!(
            "Refusing to clear {}: directory does not appear to be a Hyperion pieces directory",
            pieces_dir.display()
        );
    }
    let mut removed = 0usize;
    let mut freed = 0u64;
    for (path, len) in targets {
        fs::remove_file(&path)?;
        removed += 1;
        freed = freed.saturating_add(len);
    }
    // Only discard the old verdict after every pack was removed successfully.
    if let Some(marker) = failure_marker {
        fs::remove_file(marker)?;
    }
    Ok((removed, freed))
}

/// Clears baked `.pgtx` texture packs, `hyperion-packs.json`, and optional `.pgpc` geometry packs.
pub fn clear_packs(runtime_root: &Path, out_dir: &Path) -> Result<(usize, u64)> {
    let pieces_dir = default_pieces_dir(runtime_root);
    clear_packs_with_pieces(runtime_root, out_dir, &pieces_dir)
}

/// Clears baked `.pgtx` texture packs inside `out_dir` AND optional `.pgpc` geometry packs inside `pieces_dir`.
///
/// Invokes `pegasus.exe bake-packs --out-dir <dir> --clean --include-pieces --pieces-dir <pieces_dir>`
/// whenever a runnable `pegasus.exe` binary is present, falling back to safe local cleaners otherwise.
pub fn clear_packs_with_pieces(
    runtime_root: &Path,
    out_dir: &Path,
    pieces_dir: &Path,
) -> Result<(usize, u64)> {
    let exe = pegasus_exe_path(runtime_root);
    if exe.is_file() && has_pe_mz_magic(&exe) {
        let output = configure_bake_command(runtime_root, &exe)
            .arg("bake-packs")
            .arg("--out-dir")
            .arg(out_dir)
            .arg("--clean")
            .arg("--include-pieces")
            .arg("--pieces-dir")
            .arg(pieces_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .with_context(|| format!("failed to run {} bake-packs --clean", exe.display()))?;

        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines().rev() {
            if let Some(frame) = parse_progress_line(line) {
                match frame.event {
                    BakeEventKind::Cleaned => {
                        return Ok((frame.archives_done as usize, frame.bytes_written));
                    }
                    BakeEventKind::Error => {
                        bail!("{}", frame.message);
                    }
                    _ => {}
                }
            }
        }
        if output.status.success() {
            return Ok((0, 0));
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "pegasus bake-packs --clean failed (exit {:?}): {}",
            output.status.code(),
            stderr.trim()
        );
    }

    let (tex_files, tex_bytes) = clean_packs_dir_safe(out_dir)?;
    let (piece_files, piece_bytes) = clean_pieces_dir_safe(pieces_dir)?;
    Ok((
        tex_files.saturating_add(piece_files),
        tex_bytes.saturating_add(piece_bytes),
    ))
}

#[cfg(test)]
mod hyperion_launcher_tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use pegasus_hyperion::{
        BakeConfig, BakeControl as CoreBakeControl, BakeTextureInput, SourceEncoding,
        bake_directory, write_synthetic_bundle,
    };

    use super::*;

    #[test]
    fn pack_status_scanner_classifies_absent_partial_ready_corrupt_and_ds_pair() {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "pegasus-launcher-hyperion-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let runtime_dir = root.join("runtime");
        let game_dir = root.join("game");
        let packs_dir = default_packs_dir(&runtime_dir);
        fs::create_dir_all(runtime_dir.join("bin")).unwrap();
        fs::create_dir_all(&game_dir).unwrap();

        let mk = |h: u64| BakeTextureInput {
            entry_hash: h,
            mip_level: 0,
            array_slice: 0,
            dxgi_format: 71,
            width: 16,
            height: 16,
            depth: 1,
            src_row_pitch: 0,
            encoding: SourceEncoding::LinearRaw,
            raw_bytes: vec![0x33; 16 * 8],
        };
        write_synthetic_bundle(&game_dir.join("a.ptxs"), &[mk(1)]).unwrap();
        write_synthetic_bundle(&game_dir.join("b.ptxs"), &[mk(2)]).unwrap();

        // 1. Before bake -> Absent (instant play), free disk space queried cleanly, DS absent.
        let s_absent = scan_pack_status(
            &runtime_dir,
            Some(&game_dir),
            None,
            PgtxCodec::Zlib,
            BakeScope::All,
        );
        assert_eq!(s_absent.badge, PackBadge::Absent);
        assert_eq!(s_absent.total_archives, 2);
        assert_eq!(s_absent.ready_archives, 0);
        assert!(!s_absent.dstorage_ready);
        assert!(!s_absent.dstorage_dll_present);
        assert!(s_absent.disk.available_disk_bytes.is_some());

        // Single dstorage.dll without dstoragecore.dll must NOT mark dstorage_ready.
        fs::write(runtime_dir.join("bin/dstorage.dll"), b"FAKE_NOT_PE").unwrap();
        let s_half_ds = scan_pack_status(
            &runtime_dir,
            Some(&game_dir),
            None,
            PgtxCodec::Zlib,
            BakeScope::All,
        );
        assert!(s_half_ds.dstorage_dll_present);
        assert!(!s_half_ds.dstorage_core_present);
        assert!(!s_half_ds.dstorage_ready);

        // Adding sibling dstoragecore.dll marks dstorage_ready true cleanly.
        fs::write(runtime_dir.join("bin/dstoragecore.dll"), b"FAKE_NOT_PE").unwrap();
        let s_pair_ds = scan_pack_status(
            &runtime_dir,
            Some(&game_dir),
            None,
            PgtxCodec::GDeflate,
            BakeScope::All,
        );
        assert!(s_pair_ds.dstorage_ready);
        assert!(!s_pair_ds.dstorage_probed);

        // 2. Full bake -> Ready!
        let cfg = BakeConfig {
            game_dir: game_dir.clone(),
            out_dir: packs_dir.clone(),
            codec: PgtxCodec::Uncompressed,
            level: CompressionLevel::Default,
            scope: BakeScope::All,
            archive_filter: None,
            jobs: 2,
            resume: true,
            align_row_pitch_256: true,
        };
        bake_directory(&cfg, &CoreBakeControl::new(), |_| {}).unwrap();

        let s_ready = scan_pack_status(
            &runtime_dir,
            Some(&game_dir),
            None,
            PgtxCodec::Zstd,
            BakeScope::All,
        );
        assert_eq!(s_ready.badge, PackBadge::Ready);
        assert_eq!(s_ready.ready_archives, 2);
        assert!(s_ready.textures_ready());
        assert!(!s_ready.needs_native_preparation());
        assert!(!s_ready.is_full_native_ready());
        assert_eq!(s_ready.total_entries, 2);
        assert_eq!(s_ready.disk.estimated_required_bytes, 0);
        assert!(s_ready.disk.sufficient_space);

        // 3. Remove one pack -> Partial (Resumable).
        let manifest = HyperionManifest::load_optional(&packs_dir)
            .unwrap()
            .unwrap();
        let pack_b = packs_dir.join(&manifest.find_archive("b.ptxs").unwrap().pack_file);
        fs::remove_file(&pack_b).unwrap();
        let s_partial = scan_pack_status(
            &runtime_dir,
            Some(&game_dir),
            None,
            PgtxCodec::Zlib,
            BakeScope::All,
        );
        assert_eq!(s_partial.badge, PackBadge::Partial);
        assert_eq!(s_partial.ready_archives, 1);
        assert_eq!(s_partial.partial_or_pending_archives, 1);

        // 4. Corrupt the remaining pack -> Corrupt.
        let pack_a = packs_dir.join(&manifest.find_archive("a.ptxs").unwrap().pack_file);
        let mut raw = fs::read(&pack_a).unwrap();
        raw[0] ^= 0xFF;
        fs::write(&pack_a, raw).unwrap();
        let s_corrupt = scan_pack_status(
            &runtime_dir,
            Some(&game_dir),
            None,
            PgtxCodec::Zlib,
            BakeScope::All,
        );
        assert_eq!(s_corrupt.badge, PackBadge::Corrupt);
        assert_eq!(s_corrupt.corrupt_archives, 1);

        // 5. Safe clear_packs refuses if foreign file exists, succeeds once only Hyperion files remain.
        let foreign = packs_dir.join("keep_me.txt");
        fs::write(&foreign, b"important").unwrap();
        assert!(clear_packs(&runtime_dir, &packs_dir).is_err());
        assert!(foreign.exists());
        fs::remove_file(&foreign).unwrap();

        let (removed, freed) = clear_packs(&runtime_dir, &packs_dir).unwrap();
        assert!(removed >= 2);
        assert!(freed > 0);
        assert!(!packs_dir.join(MANIFEST_FILENAME).exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn codec_disk_estimates_and_scope_filtering_scale_accurately() {
        let src_58gib = 58u64 << 30;
        let est_zstd = estimate_required_bytes(src_58gib, PgtxCodec::Zstd);
        let est_gdeflate = estimate_required_bytes(src_58gib, PgtxCodec::GDeflate);
        let est_zlib = estimate_required_bytes(src_58gib, PgtxCodec::Zlib);
        let est_raw = estimate_required_bytes(src_58gib, PgtxCodec::Uncompressed);
        assert!(est_zstd < est_gdeflate);
        assert_eq!(est_gdeflate, est_zlib);
        assert!(est_raw > est_gdeflate * 2);
        // Check approximate GiB ranges for 58 GiB source: Zstd ~55.7, GDeflate ~62.6, Raw ~153.7.
        assert!((55u64 << 30..57u64 << 30).contains(&est_zstd));
        assert!((62u64 << 30..64u64 << 30).contains(&est_gdeflate));
        assert!((153u64 << 30..155u64 << 30).contains(&est_raw));

        // Scope filtering across retail-style .ttpf paths.
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "pegasus-launcher-hyperion-scope-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let rt = root.join("rt");
        let game = root.join("game");
        fs::create_dir_all(&rt).unwrap();
        for rel in [
            "data/ttdb/terrain/ttdb_terrain_0_7.ttpf",
            "data/ttdb/maps/ttdb_maps_0_7.ttpf",
            "data/ttdb/props/ttdb_props_0_3.ttpf",
            "data/ttdb/vehicles/ttdb_vehicles.ttpf",
        ] {
            let p = game.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, vec![0u8; 4096]).unwrap();
        }

        let all = scan_pack_status(&rt, Some(&game), None, PgtxCodec::GDeflate, BakeScope::All);
        let city = scan_pack_status(
            &rt,
            Some(&game),
            None,
            PgtxCodec::GDeflate,
            BakeScope::CityCore,
        );
        let hot = scan_pack_status(
            &rt,
            Some(&game),
            None,
            PgtxCodec::Zstd,
            BakeScope::HotDriving,
        );
        assert_eq!(all.total_archives, 4);
        assert_eq!(city.total_archives, 3);
        assert_eq!(hot.total_archives, 2);
        assert!(hot.disk.estimated_required_bytes < city.disk.estimated_required_bytes);
        assert!(city.disk.estimated_required_bytes < all.disk.estimated_required_bytes);

        let mut reest = all.clone();
        reest.reestimate_disk(PgtxCodec::Uncompressed);
        assert!(reest.disk.estimated_required_bytes > all.disk.estimated_required_bytes * 2);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ndjson_progress_parser_handles_all_events_codecs_scopes_and_rejects_noise() {
        let running = r#"{"event":"progress","phase":"bake","archives_done":2,"archives_total":8,"textures_done":120,"textures_total":120,"bytes_written":1048576,"skipped":1,"skipped_unsupported":3,"paused":false,"dstorage_gpu":true,"codec":"zstd","scope":"city","current_archive":"data/ttdb/maps/city_02.rpf","message":"ok"}"#;
        let f = parse_progress_line(running).expect("parse progress");
        assert_eq!(f.event, BakeEventKind::Progress);
        assert_eq!(f.archives_done, 2);
        assert_eq!(f.archives_total, 8);
        assert_eq!(f.skipped_unsupported, 3);
        assert!(f.dstorage_gpu);
        assert_eq!(f.codec, Some(PgtxCodec::Zstd));
        assert_eq!(f.scope, Some(BakeScope::CityCore));
        assert_eq!(f.fraction(), Some(0.25));
        assert!(!f.is_terminal());
        assert!(f.status_line().contains("city_02.rpf"));
        assert!(f.status_line().contains("120 mips"));

        let checked = r#"{"event":"checked","phase":"verify","archives_done":8,"archives_total":8,"textures_done":512,"textures_total":512,"bytes_written":8388608,"skipped":0,"skipped_unsupported":0,"paused":false,"dstorage_gpu":true,"ready":true,"missing_or_stale":0,"corrupt":0,"codec":"gdeflate","scope":"all","current_archive":"","message":"ok"}"#;
        let c = parse_progress_line(checked).expect("parse checked");
        assert_eq!(c.event, BakeEventKind::Checked);
        assert_eq!(c.check_ready, Some(true));
        assert_eq!(c.missing_or_stale, Some(0));
        assert_eq!(c.corrupt, Some(0));
        assert_eq!(c.codec, Some(PgtxCodec::GDeflate));
        assert_eq!(c.scope, Some(BakeScope::All));
        assert!(c.is_terminal());

        let cleaned = r#"{"event":"cleaned","phase":"done","archives_done":5,"archives_total":5,"textures_done":0,"textures_total":0,"bytes_written":2097152,"skipped":0,"skipped_unsupported":0,"paused":false,"dstorage_gpu":false,"codec":"zlib","scope":"hot","current_archive":"","message":"ok"}"#;
        let cl = parse_progress_line(cleaned).expect("parse cleaned");
        assert_eq!(cl.event, BakeEventKind::Cleaned);
        assert!(cl.is_terminal());
        assert!(cl.status_line().contains("5 file(s)"));

        assert!(parse_progress_line("not json at all").is_none());
        assert!(parse_progress_line("{\"event\":\"unknown\"}").is_none());
        assert_eq!(BakeControl::Pause.wire_command(), b"pause\n");
        assert_eq!(BakeControl::Resume.wire_command(), b"resume\n");
        assert_eq!(BakeControl::Cancel.wire_command(), b"cancel\n");

        // `pieces_verified` NDJSON parsing & failure propagation into `checked`!
        let pieces_bad = r#"{"event":"pieces_verified","phase":"verify","packs_total":2,"valid_packs":1,"corrupt_packs":1,"total_entries":10,"verified_entries":4,"total_bytes":65536,"healthy":false,"message":"corrupt_pieces"}"#;
        let pv = parse_progress_line(pieces_bad).expect("parse pieces_verified");
        assert_eq!(pv.event, BakeEventKind::PiecesVerified);
        assert_eq!(pv.pieces_healthy, Some(false));
        assert_eq!(pv.pieces_corrupt, Some(1));
        assert_eq!(pv.check_ready, Some(false));
        assert!(pv.status_line().contains("corrupt geometry"));

        let mut merged = c.clone();
        merged.merge_pieces_verify(&pv);
        assert_eq!(
            merged.check_ready,
            Some(false),
            "corrupt .pgpc packs MUST fail overall verification even when textures passed"
        );
        assert!(
            !merged.status_line().starts_with("Verified"),
            "status_line must NEVER report Verified when .pgpc verification failed"
        );
        assert!(merged.status_line().contains("corrupt geometry"));
    }

    #[test]
    fn default_native_bake_codec_routes_zstd_gdeflate_and_zlib() {
        let base = HyperionPackStatus {
            badge: PackBadge::Absent,
            packs_dir: PathBuf::from("packs"),
            dstorage_ready: false,
            dstorage_dll_present: false,
            dstorage_core_present: false,
            dstorage_probed: false,
            ds_gdeflate_ready: false,
            ds_zstd_ready: false,
            scope: BakeScope::All,
            total_archives: 57,
            ready_archives: 0,
            partial_or_pending_archives: 57,
            stale_archives: 0,
            corrupt_archives: 0,
            total_entries: 0,
            disk: DiskSpaceEstimate::default(),
            pieces: HyperionPiecesStatus {
                pieces_dir: PathBuf::from("pieces"),
                learning_enabled: false,
                pack_count: 0,
                entry_count: 0,
                existing_bytes: 0,
                corrupt_packs: 0,
                version: 0,
                verification_failed: false,
                staged_capture_files: 0,
                covered_capture_files: 0,
                staged_capture_bytes: 0,
                estimate: PieceBakeEstimate::for_launcher_staged(PgpcCodec::Zstd, None, None),
                offline_rpf9: Rpf9OfflineReadiness::default(),
            },
            manifest_updated_unix_secs: None,
        };

        // No DirectStorage -> cross-vendor Zlib.
        assert_eq!(default_native_bake_codec(&base), PgtxCodec::Zlib);

        // DS 1.4.0 probed with both Zstd + GDeflate -> Zstd (smallest footprint).
        let ds_14 = HyperionPackStatus {
            dstorage_ready: true,
            dstorage_dll_present: true,
            dstorage_core_present: true,
            dstorage_probed: true,
            ds_gdeflate_ready: true,
            ds_zstd_ready: true,
            ..base.clone()
        };
        assert_eq!(default_native_bake_codec(&ds_14), PgtxCodec::Zstd);

        // DS pair present but unprobed -> defaults to Zstd.
        let ds_unprobed = HyperionPackStatus {
            dstorage_ready: true,
            dstorage_dll_present: true,
            dstorage_core_present: true,
            dstorage_probed: false,
            ds_gdeflate_ready: false,
            ds_zstd_ready: false,
            ..base.clone()
        };
        assert_eq!(default_native_bake_codec(&ds_unprobed), PgtxCodec::Zstd);

        // Legacy DS 1.2 probed with GDeflate only (no Zstd) -> GDeflate.
        let ds_12 = HyperionPackStatus {
            dstorage_ready: true,
            dstorage_dll_present: true,
            dstorage_core_present: true,
            dstorage_probed: true,
            ds_gdeflate_ready: true,
            ds_zstd_ready: false,
            ..base.clone()
        };
        assert_eq!(default_native_bake_codec(&ds_12), PgtxCodec::GDeflate);

        // Probed DS DLL with neither GPU codec exposed -> safe fallback to Zlib.
        let ds_broken = HyperionPackStatus {
            dstorage_ready: true,
            dstorage_dll_present: true,
            dstorage_core_present: true,
            dstorage_probed: true,
            ds_gdeflate_ready: false,
            ds_zstd_ready: false,
            ..base
        };
        assert_eq!(default_native_bake_codec(&ds_broken), PgtxCodec::Zlib);
    }

    #[test]
    fn incomplete_legacy_verification_is_not_ready_or_corrupt() {
        let event = parse_progress_line(r#"{"event":"pieces_verified","packs_total":1,"healthy":true,"total_entries":2,"verified_entries":1,"corrupt_packs":0}"#).unwrap();
        assert_eq!(event.pieces_healthy, Some(false));
        assert!(!event.status_line().contains("corrupt"));
    }

    #[test]
    fn full_native_requires_matching_geometry_even_when_disk_estimate_is_zero() {
        use pegasus_hyperion::{PieceBakeInput, bake_piece_pack};
        let root = std::env::temp_dir().join(format!("pegasus-coverage-{}", std::process::id()));
        let pdir = default_pieces_dir(&root);
        let captures = pdir.join("captures");
        fs::create_dir_all(&captures).unwrap();
        let scan = || {
            let mut status = scan_pack_status(&root, None, None, PgtxCodec::Zstd, BakeScope::All);
            status.badge = PackBadge::Ready;
            status
        };
        let raw = vec![0x42; 8192];
        let bin = captures.join("mesh_bind01.bin");
        let pack = pdir.join("mesh.pgpc");
        bake_piece_pack(
            &[PieceBakeInput::new(1, raw.clone())],
            &pack,
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0; 32],
            None,
        )
        .unwrap();
        let orphan = scan();
        let mut changed = raw.clone();
        changed[2048] ^= 1;
        fs::write(&bin, changed).unwrap();
        let mut mismatch = scan();
        mismatch.pieces.estimate.additional_bytes_needed = 0;
        fs::write(&bin, raw).unwrap();
        let mut matched = scan();
        matched.pieces.estimate.additional_bytes_needed = 1024;
        let marker = pdir.join(".pgpc-verification-failed");
        fs::write(&marker, []).unwrap();
        let failed = scan();
        fs::remove_file(&marker).unwrap();
        let repaired = scan();
        fs::write(captures.join("new.bin"), [1; 512]).unwrap();
        let new_capture = scan();
        fs::remove_file(captures.join("new.bin")).unwrap();
        fs::rename(&bin, captures.join("mesh_bind02.bin")).unwrap();
        let wrong_bind = scan();
        fs::remove_dir_all(&root).unwrap();
        assert!(orphan.textures_ready());
        assert!(!orphan.is_full_native_ready());
        assert!(!orphan.needs_native_preparation());
        assert!(mismatch.textures_ready());
        assert!(mismatch.needs_native_preparation());
        assert!(!mismatch.is_full_native_ready());
        assert!(matched.is_full_native_ready());
        assert!(failed.textures_ready());
        assert!(!failed.is_full_native_ready());
        assert!(failed.needs_native_preparation());
        assert_ne!(failed.pieces.summary(), matched.pieces.summary());
        assert!(repaired.is_full_native_ready());
        assert!(new_capture.needs_native_preparation());
        assert_eq!(new_capture.pieces.covered_capture_files, 1);
        assert_eq!(new_capture.pieces.staged_capture_files, 2);
        assert!(!wrong_bind.is_full_native_ready());
    }

    #[test]
    fn textures_57_of_57_without_captures_never_claims_geometry() {
        let root = std::env::temp_dir().join(format!("launcher-absent-{}", std::process::id()));
        let mut s = scan_pack_status(&root, None, None, PgtxCodec::Zstd, BakeScope::All);
        s.badge = PackBadge::Ready;
        s.ready_archives = 57;
        s.total_archives = 57;
        assert_eq!(s.pieces.summary(), "No geometry captured");
        assert_eq!(s.native_label(), "Textures ready");
        assert_eq!(
            s.native_summary(),
            "Textures ready 57/57 · No geometry captured"
        );
        assert!(!s.needs_native_preparation());
        assert!(!s.is_full_native_ready());
        assert!(s.can_offer_learning());
        s.pieces.learning_enabled = true;
        assert_eq!(
            s.native_summary(),
            "Textures ready 57/57 · Awaiting geometry · Learning on"
        );
        assert!(!s.can_offer_learning());
        assert!(!s.needs_native_preparation());
        s.pieces.learning_enabled = false;
        s.pieces.pack_count = 1;
        assert_eq!(s.pieces.summary(), "Geometry not baked");
        s.pieces.entry_count = 3;
        assert_eq!(s.pieces.summary(), "Geometry installed");
        assert!(!s.is_full_native_ready());
        assert!(!s.needs_native_preparation());
        s.pieces.staged_capture_files = 1;
        assert_eq!(s.pieces.summary(), "Geometry partial");
        assert!(s.needs_native_preparation());
        s.pieces.covered_capture_files = 1;
        assert!(s.is_full_native_ready());
        assert_eq!(s.pieces.summary(), "Captures baked");
        s.pieces.verification_failed = true;
        assert_eq!(s.pieces.summary(), "Geometry check failed");
        assert!(s.needs_native_preparation());
        s.pieces.verification_failed = false;
        s.pieces.entry_count = 0;
        assert!(s.needs_native_preparation());
        assert!(!s.is_full_native_ready());
    }

    #[test]
    fn pieces_status_scanner_and_bake_mode_estimates_preserve_zero_bake_default() {
        use pegasus_hyperion::{PieceBakeInput, bake_piece_pack};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "pegasus-launcher-pieces-status-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let rt = root.join("runtime");
        fs::create_dir_all(&rt).unwrap();

        // 1. Default bake mode is TexturesOnly; absent pieces dir & no staged captures => 0 packs, 0 B.
        assert_eq!(HyperionBakeMode::default(), HyperionBakeMode::TexturesOnly);
        assert!(!HyperionBakeMode::TexturesOnly.include_pieces());
        assert!(HyperionBakeMode::TexturesAndPieces.include_pieces());

        let status = scan_pack_status(&rt, None, None, PgtxCodec::Zstd, BakeScope::All);
        assert_eq!(status.pieces.pack_count, 0);
        assert_eq!(status.pieces.existing_bytes, 0);
        assert_eq!(status.pieces.staged_capture_files, 0);
        assert_eq!(
            status.effective_required_bytes(HyperionBakeMode::TexturesOnly),
            0
        );
        assert_eq!(
            status.effective_required_bytes(HyperionBakeMode::TexturesAndPieces),
            0,
            "uncaptured geometry corpus must report 0 B additional rather than blocking on a fake estimate"
        );

        let dir = default_pieces_dir(&rt);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("learn.enabled"), []).unwrap();
        let custom_textures = root.join("custom-textures");
        let armed = scan_pack_status(
            &rt,
            None,
            Some(&custom_textures),
            PgtxCodec::Zstd,
            BakeScope::All,
        );
        assert_eq!(armed.packs_dir, custom_textures);
        assert_eq!(armed.pieces.pieces_dir, rt.join("cache/hyperion/pieces"));
        let armed = armed.pieces;
        assert_eq!(armed.summary(), "Awaiting geometry");
        assert!(!armed.installed() && !armed.needs_bake());
        assert!(armed.learning_enabled);

        // 2. Staging captured geometry inputs in `<pieces_dir>/captures` yields exact positive estimate.
        let pdir = default_pieces_dir(&rt);
        let cap_dir = pdir.join("captures");
        fs::create_dir_all(&cap_dir).unwrap();
        fs::write(cap_dir.join("mesh_0001_bind01.bin"), vec![0x44u8; 65_536]).unwrap();
        let status_staged = scan_pack_status(&rt, None, None, PgtxCodec::Zstd, BakeScope::All);
        assert_eq!(status_staged.pieces.staged_capture_files, 1);
        assert_eq!(status_staged.pieces.staged_capture_bytes, 65_536);
        assert!(
            status_staged.effective_required_bytes(HyperionBakeMode::TexturesAndPieces) > 0,
            "opt-in mode with staged captures must reflect real geometry footprint estimate"
        );

        // 3. Baking a valid `.pgpc` pack inside cache/hyperion/pieces updates scan_pieces_status
        //    cleanly, and `clear_packs` removes `.pgpc` packs while preserving `captures/`.
        bake_piece_pack(
            &[PieceBakeInput::new(0x01, vec![0xAB; 4096])],
            &pdir.join("geom.pgpc"),
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0x11; 32],
            None,
        )
        .unwrap();
        let pstatus = scan_pieces_status(&rt, PgtxCodec::Zstd);
        assert_eq!(pstatus.pack_count, 1);
        assert_eq!(pstatus.entry_count, 1);
        assert!(pstatus.existing_bytes > 0);
        assert_eq!(pstatus.corrupt_packs, 0);

        let failure = pdir.join(pegasus_hyperion::pieces::PIECES_VERIFICATION_FAILED);
        fs::write(&failure, []).unwrap();
        assert!(scan_pieces_status(&rt, PgtxCodec::Zstd).failed());
        fs::write(&failure, b"foreign").unwrap();
        assert!(clean_pieces_dir_safe(&pdir).is_err());
        assert!(pdir.join("geom.pgpc").is_file());
        assert_eq!(fs::read(&failure).unwrap(), b"foreign");
        fs::write(&failure, []).unwrap();
        let (removed, freed) = clear_packs(&rt, &default_packs_dir(&rt)).unwrap();
        assert_eq!(removed, 1);
        assert!(freed > 0);
        assert!(!pdir.join("geom.pgpc").exists());
        assert!(dir.join("learn.enabled").is_file());
        assert!(!scan_pieces_status(&rt, PgtxCodec::Zstd).failed());
        assert!(!failure.exists());
        assert!(cap_dir.join("mesh_0001_bind01.bin").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn launcher_offline_rpf9_readiness_and_companion_cleanup_preserve_zero_bake() {
        use pegasus_hyperion::{
            Rpf9OfflineBakeConfig, SyntheticRpf9Resource, bake_rpf9_offline, write_synthetic_rpf9,
        };

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "pegasus-launcher-rpf9-ready-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let rt = root.join("runtime");
        let game = root.join("game");
        let pdir = default_pieces_dir(&rt);
        fs::create_dir_all(&rt).unwrap();
        fs::create_dir_all(&game).unwrap();

        // 1. Without retail EXE or .rpf archives, offline RPF9 bake is unavailable & Zero-Bake stays 0 B.
        let s0 = scan_pack_status(&rt, Some(&game), None, PgtxCodec::GDeflate, BakeScope::All);
        assert!(!s0.pieces.can_bake_rpf9_offline());
        assert!(!s0.pieces.offline_companions_installed());

        // 2. With synthetic `.rpf` + retail EXE marker present, Launcher detects offline readiness.
        write_synthetic_rpf9(
            &game.join("city.rpf"),
            &[SyntheticRpf9Resource {
                entry_hash: 0x5555,
                resource_version: 0x02,
                cpu_chunks: vec![vec![0x22u8; 4096]],
                gpu_chunks: vec![vec![0x77u8; 8192]],
            }],
        )
        .unwrap();
        fs::write(
            game.join(pegasus_hyperion::RETAIL_EXE_FILENAME),
            b"MZplaceholder",
        )
        .unwrap();

        let s1 = scan_pack_status(&rt, Some(&game), None, PgtxCodec::GDeflate, BakeScope::All);
        assert!(s1.pieces.can_bake_rpf9_offline());
        assert_eq!(s1.pieces.offline_rpf9.rpf_archive_count, 1);
        assert!(s1.pieces.offline_rpf9.rpf_total_bytes > 0);
        assert!(!s1.pieces.offline_companions_installed());

        // 3. Baking offline produces `.pgpc` + `.pglz` detected cleanly by Launcher, and
        //    `clear_packs` removes all companion files safely!
        let mut rcfg = Rpf9OfflineBakeConfig::new(game.clone(), pdir.clone());
        rcfg.gpu_codec = PgpcCodec::Raw;
        bake_rpf9_offline(&rcfg, None).unwrap();

        let s2 = scan_pack_status(&rt, Some(&game), None, PgtxCodec::GDeflate, BakeScope::All);
        assert!(s2.pieces.installed());
        assert!(s2.pieces.offline_companions_installed());
        assert_eq!(s2.pieces.offline_rpf9.cpu_lz4_pack_count, 1);

        // `pieces_complete` NDJSON line emitted by offline `bake-pieces` parses cleanly.
        let line = r#"{"event":"pieces_complete","phase":"done","mode":"rpf9_offline","entries":1,"cpu_chunks":1,"bvh_facts":0,"file_bytes":12288,"codec":"raw","message":"ok"}"#;
        let frame = parse_progress_line(line).expect("parse pieces_complete");
        assert_eq!(frame.event, BakeEventKind::PiecesBaked);
        assert_eq!(frame.pieces_entries, Some(1));
        assert_eq!(frame.bytes_written, 12288);

        // `bake_pieces` error JSON lines (e.g. fail-closed InvalidRetailPe) MUST parse instead of being dropped!
        let err_line = r#"{"event":"error","phase":"bake_pieces","message":"retail PE verification failed: BLAKE3 mismatch"}"#;
        let err_frame = parse_progress_line(err_line).expect("parse bake_pieces error");
        assert_eq!(err_frame.event, BakeEventKind::Error);
        assert_eq!(err_frame.phase, "bake_pieces");
        assert!(err_frame.is_terminal());
        assert!(err_frame.message.contains("BLAKE3 mismatch"));
        assert!(err_frame.status_line().contains("Geometry bake error"));

        let (removed, freed) = clear_packs(&rt, &default_packs_dir(&rt)).unwrap();
        assert_eq!(removed, 2);
        assert!(freed > 0);

        let _ = fs::remove_dir_all(&root);
    }
}
