//! `pegasus bake-packs`: Clean-room optional native PC texture pack (`.pgtx`)
//! baker, verifier, and safe cleaner CLI emitting structured JSON Lines (NDJSON)
//! progress on stdout.
//!
//! Supports cooperative stdin control commands (`pause`, `resume`, `cancel`)
//! matching `pegasus prepare` so the native Launcher can drive pause/resume/cancel
//! seamlessly without terminating mid-write.

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::{Args, Subcommand, ValueEnum};
use pegasus_hyperion::manifest::{MANIFEST_FILENAME, push_json_string};
use pegasus_hyperion::{
    BakeConfig, BakeControl, BakePhase, BakeProgressEvent, BakeScope, CompressionLevel,
    HyperionError, PgpcCodec, PgtxCodec, PiecePackStore, PiecesDirectoryVerifyReport,
    Rpf9OfflineBakeConfig, VerifyReport, bake_directory, bake_piece_pack, bake_rpf9_offline,
    load_piece_inputs_from_dir, probe_ds_codec_support, verify_directory_filtered,
    verify_pieces_directory,
};

/// Returns `true` when `meta` indicates a symlink or Windows NTFS reparse point / junction.
fn path_is_unsafe_reparse(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return true;
        }
    }
    false
}

/// Validates that `pack_name` is a single normal `.pgpc` filename with zero path traversal or separators.
pub fn validate_pgpc_pack_name(pack_name: &str) -> anyhow::Result<&str> {
    if pack_name.is_empty() || pack_name.contains('/') || pack_name.contains('\\') {
        anyhow::bail!(
            "invalid --pack-name '{pack_name}': must be a bare .pgpc filename without path separators"
        );
    }
    let path = Path::new(pack_name);
    let mut components = path.components();
    let Some(std::path::Component::Normal(single)) = components.next() else {
        anyhow::bail!(
            "invalid --pack-name '{pack_name}': path traversal or root component rejected"
        );
    };
    if components.next().is_some() {
        anyhow::bail!("invalid --pack-name '{pack_name}': multiple path components rejected");
    }
    let single_path = Path::new(single);
    let is_pgpc = single_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("pgpc"));
    let has_stem = single_path
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|s| !s.is_empty() && !s.starts_with('.'));
    if !is_pgpc || !has_stem {
        anyhow::bail!(
            "invalid --pack-name '{pack_name}': must end with .pgpc and have a non-empty name"
        );
    }
    Ok(pack_name)
}

/// Geometry piece codec selector exposed by `pegasus hyperion bake-pieces --codec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default)]
pub enum PieceCodecArg {
    /// Raw uncompressed static geometry bytes (universal zero-DLL compatibility).
    Raw,
    /// DirectStorage `1.4.0` Zstd compressed geometry stream (falls back to Raw if DLL absent).
    #[default]
    Zstd,
    /// DirectStorage GDeflate GPU-decompressible geometry stream (falls back cleanly if DLL absent).
    Gdeflate,
}

impl From<PieceCodecArg> for PgpcCodec {
    fn from(value: PieceCodecArg) -> Self {
        match value {
            PieceCodecArg::Raw => Self::Raw,
            PieceCodecArg::Zstd => Self::Zstd,
            PieceCodecArg::Gdeflate => Self::GDeflate,
        }
    }
}

/// Compression codec selector exposed by `pegasus bake-packs --codec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CodecArg {
    /// Ready-to-DMA raw PC BCn/linear layout (fastest runtime GPU load, zero decode cost).
    Uncompressed,
    /// RFC 1950 zlib compression via SIMD `zlib-rs` (CPU decode, zero external DLL dependency).
    Zlib,
    /// DirectStorage GPU GDeflate stream (`DSTORAGE_COMPRESSION_FORMAT_GDEFLATE`).
    Gdeflate,
    /// DirectStorage `1.4.0` GPU Zstd stream (`DSTORAGE_COMPRESSION_FORMAT_ZSTD`).
    Zstd,
}

impl From<CodecArg> for PgtxCodec {
    fn from(value: CodecArg) -> Self {
        match value {
            CodecArg::Uncompressed => Self::Uncompressed,
            CodecArg::Zlib => Self::Zlib,
            CodecArg::Gdeflate => Self::GDeflate,
            CodecArg::Zstd => Self::Zstd,
        }
    }
}

/// Retail `.ttpf` archive scope selector exposed by `pegasus bake-packs --scope`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default)]
pub enum ScopeArg {
    /// All discovered retail `.ttpf` (and `.ptxs`) archives (`57` retail packs).
    #[default]
    All,
    /// Excludes `terrain/` packs (`45` non-terrain retail packs).
    City,
    /// Hot city/driving subset (`maps`, `vehicles`, `peds`, `ui`, `lighting`, `vfx`, `graphics`).
    Hot,
}

impl From<ScopeArg> for BakeScope {
    fn from(value: ScopeArg) -> Self {
        match value {
            ScopeArg::All => Self::All,
            ScopeArg::City => Self::CityCore,
            ScopeArg::Hot => Self::HotDriving,
        }
    }
}

/// Compression speed/ratio preset exposed by `pegasus bake-packs --level`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default)]
pub enum LevelArg {
    /// Fastest compression (`DSTORAGE_COMPRESSION_FASTEST = -1` / zlib level 1).
    Fastest,
    /// Balanced speed and compression ratio (`DSTORAGE_COMPRESSION_DEFAULT = 0` / zlib level 6).
    #[default]
    Default,
    /// Best compression ratio (`DSTORAGE_COMPRESSION_BEST_RATIO = 1` / zlib level 9).
    Best,
}

impl From<LevelArg> for CompressionLevel {
    fn from(value: LevelArg) -> Self {
        match value {
            LevelArg::Fastest => Self::Fastest,
            LevelArg::Default => Self::Default,
            LevelArg::Best => Self::BestRatio,
        }
    }
}

/// CLI arguments for `pegasus bake-packs`.
#[derive(Debug, Clone, Args)]
pub struct BakePacksArgs {
    /// Directory containing Xbox title texture archives (defaults to `PEGASUS_GAME_DIR`).
    #[arg(long = "game-dir", value_name = "DIR")]
    pub game_dir: Option<PathBuf>,
    /// Output directory for baked `.pgtx` packs and `hyperion-packs.json`
    /// (defaults to `<cache_dir>/hyperion/packs`).
    #[arg(long = "out-dir", value_name = "DIR")]
    pub out_dir: Option<PathBuf>,
    /// Verify existing `.pgtx` packs and source digests without modifying disk.
    #[arg(long = "check")]
    pub check: bool,
    /// Skip already-completed, BLAKE3-verified `.pgtx` packs and resume remaining work.
    #[arg(long = "resume")]
    pub resume: bool,
    /// Target `.pgtx` payload codec (`uncompressed`, `zlib`, `gdeflate`, `zstd`).
    #[arg(long = "codec", value_enum, default_value_t = CodecArg::Uncompressed)]
    pub codec: CodecArg,
    /// Archive scope preset (`all`, `city`, `hot`).
    #[arg(long = "scope", value_enum, default_value_t = ScopeArg::All)]
    pub scope: ScopeArg,
    /// Compression preset (`fastest`, `default`, `best`).
    #[arg(long = "level", value_enum, default_value_t = LevelArg::Default)]
    pub level: LevelArg,
    /// Optional case-insensitive substring filter matching normalized relative archive paths.
    #[arg(long = "archive-filter", value_name = "SUBSTR")]
    pub archive_filter: Option<String>,
    /// Safely delete baked `.pgtx` files and `hyperion-packs.json` inside `--out-dir` only.
    #[arg(long = "clean")]
    pub clean: bool,
    /// Worker thread count (`1..=64`; defaults to host logical CPU count).
    #[arg(long = "jobs", value_parser = clap::value_parser!(u8).range(1..=64))]
    pub jobs: Option<u8>,
    /// Include captured geometry. A successful bake also enables learning static
    /// geometry during play (uses cache space). Verify and clean leave learning unchanged.
    #[arg(long = "include-pieces")]
    pub include_pieces: bool,
    /// Output directory for optional `.pgpc` geometry piece packs
    /// (defaults to `<cache_dir>/hyperion/pieces`).
    #[arg(long = "pieces-dir", value_name = "DIR")]
    pub pieces_dir: Option<PathBuf>,
    /// Optional source directory of captured geometry `.bin`/`.pgpc` inputs for `--include-pieces`.
    #[arg(long = "pieces-source-dir", value_name = "DIR")]
    pub pieces_source_dir: Option<PathBuf>,
    /// Opt-in 100% offline RPF9 geometry/CPU-LZ4/BVH-facts baking from `--game-dir` when
    /// `--include-pieces` is set (no capture-first playthrough required).
    #[arg(long = "rpf-offline")]
    pub rpf_offline: bool,
}

/// Top-level arguments for `pegasus hyperion <subcommand>`.
#[derive(Debug, Clone, Args)]
pub struct HyperionArgs {
    #[command(subcommand)]
    pub command: HyperionCommand,
}

/// Subcommands under `pegasus hyperion`.
#[derive(Debug, Clone, Subcommand)]
pub enum HyperionCommand {
    /// Bake optional PC `.pgtx` texture packs (and optional `.pgpc` geometry pieces via `--include-pieces`).
    Bake(BakePacksArgs),
    /// Verify existing `.pgtx` texture packs (and optional `.pgpc` pieces via `--include-pieces`).
    Verify(BakePacksArgs),
    /// Report combined `.pgtx` texture pack and `.pgpc` geometry pieces status + disk footprint.
    Status(HyperionStatusArgs),
    /// Learn static geometry during play. Up to 256 MiB uncompressed per session,
    /// 4 GiB installed, leaving 8 GiB free. Turning this off keeps installed packs.
    Learning {
        #[arg(value_enum)]
        mode: LearningMode,
        /// Use the same pieces directory as the runtime.
        #[arg(long, value_name = "DIR")]
        pieces_dir: Option<PathBuf>,
    },
    /// Bake captured static geometry inputs into a verified 64B-aligned `.pgpc` pack.
    BakePieces(BakePiecesArgs),
    /// Verify `.pgpc` geometry piece packs (headers, 64B alignment, and full BLAKE3 payloads).
    VerifyPieces(VerifyPiecesArgs),
    /// Safely remove baked `.pgpc` geometry packs inside `--pieces-dir` only.
    CleanPieces(CleanPiecesArgs),
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum LearningMode {
    On,
    Off,
}

/// CLI arguments for `pegasus hyperion status`.
#[derive(Debug, Clone, Args)]
pub struct HyperionStatusArgs {
    #[arg(long = "game-dir", value_name = "DIR")]
    pub game_dir: Option<PathBuf>,
    #[arg(long = "out-dir", value_name = "DIR")]
    pub out_dir: Option<PathBuf>,
    #[arg(long = "pieces-dir", value_name = "DIR")]
    pub pieces_dir: Option<PathBuf>,
    #[arg(long = "codec", value_enum, default_value_t = CodecArg::Zstd)]
    pub codec: CodecArg,
    #[arg(long = "scope", value_enum, default_value_t = ScopeArg::All)]
    pub scope: ScopeArg,
}

/// CLI arguments for `pegasus hyperion bake-pieces`.
#[derive(Debug, Clone, Args)]
pub struct BakePiecesArgs {
    /// Directory containing captured geometry `.bin` or `.pgpc` source pieces.
    #[arg(long = "source-dir", value_name = "DIR")]
    pub source_dir: Option<PathBuf>,
    /// Retail or synthetic game directory containing `.rpf` archives for `--rpf-offline` baking.
    #[arg(long = "game-dir", value_name = "DIR")]
    pub game_dir: Option<PathBuf>,
    /// Walk `.rpf` archives offline to bake DirectStorage `.pgpc` GPU geometry, clean-room
    /// LZ4 HC4 `.pglz` CPU chunks, and compact 3-word `.pgbf` BVH header facts.
    #[arg(long = "rpf-offline")]
    pub rpf_offline: bool,
    /// Optional case-insensitive substring filter matching `.rpf` paths when `--rpf-offline` is set.
    #[arg(long = "archive-filter", value_name = "SUBSTR")]
    pub archive_filter: Option<String>,
    /// Optional archive cap for bounded offline RPF9 baking.
    #[arg(long = "max-archives", value_name = "N")]
    pub max_archives: Option<usize>,
    /// Output directory for `.pgpc`/`.pglz`/`.pgbf` packs (defaults to `<cache_dir>/hyperion/pieces`).
    #[arg(long = "pieces-dir", alias = "out-dir", value_name = "DIR")]
    pub pieces_dir: Option<PathBuf>,
    /// Output `.pgpc` filename inside `--pieces-dir` (capture-dir mode).
    #[arg(long = "pack-name", default_value = "geometry_pieces.pgpc")]
    pub pack_name: String,
    /// Target `.pgpc` codec (`raw`, `zstd`, `gdeflate`).
    #[arg(long = "codec", value_enum, default_value_t = PieceCodecArg::Zstd)]
    pub codec: PieceCodecArg,
    /// Compression speed/ratio preset (`fastest`, `default`, `best`).
    #[arg(long = "level", value_enum, default_value_t = LevelArg::Default)]
    pub level: LevelArg,
}

/// CLI arguments for `pegasus hyperion verify-pieces`.
#[derive(Debug, Clone, Args)]
pub struct VerifyPiecesArgs {
    /// Directory containing baked `.pgpc` packs (defaults to `<cache_dir>/hyperion/pieces`).
    #[arg(long = "pieces-dir", alias = "out-dir", value_name = "DIR")]
    pub pieces_dir: Option<PathBuf>,
}

/// CLI arguments for `pegasus hyperion clean-pieces`.
#[derive(Debug, Clone, Args)]
pub struct CleanPiecesArgs {
    /// Directory containing baked `.pgpc` packs (defaults to `<cache_dir>/hyperion/pieces`).
    #[arg(long = "pieces-dir", alias = "out-dir", value_name = "DIR")]
    pub pieces_dir: Option<PathBuf>,
}

/// Formats one structured NDJSON progress/result line parsed by `pegasus-launcher`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn format_progress_json_line(
    event: &str,
    phase: &str,
    archives_done: usize,
    archives_total: usize,
    textures_done: usize,
    textures_total: usize,
    bytes_written: u64,
    skipped: usize,
    skipped_unsupported: usize,
    paused: bool,
    codec: PgtxCodec,
    scope: BakeScope,
    dstorage_gpu: bool,
    current_archive: &str,
    message: &str,
) -> String {
    let mut line = String::with_capacity(280);
    line.push_str("{\"event\":");
    push_json_string(&mut line, event);
    line.push_str(",\"phase\":");
    push_json_string(&mut line, phase);
    line.push_str(&format!(
        ",\"archives_done\":{archives_done},\"archives_total\":{archives_total},\
         \"textures_done\":{textures_done},\"textures_total\":{textures_total},\
         \"bytes_written\":{bytes_written},\"skipped\":{skipped},\
         \"skipped_unsupported\":{skipped_unsupported},\"paused\":{paused},\
         \"dstorage_gpu\":{dstorage_gpu},\"codec\":"
    ));
    push_json_string(&mut line, codec.as_str());
    line.push_str(",\"scope\":");
    push_json_string(&mut line, scope.as_str());
    line.push_str(",\"current_archive\":");
    push_json_string(&mut line, current_archive);
    line.push_str(",\"message\":");
    push_json_string(&mut line, message);
    line.push('}');
    line
}

/// Formats one structured NDJSON verification result line for `--check`.
#[must_use]
pub fn format_check_json_line(
    report: &VerifyReport,
    codec: PgtxCodec,
    scope: BakeScope,
    dstorage_gpu: bool,
    message: &str,
) -> String {
    let mut line = String::with_capacity(300);
    line.push_str("{\"event\":\"checked\",\"phase\":\"verify\"");
    line.push_str(&format!(
        ",\"archives_done\":{},\"archives_total\":{},\
         \"textures_done\":{},\"textures_total\":{},\
         \"bytes_written\":{},\"skipped\":0,\"skipped_unsupported\":0,\"paused\":false,\
         \"dstorage_gpu\":{dstorage_gpu},\"ready\":{},\"missing_or_stale\":{},\"corrupt\":{},\
         \"codec\":",
        report.valid_up_to_date,
        report.archives_total,
        report.total_entries,
        report.total_entries,
        report.total_pack_bytes,
        report.all_ready(),
        report.missing_or_stale,
        report.corrupt_packs,
    ));
    push_json_string(&mut line, codec.as_str());
    line.push_str(",\"scope\":");
    push_json_string(&mut line, scope.as_str());
    line.push_str(",\"current_archive\":\"\",\"message\":");
    push_json_string(&mut line, message);
    line.push('}');
    line
}

// Check every existing component before creating missing directories, and again
// at marker publication. The recorder also rejects all directory reparse points.
fn check_pieces_dir(dir: &Path) -> anyhow::Result<()> {
    for ancestor in std::path::absolute(dir)?.ancestors() {
        match fs::symlink_metadata(ancestor) {
            Ok(meta) => anyhow::ensure!(
                meta.is_dir() && !path_is_unsafe_reparse(&meta),
                "unsafe geometry cache directory"
            ),
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

fn resolve_pieces_dir(override_dir: Option<&Path>, create: bool) -> anyhow::Result<PathBuf> {
    let dir = match override_dir {
        Some(dir) => dir.to_path_buf(),
        None => pegasus_core::Config::load()?
            .cache_dir
            .join("hyperion/pieces"),
    };
    check_pieces_dir(&dir)?;
    pegasus_core::ensure_outside_repo(&dir)?;
    if create {
        fs::create_dir_all(&dir)?;
    }
    Ok(dir)
}

/// Safely removes only `.pgpc` pack files and temporary `.pgpc.tmp.*` artifacts inside `pieces_dir`.
///
/// Rejects symlinks, Windows NTFS junctions/reparse points, unexpected directories, and foreign files.
/// Preserves a regular non-reparse `captures/` subdirectory if present so staged user geometry captures
/// are never deleted when clearing baked packs.
pub fn clean_pieces_dir(pieces_dir: &Path) -> anyhow::Result<(usize, u64)> {
    check_pieces_dir(pieces_dir)?;
    if !pieces_dir.try_exists()? {
        return Ok((0, 0));
    }
    let mut targets: Vec<(PathBuf, u64)> = Vec::new();
    let mut saw_pgpc = false;
    let mut failure_marker = None;
    for entry_res in fs::read_dir(pieces_dir)? {
        let entry = entry_res?;
        let path = entry.path();
        let entry_meta = fs::symlink_metadata(&path)?;
        if path_is_unsafe_reparse(&entry_meta) {
            anyhow::bail!(
                "refusing pieces clean on {}: contains symlink or NTFS reparse point '{}'",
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
            anyhow::bail!(
                "refusing pieces clean on {}: contains unexpected directory '{}'",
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
            LEARNING_MARKER | pegasus_hyperion::pieces::PIECES_VERIFICATION_FAILED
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
            anyhow::bail!(
                "refusing pieces clean on {}: contains non-Hyperion file '{}'",
                pieces_dir.display(),
                name_str
            );
        }
    }
    if targets.is_empty() && failure_marker.is_none() {
        return Ok((0, 0));
    }
    let dir_looks_like_pieces = pieces_dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| {
            let l = n.to_ascii_lowercase();
            l.contains("piece") || l.contains("hyperion")
        });
    if !saw_pgpc && !dir_looks_like_pieces {
        anyhow::bail!(
            "refusing pieces clean on {}: directory does not appear to be a Hyperion pieces directory",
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

const LEARNING_MARKER: &str = "learn.enabled";

/// Only create or remove our own empty regular markers, never truncate existing data.
fn set_marker(dir: &Path, name: &str, enabled: bool) -> anyhow::Result<()> {
    check_pieces_dir(dir)?;
    let marker = dir.join(name);
    match fs::symlink_metadata(&marker) {
        Ok(meta) => {
            anyhow::ensure!(
                meta.is_file() && meta.len() == 0 && !path_is_unsafe_reparse(&meta),
                "unexpected {name} marker"
            );
            if !enabled {
                fs::remove_file(marker)?;
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if enabled {
                fs::File::create_new(marker)?;
            }
        }
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

/// Keep the last failed payload verdict across launcher rescans and restarts.
fn verify_installed_pieces(dir: &Path) -> PiecesDirectoryVerifyReport {
    let mut report = verify_pieces_directory(dir, None);
    if let Err(error) = set_marker(
        dir,
        pegasus_hyperion::pieces::PIECES_VERIFICATION_FAILED,
        !report.is_healthy(),
    ) {
        report.errors.push(error.to_string());
    }
    report
}

fn change_learning(dir: Option<&Path>, enabled: bool, out: &mut impl Write) -> i32 {
    let result =
        resolve_pieces_dir(dir, enabled).and_then(|dir| set_marker(&dir, LEARNING_MARKER, enabled));
    if let Err(err) = result {
        let mut line = String::from(r#"{"event":"error","phase":"learning","message":"#);
        push_json_string(
            &mut line,
            &format!("Could not change geometry learning: {err}"),
        );
        line.push('}');
        write_line(out, &line);
        return 1;
    }
    let message = if enabled {
        "Learning armed. Up to 256 MiB uncompressed per session, 4 GiB installed. Keeps 8 GiB free."
    } else {
        "Learning off. Existing geometry packs retained."
    };
    write_line(
        out,
        &format!(
            r#"{{"event":"pieces_learning","learning_enabled":{enabled},"message":"{message}"}}"#
        ),
    );
    0
}

fn pieces_verdict(report: &PiecesDirectoryVerifyReport) -> &'static str {
    if report.corrupt_packs > 0 {
        "corrupt_pieces"
    } else if report.verified_entries < report.total_entries {
        "missing_codec"
    } else if !report.is_healthy() {
        "verification_incomplete"
    } else {
        "ok"
    }
}

fn format_pieces_verify_json(report: &PiecesDirectoryVerifyReport, message: &str) -> String {
    let mut line = String::with_capacity(220);
    line.push_str("{\"event\":\"pieces_verified\",\"phase\":\"verify\"");
    line.push_str(&format!(
        ",\"packs_total\":{},\"valid_packs\":{},\"corrupt_packs\":{},\
         \"total_entries\":{},\"verified_entries\":{},\"unverified_entries\":{},\"total_bytes\":{},\"healthy\":{},\"message\":",
        report.packs_total,
        report.valid_packs,
        report.corrupt_packs,
        report.total_entries,
        report.verified_entries,
        report.total_entries.saturating_sub(report.verified_entries),
        report.total_bytes,
        report.is_healthy() && message == "ok",
    ));
    push_json_string(&mut line, message);
    line.push('}');
    line
}

fn resolve_out_dir_no_create(args: &BakePacksArgs) -> anyhow::Result<PathBuf> {
    let cfg = pegasus_core::Config::load()?;
    match &args.out_dir {
        Some(dir) => {
            pegasus_core::ensure_outside_repo(dir)?;
            Ok(dir.clone())
        }
        None => {
            let dir = cfg.cache_dir.join("hyperion").join("packs");
            pegasus_core::ensure_outside_repo(&dir)?;
            Ok(dir)
        }
    }
}

fn resolve_dirs(args: &BakePacksArgs, create_out: bool) -> anyhow::Result<(PathBuf, PathBuf)> {
    let cfg = pegasus_core::Config::load()?;
    let game_dir = match &args.game_dir {
        Some(dir) => dir.clone(),
        None => cfg.game_dir.clone().ok_or_else(|| {
            anyhow::anyhow!("no --game-dir provided and PEGASUS_GAME_DIR is not set")
        })?,
    };
    let out_dir = match &args.out_dir {
        Some(dir) => {
            pegasus_core::ensure_outside_repo(dir)?;
            dir.clone()
        }
        None if create_out => cfg.cache_subdir("hyperion/packs")?,
        None => {
            let dir = cfg.cache_dir.join("hyperion").join("packs");
            pegasus_core::ensure_outside_repo(&dir)?;
            dir
        }
    };
    Ok((game_dir, out_dir))
}

fn spawn_stdin_control_thread(control: Arc<BakeControl>) {
    let _ = std::thread::Builder::new()
        .name("hyperion-cli-stdin".into())
        .spawn(move || {
            let stdin = io::stdin();
            for line in stdin.lock().lines().map_while(std::result::Result::ok) {
                match line.trim() {
                    "pause" => control.pause(),
                    "resume" => control.resume(),
                    "cancel" => {
                        control.cancel();
                        break;
                    }
                    _ => {}
                }
            }
        });
}

fn write_line(out: &mut impl Write, line: &str) {
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

/// Safely removes only `.pgtx` pack files and `hyperion-packs.json` inside `out_dir`.
///
/// Refuses without deleting anything if `out_dir` is a symlink/junction, contains unexpected
/// files or subdirectories, or does not look like a Hyperion packs directory.
fn clean_packs_dir(out_dir: &Path) -> anyhow::Result<(usize, u64)> {
    if !out_dir.exists() {
        return Ok((0, 0));
    }
    let meta = fs::symlink_metadata(out_dir)?;
    if path_is_unsafe_reparse(&meta) || !meta.is_dir() {
        anyhow::bail!(
            "refusing --clean on {}: path is not a regular directory (symlink or reparse point rejected)",
            out_dir.display()
        );
    }

    let mut targets: Vec<(PathBuf, u64)> = Vec::new();
    let mut saw_hyperion_artifact = false;

    for entry_res in fs::read_dir(out_dir)? {
        let entry = entry_res?;
        let path = entry.path();
        let entry_meta = fs::symlink_metadata(&path)?;
        if path_is_unsafe_reparse(&entry_meta) || entry_meta.is_dir() {
            anyhow::bail!(
                "refusing --clean on {}: contains unexpected directory or link '{}'",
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
            anyhow::bail!(
                "refusing --clean on {}: contains non-Hyperion file '{}'",
                out_dir.display(),
                name_str
            );
        }
    }

    if targets.is_empty() {
        return Ok((0, 0));
    }

    // Require either a packs-named directory or an actual Hyperion artifact before deleting.
    let dir_name_looks_like_packs = out_dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| {
            let l = n.to_ascii_lowercase();
            l.contains("pack") || l.contains("hyperion")
        });
    if !saw_hyperion_artifact && !dir_name_looks_like_packs {
        anyhow::bail!(
            "refusing --clean on {}: directory does not appear to be a Hyperion packs directory",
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

/// Executes `pegasus bake-packs` against explicit I/O streams (used by CLI entry point and tests).
pub fn execute_with_writer(
    args: &BakePacksArgs,
    control: &Arc<BakeControl>,
    out: &mut impl Write,
) -> i32 {
    let codec = PgtxCodec::from(args.codec);
    let scope = BakeScope::from(args.scope);
    let level = CompressionLevel::from(args.level);
    let ds_support = probe_ds_codec_support();
    let dstorage_gpu = ds_support.dll_present && (ds_support.gdeflate || ds_support.zstd);

    if args.clean {
        let out_dir = match resolve_out_dir_no_create(args) {
            Ok(d) => d,
            Err(err) => {
                write_line(
                    out,
                    &format_progress_json_line(
                        "error",
                        BakePhase::Done.as_str(),
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        false,
                        codec,
                        scope,
                        dstorage_gpu,
                        "",
                        &err.to_string(),
                    ),
                );
                return 1;
            }
        };
        return match clean_packs_dir(&out_dir) {
            Ok((mut files, mut freed)) => {
                if args.include_pieces {
                    match resolve_pieces_dir(args.pieces_dir.as_deref(), false)
                        .and_then(|dir| clean_pieces_dir(&dir))
                    {
                        Ok((pfiles, pfreed)) => {
                            files = files.saturating_add(pfiles);
                            freed = freed.saturating_add(pfreed);
                        }
                        Err(err) => {
                            write_line(
                                out,
                                &format_progress_json_line(
                                    "error",
                                    BakePhase::Done.as_str(),
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    false,
                                    codec,
                                    scope,
                                    dstorage_gpu,
                                    "",
                                    &err.to_string(),
                                ),
                            );
                            return 1;
                        }
                    }
                }
                write_line(
                    out,
                    &format_progress_json_line(
                        "cleaned",
                        BakePhase::Done.as_str(),
                        files,
                        files,
                        0,
                        0,
                        freed,
                        0,
                        0,
                        false,
                        codec,
                        scope,
                        dstorage_gpu,
                        "",
                        "ok",
                    ),
                );
                0
            }
            Err(err) => {
                write_line(
                    out,
                    &format_progress_json_line(
                        "error",
                        BakePhase::Done.as_str(),
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        false,
                        codec,
                        scope,
                        dstorage_gpu,
                        "",
                        &err.to_string(),
                    ),
                );
                1
            }
        };
    }

    let (game_dir, out_dir) = match resolve_dirs(args, !args.check) {
        Ok(pair) => pair,
        Err(err) => {
            write_line(
                out,
                &format_progress_json_line(
                    "error",
                    BakePhase::Discover.as_str(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    false,
                    codec,
                    scope,
                    dstorage_gpu,
                    "",
                    &err.to_string(),
                ),
            );
            return 1;
        }
    };

    if args.check {
        let mut rc = run_check(
            &game_dir,
            &out_dir,
            codec,
            scope,
            args.archive_filter.as_deref(),
            dstorage_gpu,
            out,
        );
        if args.include_pieces {
            match resolve_pieces_dir(args.pieces_dir.as_deref(), false) {
                Ok(pdir) => {
                    let prep = verify_installed_pieces(&pdir);
                    let msg = pieces_verdict(&prep);
                    write_line(out, &format_pieces_verify_json(&prep, msg));
                    if !prep.is_healthy() && rc == 0 {
                        rc = 2;
                    }
                }
                Err(err) => {
                    write_line(
                        out,
                        &format_pieces_verify_json(
                            &PiecesDirectoryVerifyReport {
                                errors: vec![err.to_string()],
                                ..Default::default()
                            },
                            &err.to_string(),
                        ),
                    );
                    rc = 1;
                }
            }
        }
        return rc;
    }

    let jobs = args
        .jobs
        .map(usize::from)
        .unwrap_or_else(BakeConfig::default_jobs);
    let config = BakeConfig {
        game_dir: game_dir.clone(),
        out_dir,
        codec,
        level,
        scope,
        archive_filter: args.archive_filter.clone(),
        jobs,
        resume: args.resume,
        align_row_pitch_256: true,
    };

    let result = bake_directory(&config, control, |ev: &BakeProgressEvent| {
        let event_name = if ev.paused { "paused" } else { "progress" };
        let line = format_progress_json_line(
            event_name,
            ev.phase.as_str(),
            ev.archives_done,
            ev.archives_total,
            ev.textures_done,
            ev.textures_total,
            ev.bytes_written,
            ev.skipped_up_to_date,
            ev.skipped_unsupported,
            ev.paused,
            codec,
            scope,
            dstorage_gpu,
            &ev.current_archive,
            "ok",
        );
        write_line(out, &line);
    });

    let cancelled = || {
        format_progress_json_line(
            "cancelled",
            BakePhase::Bake.as_str(),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            false,
            codec,
            scope,
            dstorage_gpu,
            "",
            "cancelled",
        )
    };
    match result {
        Ok(report) => {
            let mut total_bytes = report.bytes_written;
            let mut completion = "ok";
            if args.include_pieces {
                match resolve_pieces_dir(args.pieces_dir.as_deref(), true) {
                    Ok(pdir) => {
                        let default_captures = pdir.join("captures");
                        let effective_src = args
                            .pieces_source_dir
                            .clone()
                            .or_else(|| default_captures.is_dir().then_some(default_captures));
                        if args.rpf_offline {
                            let mut rcfg =
                                Rpf9OfflineBakeConfig::new(game_dir.clone(), pdir.clone());
                            rcfg.gpu_codec = PgpcCodec::from_pgtx_preference(codec);
                            rcfg.compression_level = level;
                            rcfg.archive_filter = args.archive_filter.clone();
                            match bake_rpf9_offline(&rcfg, None) {
                                Ok(rrep) => {
                                    let baked_bytes = rrep
                                        .gpu_pack_bytes
                                        .saturating_add(rrep.cpu_pack_bytes)
                                        .saturating_add(rrep.bvh_pack_bytes);
                                    total_bytes = total_bytes.saturating_add(baked_bytes);
                                    let mut line = String::with_capacity(280);
                                    line.push_str("{\"event\":\"pieces_baked\",\"phase\":\"bake\"");
                                    line.push_str(&format!(
                                        ",\"mode\":\"rpf9_offline\",\"entries\":{},\"cpu_chunks\":{},\"bvh_facts\":{},\"bvh_bytes_skipped\":{},\"file_bytes\":{},\"codec\":",
                                        rrep.gpu_chunks_baked,
                                        rrep.cpu_chunks_baked,
                                        rrep.bvh_facts_extracted,
                                        rrep.bvh_bytes_skipped,
                                        baked_bytes,
                                    ));
                                    push_json_string(&mut line, rrep.gpu_effective_codec.as_str());
                                    line.push_str(",\"message\":\"ok\"}");
                                    write_line(out, &line);
                                }
                                Err(err) => {
                                    write_line(
                                        out,
                                        &format_progress_json_line(
                                            "error",
                                            BakePhase::Bake.as_str(),
                                            0,
                                            0,
                                            0,
                                            0,
                                            0,
                                            0,
                                            0,
                                            false,
                                            codec,
                                            scope,
                                            dstorage_gpu,
                                            "",
                                            &format!("offline RPF9 bake failed: {err}"),
                                        ),
                                    );
                                    return 1;
                                }
                            }
                        } else if let Some(src_dir) = effective_src.as_deref() {
                            match load_piece_inputs_from_dir(src_dir, None) {
                                Ok(inputs) if !inputs.is_empty() => {
                                    let pcodec = PgpcCodec::from_pgtx_preference(codec);
                                    let out_pack = pdir.join("geometry_pieces.pgpc");
                                    let digest =
                                        *blake3::hash(src_dir.to_string_lossy().as_bytes())
                                            .as_bytes();
                                    match bake_piece_pack(
                                        &inputs, &out_pack, pcodec, level, digest, None,
                                    ) {
                                        Ok(prep) => {
                                            total_bytes =
                                                total_bytes.saturating_add(prep.file_bytes);
                                            let mut line = String::with_capacity(200);
                                            line.push_str(
                                                "{\"event\":\"pieces_baked\",\"phase\":\"bake\"",
                                            );
                                            line.push_str(&format!(
                                                ",\"entries\":{},\"file_bytes\":{},\"codec\":",
                                                prep.entry_count, prep.file_bytes,
                                            ));
                                            push_json_string(
                                                &mut line,
                                                prep.effective_codec.as_str(),
                                            );
                                            line.push_str(",\"message\":\"ok\"}");
                                            write_line(out, &line);
                                        }
                                        Err(err) => {
                                            write_line(
                                                out,
                                                &format_progress_json_line(
                                                    "error",
                                                    BakePhase::Bake.as_str(),
                                                    0,
                                                    0,
                                                    0,
                                                    0,
                                                    0,
                                                    0,
                                                    0,
                                                    false,
                                                    codec,
                                                    scope,
                                                    dstorage_gpu,
                                                    "",
                                                    &format!("pieces bake failed: {err}"),
                                                ),
                                            );
                                            return 1;
                                        }
                                    }
                                }
                                Ok(_) => {
                                    let mut line = String::with_capacity(180);
                                    line.push_str(
                                        "{\"event\":\"pieces_skipped\",\"phase\":\"bake\",\"reason\":\"no_staged_captures\",\"message\":\"No staged geometry captures found\"}",
                                    );
                                    write_line(out, &line);
                                }
                                Err(err) => {
                                    write_line(
                                        out,
                                        &format_progress_json_line(
                                            "error",
                                            BakePhase::Bake.as_str(),
                                            0,
                                            0,
                                            0,
                                            0,
                                            0,
                                            0,
                                            0,
                                            false,
                                            codec,
                                            scope,
                                            dstorage_gpu,
                                            "",
                                            &format!("pieces source scan failed: {err}"),
                                        ),
                                    );
                                    return 1;
                                }
                            }
                        } else {
                            write_line(
                                out,
                                "{\"event\":\"pieces_skipped\",\"phase\":\"bake\",\"reason\":\"no_staged_captures\",\"message\":\"No staged geometry captures found\"}",
                            );
                        }
                        let prep = verify_installed_pieces(&pdir);
                        write_line(
                            out,
                            &format_pieces_verify_json(&prep, pieces_verdict(&prep)),
                        );
                        if !prep.is_healthy() {
                            return 2;
                        }
                        // Verification can outlast the texture baker's last cancellation check.
                        if control.is_cancelled() {
                            write_line(out, &cancelled());
                            return 4;
                        }
                        if let Err(err) = set_marker(&pdir, LEARNING_MARKER, true) {
                            write_line(
                                out,
                                &format_progress_json_line(
                                    "error",
                                    "learning",
                                    report.archives_total,
                                    report.archives_total,
                                    report.textures_baked,
                                    report.textures_baked,
                                    total_bytes,
                                    report.archives_skipped,
                                    report.skipped_unsupported,
                                    false,
                                    codec,
                                    scope,
                                    dstorage_gpu,
                                    "",
                                    &format!(
                                        "Texture bake complete. Could not enable learning: {err}"
                                    ),
                                ),
                            );
                            return 1;
                        }
                        let state = if prep.verified_entries == 0 {
                            "waiting"
                        } else {
                            "present"
                        };
                        completion = if prep.verified_entries == 0 {
                            "Texture bake complete. Learning armed, awaiting geometry during play."
                        } else {
                            "Texture bake complete. Verified geometry present, learning armed."
                        };
                        write_line(
                            out,
                            &format!(
                                r#"{{"event":"pieces_learning","learning_enabled":true,"geometry_state":"{state}","message":"Up to 256 MiB uncompressed per session, 4 GiB installed. Keeps 8 GiB free."}}"#
                            ),
                        );
                    }
                    Err(err) => {
                        write_line(
                            out,
                            &format_progress_json_line(
                                "error",
                                BakePhase::Bake.as_str(),
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                false,
                                codec,
                                scope,
                                dstorage_gpu,
                                "",
                                &err.to_string(),
                            ),
                        );
                        return 1;
                    }
                }
            }
            write_line(
                out,
                &format_progress_json_line(
                    "complete",
                    BakePhase::Done.as_str(),
                    report.archives_total,
                    report.archives_total,
                    report.textures_baked,
                    report.textures_baked,
                    total_bytes,
                    report.archives_skipped,
                    report.skipped_unsupported,
                    false,
                    codec,
                    scope,
                    dstorage_gpu,
                    "",
                    completion,
                ),
            );
            0
        }
        Err(HyperionError::Cancelled) => {
            write_line(out, &cancelled());
            4
        }
        Err(err) => {
            write_line(
                out,
                &format_progress_json_line(
                    "error",
                    BakePhase::Bake.as_str(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    false,
                    codec,
                    scope,
                    dstorage_gpu,
                    "",
                    &err.to_string(),
                ),
            );
            1
        }
    }
}

fn run_check(
    game_dir: &Path,
    out_dir: &Path,
    codec: PgtxCodec,
    scope: BakeScope,
    archive_filter: Option<&str>,
    dstorage_gpu: bool,
    out: &mut impl Write,
) -> i32 {
    match verify_directory_filtered(game_dir, out_dir, scope, archive_filter) {
        Ok(report) => {
            let msg = if report.all_ready() {
                "ok"
            } else if report.corrupt_packs > 0 {
                "corrupt_packs"
            } else if report.archives_total == 0 {
                "no_archives"
            } else {
                "incomplete"
            };
            write_line(
                out,
                &format_check_json_line(&report, codec, scope, dstorage_gpu, msg),
            );
            if report.all_ready() { 0 } else { 2 }
        }
        Err(err) => {
            write_line(
                out,
                &format_progress_json_line(
                    "error",
                    BakePhase::Verify.as_str(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    false,
                    codec,
                    scope,
                    dstorage_gpu,
                    "",
                    &err.to_string(),
                ),
            );
            1
        }
    }
}

/// Executes `pegasus hyperion bake-pieces` against `out`.
pub fn execute_bake_pieces_with_writer(args: &BakePiecesArgs, out: &mut impl Write) -> i32 {
    let pcodec = PgpcCodec::from(args.codec);
    let level = CompressionLevel::from(args.level);
    let pdir = match resolve_pieces_dir(args.pieces_dir.as_deref(), true) {
        Ok(d) => d,
        Err(err) => {
            let mut line =
                String::from("{\"event\":\"error\",\"phase\":\"bake_pieces\",\"message\":");
            push_json_string(&mut line, &err.to_string());
            line.push('}');
            write_line(out, &line);
            return 1;
        }
    };

    // Offline RPF9 baking path (`--rpf-offline` or `--game-dir` without `--source-dir`).
    if args.rpf_offline || (args.source_dir.is_none() && args.game_dir.is_some()) {
        let game_dir = match &args.game_dir {
            Some(d) => d.clone(),
            None => match pegasus_core::Config::load().ok().and_then(|c| c.game_dir) {
                Some(d) => d,
                None => {
                    write_line(
                        out,
                        "{\"event\":\"error\",\"phase\":\"bake_pieces\",\"message\":\"--rpf-offline requires --game-dir or PEGASUS_GAME_DIR\"}",
                    );
                    return 1;
                }
            },
        };
        let mut rcfg = Rpf9OfflineBakeConfig::new(game_dir, pdir);
        rcfg.gpu_codec = pcodec;
        rcfg.compression_level = level;
        rcfg.archive_filter = args.archive_filter.clone();
        rcfg.max_archives = args.max_archives;
        return match bake_rpf9_offline(&rcfg, None) {
            Ok(rep) => {
                let total_bytes = rep
                    .gpu_pack_bytes
                    .saturating_add(rep.cpu_pack_bytes)
                    .saturating_add(rep.bvh_pack_bytes);
                let mut line = String::with_capacity(320);
                line.push_str(
                    "{\"event\":\"pieces_complete\",\"phase\":\"done\",\"mode\":\"rpf9_offline\"",
                );
                line.push_str(&format!(
                    ",\"archives_scanned\":{},\"resources_decoded\":{},\"entries\":{},\"collisions_filtered\":{},\"cpu_chunks\":{},\"bvh_facts\":{},\"bvh_bytes_skipped\":{},\"raw_bytes\":{},\"file_bytes\":{},\"codec\":",
                    rep.archives_scanned,
                    rep.resources_decoded,
                    rep.gpu_chunks_baked,
                    rep.gpu_collisions_filtered,
                    rep.cpu_chunks_baked,
                    rep.bvh_facts_extracted,
                    rep.bvh_bytes_skipped,
                    rep.gpu_raw_bytes.saturating_add(rep.cpu_raw_bytes),
                    total_bytes,
                ));
                push_json_string(&mut line, rep.gpu_effective_codec.as_str());
                line.push_str(",\"message\":\"ok\"}");
                write_line(out, &line);
                0
            }
            Err(err) => {
                let mut line =
                    String::from("{\"event\":\"error\",\"phase\":\"bake_pieces\",\"message\":");
                push_json_string(&mut line, &err.to_string());
                line.push('}');
                write_line(out, &line);
                1
            }
        };
    }

    let Some(ref source_dir) = args.source_dir else {
        write_line(
            out,
            "{\"event\":\"error\",\"phase\":\"bake_pieces\",\"message\":\"provide --source-dir <DIR> or --rpf-offline --game-dir <DIR>\"}",
        );
        return 1;
    };
    let pack_name = match validate_pgpc_pack_name(&args.pack_name) {
        Ok(name) => name,
        Err(err) => {
            let mut line =
                String::from("{\"event\":\"error\",\"phase\":\"bake_pieces\",\"message\":");
            push_json_string(&mut line, &err.to_string());
            line.push('}');
            write_line(out, &line);
            return 1;
        }
    };
    let inputs = match load_piece_inputs_from_dir(source_dir, None) {
        Ok(v) => v,
        Err(err) => {
            let mut line =
                String::from("{\"event\":\"error\",\"phase\":\"bake_pieces\",\"message\":");
            push_json_string(&mut line, &err.to_string());
            line.push('}');
            write_line(out, &line);
            return 1;
        }
    };
    if inputs.is_empty() {
        let mut line = String::from(
            "{\"event\":\"pieces_complete\",\"phase\":\"done\",\"entries\":0,\"file_bytes\":0,\"codec\":",
        );
        push_json_string(&mut line, pcodec.as_str());
        line.push_str(",\"message\":\"no_piece_inputs\"}");
        write_line(out, &line);
        return 0;
    }
    let out_path = pdir.join(pack_name);
    let digest = *blake3::hash(source_dir.to_string_lossy().as_bytes()).as_bytes();
    match bake_piece_pack(&inputs, &out_path, pcodec, level, digest, None) {
        Ok(rep) => {
            let mut line = String::with_capacity(220);
            line.push_str("{\"event\":\"pieces_complete\",\"phase\":\"done\"");
            line.push_str(&format!(
                ",\"entries\":{},\"deduplicated\":{},\"raw_bytes\":{},\"file_bytes\":{},\"codec\":",
                rep.entry_count, rep.deduplicated_count, rep.raw_bytes, rep.file_bytes,
            ));
            push_json_string(&mut line, rep.effective_codec.as_str());
            line.push_str(",\"path\":");
            push_json_string(&mut line, &rep.path.to_string_lossy());
            line.push_str(",\"message\":\"ok\"}");
            write_line(out, &line);
            0
        }
        Err(err) => {
            let mut line =
                String::from("{\"event\":\"error\",\"phase\":\"bake_pieces\",\"message\":");
            push_json_string(&mut line, &err.to_string());
            line.push('}');
            write_line(out, &line);
            1
        }
    }
}

/// Executes `pegasus hyperion verify-pieces` against `out`.
pub fn execute_verify_pieces_with_writer(args: &VerifyPiecesArgs, out: &mut impl Write) -> i32 {
    let pdir = match resolve_pieces_dir(args.pieces_dir.as_deref(), false) {
        Ok(d) => d,
        Err(err) => {
            write_line(
                out,
                &format_pieces_verify_json(
                    &PiecesDirectoryVerifyReport {
                        errors: vec![err.to_string()],
                        ..Default::default()
                    },
                    &err.to_string(),
                ),
            );
            return 1;
        }
    };
    let rep = verify_installed_pieces(&pdir);
    let msg = pieces_verdict(&rep);
    write_line(out, &format_pieces_verify_json(&rep, msg));
    if rep.is_healthy() { 0 } else { 2 }
}

/// Executes `pegasus hyperion clean-pieces` against `out`.
pub fn execute_clean_pieces_with_writer(args: &CleanPiecesArgs, out: &mut impl Write) -> i32 {
    let pdir = match resolve_pieces_dir(args.pieces_dir.as_deref(), false) {
        Ok(d) => d,
        Err(err) => {
            let mut line =
                String::from("{\"event\":\"error\",\"phase\":\"clean_pieces\",\"message\":");
            push_json_string(&mut line, &err.to_string());
            line.push('}');
            write_line(out, &line);
            return 1;
        }
    };
    match clean_pieces_dir(&pdir) {
        Ok((files, freed)) => {
            write_line(
                out,
                &format!(
                    "{{\"event\":\"pieces_cleaned\",\"phase\":\"done\",\"files_removed\":{files},\"bytes_freed\":{freed},\"message\":\"ok\"}}"
                ),
            );
            0
        }
        Err(err) => {
            let mut line =
                String::from("{\"event\":\"error\",\"phase\":\"clean_pieces\",\"message\":");
            push_json_string(&mut line, &err.to_string());
            line.push('}');
            write_line(out, &line);
            1
        }
    }
}

/// Executes `pegasus hyperion status` against `out`.
pub fn execute_status_with_writer(args: &HyperionStatusArgs, out: &mut impl Write) -> i32 {
    let codec = PgtxCodec::from(args.codec);
    let pcodec = PgpcCodec::from_pgtx_preference(codec);
    let scope = BakeScope::from(args.scope);
    let ds = probe_ds_codec_support();
    let dstorage_gpu = ds.dll_present && (ds.gdeflate || ds.zstd);

    let pdir = resolve_pieces_dir(args.pieces_dir.as_deref(), false).ok();
    let pstore = pdir
        .as_deref()
        .and_then(|d| PiecePackStore::open_optional(d).ok())
        .unwrap_or_else(PiecePackStore::empty);
    let captures_dir = pdir.as_deref().map(|d| d.join("captures"));
    let (staged, covered) = captures_dir
        .as_deref()
        .map(|dir| pstore.capture_coverage(dir))
        .unwrap_or_default();
    let verification_failed = pdir.as_ref().is_some_and(|dir| {
        dir.join(pegasus_hyperion::pieces::PIECES_VERIFICATION_FAILED)
            .try_exists()
            .unwrap_or(true)
    });
    let learning_enabled = pdir
        .as_ref()
        .is_some_and(|dir| dir.join(LEARNING_MARKER).is_file());
    let geometry_state = if verification_failed || !pstore.corrupt_files().is_empty() {
        "failed"
    } else if staged.file_count > covered {
        if pstore.total_entries() > 0 {
            "partial"
        } else {
            "pending"
        }
    } else if pstore.total_entries() > 0 {
        "present"
    } else if learning_enabled {
        "waiting"
    } else {
        "empty"
    };
    let pest = pstore.staged_estimate(pcodec, staged, covered);

    let tex_ready = if let Ok(cfg) = pegasus_core::Config::load() {
        let gdir = args.game_dir.clone().or(cfg.game_dir);
        let odir = args
            .out_dir
            .clone()
            .unwrap_or_else(|| cfg.cache_dir.join("hyperion").join("packs"));
        gdir.as_deref()
            .and_then(|g| verify_directory_filtered(g, &odir, scope, None).ok())
    } else {
        None
    };

    let (tex_valid, tex_total, tex_bytes) = tex_ready.as_ref().map_or((0, 0, 0), |r| {
        (r.valid_up_to_date, r.archives_total, r.total_pack_bytes)
    });

    let mut line = String::with_capacity(320);
    line.push_str("{\"event\":\"status\",\"phase\":\"done\"");
    line.push_str(&format!(
        ",\"dstorage_gpu\":{dstorage_gpu},\"textures_ready\":{tex_valid},\"textures_total\":{tex_total},\
         \"textures_bytes\":{tex_bytes},\"pieces_packs\":{},\"pieces_entries\":{},\
         \"pieces_bytes\":{},\"pieces_corrupt\":{},\"pieces_verification_failed\":{verification_failed},\"pieces_estimated_bytes\":{},\
         \"pieces_additional_bytes\":{},\"captures_staged\":{},\"captures_covered\":{},\"pieces_codec\":",
        pstore.pack_count(),
        pstore.total_entries(),
        pstore.total_bytes(),
        pstore.corrupt_files().len(),
        pest.estimated_pack_bytes,
        pest.additional_bytes_needed,
        staged.file_count,
        covered,
    ));
    push_json_string(&mut line, pcodec.as_str());
    line.push_str(&format!(
        r#","learning_enabled":{learning_enabled},"geometry_state":"{geometry_state}""#
    ));
    line.push_str(",\"message\":\"ok\"}");
    write_line(out, &line);
    0
}

/// Top-level entry point invoked by `pegasus hyperion <subcommand>`.
pub fn run_hyperion(args: HyperionArgs) -> i32 {
    let mut stdout = io::stdout().lock();
    match args.command {
        HyperionCommand::Bake(bake_args) => {
            drop(stdout);
            run(bake_args)
        }
        HyperionCommand::Verify(mut verify_args) => {
            verify_args.check = true;
            drop(stdout);
            run(verify_args)
        }
        HyperionCommand::Learning { mode, pieces_dir } => change_learning(
            pieces_dir.as_deref(),
            matches!(mode, LearningMode::On),
            &mut stdout,
        ),
        HyperionCommand::Status(status_args) => {
            execute_status_with_writer(&status_args, &mut stdout)
        }
        HyperionCommand::BakePieces(bp_args) => {
            execute_bake_pieces_with_writer(&bp_args, &mut stdout)
        }
        HyperionCommand::VerifyPieces(vp_args) => {
            execute_verify_pieces_with_writer(&vp_args, &mut stdout)
        }
        HyperionCommand::CleanPieces(cp_args) => {
            execute_clean_pieces_with_writer(&cp_args, &mut stdout)
        }
    }
}

/// Top-level entry point invoked by `pegasus bake-packs`.
pub fn run(args: BakePacksArgs) -> i32 {
    let control = BakeControl::new();
    if !args.check && !args.clean {
        spawn_stdin_control_thread(Arc::clone(&control));
    }
    let mut stdout = io::stdout().lock();
    execute_with_writer(&args, &control, &mut stdout)
}

#[cfg(test)]
mod hyperion_cli_tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use pegasus_hyperion::{BakeTextureInput, SourceEncoding, write_synthetic_bundle};

    use super::*;

    #[test]
    fn bake_check_resume_and_clean_emit_valid_ndjson_and_expected_exit_codes() {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "pegasus-hyperion-cli-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let game_dir = root.join("game");
        let out_dir = root.join("packs");
        fs::create_dir_all(&game_dir).unwrap();

        let input = BakeTextureInput {
            entry_hash: 0xABCD_1234,
            mip_level: 0,
            array_slice: 0,
            dxgi_format: 71, // BC1_UNORM
            width: 32,
            height: 32,
            depth: 1,
            src_row_pitch: 0,
            encoding: SourceEncoding::LinearRaw,
            raw_bytes: vec![0x7E; (32 / 4) * (32 / 4) * 8],
        };
        write_synthetic_bundle(&game_dir.join("city_a.ptxs"), &[input]).unwrap();

        let ctrl = BakeControl::new();

        // 1. --check before baking returns exit code 2 (incomplete).
        let check_args = BakePacksArgs {
            game_dir: Some(game_dir.clone()),
            out_dir: Some(out_dir.clone()),
            check: true,
            resume: false,
            codec: CodecArg::Uncompressed,
            scope: ScopeArg::All,
            level: LevelArg::Default,
            archive_filter: None,
            clean: false,
            jobs: Some(2),
            include_pieces: false,
            pieces_dir: None,
            pieces_source_dir: None,
            rpf_offline: false,
        };
        let mut buf = Vec::new();
        assert_eq!(execute_with_writer(&check_args, &ctrl, &mut buf), 2);
        let out_str = String::from_utf8(buf).unwrap();
        assert!(out_str.contains("\"event\":\"checked\""));
        assert!(out_str.contains("\"ready\":false"));
        assert!(out_str.contains("\"codec\":\"uncompressed\""));
        assert!(out_str.contains("\"scope\":\"all\""));
        assert!(out_str.contains("\"dstorage_gpu\":"));

        // 2. Full bake succeeds with exit code 0 and emits NDJSON progress + complete lines.
        let bake_args = BakePacksArgs {
            check: false,
            resume: true,
            ..check_args.clone()
        };
        let mut bake_buf = Vec::new();
        assert_eq!(execute_with_writer(&bake_args, &ctrl, &mut bake_buf), 0);
        let bake_str = String::from_utf8(bake_buf).unwrap();
        assert!(
            bake_str
                .lines()
                .any(|l| l.contains("\"event\":\"progress\""))
        );
        assert!(
            bake_str
                .lines()
                .any(|l| l.contains("\"event\":\"complete\""))
        );
        assert!(bake_str.contains("\"skipped_unsupported\":0"));

        // 3. --check after baking returns exit code 0 (ready=true).
        let mut ok_buf = Vec::new();
        assert_eq!(execute_with_writer(&check_args, &ctrl, &mut ok_buf), 0);
        let ok_str = String::from_utf8(ok_buf).unwrap();
        assert!(ok_str.contains("\"ready\":true"));

        // 4. --resume skips the verified archive cleanly (skipped: 1).
        let mut res_buf = Vec::new();
        assert_eq!(execute_with_writer(&bake_args, &ctrl, &mut res_buf), 0);
        let res_str = String::from_utf8(res_buf).unwrap();
        assert!(res_str.contains("\"skipped\":1"));

        // 5. --clean refuses if an unexpected foreign file exists in out_dir!
        let foreign = out_dir.join("do_not_delete.txt");
        fs::write(&foreign, b"important").unwrap();
        let clean_args = BakePacksArgs {
            clean: true,
            check: false,
            ..check_args.clone()
        };
        let mut bad_clean = Vec::new();
        assert_eq!(execute_with_writer(&clean_args, &ctrl, &mut bad_clean), 1);
        assert!(foreign.exists());
        fs::remove_file(&foreign).unwrap();

        // 6. --clean succeeds once only Hyperion .pgtx + manifest exist.
        let mut ok_clean = Vec::new();
        assert_eq!(execute_with_writer(&clean_args, &ctrl, &mut ok_clean), 0);
        let clean_str = String::from_utf8(ok_clean).unwrap();
        assert!(clean_str.contains("\"event\":\"cleaned\""));
        assert!(!out_dir.join(MANIFEST_FILENAME).exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn geometry_learning_cli_needs_no_game_or_environment_options() {
        use clap::Parser;
        // Even with PEGASUS_HYPERION_PACKS_DIR set, learning belongs under the runtime cache.
        let cache = pegasus_core::Config::load().unwrap().cache_dir;
        assert_eq!(
            resolve_pieces_dir(None, false)
                .unwrap()
                .join(LEARNING_MARKER),
            cache.join("hyperion/pieces/learn.enabled")
        );
        for value in ["on", "off"] {
            assert!(crate::Cli::try_parse_from(["pegasus", "hyperion", "learning", value]).is_ok());
        }
        assert!(crate::Cli::try_parse_from(["pegasus", "hyperion", "learning"]).is_err());
    }

    #[test]
    fn missing_codec_is_incomplete_in_pieces_verification_json() {
        let report = PiecesDirectoryVerifyReport {
            packs_total: 1,
            total_entries: 2,
            verified_entries: 1,
            ..Default::default()
        };
        let line = format_pieces_verify_json(&report, pieces_verdict(&report));
        assert!(line.contains("missing_codec"));
        assert!(line.contains("\"healthy\":false"));
        assert!(line.contains("\"unverified_entries\":1"));
    }

    #[test]
    fn hyperion_pieces_cli_bake_verify_status_and_clean_roundtrip() {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "pegasus-hyperion-pieces-cli-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let src_dir = root.join("captured_raw");
        let pieces_dir = root.join("pieces");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(src_dir.join("piece_0001_bind01.bin"), vec![0x42u8; 4096]).unwrap();
        fs::write(src_dir.join("piece_0002_bind02.bin"), vec![0x99u8; 2048]).unwrap();

        // 1. bake-pieces creates a verified `.pgpc` pack cleanly.
        let mut bake_out = Vec::new();
        let rc = execute_bake_pieces_with_writer(
            &BakePiecesArgs {
                source_dir: Some(src_dir.clone()),
                game_dir: None,
                rpf_offline: false,
                archive_filter: None,
                max_archives: None,
                pieces_dir: Some(pieces_dir.clone()),
                pack_name: "geometry_pieces.pgpc".into(),
                codec: PieceCodecArg::Raw,
                level: LevelArg::Default,
            },
            &mut bake_out,
        );
        assert_eq!(rc, 0);
        let bake_str = String::from_utf8(bake_out).unwrap();
        assert!(bake_str.contains("\"event\":\"pieces_complete\""));
        assert!(bake_str.contains("\"entries\":2"));

        // 2. verify-pieces validates headers + full BLAKE3 payloads (exit 0).
        let mut ver_out = Vec::new();
        assert_eq!(
            execute_verify_pieces_with_writer(
                &VerifyPiecesArgs {
                    pieces_dir: Some(pieces_dir.clone()),
                },
                &mut ver_out,
            ),
            0
        );
        let ver_str = String::from_utf8(ver_out).unwrap();
        assert!(ver_str.contains("\"event\":\"pieces_verified\""));
        assert!(ver_str.contains("\"healthy\":true"));
        assert!(ver_str.contains("\"verified_entries\":2"));

        // Flip a payload byte without changing any index entries.
        let pack = pieces_dir.join("geometry_pieces.pgpc");
        let marker = pieces_dir.join(".pgpc-verification-failed");
        let original = fs::read(&pack).unwrap();
        let mut damaged = original.clone();
        let payload = damaged
            .windows(4096)
            .position(|w| w == [0x42; 4096])
            .unwrap();
        damaged[payload] ^= 1;
        let args = VerifyPiecesArgs {
            pieces_dir: Some(pieces_dir.clone()),
        };
        fs::write(&pack, damaged).unwrap();
        assert_ne!(execute_verify_pieces_with_writer(&args, &mut Vec::new()), 0);
        let failed = marker.exists();
        fs::write(&pack, original).unwrap();
        assert_eq!(execute_verify_pieces_with_writer(&args, &mut Vec::new()), 0);
        assert!(!marker.exists());
        assert!(failed, "payload failure must survive an index-only scan");

        // 3. status reports live pack count & estimate.
        let mut st_out = Vec::new();
        assert_eq!(
            execute_status_with_writer(
                &HyperionStatusArgs {
                    game_dir: Some(root.join("game")),
                    out_dir: Some(root.join("packs")),
                    pieces_dir: Some(pieces_dir.clone()),
                    codec: CodecArg::Zstd,
                    scope: ScopeArg::All,
                },
                &mut st_out,
            ),
            0
        );
        let st_str = String::from_utf8(st_out).unwrap();
        assert!(st_str.contains("\"event\":\"status\""));
        assert!(st_str.contains("\"pieces_packs\":1"));
        assert!(st_str.contains("\"pieces_entries\":2"));
        assert!(st_str.contains("\"captures_staged\":0"));
        assert!(st_str.contains("\"captures_covered\":0"));

        // 4. clean-pieces safely deletes only `.pgpc` files.
        let mut cl_out = Vec::new();
        assert_eq!(
            execute_clean_pieces_with_writer(
                &CleanPiecesArgs {
                    pieces_dir: Some(pieces_dir.clone()),
                },
                &mut cl_out,
            ),
            0
        );
        let cl_str = String::from_utf8(cl_out).unwrap();
        assert!(cl_str.contains("\"event\":\"pieces_cleaned\""));
        assert!(cl_str.contains("\"files_removed\":1"));

        // 5. `--include-pieces` emits `pieces_skipped` when `<pieces_dir>/captures` is absent,
        //    and auto-bakes `<pieces_dir>/captures` emitting `pieces_baked` + `pieces_verified`!
        let game_dir = root.join("game");
        let packs_dir = root.join("packs");
        fs::create_dir_all(&game_dir).unwrap();
        let tex_in = BakeTextureInput {
            entry_hash: 0x1122_3344,
            mip_level: 0,
            array_slice: 0,
            dxgi_format: 71,
            width: 16,
            height: 16,
            depth: 1,
            src_row_pitch: 0,
            encoding: SourceEncoding::LinearRaw,
            raw_bytes: vec![0x55; 16 * 8],
        };
        write_synthetic_bundle(&game_dir.join("mini.ptxs"), &[tex_in]).unwrap();
        let ctrl = BakeControl::new();
        let inc_args = BakePacksArgs {
            game_dir: Some(game_dir),
            out_dir: Some(packs_dir),
            check: false,
            resume: true,
            codec: CodecArg::Uncompressed,
            scope: ScopeArg::All,
            level: LevelArg::Default,
            archive_filter: None,
            clean: false,
            jobs: Some(2),
            include_pieces: true,
            pieces_dir: Some(pieces_dir.clone()),
            pieces_source_dir: None,
            rpf_offline: false,
        };
        // A texture-only run leaves learning off. Resuming a complete set must still arm it.
        let learning = pieces_dir.join("learn.enabled");
        let mut textures = inc_args.clone();
        textures.include_pieces = false;
        assert_eq!(execute_with_writer(&textures, &ctrl, &mut Vec::new()), 0);
        assert!(!learning.exists());
        let mut check = inc_args.clone();
        check.check = true;
        assert_eq!(execute_with_writer(&check, &ctrl, &mut Vec::new()), 0);
        assert!(!learning.exists());
        // Cancel synchronously on the verification event, before the marker commit.
        struct CancelOnVerify<'a>(&'a BakeControl, Vec<u8>);
        impl Write for CancelOnVerify<'_> {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.1.extend_from_slice(bytes);
                if String::from_utf8_lossy(&self.1).contains(r#""event":"pieces_verified""#) {
                    self.0.cancel();
                }
                Ok(bytes.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let cancel = BakeControl::new();
        let mut sink = CancelOnVerify(&cancel, Vec::new());
        let cancelled = execute_with_writer(&inc_args, &cancel, &mut sink);
        let armed_after_cancel = learning.exists();

        let mut skip_out = Vec::new();
        assert_eq!(execute_with_writer(&inc_args, &ctrl, &mut skip_out), 0);
        let skip_str = String::from_utf8(skip_out).unwrap();
        assert!(skip_str.contains("\"event\":\"pieces_skipped\""));
        assert!(skip_str.contains("\"event\":\"pieces_verified\""));

        assert!(
            learning.is_file(),
            "combined resume must arm session learning"
        );
        assert!(skip_str.contains(r#""learning_enabled":true"#));
        assert!(skip_str.contains(r#""geometry_state":"waiting""#));
        let cap_dir = pieces_dir.join("captures");
        fs::create_dir_all(&cap_dir).unwrap();
        fs::write(cap_dir.join("mesh_01_bind01.bin"), vec![0x77u8; 4096]).unwrap();
        let mut baked_out = Vec::new();
        assert_eq!(execute_with_writer(&inc_args, &ctrl, &mut baked_out), 0);
        let baked_str = String::from_utf8(baked_out).unwrap();
        assert!(baked_str.contains("\"event\":\"pieces_baked\""));
        assert!(baked_str.contains("\"event\":\"pieces_verified\""));
        assert!(pieces_dir.join("geometry_pieces.pgpc").is_file());

        let status = || {
            let mut out = Vec::new();
            assert_eq!(
                execute_status_with_writer(
                    &HyperionStatusArgs {
                        game_dir: inc_args.game_dir.clone(),
                        out_dir: inc_args.out_dir.clone(),
                        pieces_dir: Some(pieces_dir.clone()),
                        codec: CodecArg::Uncompressed,
                        scope: ScopeArg::All,
                    },
                    &mut out
                ),
                0
            );
            String::from_utf8(out).unwrap()
        };
        assert!(status().contains(r#""geometry_state":"present""#));
        fs::write(cap_dir.join("mesh_02_bind01.bin"), [0x44; 128]).unwrap();
        assert!(status().contains(r#""geometry_state":"partial""#));
        for enabled in [false, false, true, true] {
            assert_eq!(
                change_learning(Some(&pieces_dir), enabled, &mut Vec::new()),
                0
            );
            assert_eq!(learning.exists(), enabled);
            assert!(status().contains(&format!(r#""learning_enabled":{enabled}"#)));
            assert!(pieces_dir.join("geometry_pieces.pgpc").is_file());
        }

        // `clean_pieces_dir` removes baked `.pgpc` pack while preserving regular `captures/`.
        fs::write(&marker, []).unwrap();
        let (removed_p, _) = clean_pieces_dir(&pieces_dir).unwrap();
        let stale_failure = marker.exists();
        assert_eq!(removed_p, 1);
        assert!(learning.is_file());
        assert!(cap_dir.join("mesh_01_bind01.bin").is_file());
        let pending = status().contains(r#""geometry_state":"pending""#);
        fs::write(&learning, b"foreign").unwrap();
        assert_ne!(
            change_learning(Some(&pieces_dir), false, &mut Vec::new()),
            0
        );
        assert_eq!(fs::read(learning).unwrap(), b"foreign");

        let _ = fs::remove_dir_all(&root);
        assert!(cancel.is_cancelled());
        assert_eq!(
            (cancelled, armed_after_cancel, stale_failure),
            (4, false, false)
        );
        let events = String::from_utf8(sink.1).unwrap();
        assert!(events.contains(r#""event":"cancelled""#));
        assert!(!events.contains("pieces_learning") && !events.contains(r#""event":"complete""#));
        assert!(pending);
    }

    #[test]
    fn bake_pieces_rejects_path_traversal_and_clean_rejects_windows_ntfs_junctions() {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "pegasus-hyperion-safety-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let src_dir = root.join("src");
        let pieces_dir = root.join("pieces");
        let target_dir = root.join("precious_target");
        fs::create_dir_all(&src_dir).unwrap();
        fs::create_dir_all(&pieces_dir).unwrap();
        fs::create_dir_all(&target_dir).unwrap();
        fs::write(src_dir.join("mesh_bind01.bin"), vec![0x33u8; 2048]).unwrap();
        let target_pack = target_dir.join("do_not_touch.pgpc");
        fs::write(&target_pack, b"precious").unwrap();

        // 1. Path traversal & invalid pack names rejected cleanly before any disk write.
        for bad_name in [
            "../evil.pgpc",
            "..\\evil.pgpc",
            "sub/evil.pgpc",
            "sub\\evil.pgpc",
            "C:\\evil.pgpc",
            "evil.txt",
            ".pgpc",
            "",
        ] {
            let mut out = Vec::new();
            let rc = execute_bake_pieces_with_writer(
                &BakePiecesArgs {
                    source_dir: Some(src_dir.clone()),
                    game_dir: None,
                    rpf_offline: false,
                    archive_filter: None,
                    max_archives: None,
                    pieces_dir: Some(pieces_dir.clone()),
                    pack_name: bad_name.into(),
                    codec: PieceCodecArg::Raw,
                    level: LevelArg::Default,
                },
                &mut out,
            );
            assert_eq!(rc, 1, "expected rejection for pack_name={bad_name:?}");
            let s = String::from_utf8(out).unwrap();
            assert!(s.contains("\"event\":\"error\""));
        }
        assert!(!root.join("evil.pgpc").exists());

        // 2. Real Windows NTFS junction (`mklink /J`) must be rejected by both `clean_pieces_dir`
        //    and `clean_packs_dir` without deleting anything inside `target_dir`!
        #[cfg(windows)]
        {
            let junction_pieces = root.join("junction_pieces");
            let status = std::process::Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    &junction_pieces.to_string_lossy(),
                    &target_dir.to_string_lossy(),
                ])
                .output();
            if let Ok(out) = status
                && out.status.success()
            {
                assert!(clean_pieces_dir(&junction_pieces).is_err());
                assert!(clean_packs_dir(&junction_pieces).is_err());
                assert!(
                    target_pack.exists(),
                    "target file behind NTFS junction must NEVER be deleted"
                );
                // Also test child NTFS junction named `captures` inside regular `pieces_dir`!
                let child_junc = pieces_dir.join("captures");
                let child_out = std::process::Command::new("cmd")
                    .args([
                        "/C",
                        "mklink",
                        "/J",
                        &child_junc.to_string_lossy(),
                        &target_dir.to_string_lossy(),
                    ])
                    .output();
                if let Ok(co) = child_out
                    && co.status.success()
                {
                    assert!(
                        clean_pieces_dir(&pieces_dir).is_err(),
                        "junction child even named captures must be rejected"
                    );
                    let _ = fs::remove_dir(&child_junc);
                }
                let nested = junction_pieces.join("hyperion/pieces");
                let actual = target_dir.join("hyperion/pieces");
                let start = change_learning(Some(&nested), true, &mut Vec::new());
                let redirected = actual.exists();
                fs::create_dir_all(&actual).unwrap();
                let marker = actual.join(LEARNING_MARKER);
                fs::write(&marker, []).unwrap();
                let stop = change_learning(Some(&nested), false, &mut Vec::new());
                let preserved = marker.exists();
                let rejected = clean_pieces_dir(&nested).is_err();
                fs::remove_dir(&junction_pieces).unwrap();
                assert_eq!(
                    (start, redirected, stop, preserved, rejected),
                    (1, false, 1, true, true)
                );
            } else {
                eprintln!("NTFS junction checks skipped: could not create the test junction");
            }
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn offline_rpf9_cli_bake_pieces_verify_and_clean_roundtrip() {
        use pegasus_hyperion::{SyntheticRpf9Resource, write_synthetic_rpf9};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "pegasus-hyperion-rpf9-cli-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let game_dir = root.join("game");
        let pieces_dir = root.join("pieces");
        fs::create_dir_all(&game_dir).unwrap();

        let gpu_mesh: Vec<u8> = (0..16_384).map(|i| ((i * 23) & 0xFF) as u8).collect();
        let cpu_data: Vec<u8> = (0..8192).map(|i| ((i / 8) & 0xFF) as u8).collect();
        let mut bvh_gpu = vec![0x11u8; 8192];
        bvh_gpu[0x100..0x104].copy_from_slice(&0x8102_0006u32.to_le_bytes());
        bvh_gpu[0x10C..0x110].copy_from_slice(&0x0000_0400u32.to_le_bytes());
        bvh_gpu[0x134..0x138].copy_from_slice(&0x0000_0800u32.to_le_bytes());

        write_synthetic_rpf9(
            &game_dir.join("test_world.rpf"),
            &[
                SyntheticRpf9Resource {
                    entry_hash: 0x1001,
                    resource_version: 0x02,
                    cpu_chunks: vec![cpu_data],
                    gpu_chunks: vec![gpu_mesh],
                },
                SyntheticRpf9Resource {
                    entry_hash: 0x2002,
                    resource_version: 0x0F,
                    cpu_chunks: vec![0u8; 0xD0]
                        .into_iter()
                        .collect::<Vec<_>>()
                        .chunks(0xD0)
                        .map(<[u8]>::to_vec)
                        .collect(),
                    gpu_chunks: vec![bvh_gpu],
                },
            ],
        )
        .unwrap();

        let mut bake_out = Vec::new();
        let rc = execute_bake_pieces_with_writer(
            &BakePiecesArgs {
                source_dir: None,
                game_dir: Some(game_dir),
                rpf_offline: true,
                archive_filter: None,
                max_archives: None,
                pieces_dir: Some(pieces_dir.clone()),
                pack_name: "geometry_pieces.pgpc".into(),
                codec: PieceCodecArg::Raw,
                level: LevelArg::Default,
            },
            &mut bake_out,
        );
        assert_eq!(rc, 0);
        let bake_str = String::from_utf8(bake_out).unwrap();
        assert!(bake_str.contains("\"mode\":\"rpf9_offline\""));
        assert!(bake_str.contains("\"entries\":1"));
        assert!(bake_str.contains("\"cpu_chunks\":2"));
        assert!(bake_str.contains("\"bvh_facts\":1"));
        assert!(bake_str.contains("\"bvh_bytes_skipped\":8192"));

        // verify-pieces validates `.pgpc`, `.pglz`, and `.pgbf` cleanly!
        let mut ver_out = Vec::new();
        assert_eq!(
            execute_verify_pieces_with_writer(
                &VerifyPiecesArgs {
                    pieces_dir: Some(pieces_dir.clone()),
                },
                &mut ver_out,
            ),
            0
        );
        assert!(
            String::from_utf8(ver_out)
                .unwrap()
                .contains("\"healthy\":true")
        );

        // clean-pieces removes all 3 companion artifacts cleanly!
        let mut cl_out = Vec::new();
        assert_eq!(
            execute_clean_pieces_with_writer(
                &CleanPiecesArgs {
                    pieces_dir: Some(pieces_dir.clone()),
                },
                &mut cl_out,
            ),
            0
        );
        assert!(
            String::from_utf8(cl_out)
                .unwrap()
                .contains("\"files_removed\":3")
        );

        let _ = fs::remove_dir_all(&root);
    }
}
