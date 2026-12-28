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

use clap::{Args, ValueEnum};
use pegasus_hyperion::manifest::{MANIFEST_FILENAME, push_json_string};
use pegasus_hyperion::{
    BakeConfig, BakeControl, BakePhase, BakeProgressEvent, BakeScope, CompressionLevel,
    HyperionError, PgtxCodec, VerifyReport, bake_directory, probe_ds_codec_support,
    verify_directory_filtered,
};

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
    if meta.file_type().is_symlink() || !meta.is_dir() {
        anyhow::bail!(
            "refusing --clean on {}: path is not a regular directory",
            out_dir.display()
        );
    }

    let mut targets: Vec<(PathBuf, u64)> = Vec::new();
    let mut saw_hyperion_artifact = false;

    for entry_res in fs::read_dir(out_dir)? {
        let entry = entry_res?;
        let path = entry.path();
        let ft = entry.file_type()?;
        if ft.is_symlink() || ft.is_dir() {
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
            let len = entry.metadata().map(|m| m.len()).unwrap_or(0);
            targets.push((path, len));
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
            Ok((files, freed)) => {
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
        return run_check(
            &game_dir,
            &out_dir,
            codec,
            scope,
            args.archive_filter.as_deref(),
            dstorage_gpu,
            out,
        );
    }

    let jobs = args
        .jobs
        .map(usize::from)
        .unwrap_or_else(BakeConfig::default_jobs);
    let config = BakeConfig {
        game_dir,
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

    match result {
        Ok(report) => {
            write_line(
                out,
                &format_progress_json_line(
                    "complete",
                    BakePhase::Done.as_str(),
                    report.archives_total,
                    report.archives_total,
                    report.textures_baked,
                    report.textures_baked,
                    report.bytes_written,
                    report.archives_skipped,
                    report.skipped_unsupported,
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
        Err(HyperionError::Cancelled) => {
            write_line(
                out,
                &format_progress_json_line(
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
                ),
            );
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
}
