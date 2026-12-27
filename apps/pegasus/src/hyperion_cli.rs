//! `pegasus bake-packs`: Clean-room optional native PC texture pack (`.pgtx`)
//! baker & verifier CLI emitting structured JSON Lines (NDJSON) progress on stdout.
//!
//! Supports cooperative stdin control commands (`pause`, `resume`, `cancel`)
//! matching `pegasus prepare` so the native Launcher can drive pause/resume/cancel
//! seamlessly without terminating mid-write.

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::{Args, ValueEnum};
use pegasus_hyperion::manifest::push_json_string;
use pegasus_hyperion::{
    BakeConfig, BakeControl, BakePhase, BakeProgressEvent, HyperionError, PgtxCodec, VerifyReport,
    bake_directory, verify_directory,
};

/// Compression codec selector exposed by `pegasus bake-packs --codec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CodecArg {
    /// Ready-to-DMA raw PC BCn/linear layout (fastest runtime GPU load, zero decode cost).
    Uncompressed,
    /// RFC 1950 zlib compression via SIMD `zlib-rs` (smaller disk footprint).
    Zlib,
    /// DirectStorage GPU GDeflate stream (requires pre-encoded GDeflate inputs).
    Gdeflate,
}

impl From<CodecArg> for PgtxCodec {
    fn from(value: CodecArg) -> Self {
        match value {
            CodecArg::Uncompressed => Self::Uncompressed,
            CodecArg::Zlib => Self::Zlib,
            CodecArg::Gdeflate => Self::GDeflate,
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
    /// Target `.pgtx` payload codec (`uncompressed`, `zlib`, `gdeflate`).
    #[arg(long = "codec", value_enum, default_value_t = CodecArg::Uncompressed)]
    pub codec: CodecArg,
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
    paused: bool,
    current_archive: &str,
    message: &str,
) -> String {
    let mut line = String::with_capacity(220);
    line.push_str("{\"event\":");
    push_json_string(&mut line, event);
    line.push_str(",\"phase\":");
    push_json_string(&mut line, phase);
    line.push_str(&format!(
        ",\"archives_done\":{archives_done},\"archives_total\":{archives_total},\
         \"textures_done\":{textures_done},\"textures_total\":{textures_total},\
         \"bytes_written\":{bytes_written},\"skipped\":{skipped},\"paused\":{paused},\
         \"current_archive\":"
    ));
    push_json_string(&mut line, current_archive);
    line.push_str(",\"message\":");
    push_json_string(&mut line, message);
    line.push('}');
    line
}

/// Formats one structured NDJSON verification result line for `--check`.
#[must_use]
pub fn format_check_json_line(report: &VerifyReport, message: &str) -> String {
    let mut line = String::with_capacity(240);
    line.push_str("{\"event\":\"checked\",\"phase\":\"verify\"");
    line.push_str(&format!(
        ",\"archives_done\":{},\"archives_total\":{},\
         \"textures_done\":{},\"textures_total\":{},\
         \"bytes_written\":{},\"skipped\":0,\"paused\":false,\
         \"ready\":{},\"missing_or_stale\":{},\"corrupt\":{},\
         \"current_archive\":\"\",\"message\":",
        report.valid_up_to_date,
        report.archives_total,
        report.total_entries,
        report.total_entries,
        report.total_pack_bytes,
        report.all_ready(),
        report.missing_or_stale,
        report.corrupt_packs,
    ));
    push_json_string(&mut line, message);
    line.push('}');
    line
}

fn resolve_dirs(args: &BakePacksArgs) -> anyhow::Result<(PathBuf, PathBuf)> {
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
        None => cfg.cache_subdir("hyperion/packs")?,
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

/// Executes `pegasus bake-packs` against explicit I/O streams (used by CLI entry point and tests).
pub fn execute_with_writer(
    args: &BakePacksArgs,
    control: &Arc<BakeControl>,
    out: &mut impl Write,
) -> i32 {
    let (game_dir, out_dir) = match resolve_dirs(args) {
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
                    false,
                    "",
                    &err.to_string(),
                ),
            );
            return 1;
        }
    };

    if args.check {
        return run_check(&game_dir, &out_dir, out);
    }

    let jobs = args
        .jobs
        .map(usize::from)
        .unwrap_or_else(BakeConfig::default_jobs);
    let config = BakeConfig {
        game_dir,
        out_dir,
        codec: PgtxCodec::from(args.codec),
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
            ev.paused,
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
                    false,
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
                    false,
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
                    false,
                    "",
                    &err.to_string(),
                ),
            );
            1
        }
    }
}

fn run_check(game_dir: &Path, out_dir: &Path, out: &mut impl Write) -> i32 {
    match verify_directory(game_dir, out_dir) {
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
            write_line(out, &format_check_json_line(&report, msg));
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
                    false,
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
    if !args.check {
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
    fn bake_check_and_resume_emit_valid_ndjson_and_expected_exit_codes() {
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
            jobs: Some(2),
        };
        let mut buf = Vec::new();
        assert_eq!(execute_with_writer(&check_args, &ctrl, &mut buf), 2);
        let out_str = String::from_utf8(buf).unwrap();
        assert!(out_str.contains("\"event\":\"checked\""));
        assert!(out_str.contains("\"ready\":false"));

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

        let _ = fs::remove_dir_all(&root);
    }
}
