//! `pegasus`: PegasusVI command-line front end and runtime launcher.
//!
//! Reads user-supplied title artifacts and restricts writes strictly to stdout
//! or configured external cache/data directories outside the source tree.

mod advisor;
mod agility;
mod census;
mod heap_feed_bridge;
mod inspect;
mod mip_bridge;
mod mods;
#[cfg(windows)]
mod nvprofile;
mod run;
mod shader;
mod stream_buffers;
mod tex_readback;
mod title_hooks;
mod title_mem;
mod translate;
mod worker_scaling;
mod ziplogs;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "pegasus",
    version = pegasus_core::VERSION,
    about = "PegasusVI — Run an Xbox Series title natively on Windows"
)]
struct Cli {
    /// Display language tag (e.g. en, de, fr, pl, tr, zh-CN, zh-TW, auto).
    #[arg(long, global = true, value_name = "TAG")]
    lang: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate imports of every PE image under the given paths and report
    /// HLE coverage. Defaults to `PEGASUS_GAME_DIR`.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`PEGASUS_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// Console profile (default: series-x). The PS5 Pro preset uses Series X hardware.
        #[arg(long, value_enum)]
        console: Option<Console>,
        /// Cap the title's streamed texture/geometry memory pool in MB (lower only).
        #[arg(long = "stream-budget", value_name = "MB")]
        stream_budget_mb: Option<u64>,
        /// Override the GPU VRAM budget (in MB) used by the translation layer when lower.
        #[arg(long = "card-budget", value_name = "MB")]
        card_budget_mb: Option<u64>,
        /// Extra command-line arguments forwarded to the title after `--`.
        #[arg(last = true)]
        extra_args: Vec<String>,
    },
    /// Show the paths the environment gives (`PEGASUS_GAME_DIR`,
    /// `PEGASUS_CACHE_DIR`, `PEGASUS_DATA_DIR`) and check them.
    Config,
    /// Print this binary's deterministic static shader/pipeline ABI fingerprint and exit.
    ShaderAbi,
    /// Bundle the latest logs and settings into a `.zip` with the Windows
    /// username stripped out for safe bug reports.
    ZipLogs,
    /// Inspect or set NVIDIA's shader heap (driver setting `0x001ABC0F`) to
    /// 1024 or 2048 MiB to prevent `0x887A0005` Device Lost crashes.
    #[cfg(windows)]
    NvProfile {
        /// Set the shader heap to 1024 or 2048 MiB (requires Administrator).
        #[arg(long = "mb", value_name = "MB")]
        heap_mb: Option<u32>,
        /// Remove the "PegasusVI (shader heap)" profile (requires Administrator).
        #[arg(long)]
        remove: bool,
        /// Extra executable names to include alongside `pegasus.exe`.
        #[arg(long = "exe", value_name = "EXE")]
        exes: Vec<String>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Console {
    SeriesX,
    #[value(name = "ps5-pro")]
    Ps5Pro,
    SeriesS,
}

impl From<Console> for pegasus_hle::console::Console {
    fn from(value: Console) -> Self {
        match value {
            Console::SeriesX => Self::SeriesX,
            Console::Ps5Pro => Self::Ps5Pro,
            Console::SeriesS => Self::SeriesS,
        }
    }
}

fn main() -> Result<()> {
    // Fast zero-init path for launcher/tooling ABI inspection (`--print-shader-abi` or `shader-abi`).
    if std::env::args_os()
        .nth(1)
        .is_some_and(|a| a == "--print-shader-abi" || a == "shader-abi")
        && std::env::args_os().len() == 2
    {
        println!(
            "PEGASUS_SHADER_ABI_V1:{}",
            pegasus_hle::static_shader_abi_hex()
        );
        return Ok(());
    }
    use pegasus_core::logging as core_log;
    use pegasus_tracy as tracy;
    core_log::init();
    tracy::thread_name("pegasus-main");
    tracy::wait_for_profiler();
    let cli = Cli::parse();
    pegasus_core::i18n::initialize(cli.lang.as_deref());

    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
        } => {
            // Optional host view-heap cap for offline translation (`PEGASUS_VIEW_LIMIT=<null slot>`).
            if let Some(limit) = pegasus_core::env::var("PEGASUS_VIEW_LIMIT")
                .ok()
                .and_then(|val| val.parse::<u32>().ok())
            {
                pegasus_hle::translate_as_host(limit);
            }
            translate::run(paths, validate, pipelines, list, jobs)
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            stream_budget_mb,
            card_budget_mb,
            extra_args,
        } => {
            if execute {
                advisor::check();
                mods::load_mfg();
                mods::load_mods();
            }
            run::launch(run::LaunchOptions {
                exe: &exe,
                unimplemented,
                strict,
                execute,
                console,
                stream_budget_mb,
                card_budget_mb,
                title_args: &extra_args,
            })
        }
        Command::Config => print_environment_config(),
        Command::ShaderAbi => {
            println!(
                "PEGASUS_SHADER_ABI_V1:{}",
                pegasus_hle::static_shader_abi_hex()
            );
            Ok(())
        }
        Command::ZipLogs => ziplogs::run(),
        #[cfg(windows)]
        Command::NvProfile {
            heap_mb,
            remove,
            exes,
        } => {
            let own_exe = std::env::current_exe()
                .ok()
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()));
            let targets = nvprofile::exe_names(own_exe.as_deref(), &exes);
            if remove {
                nvprofile::remove()
            } else if let Some(mb) = heap_mb {
                nvprofile::install(mb, &targets)
            } else {
                nvprofile::status(&targets)
            }
        }
    }
}

fn print_environment_config() -> Result<()> {
    let config = pegasus_core::Config::load()?;
    let game_display = match &config.game_dir {
        Some(dir) if dir.exists() => format!("{}", dir.display()),
        Some(dir) => format!("{}  (does not exist)", dir.display()),
        None => "(not set)".to_owned(),
    };
    let lang_tag = pegasus_core::i18n::language();
    let lang_label = pegasus_core::i18n::language_name(lang_tag).unwrap_or(lang_tag);
    println!("language    : {lang_tag} ({lang_label})");
    println!("game_dir    : {game_display}");
    println!("cache_dir   : {}", config.cache_dir.display());
    println!("data_dir    : {}", config.data_dir.display());
    for dir in config
        .game_dir
        .iter()
        .chain([&config.cache_dir, &config.data_dir])
    {
        if let Err(err) = pegasus_core::ensure_outside_repo(dir) {
            println!("POLICY VIOLATION: {err}");
        }
    }
    Ok(())
}

/// Returns caller-supplied paths, or falls back to `PEGASUS_GAME_DIR`.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let configured = pegasus_core::Config::load()?.game_dir;
    anyhow::ensure!(
        configured.is_some(),
        "no paths given and PEGASUS_GAME_DIR is not set"
    );
    Ok(configured.into_iter().collect())
}

#[cfg(test)]
mod cli_tests {
    use super::{Cli, Command};
    use clap::{CommandFactory, Parser};
    use pegasus_hle::console::Console;

    #[test]
    fn run_accepts_canonical_console_profiles() {
        for profile in [Console::SeriesX, Console::Ps5Pro, Console::SeriesS] {
            let cli = Cli::try_parse_from([
                "pegasus",
                "run",
                "test.exe",
                "--console",
                profile.profile_id(),
            ])
            .unwrap();
            let Command::Run { console, .. } = cli.command else {
                panic!("expected run");
            };
            assert_eq!(console.map(Console::from), Some(profile));
        }
        assert!(Cli::try_parse_from(["pegasus", "run", "test.exe", "--console", "ps5"]).is_err());
    }

    #[test]
    fn cli_metadata_uses_dynamic_core_version_without_hardcoded_about_version() {
        let cmd = Cli::command();
        assert_eq!(cmd.get_version(), Some(pegasus_core::VERSION));
        let about = cmd.get_about().map(ToString::to_string).unwrap_or_default();
        assert!(
            !about.contains("v2.6.1"),
            "CLI about string must not hardcode an outdated version: {about}"
        );
    }
}
