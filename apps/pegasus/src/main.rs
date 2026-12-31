//! `pegasus`: PegasusVI CLI front end and Xbox Series title launcher.
//!
//! Reads user-supplied title artifacts and confines all writes strictly to
//! stdout/stderr or configured cache and data roots outside any source tree.

mod census;
mod hyperion_cli;
mod inspect;
mod shader;
mod translate;
mod ziplogs;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Args, Parser, Subcommand};

#[cfg(windows)]
use pegasus_app::nvprofile;
use pegasus_app::{Console, Unimplemented, prepare, resolve_loader_mode, run};

#[derive(Parser)]
#[command(
    name = "pegasus",
    version = pegasus_core::VERSION,
    about = "PegasusVI — Run an Xbox Series title natively on Windows"
)]
struct Cli {
    /// Override UI/diagnostic language (`auto`, `en`, `de`, `fr`, `pl`, `tr`, `zh-CN`, `zh-TW`).
    #[arg(long = "lang", global = true, value_name = "TAG")]
    language: Option<String>,
    /// Boot the title via the non-destructive cached Native PE64 runner (`PEGASUS_NATIVE_PE=1`).
    #[arg(long = "native-pe", global = true, conflicts_with = "classic_loader")]
    native_pe: bool,
    /// Force the legacy in-process DLL-mapped loader fallback (`PEGASUS_NATIVE_PE=0`).
    #[arg(long = "classic-loader", global = true, conflicts_with = "native_pe")]
    classic_loader: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
struct InspectArgs {
    /// Path to the PE32+ executable or DLL to inspect.
    image_path: PathBuf,
    /// Print every imported symbol per DLL.
    #[arg(long = "imports")]
    show_imports: bool,
    /// Print every exported symbol and ordinal.
    #[arg(long = "exports")]
    show_exports: bool,
}

#[derive(Args)]
struct CensusArgs {
    /// Files or directories to scan (defaults to `PEGASUS_GAME_DIR`).
    roots: Vec<PathBuf>,
    /// Exclude host pass-through DLLs when computing coverage.
    #[arg(long = "strict")]
    strict_mode: bool,
    /// Print every uncovered `dll!symbol`, ordered by image count.
    #[arg(long = "missing")]
    show_missing: bool,
}

#[derive(Args)]
struct LibExportsArgs {
    /// COFF import library (`.lib`) to inspect.
    archive_path: PathBuf,
    /// Print every exported symbol name instead of counts alone.
    #[arg(long = "list")]
    show_names: bool,
}

#[derive(Args)]
struct ShaderInfoArgs {
    /// Files or directories to scan (defaults to `PEGASUS_GAME_DIR`).
    roots: Vec<PathBuf>,
    /// Print one summary line for each located shader container.
    #[arg(long = "verbose")]
    show_each: bool,
    /// Disassemble decoded RDNA2 native instructions (implies `--verbose`).
    #[arg(long = "disasm")]
    show_disasm: bool,
}

#[derive(Args)]
struct TranslateArgs {
    /// Files or directories to scan (defaults to `PEGASUS_GAME_DIR`).
    roots: Vec<PathBuf>,
    /// Validate emitted DXIL via `dxil.dll` (`PEGASUS_DXIL` or Windows SDK).
    #[arg(long = "validate")]
    run_validator: bool,
    /// Compile a host D3D12 PSO for every emitted shader.
    #[arg(long = "pipelines")]
    compile_psos: bool,
    /// Print per-program outcome lines.
    #[arg(long = "list")]
    emit_listing: bool,
    /// Worker thread count (defaults to host logical CPU count).
    #[arg(long = "jobs")]
    worker_jobs: Option<usize>,
}

#[derive(Args)]
struct RunArgs {
    /// Path to the Xbox Series title executable to map and launch.
    target_exe: PathBuf,
    /// Behavior when title code invokes an unimplemented import.
    #[arg(long = "unimplemented", value_enum, default_value_t = Unimplemented::Trap)]
    missing_import: Unimplemented,
    /// Disable host pass-through DLL resolution.
    #[arg(long = "strict")]
    strict_mode: bool,
    /// Enter the title entry point after binding imports (dry-run bind if omitted).
    #[arg(long = "execute")]
    run_title: bool,
    /// Console hardware profile (`series-x`, `ps5-pro`, or `series-s`).
    #[arg(long = "console", value_enum)]
    console_profile: Option<Console>,
    /// Upper cap on the title's streamed texture/geometry pool in MiB (lower only).
    #[arg(long = "stream-budget", value_name = "MB")]
    stream_budget_mb: Option<u64>,
    /// Upper cap on the translation layer's GPU VRAM budget in MiB (lower only).
    #[arg(long = "card-budget", value_name = "MB")]
    card_budget_mb: Option<u64>,
    /// Additional arguments forwarded verbatim to the title after `--`.
    #[arg(last = true)]
    extra_args: Vec<String>,
}

#[cfg(windows)]
#[derive(Args)]
struct NvProfileArgs {
    /// Desired shader heap size in MiB (`1024` or `2048`; requires elevation).
    #[arg(long = "mb", value_name = "MB")]
    heap_mb: Option<u32>,
    /// Delete the managed PegasusVI shader-heap driver profile (requires elevation).
    #[arg(long = "remove")]
    remove: bool,
    /// Extra `.exe` filenames to associate alongside `pegasus.exe`.
    #[arg(long = "exe", value_name = "EXE")]
    extra_exes: Vec<String>,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect one PE32+ image: headers, sections, imports, exports, TLS, and digest.
    Inspect(InspectArgs),
    /// Survey PE imports across paths and measure PegasusVI HLE/host coverage.
    Census(CensusArgs),
    /// Report `dll!export` counts and names recorded inside a `.lib` import archive.
    LibExports(LibExportsArgs),
    /// Discover shader containers and survey DXIL/native RDNA2 structure.
    ShaderInfo(ShaderInfoArgs),
    /// Batch-translate discovered shader containers and report emitter coverage.
    Translate(TranslateArgs),
    /// Pre-warm local shader and pipeline caches offline without launching the title.
    Prepare(prepare::Options),
    /// Optionally bake or verify native PC `.pgtx` texture packs for DirectStorage streaming.
    BakePacks(hyperion_cli::BakePacksArgs),
    /// Manage optional Hyperion `.pgtx` texture packs and `.pgpc` geometry piece packs.
    Hyperion(hyperion_cli::HyperionArgs),
    /// Map, bind, hook, and (with `--execute`) launch a title executable.
    Run(RunArgs),
    /// Print resolved `PEGASUS_*` directories and verify workspace-boundary policy.
    Config,
    /// Print this binary's deterministic static shader/pipeline ABI fingerprint.
    ShaderAbi,
    /// Bundle recent scrubbed logs and settings into a shareable `.zip` archive.
    ZipLogs,
    /// Inspect or configure the NVIDIA DRS shader heap profile (`0x001ABC0F`).
    #[cfg(windows)]
    NvProfile(NvProfileArgs),
}

fn try_fast_shader_abi_query() -> bool {
    let args: Vec<_> = std::env::args_os().collect();
    let is_abi_flag =
        args.len() == 2 && (args[1] == "--print-shader-abi" || args[1] == "shader-abi");
    if is_abi_flag {
        emit_shader_abi_line();
    }
    is_abi_flag
}

fn emit_shader_abi_line() {
    println!(
        "PEGASUS_SHADER_ABI_V1:{}",
        pegasus_hle::static_shader_abi_hex()
    );
}

fn main() -> Result<()> {
    #[cfg(windows)]
    enable_low_fragmentation_heap();

    if try_fast_shader_abi_query() {
        return Ok(());
    }

    pegasus_core::logging::init();
    pegasus_tracy::thread_name("pegasus-main");

    let parsed = Cli::parse();
    if !matches!(parsed.command, Command::Prepare(_)) {
        pegasus_tracy::wait_for_profiler();
    }
    pegasus_core::i18n::initialize(parsed.language.as_deref());

    dispatch_command(
        parsed.command,
        parsed.native_pe,
        parsed.classic_loader,
        parsed.language.as_deref(),
    )
}

fn dispatch_command(
    command: Command,
    native_pe: bool,
    classic_loader: bool,
    language: Option<&str>,
) -> Result<()> {
    match command {
        Command::Inspect(args) => {
            inspect::run(&args.image_path, args.show_imports, args.show_exports)
        }
        Command::Census(args) => census::run(args.roots, args.strict_mode, args.show_missing),
        Command::LibExports(args) => inspect::lib_exports(&args.archive_path, args.show_names),
        Command::ShaderInfo(args) => shader::run(
            args.roots,
            args.show_each || args.show_disasm,
            args.show_disasm,
        ),
        Command::Translate(args) => execute_translate(args),
        Command::Prepare(opts) => std::process::exit(prepare::run(opts)),
        Command::BakePacks(args) => std::process::exit(hyperion_cli::run(args)),
        Command::Hyperion(args) => std::process::exit(hyperion_cli::run_hyperion(args)),
        Command::Run(args) => execute_run(args, native_pe, classic_loader, language),
        Command::Config => print_environment_config(),
        Command::ShaderAbi => {
            emit_shader_abi_line();
            Ok(())
        }
        Command::ZipLogs => ziplogs::run(),
        #[cfg(windows)]
        Command::NvProfile(args) => dispatch_nv_profile(args),
    }
}

fn execute_translate(args: TranslateArgs) -> Result<()> {
    if let Some(view_cap) = pegasus_core::env::var("PEGASUS_VIEW_LIMIT")
        .ok()
        .and_then(|raw| raw.parse::<u32>().ok())
    {
        pegasus_hle::translate_as_host(view_cap);
    }
    translate::run(
        args.roots,
        args.run_validator,
        args.compile_psos,
        args.emit_listing,
        args.worker_jobs,
    )
}

fn execute_run(
    args: RunArgs,
    cli_native_pe: bool,
    cli_classic_loader: bool,
    language: Option<&str>,
) -> Result<()> {
    let runtime_dll_present = pegasus_core::runtime_bin_dir()
        .ok()
        .is_some_and(|dir| dir.join(pegasus_native_pe::RUNTIME_DLL_NAME).is_file());
    let env_native = pegasus_core::env::var("PEGASUS_NATIVE_PE").ok();
    let env_classic = pegasus_core::env::var("PEGASUS_CLASSIC_LOADER").ok();
    let loader_mode = resolve_loader_mode(
        cli_native_pe,
        cli_classic_loader,
        env_native.as_deref(),
        env_classic.as_deref(),
        runtime_dll_present,
    )?;

    let launch_cfg = run::LaunchOptions {
        exe: &args.target_exe,
        unimplemented: args.missing_import,
        strict: args.strict_mode,
        execute: args.run_title,
        console: args.console_profile,
        stream_budget_mb: args.stream_budget_mb,
        card_budget_mb: args.card_budget_mb,
        title_args: &args.extra_args,
        loader_mode,
        language,
    };
    run::launch(launch_cfg)
}

#[cfg(windows)]
fn dispatch_nv_profile(args: NvProfileArgs) -> Result<()> {
    let own_exe = std::env::current_exe().ok();
    let own_name = own_exe.as_ref().and_then(|exe_path| {
        exe_path
            .file_name()
            .map(|leaf| leaf.to_string_lossy().into_owned())
    });

    let mut cache_dirs: Vec<PathBuf> = Vec::with_capacity(3);
    if let Ok(cfg) = pegasus_core::Config::load() {
        cache_dirs.push(cfg.cache_dir);
    }
    if let Some(root_cache) = own_exe
        .as_deref()
        .and_then(|p| p.parent())
        .and_then(|bin| bin.parent())
        .map(|root| root.join("cache"))
    {
        cache_dirs.push(root_cache);
    }
    if let Ok(cwd) = std::env::current_dir() {
        cache_dirs.push(cwd.join("cache"));
    }

    let mut all_extra = nvprofile::discover_native_pe_exes(&cache_dirs);
    all_extra.extend(args.extra_exes.iter().cloned());
    let exe_list = nvprofile::exe_names(own_name.as_deref(), &all_extra);
    if args.remove {
        return nvprofile::remove();
    }
    match args.heap_mb {
        Some(mb) => nvprofile::install(mb, &exe_list),
        None => nvprofile::status(&exe_list),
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

/// Enables the Windows Low-Fragmentation Heap (LFH) on the process default heap
/// at startup so small Rust / HLE heap allocations avoid lock contention and
/// address fragmentation with zero external allocator dependencies.
#[cfg(windows)]
fn enable_low_fragmentation_heap() -> bool {
    use std::ffi::c_void;

    const HEAP_COMPATIBILITY_INFORMATION: u32 = 0;
    const HEAP_LFH_VALUE: u32 = 2;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetProcessHeap() -> *mut c_void;
        fn HeapSetInformation(
            heap_handle: *mut c_void,
            heap_information_class: u32,
            heap_information: *const c_void,
            heap_information_length: usize,
        ) -> i32;
    }

    // SAFETY: `GetProcessHeap()` returns the process default heap handle; passing a
    // valid 4-byte `u32` (`2` = LFH) with `HeapCompatibilityInformation` is a documented
    // Win32 call that gracefully returns `0` under debuggers or if already enabled.
    unsafe {
        let heap = GetProcessHeap();
        if heap.is_null() {
            return false;
        }
        let lfh = HEAP_LFH_VALUE;
        HeapSetInformation(
            heap,
            HEAP_COMPATIBILITY_INFORMATION,
            (&raw const lfh).cast::<c_void>(),
            std::mem::size_of::<u32>(),
        ) != 0
    }
}

/// Returns `paths` when non-empty, otherwise falls back to `PEGASUS_GAME_DIR`.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let fallback = pegasus_core::Config::load()?.game_dir;
    match fallback {
        Some(dir) => Ok(vec![dir]),
        None => anyhow::bail!("no paths given and PEGASUS_GAME_DIR is not set"),
    }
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
            let Command::Run(run_args) = cli.command else {
                panic!("expected run subcommand");
            };
            assert_eq!(run_args.console_profile.map(Console::from), Some(profile));
        }
        assert!(Cli::try_parse_from(["pegasus", "run", "test.exe", "--console", "ps5"]).is_err());
    }

    #[test]
    fn run_accepts_native_pe_and_classic_loader_flags_exclusively() {
        let native = Cli::try_parse_from(["pegasus", "run", "game.exe", "--native-pe"]).unwrap();
        assert!(native.native_pe);
        assert!(!native.classic_loader);

        let native_prefix =
            Cli::try_parse_from(["pegasus", "--native-pe", "run", "game.exe"]).unwrap();
        assert!(native_prefix.native_pe);

        let classic =
            Cli::try_parse_from(["pegasus", "run", "game.exe", "--classic-loader"]).unwrap();
        assert!(classic.classic_loader);
        assert!(!classic.native_pe);

        assert!(
            Cli::try_parse_from([
                "pegasus",
                "run",
                "game.exe",
                "--native-pe",
                "--classic-loader",
            ])
            .is_err()
        );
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

    #[test]
    fn all_subcommands_preserve_expected_flag_names() {
        assert!(
            Cli::try_parse_from([
                "pegasus",
                "--lang",
                "en",
                "inspect",
                "a.exe",
                "--imports",
                "--exports",
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["pegasus", "census", "dir", "--strict", "--missing"]).is_ok());
        assert!(Cli::try_parse_from(["pegasus", "lib-exports", "a.lib", "--list"]).is_ok());
        assert!(
            Cli::try_parse_from(["pegasus", "shader-info", "dir", "--verbose", "--disasm"]).is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "pegasus",
                "translate",
                "dir",
                "--validate",
                "--pipelines",
                "--list",
                "--jobs",
                "4",
            ])
            .is_ok()
        );
        let parsed = Cli::try_parse_from([
            "pegasus",
            "run",
            "game.exe",
            "--unimplemented",
            "zero",
            "--strict",
            "--execute",
            "--stream-budget",
            "4096",
            "--card-budget",
            "16384",
            "--",
            "-arg1",
            "val",
        ])
        .unwrap();
        let Command::Run(run_args) = parsed.command else {
            panic!("expected run");
        };
        assert_eq!(run_args.stream_budget_mb, Some(4096));
        assert_eq!(run_args.card_budget_mb, Some(16384));
        assert_eq!(run_args.extra_args, vec!["-arg1", "val"]);
        assert!(Cli::try_parse_from(["pegasus", "config"]).is_ok());
        assert!(Cli::try_parse_from(["pegasus", "shader-abi"]).is_ok());
        assert!(Cli::try_parse_from(["pegasus", "zip-logs"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "pegasus",
                "prepare",
                "title.exe",
                "--console",
                "ps5-pro",
                "--check",
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "pegasus",
                "bake-packs",
                "--game-dir",
                "game",
                "--out-dir",
                "packs",
                "--resume",
                "--check",
                "--codec",
                "zlib",
                "--jobs",
                "4",
                "--include-pieces",
                "--pieces-dir",
                "pieces",
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "pegasus",
                "hyperion",
                "bake",
                "--game-dir",
                "game",
                "--include-pieces",
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "pegasus",
                "hyperion",
                "bake-pieces",
                "--source-dir",
                "captured",
                "--pieces-dir",
                "pieces",
                "--codec",
                "zstd",
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "pegasus",
                "hyperion",
                "verify-pieces",
                "--pieces-dir",
                "pieces"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from(["pegasus", "hyperion", "status", "--pieces-dir", "pieces"])
                .is_ok()
        );
    }

    #[cfg(windows)]
    #[test]
    fn low_fragmentation_heap_helper_is_safe_and_idempotent() {
        // Calling twice must never panic or corrupt the process heap regardless of
        // whether a debugger or prior CRT init already configured LFH.
        let _first = super::enable_low_fragmentation_heap();
        let _second = super::enable_low_fragmentation_heap();
    }
}
