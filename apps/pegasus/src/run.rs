//! Title preparation, PE mapping / Native PE launch, import binding, hook
//! orchestration, and runtime bootstrap driver shared by `pegasus.exe` and
//! `pegasus_runtime.dll`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::ThreadId;

use anyhow::{Context, Result, bail};
use pegasus_game::prompts::{PromptPreference, Style};
use pegasus_hle::console::Console;
use pegasus_hle::modules::gameinput::mouse::ControlsMode;
use pegasus_hle::{HleResolver, HostPolicy};
use pegasus_loader::{
    BindReport, LoadedImage, NativeIatReport, UnimplementedPolicy, WithTitleDlls,
};

use crate::title_mem::{TitleImage, unpoison_mutex};
use crate::{
    Console as CliConsole, LoaderMode, Unimplemented, advisor, heap_feed_bridge, mip_bridge, mods,
    stream_buffers, tex_readback, title_hooks, worker_scaling,
};

#[cfg(feature = "pgo-gen")]
unsafe extern "C" {
    fn __llvm_profile_write_file() -> std::ffi::c_int;
}

pub(crate) const ENV_NATIVE_GAME_EXE: &str = "PEGASUS_NATIVE_GAME_EXE";
const ENV_NATIVE_UNIMPL: &str = "PEGASUS_NATIVE_UNIMPL";
const ENV_NATIVE_STRICT: &str = "PEGASUS_NATIVE_STRICT";
const ENV_NATIVE_CONSOLE: &str = "PEGASUS_NATIVE_CONSOLE";
const ENV_NATIVE_STREAM_BUDGET_MB: &str = "PEGASUS_NATIVE_STREAM_BUDGET_MB";
const ENV_NATIVE_CARD_BUDGET_MB: &str = "PEGASUS_NATIVE_CARD_BUDGET_MB";
const ENV_NATIVE_TITLE_ARGS: &str = "PEGASUS_NATIVE_TITLE_ARGS";
const ENV_NATIVE_LANG: &str = "PEGASUS_NATIVE_LANG";
const ENV_HOST_EXE: &str = "PEGASUS_HOST_EXE";
const ENV_BIN_DIR: &str = "PEGASUS_BIN_DIR";
const TITLE_ARG_SEP: char = '\x1F';

/// Keeps the shared pipeline-cache lock handle open for the process lifetime in Native PE mode.
static NATIVE_CACHE_LOCK: OnceLock<std::fs::File> = OnceLock::new();

/// Parameters controlling a single `pegasus run` invocation.
pub struct LaunchOptions<'a> {
    pub exe: &'a Path,
    pub unimplemented: Unimplemented,
    pub strict: bool,
    pub execute: bool,
    pub console: Option<CliConsole>,
    pub stream_budget_mb: Option<u64>,
    pub card_budget_mb: Option<u64>,
    pub title_args: &'a [String],
    pub loader_mode: LoaderMode,
    pub language: Option<&'a str>,
}

/// Parses `PEGASUS_EXIT_AFTER_S` (`> 0` seconds) for clean timed benchmark exits.
fn parse_timed_exit_secs(raw: Option<&str>) -> Option<u64> {
    let parsed = raw?.trim().parse::<u64>().ok()?;
    (parsed > 0).then_some(parsed)
}

#[cfg(windows)]
fn spawn_timed_exit_watcher() {
    let env_val = pegasus_core::env::var("PEGASUS_EXIT_AFTER_S")
        .ok()
        .filter(|val| !val.trim().is_empty());
    let Some(secs) = parse_timed_exit_secs(env_val.as_deref()) else {
        return;
    };
    let _ = std::thread::Builder::new()
        .name("pegasus-timed-exit".to_owned())
        .spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(secs));
            tracing::info!(secs, "graceful timed exit (PEGASUS_EXIT_AFTER_S)");
            pegasus_hle::modules::xgamesave::flush_pending_commits();
            pegasus_hle::modules::gameinput::shutdown();
            // process::exit bypasses Drop and the normal session teardown.
            let _ = pegasus_gpu::hyperion_pieces::flush_recorded_pieces();
            #[cfg(feature = "pgo-gen")]
            {
                // SAFETY: Linked from LLVM `profiler_builtins` under `-C profile-generate`.
                let rc = unsafe { __llvm_profile_write_file() };
                tracing::info!(rc, "flushed LLVM PGO profile");
            }
            use std::io::Write;
            let _ = std::io::stdout().flush();
            let _ = std::io::stderr().flush();
            std::process::exit(0);
        });
}

#[cfg(not(windows))]
fn spawn_timed_exit_watcher() {}

fn env_console_override() -> Option<Console> {
    if let Ok(val) = pegasus_core::env::var("PEGASUS_CONSOLE_PROFILE")
        .or_else(|_| pegasus_core::env::var("PEGASUS_CONSOLE"))
    {
        return Some(Console::from_profile_id(&val).unwrap_or_default());
    }
    if let Ok(val) = pegasus_core::env::var("PEGASUS_SERIES_S") {
        let lower = val.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "1" | "true" | "yes" | "on") {
            return Some(Console::SeriesS);
        }
        if matches!(lower.as_str(), "0" | "false" | "no" | "off") {
            return Some(Console::SeriesX);
        }
    }
    None
}

pub(crate) fn select_console_profile(
    cli_choice: Option<CliConsole>,
    settings_file: &Path,
) -> Console {
    cli_choice
        .map(Console::from)
        .or_else(env_console_override)
        .or_else(|| pegasus_hle::settings::console_profile_from_file(settings_file))
        .unwrap_or_default()
}

/// Resolves initial HUD button-prompt iconography at startup without letting
/// an idle desk gamepad override keyboard/mouse defaults.
fn choose_initial_prompt_style(
    pref: PromptPreference,
    mode: ControlsMode,
    has_playstation_pad: impl FnOnce() -> bool,
) -> Option<Style> {
    match pref {
        PromptPreference::Pc => Some(Style::KeyCaps),
        PromptPreference::Xbox => None,
        PromptPreference::PlayStation => Some(Style::PlayStation),
        PromptPreference::Auto => match mode {
            ControlsMode::Mnk | ControlsMode::Auto => Some(Style::KeyCaps),
            ControlsMode::Pad => has_playstation_pad().then_some(Style::PlayStation),
        },
    }
}

fn print_bind_summary(module_name: &str, report: BindReport) {
    println!(
        "bound          {module_name}: {} hle, {} host, {} title, {} missing",
        report.hle,
        report.host,
        report.title,
        report.missing.len()
    );
    for entry in &report.missing {
        println!("  missing      {}!{}", entry.dll, entry.symbol);
    }
}

fn print_native_iat_summary(module_name: &str, report: &NativeIatReport) {
    println!(
        "native iat     {module_name}: {} os-xbox, {} os-win32, {} hle-rebound, {} companion-bound, {} missing",
        report.os_xbox,
        report.os_win32,
        report.hle_rebound,
        report.companion_bound,
        report.missing.len()
    );
    for entry in &report.missing {
        println!("  missing      {}!{}", entry.dll, entry.symbol);
    }
}

fn is_title_provided_dll(host_policy: &HostPolicy, dll_name: &str) -> bool {
    let hle_serves = pegasus_hle::registry()
        .iter()
        .any(|module| module.serves(dll_name));
    !host_policy.allows(dll_name) && !hle_serves
}

/// Resolves the unified runtime crash log path (`<runtime_root>\logs\crashes.log`) from `data_dir`.
fn resolve_runtime_crash_log(data_dir: &Path) -> PathBuf {
    if data_dir
        .file_name()
        .is_some_and(|name| name.eq_ignore_ascii_case("data"))
        && let Some(root) = data_dir.parent()
    {
        return root.join("logs").join("crashes.log");
    }
    data_dir.join("logs").join("crashes.log")
}

fn run_startup_hooks() {
    advisor::check();
    mods::load_mfg();
    mods::load_mods();
}

/// Dispatches `pegasus run` to either the clean-room Native PE64 runner or
/// the classic in-process mapped-DLL loader (`--classic-loader`).
pub fn launch(opts: LaunchOptions<'_>) -> Result<()> {
    match opts.loader_mode {
        LoaderMode::NativePe => launch_native_pe(opts),
        LoaderMode::ClassicLoader => launch_classic(opts),
    }
}

/// Builds or reuses `<cache_dir>\native\game_scarlett_native_<sha256_16>.exe`
/// from read-only `opts.exe` and spawns it directly as a native Windows x64 process.
#[cfg(windows)]
fn launch_native_pe(opts: LaunchOptions<'_>) -> Result<()> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{
        CloseHandle, DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::System::Console::{
        GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
    };
    use windows_sys::Win32::System::Threading::{
        CreateProcessW, GetCurrentProcess, GetExitCodeProcess, INFINITE, PROCESS_INFORMATION,
        STARTF_USESTDHANDLES, STARTUPINFOW, WaitForSingleObject,
    };

    let mut config = pegasus_core::Config::load()?;
    let (cache_key, cache_root) = crate::prepare::native_cache_env(&config.cache_dir)?;
    config.cache_dir = cache_root;
    let bin_dir = pegasus_core::runtime_bin_dir()
        .context("unable to resolve PegasusVI bin directory for Native PE launch")?;
    let host_exe = pegasus_core::runtime_exe_path().unwrap_or_else(|_| bin_dir.join("pegasus.exe"));
    let orig_exe = std::path::absolute(opts.exe).unwrap_or_else(|_| opts.exe.to_path_buf());
    let title_dir = orig_exe.parent().unwrap_or_else(|| Path::new("."));

    // Refuse to stage or start the gameplay image while Prepare owns this cache.
    // The child also acquires its own shared handle for its entire lifetime.
    let _cache_access = opts
        .execute
        .then(|| crate::prepare::run_access(&config))
        .transpose()?;
    let launch =
        pegasus_native_pe::cache::prepare_native_launch(&orig_exe, &config.cache_dir, &bin_dir)?;
    let cached = &launch.cached;
    println!(
        "phoenix        native PE {} ({})",
        cached.native_exe_path.display(),
        if cached.cache_hit {
            "cache hit"
        } else {
            "built non-destructively"
        }
    );

    if !opts.execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }

    // Export child launch context onto our launcher process environment before
    // `CreateProcessW(..., lpEnvironment = NULL)` inherits it verbatim.
    let set_env = |key: &str, val: &std::ffi::OsStr| {
        // SAFETY: Single-threaded launcher process right before spawning native PE child.
        unsafe { std::env::set_var(key, val) };
    };
    let remove_env = |key: &str| {
        // SAFETY: Single-threaded launcher process right before spawning native PE child.
        unsafe { std::env::remove_var(key) };
    };

    set_env(cache_key, config.cache_dir.as_os_str());
    set_env(ENV_NATIVE_GAME_EXE, orig_exe.as_os_str());
    set_env(ENV_BIN_DIR, bin_dir.as_os_str());
    set_env(ENV_HOST_EXE, host_exe.as_os_str());
    set_env(
        ENV_NATIVE_UNIMPL,
        std::ffi::OsStr::new(match opts.unimplemented {
            Unimplemented::Trap => "trap",
            Unimplemented::Zero => "zero",
        }),
    );
    set_env(
        ENV_NATIVE_STRICT,
        std::ffi::OsStr::new(if opts.strict { "1" } else { "0" }),
    );
    match opts.console {
        Some(c) => set_env(
            ENV_NATIVE_CONSOLE,
            std::ffi::OsStr::new(Console::from(c).profile_id()),
        ),
        None => remove_env(ENV_NATIVE_CONSOLE),
    }
    match opts.stream_budget_mb {
        Some(mb) => set_env(
            ENV_NATIVE_STREAM_BUDGET_MB,
            OsString::from(mb.to_string()).as_os_str(),
        ),
        None => remove_env(ENV_NATIVE_STREAM_BUDGET_MB),
    }
    match opts.card_budget_mb {
        Some(mb) => set_env(
            ENV_NATIVE_CARD_BUDGET_MB,
            OsString::from(mb.to_string()).as_os_str(),
        ),
        None => remove_env(ENV_NATIVE_CARD_BUDGET_MB),
    }
    if opts.title_args.is_empty() {
        remove_env(ENV_NATIVE_TITLE_ARGS);
    } else {
        let joined = opts.title_args.join(&TITLE_ARG_SEP.to_string());
        set_env(ENV_NATIVE_TITLE_ARGS, std::ffi::OsStr::new(&joined));
    }
    match opts.language {
        Some(lang) => set_env(ENV_NATIVE_LANG, std::ffi::OsStr::new(lang)),
        None => remove_env(ENV_NATIVE_LANG),
    }

    // Prepend `<bin_dir>` to `PATH` so runtime dependencies resolve cleanly even
    // if Windows loads sibling DLLs outside the native cache directory.
    let mut new_path = OsString::from(&bin_dir);
    if let Some(existing_path) = std::env::var_os("PATH")
        && !existing_path.is_empty()
    {
        new_path.push(";");
        new_path.push(existing_path);
    }
    set_env("PATH", &new_path);

    let to_wide =
        |s: &std::ffi::OsStr| -> Vec<u16> { s.encode_wide().chain(std::iter::once(0)).collect() };
    let app_wide = to_wide(cached.native_exe_path.as_os_str());
    let mut cmd_wide = to_wide(&build_windows_command_line(&orig_exe, opts.title_args));
    let cwd_wide = to_wide(title_dir.as_os_str());

    let dup_inheritable = |std_id: u32| -> (HANDLE, bool) {
        // SAFETY: Query standard handle of current launcher process.
        let raw = unsafe { GetStdHandle(std_id) };
        if raw.is_null() || raw == INVALID_HANDLE_VALUE {
            return (std::ptr::null_mut(), false);
        }
        let mut dup: HANDLE = std::ptr::null_mut();
        // SAFETY: Duplicates handle into an inheritable copy for child stdout/stderr forwarding.
        let proc = unsafe { GetCurrentProcess() };
        let ok = unsafe { DuplicateHandle(proc, raw, proc, &mut dup, 0, 1, DUPLICATE_SAME_ACCESS) };
        if ok != 0 { (dup, true) } else { (raw, false) }
    };

    let (h_in, close_in) = dup_inheritable(STD_INPUT_HANDLE);
    let (h_out, close_out) = dup_inheritable(STD_OUTPUT_HANDLE);
    let (h_err, close_err) = dup_inheritable(STD_ERROR_HANDLE);

    let mut startup: STARTUPINFOW = unsafe { std::mem::zeroed() };
    startup.cb = size_of::<STARTUPINFOW>() as u32;
    if !h_in.is_null() || !h_out.is_null() || !h_err.is_null() {
        startup.dwFlags = STARTF_USESTDHANDLES;
        startup.hStdInput = h_in;
        startup.hStdOutput = h_out;
        startup.hStdError = h_err;
    }

    let mut proc_info: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();

    // SAFETY: All wide string buffers are NUL-terminated and live for the duration of `CreateProcessW`.
    let created = unsafe {
        CreateProcessW(
            app_wide.as_ptr(),
            cmd_wide.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            1, // bInheritHandles = TRUE
            0,
            std::ptr::null(),
            cwd_wide.as_ptr(),
            &startup,
            &mut proc_info,
        )
    };

    // Close our parent duplicates immediately after spawn.
    unsafe {
        if close_in {
            CloseHandle(h_in);
        }
        if close_out {
            CloseHandle(h_out);
        }
        if close_err {
            CloseHandle(h_err);
        }
    }

    if created == 0 {
        let err = std::io::Error::last_os_error();
        bail!(
            "CreateProcessW({}) failed: {err}",
            cached.native_exe_path.display()
        );
    }

    // SAFETY: Valid process/thread handles returned by `CreateProcessW`.
    let exit_code = unsafe {
        WaitForSingleObject(proc_info.hProcess, INFINITE);
        let mut code: u32 = 0;
        let _ = GetExitCodeProcess(proc_info.hProcess, &mut code);
        CloseHandle(proc_info.hThread);
        CloseHandle(proc_info.hProcess);
        code
    };

    // The child may delay-load Agility after CreateProcessW returns.
    drop(launch);
    if exit_code != 0 {
        bail!("native title exited with non-zero code {exit_code:#010x} ({exit_code})");
    }
    Ok(())
}

#[cfg(not(windows))]
fn launch_native_pe(_opts: LaunchOptions<'_>) -> Result<()> {
    bail!("Native PE runner is only supported on Windows")
}

/// Keep argv[0] in the same lossless OS encoding as the launch environment.
/// Win32 executable paths cannot contain quotes or end in a separator.
fn build_windows_command_line(orig_exe: &Path, args: &[String]) -> std::ffi::OsString {
    let mut out = std::ffi::OsString::new();
    let quote = orig_exe
        .as_os_str()
        .as_encoded_bytes()
        .iter()
        .any(|&b| matches!(b, b' ' | b'\t'));
    if quote {
        out.push("\"");
    }
    out.push(orig_exe);
    if quote {
        out.push("\"");
    }
    let mut tail = String::new();
    for arg in args {
        tail.push(' ');
        push_win32_arg(&mut tail, arg);
    }
    out.push(tail);
    out
}

fn push_win32_arg(dst: &mut String, arg: &str) {
    let needs_quotes = arg.is_empty() || arg.bytes().any(|b| matches!(b, b' ' | b'\t' | b'"'));
    if !needs_quotes {
        dst.push_str(arg);
        return;
    }
    dst.push('"');
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        match ch {
            '\\' => backslashes += 1,
            '"' => {
                for _ in 0..backslashes * 2 + 1 {
                    dst.push('\\');
                }
                dst.push('"');
                backslashes = 0;
            }
            other => {
                for _ in 0..backslashes {
                    dst.push('\\');
                }
                backslashes = 0;
                dst.push(other);
            }
        }
    }
    for _ in 0..backslashes * 2 {
        dst.push('\\');
    }
    dst.push('"');
}

/// Configures DLL search paths inside the native process so `<bin_dir>` and its
/// upscaler / Agility subdirectories resolve cleanly for dynamically loaded DLLs.
#[cfg(windows)]
fn configure_native_dll_search_dirs(bin_dir: &Path) {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::AddDllDirectory;

    for candidate in [
        bin_dir.to_path_buf(),
        bin_dir.join("D3D12"),
        bin_dir.join("dlss"),
        bin_dir.join("fsr"),
        bin_dir.join("xess"),
    ] {
        if !candidate.is_dir() {
            continue;
        }
        let wide: Vec<u16> = candidate
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is a NUL-terminated absolute directory path.
        unsafe {
            let _ = AddDllDirectory(wide.as_ptr());
        }
    }
}

#[cfg(windows)]
fn attach_console_if_unredirected() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Console::{
        ATTACH_PARENT_PROCESS, AttachConsole, GetStdHandle, STD_OUTPUT_HANDLE,
    };
    // SAFETY: Query whether stdout is already inherited (pipe/file/console).
    let out = unsafe { GetStdHandle(STD_OUTPUT_HANDLE) };
    if out.is_null() || out == INVALID_HANDLE_VALUE {
        // SAFETY: Attaches GUI native PE to parent console if present (no-op otherwise).
        unsafe {
            let _ = AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

fn parse_cli_console_env(raw: Option<&str>) -> Option<CliConsole> {
    match Console::from_profile_id(raw?)? {
        Console::SeriesX => Some(CliConsole::SeriesX),
        Console::Ps5Pro => Some(CliConsole::Ps5Pro),
        Console::SeriesS => Some(CliConsole::SeriesS),
    }
}

fn flush_runtime_blackbox(reason: &str) {
    pegasus_gpu::sentinel::flush_crash_blackbox(reason);
    let _ = pegasus_gpu::hyperion_pieces::flush_recorded_pieces();
    pegasus_core::inquisitor::flush_reports();
    pegasus_core::inquisitor::shutdown();
}

fn native_game_exe(
    game_exe: Option<std::ffi::OsString>,
    argv0: Option<std::ffi::OsString>,
) -> Result<PathBuf> {
    // launch_native_pe supplies the retail path as argv[0], even though
    // Windows loads the cached PE. An inherited variable alone is insufficient.
    let game = game_exe
        .map(PathBuf::from)
        .context("PEGASUS_NATIVE_GAME_EXE is not set in native PE environment")?;
    if !game.is_absolute() || argv0.as_deref() != Some(game.as_os_str()) {
        bail!("native launch context does not match the title command line");
    }
    Ok(game)
}

fn pin_native_cache(access: Result<std::fs::File>) -> Result<()> {
    NATIVE_CACHE_LOCK
        .set(access?)
        .map_err(|_| anyhow::anyhow!("native cache access already initialized"))
}

/// Full ordered Native PE bootstrap invoked by `pegasus_runtime.dll!pegasus_runtime_bootstrap`
/// from the `.pgtext` entry stub BEFORE retail `WinMainCRTStartup` runs a single instruction.
///
/// # Safety
/// Must be called once on the native executable's OS main thread with `live_base` equal
/// to the process's primary `HMODULE` and `orig_entry_rva` matching the retail entry point.
#[cfg(windows)]
pub unsafe fn bootstrap_native_pe(live_base: usize, orig_entry_rva: u32) -> Result<()> {
    use pegasus_hle::modules::{d3d12x as hle_d3d12x, placement as hle_place, xmem as hle_xmem};

    let orig_exe = native_game_exe(
        pegasus_core::env::var_os(ENV_NATIVE_GAME_EXE),
        std::env::args_os().next(),
    )?;
    let config = pegasus_core::Config::load()?;
    if !config.cache_dir.is_absolute() {
        bail!("native launch requires an absolute cache directory");
    }
    pin_native_cache(crate::prepare::run_access(&config))?;

    attach_console_if_unredirected();
    pegasus_core::logging::init();
    pegasus_tracy::thread_name("title-main");
    if let Ok(image) = std::env::current_exe() {
        let _ = writeln!(
            std::io::stderr(),
            "native gameplay pid={} image={}",
            std::process::id(),
            image.file_name().unwrap_or_default().to_string_lossy()
        );
    }
    pegasus_tracy::wait_for_profiler();

    let lang_override = pegasus_core::env::var(ENV_NATIVE_LANG).ok();
    pegasus_core::i18n::initialize(lang_override.as_deref());

    if let Ok(bin_dir) = pegasus_core::runtime_bin_dir() {
        configure_native_dll_search_dirs(&bin_dir);
    }

    pegasus_hle::modules::lifecycle::wait_for_previous();

    // Arm VEH/UEF + `logs\crashes.log` + sentinel & inquisitor blackbox before any D3D12/mod loads.
    pegasus_loader::log_crashes_to(resolve_runtime_crash_log(&config.data_dir));
    pegasus_loader::register_blackbox_hook(flush_runtime_blackbox);
    pegasus_loader::report_crashes();

    // Reserve low-4 GiB headroom BEFORE d3d12.dll / dxgi.dll (delay-loaded) or any
    // mod/upscaler DLL claims low virtual address space!
    hle_xmem::reserve_low_4g_headroom();

    // Ensure all 17 HLE module initializers (including `xmem::module()` registering
    // `query_mapped_pages_nonblocking`) execute before any statically bound Xbox export runs.
    let _ = pegasus_hle::registry();

    let strict = pegasus_core::env::var(ENV_NATIVE_STRICT)
        .ok()
        .is_some_and(|v| v.trim() == "1");
    let unimpl_policy = match pegasus_core::env::var(ENV_NATIVE_UNIMPL)
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("zero") => UnimplementedPolicy::ReturnZero,
        _ => UnimplementedPolicy::Trap,
    };
    let cli_console =
        parse_cli_console_env(pegasus_core::env::var(ENV_NATIVE_CONSOLE).ok().as_deref());
    let stream_budget_mb = pegasus_core::env::var(ENV_NATIVE_STREAM_BUDGET_MB)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok());
    let card_budget_mb = pegasus_core::env::var(ENV_NATIVE_CARD_BUDGET_MB)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok());
    let title_args: Vec<String> = pegasus_core::env::var(ENV_NATIVE_TITLE_ARGS)
        .ok()
        .map(|s| s.split(TITLE_ARG_SEP).map(ToOwned::to_owned).collect())
        .unwrap_or_default();

    // Parse the unmodified read-only retail executable to recover original IAT/metadata/hash.
    let raw_image = std::fs::read(&orig_exe)
        .with_context(|| format!("reading original retail image {}", orig_exe.display()))?;
    let orig_info = pegasus_pe::ImageInfo::parse(&raw_image)?;
    let orig_hash = blake3::hash(&raw_image);
    let build_hash = orig_hash.to_hex().to_string();
    drop(raw_image);

    if orig_info.entry_rva != orig_entry_rva {
        bail!(
            "native PE entry mismatch: stub passed {orig_entry_rva:#x}, retail header has {:#x}",
            orig_info.entry_rva
        );
    }

    let known_build = pegasus_game::identify(&build_hash);
    match known_build {
        Some(info) => println!("build          {} ({build_hash})", info.label),
        None => println!("build          unknown ({build_hash})"),
    }

    // SAFETY: `live_base` is the live OS-mapped primary executable matching `orig_info`.
    let mapped =
        unsafe { LoadedImage::from_native_mapping(live_base, orig_info, orig_exe.clone()) };

    // Verify native OS TLS slot 0 (ZERO of 53,246 runtime TLS instruction rewrites!).
    // SAFETY: `live_base` is the live primary executable before any title instructions execute.
    let tls_slot = unsafe { pegasus_loader::record_native_tls_slot(live_base, mapped.info()) }?;
    if tls_slot != 0 {
        bail!("native PE expected OS static TLS slot 0, got slot {tls_slot}");
    }
    tracing::info!(
        tls_slot,
        rewritten_tls_sites = 0usize,
        "phoenix: native PE active — TLS slot 0 native (0 of 53,246 TLS rewrites needed), SEH native"
    );
    println!(
        "phoenix        native PE active — TLS slot {tls_slot} native (0 of 53,246 TLS rewrites needed), SEH native"
    );

    // Patch AMD-only `clzero` instructions on non-CLZERO CPUs (0 sites touched on Zen 4).
    // SAFETY: Single-threaded pre-entry phase before any title instructions execute.
    let _ =
        unsafe { pegasus_loader::clzero_patch::patch_image_if_needed(live_base, mapped.info()) };

    if let Some(hb_addr) = pegasus_loader::watchdog_heartbeat(live_base, &orig_hash) {
        hle_d3d12x::feed_watchdog_at(hb_addr);
    }

    let keep_pso = pegasus_core::env::var_os("PEGASUS_KEEP_GRAPHICS_PIPELINES")
        .as_deref()
        .is_some_and(|val| val == "1");
    hle_d3d12x::keep_pso_resident(keep_pso);

    let images_cache = config.cache_subdir("images")?;
    hle_d3d12x::use_shader_cache(config.cache_subdir("shaders")?);
    pegasus_hle::modules::dstorage::use_cache(config.cache_subdir("dstorage")?);

    pegasus_hle::runtime::set_main_image(live_base);
    pegasus_hle::runtime::set_image_path(live_base, &orig_exe);
    pegasus_hle::modules::kernel::set_title_args(&orig_exe, &title_args);
    println!(
        "native base    {:#x} (preferred {:#x})",
        live_base,
        mapped.info().image_base
    );

    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let title_dir = orig_exe.parent().unwrap_or_else(|| Path::new("."));

    let manifest_xml =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let parsed_title = pegasus_hle::runtime::Title::from_manifest(&manifest_xml);
    let storage_dir = config.data_subdir(&format!("{:08X}/storage", parsed_title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        parsed_title.id,
        storage_dir.display(),
        parsed_title.storage_bytes >> 20
    );

    pegasus_hle::modules::files::mount_at('G', title_dir);
    let temp_dir = config.data_subdir(&format!("{:08X}/temp", parsed_title.id))?;
    pegasus_hle::modules::files::mount_at('T', &temp_dir);

    let title_meta = pegasus_hle::runtime::Title {
        storage: storage_dir,
        ..parsed_title
    };
    let settings_path = title_meta.settings_file();
    let console = select_console_profile(cli_console, &settings_path);
    pegasus_hle::settings::apply_boot_ray_tracing(&settings_path);
    hle_d3d12x::shader_replace::load_overrides().map_err(anyhow::Error::msg)?;
    pegasus_hle::runtime::set_title(title_meta);
    pegasus_hle::console::set(console);
    println!("console        {}", pegasus_hle::console::current().name());
    pegasus_hle::cardmem::ask(card_budget_mb.map(|mb| mb.wrapping_shl(20)));

    // Load startup advisor, MFG unlocker (if opted in), and mods (e.g. pegasus_trainer.dll)
    // inside the live native game process.
    run_startup_hooks();

    // Load and bind the 4 deferred title companion DLLs via `pegasus-loader` so
    // `libHttpClient.GDK.dll` remains 100% egress-blocked and `Bink2Scarlett`/`XboxBvhBuilder`
    // bind their Xbox imports cleanly to HLE.
    let want_dll = |dll: &str| is_title_provided_dll(&resolver.host, dll);
    let title_dlls =
        pegasus_loader::load_title_dlls(mapped.info(), title_dir, &images_cache, &want_dll)?;
    for (dll_name, dll_img) in &title_dlls {
        println!("title dll      {dll_name} at {:#x}", dll_img.base());
        pegasus_hle::runtime::set_image_path(dll_img.base(), &title_dir.join(dll_name));
    }

    let combined_resolver = WithTitleDlls {
        inner: &resolver,
        dlls: &title_dlls,
    };
    for (dll_name, dll_img) in &title_dlls {
        print_bind_summary(
            dll_name,
            dll_img.bind_imports(&combined_resolver, unimpl_policy)?,
        );
    }

    // Rebind the 60 HLE-overridden Win32/CRT IAT slots + 72 deferred companion slots
    // in one contiguous VirtualProtect pass over the retail IAT.
    let exe_label = orig_exe.file_name().unwrap_or_default().to_string_lossy();
    let iat_report = mapped.rebind_native_iat(
        &HleResolver::lookup_hle_override,
        &combined_resolver,
        pegasus_native_pe::XBOX_REDIRECT_DLLS,
        pegasus_native_pe::DEFERRED_COMPANION_DLLS,
        unimpl_policy,
    )?;
    print_native_iat_summary(&exe_label, &iat_report);

    // Install every RAGE hook, upscaler/BVH bridge, mod bridge, and dynamic title DLL loader
    // using the exact same shared function as `--classic-loader`.
    struct InquisitorGuard;
    impl Drop for InquisitorGuard {
        fn drop(&mut self) {
            let _ = pegasus_gpu::hyperion_pieces::flush_recorded_pieces();
            pegasus_core::inquisitor::flush_reports();
            pegasus_core::inquisitor::shutdown();
        }
    }
    let _inquisitor_guard = InquisitorGuard;

    install_all_title_hooks(HookInstallContext {
        mapped: &mapped,
        known_build,
        build_hash: &build_hash,
        console,
        temp_dir: &temp_dir,
        stream_budget_mb,
        resolver_host: resolver.host.clone(),
        title_dir,
        images_cache,
        unimpl_policy,
        title_dlls: &title_dlls,
    })?;

    // Attach the 4 deferred companion DLLs in topological order before entering retail CRT.
    for (dll_name, dll_img) in &title_dlls {
        // SAFETY: All companion DLL imports are bound and hooks are installed; single-threaded pre-entry.
        unsafe { dll_img.attach() }
            .with_context(|| format!("attaching companion DLL {dll_name}"))?;
    }

    // Pin the real OS main thread to match classic `spawn_main`'s `pin_title_thread` placement.
    hle_place::pin_title_thread();

    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // Bootstrap succeeded and control now transfers to retail `WinMainCRTStartup`.
    // Keep Inquisitor armed for the live game session (clean shutdown runs via
    // `lifecycle`, `host::removal`, and `flush_runtime_blackbox`); only unwind/Err
    // drops `_inquisitor_guard`.
    std::mem::forget(_inquisitor_guard);
    Ok(())
}

/// Classic in-process PE preparation + `LoadLibraryExW` + TLS rewrite fallback (`--classic-loader`).
fn launch_classic(opts: LaunchOptions<'_>) -> Result<()> {
    if opts.execute {
        run_startup_hooks();
    }
    pegasus_hle::modules::lifecycle::wait_for_previous();
    let config = pegasus_core::Config::load()?;
    // Arm VEH/UEF + `logs\crashes.log` as early as possible so early native DLL, D3D12,
    // or upscaler crashes are captured before title execution begins.
    if opts.execute {
        pegasus_loader::log_crashes_to(resolve_runtime_crash_log(&config.data_dir));
        pegasus_loader::register_blackbox_hook(flush_runtime_blackbox);
        pegasus_loader::report_crashes();
    }
    let _cache_access = crate::prepare::run_access(&config)?;
    let raw_image = std::fs::read(opts.exe)
        .with_context(|| format!("reading title image {}", opts.exe.display()))?;
    let prepared = pegasus_loader::prepare(&raw_image)?;
    let build_hash = prepared.original_hash.to_hex();
    let known_build = pegasus_game::identify(&build_hash);
    match known_build {
        Some(info) => println!("build          {} ({build_hash})", info.label),
        None => println!("build          unknown ({build_hash})"),
    }

    let keep_pso = pegasus_core::env::var_os("PEGASUS_KEEP_GRAPHICS_PIPELINES")
        .as_deref()
        .is_some_and(|val| val == "1");
    pegasus_hle::modules::d3d12x::keep_pso_resident(keep_pso);

    let images_cache = config.cache_subdir("images")?;
    pegasus_hle::modules::d3d12x::use_shader_cache(config.cache_subdir("shaders")?);
    pegasus_hle::modules::dstorage::use_cache(config.cache_subdir("dstorage")?);

    let mapped = pegasus_loader::load(&prepared, &images_cache)?;
    if let Some(hb_addr) =
        pegasus_loader::watchdog_heartbeat(mapped.base(), &prepared.original_hash)
    {
        pegasus_hle::modules::d3d12x::feed_watchdog_at(hb_addr);
    }
    // Release raw and patched buffers (~230 MiB) once the PE image is mapped.
    drop((prepared, raw_image));

    pegasus_hle::runtime::set_main_image(mapped.base());
    pegasus_hle::runtime::set_image_path(mapped.base(), opts.exe);
    pegasus_hle::modules::kernel::set_title_args(opts.exe, opts.title_args);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        mapped.base(),
        mapped.info().image_base
    );

    let resolver = HleResolver::new(if opts.strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let title_dir = opts.exe.parent().unwrap_or_else(|| Path::new("."));

    let manifest_xml =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let parsed_title = pegasus_hle::runtime::Title::from_manifest(&manifest_xml);
    let storage_dir = config.data_subdir(&format!("{:08X}/storage", parsed_title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        parsed_title.id,
        storage_dir.display(),
        parsed_title.storage_bytes >> 20
    );

    pegasus_hle::modules::files::mount_at('G', title_dir);
    let temp_dir = config.data_subdir(&format!("{:08X}/temp", parsed_title.id))?;
    pegasus_hle::modules::files::mount_at('T', &temp_dir);

    let title_meta = pegasus_hle::runtime::Title {
        storage: storage_dir,
        ..parsed_title
    };
    let settings_path = title_meta.settings_file();
    let console = select_console_profile(opts.console, &settings_path);
    pegasus_hle::settings::apply_boot_ray_tracing(&settings_path);
    pegasus_hle::modules::d3d12x::shader_replace::load_overrides().map_err(anyhow::Error::msg)?;
    pegasus_hle::runtime::set_title(title_meta);
    pegasus_hle::console::set(console);
    println!("console        {}", pegasus_hle::console::current().name());
    pegasus_hle::cardmem::ask(opts.card_budget_mb.map(|mb| mb.wrapping_shl(20)));

    let want_dll = |dll: &str| is_title_provided_dll(&resolver.host, dll);
    let title_dlls =
        pegasus_loader::load_title_dlls(mapped.info(), title_dir, &images_cache, &want_dll)?;
    for (dll_name, dll_img) in &title_dlls {
        println!("title dll      {dll_name} at {:#x}", dll_img.base());
        pegasus_hle::runtime::set_image_path(dll_img.base(), &title_dir.join(dll_name));
    }

    let unimpl_policy = match opts.unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let combined_resolver = WithTitleDlls {
        inner: &resolver,
        dlls: &title_dlls,
    };
    for (dll_name, dll_img) in &title_dlls {
        print_bind_summary(
            dll_name,
            dll_img.bind_imports(&combined_resolver, unimpl_policy)?,
        );
    }
    let exe_label = opts.exe.file_name().unwrap_or_default().to_string_lossy();
    print_bind_summary(
        &exe_label,
        mapped.bind_imports(&combined_resolver, unimpl_policy)?,
    );

    if !opts.execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }

    // Reserve a low-4 GiB cushion before host D3D12 init so 32-bit descriptor heaps fit.
    pegasus_hle::modules::xmem::reserve_low_4g_headroom();

    struct GameInputGuard;
    impl Drop for GameInputGuard {
        fn drop(&mut self) {
            pegasus_hle::modules::gameinput::shutdown();
        }
    }
    let _input_guard = GameInputGuard;

    // Ensure upscaler runtimes tear down cleanly on both normal exit and early startup unwinds.
    struct UpscalerGuard;
    impl Drop for UpscalerGuard {
        fn drop(&mut self) {
            pegasus_hle::dlssnr::shutdown();
            pegasus_hle::dlssfg::shutdown_xess();
            pegasus_hle::dlss::shutdown_xess();
        }
    }
    let _upscalers = UpscalerGuard;

    struct InquisitorGuard;
    impl Drop for InquisitorGuard {
        fn drop(&mut self) {
            let _ = pegasus_gpu::hyperion_pieces::flush_recorded_pieces();
            pegasus_core::inquisitor::flush_reports();
            pegasus_core::inquisitor::shutdown();
        }
    }
    let _inquisitor_guard = InquisitorGuard;

    install_all_title_hooks(HookInstallContext {
        mapped: &mapped,
        known_build,
        build_hash: &build_hash,
        console,
        temp_dir: &temp_dir,
        stream_budget_mb: opts.stream_budget_mb,
        resolver_host: resolver.host.clone(),
        title_dir,
        images_cache,
        unimpl_policy,
        title_dlls: &title_dlls,
    })?;

    // SAFETY: All imports bound and pre-launch hooks installed.
    let main_thread = unsafe {
        Arc::new(mapped).spawn_main(
            title_dlls,
            pegasus_hle::modules::placement::pin_title_thread,
        )?
    };
    let exit_code = main_thread
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    println!("title exited with {exit_code}");
    if exit_code != 0 {
        pegasus_loader::log_crash(&format!(
            "pegasus: title main thread exited with non-zero code {exit_code:#010x} ({exit_code})"
        ));
        bail!("title exited with non-zero code {exit_code:#010x} ({exit_code})");
    }
    Ok(())
}

struct HookInstallContext<'a> {
    mapped: &'a LoadedImage,
    known_build: Option<&'static pegasus_game::KnownBuild>,
    build_hash: &'a str,
    console: Console,
    temp_dir: &'a Path,
    stream_budget_mb: Option<u64>,
    resolver_host: HostPolicy,
    title_dir: &'a Path,
    images_cache: PathBuf,
    unimpl_policy: UnimplementedPolicy,
    title_dlls: &'a [(String, LoadedImage)],
}

/// Shared pre-entry hook, settings, upscaler, BVH, and dynamic loader setup
/// invoked identically by both Native PE bootstrap and `--classic-loader`.
fn install_all_title_hooks(ctx: HookInstallContext<'_>) -> Result<()> {
    use pegasus_hle::modules::{
        d3d12x as hle_d3d12x, kernel as hle_kernel, placement as hle_place,
    };

    install_button_prompts(ctx.mapped, ctx.known_build);

    // Enable Agility SDK `D3D12GPUUploadHeapsOnUnsupportedOS` on pre-26100 Windows 10
    // before any D3D12 device initialization (strict no-op on Win11 26100+ and Wine/Proton).
    let _ = crate::agility::enable_win10_gpu_upload_heaps();

    hle_place::start();
    let active_settings_file = pegasus_hle::runtime::title().settings_file();
    pegasus_hle::settings::load(active_settings_file);
    pegasus_hle::diag_snapshot::register_app_provider(|| {
        let (ttdb_enabled, ttdb_mode, ttdb_budgets) = title_hooks::ttdb_snapshot();
        pegasus_hle::diag_snapshot::AppStateSnapshot {
            agility_sdk_version: crate::agility::D3D12SDKVersion,
            ttdb_enabled,
            ttdb_mode,
            ttdb_budgets,
        }
    });

    let title_img = TitleImage::new(ctx.mapped.base());
    let image_base = title_img.base();
    pegasus_core::inquisitor::register_title_image(
        image_base,
        ctx.mapped.info().size_of_image as usize,
        "game_scarlett_master.exe",
    );
    pegasus_gpu::inquisitor_bridge::install_autopsy_callback();
    pegasus_gpu::inquisitor_bridge::refresh_environment_context(None);
    let output = pegasus_hle::settings::requested_resolution();
    apply_custom_resolution_hooks(ctx.build_hash, title_img, ctx.console, output)?;
    title_hooks::gameplay_view(
        ctx.build_hash,
        title_img,
        output,
        pegasus_hle::settings::gameplay_view_width_percent(),
    )?;

    pegasus_loader::report_crashes();
    pegasus_loader::also_log_crashes_to(ctx.temp_dir.with_file_name("crashes.log"));
    hle_kernel::log_crt_aborts();
    pegasus_hle::runtime::use_console_timers();
    hle_d3d12x::stacks_at_stall(pegasus_loader::dump_stacks);

    #[cfg(feature = "diagnostics")]
    start_runtime_diagnostics();

    // Relocate worker arrays before placing any detours that copy instructions.
    worker_scaling::expand_recording_workers(ctx.build_hash, title_img);
    hook_bvh_builder(ctx.mapped, ctx.build_hash, title_img)?;
    title_hooks::constant_uploads(ctx.build_hash, title_img);
    title_hooks::audio_mix_unlock(ctx.build_hash, title_img);
    title_hooks::capacities(ctx.build_hash, title_img);
    title_hooks::range_allocator(ctx.build_hash, title_img);
    title_hooks::ttdb_budget(ctx.build_hash, title_img);
    stream_buffers::install_bridge(ctx.build_hash, title_img).map_err(anyhow::Error::msg)?;
    title_hooks::stream_pager(
        ctx.build_hash,
        title_img,
        ctx.stream_budget_mb.map(|mb| mb.wrapping_shl(20)),
    )
    .map_err(anyhow::Error::msg)?;
    mip_bridge::install_bridge(ctx.build_hash, title_img).map_err(anyhow::Error::msg)?;
    title_hooks::streamed_final(ctx.build_hash, title_img);
    title_hooks::render_phases(ctx.build_hash, title_img);
    title_hooks::render_phases_create(ctx.build_hash, title_img);
    title_hooks::reflex(ctx.build_hash, title_img);
    title_hooks::global_tables(ctx.build_hash, title_img);
    title_hooks::descriptor_tables(ctx.build_hash, title_img);
    title_hooks::wcheap_final(ctx.build_hash, title_img);

    hook_upscaler_stack(ctx.build_hash, ctx.mapped, title_img)?;
    // Re-assert our unhandled exception filter after loading third-party upscaler/driver DLLs.
    pegasus_loader::report_crashes();
    title_hooks::view_pool_free(ctx.build_hash, title_img);
    title_hooks::stream_band_choice(ctx.build_hash, title_img);
    title_hooks::settings(ctx.build_hash, title_img)?;
    title_hooks::hair_tile_shadows(ctx.build_hash, title_img, ctx.console);
    title_hooks::tree_lod_clamp(ctx.build_hash, title_img);
    title_hooks::lod_scale_persist(ctx.build_hash, title_img);
    title_hooks::sampler_live_rebuild(ctx.build_hash, title_img);
    title_hooks::csm_quality(ctx.build_hash, title_img);
    title_hooks::rt_distant_full(ctx.build_hash, title_img);
    title_hooks::gi_ultra_and_sr_control(ctx.build_hash, title_img);
    title_hooks::crash_shields(ctx.build_hash, title_img);
    title_hooks::cpu_turbo(ctx.build_hash, title_img);
    title_hooks::mip_streaming(ctx.build_hash, title_img);
    title_hooks::postfx(ctx.build_hash, title_img);
    title_hooks::timecycle(ctx.build_hash, title_img);
    pegasus_hle::settings::refresh_menu();
    title_hooks::rain_height_range(ctx.build_hash, title_img);
    // SAFETY: Mapped title image is live and no title threads are running yet.
    unsafe { pegasus_hle::mapmouse::install(image_base) };
    tex_readback::install_bridge(ctx.build_hash, title_img).map_err(anyhow::Error::msg)?;
    #[cfg(feature = "diagnostics")]
    title_hooks::mip_counts(ctx.build_hash, title_img);
    #[cfg(feature = "diagnostics")]
    title_hooks::speech(ctx.build_hash, title_img);
    title_hooks::video_planes(ctx.build_hash, title_img);
    title_hooks::phoenix_clwb::verify_prologues(ctx.build_hash, title_img);
    heap_feed_bridge::install_bridge(ctx.build_hash, title_img);
    title_hooks::phoenix_clwb::install(ctx.build_hash, title_img);
    title_hooks::rage_accel(ctx.build_hash, title_img);
    title_hooks::phoenix_rage(ctx.build_hash, title_img);
    // SAFETY: Mapped title image is live and no title threads are running yet.
    unsafe { pegasus_hle::mousehook::install(image_base) };
    // SAFETY: Mapped title image is live and no title threads are running yet.
    unsafe { pegasus_hle::vehicle::install(ctx.build_hash, image_base) };

    let dynamic_loader = DynamicDllLoader {
        host_policy: ctx.resolver_host,
        title_dir: ctx.title_dir.to_path_buf(),
        cache_dir: ctx.images_cache,
        unimpl_policy: ctx.unimpl_policy,
        loaded_images: Mutex::new(ctx.title_dlls.to_vec()),
        reentrant_lock: ReentrantLoaderLock::default(),
    };
    pegasus_hle::runtime::set_title_dll_loader(Box::new(move |dll_name| {
        dynamic_loader
            .load_module(dll_name, print_bind_summary)
            .map_err(|err| format!("{err:#}"))
    }));

    spawn_timed_exit_watcher();
    Ok(())
}

fn install_button_prompts(mapped: &LoadedImage, build: Option<&pegasus_game::KnownBuild>) {
    let pref = pegasus_hle::modules::gameinput::mouse::prompt_preference();
    let initial = choose_initial_prompt_style(
        pref,
        pegasus_hle::modules::gameinput::mouse::controls_mode(),
        pegasus_hle::modules::gameinput::playstation_pad_present,
    );
    let (init_pad, init_ps) = match initial {
        Some(Style::KeyCaps) => (false, false),
        Some(Style::PlayStation) => (true, true),
        None => (true, false),
    };
    pegasus_game::prompts::use_context_bound_keys(
        pegasus_hle::modules::gameinput::mouse::all_context_bound_keys(),
    );
    if let Some(info) = build {
        let mode_label = match pref {
            PromptPreference::Auto => match initial {
                Some(Style::KeyCaps) => "Auto (PC key caps)",
                Some(Style::PlayStation) => "Auto (PlayStation symbols)",
                None => "Auto (Xbox stock)",
            },
            PromptPreference::Pc => "PC key caps",
            PromptPreference::PlayStation => "PlayStation symbols",
            PromptPreference::Xbox => "Xbox (stock)",
        };
        // SAFETY: Mapped title image is idle before title threads start.
        let hook_res = unsafe {
            pegasus_game::prompts::hook::install_dynamic(
                mapped,
                info.key_prompts,
                pref,
                init_pad,
                init_ps,
            )
        };
        match hook_res {
            Ok(()) => {
                let mode = if pegasus_game::prompts::hook::live_refresh_active() {
                    "live zero-restart + 6-context"
                } else {
                    "boot-time fallback"
                };
                println!("prompts        {mode_label}: dynamic hook placed ({mode})");
            }
            Err(why) => println!("prompts        {mode_label}: {why}"),
        }
    }
    pegasus_hle::modules::gameinput::install_dualsense_triggers();
}

fn hook_bvh_builder(mapped: &LoadedImage, build_hash: &str, img: TitleImage) -> Result<()> {
    use pegasus_hle::bvh as hle_bvh;
    const BVH_DLL: &str = "xboxbvhbuilder";
    const SYM_PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@";
    let import_map = [
        (SYM_PREBUILD, hle_bvh::prebuild as *const () as usize),
        (
            "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@",
            hle_bvh::build as *const () as usize,
        ),
        (
            "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@",
            hle_bvh::rehydrate as *const () as usize,
        ),
        (
            "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@",
            hle_bvh::copy as *const () as usize,
        ),
    ];

    for &(sym, _) in &import_map {
        let is_bound = mapped
            .bound_import(BVH_DLL, sym)
            .is_some_and(|(_, addr)| addr != 0);
        if !is_bound {
            tracing::warn!("bvh_bridge: skipping host ray tracing; unbound import {sym}");
            return Ok(());
        }
    }
    if !title_hooks::bvh_memory(build_hash, img) {
        tracing::warn!("bvh_bridge: skipping host ray tracing; BVH memory hooks failed");
        return Ok(());
    }

    let mut stock_prebuild = 0usize;
    for (sym, hook_addr) in import_map {
        let prev = mapped.hook_import(BVH_DLL, sym, hook_addr)?;
        if sym == SYM_PREBUILD {
            stock_prebuild = prev.unwrap_or(0);
        }
        tracing::debug!("bvh_bridge: hooked {sym}");
    }
    hle_bvh::now_hooked(stock_prebuild);
    Ok(())
}

fn hook_upscaler_stack(build_hash: &str, mapped: &LoadedImage, img: TitleImage) -> Result<()> {
    use pegasus_hle::dlss as hle_dlss;
    if !hle_dlss::upscaler_wanted() {
        return Ok(());
    }
    let report_disabled = |reason: &str| {
        println!("dlss           not used: {reason}");
        hle_dlss::not_used(reason);
    };

    const FFX_DLL: &str = "amd_fidelityfx_loader_xbox";
    let Some(mode_spec) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.upscaler_mode)
    else {
        report_disabled("no upscaler_mode hooks for this build");
        return Ok(());
    };
    let ffx_imports = [
        (
            "ffxCreateContext",
            hle_dlss::create_context as *const () as usize,
        ),
        (
            "ffxDestroyContext",
            hle_dlss::destroy_context as *const () as usize,
        ),
        ("ffxDispatch", hle_dlss::dispatch as *const () as usize),
        ("ffxQuery", hle_dlss::query as *const () as usize),
    ];
    for &(sym, _) in &ffx_imports {
        if mapped.bound_import(FFX_DLL, sym).is_none() {
            report_disabled(&format!("missing FidelityFX import {sym}"));
            return Ok(());
        }
    }

    let mut any_backend_ready = false;
    let backends = [
        (hle_dlss::DLSS, "DLSS", hle_dlss::load_ngx()),
        (hle_dlss::FSR, "FSR", pegasus_hle::fsr::load_ffx_upscaler()),
    ];
    for (backend_id, label, outcome) in backends {
        match outcome {
            Ok(summary) => {
                println!("dlss           {label}: {summary}");
                any_backend_ready = true;
            }
            Err(why) => {
                println!("dlss           {label} unavailable: {why}");
                hle_dlss::missing(backend_id, &why);
            }
        }
    }
    // Probe XeSS independently so Intel/non-NGX rigs share the same hook plumbing.
    if let Some(result) = hle_dlss::probe_xess_at_startup() {
        match result {
            Ok(summary) => {
                println!("upscaler       XeSS SR: {summary}");
                any_backend_ready = true;
            }
            Err(why) => {
                println!("upscaler       XeSS SR unavailable: {why}");
                hle_dlss::missing(hle_dlss::XESS, &why);
            }
        }
    }
    if !any_backend_ready {
        report_disabled("no supported upscaler runtime available");
        return Ok(());
    }

    for (sym, hook_addr) in ffx_imports {
        if let Some(orig_va) = mapped.hook_import(FFX_DLL, sym, hook_addr)? {
            hle_dlss::register_native_ffx_import(sym, orig_va);
        }
        tracing::debug!("upscaler_bridge: hooked {sym}");
    }
    if title_hooks::upscaler_mode(img, &mode_spec) {
        title_hooks::camera_source(build_hash, img);
        for summary in pegasus_hle::dlssfg::probe_providers() {
            println!("dlss           {summary}");
        }
        println!("dlss           {}", pegasus_hle::dlssnr::startup_summary());
    }
    Ok(())
}

#[cfg(feature = "diagnostics")]
fn start_runtime_diagnostics() {
    use pegasus_hle::modules::audio as hle_audio;
    pegasus_loader::dump_stacks_on_schedule();
    hle_audio::sleep_granularity_probe();
}

/// Handles dynamic `LoadLibrary` calls targeting title-shipped DLLs with
/// Windows-compatible reentrant loader locking and `DllMain` rollback.
struct DynamicDllLoader {
    host_policy: HostPolicy,
    title_dir: PathBuf,
    cache_dir: PathBuf,
    unimpl_policy: UnimplementedPolicy,
    loaded_images: Mutex<Vec<(String, LoadedImage)>>,
    reentrant_lock: ReentrantLoaderLock,
}

impl DynamicDllLoader {
    fn load_module(
        &self,
        dll_name: &str,
        report_fn: impl Fn(&str, BindReport),
    ) -> Result<Option<usize>> {
        use pegasus_hle::runtime::{forget_image, image_named, set_image_path};
        self.reentrant_lock.with_lock(|| {
            if let Some(existing_base) = image_named(dll_name) {
                return Ok(Some(existing_base));
            }
            let newly_mapped = {
                let mut registry = unpoison_mutex(&self.loaded_images);
                let want_dep = |dep: &str| {
                    is_title_provided_dll(&self.host_policy, dep) && image_named(dep).is_none()
                };
                let loaded_batch = pegasus_loader::load_title_dll(
                    dll_name,
                    &self.title_dir,
                    &self.cache_dir,
                    &want_dep,
                )?;
                let hle = HleResolver::new(self.host_policy.clone());
                let prior = WithTitleDlls {
                    inner: &hle,
                    dlls: &registry,
                };
                let full_resolver = WithTitleDlls {
                    inner: &prior,
                    dlls: &loaded_batch,
                };
                for (name, dll_img) in &loaded_batch {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll_img.base()
                    );
                    report_fn(
                        name,
                        dll_img.bind_imports(&full_resolver, self.unimpl_policy)?,
                    );
                    set_image_path(dll_img.base(), &self.title_dir.join(name));
                }
                registry.extend(loaded_batch.iter().cloned());
                loaded_batch
            };

            let attach_err = newly_mapped
                .iter()
                .enumerate()
                .find_map(|(idx, (name, dll_img))| {
                    // SAFETY: Dependencies bound and attached in topological order.
                    unsafe { dll_img.attach() }
                        .err()
                        .map(|err| (idx, err.context(format!("attaching {name}"))))
                });
            let Some((failed_idx, err)) = attach_err else {
                return Ok(newly_mapped.last().map(|(_, img)| img.base()));
            };

            let rollback_bases: Vec<usize> =
                newly_mapped.iter().map(|(_, img)| img.base()).collect();
            unpoison_mutex(&self.loaded_images)
                .retain(|(_, img)| !rollback_bases.contains(&img.base()));
            for (_, dll_img) in newly_mapped[..=failed_idx].iter().rev() {
                // SAFETY: Attached on this thread during this load transaction.
                unsafe { dll_img.detach() };
            }
            for (_, dll_img) in newly_mapped {
                forget_image(dll_img.base());
                // SAFETY: Detached and unpublished from runtime image table.
                unsafe { dll_img.unload() };
            }
            Err(err)
        })
    }
}

#[derive(Default)]
struct ReentrantLoaderLock {
    state: Mutex<(Option<ThreadId>, usize)>,
    released: Condvar,
}

impl ReentrantLoaderLock {
    fn with_lock<T>(&self, action: impl FnOnce() -> T) -> T {
        let tid = std::thread::current().id();
        {
            let mut guard = unpoison_mutex(&self.state);
            while guard.0.is_some_and(|holder| holder != tid) {
                guard = self
                    .released
                    .wait(guard)
                    .unwrap_or_else(|poison| poison.into_inner());
            }
            *guard = (Some(tid), guard.1 + 1);
        }
        let ret_val = action();
        let mut guard = unpoison_mutex(&self.state);
        guard.1 -= 1;
        if guard.1 == 0 {
            guard.0 = None;
            self.released.notify_one();
        }
        ret_val
    }
}

fn apply_custom_resolution_hooks(
    build_hash: &str,
    title_img: TitleImage,
    console: Console,
    output: Option<(u32, u32)>,
) -> anyhow::Result<()> {
    let Some(dims) = output else {
        return Ok(());
    };
    let series_s_mode = matches!(console, Console::SeriesS);
    title_hooks::ui_pool_for_resolution(build_hash, title_img, series_s_mode, dims)?;
    title_hooks::hud_safeframe(build_hash, title_img, dims)?;
    Ok(())
}

#[cfg(test)]
mod run_unit_tests {
    use pegasus_game::prompts::{PromptPreference, Style};
    use pegasus_hle::modules::gameinput::mouse::ControlsMode;

    use super::{
        PathBuf, build_windows_command_line, choose_initial_prompt_style, native_game_exe,
        parse_timed_exit_secs, pin_native_cache,
    };

    #[test]
    fn exit_after_s_parses_positive_seconds_and_rejects_zero_or_invalid() {
        assert_eq!(parse_timed_exit_secs(None), None);
        assert_eq!(parse_timed_exit_secs(Some("")), None);
        assert_eq!(parse_timed_exit_secs(Some("0")), None);
        assert_eq!(parse_timed_exit_secs(Some("abc")), None);
        assert_eq!(parse_timed_exit_secs(Some("-5")), None);
        assert_eq!(parse_timed_exit_secs(Some("75")), Some(75));
        assert_eq!(parse_timed_exit_secs(Some(" 15 ")), Some(15));
    }

    #[test]
    fn prompt_style_startup_selection_prefers_pc_unless_pad_mode_or_explicit() {
        let no_probe = || panic!("pad probe unexpectedly called");
        let (pad, mnk, auto) = (ControlsMode::Pad, ControlsMode::Mnk, ControlsMode::Auto);
        let direct_cases = [
            (PromptPreference::Pc, pad, Some(Style::KeyCaps)),
            (PromptPreference::Xbox, mnk, None),
            (PromptPreference::PlayStation, mnk, Some(Style::PlayStation)),
            (PromptPreference::Auto, mnk, Some(Style::KeyCaps)),
            (PromptPreference::Auto, auto, Some(Style::KeyCaps)),
        ];
        for (pref, mode, expected) in direct_cases {
            let actual = choose_initial_prompt_style(pref, mode, no_probe);
            assert_eq!(actual, expected, "pref={pref:?} mode={mode:?}");
        }
        let sony_pad =
            choose_initial_prompt_style(PromptPreference::Auto, ControlsMode::Pad, || true);
        assert_eq!(sony_pad, Some(Style::PlayStation));
        let xbox_pad =
            choose_initial_prompt_style(PromptPreference::Auto, ControlsMode::Pad, || false);
        assert_eq!(xbox_pad, None);
    }

    #[test]
    fn runtime_crash_log_resolves_to_sibling_logs_folder_from_data_dir() {
        let rt_data = std::path::Path::new(r"C:\Games\pegasus-v3\data");
        assert_eq!(
            super::resolve_runtime_crash_log(rt_data),
            std::path::PathBuf::from(r"C:\Games\pegasus-v3\logs\crashes.log")
        );
        let custom = std::path::Path::new(r"C:\CustomRoot\state");
        assert_eq!(
            super::resolve_runtime_crash_log(custom),
            std::path::PathBuf::from(r"C:\CustomRoot\state\logs\crashes.log")
        );
    }

    #[test]
    fn prepare_cannot_be_misrouted_into_native_gameplay() {
        let title = std::ffi::OsString::from(r"C:\Game Files\game_scarlett_master.exe");
        assert!(native_game_exe(None, Some(title.clone())).is_err());
        assert!(native_game_exe(Some(title.clone()), None).is_err());
        for other in [
            "prepare",
            "pegasus.exe",
            r"C:\other\game_scarlett_master.exe",
        ] {
            assert!(native_game_exe(Some(title.clone()), Some(other.into())).is_err());
        }
        assert!(native_game_exe(Some("relative.exe".into()), Some("relative.exe".into())).is_err());
        assert_eq!(
            native_game_exe(Some(title.clone()), Some(title.clone())).unwrap(),
            PathBuf::from(title)
        );
    }

    #[test]
    fn prepare_exclusive_lock_failure_blocks_native_bootstrap() {
        let busy = std::io::Error::from_raw_os_error(32);
        let result = pin_native_cache(Err(busy.into()));
        let err = result.expect_err("native boot must propagate the cache sharing violation");
        assert_eq!(
            err.downcast_ref::<std::io::Error>().unwrap().raw_os_error(),
            Some(32)
        );
    }

    #[cfg(windows)]
    #[test]
    fn prepare_native_argv0_round_trips_unpaired_utf16() {
        use std::ffi::{OsStr, OsString};
        use std::os::windows::ffi::{OsStrExt, OsStringExt};

        for surrogate in [0xd800, 0xdc01] {
            let mut raw: Vec<u16> = r"C:\Game Files\".encode_utf16().collect();
            raw.push(surrogate);
            raw.extend(r"\game_scarlett_master.exe".encode_utf16());
            let title = OsString::from_wide(&raw);
            let line = build_windows_command_line(
                std::path::Path::new(&title),
                &["two words".into(), r#"quote"inside"#.into()],
            );
            let wide = OsStr::new(&line).encode_wide().collect::<Vec<_>>();
            assert_eq!(wide[0], u16::from(b'"'));
            let arg0 = OsString::from_wide(&wide[1..=raw.len()]);
            assert_eq!(
                native_game_exe(Some(title.clone()), Some(arg0)).unwrap(),
                PathBuf::from(title)
            );
            assert_eq!(
                String::from_utf16(&wide[raw.len() + 1..]).unwrap(),
                r#"" "two words" "quote\"inside""#
            );
        }
    }

    #[test]
    fn windows_command_line_quotes_paths_with_spaces_cleanly() {
        let cmd = build_windows_command_line(
            std::path::Path::new(r"E:\My Games\GTA6\game_scarlett_master.exe"),
            &["-arg1".into(), "two words".into()],
        );
        assert_eq!(
            cmd,
            r#""E:\My Games\GTA6\game_scarlett_master.exe" -arg1 "two words""#
        );
    }
}
