//! Title preparation, PE mapping, import binding, hook orchestration, and
//! runtime launch driver for `pegasus run`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;

use anyhow::{Context, Result};
use pegasus_game::prompts::{PromptPreference, Style};
use pegasus_hle::console::Console;
use pegasus_hle::modules::gameinput::mouse::ControlsMode;
use pegasus_hle::{HleResolver, HostPolicy};
use pegasus_loader::{BindReport, LoadedImage, UnimplementedPolicy, WithTitleDlls};

use crate::title_mem::{TitleImage, unpoison_mutex};
use crate::{
    Console as CliConsole, Unimplemented, heap_feed_bridge, mip_bridge, stream_buffers,
    tex_readback, title_hooks, worker_scaling,
};

#[cfg(feature = "pgo-gen")]
unsafe extern "C" {
    fn __llvm_profile_write_file() -> std::ffi::c_int;
}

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

/// Prepares, maps, binds, hooks, and optionally executes a title PE executable.
pub fn launch(opts: LaunchOptions<'_>) -> Result<()> {
    pegasus_hle::modules::lifecycle::wait_for_previous();
    let config = pegasus_core::Config::load()?;
    // Arm VEH/UEF + `logs\crashes.log` as early as possible so early native DLL, D3D12,
    // or upscaler crashes are captured before title execution begins.
    if opts.execute {
        pegasus_loader::log_crashes_to(resolve_runtime_crash_log(&config.data_dir));
        pegasus_loader::register_blackbox_hook(pegasus_gpu::sentinel::flush_crash_blackbox);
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

    install_button_prompts(&mapped, known_build);

    // Reserve a low-4 GiB cushion before host D3D12 init so 32-bit descriptor heaps fit.
    use pegasus_hle::modules::{
        d3d12x as hle_d3d12x, gameinput as hle_input, kernel as hle_kernel, placement as hle_place,
        xmem as hle_xmem,
    };
    hle_xmem::reserve_low_4g_headroom();

    struct GameInputGuard;
    impl Drop for GameInputGuard {
        fn drop(&mut self) {
            hle_input::shutdown();
        }
    }
    let _input_guard = GameInputGuard;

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

    let title_img = TitleImage::new(mapped.base());
    let image_base = title_img.base();
    let output = pegasus_hle::settings::requested_resolution();
    apply_custom_resolution_hooks(&build_hash, title_img, console, output)?;
    title_hooks::gameplay_view(
        &build_hash,
        title_img,
        output,
        pegasus_hle::settings::gameplay_view_width_percent(),
    )?;

    pegasus_loader::report_crashes();
    pegasus_loader::also_log_crashes_to(temp_dir.with_file_name("crashes.log"));
    hle_kernel::log_crt_aborts();
    pegasus_hle::runtime::use_console_timers();
    hle_d3d12x::stacks_at_stall(pegasus_loader::dump_stacks);

    #[cfg(feature = "diagnostics")]
    start_runtime_diagnostics();

    // Relocate worker arrays before placing any detours that copy instructions.
    worker_scaling::expand_recording_workers(&build_hash, title_img);
    hook_bvh_builder(&mapped, &build_hash, title_img)?;
    title_hooks::constant_uploads(&build_hash, title_img);
    title_hooks::audio_mix_unlock(&build_hash, title_img);
    title_hooks::capacities(&build_hash, title_img);
    title_hooks::range_allocator(&build_hash, title_img);
    title_hooks::ttdb_budget(&build_hash, title_img);
    stream_buffers::install_bridge(&build_hash, title_img).map_err(anyhow::Error::msg)?;
    title_hooks::stream_pager(
        &build_hash,
        title_img,
        opts.stream_budget_mb.map(|mb| mb.wrapping_shl(20)),
    )
    .map_err(anyhow::Error::msg)?;
    mip_bridge::install_bridge(&build_hash, title_img).map_err(anyhow::Error::msg)?;
    title_hooks::streamed_final(&build_hash, title_img);
    title_hooks::render_phases(&build_hash, title_img);
    title_hooks::render_phases_create(&build_hash, title_img);
    title_hooks::reflex(&build_hash, title_img);
    title_hooks::global_tables(&build_hash, title_img);
    title_hooks::descriptor_tables(&build_hash, title_img);
    title_hooks::wcheap_final(&build_hash, title_img);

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

    hook_upscaler_stack(&build_hash, &mapped, title_img)?;
    // Re-assert our unhandled exception filter after loading third-party upscaler/driver DLLs.
    pegasus_loader::report_crashes();
    title_hooks::view_pool_free(&build_hash, title_img);
    title_hooks::stream_band_choice(&build_hash, title_img);
    title_hooks::settings(&build_hash, title_img)?;
    title_hooks::hair_tile_shadows(&build_hash, title_img, console);
    title_hooks::tree_lod_clamp(&build_hash, title_img);
    title_hooks::csm_quality(&build_hash, title_img);
    title_hooks::gi_ultra_and_sr_control(&build_hash, title_img);
    title_hooks::timecycle(&build_hash, title_img);
    pegasus_hle::settings::refresh_menu();
    title_hooks::rain_height_range(&build_hash, title_img);
    // SAFETY: Mapped title image is live and no title threads are running yet.
    unsafe { pegasus_hle::mapmouse::install(image_base) };
    tex_readback::install_bridge(&build_hash, title_img).map_err(anyhow::Error::msg)?;
    #[cfg(feature = "diagnostics")]
    title_hooks::mip_counts(&build_hash, title_img);
    #[cfg(feature = "diagnostics")]
    title_hooks::speech(&build_hash, title_img);
    title_hooks::video_planes(&build_hash, title_img);
    heap_feed_bridge::install_bridge(&build_hash, title_img);
    title_hooks::rage_accel(&build_hash, title_img);
    // SAFETY: Mapped title image is live and no title threads are running yet.
    unsafe { pegasus_hle::mousehook::install(image_base) };
    // SAFETY: Mapped title image is live and no title threads are running yet.
    unsafe { pegasus_hle::vehicle::install(&build_hash, image_base) };

    let dynamic_loader = DynamicDllLoader {
        host_policy: resolver.host.clone(),
        title_dir: title_dir.to_path_buf(),
        cache_dir: images_cache,
        unimpl_policy,
        loaded_images: Mutex::new(title_dlls.clone()),
        reentrant_lock: ReentrantLoaderLock::default(),
    };
    pegasus_hle::runtime::set_title_dll_loader(Box::new(move |dll_name| {
        dynamic_loader
            .load_module(dll_name, print_bind_summary)
            .map_err(|err| format!("{err:#}"))
    }));

    spawn_timed_exit_watcher();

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
        anyhow::bail!("title exited with non-zero code {exit_code:#010x} ({exit_code})");
    }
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
        mapped.hook_import(FFX_DLL, sym, hook_addr)?;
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

    use super::{choose_initial_prompt_style, parse_timed_exit_secs};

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
}
