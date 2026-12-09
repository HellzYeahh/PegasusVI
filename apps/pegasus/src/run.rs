use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

#[cfg(feature = "pgo-gen")]
unsafe extern "C" {
    fn __llvm_profile_write_file() -> std::ffi::c_int;
}

/// Parses `PEGASUS_EXIT_AFTER_S` (`> 0` seconds) for clean timed exit.
fn parse_exit_after_s(raw: Option<&str>) -> Option<u64> {
    let secs = raw?.trim().parse::<u64>().ok()?;
    (secs > 0).then_some(secs)
}

#[cfg(windows)]
fn start_timed_exit() {
    let raw = pegasus_core::env::var("PEGASUS_EXIT_AFTER_S")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| pegasus_core::env::var("PEGASUS_EXIT_AFTER_S").ok());
    let Some(secs) = parse_exit_after_s(raw.as_deref()) else {
        return;
    };
    let _ = std::thread::Builder::new()
        .name("pegasus-timed-exit".into())
        .spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(secs));
            tracing::info!(secs, "graceful timed exit (EXIT_AFTER_S)");
            #[cfg(feature = "pgo-gen")]
            {
                // SAFETY: linked from LLVM `profiler_builtins` when built with `-C profile-generate`.
                let rc = unsafe { __llvm_profile_write_file() };
                tracing::info!(rc, "flushed LLVM PGO profile");
            }
            use std::io::Write;
            let _ = std::io::stdout().flush();
            let _ = std::io::stderr().flush();
            std::process::exit(0);
        });
}

fn console_from_env_override() -> Option<Console> {
    if let Ok(v) = pegasus_core::env::var("PEGASUS_CONSOLE_PROFILE")
        .or_else(|_| pegasus_core::env::var("PEGASUS_CONSOLE"))
    {
        return Some(match v.trim().to_ascii_lowercase().as_str() {
            "1" | "s" | "series-s" | "series s" | "seriess" | "xbox series s" => Console::SeriesS,
            _ => Console::SeriesX,
        });
    }
    if let Ok(v) = pegasus_core::env::var("PEGASUS_SERIES_S") {
        let low = v.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "1" | "true" | "yes" | "on") {
            return Some(Console::SeriesS);
        }
        if matches!(low.as_str(), "0" | "false" | "no" | "off") {
            return Some(Console::SeriesX);
        }
    }
    None
}

fn resolve_console_profile(explicit_cli: Option<Console>, settings_path: &Path) -> Console {
    if let Some(cli) = explicit_cli {
        return cli;
    }
    if let Some(env_console) = console_from_env_override() {
        return env_console;
    }
    if let Some(saved) = pegasus_hle::settings::console_profile_from_file(settings_path) {
        return match saved {
            pegasus_hle::console::Console::SeriesS => Console::SeriesS,
            pegasus_hle::console::Console::SeriesX => Console::SeriesX,
        };
    }
    Console::SeriesX
}

pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Option<Console>,
    stream_budget: Option<u64>,
    card_budget: Option<u64>,
    title_args: &[String],
) -> Result<()> {
    use std::sync::Arc;
    use pegasus_hle::{HleResolver, HostPolicy};
    use pegasus_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    // A title that relaunched itself: the old process must be gone first.
    pegasus_hle::modules::lifecycle::wait_for_previous();
    let cfg = pegasus_core::Config::load()?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = pegasus_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    let build = pegasus_game::identify(&hash);
    match build {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    let keep_env = pegasus_core::env::var_os("PEGASUS_KEEP_GRAPHICS_PIPELINES");
    pegasus_hle::modules::d3d12x::configure_graphics_pipeline_residency(
        keep_env.as_deref().is_some_and(|v| v == "1"),
    );
    let images = cfg.cache_subdir("images")?;
    pegasus_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    // Our replacement shaders, before the title starts.
    pegasus_hle::modules::d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;
    // DirectStorage's decoded results, beside the translations.
    pegasus_hle::modules::dstorage::use_cache(cfg.cache_subdir("dstorage")?);
    let image = pegasus_loader::load(&prepared, &images)?;
    // The title's watchdog is fed while a draw or dispatch waits for its
    // pipeline (`pegasus_gpu::pipeline`, "wait for every pipeline").
    if let Some(heartbeat) = pegasus_loader::watchdog_heartbeat(image.base(), &prepared.original_hash) {
        pegasus_hle::modules::d3d12x::feed_watchdog_at(heartbeat);
    }
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: one run's memory map).
    drop(prepared);
    drop(original);
    pegasus_hle::runtime::set_main_image(image.base());
    pegasus_hle::runtime::set_image_path(image.base(), exe);
    pegasus_hle::modules::kernel::set_title_args(exe, title_args);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = pegasus_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    pegasus_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    pegasus_hle::modules::files::mount_at('T', &temp);
    let title = pegasus_hle::runtime::Title { storage, ..title };
    let settings_path = title.settings_file();
    let console = resolve_console_profile(console, &settings_path);
    // Full ray tracing is fixed here, before any of the title's programs is translated.
    if pegasus_hle::settings::fix_full_rt(&settings_path) {
        println!("full rt        on (the settings file's full_rt, or PEGASUS_FULL_RT)");
    }
    pegasus_hle::runtime::set_title(title);
    pegasus_hle::console::set(match console {
        Console::SeriesX => pegasus_hle::console::Console::SeriesX,
        Console::SeriesS => pegasus_hle::console::Console::SeriesS,
    });
    println!("console        {}", pegasus_hle::console::current().name());
    pegasus_hle::cardmem::ask(card_budget.map(|mb| mb << 20));
    let dlls = pegasus_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        pegasus_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    show(&exe_name, image.bind_imports(&with_dlls, policy)?);
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    // Dynamic PC key-cap / Xbox / PlayStation button prompts:
    //   PEGASUS_PROMPTS=auto (default): automatically swaps between exact `controls.ini`
    //     PC key caps when keyboard/mouse is used and PlayStation/Xbox icons on pad input.
    //   PEGASUS_PROMPTS=pc|keys|keycaps|keyboard|kb: force PC keyboard key-cap prompts
    //   PEGASUS_PROMPTS=playstation|ps|dualsense: force PlayStation symbols
    //   PEGASUS_PROMPTS=xbox: keep stock Xbox prompts
    {
        use pegasus_game::prompts::{PromptPreference, Style};
        let pref = pegasus_hle::modules::gameinput::mouse::prompt_preference();
        let initial_style = pick_prompt_style(
            pref,
            pegasus_hle::modules::gameinput::mouse::controls_mode(),
            pegasus_hle::modules::gameinput::playstation_pad_present,
        );
        let (initial_is_pad, initial_is_ps) = match initial_style {
            Some(Style::KeyCaps) => (false, false),
            Some(Style::PlayStation) => (true, true),
            None => (true, false),
        };
        pegasus_game::prompts::use_bound_keys(
            pegasus_hle::modules::gameinput::mouse::bound_keys(),
        );
        if let Some(b) = build {
            let label = match pref {
                PromptPreference::Auto => match initial_style {
                    Some(Style::KeyCaps) => "Auto (PC key caps)",
                    Some(Style::PlayStation) => "Auto (PlayStation symbols)",
                    None => "Auto (Xbox stock)",
                },
                PromptPreference::Pc => "PC key caps",
                PromptPreference::PlayStation => "PlayStation symbols",
                PromptPreference::Xbox => "Xbox (stock)",
            };
            // SAFETY: mapped image is live and no title thread has started.
            match unsafe {
                pegasus_game::prompts::hook::install_dynamic(
                    &image,
                    b.key_prompts,
                    pref,
                    initial_is_pad,
                    initial_is_ps,
                )
            } {
                Ok(()) => println!("prompts        {label}: dynamic hook placed"),
                Err(refused) => println!("prompts        {label}: {refused}"),
            }
        }
        pegasus_hle::modules::gameinput::install_dualsense_triggers();
    }
    // Reserve a virtual-only cushion below 4 GiB before the host D3D12 device
    // (e.g. AMD `amdxc64.dll`) is created, so the title's 32-bit descriptor
    // heap reservation always fits.
    pegasus_hle::modules::xmem::reserve_low4g_cushion();
    // Release DualSense adaptive triggers and stop pad rumble if `run` returns
    // normally or unwinds after startup.
    struct PadReleaseGuard;
    impl Drop for PadReleaseGuard {
        fn drop(&mut self) {
            pegasus_hle::modules::gameinput::shutdown();
        }
    }
    let _pad_release = PadReleaseGuard;
    // Which processors title threads run on, before anything starts one.
    pegasus_hle::modules::placement::start();
    // The settings file before the hooks that read it.
    pegasus_hle::settings::load(pegasus_hle::runtime::title().settings_file());
    if let Some(res) = pegasus_hle::settings::requested_resolution() {
        crate::hooks::ui_pool_for_resolution(
            &hash,
            image.base(),
            matches!(console, Console::SeriesS),
            res,
        );
    }
    pegasus_loader::report_crashes();
    pegasus_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    pegasus_hle::modules::kernel::report_host_aborts();
    pegasus_hle::runtime::use_console_timers();
    // Every thread's stack when the title stops for good (the stall observer).
    pegasus_hle::modules::d3d12x::stacks_at_stall(pegasus_loader::dump_stacks);
    #[cfg(feature = "diagnostics")]
    diagnostics();
    // Before any hook: it aims the title's instructions at moved arrays, and a detour's copy of some would not follow.
    crate::subrender::recording_threads(&hash, image.base());
    bvh_builder(&image, &hash)?;
    crate::hooks::constant_uploads(&hash, image.base());
    crate::hooks::audio_mix_unlock(&hash, image.base());
    crate::hooks::capacities(&hash, image.base());
    crate::hooks::range_allocator(&hash, image.base());
    crate::pieces::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::stream_pager(&hash, image.base(), stream_budget.map(|mb| mb << 20)).map_err(anyhow::Error::msg)?;
    crate::mips::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::streamed_final(&hash, image.base());
    crate::hooks::render_phases(&hash, image.base());
    crate::hooks::render_phases_create(&hash, image.base());
    crate::hooks::reflex(&hash, image.base());
    crate::hooks::global_tables(&hash, image.base());
    crate::hooks::descriptor_tables(&hash, image.base());
    crate::hooks::wcheap_final(&hash, image.base());
    dlss(&hash, &image)?;
    crate::hooks::view_pool_free(&hash, image.base());
    crate::hooks::stream_band_choice(&hash, image.base());
    crate::hooks::settings(&hash, image.base());
    pegasus_hle::settings::refresh_menu();
    crate::hooks::rain_height_range(&hash, image.base());
    // Native mouse on the world map (build 1.0.2.1), before the title runs.
    // SAFETY: mapped title image; no title thread runs yet.
    unsafe { pegasus_hle::mapmouse::install(image.base()) };
    crate::copyback::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    #[cfg(feature = "diagnostics")]
    crate::hooks::mip_counts(&hash, image.base());
    #[cfg(feature = "diagnostics")]
    crate::hooks::speech(&hash, image.base());
    crate::hooks::video_planes(&hash, image.base());
    crate::heap_events::heap_events(&hash, image.base());
    crate::hooks::rage_accel(&hash, image.base());
    // Direct 1:1 raw mouse camera (`PEGASUS_MOUSE_CAMERA=direct|stick`), before the title runs.
    // SAFETY: mapped title image; no title thread runs yet.
    unsafe { pegasus_hle::mousehook::install(image.base()) };
    // Keyboard driving and the vehicle camera auto-center hook (live-configurable via `F1 -> Controls`).
    // SAFETY: mapped title image; no title thread runs yet.
    unsafe { pegasus_hle::vehicle::install(&hash, image.base()) };
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    pegasus_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    start_timed_exit();
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { Arc::new(image).spawn_main(dlls, pegasus_hle::modules::placement::title_thread)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    println!("title exited with {code}");
    Ok(())
}

/// The title's calls into the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`) go to `pegasus_gpu::bvh`, which answers the prebuild with the host's
/// sizes and the build, rehydrate and copy calls with host structures alone (the prebuild with
/// the DLL's own when the host has no ray tracing), and the title's structure memory is the
/// layer's buffers (`crate::hooks::bvh_memory`). Only if all four imports are there and both
/// memory functions are detoured; else no import is touched (a detour placed runs the function
/// as it was), and nothing builds the title's structures.
fn bvh_builder(image: &pegasus_loader::LoadedImage, hash: &str) -> Result<()> {
    use pegasus_hle::bvh;
    const DLL: &str = "xboxbvhbuilder";
    const PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@";
    let imports = [
        (PREBUILD, bvh::prebuild as *const () as usize),
        ("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::build as *const () as usize),
        ("?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::rehydrate as *const () as usize),
        ("?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@", bvh::copy as *const () as usize),
    ];
    // All four first: one missing, or bound to nothing (the prebuild's is called without host
    // ray tracing), leaves every slot as it was.
    let bound = |symbol: &str| image.bound_import(DLL, symbol).is_some_and(|(_, at)| at != 0);
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| !bound(symbol)) {
        tracing::warn!("hook: none for the ray-tracing structure builder: no bound import {missing}");
        return Ok(());
    }
    if !crate::hooks::bvh_memory(hash, image.base()) {
        tracing::warn!("hook: none for the ray-tracing structure builder: its structure memory's functions are not detoured");
        return Ok(());
    }
    let mut console_prebuild = 0;
    for (symbol, entry) in imports {
        let original = image.hook_import(DLL, symbol, entry)?;
        if symbol == PREBUILD {
            console_prebuild = original.unwrap_or(0);
        }
        tracing::debug!("hook: {symbol} (host ray tracing)");
    }
    bvh::now_hooked(console_prebuild);
    Ok(())
}

/// Unless `PEGASUS_UPSCALER=off`: the title's FidelityFX upscaler is answered
/// by DLSS or FSR (`pegasus_gpu::dlss`, `pegasus_gpu::fsr`): the four
/// FidelityFX imports go to the layer and the title's upscaler pick is
/// detoured to the FidelityFX path. Everything is checked first (the build's
/// hooks, the imports, NGX and AMD's runtime on the host device); each of
/// the two missing is said, and with neither the title is left as it is.
fn dlss(hash: &str, image: &pegasus_loader::LoadedImage) -> Result<()> {
    use pegasus_hle::dlss;
    if !dlss::wanted() {
        return Ok(());
    }
    let not_used = |why: &str| {
        println!("dlss           not used: {why}");
        dlss::not_used(why);
    };
    const DLL: &str = "amd_fidelityfx_loader_xbox";
    let Some(mode) = pegasus_game::hooks::hooks(hash).and_then(|h| h.upscaler_mode) else {
        not_used("no hooks for this build (the upscaler's pick)");
        return Ok(());
    };
    let imports = [
        ("ffxCreateContext", dlss::create_context as *const () as usize),
        ("ffxDestroyContext", dlss::destroy_context as *const () as usize),
        ("ffxDispatch", dlss::dispatch as *const () as usize),
        ("ffxQuery", dlss::query as *const () as usize),
    ];
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| image.bound_import(DLL, symbol).is_none()) {
        not_used(&format!("no import {missing}"));
        return Ok(());
    }
    // Each upscaler readied by itself: one missing leaves the other.
    let mut ready = false;
    for (upscaler, name, prepared) in [(dlss::DLSS, "DLSS", dlss::prepare()), (dlss::FSR, "FSR", pegasus_hle::fsr::prepare())] {
        match prepared {
            Ok(line) => {
                println!("dlss           {name}: {line}");
                ready = true;
            }
            Err(why) => {
                println!("dlss           {name} not there: {why}");
                dlss::missing(upscaler, &why);
            }
        }
    }
    if !ready {
        not_used("neither DLSS nor FSR is there");
        return Ok(());
    }
    // The imports first: only the FidelityFX path calls them, and it is not
    // taken until the pick is detoured. The console's FidelityFX code is
    // never called.
    for (symbol, entry) in imports {
        image.hook_import(DLL, symbol, entry)?;
        tracing::debug!("hook: {symbol} (PEGASUS_UPSCALER)");
    }
    if crate::hooks::upscaler_mode(image.base(), &mode) {
        // Frame generation goes by the upscaler dispatch's inputs.
        crate::hooks::camera_source(hash, image.base());
        // Each generator's answer: NGX's where DLSS's prepare made it
        // ready, AMD's where its runtime loads (`pegasus_hle::ffx::prepare`).
        for line in pegasus_hle::dlssfg::prepare() {
            println!("dlss           {line}");
        }
    }
    Ok(())
}

/// The debugging aids (README): scheduled stack dumps.
#[cfg(feature = "diagnostics")]
fn diagnostics() {
    pegasus_loader::dump_stacks_on_schedule();
    pegasus_hle::modules::audio::timing_probe();
}

/// DLLs the host or our runtime provide are never taken from the title.
fn title_dll(host: &pegasus_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !pegasus_hle::registry().iter().any(|m| m.serves(dll))
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
struct LateDlls {
    host: pegasus_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: pegasus_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, pegasus_loader::LoadedImage)>>,
    lock: LoaderLock,
}

impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, pegasus_loader::BindReport),
    ) -> Result<Option<usize>> {
        use pegasus_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = pegasus_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = pegasus_hle::HleResolver::new(self.host.clone());
                let old = pegasus_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = pegasus_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

/// Initial prompt style at startup:
/// - Explicit `Pc` / `Xbox` / `PlayStation` always wins immediately without probing pads.
/// - `Auto` with `Input mode = KB+M` or `Auto` starts with PC key caps so an idle connected
///   controller on the desk never caches PlayStation/Xbox icons into Scaleform movies on boot
///   (live gamepad input still switches `Auto` dynamically when `Input mode = Auto`).
/// - `Auto` with `Input mode = Gamepad` selects PlayStation symbols if a DualSense/DS4 is
///   connected, else stock Xbox prompts (`None`).
fn pick_prompt_style(
    pref: pegasus_game::prompts::PromptPreference,
    mode: pegasus_hle::modules::gameinput::mouse::ControlsMode,
    playstation_pad: impl FnOnce() -> bool,
) -> Option<pegasus_game::prompts::Style> {
    use pegasus_game::prompts::{PromptPreference, Style};
    use pegasus_hle::modules::gameinput::mouse::ControlsMode;
    match pref {
        PromptPreference::Pc => Some(Style::KeyCaps),
        PromptPreference::Xbox => None,
        PromptPreference::PlayStation => Some(Style::PlayStation),
        PromptPreference::Auto => match mode {
            ControlsMode::Mnk | ControlsMode::Auto => Some(Style::KeyCaps),
            ControlsMode::Pad => {
                if playstation_pad() {
                    Some(Style::PlayStation)
                } else {
                    None
                }
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use pegasus_game::prompts::{PromptPreference, Style};
    use pegasus_hle::modules::gameinput::mouse::ControlsMode;

    #[test]
    fn exit_after_s_parses_positive_seconds_and_rejects_zero_or_invalid() {
        assert_eq!(super::parse_exit_after_s(None), None);
        assert_eq!(super::parse_exit_after_s(Some("")), None);
        assert_eq!(super::parse_exit_after_s(Some("0")), None);
        assert_eq!(super::parse_exit_after_s(Some("abc")), None);
        assert_eq!(super::parse_exit_after_s(Some("-5")), None);
        assert_eq!(super::parse_exit_after_s(Some("75")), Some(75));
        assert_eq!(super::parse_exit_after_s(Some(" 15 ")), Some(15));
    }

    #[test]
    fn prompt_style_startup_selection_prefers_pc_unless_pad_mode_or_explicit() {
        // Explicit preferences never touch pad checks.
        assert_eq!(
            super::pick_prompt_style(PromptPreference::Pc, ControlsMode::Pad, || panic!("pad probed")),
            Some(Style::KeyCaps)
        );
        assert_eq!(
            super::pick_prompt_style(PromptPreference::Xbox, ControlsMode::Mnk, || panic!("pad probed")),
            None
        );
        assert_eq!(
            super::pick_prompt_style(PromptPreference::PlayStation, ControlsMode::Mnk, || panic!("pad probed")),
            Some(Style::PlayStation)
        );
        // Auto with KB+M or Auto starts with PC key caps even if a controller is connected.
        assert_eq!(
            super::pick_prompt_style(PromptPreference::Auto, ControlsMode::Mnk, || panic!("pad probed")),
            Some(Style::KeyCaps)
        );
        assert_eq!(
            super::pick_prompt_style(PromptPreference::Auto, ControlsMode::Auto, || panic!("pad probed")),
            Some(Style::KeyCaps)
        );
        // Auto with Gamepad mode selects PlayStation or Xbox based on connected pad.
        assert_eq!(
            super::pick_prompt_style(PromptPreference::Auto, ControlsMode::Pad, || true),
            Some(Style::PlayStation)
        );
        assert_eq!(
            super::pick_prompt_style(PromptPreference::Auto, ControlsMode::Pad, || false),
            None
        );
    }
}
