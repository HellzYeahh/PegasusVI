//! Machine-readable `state.json` collector and formatter for `F10` forensic snapshots.
//!
//! Captures version/SHA, host CPU/RAM/GPU/VRAM/Agility/DXR/SM capabilities,
//! active `settings.ini` & `controls.ini` values (strictly zero personal file paths),
//! Resident Mode, TTDB, OMM, CSM stagger, Coalesce 2.0, MWAITX/UMWAIT waiter,
//! DLSS/FSR/RR/FG + resolutions, Scaleform live prompts, camera world coordinates,
//! error/dropped counters, and PIX `.wpix` capture status.

use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use super::json::JsonWriter;
use crate::{
    agility12, cardmem, csm_stagger, dlss, dlssfg, host, hostmem, overlay, resident, rr, rt,
};

/// Snapshot of HLE-side settings, controls, and Scaleform prompt telemetry.
/// Strictly carries parsed key-value pairs with zero filesystem paths.
#[derive(Debug, Clone, Default)]
pub struct HleStateSnapshot {
    pub settings: Vec<(String, String)>,
    pub controls: Vec<(String, String)>,
    pub prompt_preference: String,
    pub prompt_context: String,
    pub prompt_active_style: String,
    pub prompt_active_device: String,
    pub prompt_live_refresh: bool,
    pub prompt_live_swaps: u64,
}

/// Snapshot of launcher/title-hook telemetry registered by `apps/pegasus`.
#[derive(Debug, Clone, Default)]
pub struct AppStateSnapshot {
    pub agility_sdk_version: u32,
    pub ttdb_enabled: bool,
    pub ttdb_mode: Option<u32>,
    pub ttdb_budgets: Option<[u32; 3]>,
}

static HLE_PROVIDER: OnceLock<fn() -> HleStateSnapshot> = OnceLock::new();
static APP_PROVIDER: OnceLock<fn() -> AppStateSnapshot> = OnceLock::new();

/// Registers the HLE settings/controls/prompts snapshot callback once at startup.
pub fn register_hle_provider(cb: fn() -> HleStateSnapshot) {
    let _ = HLE_PROVIDER.set(cb);
}

/// Registers the app-level Agility SDK / TTDB hook snapshot callback once at startup.
pub fn register_app_provider(cb: fn() -> AppStateSnapshot) {
    let _ = APP_PROVIDER.set(cb);
}

/// Captures a complete, self-contained, owned snapshot ready for off-thread JSON serialization.
pub(crate) struct CapturedState {
    pub(crate) frame_idx: u64,
    pub(crate) timestamp_utc: String,
    pub(crate) pix_wpix: Option<String>,
    pub(crate) console: &'static str,
    pub(crate) cpu_brand: String,
    pub(crate) cpu_base_mhz: u32,
    pub(crate) cpu_threads: usize,
    pub(crate) ram_total_bytes: u64,
    pub(crate) ram_avail_bytes: u64,
    pub(crate) game_ram_bytes: u64,
    pub(crate) ram_smbios: Option<(u32, u32)>,
    pub(crate) gpu_name: Option<String>,
    pub(crate) gpu_dedicated_bytes: u64,
    pub(crate) nv_driver: Option<String>,
    pub(crate) on_wine: bool,
    pub(crate) vram_budget_bytes: Option<u64>,
    pub(crate) vram_used_bytes: Option<u64>,
    pub(crate) vram_working_ceiling_bytes: Option<u64>,
    pub(crate) shared_budget_bytes: Option<u64>,
    pub(crate) shared_used_bytes: Option<u64>,
    pub(crate) vram_pools_mb: Vec<(String, f64)>,
    pub(crate) rt_active: bool,
    pub(crate) rt_tier: u64,
    pub(crate) max_sm_raw: u32,
    pub(crate) agility_caps: agility12::Caps,
    pub(crate) resident_requested: bool,
    pub(crate) resident_eligible: bool,
    pub(crate) resident_active: bool,
    pub(crate) resident_pressure: &'static str,
    pub(crate) resident_soft_ceiling_mb: u64,
    pub(crate) resident_kept_mip_cap_mb: u64,
    pub(crate) resident_bar_uploads: (u64, u64),
    pub(crate) omm_policy: rt::OmmPolicySnapshot,
    pub(crate) omm_stats: rt::OmmTelemetrySnapshot,
    pub(crate) csm_stats: csm_stagger::StaggerSnapshot,
    pub(crate) coalesce_stats: crate::pegasus_coalesce::CoalesceSnapshot,
    pub(crate) submit_stats: crate::pegasus_submit::SubmitWaiterSnapshot,
    pub(crate) upscaler_backend: &'static str,
    pub(crate) upscaler_scale: f32,
    pub(crate) fsr_version: Option<String>,
    pub(crate) rr_available: bool,
    pub(crate) rr_active: bool,
    pub(crate) rr_passes: u64,
    pub(crate) rr_hit_dist_passes: u64,
    pub(crate) fg_provider: Option<&'static str>,
    pub(crate) fg_extra_frames: u32,
    pub(crate) scene_res: Option<[u32; 2]>,
    pub(crate) output_res: Option<[u32; 2]>,
    pub(crate) camera: Option<dlssfg::Camera>,
    pub(crate) log_errors: u64,
    pub(crate) log_warns: u64,
    pub(crate) draws_total: u64,
    pub(crate) dispatches_total: u64,
    pub(crate) draws_dropped_total: u64,
    pub(crate) pso_counts: [u64; 4],
    pub(crate) hle: HleStateSnapshot,
    pub(crate) app: AppStateSnapshot,
}

pub(crate) fn format_utc_iso_now() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let (y, mo, d, h, mi, s) = pegasus_core::logging::unix_secs_to_utc(dur.as_secs());
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z")
}

pub(crate) fn format_utc_folder_stamp() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let (y, mo, d, h, mi, s) = pegasus_core::logging::unix_secs_to_utc(dur.as_secs());
    format!("{y:04}{mo:02}{d:02}_{h:02}{mi:02}{s:02}")
}

fn query_sys_ram() -> (u64, u64) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: plain POD struct zeroed before setting `dwLength`.
        let mut msx: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        msx.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: properly sized `MEMORYSTATUSEX` out-pointer.
        if unsafe { GlobalMemoryStatusEx(&mut msx) } != 0 {
            return (msx.ullTotalPhys, msx.ullAvailPhys);
        }
    }
    (0, 0)
}

fn format_shader_model(raw: u32) -> String {
    if raw == 0 {
        return String::from("unknown");
    }
    format!("{}.{}", raw >> 4, raw & 0xF)
}

fn format_rt_tier(tier: u64) -> &'static str {
    match tier {
        12 => "1.2",
        11 => "1.1",
        10 => "1.0",
        _ => "none",
    }
}

/// Captures live runtime telemetry on the render thread right after Present settles.
pub(crate) fn capture_state(frame_idx: u64, pix_wpix: Option<String>) -> CapturedState {
    let specs = overlay::specs_snapshot();
    let (ram_total_bytes, ram_avail_bytes) = query_sys_ram();
    let game_ram_bytes = host::resident_private_bytes();

    let host_ref = host::host_if_made();
    let (gpu_name, gpu_dedicated_bytes) = host_ref
        .and_then(|h| h.adapter_desc())
        .or_else(|| specs.gpu.clone())
        .map_or((None, 0), |(n, v)| (Some(n), v));
    let nv_driver = host_ref
        .and_then(|h| h.nv_driver())
        .map(|v| format!("{}.{:02}", v / 100, v % 100));
    let mem_groups = host_ref.and_then(|h| h.video_memory_groups());
    let (vram_budget_bytes, vram_used_bytes, shared_budget_bytes, shared_used_bytes) =
        match mem_groups {
            Some([local, shared]) => (
                Some(local[0]),
                Some(local[1]),
                Some(shared[0]),
                Some(shared[1]),
            ),
            None => (None, None, None, None),
        };
    let vram_working_ceiling_bytes = cardmem::figures()
        .map(|f| f.working_ceiling())
        .or(vram_budget_bytes);

    let ledger = hostmem::read_ledger();
    let mut vram_pools_mb: Vec<(String, f64)> = ledger
        .largest(hostmem::MemoryPlace::Vram)
        .into_iter()
        .map(|(pool, bytes)| (pool.label().to_owned(), bytes as f64 / 1_048_576.0))
        .collect();
    let free_vram = ledger.free_bytes[hostmem::MemoryPlace::Vram as usize];
    if free_vram > 0 {
        vram_pools_mb.push((String::from("free_heaps"), free_vram as f64 / 1_048_576.0));
    }

    let (rt_active, rt_tier) = rt::status_info();
    let max_sm_raw = agility12::max_shader_model();
    let agility_caps = agility12::caps();

    let soft_ceiling_bytes = vram_budget_bytes.map_or(0, resident::soft_ceiling);
    let kept_mip_cap_bytes = resident::kept_mip_ceiling_for(
        soft_ceiling_bytes,
        host::total_physical_ram().unwrap_or(0),
        resident::pressure(),
        None,
    );

    let [rw, rh, ow, oh] = dlss::last_sizes();
    let pres = host::present_size();
    let output_res = if ow > 0 && oh > 0 {
        Some([ow, oh])
    } else if pres[0] > 0 && pres[1] > 0 {
        Some(pres)
    } else {
        None
    };
    let backend_id = dlss::active_backend();
    let upscaler_backend = match backend_id {
        dlss::DLSS => "DLSS",
        dlss::FSR => "FSR",
        _ => "Native TAA2",
    };
    let scene_res = if rw > 0 && rh > 0 {
        Some([rw, rh])
    } else if backend_id != dlss::OWN
        && let Some(out) = output_res
    {
        let (sw, sh) = dlss::render_size(out[0] as i32, out[1] as i32);
        Some([sw as u32, sh as u32])
    } else {
        output_res
    };

    let (log_errors, log_warns) = pegasus_core::logging::severity_counts();
    let hle = HLE_PROVIDER.get().map_or_else(Default::default, |cb| cb());
    let app = APP_PROVIDER.get().map_or_else(Default::default, |cb| cb());

    let console = match crate::console::current() {
        crate::console::Console::SeriesX => "Xbox Series X",
        crate::console::Console::SeriesS => "Xbox Series S",
    };

    CapturedState {
        frame_idx,
        timestamp_utc: format_utc_iso_now(),
        pix_wpix,
        console,
        cpu_brand: specs.cpu_brand,
        cpu_base_mhz: specs.base_mhz,
        cpu_threads: specs.threads,
        ram_total_bytes,
        ram_avail_bytes,
        game_ram_bytes,
        ram_smbios: specs.ram_smbios,
        gpu_name,
        gpu_dedicated_bytes,
        nv_driver,
        on_wine: host::on_wine(),
        vram_budget_bytes,
        vram_used_bytes,
        vram_working_ceiling_bytes,
        shared_budget_bytes,
        shared_used_bytes,
        vram_pools_mb,
        rt_active,
        rt_tier,
        max_sm_raw,
        agility_caps,
        resident_requested: resident::is_requested(),
        resident_eligible: resident::is_eligible(),
        resident_active: resident::is_active(),
        resident_pressure: resident::pressure().label(),
        resident_soft_ceiling_mb: soft_ceiling_bytes >> 20,
        resident_kept_mip_cap_mb: kept_mip_cap_bytes >> 20,
        resident_bar_uploads: resident::bar_upload_totals(),
        omm_policy: rt::omm_policy_snapshot(),
        omm_stats: rt::omm_telemetry_snapshot(),
        csm_stats: csm_stagger::snapshot(),
        coalesce_stats: crate::pegasus_coalesce::snapshot(),
        submit_stats: crate::pegasus_submit::snapshot(),
        upscaler_backend,
        upscaler_scale: dlss::active_scale(),
        fsr_version: crate::fsr::runtime_version(),
        rr_available: dlss::ray_reconstruction_available(),
        rr_active: dlss::ray_reconstruction_active(),
        rr_passes: rr::passes(),
        rr_hit_dist_passes: rr::hit_distance_passes(),
        fg_provider: dlssfg::active_provider().map(|p| p.label()),
        fg_extra_frames: dlssfg::extra_frames(),
        scene_res,
        output_res,
        camera: dlssfg::read_camera(),
        log_errors,
        log_warns,
        draws_total: crate::draw::drawn(),
        dispatches_total: crate::draw::dispatched(),
        draws_dropped_total: crate::draw::drops_so_far(),
        pso_counts: crate::pipeline::pso_counts(),
        hle,
        app,
    }
}

/// Serializes [`CapturedState`] into pretty-printed RFC-8259 JSON (`state.json`).
pub(crate) fn format_state_json(st: &CapturedState) -> String {
    let mut w = JsonWriter::with_capacity(8192);
    w.begin_object();
    w.key_str("version", pegasus_core::VERSION);
    w.key_str("git_sha", env!("PEGASUS_GIT_SHA"));
    w.key_str("timestamp_utc", &st.timestamp_utc);
    w.key_u64("frame_idx", st.frame_idx);
    w.key_str("console_profile", st.console);
    w.key_opt_str("pix_wpix", st.pix_wpix.as_deref());

    // Host hardware & GPU capabilities
    w.key_object("host");
    w.key_object("cpu");
    w.key_str("brand", &st.cpu_brand);
    w.key_u64("base_mhz", u64::from(st.cpu_base_mhz));
    w.key_u64("logical_threads", st.cpu_threads as u64);
    w.end_object();

    w.key_object("ram");
    w.key_f64("total_gb", st.ram_total_bytes as f64 / 1_073_741_824.0);
    w.key_f64("available_gb", st.ram_avail_bytes as f64 / 1_073_741_824.0);
    w.key_f64("process_private_mb", st.game_ram_bytes as f64 / 1_048_576.0);
    if let Some((mt_s, sticks)) = st.ram_smbios {
        w.key_u64("smbios_mt_s", u64::from(mt_s));
        w.key_u64("smbios_sticks", u64::from(sticks));
    } else {
        w.key_null("smbios_mt_s");
        w.key_null("smbios_sticks");
    }
    w.end_object();

    w.key_object("gpu");
    w.key_opt_str("adapter", st.gpu_name.as_deref());
    w.key_f64(
        "dedicated_vram_mb",
        st.gpu_dedicated_bytes as f64 / 1_048_576.0,
    );
    w.key_opt_f64(
        "vram_budget_mb",
        st.vram_budget_bytes.map(|b| b as f64 / 1_048_576.0),
    );
    w.key_opt_f64(
        "vram_used_mb",
        st.vram_used_bytes.map(|b| b as f64 / 1_048_576.0),
    );
    w.key_opt_f64(
        "vram_working_ceiling_mb",
        st.vram_working_ceiling_bytes
            .map(|b| b as f64 / 1_048_576.0),
    );
    w.key_opt_f64(
        "shared_budget_mb",
        st.shared_budget_bytes.map(|b| b as f64 / 1_048_576.0),
    );
    w.key_opt_f64(
        "shared_used_mb",
        st.shared_used_bytes.map(|b| b as f64 / 1_048_576.0),
    );
    w.key_object("vram_pools_mb");
    for (pool, mb) in &st.vram_pools_mb {
        w.key_f64(pool, *mb);
    }
    w.end_object();
    w.key_opt_str("nv_driver", st.nv_driver.as_deref());
    w.key_u64("agility_sdk_version", u64::from(st.app.agility_sdk_version));
    w.key_bool("on_wine", st.on_wine);
    w.key_bool("rt_active", st.rt_active);
    w.key_str("raytracing_tier", format_rt_tier(st.rt_tier));
    w.key_str("max_sm", &format_shader_model(st.max_sm_raw));
    w.key_bool("native_16bit_ops", st.agility_caps.native_16bit_ops);
    w.key_u64(
        "max_groupshared_cs",
        u64::from(st.agility_caps.max_groupshared_cs),
    );
    w.key_u64(
        "max_1d_dispatch_size",
        u64::from(st.agility_caps.max_1d_dispatch_size),
    );
    w.key_bool("tight_alignment", agility12::tight_alignment_enabled());
    w.end_object();
    w.end_object();

    // Upscaler, RR & Frame Generation
    w.key_object("upscaling");
    w.key_str("backend", st.upscaler_backend);
    w.key_f64("scale", f64::from(st.upscaler_scale));
    w.key_opt_str("fsr_version", st.fsr_version.as_deref());
    w.key_bool("rr_available", st.rr_available);
    w.key_bool("rr_active", st.rr_active);
    w.key_u64("rr_passes", st.rr_passes);
    w.key_u64("rr_hit_dist_passes", st.rr_hit_dist_passes);
    w.key_opt_str("fg_provider", st.fg_provider);
    w.key_u64("fg_extra_frames", u64::from(st.fg_extra_frames));
    w.key_u64("fg_multiplier", u64::from(st.fg_extra_frames) + 1);
    w.key_opt_u32_array(
        "scene_resolution",
        st.scene_res.as_ref().map(|r| r.as_slice()),
    );
    w.key_opt_u32_array(
        "output_resolution",
        st.output_res.as_ref().map(|r| r.as_slice()),
    );
    w.end_object();

    // Live subsystem telemetry
    w.key_object("subsystems");

    w.key_object("resident_mode");
    w.key_bool("requested", st.resident_requested);
    w.key_bool("eligible", st.resident_eligible);
    w.key_bool("active", st.resident_active);
    w.key_str("pressure", st.resident_pressure);
    w.key_u64("soft_ceiling_mb", st.resident_soft_ceiling_mb);
    w.key_u64("kept_mip_cap_mb", st.resident_kept_mip_cap_mb);
    w.key_u64("bar_upload_allocs", st.resident_bar_uploads.0);
    w.key_f64(
        "bar_upload_mb",
        st.resident_bar_uploads.1 as f64 / 1_048_576.0,
    );
    w.end_object();

    w.key_object("ttdb_streaming");
    w.key_bool("enabled", st.app.ttdb_enabled);
    w.key_opt_u64("mode", st.app.ttdb_mode.map(u64::from));
    w.key_opt_u32_array(
        "budgets",
        st.app.ttdb_budgets.as_ref().map(|b| b.as_slice()),
    );
    w.end_object();

    w.key_object("rt_omm");
    w.key_bool("omm_enabled", st.omm_policy.omm_enabled);
    w.key_bool("force_opaque_enabled", st.omm_policy.force_opaque_enabled);
    w.key_u64("subdiv_level", u64::from(st.omm_policy.subdiv_level));
    w.key_f64("budget_mb", st.omm_policy.budget_bytes as f64 / 1_048_576.0);
    w.key_u64("arrays_built", st.omm_stats.omm_arrays_built);
    w.key_u64("tris_baked", st.omm_stats.omm_tris_baked);
    w.key_u64("reused_refits", st.omm_stats.omm_reused_refits);
    w.key_u64("force_opaque_promoted", st.omm_stats.force_opaque_promoted);
    w.key_f64("vram_mb", st.omm_stats.omm_vram_bytes as f64 / 1_048_576.0);
    w.key_u64("static_upgrades", st.omm_stats.static_upgrades);
    w.key_u64("dynamic_upgrades", st.omm_stats.dynamic_upgrades);
    w.key_u64("evictions", st.omm_stats.evictions);
    w.end_object();

    w.key_object("csm_stagger");
    w.key_bool("enabled", st.csm_stats.enabled);
    w.key_bool(
        "rt_directional_shadows",
        st.csm_stats.rt_directional_shadows,
    );
    w.key_u64("current_frame_mask", u64::from(st.csm_stats.current_mask));
    w.key_u64("skipped_draws_c2", st.csm_stats.skipped_c2);
    w.key_u64("skipped_draws_c3", st.csm_stats.skipped_c3);
    w.key_u64("skipped_clear_slices", st.csm_stats.skipped_clear_slices);
    w.key_u64("staggered_frames", st.csm_stats.staggered_frames);
    w.key_u64("full_refresh_frames", st.csm_stats.full_refresh_frames);
    w.key_u64("inv_camera", st.csm_stats.inv_camera);
    w.key_u64("inv_sun", st.csm_stats.inv_sun);
    w.key_u64("inv_settings", st.csm_stats.inv_settings);
    w.end_object();

    w.key_object("coalesce_v2");
    w.key_bool("coalesce_lists_enabled", st.coalesce_stats.lists_enabled);
    w.key_bool("coalesce_v2_enabled", st.coalesce_stats.v2_enabled);
    w.key_f64(
        "submitted_lists_per_frame",
        st.coalesce_stats.submitted_per_frame,
    );
    w.key_f64(
        "stream_merged_per_frame",
        st.coalesce_stats.stream_merged_per_frame,
    );
    w.key_f64(
        "state_elided_per_frame",
        st.coalesce_stats.state_elided_per_frame,
    );
    w.key_f64(
        "materialized_per_frame",
        st.coalesce_stats.materialized_per_frame,
    );
    w.key_f64(
        "barrier_folded_per_frame",
        st.coalesce_stats.barrier_folded_per_frame,
    );
    w.key_f64(
        "write_only_skipped_per_frame",
        st.coalesce_stats.write_only_per_frame,
    );
    w.end_object();

    w.key_object("submit_waiter");
    w.key_str("backend", st.submit_stats.backend);
    w.key_u64("ring3_wakes_total", st.submit_stats.ring3_wakes_total);
    w.key_u64("condvar_wakes_total", st.submit_stats.condvar_wakes_total);
    w.key_u64("immediate_pops_total", st.submit_stats.immediate_pops_total);
    w.key_f64(
        "ring3_wakes_per_frame",
        st.submit_stats.ring3_wakes_per_frame,
    );
    w.end_object();

    w.key_object("scaleform_prompts");
    w.key_str("preference", &st.hle.prompt_preference);
    w.key_str("context", &st.hle.prompt_context);
    w.key_str("active_style", &st.hle.prompt_active_style);
    w.key_str("active_device", &st.hle.prompt_active_device);
    w.key_bool("live_refresh", st.hle.prompt_live_refresh);
    w.key_u64("live_swaps", st.hle.prompt_live_swaps);
    w.end_object();

    w.end_object(); // subsystems

    // Camera / world position (if available from existing camera hook)
    if let Some(cam) = st.camera {
        let pos = [cam.matrix[3][0], cam.matrix[3][1], cam.matrix[3][2]];
        if pos.iter().all(|v| v.is_finite()) {
            w.key_object("camera");
            w.key_f32_array("world_xyz", &pos);
            w.key_f64("fov_degrees", f64::from(cam.fov_degrees));
            w.key_f64("near", f64::from(cam.near));
            w.key_f64("far", f64::from(cam.far));
            w.key_f64("aspect", f64::from(cam.aspect));
            w.end_object();
        } else {
            w.key_null("camera");
        }
    } else {
        w.key_null("camera");
    }

    // Counters
    w.key_object("counters");
    w.key_u64("log_errors", st.log_errors);
    w.key_u64("log_warns", st.log_warns);
    w.key_u64("draws_total", st.draws_total);
    w.key_u64("dispatches_total", st.dispatches_total);
    w.key_u64("draws_dropped_total", st.draws_dropped_total);
    w.key_u64("pipelines_ready", st.pso_counts[0] + st.pso_counts[1]);
    w.key_u64("pipelines_making", st.pso_counts[2]);
    w.key_u64("pipelines_waiting", st.pso_counts[3]);
    w.end_object();

    // Active settings & controls (strictly sanitized values, zero file paths)
    w.key_object("settings");
    for (k, v) in &st.hle.settings {
        w.key_str(k, v);
    }
    w.end_object();

    w.key_object("controls");
    for (k, v) in &st.hle.controls {
        w.key_str(k, v);
    }
    w.end_object();

    w.end_object();
    let mut out = w.into_string();
    out.push('\n');
    out
}
