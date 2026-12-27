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
    agility12, cardmem, csm_stagger, dlss, dlssfg, dlssnr, host, hostmem, low_vram, overlay,
    resident, rr, rt,
};

/// Snapshot of HLE-side settings, controls, and Scaleform prompt telemetry.
/// Strictly carries parsed key-value pairs with zero filesystem paths.
#[derive(Debug, Clone, Default)]
pub struct HleStateSnapshot {
    pub settings: Vec<(String, String)>,
    pub controls: Vec<(String, String)>,
    pub timecycle_overrides: Vec<(String, f32)>,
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
    pub(crate) anomaly_tag: Option<String>,
    pub(crate) pix_wpix: Option<String>,
    pub(crate) console: &'static str,
    pub(crate) anvilsim: pegasus_core::sim::SimEnvelope,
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
    pub(crate) resident_vram_pressure: &'static str,
    pub(crate) resident_host_pressure: &'static str,
    pub(crate) resident_soft_ceiling_mb: u64,
    pub(crate) resident_kept_mip_cap_mb: u64,
    pub(crate) resident_bar_uploads: (u64, u64),
    pub(crate) low_vram_active: bool,
    pub(crate) low_vram_auto_mip_drop: u32,
    pub(crate) low_vram_shared_spill_latched: bool,
    pub(crate) omm_policy: rt::OmmPolicySnapshot,
    pub(crate) omm_stats: rt::OmmTelemetrySnapshot,
    pub(crate) csm_stats: csm_stagger::StaggerSnapshot,
    pub(crate) coalesce_stats: crate::pegasus_coalesce::CoalesceSnapshot,
    pub(crate) framegraph_enabled: bool,
    pub(crate) framegraph_scoped_barriers: bool,
    pub(crate) framegraph_unified_arena: bool,
    pub(crate) framegraph_dag: bool,
    pub(crate) framegraph_dag_wave_pack: bool,
    pub(crate) framegraph_parallel_replay: bool,
    pub(crate) framegraph_auto_async: bool,
    pub(crate) framegraph_mega_indirect: bool,
    pub(crate) framegraph_mega_indirect_gpu: bool,
    pub(crate) framegraph_rt_superbatch: bool,
    pub(crate) framegraph_stats: pegasus_framegraph::TelemetrySnapshot,
    pub(crate) framegraph_mega_stats: crate::omnissiah_mega_indirect::MegaTelemetrySnapshot,
    pub(crate) framegraph_rt_superbatch_stats: rt::SuperBatchSnapshot,
    pub(crate) framegraph_rt_plugins: crate::omnissiah_rt_plugins::RtPluginsTelemetrySnapshot,
    pub(crate) submit_stats: crate::pegasus_submit::SubmitWaiterSnapshot,
    pub(crate) chronos: crate::chronos::ChronosSnapshot,
    pub(crate) upscaler_backend: &'static str,
    pub(crate) upscaler_scale: f32,
    pub(crate) fsr_version: Option<String>,
    pub(crate) rr_available: bool,
    pub(crate) rr_active: bool,
    pub(crate) rr_passes: u64,
    pub(crate) rr_hit_dist_passes: u64,
    pub(crate) fg_provider: Option<&'static str>,
    pub(crate) fg_extra_frames: u32,
    pub(crate) fg_stats: dlssfg::FgTelemetrySnapshot,
    pub(crate) dlssnr_stats: dlssnr::NrTelemetrySnapshot,
    pub(crate) scene_res: Option<[u32; 2]>,
    pub(crate) output_res: Option<[u32; 2]>,
    pub(crate) hdr_requested: bool,
    pub(crate) hdr_active: bool,
    pub(crate) hdr_paper_white_nits: f32,
    pub(crate) hdr_peak_nits: f32,
    pub(crate) hdr_world_space: &'static str,
    pub(crate) hdr_ui_space: &'static str,
    pub(crate) camera: Option<dlssfg::Camera>,
    pub(crate) log_errors: u64,
    pub(crate) log_warns: u64,
    pub(crate) draws_total: u64,
    pub(crate) dispatches_total: u64,
    pub(crate) draws_dropped_total: u64,
    pub(crate) pso_counts: [u64; 4],
    pub(crate) low1_pct_of_median: f64,
    pub(crate) draw_sawtooth_sd: f64,
    pub(crate) commit_spare_gib: Option<f64>,
    pub(crate) rr_hit_dist_pct: Option<f64>,
    pub(crate) warpforge: crate::latewarp::WarpStatusSnapshot,
    pub(crate) warp_auto_cal_locked: (bool, bool),
    pub(crate) warp_rad_per_count: (f64, f64),
    pub(crate) shadow_atlas_counts: (u64, u64, u64),
    pub(crate) barriers_zero_work: (u64, u64, u64),
    pub(crate) async_rt_counts: (u64, u64, u64),
    pub(crate) blas_vault: rt::vault::VaultTelemetry,
    pub(crate) hud_stages_ms: [f32; 6],
    pub(crate) stall_attribution: crate::stall_prof::StallStateSnapshot,
    pub(crate) sentinel_enabled: bool,
    pub(crate) sentinel_ring_30: Vec<crate::sentinel::FrameRecord>,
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
            return pegasus_core::sim::clamp_physical_ram_for_process(
                msx.ullTotalPhys,
                msx.ullAvailPhys,
                host::resident_private_bytes(),
            );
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
pub(crate) fn capture_state(
    frame_idx: u64,
    pix_wpix: Option<String>,
    anomaly_tag: Option<String>,
) -> CapturedState {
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
    let kept_mip_cap_bytes = resident::kept_mip_ceiling_for_split(
        soft_ceiling_bytes,
        host::total_physical_ram().unwrap_or(0),
        resident::vram_pressure(),
        resident::host_memory_pressure(),
        resident::last_avail_phys(),
        resident::last_commit_spare(),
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
        dlss::XESS => "XeSS",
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

    let console = crate::console::current().name();
    let (hdr_world_space, hdr_ui_space) = crate::planes::plane_space_labels();
    let rr_active = dlss::ray_reconstruction_active();
    let rr_passes = rr::passes();
    let rr_hit_dist_passes = rr::hit_distance_passes();
    let rr_hit_dist_pct = if rr_active && rr_passes > 0 {
        Some(((rr_hit_dist_passes as f64 / rr_passes as f64) * 100.0).clamp(0.0, 100.0))
    } else {
        None
    };
    let frametimes = super::snapshot_frametimes();
    let low1_pct_of_median = super::compute_low1_pct_of_median(&frametimes);
    let draw_sawtooth_sd = super::snapshot_draw_sawtooth_sd();
    let commit_spare_gib = host::commit_status().map(|c| c.spare as f64 / 1_073_741_824.0);
    let warpforge = crate::latewarp::status_snapshot();
    let (warp_auto_cal_locked, warp_rad_per_count) =
        pegasus_core::warp_input::calibration_telemetry();
    let shadow_atlas_counts = crate::shadow_atlas::counters_snapshot();
    let barriers_zero_work = crate::barriers::zero_work_counters();
    let async_rt_counts = crate::pegasus_async::counters_snapshot();
    let blas_vault = rt::vault_telemetry();
    let hud_stages_ms = crate::hud_telemetry::latest_latency_snapshot().stages_ms;
    let sentinel_enabled = crate::sentinel::is_enabled();
    let sentinel_ring_30 = if sentinel_enabled {
        crate::sentinel::snapshot_last_n_frames(30)
    } else {
        Vec::new()
    };

    CapturedState {
        frame_idx,
        timestamp_utc: format_utc_iso_now(),
        anomaly_tag,
        pix_wpix,
        console,
        anvilsim: pegasus_core::sim::envelope(),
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
        resident_vram_pressure: resident::vram_pressure().label(),
        resident_host_pressure: resident::host_memory_pressure().label(),
        resident_soft_ceiling_mb: soft_ceiling_bytes >> 20,
        resident_kept_mip_cap_mb: kept_mip_cap_bytes >> 20,
        resident_bar_uploads: resident::bar_upload_totals(),
        low_vram_active: low_vram::is_active(),
        low_vram_auto_mip_drop: low_vram::auto_mip_drop(),
        low_vram_shared_spill_latched: low_vram::is_shared_spill_latched(),
        omm_policy: rt::omm_policy_snapshot(),
        omm_stats: rt::omm_telemetry_snapshot(),
        csm_stats: csm_stagger::snapshot(),
        coalesce_stats: crate::pegasus_coalesce::snapshot(),
        framegraph_enabled: pegasus_framegraph::framegraph_enabled(),
        framegraph_scoped_barriers: pegasus_framegraph::scoped_barriers_enabled(),
        framegraph_unified_arena: pegasus_framegraph::unified_arena_enabled(),
        framegraph_dag: pegasus_framegraph::dag_enabled(),
        framegraph_dag_wave_pack: pegasus_framegraph::dag_wave_pack_enabled(),
        framegraph_parallel_replay: pegasus_framegraph::parallel_replay_enabled(),
        framegraph_auto_async: pegasus_framegraph::auto_async_enabled(),
        framegraph_mega_indirect: pegasus_framegraph::mega_indirect_enabled(),
        framegraph_mega_indirect_gpu: crate::omnissiah_mega_indirect::opt_fg_mega_indirect_gpu(),
        framegraph_rt_superbatch: crate::perf_flags::opt_fg_rt_superbatch(),
        framegraph_stats: pegasus_framegraph::snapshot_cumulative(),
        framegraph_mega_stats: crate::omnissiah_mega_indirect::cumulative_telemetry_snapshot(),
        framegraph_rt_superbatch_stats: rt::superbatch_telemetry_snapshot(),
        framegraph_rt_plugins: crate::omnissiah_rt_plugins::telemetry_snapshot(),
        submit_stats: crate::pegasus_submit::snapshot(),
        chronos: crate::chronos::snapshot(),
        upscaler_backend,
        upscaler_scale: dlss::active_scale(),
        fsr_version: crate::fsr::runtime_version(),
        rr_available: dlss::ray_reconstruction_available(),
        rr_active,
        rr_passes,
        rr_hit_dist_passes,
        fg_provider: dlssfg::active_provider().map(|p| p.label()),
        fg_extra_frames: dlssfg::extra_frames(),
        fg_stats: dlssfg::telemetry_snapshot(),
        dlssnr_stats: dlssnr::telemetry_snapshot(),
        scene_res,
        output_res,
        hdr_requested: crate::hdr::hdr_enabled(),
        hdr_active: crate::hdr::hdr_active(),
        hdr_paper_white_nits: crate::hdr::paper_white(),
        hdr_peak_nits: crate::hdr::peak_nits(),
        hdr_world_space,
        hdr_ui_space,
        camera: dlssfg::read_camera(),
        log_errors,
        log_warns,
        draws_total: crate::draw::drawn(),
        dispatches_total: crate::draw::dispatched(),
        draws_dropped_total: crate::draw::drops_so_far(),
        pso_counts: crate::pipeline::pso_counts(),
        low1_pct_of_median,
        draw_sawtooth_sd,
        commit_spare_gib,
        rr_hit_dist_pct,
        warpforge,
        warp_auto_cal_locked,
        warp_rad_per_count,
        shadow_atlas_counts,
        barriers_zero_work,
        async_rt_counts,
        blas_vault,
        hud_stages_ms,
        stall_attribution: crate::stall_prof::capture_state_snapshot(),
        sentinel_enabled,
        sentinel_ring_30,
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
    w.key_opt_str("anomaly_tag", st.anomaly_tag.as_deref());
    w.key_str("console_profile", st.console);
    w.key_opt_str("pix_wpix", st.pix_wpix.as_deref());

    // AnvilSim simulated mid-range hardware envelope
    w.key_object("anvilsim");
    w.key_str("engine", pegasus_core::sim::SUBSYSTEM_IDENTITY);
    w.key_bool("active", st.anvilsim.active);
    w.key_opt_u64("vram_mb", st.anvilsim.vram_mb);
    w.key_opt_u64("ram_mb", st.anvilsim.ram_mb);
    w.key_opt_u64("commit_mb", st.anvilsim.commit_mb);
    w.key_bool("no_rebar", st.anvilsim.no_rebar);
    w.end_object();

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
    w.key_u64("fg_native_frames", st.fg_stats.native_frames);
    w.key_u64("fg_gen_frames", st.fg_stats.gen_frames);
    w.key_u64("fg_presents", st.fg_stats.presents);
    w.key_u64("fg_bypassed", st.fg_stats.bypassed);
    w.key_u64("fg_no_input", st.fg_stats.no_input);
    w.key_u64("fg_no_cam", st.fg_stats.no_cam);
    w.key_u64("fg_fails", st.fg_stats.fails);
    w.key_u64("fg_dropped_gen", st.fg_stats.dropped_gen);
    w.key_str("fg_movie_gate_mode", st.fg_stats.movie_gate_mode);
    w.key_bool("fg_movie_gate_active", st.fg_stats.movie_gate_active);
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
    w.key_str("vram_pressure", st.resident_vram_pressure);
    w.key_str("host_pressure", st.resident_host_pressure);
    w.key_u64("soft_ceiling_mb", st.resident_soft_ceiling_mb);
    w.key_u64("kept_mip_cap_mb", st.resident_kept_mip_cap_mb);
    w.key_u64("bar_upload_allocs", st.resident_bar_uploads.0);
    w.key_f64(
        "bar_upload_mb",
        st.resident_bar_uploads.1 as f64 / 1_048_576.0,
    );
    w.end_object();

    w.key_object("low_vram");
    w.key_bool("active", st.low_vram_active);
    w.key_u64("auto_mip_drop", u64::from(st.low_vram_auto_mip_drop));
    w.key_bool("shared_spill_latched", st.low_vram_shared_spill_latched);
    w.key_u64(
        "shared_spill_watermark_mib",
        low_vram::SHARED_SPILL_WATERMARK_MIB,
    );
    w.key_u64("budget_debounce_mib", low_vram::BUDGET_DEBOUNCE_MIB);
    w.end_object();

    w.key_object("iron_bind");
    w.key_str("engine", crate::draw::IRON_BIND_IDENTITY);
    w.end_object();

    w.key_object("chronos_dial");
    w.key_str("engine", "ChronosDial");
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

    w.key_object("framegraph");
    w.key_str("dag_engine", pegasus_framegraph::DAG_IDENTITY);
    w.key_bool("enabled", st.framegraph_enabled);
    w.key_bool("scoped_barriers", st.framegraph_scoped_barriers);
    w.key_bool("unified_arena", st.framegraph_unified_arena);
    w.key_bool("dag", st.framegraph_dag);
    w.key_bool("dag_wave_pack", st.framegraph_dag_wave_pack);
    w.key_bool("parallel_replay", st.framegraph_parallel_replay);
    w.key_bool("auto_async", st.framegraph_auto_async);
    w.key_bool("mega_indirect", st.framegraph_mega_indirect);
    w.key_bool("mega_indirect_gpu", st.framegraph_mega_indirect_gpu);
    w.key_bool("rt_superbatch", st.framegraph_rt_superbatch);
    w.key_u64(
        "scoped_buf_barriers",
        st.framegraph_stats.scoped_buf_barriers,
    );
    w.key_u64(
        "global_barriers_killed",
        st.framegraph_stats.global_barriers_killed,
    );
    w.key_u64(
        "global_barriers_kept",
        st.framegraph_stats.global_barriers_kept,
    );
    w.key_u64("buf_resolve_shadow", st.framegraph_stats.buf_resolve_shadow);
    w.key_u64(
        "buf_resolve_heapfeed",
        st.framegraph_stats.buf_resolve_heapfeed,
    );
    w.key_u64("buf_resolve_pieces", st.framegraph_stats.buf_resolve_pieces);
    w.key_u64("buf_resolve_miss", st.framegraph_stats.buf_resolve_miss);
    w.key_u64(
        "buf_barriers_coalesced",
        st.framegraph_stats.buf_barriers_coalesced,
    );
    w.key_u64("arena_allocs", st.framegraph_stats.arena_allocs);
    w.key_u64("arena_reuses", st.framegraph_stats.arena_reuses);
    w.key_u64("dag_passes_tracked", st.framegraph_stats.dag_passes_tracked);
    w.key_u64("dag_nodes_compiled", st.framegraph_stats.dag_nodes_compiled);
    w.key_u64("dag_waves_packed", st.framegraph_stats.dag_waves_packed);
    w.key_u64(
        "dag_barriers_pruned",
        st.framegraph_stats.dag_barriers_pruned,
    );
    w.key_u64("dag_opaque_fences", st.framegraph_stats.dag_opaque_fences);
    w.key_u64(
        "dag_compute_nodes_tracked",
        st.framegraph_stats.dag_compute_nodes_tracked,
    );
    w.key_u64(
        "dag_buffer_globals_pruned",
        st.framegraph_stats.dag_buffer_globals_pruned,
    );
    w.key_u64(
        "parallel_replay_batches",
        st.framegraph_stats.parallel_replay_batches,
    );
    w.key_u64(
        "parallel_replay_lists",
        st.framegraph_stats.parallel_replay_lists,
    );
    w.key_u64(
        "async_passes_dispatched",
        st.framegraph_stats.async_passes_dispatched,
    );
    w.key_u64(
        "async_waves_offloaded",
        st.framegraph_stats.async_waves_offloaded,
    );
    w.key_u64(
        "mega_indirect_batches",
        st.framegraph_mega_stats
            .mega_batches_out
            .max(st.framegraph_stats.mega_indirect_batches),
    );
    w.key_u64("mega_draws_in", st.framegraph_mega_stats.mega_draws_in);
    w.key_u64(
        "mega_batches_out",
        st.framegraph_mega_stats.mega_batches_out,
    );
    w.key_u64(
        "mega_draws_collapsed",
        st.framegraph_mega_stats.mega_draws_collapsed,
    );
    w.key_u64(
        "mega_direct_collapsed",
        st.framegraph_mega_stats.mega_direct_collapsed,
    );
    w.key_u64(
        "mega_indirect_collapsed",
        st.framegraph_mega_stats.mega_indirect_collapsed,
    );
    w.key_u64(
        "mega_gather_dispatches",
        st.framegraph_mega_stats.mega_gather_dispatches,
    );
    w.key_u64(
        "mega_gather_bursts",
        st.framegraph_mega_stats.mega_gather_bursts,
    );
    w.key_u64(
        "mega_sigs_cached",
        st.framegraph_mega_stats.mega_sigs_cached,
    );
    w.key_u64(
        "mega_flushes_barrier",
        st.framegraph_mega_stats.mega_flushes_barrier,
    );
    w.key_u64(
        "mega_flushes_state",
        st.framegraph_mega_stats.mega_flushes_state,
    );
    w.key_u64(
        "mega_flushes_noop_elided",
        st.framegraph_mega_stats.mega_flushes_noop_elided,
    );
    w.key_u64(
        "rt_superbatch_calls_in",
        st.framegraph_rt_superbatch_stats.calls_in,
    );
    w.key_u64(
        "rt_superbatch_flushes_out",
        st.framegraph_rt_superbatch_stats.flushes_out,
    );
    w.key_u64(
        "rt_superbatch_blases_total",
        st.framegraph_rt_superbatch_stats.blases_total,
    );
    w.key_u64(
        "rt_superbatch_blases_fused",
        st.framegraph_rt_superbatch_stats.blases_fused,
    );
    w.key_u64(
        "rt_superbatch_tlases_total",
        st.framegraph_rt_superbatch_stats.tlases_total,
    );
    w.key_u64(
        "rt_superbatch_tlases_fused",
        st.framegraph_rt_superbatch_stats.tlases_fused,
    );
    w.key_u64(
        "rt_superbatch_scratch_barriers_absorbed",
        st.framegraph_rt_superbatch_stats.scratch_barriers_absorbed,
    );
    w.end_object();

    w.key_object("warpforge");
    w.key_bool("enabled", st.warpforge.enabled);
    w.key_str("requested_backend", st.warpforge.requested_backend.as_str());
    w.key_str(
        "effective_backend",
        st.warpforge.effective_backend.hud_tag(),
    );
    w.key_f64("turn_latency_ms", f64::from(st.warpforge.turn_latency_ms));
    w.key_f64("last_delta_deg", f64::from(st.warpforge.last_delta_deg));
    w.key_str("bypass", st.warpforge.bypass.hud_tag());
    w.key_f64("draw_ahead", f64::from(st.warpforge.draw_ahead));
    w.key_f64("input_delay_ms", f64::from(st.warpforge.input_delay_ms));
    w.key_f64("sensitivity", f64::from(st.warpforge.sensitivity));
    w.key_u64("warped_frames", st.warpforge.warped_frames);
    w.key_u64(
        "warped_generated_frames",
        st.warpforge.warped_generated_frames,
    );
    w.key_u64("bypassed_frames", st.warpforge.bypassed_frames);
    w.key_u64("zero_motion_skips", st.warpforge.zero_motion_skips);
    w.key_bool("auto_cal_locked_x", st.warp_auto_cal_locked.0);
    w.key_bool("auto_cal_locked_y", st.warp_auto_cal_locked.1);
    w.key_f64("rad_per_count_x", st.warp_rad_per_count.0);
    w.key_f64("rad_per_count_y", st.warp_rad_per_count.1);
    w.end_object();

    w.key_object("shadow_atlas");
    w.key_u64("backups", st.shadow_atlas_counts.0);
    w.key_u64("unpacks", st.shadow_atlas_counts.1);
    w.key_u64("restores", st.shadow_atlas_counts.2);
    w.end_object();

    w.key_object("zero_work_barriers");
    w.key_u64("pruned_globals", st.barriers_zero_work.0);
    w.key_u64("pruned_noop", st.barriers_zero_work.1);
    w.key_u64("merged_calls", st.barriers_zero_work.2);
    w.end_object();

    w.key_object("async_rt");
    w.key_u64("batches", st.async_rt_counts.0);
    w.key_u64("dxr_builds", st.async_rt_counts.1);
    w.key_u64("splits", st.async_rt_counts.2);
    w.end_object();

    w.key_object("blas_vault");
    w.key_u64("hits", st.blas_vault.hits);
    w.key_u64("misses", st.blas_vault.misses);
    w.key_u64("parks", st.blas_vault.parks);
    w.key_u64("evictions", st.blas_vault.evictions);
    w.key_u64("compactions", st.blas_vault.compactions);
    w.key_f64(
        "compacted_saved_mb",
        st.blas_vault.compacted_saved_bytes as f64 / 1_048_576.0,
    );
    w.key_f64("parked_mb", st.blas_vault.parked_bytes as f64 / 1_048_576.0);
    w.key_u64("parked_count", st.blas_vault.parked_count);
    w.key_f64("cap_mb", st.blas_vault.cap_bytes as f64 / 1_048_576.0);
    w.key_u64("refit_decimated", st.blas_vault.refit_decimated);
    w.key_u64("refit_full", st.blas_vault.refit_full);
    w.end_object();

    w.key_object("hud_telemetry");
    w.key_f64("sim_ms", f64::from(st.hud_stages_ms[0]));
    w.key_f64("sub_ms", f64::from(st.hud_stages_ms[1]));
    w.key_f64("prs_ms", f64::from(st.hud_stages_ms[2]));
    w.key_f64("drv_ms", f64::from(st.hud_stages_ms[3]));
    w.key_f64("que_ms", f64::from(st.hud_stages_ms[4]));
    w.key_f64("gpu_ms", f64::from(st.hud_stages_ms[5]));
    w.end_object();

    w.key_object("timecycle_overrides");
    for (k, v) in &st.hle.timecycle_overrides {
        w.key_f64(k, f64::from(*v));
    }
    w.end_object();

    w.key_object("framegraph_rt_plugins");
    w.key_bool("rt_water_active", st.framegraph_rt_plugins.rt_water_active);
    w.key_bool(
        "rt_lights_active",
        st.framegraph_rt_plugins.rt_lights_active,
    );
    w.key_u64("rt_water_swaps", st.framegraph_rt_plugins.rt_water_swaps);
    w.key_u64(
        "rt_water_twin_swaps",
        st.framegraph_rt_plugins.rt_water_twin_swaps,
    );
    w.key_u64(
        "rt_water_budget_swaps",
        st.framegraph_rt_plugins.rt_water_budget_swaps,
    );
    w.key_u64("rt_lights_swaps", st.framegraph_rt_plugins.rt_lights_swaps);
    w.key_u64(
        "rt_lights_local_swaps",
        st.framegraph_rt_plugins.rt_lights_local_swaps,
    );
    w.key_u64(
        "rt_lights_dir_swaps",
        st.framegraph_rt_plugins.rt_lights_dir_swaps,
    );
    w.key_u64(
        "scene_handles_captured",
        st.framegraph_rt_plugins.scene_handles_captured,
    );
    w.key_u64("tlas_gpu_va", st.framegraph_rt_plugins.tlas_gpu_va);
    w.key_bool("has_gbuffer", st.framegraph_rt_plugins.has_gbuffer);
    w.key_bool(
        "has_water_targets",
        st.framegraph_rt_plugins.has_water_targets,
    );
    w.key_bool(
        "has_light_buffer",
        st.framegraph_rt_plugins.has_light_buffer,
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

    w.key_object("chronos");
    w.key_bool("enabled", st.chronos.enabled);
    w.key_str("regime", st.chronos.regime);
    w.key_u64("flush_chunk_limit", st.chronos.flush_chunk_limit as u64);
    w.key_u64("hot_window_us", st.chronos.hot_window_us);
    w.key_u64("transitions", st.chronos.transitions);
    w.key_f64("ema_unsent_ms", st.chronos.ema_unsent_ms);
    w.key_f64("ema_gpu_active_ms", st.chronos.ema_gpu_active_ms);
    w.end_object();

    w.key_object("scaleform_prompts");
    w.key_str("preference", &st.hle.prompt_preference);
    w.key_str("context", &st.hle.prompt_context);
    w.key_str("active_style", &st.hle.prompt_active_style);
    w.key_str("active_device", &st.hle.prompt_active_device);
    w.key_bool("live_refresh", st.hle.prompt_live_refresh);
    w.key_u64("live_swaps", st.hle.prompt_live_swaps);
    w.end_object();

    w.key_object("hdr10");
    w.key_str("engine", crate::hdr::HDR_IDENTITY);
    w.key_bool("requested", st.hdr_requested);
    w.key_bool("active", st.hdr_active);
    w.key_f64("paper_white_nits", f64::from(st.hdr_paper_white_nits));
    w.key_f64("peak_nits", f64::from(st.hdr_peak_nits));
    w.key_str("world_space", st.hdr_world_space);
    w.key_str("ui_space", st.hdr_ui_space);
    w.end_object();

    w.key_object("dlssnr");
    w.key_bool("available", st.dlssnr_stats.available);
    w.key_bool("requested", st.dlssnr_stats.requested);
    w.key_bool("active", st.dlssnr_stats.active);
    w.key_opt_str(
        "unavailable_reason",
        st.dlssnr_stats.unavailable_reason.as_deref(),
    );
    w.key_str("preset", st.dlssnr_stats.preset);
    w.key_u64("style", u64::from(st.dlssnr_stats.style));
    w.key_f64("intensity", f64::from(st.dlssnr_stats.intensity));
    w.key_f64("scale", f64::from(st.dlssnr_stats.scale));
    w.key_u64("scale_pct", u64::from(st.dlssnr_stats.scale_pct));
    w.key_u32_array("working_res", &st.dlssnr_stats.work_res);
    w.key_u32_array("output_res", &st.dlssnr_stats.output_res);
    w.key_u64("evaluated", st.dlssnr_stats.evaluated_frames);
    w.key_u64("skipped", st.dlssnr_stats.skipped_frames);
    w.key_u64("skipped_menu", st.dlssnr_stats.skipped_menu);
    w.key_u64("resets", st.dlssnr_stats.resets);
    w.key_u64("fails", st.dlssnr_stats.fails);
    w.key_f64("gpu_eval_ms", f64::from(st.dlssnr_stats.gpu_eval_ms));
    w.key_f64("gpu_total_ms", f64::from(st.dlssnr_stats.gpu_total_ms));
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

    // Signature pacing & quality telemetry
    w.key_object("pacing_signature");
    w.key_f64("low1_pct_of_median", st.low1_pct_of_median);
    w.key_f64("draw_sawtooth_sd", st.draw_sawtooth_sd);
    w.key_opt_f64("commit_spare_gib", st.commit_spare_gib);
    w.key_opt_f64("rr_hit_dist_pct", st.rr_hit_dist_pct);
    w.end_object();

    // Per-subsystem CPU/sync/streaming/RT stall & wait attribution
    w.key_object("stall_attribution");
    st.stall_attribution.write_json(&mut w);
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

    w.key_bool("sentinel_enabled", st.sentinel_enabled);
    if !st.sentinel_ring_30.is_empty() {
        w.key_array("sentinel_ring_30");
        for fr in &st.sentinel_ring_30 {
            fr.write_json(&mut w);
        }
        w.end_array();
    }

    w.end_object();
    let mut out = w.into_string();
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_json_exports_cumulative_fg_telemetry_under_upscaling() {
        let mut st = capture_state(42, None, Some(String::from("USER_MARKED_ANOMALY")));
        st.fg_provider = Some("DLSS");
        st.fg_extra_frames = 3;
        st.hle
            .timecycle_overrides
            .push((String::from("fog_density"), 0.5));
        st.sentinel_enabled = true;
        st.sentinel_ring_30.push(crate::sentinel::FrameRecord {
            frame_seq: 42,
            frame_ms: 14.5,
            ..Default::default()
        });
        st.fg_stats = dlssfg::FgTelemetrySnapshot {
            native_frames: 1200,
            gen_frames: 3600,
            presents: 4800,
            bypassed: 2,
            no_input: 5,
            no_cam: 1,
            fails: 0,
            dropped_gen: 3,
            movie_gate_mode: "off",
            movie_gate_active: false,
        };
        let json = format_state_json(&st);
        for needle in [
            "\"anvilsim\": {",
            "\"engine\": \"AnvilSim\"",
            "\"no_rebar\":",
            "\"low_vram\": {",
            "\"shared_spill_watermark_mib\": 1152",
            "\"budget_debounce_mib\": 288",
            "\"iron_bind\": {",
            "\"engine\": \"IronBind\"",
            "\"chronos_dial\": {",
            "\"engine\": \"ChronosDial\"",
            "\"dag_engine\": \"AegisDAG\"",
            "\"engine\": \"VesperHDR\"",
            "\"pacing_signature\": {",
            "\"low1_pct_of_median\":",
            "\"draw_sawtooth_sd\":",
            "\"commit_spare_gib\":",
            "\"rr_hit_dist_pct\":",
            "\"fg_native_frames\": 1200",
            "\"fg_gen_frames\": 3600",
            "\"fg_presents\": 4800",
            "\"fg_bypassed\": 2",
            "\"fg_no_input\": 5",
            "\"fg_no_cam\": 1",
            "\"fg_fails\": 0",
            "\"fg_dropped_gen\": 3",
            "\"fg_movie_gate_mode\": \"off\"",
            "\"fg_movie_gate_active\": false",
            "\"hdr10\": {",
            "\"paper_white_nits\":",
            "\"dlssnr\": {",
            "\"skipped_menu\":",
            "\"working_res\":",
            "\"vram_pressure\":",
            "\"host_pressure\":",
            "\"framegraph\": {",
            "\"parallel_replay\":",
            "\"scoped_buf_barriers\":",
            "\"global_barriers_killed\":",
            "\"global_barriers_kept\":",
            "\"buf_barriers_coalesced\":",
            "\"mega_draws_in\":",
            "\"mega_batches_out\":",
            "\"mega_draws_collapsed\":",
            "\"mega_direct_collapsed\":",
            "\"mega_indirect_collapsed\":",
            "\"mega_gather_dispatches\":",
            "\"mega_gather_bursts\":",
            "\"mega_flushes_noop_elided\":",
            "\"mega_indirect_gpu\":",
            "\"mega_sigs_cached\":",
            "\"dag_nodes_compiled\":",
            "\"dag_waves_packed\":",
            "\"dag_barriers_pruned\":",
            "\"dag_opaque_fences\":",
            "\"dag_compute_nodes_tracked\":",
            "\"dag_buffer_globals_pruned\":",
            "\"dag_wave_pack\":",
            "\"parallel_replay_batches\":",
            "\"parallel_replay_lists\":",
            "\"async_waves_offloaded\":",
            "\"rt_superbatch\":",
            "\"rt_superbatch_calls_in\":",
            "\"rt_superbatch_flushes_out\":",
            "\"rt_superbatch_blases_fused\":",
            "\"rt_superbatch_scratch_barriers_absorbed\":",
            "\"framegraph_rt_plugins\": {",
            "\"rt_water_active\":",
            "\"rt_lights_active\":",
            "\"rt_water_swaps\":",
            "\"rt_water_twin_swaps\":",
            "\"rt_water_budget_swaps\":",
            "\"rt_lights_swaps\":",
            "\"rt_lights_local_swaps\":",
            "\"rt_lights_dir_swaps\":",
            "\"scene_handles_captured\":",
            "\"has_gbuffer\":",
            "\"has_water_targets\":",
            "\"has_light_buffer\":",
            "\"chronos\": {",
            "\"enabled\":",
            "\"regime\":",
            "\"flush_chunk_limit\":",
            "\"hot_window_us\":",
            "\"transitions\":",
            "\"ema_unsent_ms\":",
            "\"ema_gpu_active_ms\":",
            "\"anomaly_tag\": \"USER_MARKED_ANOMALY\"",
            "\"warpforge\": {",
            "\"turn_latency_ms\":",
            "\"shadow_atlas\": {",
            "\"unpacks\":",
            "\"zero_work_barriers\": {",
            "\"async_rt\": {",
            "\"blas_vault\": {",
            "\"hud_telemetry\": {",
            "\"sim_ms\":",
            "\"timecycle_overrides\": {",
            "\"fog_density\": 0.5000",
            "\"sentinel_enabled\": true",
            "\"sentinel_ring_30\": [",
        ] {
            assert!(json.contains(needle), "missing {needle} in:\n{json}");
        }
    }
}
