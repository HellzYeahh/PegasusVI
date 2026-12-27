//! 1-frame on-demand GPU Pass X-Ray (`passes.json` & `passes.txt`).
//!
//! Collects per-pass shader stages, hashes, friendly names, replacement variants,
//! draw/dispatch counts & grid dimensions, active RT/DS/UAV formats & dimensions,
//! CSM stagger skip counts, OMM state, and hardware GPU durations (ms) strictly
//! on the single frame armed by `F10` (`diag_snapshot::is_recording()`).

use std::fmt::Write as _;
use std::sync::Mutex;

use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use super::json::JsonWriter;
use crate::pipeline::host::HostPipeline;

/// Execution kind for a recorded pass zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum PassKind {
    #[default]
    Other,
    ListOpen,
    Layer,
    Draw,
    Mesh,
    Dispatch,
    IndirectDraw,
    IndirectDispatch,
}

impl PassKind {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Other => "other",
            Self::ListOpen => "list_open",
            Self::Layer => "layer",
            Self::Draw => "draw",
            Self::Mesh => "mesh",
            Self::Dispatch => "dispatch",
            Self::IndirectDraw => "indirect_draw",
            Self::IndirectDispatch => "indirect_dispatch",
        }
    }
}

/// Shader stage entry inside a recorded pass.
#[derive(Debug, Clone)]
pub(crate) struct ShaderStageInfo {
    /// Short stage token (`VS`, `PS`, `MS`, `CS`, `GS`, `HS`, `DS`).
    pub(crate) stage: &'static str,
    pub(crate) hash: String,
    pub(crate) name: Option<String>,
    /// Replacement variant (`stock`, `replace`, `var-lds`, `full-rt`, `nvidia-od`, `counts`).
    pub(crate) variant: &'static str,
}

/// Format and dimension descriptor of a bound RT, DSV, or UAV texture/buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TargetInfo {
    pub(crate) format: String,
    pub(crate) format_id: i32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

/// Rich pass metadata attached to a `cardzones` zone entry during the captured frame.
#[derive(Debug, Clone, Default)]
pub(crate) struct ForensicPassMeta {
    pub(crate) kind: PassKind,
    pub(crate) shaders: Vec<ShaderStageInfo>,
    pub(crate) draw_count: u32,
    pub(crate) dispatch_count: u32,
    pub(crate) grid_dims: Option<[u32; 3]>,
    pub(crate) render_targets: Vec<TargetInfo>,
    pub(crate) depth_target: Option<TargetInfo>,
    pub(crate) uav_targets: Vec<TargetInfo>,
    pub(crate) csm_skipped_draws: u32,
}

/// One landed pass zone with resolved GPU duration in submission order.
#[derive(Debug, Clone)]
pub(crate) struct LandedPass {
    pub(crate) queue: &'static str,
    pub(crate) label: String,
    pub(crate) outer_scope: Option<&'static str>,
    pub(crate) gpu_ms: f64,
    pub(crate) begin_tick: u64,
    pub(crate) end_tick: u64,
    pub(crate) meta: ForensicPassMeta,
}

static LANDED_PASSES: Mutex<Vec<LandedPass>> = Mutex::new(Vec::new());

/// Clears any previously collected pass records ahead of a new snapshot frame.
pub(crate) fn clear() {
    LANDED_PASSES
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clear();
}

/// Appends resolved GPU pass entries landed from a single command list.
/// Ignores late-landing lists once `diag_snapshot` leaves the recording state so stale
/// entries (including `layer: diag_snapshot readback`) never linger after `take_all()`.
pub(crate) fn push_landed(batch: Vec<LandedPass>) {
    if batch.is_empty() || !super::is_recording() {
        return;
    }
    LANDED_PASSES
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .extend(batch);
}

/// Drains all landed passes recorded for the captured frame.
pub(crate) fn take_all() -> Vec<LandedPass> {
    std::mem::take(&mut *LANDED_PASSES.lock().unwrap_or_else(|p| p.into_inner()))
}

/// Non-blocking snapshot of the top `limit` heaviest landed GPU passes for Inquisitor
/// `GpuFrameBreakdown` attribution (returns empty if no passes are currently captured).
pub(crate) fn snapshot_top_gpu_passes(
    limit: usize,
) -> Vec<pegasus_core::inquisitor::GpuPassSample> {
    let Ok(guard) = LANDED_PASSES.try_lock() else {
        return Vec::new();
    };
    if guard.is_empty() {
        return Vec::new();
    }
    let mut ranked: Vec<&LandedPass> = guard
        .iter()
        .filter(|p| {
            p.gpu_ms > 0.0
                && p.label != super::targets::ZONE_DIAG_READBACK
                && !p.label.to_ascii_lowercase().contains("diag_snapshot")
        })
        .collect();
    ranked.sort_by(|a, b| b.gpu_ms.total_cmp(&a.gpu_ms));
    ranked
        .into_iter()
        .take(limit)
        .map(|p| {
            let shader_hash = p
                .meta
                .shaders
                .first()
                .and_then(|s| crate::inquisitor_bridge::parse_shader_hash_u64(&s.hash));
            pegasus_core::inquisitor::GpuPassSample {
                pass_name: p.label.clone(),
                gpu_ms: p.gpu_ms as f32,
                draws: p.meta.draw_count,
                dispatches: p.meta.dispatch_count,
                shader_hash,
            }
        })
        .collect()
}

/// Maps internal stage label (`vertex`, `pixel`, `compute`, `mesh`, ...) to short HLSL token.
pub(crate) fn stage_code(stage: &str) -> &'static str {
    match stage {
        "vertex" => "VS",
        "pixel" => "PS",
        "compute" => "CS",
        "mesh" => "MS",
        "geometry" => "GS",
        "hull" => "HS",
        "domain" => "DS",
        "amplification" => "AS",
        _ => "SH",
    }
}

/// Built-in friendly shader name lookup for key known RAGE/PegasusVI shaders,
/// falling back to `PEGASUS_SHADER_NAMES` when provided.
pub(crate) fn known_shader_name(hash: &str) -> Option<String> {
    if let Some(ext) = crate::cardzones::external_shader_name(hash) {
        return Some(ext);
    }
    let builtin = match hash {
        "b1eb5db361c10621" => "CS_DenoiseShadowMaskPoissonDisc",
        "c07823591d4c66c0" => "CS_DenoiseShadowMaskPoissonDiscPacked",
        "0ea6fac38d096770" => "CS_DenoiseShadowMaskLDS",
        "a7ea75e2653e54d1" => "CS_DenoiseShadowMaskLDSPacked",
        "04e36794ef6fdf63" => "CS_DenoiseShadowMask",
        "1963cfb471a3cf19" => "CS_DenoiseShadowMaskPacked",
        "96ccb14ef981fd85" => "CS_TraceShadowRays_Eighth",
        "0e64f14fae060d04" => "CS_TraceShadowRays_Quarter",
        "002e93a6cc2aa355" => "CS_TraceShadowRays_Half",
        "dbdbf36298727135" => "CS_TraceShadowRays_FullAdaptive",
        "07c93bfb77fecebb" => "CS_TraceShadowRays_Full",
        "191ecaed66eea3b1" => "CS_ShadowTiledCascades",
        "34fb51b8a0312e82" => "CS_GI_ScreenProbeResolve",
        "7c649c422f6208e4" => "PS_PostFX_CompositeToneMap",
        "6d7fe7745ab9c6d8" => "CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar",
        "41d9434155880e8a" => "CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed",
        "08e50a381bf0a55d" => "CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared",
        "8e5d070d8d4793ea" => "CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared_WithFar",
        "0fa0a1fcb90a8d21" => "CS_RaytraceVBuffer_ShaderBinning",
        "381ef16494cc782d" => "CS_RaytraceVBuffer_ShaderBinning_WithFar",
        _ => return None,
    };
    Some(builtin.to_owned())
}

/// Builds shader-stage metadata list for a bound [`HostPipeline`].
pub(crate) fn shaders_of_pipeline(pipeline: &HostPipeline) -> Vec<ShaderStageInfo> {
    pipeline
        .stages
        .iter()
        .map(|st| {
            let tr = st.translated();
            ShaderStageInfo {
                stage: stage_code(st.shader.stage),
                hash: st.shader.hash.clone(),
                name: known_shader_name(&st.shader.hash),
                variant: tr.override_variant,
            }
        })
        .collect()
}

/// Human-readable DXGI format name for common D3D12 texture formats.
pub(crate) fn dxgi_format_name(fmt: DXGI_FORMAT) -> String {
    let known = match fmt.0 {
        0 => "UNKNOWN",
        1 => "R32G32B32A32_TYPELESS",
        2 => "R32G32B32A32_FLOAT",
        3 => "R32G32B32A32_UINT",
        9 => "R16G16B16A16_TYPELESS",
        10 => "R16G16B16A16_FLOAT",
        11 => "R16G16B16A16_UNORM",
        12 => "R16G16B16A16_UINT",
        13 => "R16G16B16A16_SNORM",
        15 => "R32G32_TYPELESS",
        16 => "R32G32_FLOAT",
        17 => "R32G32_UINT",
        19 => "R32G8X24_TYPELESS",
        20 => "D32_FLOAT_S8X24_UINT",
        21 => "R32_FLOAT_X8X24_TYPELESS",
        23 => "R10G10B10A2_TYPELESS",
        24 => "R10G10B10A2_UNORM",
        25 => "R10G10B10A2_UINT",
        26 => "R11G11B10_FLOAT",
        27 => "R8G8B8A8_TYPELESS",
        28 => "R8G8B8A8_UNORM",
        29 => "R8G8B8A8_UNORM_SRGB",
        30 => "R8G8B8A8_UINT",
        31 => "R8G8B8A8_SNORM",
        33 => "R16G16_TYPELESS",
        34 => "R16G16_FLOAT",
        35 => "R16G16_UNORM",
        36 => "R16G16_UINT",
        37 => "R16G16_SNORM",
        39 => "R32_TYPELESS",
        40 => "D32_FLOAT",
        41 => "R32_FLOAT",
        42 => "R32_UINT",
        44 => "R24G8_TYPELESS",
        45 => "D24_UNORM_S8_UINT",
        46 => "R24_UNORM_X8_TYPELESS",
        48 => "R8G8_TYPELESS",
        49 => "R8G8_UNORM",
        50 => "R8G8_UINT",
        51 => "R8G8_SNORM",
        53 => "R16_TYPELESS",
        54 => "R16_FLOAT",
        55 => "D16_UNORM",
        56 => "R16_UNORM",
        57 => "R16_UINT",
        60 => "R8_TYPELESS",
        61 => "R8_UNORM",
        62 => "R8_UINT",
        67 => "R9G9B9E5_SHAREDEXP",
        87 => "B8G8R8A8_UNORM",
        88 => "B8G8R8X8_UNORM",
        90 => "B8G8R8A8_TYPELESS",
        91 => "B8G8R8A8_UNORM_SRGB",
        other => return format!("DXGI_FORMAT({other})"),
    };
    known.to_owned()
}

/// Summary context attached to the `passes.json` & `passes.txt` outputs.
pub(crate) struct PassFrameContext {
    pub(crate) frame_idx: u64,
    pub(crate) csm_stagger_skipped_frame: u64,
    pub(crate) omm_active: bool,
    pub(crate) omm_force_opaque: bool,
}

/// Formats `passes.json` with frame summary and every executed pass in submission order.
pub(crate) fn format_passes_json(passes: &[LandedPass], ctx: &PassFrameContext) -> String {
    let mut w = JsonWriter::with_capacity(passes.len().saturating_mul(320) + 1024);
    let total_gfx_ms: f64 = passes
        .iter()
        .filter(|p| p.queue == "graphics")
        .fold(0.0f64, |acc, p| acc + p.gpu_ms);
    let total_cmp_ms: f64 = passes
        .iter()
        .filter(|p| p.queue == "compute")
        .fold(0.0f64, |acc, p| acc + p.gpu_ms);
    let total_draws: u64 = passes.iter().map(|p| u64::from(p.meta.draw_count)).sum();
    let total_dispatches: u64 = passes
        .iter()
        .map(|p| u64::from(p.meta.dispatch_count))
        .sum();

    w.begin_object();
    w.key_u64("frame_idx", ctx.frame_idx);
    w.key_u64("pass_count", passes.len() as u64);
    w.key_f64("total_graphics_gpu_ms", total_gfx_ms);
    w.key_f64("total_compute_gpu_ms", total_cmp_ms);
    w.key_u64("total_draws", total_draws);
    w.key_u64("total_dispatches", total_dispatches);
    w.key_u64("csm_stagger_skipped_draws", ctx.csm_stagger_skipped_frame);
    w.key_bool("omm_active", ctx.omm_active);
    w.key_bool("omm_force_opaque", ctx.omm_force_opaque);

    w.key_array("passes");
    for (idx, p) in passes.iter().enumerate() {
        w.begin_object();
        w.key_u64("pass_index", idx as u64);
        w.key_str("queue", p.queue);
        w.key_str("kind", p.meta.kind.as_str());
        w.key_str("label", &p.label);
        w.key_opt_str("outer_scope", p.outer_scope);
        w.key_f64("gpu_ms", p.gpu_ms);
        w.key_u64("begin_tick", p.begin_tick);
        w.key_u64("end_tick", p.end_tick);
        w.key_u64("draw_count", u64::from(p.meta.draw_count));
        w.key_u64("dispatch_count", u64::from(p.meta.dispatch_count));
        w.key_opt_u32_array("grid_dims", p.meta.grid_dims.as_ref().map(|g| g.as_slice()));
        w.key_u64("csm_stagger_skipped", u64::from(p.meta.csm_skipped_draws));
        w.key_bool("omm_active", ctx.omm_active);

        w.key_array("shaders");
        for s in &p.meta.shaders {
            w.begin_object();
            w.key_str("stage", s.stage);
            w.key_str("hash", &s.hash);
            w.key_opt_str("name", s.name.as_deref());
            w.key_str("variant", s.variant);
            w.end_object();
        }
        w.end_array();

        w.key_array("render_targets");
        for rt in &p.meta.render_targets {
            write_target_json(&mut w, rt);
        }
        w.end_array();

        if let Some(ds) = &p.meta.depth_target {
            w.key_object("depth_target");
            w.key_str("format", &ds.format);
            w.key_i64("format_id", i64::from(ds.format_id));
            w.key_u64("width", u64::from(ds.width));
            w.key_u64("height", u64::from(ds.height));
            w.end_object();
        } else {
            w.key_null("depth_target");
        }

        w.key_array("uav_targets");
        for uav in &p.meta.uav_targets {
            write_target_json(&mut w, uav);
        }
        w.end_array();
        w.end_object();
    }
    w.end_array();
    w.end_object();
    let mut out = w.into_string();
    out.push('\n');
    out
}

fn write_target_json(w: &mut JsonWriter, t: &TargetInfo) {
    w.begin_object();
    w.key_str("format", &t.format);
    w.key_i64("format_id", i64::from(t.format_id));
    w.key_u64("width", u64::from(t.width));
    w.key_u64("height", u64::from(t.height));
    w.end_object();
}

/// Formats human-readable `passes.txt` (summary + top-20 hottest passes + full submission-order ledger).
pub(crate) fn format_passes_txt(passes: &[LandedPass], ctx: &PassFrameContext) -> String {
    let mut out = String::with_capacity(passes.len().saturating_mul(180) + 1024);
    let total_gfx_ms: f64 = passes
        .iter()
        .filter(|p| p.queue == "graphics")
        .fold(0.0f64, |acc, p| acc + p.gpu_ms);
    let total_cmp_ms: f64 = passes
        .iter()
        .filter(|p| p.queue == "compute")
        .fold(0.0f64, |acc, p| acc + p.gpu_ms);
    let total_draws: u64 = passes.iter().map(|p| u64::from(p.meta.draw_count)).sum();
    let total_dispatches: u64 = passes
        .iter()
        .map(|p| u64::from(p.meta.dispatch_count))
        .sum();

    let _ = writeln!(
        out,
        "PegasusVI 1-Frame GPU Pass X-Ray — Frame {}",
        ctx.frame_idx
    );
    let _ = writeln!(
        out,
        "Passes: {} | Graphics GPU: {:.3} ms | Compute GPU: {:.3} ms | Draws: {} | Dispatches: {} | CSM Stagger Skipped: {} | OMM: {} (FORCE_OPAQUE: {})",
        passes.len(),
        total_gfx_ms,
        total_cmp_ms,
        total_draws,
        total_dispatches,
        ctx.csm_stagger_skipped_frame,
        if ctx.omm_active { "ON" } else { "OFF" },
        if ctx.omm_force_opaque { "ON" } else { "OFF" },
    );
    let _ = writeln!(out);

    let mut ranked: Vec<(usize, &LandedPass)> = passes.iter().enumerate().collect();
    ranked.sort_by(|a, b| b.1.gpu_ms.total_cmp(&a.1.gpu_ms));
    let _ = writeln!(out, "=== Top 20 Hottest Passes ===");
    for (idx, p) in ranked.into_iter().take(20) {
        let _ = writeln!(
            out,
            "  #{idx:04} [{:<8}] {:7.3} ms | {:<16} | {}",
            p.queue,
            p.gpu_ms,
            p.meta.kind.as_str(),
            describe_pass_line(p)
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "=== Full Submission Order ({} passes) ===",
        passes.len()
    );
    for (idx, p) in passes.iter().enumerate() {
        let _ = writeln!(
            out,
            "#{idx:04} [{:<8}] {:7.3} ms | {:<16} | {}",
            p.queue,
            p.gpu_ms,
            p.meta.kind.as_str(),
            describe_pass_line(p)
        );
    }
    out
}

fn describe_pass_line(p: &LandedPass) -> String {
    let mut s = String::with_capacity(160);
    if p.meta.shaders.is_empty() {
        s.push_str(&p.label);
    } else {
        for (i, sh) in p.meta.shaders.iter().enumerate() {
            if i != 0 {
                s.push_str(" + ");
            }
            let _ = write!(s, "{}:{}", sh.stage, sh.hash);
            if let Some(name) = &sh.name {
                let _ = write!(s, "({name})");
            }
            if sh.variant != "stock" {
                let _ = write!(s, "[{}]", sh.variant);
            }
        }
    }
    if p.meta.draw_count > 0 {
        let _ = write!(s, " | draws={}", p.meta.draw_count);
    }
    if p.meta.dispatch_count > 0 {
        let _ = write!(s, " | dispatches={}", p.meta.dispatch_count);
    }
    if let Some([gx, gy, gz]) = p.meta.grid_dims {
        let _ = write!(s, " | grid={gx}x{gy}x{gz}");
    }
    if !p.meta.render_targets.is_empty() {
        s.push_str(" | RT=[");
        for (i, rt) in p.meta.render_targets.iter().enumerate() {
            if i != 0 {
                s.push(',');
            }
            let _ = write!(s, "{}x{} {}", rt.width, rt.height, rt.format);
        }
        s.push(']');
    }
    if let Some(ds) = &p.meta.depth_target {
        let _ = write!(s, " | DS={}x{} {}", ds.width, ds.height, ds.format);
    }
    if !p.meta.uav_targets.is_empty() {
        s.push_str(" | UAV=[");
        for (i, uav) in p.meta.uav_targets.iter().enumerate() {
            if i != 0 {
                s.push(',');
            }
            let _ = write!(s, "{}x{} {}", uav.width, uav.height, uav.format);
        }
        s.push(']');
    }
    if p.meta.csm_skipped_draws > 0 {
        let _ = write!(s, " | csm_skip={}", p.meta.csm_skipped_draws);
    }
    if let Some(scope) = p.outer_scope {
        let _ = write!(s, " | scope={scope}");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_passes_json_and_txt_with_variants_and_targets() {
        let passes = vec![
            LandedPass {
                queue: "graphics",
                label: "draws: pixel 7c649c422f6208e4".to_owned(),
                outer_scope: Some("PostFX"),
                gpu_ms: 0.425,
                begin_tick: 1000,
                end_tick: 1425,
                meta: ForensicPassMeta {
                    kind: PassKind::Draw,
                    shaders: vec![ShaderStageInfo {
                        stage: "PS",
                        hash: "7c649c422f6208e4".to_owned(),
                        name: known_shader_name("7c649c422f6208e4"),
                        variant: "replace",
                    }],
                    draw_count: 1,
                    dispatch_count: 0,
                    grid_dims: None,
                    render_targets: vec![TargetInfo {
                        format: "R10G10B10A2_UNORM".to_owned(),
                        format_id: 24,
                        width: 3840,
                        height: 2160,
                    }],
                    depth_target: None,
                    uav_targets: Vec::new(),
                    csm_skipped_draws: 0,
                },
            },
            LandedPass {
                queue: "compute",
                label: "compute 34fb51b8a0312e82".to_owned(),
                outer_scope: None,
                gpu_ms: 1.125,
                begin_tick: 2000,
                end_tick: 3125,
                meta: ForensicPassMeta {
                    kind: PassKind::Dispatch,
                    shaders: vec![ShaderStageInfo {
                        stage: "CS",
                        hash: "34fb51b8a0312e82".to_owned(),
                        name: known_shader_name("34fb51b8a0312e82"),
                        variant: "var-lds",
                    }],
                    draw_count: 0,
                    dispatch_count: 1,
                    grid_dims: Some([240, 135, 1]),
                    render_targets: Vec::new(),
                    depth_target: None,
                    uav_targets: vec![TargetInfo {
                        format: "R16G16B16A16_FLOAT".to_owned(),
                        format_id: 10,
                        width: 1920,
                        height: 1080,
                    }],
                    csm_skipped_draws: 0,
                },
            },
        ];
        let ctx = PassFrameContext {
            frame_idx: 2400,
            csm_stagger_skipped_frame: 42,
            omm_active: true,
            omm_force_opaque: true,
        };
        let json = format_passes_json(&passes, &ctx);
        assert!(json.contains("\"frame_idx\": 2400"));
        assert!(json.contains("\"pass_count\": 2"));
        assert!(json.contains("\"variant\": \"replace\""));
        assert!(json.contains("\"variant\": \"var-lds\""));
        assert!(json.contains("\"grid_dims\": [240, 135, 1]"));
        assert!(json.contains("\"PS_PostFX_CompositeToneMap\""));
        assert!(json.contains("\"CS_GI_ScreenProbeResolve\""));

        let txt = format_passes_txt(&passes, &ctx);
        assert!(txt.contains("Frame 2400"));
        assert!(txt.contains("CSM Stagger Skipped: 42"));
        assert!(txt.contains("grid=240x135x1"));
        assert!(txt.contains("[var-lds]"));
    }
}
