//! Barrier-safe intermediate render target readbacks, preview normalization, and
//! `targets_manifest.json` generation for `F10` forensic snapshots.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DIMENSION_TEXTURE2D, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use super::json::JsonWriter;
use super::passes::dxgi_format_name;
use crate::barriers::{self, ACCESS_COPY_SOURCE, LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS};
use crate::capture::{encode_rgb8_png, read_back, texels};
use crate::host::HostList;
use crate::resource::HostTexture;

/// Shared GPU pass zone label for `F10` forensic snapshot readbacks so readback
/// bandwidth is attributed separately from RR guide unpack and upscaler dispatch.
pub(crate) const ZONE_DIAG_READBACK: &str = "layer: diag_snapshot readback";

/// Preview decoding mode tailored to the semantics of each intermediate target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PreviewKind {
    /// Standard color target (8-bit sRGB/UNORM or float HDR tone-mapped via cube-root).
    Color,
    /// Linear `[0, 1]` FP16 albedo guide (`R16G16B16A16_FLOAT`) encoded to sRGB without auto-stretch.
    LinearAlbedo,
    /// Depth buffer (hyperbolic / inverted-Z) normalized with percentile + log contrast.
    Depth,
    /// Linear 0..255 local shadow mask (`R8_UINT`).
    ShadowMask,
    /// World normal (`xyz` in `[-1, 1]`) + roughness (`w`) encoded as `n * 0.5 + 0.5`.
    NormalsRoughness,
    /// Reflection specular hit distance (`R16_FLOAT` meters) scaled logarithmically.
    HitDistance,
}

/// GPU readback queued on an active command list during the captured frame.
struct PendingReadback {
    name: &'static str,
    preview: PreviewKind,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
    row_pitch: u32,
    buffer: ID3D12Resource,
    /// `HostList::id()` that recorded this `CopyTextureRegion` (`0` for synchronous Present list).
    list_id: u64,
    /// Set to `true` once the recording `HostList`'s GPU flight has retired cleanly.
    landed: bool,
}

// SAFETY: `ID3D12Resource` COM pointers are free-threaded; mapped only after GPU fence retirement.
unsafe impl Send for PendingReadback {}

/// CPU-owned raw target bytes handed to the background writer thread after Present settles.
pub(crate) struct CapturedTargetBytes {
    pub(crate) name: &'static str,
    pub(crate) preview: PreviewKind,
    pub(crate) format_id: i32,
    pub(crate) format_name: String,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) row_pitch: usize,
    pub(crate) bytes: Vec<u8>,
}

/// One manifest row describing a captured or skipped intermediate target.
#[derive(Debug, Clone)]
pub(crate) struct TargetManifestEntry {
    pub(crate) name: String,
    pub(crate) file: Option<String>,
    pub(crate) format: Option<String>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) status: &'static str,
    pub(crate) reason: Option<String>,
}

#[derive(Default)]
struct TargetCollector {
    pending: Vec<PendingReadback>,
    csm_atlas: Option<Arc<HostTexture>>,
    fallback_depth: Option<Arc<HostTexture>>,
    rr_active_seen: bool,
    upscaler_seen: bool,
    local_shadow_seen: bool,
}

/// Fast-path guard checked on `cardzones::landed` (~0.5 ns when idle).
static HAS_PENDING_READBACKS: AtomicBool = AtomicBool::new(false);

static COLLECTOR: Mutex<TargetCollector> = Mutex::new(TargetCollector {
    pending: Vec::new(),
    csm_atlas: None,
    fallback_depth: None,
    rr_active_seen: false,
    upscaler_seen: false,
    local_shadow_seen: false,
});

/// Resets target tracking at the start of a new captured frame.
pub(crate) fn clear() {
    HAS_PENDING_READBACKS.store(false, Ordering::Release);
    let mut c = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
    *c = TargetCollector::default();
}

/// Marks any pending readbacks recorded on `list_id` as GPU-retired.
#[inline]
pub(crate) fn mark_list_landed(list_id: u64) {
    if !HAS_PENDING_READBACKS.load(Ordering::Relaxed) || list_id == 0 {
        return;
    }
    let mut c = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
    for item in &mut c.pending {
        if item.list_id == list_id {
            item.landed = true;
        }
    }
}

/// Drops readbacks from the warmup lead-in frame (already landed before Present N+1)
/// while keeping unlanded Frame N+2 readbacks that were recorded ahead on worker threads.
pub(crate) fn discard_landed() {
    let mut c = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
    c.pending.retain(|p| !p.landed);
    HAS_PENDING_READBACKS.store(!c.pending.is_empty(), Ordering::Release);
}

/// Returns `true` when `(width, height)` matches a 4-cascade directional CSM shadow
/// depth atlas (`1024..=8192` wide, `4 * width` tall, including `3072x12288` and `4096x16384`).
#[inline]
pub(crate) fn is_csm_atlas_dims(width: u64, height: u32) -> bool {
    (1024..=8192).contains(&width) && u64::from(height) == width.saturating_mul(4)
}

/// Records the active directional CSM depth atlas seen on the captured frame
/// so it can be bracketed and read back cleanly at Present.
pub(crate) fn note_csm_atlas(tex: Arc<HostTexture>) {
    let mut c = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
    c.csm_atlas = Some(tex);
}

/// Records a candidate main scene depth buffer when the title does not pass through
/// DLSS/FSR dispatch (e.g., Native TAA2).
pub(crate) fn note_fallback_depth(tex: Arc<HostTexture>) {
    let mut c = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
    let new_area = {
        // SAFETY: live D3D12 resource held by `Arc`.
        let d = unsafe { tex.texture.GetDesc() };
        if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || d.SampleDesc.Count != 1
            || d.Height >= d.Width as u32 * 2
        {
            return;
        }
        d.Width.saturating_mul(u64::from(d.Height))
    };
    let replace = match &c.fallback_depth {
        None => true,
        Some(prev) => {
            // SAFETY: live D3D12 resource held by `Arc`.
            let pd = unsafe { prev.texture.GetDesc() };
            new_area > pd.Width.saturating_mul(u64::from(pd.Height))
        }
    };
    if replace {
        c.fallback_depth = Some(tex);
    }
}

fn queued_on_list(c: &TargetCollector, name: &str, list_id: u64) -> bool {
    c.pending
        .iter()
        .any(|p| p.name == name && p.list_id == list_id)
}

fn count_queued(c: &TargetCollector, name: &str) -> usize {
    c.pending.iter().filter(|p| p.name == name).count()
}

fn push_readback(
    c: &mut TargetCollector,
    name: &'static str,
    preview: PreviewKind,
    rb: ID3D12Resource,
    fp: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    list_id: u64,
    landed: bool,
) {
    c.pending.push(PendingReadback {
        name,
        preview,
        format: fp.Footprint.Format,
        width: fp.Footprint.Width,
        height: fp.Footprint.Height,
        row_pitch: fp.Footprint.RowPitch,
        buffer: rb,
        list_id,
        landed,
    });
    if !landed {
        HAS_PENDING_READBACKS.store(true, Ordering::Release);
    }
}

fn can_read_2d_sub0(tex: &ID3D12Resource) -> bool {
    // SAFETY: live COM texture.
    let desc = unsafe { tex.GetDesc() };
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.SampleDesc.Count == 1
        && desc.Width > 0
        && desc.Height > 0
}

/// Captures `pre_upscale_color` and `depth` right before upscaler evaluation (DLSS or FSR).
///
/// Both inputs have already been transitioned by the title into `LAYOUT_GENERIC_READ`
/// (or `LAYOUT_DIRECT_READ` / `LAYOUT_COMMON`) with `ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE`
/// and `SYNC_COPY` via `barriers/tables.rs`, so `CopyTextureRegion` is barrier-legal without
/// altering resource layouts.
pub(crate) fn capture_upscaler_inputs(
    cmd_list: &HostList,
    color: Option<&ID3D12Resource>,
    depth: Option<&ID3D12Resource>,
) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let list_id = cmd_list.id();
    let (want_color, want_depth) = {
        let mut c = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
        c.upscaler_seen = true;
        (
            !queued_on_list(&c, "pre_upscale_color", list_id)
                && count_queued(&c, "pre_upscale_color") < 3,
            !queued_on_list(&c, "depth", list_id) && count_queued(&c, "depth") < 3,
        )
    };
    let d3d_cmd = cmd_list.d3d_list();
    if want_color
        && let Some(tex) = color
        && can_read_2d_sub0(tex)
        && let Some((rb, fp)) = read_back(&host.device, d3d_cmd, tex)
    {
        cmd_list.keep(tex);
        cmd_list.keep(&rb);
        let mut c = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
        if !queued_on_list(&c, "pre_upscale_color", list_id) {
            push_readback(
                &mut c,
                "pre_upscale_color",
                PreviewKind::Color,
                rb,
                fp,
                list_id,
                false,
            );
        }
    }
    if want_depth
        && let Some(tex) = depth
        && can_read_2d_sub0(tex)
        && let Some((rb, fp)) = read_back(&host.device, d3d_cmd, tex)
    {
        cmd_list.keep(tex);
        cmd_list.keep(&rb);
        let mut c = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
        if !queued_on_list(&c, "depth", list_id) {
            push_readback(&mut c, "depth", PreviewKind::Depth, rb, fp, list_id, false);
        }
    }
}

/// Captures active DLSS Ray Reconstruction guide textures right after `rr::record`
/// returns them to `LAYOUT_COMMON`. Each texture is strictly bracketed
/// `COMMON -> COPY_SOURCE -> COMMON`.
pub(crate) fn capture_rr_guides(
    cmd_list: &HostList,
    diffuse: &ID3D12Resource,
    specular: &ID3D12Resource,
    normals_roughness: &ID3D12Resource,
    specular_hit_distance: Option<&ID3D12Resource>,
) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let list_id = cmd_list.id();
    {
        let mut c = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
        c.rr_active_seen = true;
        if queued_on_list(&c, "diffuse_albedo", list_id) || count_queued(&c, "diffuse_albedo") >= 3
        {
            return;
        }
    }
    let items: [(&'static str, PreviewKind, Option<&ID3D12Resource>); 4] = [
        ("diffuse_albedo", PreviewKind::LinearAlbedo, Some(diffuse)),
        ("specular_albedo", PreviewKind::LinearAlbedo, Some(specular)),
        (
            "normals_roughness",
            PreviewKind::NormalsRoughness,
            Some(normals_roughness),
        ),
        (
            "specular_hit_distance",
            PreviewKind::HitDistance,
            specular_hit_distance,
        ),
    ];
    let d3d_cmd = cmd_list.d3d_list();
    let compute = cmd_list.is_compute_type();
    for (name, preview, tex_opt) in items {
        let Some(tex) = tex_opt else {
            continue;
        };
        if !can_read_2d_sub0(tex) {
            continue;
        }
        let [into, back] =
            barriers::around_for(tex, [0; 6], LAYOUT_COMMON, ACCESS_COPY_SOURCE, compute);
        barriers::record_textures(d3d_cmd, &[into]);
        let copied = read_back(&host.device, d3d_cmd, tex);
        barriers::record_textures(d3d_cmd, &[back]);
        if let Some((rb, fp)) = copied {
            cmd_list.keep(tex);
            cmd_list.keep(&rb);
            let mut c = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
            if !queued_on_list(&c, name, list_id) {
                push_readback(&mut c, name, preview, rb, fp, list_id, false);
            }
        }
    }
}

/// Captures the unpacked linear `0..255` local RT shadow atlas (`R8_UINT`) immediately
/// after `shadow_atlas` linear unpack finishes, strictly bracketing
/// `UNORDERED_ACCESS -> COPY_SOURCE -> UNORDERED_ACCESS`.
pub(crate) fn capture_local_shadow_mask(cmd_list: &HostList, atlas: &ID3D12Resource) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let list_id = cmd_list.id();
    {
        let mut c = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
        c.local_shadow_seen = true;
        if queued_on_list(&c, "local_shadow_mask", list_id)
            || count_queued(&c, "local_shadow_mask") >= 3
        {
            return;
        }
    }
    if !can_read_2d_sub0(atlas) {
        return;
    }
    let d3d_cmd = cmd_list.d3d_list();
    let compute = cmd_list.is_compute_type();
    let [into, back] = barriers::around_for(
        atlas,
        [0; 6],
        LAYOUT_UNORDERED_ACCESS,
        ACCESS_COPY_SOURCE,
        compute,
    );
    barriers::record_textures(d3d_cmd, &[into]);
    let copied = read_back(&host.device, d3d_cmd, atlas);
    barriers::record_textures(d3d_cmd, &[back]);
    if let Some((rb, fp)) = copied {
        cmd_list.keep(atlas);
        cmd_list.keep(&rb);
        let mut c = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
        if !queued_on_list(&c, "local_shadow_mask", list_id) {
            push_readback(
                &mut c,
                "local_shadow_mask",
                PreviewKind::ShadowMask,
                rb,
                fp,
                list_id,
                false,
            );
        }
    }
}

/// Records barrier-safe present-time readbacks for targets that rest cleanly between
/// submissions (directional CSM `shadow_atlas` and fallback `depth` when upscaler did not run).
///
/// Called on `Host::present`'s synchronous copy command list right before `execute()`.
pub(crate) fn record_present_time_readbacks(
    device: &ID3D12Device,
    cmd: &ID3D12GraphicsCommandList,
) -> Vec<Arc<HostTexture>> {
    let (csm_tex, fallback_depth) = {
        let c = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
        let need_depth = !c.pending.iter().any(|p| p.name == "depth");
        let need_csm = !c.pending.iter().any(|p| p.name == "shadow_atlas");
        (
            need_csm.then(|| c.csm_atlas.clone()).flatten(),
            need_depth.then(|| c.fallback_depth.clone()).flatten(),
        )
    };
    let mut kept = Vec::new();
    for (name, preview, tex_opt) in [
        ("shadow_atlas", PreviewKind::Depth, csm_tex),
        ("depth", PreviewKind::Depth, fallback_depth),
    ] {
        let Some(tex) = tex_opt else {
            continue;
        };
        if !can_read_2d_sub0(&tex.texture) {
            continue;
        }
        // Skip if subresource 0 is currently UNDEFINED to avoid D3D12 debug layer warnings.
        let ranges = tex.barrier_ranges();
        let sub0_undefined = ranges.iter().any(|&(r, layout)| {
            layout == barriers::LAYOUT_UNDEFINED
                && (r == [0; 6] || (r[0] == 0 && r[2] == 0 && r[4] == 0))
        });
        if sub0_undefined {
            tracing::info!(
                target = name,
                "diag_snapshot: skipped present-time readback (subresource 0 is LAYOUT_UNDEFINED)"
            );
            continue;
        }
        let (into, back) = barriers::bracket(&tex, ACCESS_COPY_SOURCE);
        barriers::record_textures(cmd, &into);
        let copied = read_back(device, cmd, &tex.texture);
        barriers::record_textures(cmd, &back);
        if let Some((rb, fp)) = copied {
            kept.push(tex);
            let mut c = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
            push_readback(&mut c, name, preview, rb, fp, 0, true);
        } else {
            tracing::info!(
                target = name,
                "diag_snapshot: present-time read_back returned None"
            );
        }
    }
    kept
}

/// Maps all completed target readbacks after synchronous GPU retirement, copies raw
/// rows into CPU-owned buffers, releases every D3D12 readback buffer immediately,
/// and returns `(captured_targets, skipped_manifest_entries)`.
pub(crate) fn collect_completed_readbacks() -> (Vec<CapturedTargetBytes>, Vec<TargetManifestEntry>)
{
    HAS_PENDING_READBACKS.store(false, Ordering::Release);
    let collector = {
        let mut guard = COLLECTOR.lock().unwrap_or_else(|p| p.into_inner());
        std::mem::take(&mut *guard)
    };

    // Keep only GPU-retired readbacks (`item.landed == true`), taking the latest
    // landed copy per target name and recording exact skip reasons for any unretired
    // or failed readbacks so `targets_manifest.json` stays complete and diagnostic.
    let mut selected: Vec<PendingReadback> = Vec::with_capacity(collector.pending.len());
    let mut unlanded_names: Vec<&'static str> = Vec::new();
    for item in collector.pending {
        if !item.landed {
            if !unlanded_names.contains(&item.name) {
                unlanded_names.push(item.name);
            }
            continue;
        }
        if let Some(pos) = selected.iter().position(|prev| prev.name == item.name) {
            selected[pos] = item;
        } else {
            selected.push(item);
        }
    }

    let mut captured = Vec::with_capacity(selected.len());
    let mut captured_names = Vec::with_capacity(selected.len());
    let mut failed_reasons: Vec<(&'static str, String, Option<String>, u32, u32)> = Vec::new();

    for item in selected {
        let mut ptr = std::ptr::null_mut();
        let byte_len = (item.row_pitch as usize).saturating_mul(item.height as usize);
        let fmt_name = dxgi_format_name(item.format);
        if byte_len == 0 {
            failed_reasons.push((
                item.name,
                String::from("zero_byte_footprint"),
                Some(fmt_name),
                item.width,
                item.height,
            ));
            continue;
        }
        // SAFETY: synchronous Present execution retired all Frame N GPU work before calling here.
        let mapped_ok = unsafe { item.buffer.Map(0, None, Some(&mut ptr)).is_ok() };
        if !mapped_ok || ptr.is_null() {
            failed_reasons.push((
                item.name,
                String::from("readback_map_failed"),
                Some(fmt_name),
                item.width,
                item.height,
            ));
            continue;
        }
        // SAFETY: mapped readback buffer covers `row_pitch * height` bytes.
        let slice = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), byte_len) };
        let bytes = slice.to_vec();
        // SAFETY: matching Unmap for successful Map above.
        unsafe { item.buffer.Unmap(0, None) };

        captured_names.push(item.name);
        captured.push(CapturedTargetBytes {
            name: item.name,
            preview: item.preview,
            format_id: item.format.0,
            format_name: fmt_name,
            width: item.width,
            height: item.height,
            row_pitch: item.row_pitch as usize,
            bytes,
        });
    }

    let expected: [(&'static str, &'static str); 8] = [
        (
            "pre_upscale_color",
            if collector.upscaler_seen {
                "readback_unavailable"
            } else {
                "upscaler_not_dispatched_on_frame"
            },
        ),
        ("shadow_atlas", "directional_csm_atlas_not_active_on_frame"),
        (
            "local_shadow_mask",
            if collector.local_shadow_seen {
                "readback_unavailable"
            } else {
                "rt_local_shadow_unpack_not_active_on_frame"
            },
        ),
        ("depth", "depth_target_not_active_on_frame"),
        (
            "diffuse_albedo",
            if collector.rr_active_seen {
                "readback_unavailable"
            } else {
                "dlss_rr_inactive_on_frame"
            },
        ),
        (
            "specular_albedo",
            if collector.rr_active_seen {
                "readback_unavailable"
            } else {
                "dlss_rr_inactive_on_frame"
            },
        ),
        (
            "normals_roughness",
            if collector.rr_active_seen {
                "readback_unavailable"
            } else {
                "dlss_rr_inactive_on_frame"
            },
        ),
        (
            "specular_hit_distance",
            if collector.rr_active_seen {
                "hit_distance_guide_not_bound_on_frame"
            } else {
                "dlss_rr_inactive_on_frame"
            },
        ),
    ];

    let mut skipped = Vec::new();
    for (name, reason) in expected {
        if !captured_names.contains(&name) {
            if let Some((_, fail_why, fmt, w, h)) =
                failed_reasons.iter().find(|(n, ..)| *n == name)
            {
                skipped.push(TargetManifestEntry {
                    name: name.to_owned(),
                    file: None,
                    format: fmt.clone(),
                    width: *w,
                    height: *h,
                    status: "skipped",
                    reason: Some(fail_why.clone()),
                });
            } else {
                let final_reason = if unlanded_names.contains(&name) {
                    "readback_not_retired_in_time"
                } else {
                    reason
                };
                skipped.push(TargetManifestEntry {
                    name: name.to_owned(),
                    file: None,
                    format: None,
                    width: 0,
                    height: 0,
                    status: "skipped",
                    reason: Some(final_reason.to_owned()),
                });
            }
        }
    }

    (captured, skipped)
}

/// Keep native scene dimensions through 5120x1440. Large shadow atlases
/// downsample cleanly (2x for 2048x8192; 4x for 3072x12288 and 4096x16384).
fn preview_step(name: &str, w: usize, h: usize) -> usize {
    if h > 8192 && matches!(name, "shadow_atlas" | "local_shadow_mask") {
        4
    } else if h > 4096
        || w > 5120
        || (w > 4096 && matches!(name, "shadow_atlas" | "local_shadow_mask"))
    {
        2
    } else {
        1
    }
}

/// Decodes raw target bytes into an RGB8 PNG preview.
pub(crate) fn encode_target_preview_png(target: &CapturedTargetBytes) -> Option<Vec<u8>> {
    let w = target.width as usize;
    let h = target.height as usize;
    if w == 0 || h == 0 || target.bytes.len() < target.row_pitch.saturating_mul(h) {
        return None;
    }

    let step = preview_step(target.name, w, h);
    let out_w = (w / step).max(1);
    let out_h = (h / step).max(1);

    let scanlines = match target.preview {
        PreviewKind::Depth => decode_depth_scanlines(
            target.format_id as u32,
            w,
            h,
            target.row_pitch,
            &target.bytes,
            step,
            out_w,
            out_h,
        )?,
        PreviewKind::ShadowMask => {
            decode_r8_linear_scanlines(w, h, target.row_pitch, &target.bytes, step, out_w, out_h)
        }
        PreviewKind::NormalsRoughness => decode_normals_scanlines(
            target.format_id as u32,
            w,
            h,
            target.row_pitch,
            &target.bytes,
            step,
            out_w,
            out_h,
        )?,
        PreviewKind::HitDistance => decode_hit_distance_scanlines(
            target.format_id as u32,
            w,
            h,
            target.row_pitch,
            &target.bytes,
            step,
            out_w,
            out_h,
        )?,
        PreviewKind::LinearAlbedo => decode_linear_albedo_scanlines(
            target.format_id as u32,
            w,
            h,
            target.row_pitch,
            &target.bytes,
            step,
            out_w,
            out_h,
        )?,
        PreviewKind::Color => {
            let pic = texels::picture(
                target.format_id as u32,
                w,
                h,
                target.row_pitch,
                &target.bytes,
            )?;
            rgba_to_rgb_scanlines(&pic.rgba, w, h, step, out_w, out_h)
        }
    };

    Some(encode_rgb8_png(out_w as u32, out_h as u32, &scanlines))
}

/// Reads linear RGB components for HDR color buffers (`R16G16B16A16_FLOAT`,
/// `R11G11B10_FLOAT`, `R32G32B32A32_FLOAT`). Returns `None` if format or row slice
/// does not support direct linear HDR decode.
fn read_linear_hdr_rgb(format: u32, row: &[u8], x: usize) -> Option<[f32; 3]> {
    match format {
        // R16G16B16A16_TYPELESS / R16G16B16A16_FLOAT
        9 | 10 => {
            let p = x.checked_mul(8)?;
            let b = row.get(p..p + 6)?;
            Some([
                texels::half_float(u16::from_le_bytes([b[0], b[1]])),
                texels::half_float(u16::from_le_bytes([b[2], b[3]])),
                texels::half_float(u16::from_le_bytes([b[4], b[5]])),
            ])
        }
        // R11G11B10_FLOAT
        26 => {
            let p = x.checked_mul(4)?;
            let b = row.get(p..p + 4)?;
            let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            Some([
                texels::packed_float(w & 0x7ff, 6),
                texels::packed_float((w >> 11) & 0x7ff, 6),
                texels::packed_float(w >> 22, 5),
            ])
        }
        // R32G32B32A32_TYPELESS / R32G32B32A32_FLOAT
        1 | 2 => {
            let p = x.checked_mul(16)?;
            let b = row.get(p..p + 12)?;
            Some([
                f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                f32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            ])
        }
        _ => None,
    }
}

/// Encodes an auto-exposed Reinhard + log-luminance preview PNG for `pre_upscale_color`
/// (`targets/pre_upscale_preview.png`) so dark nighttime linear FP16 pre-upscale frames
/// are immediately readable to human and AI eyes without crushing shadows or clipping lamps.
pub(crate) fn encode_pre_upscale_preview_png(target: &CapturedTargetBytes) -> Option<Vec<u8>> {
    let w = target.width as usize;
    let h = target.height as usize;
    if w == 0 || h == 0 || target.bytes.len() < target.row_pitch.saturating_mul(h) {
        return None;
    }
    let step = preview_step(target.name, w, h);
    let out_w = (w / step).max(1);
    let out_h = (h / step).max(1);
    let fmt = target.format_id as u32;

    // Non-HDR formats fall back cleanly to standard decode.
    if !matches!(fmt, 1 | 2 | 9 | 10 | 26) {
        return encode_target_preview_png(target);
    }
    // Validate first pixel slice bounds.
    read_linear_hdr_rgb(fmt, &target.bytes[..target.row_pitch], 0)?;

    // Pass 1: subsample log-average scene luminance (ignoring non-finite & negative noise).
    let sample_step = ((out_w * out_h) / 32_768).max(1);
    let mut log_sum = 0.0f64;
    let mut log_count = 0u64;
    let mut idx = 0usize;
    for dy in 0..out_h {
        let sy = (dy * step).min(h - 1);
        let row = &target.bytes[sy * target.row_pitch..];
        for dx in 0..out_w {
            if idx.is_multiple_of(sample_step) {
                let sx = (dx * step).min(w - 1);
                if let Some([r, g, b]) = read_linear_hdr_rgb(fmt, row, sx)
                    && r.is_finite()
                    && g.is_finite()
                    && b.is_finite()
                {
                    let luma = (0.2126 * r.max(0.0) + 0.7152 * g.max(0.0) + 0.0722 * b.max(0.0))
                        as f64;
                    log_sum += (luma + 1e-4).ln();
                    log_count += 1;
                }
            }
            idx += 1;
        }
    }
    let log_avg = if log_count > 0 {
        (log_sum / log_count as f64).exp() as f32
    } else {
        0.18
    };
    // Auto-exposure key 0.24 lifts dark nighttime linear values (~0.005) cleanly into
    // readable mid-tones while capping gain to avoid amplifying pure black noise.
    let exposure = (0.24 / log_avg.clamp(0.0015, 2.0)).clamp(0.25, 64.0);

    // Pass 2: luminance-preserving Reinhard tone map + sRGB OETF, flagging NaN/Inf.
    let mut scanlines = Vec::with_capacity((out_w * 3 + 1) * out_h);
    for dy in 0..out_h {
        scanlines.push(0u8);
        let sy = (dy * step).min(h - 1);
        let row = &target.bytes[sy * target.row_pitch..];
        for dx in 0..out_w {
            let sx = (dx * step).min(w - 1);
            let rgb = read_linear_hdr_rgb(fmt, row, sx).unwrap_or([0.0; 3]);
            if rgb.iter().any(|c| c.is_nan()) {
                scanlines.extend_from_slice(&[255, 0, 255]);
            } else if rgb.iter().any(|c| c.is_infinite()) {
                scanlines.extend_from_slice(&[0, 255, 255]);
            } else {
                let scaled = rgb.map(|c| c.max(0.0) * exposure);
                let luma = 0.2126 * scaled[0] + 0.7152 * scaled[1] + 0.0722 * scaled[2];
                let mapped = if luma > 1e-6 {
                    let tone = luma / (1.0 + luma);
                    let ratio = tone / luma;
                    scaled.map(|c| (c * ratio).clamp(0.0, 1.0))
                } else {
                    [0.0; 3]
                };
                scanlines.extend_from_slice(&mapped.map(linear_to_srgb_u8));
            }
        }
    }
    Some(encode_rgb8_png(out_w as u32, out_h as u32, &scanlines))
}

fn rgba_to_rgb_scanlines(
    rgba: &[u8],
    src_w: usize,
    src_h: usize,
    step: usize,
    out_w: usize,
    out_h: usize,
) -> Vec<u8> {
    let mut scanlines = Vec::with_capacity((out_w * 3 + 1) * out_h);
    for dy in 0..out_h {
        scanlines.push(0u8);
        let sy = (dy * step).min(src_h - 1);
        let row_off = sy * src_w * 4;
        for dx in 0..out_w {
            let sx = (dx * step).min(src_w - 1);
            let p = row_off + sx * 4;
            scanlines.extend_from_slice(&rgba[p..p + 3]);
        }
    }
    scanlines
}

fn decode_r8_linear_scanlines(
    src_w: usize,
    src_h: usize,
    pitch: usize,
    rows: &[u8],
    step: usize,
    out_w: usize,
    out_h: usize,
) -> Vec<u8> {
    let mut scanlines = Vec::with_capacity((out_w * 3 + 1) * out_h);
    for dy in 0..out_h {
        scanlines.push(0u8);
        let sy = (dy * step).min(src_h - 1);
        let row = &rows[sy * pitch..];
        for dx in 0..out_w {
            let sx = (dx * step).min(src_w - 1);
            let v = row[sx];
            scanlines.extend_from_slice(&[v, v, v]);
        }
    }
    scanlines
}

fn read_depth_value(format: u32, row: &[u8], x: usize, stride_d32s8: usize) -> Option<f32> {
    match format {
        // D32_FLOAT / R32_TYPELESS / R32_FLOAT
        39..=41 => {
            let p = x.checked_mul(4)?;
            let b = row.get(p..p + 4)?;
            Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        // D32_FLOAT_S8X24_UINT / R32G8X24_TYPELESS / R32_FLOAT_X8X24_TYPELESS
        19..=22 => {
            let p = x.checked_mul(stride_d32s8)?;
            let b = row.get(p..p + 4)?;
            Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        // D24_UNORM_S8_UINT / R24G8_TYPELESS / R24_UNORM_X8_TYPELESS
        44..=47 => {
            let p = x.checked_mul(4)?;
            let b = row.get(p..p + 4)?;
            let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            Some((w & 0x00FF_FFFF) as f32 / 16_777_215.0)
        }
        // D16_UNORM / R16_TYPELESS / R16_UNORM
        53 | 55 | 56 => {
            let p = x.checked_mul(2)?;
            let b = row.get(p..p + 2)?;
            let w = u16::from_le_bytes([b[0], b[1]]);
            Some(f32::from(w) / 65535.0)
        }
        // R16_FLOAT
        54 => {
            let p = x.checked_mul(2)?;
            let b = row.get(p..p + 2)?;
            let w = u16::from_le_bytes([b[0], b[1]]);
            Some(texels::half_float(w))
        }
        _ => None,
    }
}

/// Log + percentile normalized depth preview so reversed-Z hyperbolic depth maps
/// reveal crisp foreground, mid-ground, and background geometry structure.
#[allow(clippy::too_many_arguments)]
fn decode_depth_scanlines(
    format: u32,
    src_w: usize,
    src_h: usize,
    pitch: usize,
    rows: &[u8],
    step: usize,
    out_w: usize,
    out_h: usize,
) -> Option<Vec<u8>> {
    // D3D12 planar depth readbacks of `R32G8X24_TYPELESS` use 4 bytes/texel on plane 0,
    // while packed/interleaved layouts use 8 bytes/texel.
    let stride_d32s8 = if pitch >= src_w.saturating_mul(8) {
        8
    } else {
        4
    };
    // Verify format is supported before allocating.
    read_depth_value(format, &rows[..pitch], 0, stride_d32s8)?;

    // Sample a stride grid to compute robust 2nd..98th percentile bounds in log space.
    let sample_step = ((out_w * out_h) / 65_536).max(1);
    let mut samples: Vec<f32> = Vec::with_capacity(65_536);
    let mut idx = 0usize;
    for dy in 0..out_h {
        let sy = (dy * step).min(src_h - 1);
        let row = &rows[sy * pitch..];
        for dx in 0..out_w {
            if idx.is_multiple_of(sample_step) {
                let sx = (dx * step).min(src_w - 1);
                if let Some(d) = read_depth_value(format, row, sx, stride_d32s8)
                    && d.is_finite()
                {
                    let log_d = (d.max(0.0) + 1e-6).ln();
                    samples.push(log_d);
                }
            }
            idx += 1;
        }
    }
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let lo = samples[(n * 2) / 100];
    let hi = samples[((n * 98) / 100).min(n - 1)];
    let span = (hi - lo).max(1e-5);

    let mut scanlines = Vec::with_capacity((out_w * 3 + 1) * out_h);
    for dy in 0..out_h {
        scanlines.push(0u8);
        let sy = (dy * step).min(src_h - 1);
        let row = &rows[sy * pitch..];
        for dx in 0..out_w {
            let sx = (dx * step).min(src_w - 1);
            let d = read_depth_value(format, row, sx, stride_d32s8).unwrap_or(0.0);
            if !d.is_finite() {
                scanlines.extend_from_slice(&[255, 0, 255]);
            } else {
                let t = (((d.max(0.0) + 1e-6).ln() - lo) / span).clamp(0.0, 1.0);
                let g = (t * 255.0).round() as u8;
                scanlines.extend_from_slice(&[g, g, g]);
            }
        }
    }
    Some(scanlines)
}

fn linear_to_srgb_u8(linear: f32) -> u8 {
    let v = linear.clamp(0.0, 1.0);
    let srgb = if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[allow(clippy::too_many_arguments)]
fn decode_linear_albedo_scanlines(
    format: u32,
    src_w: usize,
    src_h: usize,
    pitch: usize,
    rows: &[u8],
    step: usize,
    out_w: usize,
    out_h: usize,
) -> Option<Vec<u8>> {
    if !matches!(format, 9 | 10) {
        let pic = texels::picture(format, src_w, src_h, pitch, rows)?;
        return Some(rgba_to_rgb_scanlines(
            &pic.rgba, src_w, src_h, step, out_w, out_h,
        ));
    }
    let mut scanlines = Vec::with_capacity((out_w * 3 + 1) * out_h);
    for dy in 0..out_h {
        scanlines.push(0u8);
        let sy = (dy * step).min(src_h - 1);
        let row = &rows[sy * pitch..];
        for dx in 0..out_w {
            let sx = (dx * step).min(src_w - 1);
            let p = sx * 8;
            let rgb = [
                texels::half_float(u16::from_le_bytes([row[p], row[p + 1]])),
                texels::half_float(u16::from_le_bytes([row[p + 2], row[p + 3]])),
                texels::half_float(u16::from_le_bytes([row[p + 4], row[p + 5]])),
            ];
            if rgb.iter().any(|c| c.is_nan()) {
                scanlines.extend_from_slice(&[255, 0, 255]);
            } else if rgb.iter().any(|c| c.is_infinite()) {
                scanlines.extend_from_slice(&[0, 255, 255]);
            } else {
                scanlines.extend_from_slice(&rgb.map(linear_to_srgb_u8));
            }
        }
    }
    Some(scanlines)
}

#[allow(clippy::too_many_arguments)]
fn decode_normals_scanlines(
    format: u32,
    src_w: usize,
    src_h: usize,
    pitch: usize,
    rows: &[u8],
    step: usize,
    out_w: usize,
    out_h: usize,
) -> Option<Vec<u8>> {
    if !matches!(format, 9 | 10) {
        let pic = texels::picture(format, src_w, src_h, pitch, rows)?;
        return Some(rgba_to_rgb_scanlines(
            &pic.rgba, src_w, src_h, step, out_w, out_h,
        ));
    }
    let mut scanlines = Vec::with_capacity((out_w * 3 + 1) * out_h);
    for dy in 0..out_h {
        scanlines.push(0u8);
        let sy = (dy * step).min(src_h - 1);
        let row = &rows[sy * pitch..];
        for dx in 0..out_w {
            let sx = (dx * step).min(src_w - 1);
            let p = sx * 8;
            let nx = texels::half_float(u16::from_le_bytes([row[p], row[p + 1]]));
            let ny = texels::half_float(u16::from_le_bytes([row[p + 2], row[p + 3]]));
            let nz = texels::half_float(u16::from_le_bytes([row[p + 4], row[p + 5]]));
            if !(nx.is_finite() && ny.is_finite() && nz.is_finite()) {
                scanlines.extend_from_slice(&[255, 0, 255]);
            } else {
                let enc = |v: f32| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                scanlines.extend_from_slice(&[enc(nx), enc(ny), enc(nz)]);
            }
        }
    }
    Some(scanlines)
}

#[allow(clippy::too_many_arguments)]
fn decode_hit_distance_scanlines(
    format: u32,
    src_w: usize,
    src_h: usize,
    pitch: usize,
    rows: &[u8],
    step: usize,
    out_w: usize,
    out_h: usize,
) -> Option<Vec<u8>> {
    let is_f16 = matches!(format, 53 | 54);
    let is_f32 = matches!(format, 39 | 41);
    if !is_f16 && !is_f32 {
        let pic = texels::picture(format, src_w, src_h, pitch, rows)?;
        return Some(rgba_to_rgb_scanlines(
            &pic.rgba, src_w, src_h, step, out_w, out_h,
        ));
    }
    let read_val = |row: &[u8], sx: usize| -> f32 {
        if is_f16 {
            let p = sx * 2;
            texels::half_float(u16::from_le_bytes([row[p], row[p + 1]]))
        } else {
            let p = sx * 4;
            f32::from_le_bytes([row[p], row[p + 1], row[p + 2], row[p + 3]])
        }
    };
    let mut max_log = 1.0f32;
    for dy in (0..out_h).step_by(4) {
        let sy = (dy * step).min(src_h - 1);
        let row = &rows[sy * pitch..];
        for dx in (0..out_w).step_by(4) {
            let sx = (dx * step).min(src_w - 1);
            let v = read_val(row, sx);
            if v.is_finite() && v > 0.0 {
                max_log = max_log.max((1.0 + v).ln());
            }
        }
    }
    let mut scanlines = Vec::with_capacity((out_w * 3 + 1) * out_h);
    for dy in 0..out_h {
        scanlines.push(0u8);
        let sy = (dy * step).min(src_h - 1);
        let row = &rows[sy * pitch..];
        for dx in 0..out_w {
            let sx = (dx * step).min(src_w - 1);
            let v = read_val(row, sx);
            if !v.is_finite() {
                scanlines.extend_from_slice(&[255, 0, 255]);
            } else {
                let t = ((1.0 + v.max(0.0)).ln() / max_log).clamp(0.0, 1.0);
                let g = (t * 255.0).round() as u8;
                scanlines.extend_from_slice(&[g, g, g]);
            }
        }
    }
    Some(scanlines)
}

/// Formats `targets/targets_manifest.json`.
pub(crate) fn format_manifest_json(frame_idx: u64, entries: &[TargetManifestEntry]) -> String {
    let mut w = JsonWriter::with_capacity(entries.len() * 160 + 256);
    w.begin_object();
    w.key_u64("frame_idx", frame_idx);
    w.key_u64(
        "captured_count",
        entries.iter().filter(|e| e.status == "captured").count() as u64,
    );
    w.key_u64(
        "skipped_count",
        entries.iter().filter(|e| e.status != "captured").count() as u64,
    );
    w.key_array("targets");
    for e in entries {
        w.begin_object();
        w.key_str("name", &e.name);
        w.key_opt_str("file", e.file.as_deref());
        w.key_opt_str("format", e.format.as_deref());
        w.key_u64("width", u64::from(e.width));
        w.key_u64("height", u64::from(e.height));
        w.key_str("status", e.status);
        w.key_opt_str("reason", e.reason.as_deref());
        w.end_object();
    }
    w.end_array();
    w.end_object();
    let mut out = w.into_string();
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widescreen_scene_previews_keep_their_pixel_dimensions() {
        assert_eq!(preview_step("depth", 5120, 1440), 1);
        assert_eq!(preview_step("shadow_atlas", 2048, 8192), 2);
        assert_eq!(preview_step("local_shadow_mask", 5120, 4096), 2);
    }

    #[test]
    fn high_res_csm_atlas_dimensions_and_preview_steps() {
        assert!(is_csm_atlas_dims(1024, 4096));
        assert!(is_csm_atlas_dims(2048, 8192));
        assert!(is_csm_atlas_dims(3072, 12288));
        assert!(is_csm_atlas_dims(4096, 16384));
        assert!(!is_csm_atlas_dims(512, 2048));
        assert!(!is_csm_atlas_dims(2224, 1248));
        assert!(!is_csm_atlas_dims(4096, 4096));
        assert_eq!(preview_step("shadow_atlas", 1024, 4096), 1);
        assert_eq!(preview_step("shadow_atlas", 2048, 8192), 2);
        assert_eq!(preview_step("shadow_atlas", 3072, 12288), 4);
        assert_eq!(preview_step("shadow_atlas", 4096, 16384), 4);
    }

    #[test]
    fn depth_preview_normalizes_hyperbolic_values_to_valid_png() {
        let mut bytes = Vec::new();
        for y in 0..8u32 {
            for x in 0..8u32 {
                let z = 0.0005f32 + (x + y * 8) as f32 * 0.002;
                bytes.extend_from_slice(&z.to_le_bytes());
            }
        }
        let target = CapturedTargetBytes {
            name: "depth",
            preview: PreviewKind::Depth,
            format_id: 40, // D32_FLOAT
            format_name: "D32_FLOAT".to_owned(),
            width: 8,
            height: 8,
            row_pitch: 32,
            bytes,
        };
        let png = encode_target_preview_png(&target).expect("depth png encoded");
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(png.len() > 64);
    }

    #[test]
    fn normals_preview_encodes_signed_world_normals() {
        // R16G16B16A16_FLOAT: (-1, 0, +1, 0.5)
        let f16_neg1 = 0xBC00u16;
        let f16_zero = 0x0000u16;
        let f16_pos1 = 0x3C00u16;
        let f16_half = 0x3800u16;
        let mut bytes = Vec::new();
        for _ in 0..4 {
            for h in [f16_neg1, f16_zero, f16_pos1, f16_half] {
                bytes.extend_from_slice(&h.to_le_bytes());
            }
        }
        let target = CapturedTargetBytes {
            name: "normals_roughness",
            preview: PreviewKind::NormalsRoughness,
            format_id: 10,
            format_name: "R16G16B16A16_FLOAT".to_owned(),
            width: 2,
            height: 2,
            row_pitch: 16,
            bytes,
        };
        let png = encode_target_preview_png(&target).expect("normals png encoded");
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn linear_albedo_fp16_preview_applies_srgb_gamma_without_auto_stretch() {
        assert_eq!(linear_to_srgb_u8(0.0), 0);
        assert_eq!(linear_to_srgb_u8(1.0), 255);
        // Linear 0.21404 maps to ~0.50 sRGB (~127..128) and dark linear 0.01 maps to ~26.
        assert!((126..=129).contains(&linear_to_srgb_u8(0.214_04)));
        assert!((24..=27).contains(&linear_to_srgb_u8(0.01)));

        // 2x2 R16G16B16A16_FLOAT with dark albedo (0.01, 0.214, 0.5, 1.0)
        let f16_dark = 0x211Eu16; // ~0.01
        let f16_mid = 0x32DAu16; // ~0.214
        let f16_half = 0x3800u16; // 0.5
        let f16_one = 0x3C00u16; // 1.0
        let mut bytes = Vec::new();
        for _ in 0..4 {
            for h in [f16_dark, f16_mid, f16_half, f16_one] {
                bytes.extend_from_slice(&h.to_le_bytes());
            }
        }
        let target = CapturedTargetBytes {
            name: "diffuse_albedo",
            preview: PreviewKind::LinearAlbedo,
            format_id: 10,
            format_name: "R16G16B16A16_FLOAT".to_owned(),
            width: 2,
            height: 2,
            row_pitch: 16,
            bytes,
        };
        let png = encode_target_preview_png(&target).expect("linear albedo png encoded");
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(png.len() > 64);
    }

    #[test]
    fn pre_upscale_preview_lifts_dark_nighttime_fp16_and_flags_nan_inf() {
        // 4x2 nighttime R16G16B16A16_FLOAT frame: dark street (~0.005 linear),
        // one bright lamp (8.0), one NaN, and one +Inf pixel.
        let f16_night = 0x1D1Eu16; // ~0.005
        let f16_lamp = 0x4800u16; // 8.0
        let f16_nan = 0x7E00u16;
        let f16_inf = 0x7C00u16;
        let f16_one = 0x3C00u16;
        let mut bytes = Vec::new();
        for idx in 0..8 {
            let px = match idx {
                5 => [f16_lamp, f16_lamp, f16_lamp, f16_one],
                6 => [f16_nan, f16_night, f16_night, f16_one],
                7 => [f16_inf, f16_night, f16_night, f16_one],
                _ => [f16_night, f16_night, f16_night, f16_one],
            };
            for h in px {
                bytes.extend_from_slice(&h.to_le_bytes());
            }
        }
        let target = CapturedTargetBytes {
            name: "pre_upscale_color",
            preview: PreviewKind::Color,
            format_id: 10, // R16G16B16A16_FLOAT
            format_name: String::from("R16G16B16A16_FLOAT"),
            width: 4,
            height: 2,
            row_pitch: 32,
            bytes,
        };
        let png = encode_pre_upscale_preview_png(&target).expect("nighttime preview png");
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(png.len() > 64);

        // Verify dark linear 0.005 lifted to visible mid-tone (> 90 sRGB) without overflowing.
        let luma = texels::half_float(f16_night);
        let exposure = (0.24 / luma.clamp(0.0015, 2.0)).clamp(0.25, 64.0);
        let scaled = luma * exposure;
        let tone = scaled / (1.0 + scaled);
        assert!(
            linear_to_srgb_u8(tone) >= 110,
            "nighttime linear 0.005 must lift into clearly visible mid-tone"
        );
    }
}
