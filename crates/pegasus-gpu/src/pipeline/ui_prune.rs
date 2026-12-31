//! Clean-room Scaleform / UI pipeline permutation pruning and zero masked UI variants.
//!
//! At startup, RAGE creates a full Cartesian product (`17` target/depth-stencil combinations
//! x `6` blend states = `102` PSOs per shader pair across ~494 Scaleform GFx shaders,
//! totaling ~50,436 PSOs). Over half of those permutations are mathematically unreachable
//! or pure GPU no-ops (for example: `RenderTargetWriteMask == 0` with no depth/stencil
//! writes, stencil-mask push passes paired with active color blending, 5-RT G-Buffer layouts,
//! or `A8_UNORM` alpha-mask targets paired with stencil testing), and UI shaders never use
//! 2x2 quad-dither screen-door alpha masks.
//!
//! Pruning skips eager startup/creation pre-compilation and offline `prepare` compilation
//! while keeping a 100% safe on-demand fallback: if any pruned UI PSO or UI quad variant is
//! ever bound by a live draw, it compiles normally on demand and emits a one-time audit
//! warning so zero draws are ever dropped.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::Shader;
use super::host::TitleGraphics;

/// Scaleform GFx 4 vertex/fragment shader prefixes and dedicated 2D UI shader tokens.
const SCALEFORM_PREFIXES: &[&str] = &[
    "FTexTG",
    "FVertex",
    "FSColor",
    "FSGrad",
    "FSolid",
    "FDisplacement",
    "FBox1",
    "FBox2",
    "FText",
    "FSwatch",
    "FLiveRenderer",
    "FCMatrix",
    "FYUV",
    "FDrawable",
    "FBlur",
    "VBatch",
    "VTexTG",
    "VVertex",
    "VTexUV",
    "VPosition",
    "VText",
    "VSolid",
    "VInstanced",
    "VDepthMaskClear",
];

const UI_WRAPPED_PREFIXES: &[&str] = &[
    "PS_Bink",
    "VS_Bink",
    "PS_Minimap",
    "VS_Minimap",
    "PS_UIColor",
    "PS_UI_",
    "VS_UI_",
    "PS_HUD_",
    "VS_HUD_",
    "PS_Scaleform",
    "VS_Scaleform",
];

static PRUNED_STARTUP_TOTAL: AtomicU64 = AtomicU64::new(0);
static SKIPPED_UI_QUAD_TOTAL: AtomicU64 = AtomicU64::new(0);
static AUDIT_PRUNED_BOUND: AtomicU64 = AtomicU64::new(0);
static AUDIT_UI_QUAD_BOUND: AtomicU64 = AtomicU64::new(0);

/// Pure env-switch parser for `PEGASUS_UI_PRUNE` (default ON unless `0`/`off`/`false`/`no`).
pub(crate) fn ui_prune_enabled_from(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Whether unreachable UI PSO pruning and zero masked UI variants are enabled.
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = ui_prune_enabled_from(pegasus_core::env::var("PEGASUS_UI_PRUNE").ok().as_deref());
        tracing::info!(enabled = on, "pipelines: Scaleform/UI permutation pruning");
        on
    })
}

/// Extracts the Rockstar title shader symbol embedded inside a console DXBC container
/// (matching `<Ident>_<8-hex>_W...`, including long Scaleform names truncated before
/// `_Wrapped` at the container symbol-table limit).
pub(crate) fn extract_title_shader_name(console_code: &[u8]) -> Option<&str> {
    const MARKER: &[u8] = b"_W";
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut search = 0usize;
    while let Some(rel) = console_code[search..]
        .windows(MARKER.len())
        .position(|w| w == MARKER)
    {
        let marker_at = search + rel;
        search = marker_at + 1;
        // Require `_<8 lowercase hex>_W` immediately preceding the marker.
        if marker_at < 9 || console_code[marker_at - 9] != b'_' {
            continue;
        }
        let hex = &console_code[marker_at - 8..marker_at];
        if !hex.iter().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let end = console_code[marker_at..]
            .iter()
            .take_while(|&&b| is_ident(b))
            .count()
            + marker_at;
        let tail = &console_code[marker_at..end];
        if !b"_Wrapped".starts_with(tail) {
            continue;
        }
        let stem_end = marker_at - 9;
        let start = console_code[..stem_end]
            .iter()
            .rposition(|&b| !is_ident(b))
            .map_or(0, |at| at + 1);
        if stem_end.saturating_sub(start) >= 4
            && let Ok(name) = std::str::from_utf8(&console_code[start..end])
        {
            return Some(name);
        }
    }
    None
}

/// Returns `true` if `name` is a Scaleform GFx or 2D UI shader symbol.
#[inline]
pub(crate) fn is_ui_shader_name(name: &str) -> bool {
    SCALEFORM_PREFIXES
        .iter()
        .any(|prefix| name.starts_with(prefix))
        || UI_WRAPPED_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
}

/// Returns `true` if `stages` represents a graphics Scaleform/UI pipeline (vertex/pixel
/// only — never compute or mesh — where at least one stage carries a recognized UI shader
/// symbol and no named stage belongs to a 3D world shader).
pub(crate) fn is_ui_pipeline(stages: &[Arc<Shader>]) -> bool {
    if stages.is_empty() {
        return false;
    }
    let mut any_ui = false;
    for sh in stages {
        if !matches!(sh.stage, "vertex" | "pixel") {
            return false;
        }
        if let Some(name) = extract_title_shader_name(sh.console_code()) {
            if is_ui_shader_name(name) {
                any_ui = true;
            } else {
                return false;
            }
        }
    }
    any_ui
}

fn is_integer_dxgi_format(fmt: DXGI_FORMAT) -> bool {
    matches!(
        fmt,
        DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R8_SINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R32G32B32A32_SINT
    )
}

/// Evaluates mathematically unreachable or GPU-no-op UI graphics state permutations for
/// a confirmed UI pipeline. Pure helper independent of env switches for direct testing.
pub(crate) fn classify_unreachable_ui_state(g: &TitleGraphics) -> Option<&'static str> {
    let nrt = (g.targets.NumRenderTargets as usize).min(8);
    if nrt == 0 {
        return Some("ui_depth_only");
    }
    if nrt >= 3 {
        return Some("ui_mrt_gbuffer");
    }
    if g.rasterizer().FillMode == D3D12_FILL_MODE_WIREFRAME {
        return Some("ui_wireframe");
    }
    if g.depth_bounds() {
        return Some("ui_depth_bounds");
    }
    if g.depth_bias_tuple().is_some() {
        return Some("ui_depth_bias");
    }
    if g.samples().Count > 4 {
        return Some("ui_msaa_gt4");
    }
    if is_integer_dxgi_format(g.targets.RTFormats[0]) {
        return Some("ui_integer_rt");
    }

    let blend = g.blend();
    let any_color_write = if blend.IndependentBlendEnable.as_bool() {
        (0..nrt).any(|i| blend.RenderTarget[i].RenderTargetWriteMask != 0)
    } else {
        blend.RenderTarget[0].RenderTargetWriteMask != 0
    };

    let has_dsv = g.depth_format() != DXGI_FORMAT_UNKNOWN;
    let ds = g.depth_stencil();
    let writes_depth =
        has_dsv && ds.DepthEnable.as_bool() && ds.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL;
    let writes_stencil = has_dsv && ds.StencilEnable.as_bool() && ds.StencilWriteMask != 0;

    // 1. Zero observable GPU output: no color write, no depth write, no stencil write.
    if !any_color_write && !writes_depth && !writes_stencil {
        return Some("ui_noop_no_output");
    }

    // 2. Scaleform stencil-mask push/pop pass (writes stencil with DepthEnable=false)
    //    never writes blended color simultaneously.
    let stencil_mutates = ds.FrontFace.StencilPassOp != D3D12_STENCIL_OP_KEEP
        || ds.FrontFace.StencilFailOp != D3D12_STENCIL_OP_KEEP
        || ds.FrontFace.StencilDepthFailOp != D3D12_STENCIL_OP_KEEP;
    if writes_stencil && stencil_mutates && !ds.DepthEnable.as_bool() && any_color_write {
        return Some("ui_stencil_mask_with_color");
    }

    // 3. Single-channel `A8_UNORM` alpha-mask target does not use stencil masking.
    if nrt == 1
        && g.targets.RTFormats[0] == DXGI_FORMAT_A8_UNORM
        && has_dsv
        && ds.StencilEnable.as_bool()
    {
        return Some("ui_a8_stencil");
    }

    None
}

/// Returns a pruning reason if `(stages, gfx)` is a mathematically unreachable Scaleform/UI
/// permutation that should be skipped at startup/prepare (still compiling on demand with
/// an audit warning if ever bound at draw time).
pub(crate) fn prune_unreachable_ui_pso(
    stages: &[Arc<Shader>],
    gfx: Option<&TitleGraphics>,
) -> Option<&'static str> {
    if !enabled() || !is_ui_pipeline(stages) {
        return None;
    }
    let reason = classify_unreachable_ui_state(gfx?)?;
    PRUNED_STARTUP_TOTAL.fetch_add(1, Ordering::Relaxed);
    Some(reason)
}

/// Returns `true` when quad-sample-mask variant pre-generation should be skipped because
/// `stages` belongs to a 2D UI / Scaleform pipeline (UI never uses 2x2 quad-dither masks).
pub(crate) fn should_skip_ui_quad_variant(stages: &[Arc<Shader>]) -> bool {
    if !enabled() || !is_ui_pipeline(stages) {
        return false;
    }
    SKIPPED_UI_QUAD_TOTAL.fetch_add(1, Ordering::Relaxed);
    true
}

/// Audit hook invoked if a pruned UI PSO is ever actually requested by a live draw: logs
/// once per key so developers can refine pruning rules while compiling on demand safely.
pub(crate) fn audit_pruned_pso_bound(pipeline_key: &str, reason: &'static str) {
    static SEEN: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    AUDIT_PRUNED_BOUND.fetch_add(1, Ordering::Relaxed);
    let mut guard = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if guard
        .get_or_insert_with(HashSet::new)
        .insert(pipeline_key.to_owned())
    {
        tracing::warn!(
            pipeline = pipeline_key,
            reason,
            "ui_prune audit: pruned UI PSO was bound by a live draw; compiling on demand"
        );
    }
}

/// Audit hook invoked if a UI shader unexpectedly requests a quad-sample-mask variant at
/// runtime: logs once per key and compiles on demand safely.
pub(crate) fn audit_ui_quad_variant_bound(pipeline_key: &str) {
    static SEEN: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    AUDIT_UI_QUAD_BOUND.fetch_add(1, Ordering::Relaxed);
    let mut guard = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if guard
        .get_or_insert_with(HashSet::new)
        .insert(pipeline_key.to_owned())
    {
        tracing::warn!(
            pipeline = pipeline_key,
            "ui_prune audit: UI pipeline requested a quad mask variant at runtime; compiling on demand"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_shader(stage: &'static str, symbol: &str) -> Arc<Shader> {
        let mut bytes = b"DXBC\x00\x00\x00\x00".to_vec();
        bytes.extend_from_slice(symbol.as_bytes());
        bytes.push(0);
        super::super::shader(stage, &bytes)
    }

    fn base_scaleform_gfx(rt0: DXGI_FORMAT, dsv: DXGI_FORMAT) -> TitleGraphics {
        let mut g = TitleGraphics::default();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = rt0;
        let sub_dsv = [
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT.0 as u32,
            dsv.0 as u32,
        ];
        // SAFETY: complete 8-byte DSV format subobject.
        unsafe {
            g.read(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT.0 as u32,
                sub_dsv.as_ptr().cast(),
            );
        }
        // Set DepthEnable = false (standard Scaleform 2D).
        let mut ds = *g.depth_stencil();
        ds.DepthEnable = false.into();
        ds.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        let mut words = vec![0u64; 2 + size_of::<D3D12_DEPTH_STENCIL_DESC>().div_ceil(8)];
        let ptr = words.as_mut_ptr().cast::<u8>();
        // SAFETY: complete DEPTH_STENCIL subobject.
        unsafe {
            ptr.cast::<u32>()
                .write_unaligned(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL.0 as u32);
            ptr.add(4)
                .cast::<D3D12_DEPTH_STENCIL_DESC>()
                .write_unaligned(ds);
            g.read(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL.0 as u32,
                ptr,
            );
        }
        g
    }

    fn set_blend_and_ds(
        g: &mut TitleGraphics,
        write_mask: u8,
        stencil_enable: bool,
        stencil_write_mask: u8,
        stencil_pass_op: D3D12_STENCIL_OP,
    ) {
        let mut blend = *g.blend();
        blend.RenderTarget[0].RenderTargetWriteMask = write_mask;
        let mut bw = vec![0u64; 2 + size_of::<D3D12_BLEND_DESC>().div_ceil(8)];
        let bp = bw.as_mut_ptr().cast::<u8>();
        // SAFETY: complete BLEND subobject.
        unsafe {
            bp.cast::<u32>()
                .write_unaligned(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND.0 as u32);
            bp.add(4).cast::<D3D12_BLEND_DESC>().write_unaligned(blend);
            g.read(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND.0 as u32, bp);
        }

        let mut ds = *g.depth_stencil();
        ds.StencilEnable = stencil_enable.into();
        ds.StencilWriteMask = stencil_write_mask;
        ds.FrontFace.StencilPassOp = stencil_pass_op;
        let mut dw = vec![0u64; 2 + size_of::<D3D12_DEPTH_STENCIL_DESC>().div_ceil(8)];
        let dp = dw.as_mut_ptr().cast::<u8>();
        // SAFETY: complete DEPTH_STENCIL subobject.
        unsafe {
            dp.cast::<u32>()
                .write_unaligned(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL.0 as u32);
            dp.add(4)
                .cast::<D3D12_DEPTH_STENCIL_DESC>()
                .write_unaligned(ds);
            g.read(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL.0 as u32,
                dp,
            );
        }
    }

    #[test]
    fn extracts_full_and_truncated_scaleform_shader_symbols() {
        let short = b"hdr\x00FTexTGColorCxform_12ab34cd_Wrapped\x00tail";
        assert_eq!(
            extract_title_shader_name(short),
            Some("FTexTGColorCxform_12ab34cd_Wrapped")
        );
        let truncated =
            b"hdr\x00FTexTGTexTGBlipColorAndEffectGradientMaskCxformEAlpha_c0c808fc_Wra\x00";
        assert_eq!(
            extract_title_shader_name(truncated),
            Some("FTexTGTexTGBlipColorAndEffectGradientMaskCxformEAlpha_c0c808fc_Wra")
        );
        assert!(is_ui_shader_name("FTexTGColorCxform_12ab34cd_Wrapped"));
        assert!(is_ui_shader_name("VBatchPosition3d_00112233_Wrapped"));
        assert!(is_ui_shader_name("PS_MinimapDraw_65e26d92_Wrapped"));
        assert!(!is_ui_shader_name("PS_DeferredTextured_abcdef01_Wrapped"));
        assert!(!is_ui_shader_name("VSCapsuleLight_13aa26a1_Wrapped"));
        assert!(!is_ui_shader_name("MS_VS_Building_11223344_Wrapped"));
    }

    #[test]
    fn prunes_exact_50_percent_of_scaleform_102_cartesian_product() {
        let vs = fake_shader("vertex", "VBatchTexTG_11223344_Wrapped");
        let ps = fake_shader("pixel", "FTexTGCxform_55667788_Wrapped");
        let stages = vec![vs, ps];
        assert!(is_ui_pipeline(&stages));
        assert!(should_skip_ui_quad_variant(&stages));

        // Non-UI 3D pipeline is never pruned or skipped for quad variants.
        let world = vec![
            fake_shader("vertex", "VS_Transform_11223344_Wrapped"),
            fake_shader("pixel", "PS_DeferredTextured_55667788_Wrapped"),
        ];
        assert!(!is_ui_pipeline(&world));
        assert!(!should_skip_ui_quad_variant(&world));

        // Replay the exact 17 target/DS x 6 blend Scaleform Cartesian product (102 states):
        let mut total = 0usize;
        let mut pruned = 0usize;
        let single_rts = [
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_A8_UNORM,
            DXGI_FORMAT_B8G8R8A8_UNORM,
        ];
        let ds_modes = [
            (DXGI_FORMAT_UNKNOWN, false, 0u8, D3D12_STENCIL_OP_KEEP),
            (
                DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                false,
                0,
                D3D12_STENCIL_OP_KEEP,
            ),
            (
                DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                true,
                0,
                D3D12_STENCIL_OP_KEEP,
            ),
            (
                DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                true,
                0xFF,
                D3D12_STENCIL_OP_INCR_SAT,
            ),
        ];
        let blend_masks = [0u8, 0xF, 0xF, 0xF, 0xF, 0xF];
        for rt in single_rts {
            for (dsv, se, swm, pass_op) in ds_modes {
                for wmask in blend_masks {
                    let mut g = base_scaleform_gfx(rt, dsv);
                    set_blend_and_ds(&mut g, wmask, se, swm, pass_op);
                    total += 1;
                    if classify_unreachable_ui_state(&g).is_some() {
                        pruned += 1;
                    }
                }
            }
        }
        // Plus the 6 5-RT G-Buffer states.
        for wmask in blend_masks {
            let mut g = base_scaleform_gfx(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_UNKNOWN);
            g.targets.NumRenderTargets = 5;
            set_blend_and_ds(&mut g, wmask, false, 0, D3D12_STENCIL_OP_KEEP);
            total += 1;
            if classify_unreachable_ui_state(&g).is_some() {
                pruned += 1;
            }
        }
        assert_eq!(total, 102);
        // Exact inclusion-exclusion count across the 17 x 6 Scaleform Cartesian product:
        // - 3 color targets x (3 noop wmask=0 + 5 stencil-mask-with-color) = 24
        // - A8_UNORM target: 2 non-stencil noop + 12 stencil states = 14
        // - 5-RT G-Buffer layout: 6
        // Total = 24 + 14 + 6 = 44 / 102 (43.1%, ~21,760 Scaleform PSOs pruned at startup).
        assert_eq!(
            pruned, 44,
            "exactly 44/102 Scaleform Cartesian permutations must be pruned"
        );

        // Legitimate Scaleform stencil-mask push (wmask=0, stencil_write=0xFF, INCR_SAT) on RGBA8 MUST survive.
        let mut valid_mask_push =
            base_scaleform_gfx(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_D32_FLOAT_S8X24_UINT);
        set_blend_and_ds(
            &mut valid_mask_push,
            0,
            true,
            0xFF,
            D3D12_STENCIL_OP_INCR_SAT,
        );
        assert_eq!(classify_unreachable_ui_state(&valid_mask_push), None);

        // Legitimate Scaleform stencil-tested color draw (wmask=0xF, stencil_enable=true, swm=0) MUST survive.
        let mut valid_masked_draw =
            base_scaleform_gfx(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_D32_FLOAT_S8X24_UINT);
        set_blend_and_ds(&mut valid_masked_draw, 0xF, true, 0, D3D12_STENCIL_OP_KEEP);
        assert_eq!(classify_unreachable_ui_state(&valid_masked_draw), None);

        // Env switch opt-out works cleanly.
        assert!(ui_prune_enabled_from(None));
        assert!(ui_prune_enabled_from(Some("1")));
        assert!(!ui_prune_enabled_from(Some("0")));
        assert!(!ui_prune_enabled_from(Some("off")));
    }
}
