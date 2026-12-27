//! Frame-Graph Section 4.5 Ray Tracing Plug-Ins (`PEGASUS_FG_RT_WATER`,
//! `PEGASUS_FG_RT_LIGHTS`).
//!
//! Ships two zero-cache-bust, live-toggleable (`When::Now`) DXR 1.2 frame-graph
//! plug-ins riding on `pegasus_framegraph::{tags, scene, hooks}`:
//!
//! - **Plug-In A — Pure DXR 1.2 RT Water Reflections (`PEGASUS_FG_RT_WATER`, default OFF):**
//!   - Intercepts `11276d0c8bbe180a` (`CS_RayPrePass_Water_SSR`) and swaps in RAGE 9's
//!     ABI-identical SSR-less pure-RT twin `049459e0c78e0d50` (`CS_RayPrePass_Water`).
//!   - Intercepts `03e3e26783a5799b` (`CS_RayBudgeting_Cull_RayBinning`) **strictly when
//!     compute `ud[6] == 2` (Water kind)** and swaps in the in-memory GFX10-patched variant
//!     that pins budget tier to 3 and lifts the view-angle cull floor (leaving Opaque `0`
//!     and Alpha `1` 100% untouched).
//! - **Plug-In B — Direct Physical RT Local Lights & Directional RT Shadows
//!   (`PEGASUS_FG_RT_LIGHTS`, default OFF):**
//!   - Intercepts `2620618869072a85` (`CS_RTConstantCostShadowsTileClassificationNormalCones`)
//!     and swaps in the in-memory GFX10-patched variant (`0.75f -> 0.0f` share threshold),
//!     promoting local RT shadows from fractional checkerboards up to `FullAdaptive`
//!     (`dbdbf36298727135`).
//!   - Intercepts `67353810417f6c19` (`CS_CalcRTClassificationListCounts`) and
//!     `4e9b58cc637d9272` (`CS_WriteRTClassificationResults`) and swaps in the pre-built
//!     dual-heap (`1M` NVIDIA / `2M` AMD RADV) `full-rt/` variant promoting `1/8` and `1/4 RPP`
//!     directional RT shadow tiles to `1/2 RPP` HQ (`ffd9788ba9fec033`).
//!
//! **Zero-Cache-Churn & Zero-Idle-Overhead Invariants:**
//! - When both plug-ins are OFF (pure Series X default), zero hooks are registered in
//!   `pegasus_framegraph::hooks`, so `has_hooks()` short-circuits on a single `Relaxed`
//!   atomic load (`0 ns`).
//! - Alternate compute pipelines are translated and compiled strictly in memory on first
//!   hook hit (`HostPipeline::build_ephemeral_compute`) and cached forever in `OnceLock`
//!   slots — never writing to `shader_cache`, `pipeline::blobs`, or `warm-manifest`
//!   (`shader-abi` stays 100% bit-identical, `created_without_blob == 0`).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use pegasus_framegraph::hooks::{
    FgPassHook, HookAction, HookId, evaluate_hooks, register_hook, unregister_hook,
};
use pegasus_framegraph::scene::FgSceneHandles;
use pegasus_framegraph::tags::{FgPassTag, classify_shader_hash};
use pegasus_shader::{Container, FourCC, HwStage, ResourceType};

use crate::descriptor::{RtvRecord, View};
use crate::pipeline::host::HostPipeline;
use crate::pipeline::{Translated, assemble_translated, lookup_console_container};

// Canonical 16-hex title shader hashes intercepted by Section 4.5 RT plug-ins.
pub(crate) const HASH_WATER_PREPASS_SSR: &str = "11276d0c8bbe180a";
pub(crate) const HASH_WATER_PREPASS_PURE_RT: &str = "049459e0c78e0d50";
pub(crate) const HASH_REFLECTION_RAY_BUDGET: &str = "03e3e26783a5799b";
pub(crate) const HASH_LOCAL_SHADOW_TILE_CLASSIFY: &str = "2620618869072a85";
pub(crate) const HASH_DIR_SHADOW_LIST_COUNTS: &str = "67353810417f6c19";
pub(crate) const HASH_DIR_SHADOW_WRITE_RESULTS: &str = "4e9b58cc637d9272";

/// RAGE reflection dispatch kind constant stored in compute `ud[6]` for water passes.
pub(crate) const REFLECTION_KIND_WATER: u32 = 2;

/// GFX10 `s_nop 0` instruction word used to nop out the view-angle cull instruction.
const GFX10_S_NOP: u32 = 0xBF80_0000;

/// Verified GFX10 fingerprint and byte edits for `CS_RayBudgeting_Cull_RayBinning`
/// (`03e3e26783a5799b`): pin budget tier to 3 + lift view-angle cull minimum.
const WATER_BUDGET_CODE_LEN: usize = 3456;
const WATER_BUDGET_CODE_FNV: u64 = 0xeb2a_d04b_8505_73f6;
const WATER_BUDGET_EDITS: [(usize, u32); 2] = [
    (0x06c8, 0x7E18_0283), // v_mov_b32 v12, 3 (was v_min_u32 v12, 3, v12)
    (0x07a0, GFX10_S_NOP), // s_nop 0 (drop view-angle cull min)
];

/// Verified GFX10 fingerprint and byte edit for
/// `CS_RTConstantCostShadowsTileClassificationNormalCones` (`2620618869072a85`):
/// lower share threshold literal from `0.75f` (`0x3f40068e`) to `0.0f`.
const LIGHTS_LOCAL_CODE_LEN: usize = 12544;
const LIGHTS_LOCAL_CODE_FNV: u64 = 0xb65c_23c4_01d0_60aa;
const LIGHTS_LOCAL_EDITS: [(usize, u32); 1] = [
    (0x2718, 0x0000_0000), // 0.0f literal (was 0.75f / 0x3f40068e)
];

/// Stable `SwapPipelineVariant(u32)` IDs emitted by registered Section 4.5 hooks.
pub(crate) const VARIANT_WATER_TWIN: u32 = 1;
pub(crate) const VARIANT_WATER_BUDGET: u32 = 2;
pub(crate) const VARIANT_LIGHTS_LOCAL: u32 = 3;
pub(crate) const VARIANT_LIGHTS_DIR_COUNTS: u32 = 4;
pub(crate) const VARIANT_LIGHTS_DIR_WRITE: u32 = 5;

/// Outcome returned to `draw::State::dispatch` / `draw::State::execute_indirect`.
pub(crate) enum DispatchHookOutcome {
    Keep,
    Suppress,
    SwapPipeline(&'static HostPipeline),
}

// ---------------------------------------------------------------------------
// Live toggle & hook registration state
// ---------------------------------------------------------------------------

static RT_WATER_ACTIVE: AtomicBool = AtomicBool::new(false);
static RT_LIGHTS_ACTIVE: AtomicBool = AtomicBool::new(false);
static WATER_EXPLICIT: AtomicBool = AtomicBool::new(false);
static LIGHTS_EXPLICIT: AtomicBool = AtomicBool::new(false);

struct RegisteredHooks {
    water_id: Option<HookId>,
    lights_id: Option<HookId>,
}

static HOOK_STATE: Mutex<RegisteredHooks> = Mutex::new(RegisteredHooks {
    water_id: None,
    lights_id: None,
});

// ---------------------------------------------------------------------------
// Lock-free per-frame scene handle capture (guarded by `has_hooks()`)
// ---------------------------------------------------------------------------

struct AtomicSceneHandles {
    tlas_gpu_va: AtomicU64,
    gbuffer_albedo: AtomicUsize,
    gbuffer_normals_roughness: AtomicUsize,
    depth: AtomicUsize,
    motion_vectors: AtomicUsize,
    light_buf_handle: AtomicUsize,
    light_buf_va: AtomicU64,
    light_buf_stride: AtomicU32,
    water_targets: [AtomicUsize; 4],
    pre_upscale_hdr: AtomicUsize,
    captures_total: AtomicU64,
}

impl AtomicSceneHandles {
    const fn new() -> Self {
        Self {
            tlas_gpu_va: AtomicU64::new(0),
            gbuffer_albedo: AtomicUsize::new(0),
            gbuffer_normals_roughness: AtomicUsize::new(0),
            depth: AtomicUsize::new(0),
            motion_vectors: AtomicUsize::new(0),
            light_buf_handle: AtomicUsize::new(0),
            light_buf_va: AtomicU64::new(0),
            light_buf_stride: AtomicU32::new(0),
            water_targets: [const { AtomicUsize::new(0) }; 4],
            pre_upscale_hdr: AtomicUsize::new(0),
            captures_total: AtomicU64::new(0),
        }
    }

    fn snapshot(&self, reflection_kind: Option<u32>) -> FgSceneHandles {
        let lb_handle = self.light_buf_handle.load(Ordering::Relaxed);
        let lb_va = self.light_buf_va.load(Ordering::Relaxed);
        let lb_stride = self.light_buf_stride.load(Ordering::Relaxed);
        let light_buffer = (lb_handle != 0 || lb_va != 0).then_some((lb_handle, lb_va, lb_stride));
        FgSceneHandles {
            tlas_gpu_va: self.tlas_gpu_va.load(Ordering::Relaxed),
            gbuffer_albedo: self.gbuffer_albedo.load(Ordering::Relaxed),
            gbuffer_normals_roughness: self.gbuffer_normals_roughness.load(Ordering::Relaxed),
            depth: self.depth.load(Ordering::Relaxed),
            motion_vectors: self.motion_vectors.load(Ordering::Relaxed),
            light_buffer,
            water_targets: [
                self.water_targets[0].load(Ordering::Relaxed),
                self.water_targets[1].load(Ordering::Relaxed),
                self.water_targets[2].load(Ordering::Relaxed),
                self.water_targets[3].load(Ordering::Relaxed),
            ],
            pre_upscale_hdr: self.pre_upscale_hdr.load(Ordering::Relaxed),
            reflection_kind,
        }
    }

    #[cfg(test)]
    fn reset(&self) {
        self.tlas_gpu_va.store(0, Ordering::Relaxed);
        self.gbuffer_albedo.store(0, Ordering::Relaxed);
        self.gbuffer_normals_roughness.store(0, Ordering::Relaxed);
        self.depth.store(0, Ordering::Relaxed);
        self.motion_vectors.store(0, Ordering::Relaxed);
        self.light_buf_handle.store(0, Ordering::Relaxed);
        self.light_buf_va.store(0, Ordering::Relaxed);
        self.light_buf_stride.store(0, Ordering::Relaxed);
        for slot in &self.water_targets {
            slot.store(0, Ordering::Relaxed);
        }
        self.pre_upscale_hdr.store(0, Ordering::Relaxed);
        self.captures_total.store(0, Ordering::Relaxed);
    }
}

static SCENE_HANDLES: AtomicSceneHandles = AtomicSceneHandles::new();

// ---------------------------------------------------------------------------
// Live swap & telemetry counters (window + cumulative)
// ---------------------------------------------------------------------------

struct PluginCounters {
    water_twin_swaps: AtomicU64,
    water_budget_swaps: AtomicU64,
    lights_local_swaps: AtomicU64,
    lights_dir_swaps: AtomicU64,
}

impl PluginCounters {
    const fn new() -> Self {
        Self {
            water_twin_swaps: AtomicU64::new(0),
            water_budget_swaps: AtomicU64::new(0),
            lights_local_swaps: AtomicU64::new(0),
            lights_dir_swaps: AtomicU64::new(0),
        }
    }
}

static CUMULATIVE_STATS: PluginCounters = PluginCounters::new();
static WINDOW_STATS: PluginCounters = PluginCounters::new();

#[inline]
fn bump_counter(win: &AtomicU64, cum: &AtomicU64) {
    win.fetch_add(1, Ordering::Relaxed);
    cum.fetch_add(1, Ordering::Relaxed);
}

/// Snapshot of Section 4.5 Frame-Graph RT Plug-Ins state & cumulative counters
/// (exported to F10 `state.json` under `subsystems.framegraph_rt_plugins`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RtPluginsTelemetrySnapshot {
    pub rt_water_active: bool,
    pub rt_lights_active: bool,
    pub rt_water_swaps: u64,
    pub rt_water_twin_swaps: u64,
    pub rt_water_budget_swaps: u64,
    pub rt_lights_swaps: u64,
    pub rt_lights_local_swaps: u64,
    pub rt_lights_dir_swaps: u64,
    pub scene_handles_captured: u64,
    pub tlas_gpu_va: u64,
    pub has_gbuffer: bool,
    pub has_water_targets: bool,
    pub has_light_buffer: bool,
}

/// Returns cumulative telemetry snapshot non-destructively (for F10 `state.json`).
pub fn telemetry_snapshot() -> RtPluginsTelemetrySnapshot {
    let water_twin = CUMULATIVE_STATS.water_twin_swaps.load(Ordering::Relaxed);
    let water_budget = CUMULATIVE_STATS.water_budget_swaps.load(Ordering::Relaxed);
    let lights_local = CUMULATIVE_STATS.lights_local_swaps.load(Ordering::Relaxed);
    let lights_dir = CUMULATIVE_STATS.lights_dir_swaps.load(Ordering::Relaxed);
    let snap = SCENE_HANDLES.snapshot(None);
    RtPluginsTelemetrySnapshot {
        rt_water_active: RT_WATER_ACTIVE.load(Ordering::Relaxed),
        rt_lights_active: RT_LIGHTS_ACTIVE.load(Ordering::Relaxed),
        rt_water_swaps: water_twin.saturating_add(water_budget),
        rt_water_twin_swaps: water_twin,
        rt_water_budget_swaps: water_budget,
        rt_lights_swaps: lights_local.saturating_add(lights_dir),
        rt_lights_local_swaps: lights_local,
        rt_lights_dir_swaps: lights_dir,
        scene_handles_captured: SCENE_HANDLES.captures_total.load(Ordering::Relaxed),
        tlas_gpu_va: snap.tlas_gpu_va,
        has_gbuffer: snap.has_gbuffer(),
        has_water_targets: snap.water_targets.iter().any(|&h| h != 0),
        has_light_buffer: snap.light_buffer.is_some(),
    }
}

/// Emits periodic info log for active Section 4.5 RT plug-ins.
pub(crate) fn report_periodic_line(frame_count: f64) {
    if frame_count <= 0.0 {
        return;
    }
    let wt = WINDOW_STATS.water_twin_swaps.swap(0, Ordering::Relaxed);
    let wb = WINDOW_STATS.water_budget_swaps.swap(0, Ordering::Relaxed);
    let ll = WINDOW_STATS.lights_local_swaps.swap(0, Ordering::Relaxed);
    let ld = WINDOW_STATS.lights_dir_swaps.swap(0, Ordering::Relaxed);
    let water_on = RT_WATER_ACTIVE.load(Ordering::Relaxed);
    let lights_on = RT_LIGHTS_ACTIVE.load(Ordering::Relaxed);
    if !water_on && !lights_on && wt == 0 && wb == 0 && ll == 0 && ld == 0 {
        return;
    }
    let snap = SCENE_HANDLES.snapshot(None);
    let captures = SCENE_HANDLES.captures_total.load(Ordering::Relaxed);
    tracing::info!(
        "framegraph: sec45: rt_water={} (twin={:.1}/f, budget_w={:.1}/f), rt_lights={} (local={:.1}/f, dir={:.1}/f), scene_handles={} [tlas={} gbuf={} water={} light={}]",
        water_on,
        wt as f64 / frame_count,
        wb as f64 / frame_count,
        lights_on,
        ll as f64 / frame_count,
        ld as f64 / frame_count,
        captures,
        snap.has_tlas(),
        snap.has_gbuffer(),
        snap.water_targets.iter().any(|&h| h != 0),
        snap.light_buffer.is_some(),
    );
}

// ---------------------------------------------------------------------------
// Public live toggle API (wired to F1 -> Graphics & env switches)
// ---------------------------------------------------------------------------

/// Initializes Section 4.5 RT plug-ins from `PEGASUS_FG_RT_WATER` and
/// `PEGASUS_FG_RT_LIGHTS` if not already configured via `settings::load`.
pub(crate) fn init_from_env() {
    if !WATER_EXPLICIT.load(Ordering::Acquire) {
        let on = crate::perf_flags::opt_fg_rt_water();
        apply_water_toggle(on);
    }
    if !LIGHTS_EXPLICIT.load(Ordering::Acquire) {
        let on = crate::perf_flags::opt_fg_rt_lights();
        apply_lights_toggle(on);
    }
}

/// Live-enables or disables Plug-In A (`Pure RT Water Reflections`).
/// Safe to toggle at any time (`When::Now`); requires `PEGASUS_FRAMEGRAPH != 0`.
pub fn set_rt_water(enabled: bool) {
    WATER_EXPLICIT.store(true, Ordering::Release);
    apply_water_toggle(enabled);
}

/// Live-enables or disables Plug-In B (`Full-Rate RT Lights & Shadows`).
/// Safe to toggle at any time (`When::Now`); requires `PEGASUS_FRAMEGRAPH != 0`.
pub fn set_rt_lights(enabled: bool) {
    LIGHTS_EXPLICIT.store(true, Ordering::Release);
    apply_lights_toggle(enabled);
}

/// Returns whether Plug-In A (`Pure RT Water Reflections`) is currently active.
#[inline]
pub fn rt_water_active() -> bool {
    RT_WATER_ACTIVE.load(Ordering::Relaxed)
}

/// Returns whether Plug-In B (`Full-Rate RT Lights & Shadows`) is currently active.
#[inline]
pub fn rt_lights_active() -> bool {
    RT_LIGHTS_ACTIVE.load(Ordering::Relaxed)
}

/// Concise footer status text for `F1 -> Graphics` Pure RT Water Reflections.
pub fn water_status_text() -> String {
    if !pegasus_framegraph::framegraph_enabled() {
        return pegasus_core::i18n::text("status.fg_rt_master_off").to_owned();
    }
    if rt_water_active() {
        let swaps = CUMULATIVE_STATS.water_twin_swaps.load(Ordering::Relaxed)
            + CUMULATIVE_STATS.water_budget_swaps.load(Ordering::Relaxed);
        if swaps > 0 {
            pegasus_core::i18n::format("status.fg_rt_water_active", &[&swaps])
        } else {
            pegasus_core::i18n::text("status.fg_rt_water_armed").to_owned()
        }
    } else {
        String::new()
    }
}

/// Concise footer status text for `F1 -> Graphics` Full-Rate RT Lights & Shadows.
pub fn lights_status_text() -> String {
    if !pegasus_framegraph::framegraph_enabled() {
        return pegasus_core::i18n::text("status.fg_rt_master_off").to_owned();
    }
    if rt_lights_active() {
        let swaps = CUMULATIVE_STATS.lights_local_swaps.load(Ordering::Relaxed)
            + CUMULATIVE_STATS.lights_dir_swaps.load(Ordering::Relaxed);
        if swaps > 0 {
            pegasus_core::i18n::format("status.fg_rt_lights_active", &[&swaps])
        } else {
            pegasus_core::i18n::text("status.fg_rt_lights_armed").to_owned()
        }
    } else {
        String::new()
    }
}

fn apply_water_toggle(requested: bool) {
    let effective = requested && pegasus_framegraph::framegraph_enabled();
    let mut guard = HOOK_STATE.lock().unwrap_or_else(|p| p.into_inner());
    let changed = RT_WATER_ACTIVE.swap(effective, Ordering::AcqRel) != effective;
    if effective {
        if guard.water_id.is_none() {
            guard.water_id = Some(register_hook(Arc::new(PureRtWaterPlugin)));
        }
    } else if let Some(id) = guard.water_id.take() {
        let _ = unregister_hook(id);
    }
    if changed {
        tracing::info!(
            plugin = "PEGASUS_FG_RT_WATER",
            active = effective,
            "framegraph: section 4.5 RT plug-in state changed"
        );
    }
}

fn apply_lights_toggle(requested: bool) {
    let effective = requested && pegasus_framegraph::framegraph_enabled();
    let mut guard = HOOK_STATE.lock().unwrap_or_else(|p| p.into_inner());
    let changed = RT_LIGHTS_ACTIVE.swap(effective, Ordering::AcqRel) != effective;
    if effective {
        if guard.lights_id.is_none() {
            guard.lights_id = Some(register_hook(Arc::new(FullRateRtLightsPlugin)));
        }
    } else if let Some(id) = guard.lights_id.take() {
        let _ = unregister_hook(id);
    }
    if changed {
        tracing::info!(
            plugin = "PEGASUS_FG_RT_LIGHTS",
            active = effective,
            "framegraph: section 4.5 RT plug-in state changed"
        );
    }
}

// ---------------------------------------------------------------------------
// Registered Section 4.5 FgPassHook implementations
// ---------------------------------------------------------------------------

struct PureRtWaterPlugin;

impl FgPassHook for PureRtWaterPlugin {
    fn name(&self) -> &'static str {
        "framegraph_rt_water"
    }

    fn on_pass(
        &self,
        tag: FgPassTag,
        shader_hash: Option<&str>,
        scene: &FgSceneHandles,
    ) -> HookAction {
        if tag != FgPassTag::WaterReflections {
            return HookAction::Keep;
        }
        match shader_hash {
            Some(HASH_WATER_PREPASS_SSR) => HookAction::SwapPipelineVariant(VARIANT_WATER_TWIN),
            Some(HASH_REFLECTION_RAY_BUDGET)
                if scene.reflection_kind == Some(REFLECTION_KIND_WATER) =>
            {
                HookAction::SwapPipelineVariant(VARIANT_WATER_BUDGET)
            }
            _ => HookAction::Keep,
        }
    }
}

struct FullRateRtLightsPlugin;

impl FgPassHook for FullRateRtLightsPlugin {
    fn name(&self) -> &'static str {
        "framegraph_rt_lights"
    }

    fn on_pass(
        &self,
        tag: FgPassTag,
        shader_hash: Option<&str>,
        _scene: &FgSceneHandles,
    ) -> HookAction {
        if tag != FgPassTag::ShadowTileRt {
            return HookAction::Keep;
        }
        match shader_hash {
            Some(HASH_LOCAL_SHADOW_TILE_CLASSIFY) => {
                HookAction::SwapPipelineVariant(VARIANT_LIGHTS_LOCAL)
            }
            Some(HASH_DIR_SHADOW_LIST_COUNTS) => {
                HookAction::SwapPipelineVariant(VARIANT_LIGHTS_DIR_COUNTS)
            }
            Some(HASH_DIR_SHADOW_WRITE_RESULTS) => {
                HookAction::SwapPipelineVariant(VARIANT_LIGHTS_DIR_WRITE)
            }
            _ => HookAction::Keep,
        }
    }
}

// ---------------------------------------------------------------------------
// Live scene handle capture helpers (strictly called when `has_hooks()`)
// ---------------------------------------------------------------------------

/// Captures G-buffer albedo (`rt0`), normals+roughness (`rt1`), and depth
/// handles during deferred opaque `OMSetRenderTargets` (6-RT sets).
pub(crate) fn note_gbuffer_targets(views: &[RtvRecord], depth_view: Option<RtvRecord>) {
    if views.len() < 3 {
        return;
    }
    let rt0 = views[0].resource as usize;
    let rt1 = views[1].resource as usize;
    if rt0 == 0 || rt1 == 0 {
        return;
    }
    let depth = depth_view.map_or(0, |d| d.resource as usize);
    SCENE_HANDLES.gbuffer_albedo.store(rt0, Ordering::Relaxed);
    SCENE_HANDLES
        .gbuffer_normals_roughness
        .store(rt1, Ordering::Relaxed);
    if depth != 0 {
        SCENE_HANDLES.depth.store(depth, Ordering::Relaxed);
    }
    SCENE_HANDLES.captures_total.fetch_add(1, Ordering::Relaxed);
}

/// Captures the main world top-level acceleration structure GPU virtual address
/// (`task.top && task.count >= 256` in `rt::build`).
pub(crate) fn note_tlas(gpu_va: u64) {
    if gpu_va == 0 {
        return;
    }
    SCENE_HANDLES.tlas_gpu_va.store(gpu_va, Ordering::Relaxed);
    SCENE_HANDLES.captures_total.fetch_add(1, Ordering::Relaxed);
}

fn capture_water_targets_from_state(state: &crate::draw::State, host: &HostPipeline) {
    let Some(stage) = host.stages.first() else {
        return;
    };
    let Some(table1) = state.compute_table(1) else {
        return;
    };
    let mut found = [0usize; 4];
    let mut count = 0usize;
    for plan in &stage.bind_plan.table_plans {
        if plan.table_slot != 1 {
            continue;
        }
        for used in &plan.used {
            if used.kind != ResourceType::Uav {
                continue;
            }
            let addr = table1.wrapping_add(u64::from(used.table_offset_dwords) * 4);
            if let Some(View::Unordered(res, _, _)) = crate::descriptor::view(addr)
                && res != 0
                && !found[..count].contains(&res)
            {
                found[count] = res;
                count += 1;
                if count == found.len() {
                    break;
                }
            }
        }
    }
    if count > 0 {
        for (slot, &val) in SCENE_HANDLES.water_targets.iter().zip(&found) {
            slot.store(val, Ordering::Relaxed);
        }
        SCENE_HANDLES.captures_total.fetch_add(1, Ordering::Relaxed);
    }
}

fn capture_light_buffer_from_state(state: &crate::draw::State, host: &HostPipeline) {
    let Some(stage) = host.stages.first() else {
        return;
    };
    for plan in &stage.bind_plan.table_plans {
        let Some(table_base) = state.compute_table(usize::from(plan.table_slot)) else {
            continue;
        };
        for used in &plan.used {
            let addr = table_base.wrapping_add(u64::from(used.table_offset_dwords) * 4);
            let Some(view) = crate::descriptor::view(addr) else {
                continue;
            };
            let title_res = match &view {
                View::Shader(r, _) | View::Unordered(r, _, _) => *r,
                View::Constant(_, _) => 0,
                _ => continue,
            };
            if let Some((buf_va, buf_len)) = crate::descriptor::host::buffer_range(&view)
                && buf_va != 0
            {
                let stride_or_size = if used.stride != 0 {
                    used.stride
                } else {
                    buf_len.min(u64::from(u32::MAX)) as u32
                };
                SCENE_HANDLES
                    .light_buf_handle
                    .store(title_res, Ordering::Relaxed);
                SCENE_HANDLES.light_buf_va.store(buf_va, Ordering::Relaxed);
                SCENE_HANDLES
                    .light_buf_stride
                    .store(stride_or_size, Ordering::Relaxed);
                SCENE_HANDLES.captures_total.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch hook entrypoint (called from `draw/issue.rs` & `draw/indirect_exec.rs`)
// ---------------------------------------------------------------------------

/// Returns `true` when `shader_hash` may be intercepted by a Section 4.5 RT
/// plug-in (used by `draw/indirect_exec.rs` to prevent speculative continuation
/// coalescing from bypassing hook evaluation).
#[inline]
pub(crate) fn touches_shader(shader_hash: &str) -> bool {
    matches!(
        shader_hash,
        HASH_WATER_PREPASS_SSR
            | HASH_REFLECTION_RAY_BUDGET
            | HASH_LOCAL_SHADOW_TILE_CLASSIFY
            | HASH_DIR_SHADOW_LIST_COUNTS
            | HASH_DIR_SHADOW_WRITE_RESULTS
    )
}

/// Evaluates registered Section 4.5 hooks for a compute dispatch BEFORE
/// `State::bind` (and BEFORE `group_base` on indirect dispatches).
///
/// Callers check `pegasus_framegraph::has_hooks()` first so when both plug-ins
/// are OFF this function is never entered (`0 ns`).
pub(crate) fn before_compute_dispatch(
    state: &crate::draw::State,
    host: &HostPipeline,
    shader_hash: &str,
) -> DispatchHookOutcome {
    let tag = classify_shader_hash(shader_hash);
    if tag == FgPassTag::Unknown {
        return DispatchHookOutcome::Keep;
    }

    match tag {
        FgPassTag::WaterReflections => capture_water_targets_from_state(state, host),
        FgPassTag::ShadowTileRt => capture_light_buffer_from_state(state, host),
        _ => {}
    }

    let reflection_kind = if shader_hash == HASH_REFLECTION_RAY_BUDGET {
        state
            .compute_user_data_word(host, 6)
            .or_else(|| state.compute_constant(2, 0))
    } else {
        None
    };

    let scene = SCENE_HANDLES.snapshot(reflection_kind);
    match evaluate_hooks(tag, Some(shader_hash), &scene) {
        HookAction::Keep => DispatchHookOutcome::Keep,
        HookAction::Suppress => DispatchHookOutcome::Suppress,
        HookAction::SwapPipelineVariant(variant_id) => {
            if let Some(alt) = resolve_variant_pipeline(variant_id, host, shader_hash) {
                match variant_id {
                    VARIANT_WATER_TWIN => {
                        bump_counter(
                            &WINDOW_STATS.water_twin_swaps,
                            &CUMULATIVE_STATS.water_twin_swaps,
                        );
                    }
                    VARIANT_WATER_BUDGET => {
                        bump_counter(
                            &WINDOW_STATS.water_budget_swaps,
                            &CUMULATIVE_STATS.water_budget_swaps,
                        );
                    }
                    VARIANT_LIGHTS_LOCAL => {
                        bump_counter(
                            &WINDOW_STATS.lights_local_swaps,
                            &CUMULATIVE_STATS.lights_local_swaps,
                        );
                    }
                    VARIANT_LIGHTS_DIR_COUNTS | VARIANT_LIGHTS_DIR_WRITE => {
                        bump_counter(
                            &WINDOW_STATS.lights_dir_swaps,
                            &CUMULATIVE_STATS.lights_dir_swaps,
                        );
                    }
                    _ => {}
                }
                DispatchHookOutcome::SwapPipeline(alt)
            } else {
                // Fail-closed cleanly to stock `host`.
                DispatchHookOutcome::Keep
            }
        }
        HookAction::InjectAfter(_) | HookAction::ReplaceWith(_) => DispatchHookOutcome::Keep,
    }
}

// ---------------------------------------------------------------------------
// On-demand, zero-cache-churn async variant pipeline builders & OnceLock caches
// ---------------------------------------------------------------------------

const VARIANT_IDLE: u8 = 0;
const VARIANT_BUILDING: u8 = 1;
const VARIANT_READY: u8 = 2;
const VARIANT_FAILED: u8 = 3;

/// Background-compiled PSO slot so toggling `fg_rt_water` or `fg_rt_lights` live never stalls
/// the main render thread while DXIL translation + `CreateComputePipelineState` runs.
struct AsyncVariantSlot {
    state: AtomicU8,
    pso: OnceLock<HostPipeline>,
}

impl AsyncVariantSlot {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(VARIANT_IDLE),
            pso: OnceLock::new(),
        }
    }

    #[inline]
    fn get_ready(&self) -> Option<&HostPipeline> {
        (self.state.load(Ordering::Acquire) == VARIANT_READY)
            .then(|| self.pso.get())
            .flatten()
    }

    /// Spawns a one-shot background builder thread (`8 MiB` stack for shader translation)
    /// when `self` is idle; returns `None` (`Keep`) immediately with zero render-thread stall.
    /// `build` returns `Ok(Some(pso))` on success, `Ok(None)` when the build permanently failed,
    /// or `Err(())` to return to `VARIANT_IDLE` (retryable when a twin shader appears later).
    fn get_or_spawn(
        &'static self,
        thread_name: &'static str,
        build: impl FnOnce() -> Result<Option<HostPipeline>, ()> + Send + 'static,
    ) -> Option<&'static HostPipeline> {
        let state = self.state.load(Ordering::Acquire);
        if state == VARIANT_READY {
            return self.pso.get();
        }
        if state != VARIANT_IDLE {
            return None;
        }
        if self
            .state
            .compare_exchange(
                VARIANT_IDLE,
                VARIANT_BUILDING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return None;
        }
        let spawned = std::thread::Builder::new()
            .name(thread_name.to_owned())
            .stack_size(8 << 20)
            .spawn(move || match build() {
                Ok(Some(built)) => {
                    let _ = self.pso.set(built);
                    self.state.store(VARIANT_READY, Ordering::Release);
                }
                Ok(None) => {
                    self.state.store(VARIANT_FAILED, Ordering::Release);
                }
                Err(()) => {
                    self.state.store(VARIANT_IDLE, Ordering::Release);
                }
            });
        if spawned.is_err() {
            self.state.store(VARIANT_FAILED, Ordering::Release);
        }
        None
    }
}

static WATER_TWIN_SLOT: AsyncVariantSlot = AsyncVariantSlot::new();
static WATER_TWIN_DISK_PROBED: AtomicBool = AtomicBool::new(false);
static WATER_TWIN_MISSING_LOGGED: AtomicBool = AtomicBool::new(false);

static WATER_BUDGET_SLOT: AsyncVariantSlot = AsyncVariantSlot::new();
static LIGHTS_LOCAL_SLOT: AsyncVariantSlot = AsyncVariantSlot::new();
static LIGHTS_DIR_COUNTS_SLOT: AsyncVariantSlot = AsyncVariantSlot::new();
static LIGHTS_DIR_WRITE_SLOT: AsyncVariantSlot = AsyncVariantSlot::new();

fn resolve_variant_pipeline(
    variant_id: u32,
    stock_host: &HostPipeline,
    shader_hash: &str,
) -> Option<&'static HostPipeline> {
    match variant_id {
        VARIANT_WATER_TWIN => resolve_water_twin_pso(),
        VARIANT_WATER_BUDGET => spawn_gfx10_patched_compute(
            &WATER_BUDGET_SLOT,
            "pegasus-rt-water-budget",
            stock_host,
            HASH_REFLECTION_RAY_BUDGET,
            WATER_BUDGET_CODE_LEN,
            WATER_BUDGET_CODE_FNV,
            &WATER_BUDGET_EDITS,
            "[compute 03e3e26783a5799b (fg:rt-water-budget)]",
        ),
        VARIANT_LIGHTS_LOCAL => spawn_gfx10_patched_compute(
            &LIGHTS_LOCAL_SLOT,
            "pegasus-rt-lights-local",
            stock_host,
            HASH_LOCAL_SHADOW_TILE_CLASSIFY,
            LIGHTS_LOCAL_CODE_LEN,
            LIGHTS_LOCAL_CODE_FNV,
            &LIGHTS_LOCAL_EDITS,
            "[compute 2620618869072a85 (fg:rt-lights-local)]",
        ),
        VARIANT_LIGHTS_DIR_COUNTS => spawn_full_rt_replace_compute(
            &LIGHTS_DIR_COUNTS_SLOT,
            "pegasus-rt-dir-counts",
            stock_host,
            shader_hash,
            "[compute 67353810417f6c19 (fg:rt-lights-dir-counts)]",
        ),
        VARIANT_LIGHTS_DIR_WRITE => spawn_full_rt_replace_compute(
            &LIGHTS_DIR_WRITE_SLOT,
            "pegasus-rt-dir-write",
            stock_host,
            shader_hash,
            "[compute 4e9b58cc637d9272 (fg:rt-lights-dir-write)]",
        ),
        _ => None,
    }
}

fn resolve_water_twin_pso() -> Option<&'static HostPipeline> {
    if let Some(ready) = WATER_TWIN_SLOT.get_ready() {
        return Some(ready);
    }
    if WATER_TWIN_SLOT.state.load(Ordering::Acquire) != VARIANT_IDLE {
        return None;
    }
    // Fast-path before spawning: if disk was already probed once and the twin is still not in
    // the in-memory container cache, avoid spawning a thread every dispatch.
    if WATER_TWIN_DISK_PROBED.load(Ordering::Acquire)
        && lookup_console_container(HASH_WATER_PREPASS_PURE_RT, false).is_none()
    {
        return None;
    }
    WATER_TWIN_SLOT.get_or_spawn("pegasus-rt-water-twin", || {
        let search_disk = !WATER_TWIN_DISK_PROBED.swap(true, Ordering::AcqRel);
        let Some(raw_container) = lookup_console_container(HASH_WATER_PREPASS_PURE_RT, search_disk)
        else {
            if !WATER_TWIN_MISSING_LOGGED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    src = HASH_WATER_PREPASS_SSR,
                    twin = HASH_WATER_PREPASS_PURE_RT,
                    "framegraph rt-water: pure-RT twin 049459e0c78e0d50 not yet available; failing closed to stock SSR water pass"
                );
            }
            return Err(());
        };

        crate::descriptor::host::probe_view_limit();
        let parsed = match Container::parse(&raw_container) {
            Ok(c) => c,
            Err(err) => {
                tracing::warn!(reason = %err, "framegraph rt-water: twin container parse failed");
                return Ok(None);
            }
        };
        let progs = match parsed.part(FourCC::DXIL) {
            Some(sec) => match pegasus_shader::native_programs(sec.data) {
                Ok(p) => p,
                Err(err) => {
                    tracing::warn!(reason = %err, "framegraph rt-water: twin native_programs failed");
                    return Ok(None);
                }
            },
            None => Vec::new(),
        };
        // Pure in-memory translation (never writes to `shader_cache` on disk).
        let host_shader = match pegasus_shader::emit::translate_baseline(&raw_container) {
            Ok(sh) => sh,
            Err(err) => {
                tracing::warn!(reason = %err, "framegraph rt-water: twin translate_baseline failed");
                return Ok(None);
            }
        };
        let translated = assemble_translated(host_shader, progs);
        let synth = crate::pipeline::synthetic_compute_shader(HASH_WATER_PREPASS_PURE_RT, translated);
        let Some(built) = HostPipeline::build_ephemeral_compute(
            synth,
            "[compute 049459e0c78e0d50 (fg:rt-water-twin)]",
        ) else {
            return Ok(None);
        };
        tracing::info!(
            src = HASH_WATER_PREPASS_SSR,
            twin = HASH_WATER_PREPASS_PURE_RT,
            "framegraph rt-water: compiled in-memory pure-RT water pre-pass twin PSO"
        );
        Ok(Some(built))
    })
}

/// Pure GFX10 byte patcher verifying exact `(byte_len, fnv1a_64)` before writing
/// little-endian 32-bit instruction/literal words at dword-aligned offsets.
pub(crate) fn apply_gfx10_patches(
    code: &mut [u8],
    expected_len: usize,
    expected_fnv: u64,
    edits: &[(usize, u32)],
) -> Result<(), String> {
    if code.len() != expected_len {
        return Err(format!(
            "GFX10 length mismatch: got {}, expected {expected_len}",
            code.len()
        ));
    }
    let actual_fnv = pegasus_shader::emit::code_key(code);
    if actual_fnv != expected_fnv {
        return Err(format!(
            "GFX10 FNV-1a mismatch: got {actual_fnv:#018x}, expected {expected_fnv:#018x}"
        ));
    }
    for &(offset, word) in edits {
        let Some(slot) = code.get_mut(offset..offset + 4) else {
            return Err(format!(
                "GFX10 patch offset {offset:#x} out of bounds for length {}",
                code.len()
            ));
        };
        slot.copy_from_slice(&word.to_le_bytes());
    }
    Ok(())
}

/// Translates a compute console DXBC container in memory with verified GFX10
/// binary patches applied to a cloned `NativeProgram`, keeping the original
/// `Container` digest intact so per-hash lowering rules (`idle_lds_reads`,
/// `stripped_gone`, etc.) still apply identically — with ZERO edits to
/// `pegasus-shader` and ZERO writes to `shader_cache`.
fn translate_patched_compute_container(
    raw_container: &[u8],
    expected_len: usize,
    expected_fnv: u64,
    edits: &[(usize, u32)],
) -> Result<Translated, String> {
    crate::descriptor::host::probe_view_limit();
    let dxbc = Container::parse(raw_container).map_err(|e| e.to_string())?;
    let dxil = dxbc
        .part(FourCC::DXIL)
        .ok_or_else(|| "missing DXIL part".to_owned())?;
    let mut progs = pegasus_shader::native_programs(dxil.data).map_err(|e| e.to_string())?;
    let cs_idx = progs
        .iter()
        .position(|p| p.stage == HwStage::Cs)
        .ok_or_else(|| "no compute stage in container".to_owned())?;

    apply_gfx10_patches(&mut progs[cs_idx].code, expected_len, expected_fnv, edits)?;

    let native = &progs[cs_idx];
    let ir_prog = pegasus_shader::spill::build(native).map_err(|e| e.to_string())?;
    let host_shader = pegasus_shader::emit::with_baseline_bindings(|| {
        pegasus_shader::structure::without_live_quads(|| {
            let st = pegasus_shader::structure::structure(&ir_prog).map_err(|e| e.to_string())?;
            let tracked =
                pegasus_shader::resource::track(&ir_prog, &native.layout, native.stage, Some(&st))
                    .map_err(|e| e.to_string())?;
            let raised_io =
                pegasus_shader::io::raise(&ir_prog, native).map_err(|e| e.to_string())?;
            pegasus_shader::emit::emit(&dxbc, native, &ir_prog, &st, &raised_io, &tracked)
                .map_err(|e| e.to_string())
        })
    })?;
    Ok(assemble_translated(host_shader, progs))
}

#[allow(clippy::too_many_arguments)]
fn spawn_gfx10_patched_compute(
    slot: &'static AsyncVariantSlot,
    thread_name: &'static str,
    stock_host: &HostPipeline,
    canonical_hash: &'static str,
    expected_len: usize,
    expected_fnv: u64,
    edits: &'static [(usize, u32)],
    label: &'static str,
) -> Option<&'static HostPipeline> {
    if let Some(ready) = slot.get_ready() {
        return Some(ready);
    }
    if slot.state.load(Ordering::Acquire) != VARIANT_IDLE {
        return None;
    }
    let stage = stock_host.stages.first()?;
    let raw_container = stage.shader.console_code();
    if raw_container.is_empty() {
        tracing::warn!(
            hash = canonical_hash,
            "framegraph sec45: stock compute shader has no raw console container; failing closed"
        );
        slot.state.store(VARIANT_FAILED, Ordering::Release);
        return None;
    }
    let raw_owned = raw_container.to_vec();
    slot.get_or_spawn(thread_name, move || {
        let translated = match translate_patched_compute_container(
            &raw_owned,
            expected_len,
            expected_fnv,
            edits,
        ) {
            Ok(tr) => tr,
            Err(reason) => {
                tracing::warn!(
                    hash = canonical_hash,
                    reason = %reason,
                    "framegraph sec45: GFX10 variant translation failed; failing closed to stock"
                );
                return Ok(None);
            }
        };
        let synth = crate::pipeline::synthetic_compute_shader(canonical_hash, translated);
        let Some(built) = HostPipeline::build_ephemeral_compute(synth, label) else {
            return Ok(None);
        };
        tracing::info!(
            hash = canonical_hash,
            label,
            "framegraph sec45: compiled in-memory GFX10-patched compute variant PSO"
        );
        Ok(Some(built))
    })
}

fn spawn_full_rt_replace_compute(
    slot: &'static AsyncVariantSlot,
    thread_name: &'static str,
    stock_host: &HostPipeline,
    shader_hash: &str,
    label: &'static str,
) -> Option<&'static HostPipeline> {
    if let Some(ready) = slot.get_ready() {
        return Some(ready);
    }
    if slot.state.load(Ordering::Acquire) != VARIANT_IDLE {
        return None;
    }
    let stage = stock_host.stages.first()?;
    let base_tr = stage.translated();
    let mut alt_host = base_tr.host.clone();
    let used = base_tr.used.clone();
    let writes = base_tr.writes;
    let writes_by_address = base_tr.writes_by_address;
    let writes_images = base_tr.writes_images;
    let group_size = base_tr.group_size;
    let owned_hash = shader_hash.to_owned();
    slot.get_or_spawn(thread_name, move || {
        let Some(_path) =
            crate::shader_replace::apply_full_rt_variant(&owned_hash, "compute", &mut alt_host)
        else {
            return Ok(None);
        };
        let alt_tr = Translated {
            host: alt_host,
            used,
            writes,
            writes_by_address,
            writes_images,
            group_size,
            from_override: true,
            override_variant: "full-rt",
        };
        let synth = crate::pipeline::synthetic_compute_shader(&owned_hash, alt_tr);
        let Some(built) = HostPipeline::build_ephemeral_compute(synth, label) else {
            return Ok(None);
        };
        tracing::info!(
            hash = owned_hash,
            label,
            "framegraph sec45: compiled in-memory dual-heap full-rt replacement PSO"
        );
        Ok(Some(built))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pegasus_framegraph::hooks::{clear_hooks, has_hooks};
    use std::sync::Mutex as StdMutex;

    static TEST_SERIAL: StdMutex<()> = StdMutex::new(());

    struct HookResetGuard;
    impl Drop for HookResetGuard {
        fn drop(&mut self) {
            apply_water_toggle(false);
            apply_lights_toggle(false);
            clear_hooks();
            SCENE_HANDLES.reset();
        }
    }

    #[test]
    fn live_toggles_keep_zero_hooks_when_both_off_and_dispatch_expected_variants() {
        let _lock = TEST_SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        let _cleanup = HookResetGuard;

        apply_water_toggle(false);
        apply_lights_toggle(false);
        assert!(!rt_water_active());
        assert!(!rt_lights_active());
        assert!(
            !has_hooks(),
            "zero hooks must be registered when both RT plug-ins are off"
        );

        // Enable Plug-In A (Pure RT Water Reflections) live.
        apply_water_toggle(true);
        assert!(rt_water_active());
        assert!(!rt_lights_active());
        assert!(has_hooks());

        // Water SSR pre-pass swaps to pure RT twin.
        let water_scene = FgSceneHandles {
            reflection_kind: Some(REFLECTION_KIND_WATER),
            ..Default::default()
        };
        assert_eq!(
            evaluate_hooks(
                FgPassTag::WaterReflections,
                Some(HASH_WATER_PREPASS_SSR),
                &water_scene
            ),
            HookAction::SwapPipelineVariant(VARIANT_WATER_TWIN)
        );

        // Ray budgeting ONLY swaps for Water (ud[6] == 2); Opaque (0), Alpha (1), None stay Keep.
        assert_eq!(
            evaluate_hooks(
                FgPassTag::WaterReflections,
                Some(HASH_REFLECTION_RAY_BUDGET),
                &water_scene
            ),
            HookAction::SwapPipelineVariant(VARIANT_WATER_BUDGET)
        );
        for non_water in [None, Some(0), Some(1), Some(3)] {
            let s = FgSceneHandles {
                reflection_kind: non_water,
                ..Default::default()
            };
            assert_eq!(
                evaluate_hooks(
                    FgPassTag::WaterReflections,
                    Some(HASH_REFLECTION_RAY_BUDGET),
                    &s
                ),
                HookAction::Keep,
                "reflection kind {non_water:?} must stay untouched"
            );
        }

        // ShadowTileRt stays untouched while Plug-In B is OFF.
        assert_eq!(
            evaluate_hooks(
                FgPassTag::ShadowTileRt,
                Some(HASH_LOCAL_SHADOW_TILE_CLASSIFY),
                &FgSceneHandles::default()
            ),
            HookAction::Keep
        );

        // Enable Plug-In B (Full-Rate RT Lights & Shadows) live.
        apply_lights_toggle(true);
        assert!(rt_lights_active());
        assert_eq!(
            evaluate_hooks(
                FgPassTag::ShadowTileRt,
                Some(HASH_LOCAL_SHADOW_TILE_CLASSIFY),
                &FgSceneHandles::default()
            ),
            HookAction::SwapPipelineVariant(VARIANT_LIGHTS_LOCAL)
        );
        assert_eq!(
            evaluate_hooks(
                FgPassTag::ShadowTileRt,
                Some(HASH_DIR_SHADOW_LIST_COUNTS),
                &FgSceneHandles::default()
            ),
            HookAction::SwapPipelineVariant(VARIANT_LIGHTS_DIR_COUNTS)
        );
        assert_eq!(
            evaluate_hooks(
                FgPassTag::ShadowTileRt,
                Some(HASH_DIR_SHADOW_WRITE_RESULTS),
                &FgSceneHandles::default()
            ),
            HookAction::SwapPipelineVariant(VARIANT_LIGHTS_DIR_WRITE)
        );

        // Toggle both back OFF live -> has_hooks() returns to false (0 ns fast path).
        apply_water_toggle(false);
        assert!(!rt_water_active());
        assert!(has_hooks());
        apply_lights_toggle(false);
        assert!(!rt_lights_active());
        assert!(!has_hooks());
    }

    #[test]
    fn gfx10_patcher_verifies_fingerprint_and_mutates_exact_dwords() {
        // Synthetic buffer verifying exact length/FNV checks and little-endian patching.
        let mut buf = vec![0xAAu8; WATER_BUDGET_CODE_LEN];
        let fnv = pegasus_shader::emit::code_key(&buf);

        // Wrong length fails closed without mutating bytes.
        assert!(
            apply_gfx10_patches(
                &mut buf,
                WATER_BUDGET_CODE_LEN - 4,
                fnv,
                &WATER_BUDGET_EDITS
            )
            .is_err()
        );
        assert_eq!(&buf[0x06c8..0x06cc], &[0xAA; 4]);

        // Wrong FNV fails closed without mutating bytes.
        assert!(
            apply_gfx10_patches(
                &mut buf,
                WATER_BUDGET_CODE_LEN,
                fnv ^ 1,
                &WATER_BUDGET_EDITS
            )
            .is_err()
        );
        assert_eq!(&buf[0x06c8..0x06cc], &[0xAA; 4]);

        // Matching (len, fnv) patches both `03e3e267` water budget offsets cleanly.
        apply_gfx10_patches(&mut buf, WATER_BUDGET_CODE_LEN, fnv, &WATER_BUDGET_EDITS)
            .expect("matching water budget buffer patches");
        assert_eq!(&buf[0x06c8..0x06cc], &0x7E18_0283u32.to_le_bytes());
        assert_eq!(&buf[0x07a0..0x07a4], &GFX10_S_NOP.to_le_bytes());
        assert_eq!(&buf[0x06cc..0x06d0], &[0xAA; 4]);

        // Matching (len, fnv) patches `26206188` local light threshold (`0.75f -> 0.0f`).
        let mut local_buf = vec![0x55u8; LIGHTS_LOCAL_CODE_LEN];
        local_buf[0x2718..0x271c].copy_from_slice(&0x3f40_068eu32.to_le_bytes());
        let local_fnv = pegasus_shader::emit::code_key(&local_buf);
        apply_gfx10_patches(
            &mut local_buf,
            LIGHTS_LOCAL_CODE_LEN,
            local_fnv,
            &LIGHTS_LOCAL_EDITS,
        )
        .expect("matching local shadow buffer patches");
        assert_eq!(&local_buf[0x2718..0x271c], &0x0000_0000u32.to_le_bytes());

        // Verify exact constants match `code_full_rt.rs` fingerprints.
        assert_eq!(WATER_BUDGET_CODE_LEN, 3456);
        assert_eq!(WATER_BUDGET_CODE_FNV, 0xeb2a_d04b_8505_73f6);
        assert_eq!(LIGHTS_LOCAL_CODE_LEN, 12544);
        assert_eq!(LIGHTS_LOCAL_CODE_FNV, 0xb65c_23c4_01d0_60aa);
    }

    #[test]
    fn touches_shader_covers_all_five_intercepted_hashes() {
        for h in [
            HASH_WATER_PREPASS_SSR,
            HASH_REFLECTION_RAY_BUDGET,
            HASH_LOCAL_SHADOW_TILE_CLASSIFY,
            HASH_DIR_SHADOW_LIST_COUNTS,
            HASH_DIR_SHADOW_WRITE_RESULTS,
        ] {
            assert!(touches_shader(h), "expected touches_shader({h}) == true");
        }
        assert!(!touches_shader("6d7fe7745ab9c6d8"));
        assert!(!touches_shader("0000000000000000"));
    }

    #[test]
    fn scene_handle_capture_records_tlas_and_telemetry_snapshot() {
        let _lock = TEST_SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        let _cleanup = HookResetGuard;

        SCENE_HANDLES.reset();
        note_tlas(0xDEAD_BEEF_1000);
        let snap = telemetry_snapshot();
        assert_eq!(snap.tlas_gpu_va, 0xDEAD_BEEF_1000);
        assert!(snap.scene_handles_captured >= 1);
    }

    #[test]
    fn async_variant_slot_never_blocks_and_handles_retry_and_failure() {
        static RETRY_SLOT: AsyncVariantSlot = AsyncVariantSlot::new();
        static FAIL_SLOT: AsyncVariantSlot = AsyncVariantSlot::new();
        let (tx, rx) = std::sync::mpsc::sync_channel::<()>(1);
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<()>(1);

        // First call spawns background builder and returns `None` immediately (0 ms stall).
        assert!(
            RETRY_SLOT
                .get_or_spawn("test-rt-retry", move || {
                    let _ = rx.recv_timeout(std::time::Duration::from_secs(2));
                    let _ = done_tx.send(());
                    Err(())
                })
                .is_none()
        );
        assert_eq!(RETRY_SLOT.state.load(Ordering::Acquire), VARIANT_BUILDING);
        // Second call while building is a lock-free `None` without respawning.
        assert!(
            RETRY_SLOT
                .get_or_spawn("test-rt-retry-2", || panic!(
                    "must not respawn while building"
                ))
                .is_none()
        );
        let _ = tx.send(());
        done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("builder finished");
        for _ in 0..100 {
            if RETRY_SLOT.state.load(Ordering::Acquire) == VARIANT_IDLE {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(RETRY_SLOT.state.load(Ordering::Acquire), VARIANT_IDLE);

        // Permanent failure transitions cleanly to `VARIANT_FAILED` and never respawns.
        let (f_tx, f_rx) = std::sync::mpsc::sync_channel::<()>(1);
        assert!(
            FAIL_SLOT
                .get_or_spawn("test-rt-fail", move || {
                    let _ = f_tx.send(());
                    Ok(None)
                })
                .is_none()
        );
        f_rx.recv_timeout(std::time::Duration::from_secs(2))
            .expect("fail builder finished");
        for _ in 0..100 {
            if FAIL_SLOT.state.load(Ordering::Acquire) == VARIANT_FAILED {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(FAIL_SLOT.state.load(Ordering::Acquire), VARIANT_FAILED);
        assert!(
            FAIL_SLOT
                .get_or_spawn("test-rt-fail-2", || panic!(
                    "must not respawn after failure"
                ))
                .is_none()
        );
    }
}
