//! Project Solarius: RT Overdrive multi-bounce diffuse GI orchestrator.
//!
//! Coordinates the opt-in activation gate, single-`HostHeap` (`CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`)
//! D3D12 root signature and compute PSOs (`1M` / `2M`), lazy GPU buffer pool with resize and
//! disable-free retirement, same-frame capture of `#4656` (`IC_SHADE_HASH`) lights/sky and
//! `#4781`/`#4666` hit records & TLASes, and the 4-pass compute pipeline injected post-`bind()` /
//! pre-`Dispatch()` on all 6 `CS_ScreenProbes_TemporalResolve*` variants (`#5046`).

use core::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT,
    DXGI_FORMAT_R16G16B16A16_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32B32A32_TYPELESS, DXGI_SAMPLE_DESC,
};

use super::solarius_abi::{
    HIT_RECORD_SECONDARY_TABLE_OFF, IC_LIGHT_COLORS_OFF, IC_LIGHT_RECORDS_OFF, IC_SKY_CUBE0_OFF,
    IC_SKY_CUBE1_OFF, IC_SUN_BUF_T1_OFF, IC_SUN_SCALE_T0_OFF, IC_T12_OFF, INVALID_HEAP_SLOT,
    LIGHTGRID_CELL_COUNT, LIGHTGRID_CELL_SIZE_M, LIGHTGRID_DIM_X, LIGHTGRID_DIM_Y, LIGHTGRID_DIM_Z,
    LIGHTGRID_MAX_PER_CELL, SHARC_BASE_CELL_SIZE_M, SHARC_CAPACITY, SHARC_EMA_MAX_FRAMES,
    SHARC_EVICT_FRAMES, SolariusDebugView, SolariusFrameUniforms, SolariusHookKind, SolariusMode,
    SolariusReservoir, SolariusSharcSlot, TEMPORAL_CB_MAIN_DIMS_OFF, TEMPORAL_DEPTH_T0_OFF,
    TEMPORAL_PREV_VP_ROW0_OFF, TEMPORAL_WIDE_CB_MAIN_T1_OFF, TRACE_RAYS_HASH,
    UNIFORM_FLAG_HAS_FAR_TLAS, UNIFORM_FLAG_HAS_HIT_SECONDARY, UNIFORM_FLAG_HAS_PREV_RESERVOIRS,
    UNIFORM_FLAG_HAS_SKY_CUBE0, UNIFORM_FLAG_HAS_SKY_CUBE1, UNIFORM_FLAG_HAS_SUN_BUF,
    UNIFORM_FLAG_HAS_SUN_SCALE, UNIFORM_FLAG_HAS_T12, UNIFORM_FLAG_OUT_GI_PACK_9E5,
    UNIFORM_FLAG_TEMPORAL_WIDE_CB, classify_hook_hash, hit_records_table0_off, pack_lightgrid_dims,
    pack_sharc_ema_evict, temporal_resolve_cb_offsets, temporal_resolve_in_gi_offset,
};
use crate::barriers::{
    ACCESS_UNORDERED_ACCESS, BufferBarrier, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, around_for,
    record_buffers_raw, record_textures_v7, uav_texture_barrier,
};
use crate::descriptor::host::HostHeap;
use crate::draw::State as DrawState;
use crate::host::{Host, HostList};
use crate::hostmem::HostPool;
use crate::pipeline::host::HostPipeline;
use crate::resource::HostTexture;

/// Precompiled Pass 1 (`solarius_lightgrid.hlsl`) SM 6.6 DXIL for the 1M view heap.
pub const SOLARIUS_LIGHTGRID_1M_DXIL: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/solarius/solarius_lightgrid_1m.dxil"
));

/// Precompiled Pass 1 (`solarius_lightgrid.hlsl`) SM 6.6 DXIL for the 2M view heap.
pub const SOLARIUS_LIGHTGRID_2M_DXIL: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/solarius/solarius_lightgrid_2m.dxil"
));

/// Precompiled Pass 2 (`solarius_trace_gi.hlsl`) SM 6.6 DXIL for the 1M view heap.
pub const SOLARIUS_TRACE_GI_1M_DXIL: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/solarius/solarius_trace_gi_1m.dxil"
));

/// Precompiled Pass 2 (`solarius_trace_gi.hlsl`) SM 6.6 DXIL for the 2M view heap.
pub const SOLARIUS_TRACE_GI_2M_DXIL: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/solarius/solarius_trace_gi_2m.dxil"
));

/// Precompiled Pass 3 (`solarius_sharc_resolve.hlsl`) SM 6.6 DXIL for the 1M view heap.
pub const SOLARIUS_SHARC_RESOLVE_1M_DXIL: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/solarius/solarius_sharc_resolve_1m.dxil"
));

/// Precompiled Pass 3 (`solarius_sharc_resolve.hlsl`) SM 6.6 DXIL for the 2M view heap.
pub const SOLARIUS_SHARC_RESOLVE_2M_DXIL: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/solarius/solarius_sharc_resolve_2m.dxil"
));

/// Precompiled Pass 4 (`solarius_restir_spatial.hlsl`) SM 6.6 DXIL for the 1M view heap.
pub const SOLARIUS_RESTIR_SPATIAL_1M_DXIL: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/solarius/solarius_restir_spatial_1m.dxil"
));

/// Precompiled Pass 4 (`solarius_restir_spatial.hlsl`) SM 6.6 DXIL for the 2M view heap.
pub const SOLARIUS_RESTIR_SPATIAL_2M_DXIL: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/solarius/solarius_restir_spatial_2m.dxil"
));

/// Packed byte size of one LightGrid cell: 1 count dword + 12 uint16-pair dwords (24 lights).
pub const LIGHTGRID_CELL_BYTES: u64 = 13 * 4;
/// Byte size of the global top-16 long-range fallback tail appended after cell 131,071.
pub const LIGHTGRID_FALLBACK_BYTES: u64 = 16 * 4;

const SUBRESOURCE_ZERO: [u32; 6] = [0; 6];
const DYNAMIC_UAV_SLOT_COUNT: u32 = 6;
const RING_SLOTS: u32 = 32;
const UNIFORM_SLOT_BYTES: u64 = size_of::<SolariusFrameUniforms>() as u64;
const TABLE_WORDS_MAX_PER_TABLE: usize = 1024;
const TABLE_WORDS_MAX_TOTAL: usize = 2048;
const TABLE_WORDS_SLOT_BYTES: u64 = (TABLE_WORDS_MAX_TOTAL * size_of::<u32>()) as u64;
const MAX_CAPTURE_STALE_FRAMES: u64 = 2;
const TELEMETRY_INTERVAL: u64 = 300;
const SYNC_COMPUTE: u32 = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
const SYNC_RT: u32 = D3D12_BARRIER_SYNC_RAYTRACING.0 as u32;
const LAYOUT_SHADER_RESOURCE: u32 = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32;

/// Returns the `(x, y, z)` thread-group dispatch dimensions for Pass 1 (`[numthreads(4, 4, 4)]`).
#[inline]
pub const fn lightgrid_dispatch_dims() -> (u32, u32, u32) {
    (
        LIGHTGRID_DIM_X.div_ceil(4),
        LIGHTGRID_DIM_Y.div_ceil(4),
        LIGHTGRID_DIM_Z.div_ceil(4),
    )
}

/// Returns the `(x, y, z)` thread-group dispatch dimensions for Pass 2 (`[numthreads(8, 8, 1)]`).
#[inline]
pub const fn trace_gi_dispatch_dims(width: u32, height: u32) -> (u32, u32, u32) {
    (width.div_ceil(8), height.div_ceil(8), 1)
}

/// Returns the `(x, y, z)` thread-group dispatch dimensions for Pass 3 (`[numthreads(64, 1, 1)]`).
#[inline]
pub const fn sharc_resolve_dispatch_dims(capacity: u32) -> (u32, u32, u32) {
    (capacity.div_ceil(64), 1, 1)
}

/// Returns the `(x, y, z)` thread-group dispatch dimensions for Pass 4 (`[numthreads(8, 8, 1)]`).
#[inline]
pub const fn restir_spatial_dispatch_dims(width: u32, height: u32) -> (u32, u32, u32) {
    (width.div_ceil(8), height.div_ceil(8), 1)
}

/// Returns the exact byte size of the LightGrid UAV buffer (`131,072 * 52 + 64 = 6,815,808`).
#[inline]
pub const fn lightgrid_buffer_bytes() -> u64 {
    LIGHTGRID_CELL_COUNT as u64 * LIGHTGRID_CELL_BYTES + LIGHTGRID_FALLBACK_BYTES
}

/// Returns the exact byte size of one SHaRC hash buffer (`capacity * 32` bytes).
#[inline]
pub const fn sharc_buffer_bytes(capacity: u32) -> u64 {
    capacity as u64 * size_of::<SolariusSharcSlot>() as u64
}

/// Returns the exact byte size of the Pass 2/Pass 4 ReSTIR GI reservoir buffer (`w * h * 48` bytes).
#[inline]
pub const fn reservoir_buffer_bytes(width: u32, height: u32) -> u64 {
    width as u64 * height as u64 * size_of::<SolariusReservoir>() as u64
}

/// Selects the matching `1M` or `2M` precompiled LightGrid DXIL blob for `view_heap_limit`.
#[inline]
pub const fn select_lightgrid_dxil(view_heap_limit: u32) -> &'static [u8] {
    if view_heap_limit > 1_000_000 {
        SOLARIUS_LIGHTGRID_2M_DXIL
    } else {
        SOLARIUS_LIGHTGRID_1M_DXIL
    }
}

/// Selects the matching `1M` or `2M` precompiled Pass 2 path-tracer DXIL blob for `view_heap_limit`.
#[inline]
pub const fn select_trace_gi_dxil(view_heap_limit: u32) -> &'static [u8] {
    if view_heap_limit > 1_000_000 {
        SOLARIUS_TRACE_GI_2M_DXIL
    } else {
        SOLARIUS_TRACE_GI_1M_DXIL
    }
}

/// Selects the matching `1M` or `2M` precompiled Pass 3 SHaRC resolve DXIL blob for `view_heap_limit`.
#[inline]
pub const fn select_sharc_resolve_dxil(view_heap_limit: u32) -> &'static [u8] {
    if view_heap_limit > 1_000_000 {
        SOLARIUS_SHARC_RESOLVE_2M_DXIL
    } else {
        SOLARIUS_SHARC_RESOLVE_1M_DXIL
    }
}

/// Selects the matching `1M` or `2M` precompiled Pass 4 ReSTIR spatial DXIL blob for `view_heap_limit`.
#[inline]
pub const fn select_restir_spatial_dxil(view_heap_limit: u32) -> &'static [u8] {
    if view_heap_limit > 1_000_000 {
        SOLARIUS_RESTIR_SPATIAL_2M_DXIL
    } else {
        SOLARIUS_RESTIR_SPATIAL_1M_DXIL
    }
}

/// Maps a raw GI target `DXGI_FORMAT` discriminant to `(uav_format, pack_rgb9e5)` verified by
/// `supports_typed_store`, returning `None` cleanly when unsupported.
///
/// RAGE's retail pre-`TemporalResolve` diffuse GI target (`table1 + 0x1e0`) is created as
/// `DXGI_FORMAT_R32_UINT` (cast to `R9G9B9E5_SHAREDEXP` SRV by `#5046`), so `R32_UINT` and
/// `R32_TYPELESS` map to `(DXGI_FORMAT_R32_UINT, true)` with `RGB9E5` packing in Pass 4.
pub fn solarius_uav_format_for_gi(
    raw_dxgi_format: u32,
    supports_typed_store: impl Fn(DXGI_FORMAT) -> bool,
) -> Option<(DXGI_FORMAT, bool)> {
    let (mapped, pack_9e5) = match DXGI_FORMAT(raw_dxgi_format as i32) {
        DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_TYPELESS => (DXGI_FORMAT_R32_UINT, true),
        DXGI_FORMAT_R11G11B10_FLOAT => (DXGI_FORMAT_R11G11B10_FLOAT, false),
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => {
            (DXGI_FORMAT_R16G16B16A16_FLOAT, false)
        }
        DXGI_FORMAT_R32G32B32A32_FLOAT | DXGI_FORMAT_R32G32B32A32_TYPELESS => {
            (DXGI_FORMAT_R32G32B32A32_FLOAT, false)
        }
        _ => return None,
    };
    supports_typed_store(mapped).then_some((mapped, pack_9e5))
}

fn solve_3x3_f64(c0: [f64; 3], c1: [f64; 3], c2: [f64; 3], rhs: [f64; 3]) -> Option<[f32; 3]> {
    let det = c0[0] * (c1[1] * c2[2] - c1[2] * c2[1]) - c1[0] * (c0[1] * c2[2] - c0[2] * c2[1])
        + c2[0] * (c0[1] * c1[2] - c0[2] * c1[1]);
    if !det.is_finite() || det.abs() <= 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let dx = rhs[0] * (c1[1] * c2[2] - c1[2] * c2[1]) - c1[0] * (rhs[1] * c2[2] - rhs[2] * c2[1])
        + c2[0] * (rhs[1] * c1[2] - rhs[2] * c1[1]);
    let dy = c0[0] * (rhs[1] * c2[2] - rhs[2] * c2[1]) - rhs[0] * (c0[1] * c2[2] - c0[2] * c2[1])
        + c2[0] * (c0[1] * rhs[2] - c0[2] * rhs[1]);
    let dz = c0[0] * (c1[1] * rhs[2] - c1[2] * rhs[1]) - c1[0] * (c0[1] * rhs[2] - c0[2] * rhs[1])
        + rhs[0] * (c0[1] * c1[2] - c0[2] * c1[1]);
    let out = [
        (dx * inv_det) as f32,
        (dy * inv_det) as f32,
        (dz * inv_det) as f32,
    ];
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// Extracts camera translation delta `cam_world_cur - cam_world_prev` from the row-major
/// `prev_vp` matrix stored at `cb_prev_vp_buf + 0x1A0..0x1DF`.
///
/// Prefers the `(x, y, w)` projection rows used by `34fb51b8a0312e82.compute.hlsl` so
/// infinite-far reverse-Z matrices remain invertible, falling back to the upper-left
/// `(x, y, z)` block for orthographic/affine matrices.
pub fn extract_camera_delta_from_prev_vp(prev_vp_rows: [[f32; 4]; 4]) -> Option<[f32; 3]> {
    if !prev_vp_rows.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    let [r0, r1, r2, r3] = prev_vp_rows;
    let xyw = solve_3x3_f64(
        [f64::from(r0[0]), f64::from(r0[1]), f64::from(r0[3])],
        [f64::from(r1[0]), f64::from(r1[1]), f64::from(r1[3])],
        [f64::from(r2[0]), f64::from(r2[1]), f64::from(r2[3])],
        [f64::from(r3[0]), f64::from(r3[1]), f64::from(r3[3])],
    );
    if xyw.is_some() {
        return xyw;
    }
    solve_3x3_f64(
        [f64::from(r0[0]), f64::from(r0[1]), f64::from(r0[2])],
        [f64::from(r1[0]), f64::from(r1[1]), f64::from(r1[2])],
        [f64::from(r2[0]), f64::from(r2[1]), f64::from(r2[2])],
        [f64::from(r3[0]), f64::from(r3[1]), f64::from(r3[2])],
    )
}

/// Pure pool allocation, DRS resize, and disable-release state tracker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SolariusPoolTracker {
    dims: Option<(u32, u32)>,
    allocated: bool,
    generation: u64,
}

impl SolariusPoolTracker {
    /// Creates an empty, unallocated pool tracker.
    #[inline]
    pub const fn new() -> Self {
        Self {
            dims: None,
            allocated: false,
            generation: 0,
        }
    }

    /// Returns `true` when the reservoir pool is currently allocated.
    #[cfg(test)]
    #[inline]
    pub const fn is_allocated(&self) -> bool {
        self.allocated
    }

    /// Returns the allocated `(width, height)` dimensions, if any.
    #[cfg(test)]
    #[inline]
    pub const fn dims(&self) -> Option<(u32, u32)> {
        self.dims
    }

    /// Monotonic generation bumped on every allocation or resize.
    #[cfg(test)]
    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Ensures allocation for `(width, height)`, returning `true` when the caller
    /// must allocate or reallocate the backing reservoir buffer.
    pub fn ensure_for(&mut self, width: u32, height: u32) -> bool {
        if width == 0 || height == 0 {
            return false;
        }
        if self.allocated && self.dims == Some((width, height)) {
            return false;
        }
        self.allocated = true;
        self.dims = Some((width, height));
        self.generation = self.generation.wrapping_add(1);
        true
    }

    /// Releases pool tracking state on disable, returning `true` if previously allocated.
    pub fn release(&mut self) -> bool {
        if !self.allocated {
            return false;
        }
        self.allocated = false;
        self.dims = None;
        true
    }
}

fn env_max_bounces_override() -> Option<u32> {
    static OVERRIDE: OnceLock<Option<u32>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_SOLARIUS_MAX_BOUNCES").ok()?;
        let parsed = raw.trim().parse::<u32>().ok()?;
        (1..=4).contains(&parsed).then_some(parsed)
    })
}

fn env_debug_view_override() -> SolariusDebugView {
    static OVERRIDE: OnceLock<SolariusDebugView> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_SOLARIUS_DEBUG")
            .ok()
            .map_or(SolariusDebugView::None, |raw| {
                SolariusDebugView::parse(&raw)
            })
    })
}

static SOLARIUS_MODE: AtomicU8 = AtomicU8::new(SolariusMode::Off as u8);
static SOLARIUS_GPU_ALLOCATED: AtomicBool = AtomicBool::new(false);
static SOLARIUS_RING_CURSOR: AtomicU32 = AtomicU32::new(0);
static SOLARIUS_INJECTION_COUNT: AtomicU64 = AtomicU64::new(0);
static SOLARIUS_GPU: Mutex<SolariusGpuState> = Mutex::new(SolariusGpuState::new());

/// Sets the user-requested Solarius GI mode (`Off`, `High`, or `Overdrive`).
/// Transitioning to `Off` locks `SOLARIUS_GPU` so concurrent hooks cannot race past
/// retirement to allocate buffers or repopulate captures while `Off`.
pub fn set_mode(new_mode: SolariusMode) {
    SOLARIUS_MODE.store(new_mode.as_u8(), Ordering::Release);
    if new_mode == SolariusMode::Off {
        let mut guard = SOLARIUS_GPU.lock().unwrap_or_else(|e| e.into_inner());
        if mode() == SolariusMode::Off {
            guard.release_buffers_and_captures();
            SOLARIUS_GPU_ALLOCATED.store(false, Ordering::Release);
        }
    }
}

/// Returns the user-requested Solarius GI mode (default [`SolariusMode::Off`]).
#[inline]
pub fn mode() -> SolariusMode {
    SolariusMode::from_u8(SOLARIUS_MODE.load(Ordering::Relaxed))
}

/// Returns `true` when the user requested any non-`Off` Solarius GI mode.
#[inline]
pub fn is_requested() -> bool {
    mode() != SolariusMode::Off
}

/// Pure conflict policy gate resolving the effective Solarius GI mode from the
/// requested tier, live host RT device availability, and DXR Tier 1.1+ support.
#[inline]
pub const fn resolve_active(
    requested: SolariusMode,
    rt_live: bool,
    dxr_tier_1_1: bool,
) -> SolariusMode {
    if matches!(requested, SolariusMode::Off) || !rt_live || !dxr_tier_1_1 {
        SolariusMode::Off
    } else {
        requested
    }
}

fn active_label(requested: SolariusMode) -> String {
    match requested {
        SolariusMode::High => String::from("Active (High, 2-Bounce)"),
        SolariusMode::Overdrive => String::from("Active (Overdrive, 4-Bounce)"),
        SolariusMode::Off => String::new(),
    }
}

fn armed_label(requested: SolariusMode) -> String {
    match requested {
        SolariusMode::High => String::from("Armed (High, 2-Bounce)"),
        SolariusMode::Overdrive => String::from("Armed (Overdrive, 4-Bounce)"),
        SolariusMode::Off => String::new(),
    }
}

/// Pure status text helper for settings UI / telemetry given the full
/// `rt::device::status_probe()` state snapshot.
///
/// Mirrors `rt::device::set_up()`, which stores `TIER` and returns `None` on
/// DXR `< 1.1` GPUs so `rt_live` is `false` while `setup_attempted` is `true`.
pub fn status_text_for_probe(
    requested: SolariusMode,
    rt_live: bool,
    user_disabled: bool,
    setup_attempted: bool,
    dxr_tier_1_1: bool,
) -> Option<String> {
    if requested == SolariusMode::Off {
        return None;
    }
    if rt_live && dxr_tier_1_1 {
        return Some(active_label(requested));
    }
    if !dxr_tier_1_1 && (rt_live || (!user_disabled && setup_attempted)) {
        return Some(String::from("Requires DXR 1.1+"));
    }
    if user_disabled || setup_attempted {
        return Some(String::from("Requires Ray Tracing ON"));
    }
    Some(armed_label(requested))
}

/// Pure status text helper for settings UI / telemetry.
#[cfg(test)]
pub fn status_text_for(
    requested: SolariusMode,
    rt_live: bool,
    dxr_tier_1_1: bool,
) -> Option<String> {
    status_text_for_probe(requested, rt_live, !rt_live, true, dxr_tier_1_1)
}

/// Fast-path active check: returns `false` on a single `Relaxed` atomic load
/// whenever `solarius_gi == Off` (zero env reads, locks, allocations, or D3D calls).
#[inline]
pub fn is_active() -> bool {
    let raw = SOLARIUS_MODE.load(Ordering::Relaxed);
    if raw == SolariusMode::Off.as_u8() {
        return false;
    }
    let (rt_live, tier) = super::status_info();
    let dxr_tier_1_1 = tier >= D3D12_RAYTRACING_TIER_1_1.0 as u64;
    resolve_active(SolariusMode::from_u8(raw), rt_live, dxr_tier_1_1) != SolariusMode::Off
}

/// Human-readable status string for the `F1` Settings Menu (`""` when `Off`).
pub fn status_text() -> String {
    let requested = mode();
    if requested == SolariusMode::Off {
        return String::new();
    }
    let (rt_live, user_disabled, setup_attempted, tier) = super::device::status_probe();
    let dxr_tier_1_1 = tier >= D3D12_RAYTRACING_TIER_1_1.0 as u64;
    status_text_for_probe(
        requested,
        rt_live,
        user_disabled,
        setup_attempted,
        dxr_tier_1_1,
    )
    .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// D3D12 Pipeline, Pool, Capture, and RAII Slot Guard
// ---------------------------------------------------------------------------

struct DynamicSlotGuard {
    heap_id: usize,
    first: u32,
    count: u32,
}

impl Drop for DynamicSlotGuard {
    fn drop(&mut self) {
        crate::descriptor::release_dynamic(self.heap_id, self.first, self.count);
    }
}

struct MappedUploadRing {
    resource: ID3D12Resource,
    mapped: *mut u8,
    gpu_base: u64,
    slot_bytes: u64,
    slot_count: u32,
}

// SAFETY: D3D12 upload buffers are free-threaded COM objects; writes occur under `SOLARIUS_GPU`.
unsafe impl Send for MappedUploadRing {}
// SAFETY: as above.
unsafe impl Sync for MappedUploadRing {}

impl MappedUploadRing {
    fn create(
        device: &ID3D12Device,
        slot_bytes: u64,
        slot_count: u32,
        label: &str,
    ) -> Option<Self> {
        let total_bytes = slot_bytes.checked_mul(u64::from(slot_count))?.max(256);
        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Width: total_bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: valid upload heap properties and linear buffer desc.
        unsafe {
            device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )
                .ok()?;
        }
        let resource = res?;
        crate::host::name(&resource, || label.to_owned());
        let mut ptr: *mut core::ffi::c_void = core::ptr::null_mut();
        // SAFETY: mapping whole upload buffer persistently until `Drop`.
        unsafe { resource.Map(0, None, Some(&mut ptr)) }.ok()?;
        if ptr.is_null() {
            return None;
        }
        // SAFETY: live committed buffer.
        let gpu_base = unsafe { resource.GetGPUVirtualAddress() };
        Some(Self {
            resource,
            mapped: ptr.cast::<u8>(),
            gpu_base,
            slot_bytes,
            slot_count,
        })
    }

    #[inline]
    fn slot_offset(&self, ring_idx: u32) -> usize {
        ((ring_idx % self.slot_count) as usize) * (self.slot_bytes as usize)
    }

    #[inline]
    fn slot_gpu_va(&self, ring_idx: u32) -> u64 {
        self.gpu_base + u64::from(ring_idx % self.slot_count) * self.slot_bytes
    }

    #[inline]
    fn slot_ptr(&self, ring_idx: u32) -> *mut u8 {
        // SAFETY: `slot_offset(ring_idx) + slot_bytes <= total_bytes`.
        unsafe { self.mapped.add(self.slot_offset(ring_idx)) }
    }
}

impl Drop for MappedUploadRing {
    fn drop(&mut self) {
        // SAFETY: persistently mapped resource is unmapped before COM release.
        unsafe { self.resource.Unmap(0, None) };
    }
}

struct SolariusPipelines {
    root_sig: ID3D12RootSignature,
    lightgrid_pso: ID3D12PipelineState,
    trace_gi_pso: ID3D12PipelineState,
    sharc_resolve_pso: ID3D12PipelineState,
    restir_spatial_pso: ID3D12PipelineState,
    heap_limit: u32,
}

// SAFETY: D3D12 root signatures and PSOs are immutable free-threaded COM objects.
unsafe impl Send for SolariusPipelines {}
// SAFETY: as above.
unsafe impl Sync for SolariusPipelines {}

fn root_descriptor(
    parameter_type: D3D12_ROOT_PARAMETER_TYPE,
    shader_register: u32,
    register_space: u32,
) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: parameter_type,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: shader_register,
                RegisterSpace: register_space,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

fn static_sampler(
    shader_register: u32,
    address_mode: D3D12_TEXTURE_ADDRESS_MODE,
) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: address_mode,
        AddressV: address_mode,
        AddressW: address_mode,
        MipLODBias: 0.0,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        BorderColor: D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
        MinLOD: 0.0,
        MaxLOD: f32::MAX,
        ShaderRegister: shader_register,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

impl SolariusPipelines {
    fn create(host: &Host) -> Option<Self> {
        crate::descriptor::host::probe_view_limit();
        let heap_limit = pegasus_shader::emit::view_heap_limit();
        let seh_on = crate::pipeline::seh_guard::is_guard_enabled_for(host.is_nvidia());

        // 9 root descriptors (18 dwords) + 2 static samplers matching solarius_common.hlsli.
        let params = [
            root_descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 0, 0), // b0, space0: SolariusUniforms
            root_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 248, 1), // t248, space1: SolariusNearTlas
            root_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 249, 1), // t249, space1: SolariusFarTlas
            root_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 252, 1), // t252, space1: SolariusTableWords
            root_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 253, 1), // t253, space1: SolariusShifts
            root_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 255, 1), // t255, space1: SolariusViewInfo
            root_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 248, 1), // u248, space1: SolariusNearInstances
            root_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 249, 1), // u249, space1: SolariusFarInstances
            root_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 254, 1), // u254, space1: SolariusPositionPool
        ];
        let samplers = [
            static_sampler(0, D3D12_TEXTURE_ADDRESS_MODE_CLAMP), // s0: SolariusLinearClamp
            static_sampler(1, D3D12_TEXTURE_ADDRESS_MODE_WRAP),  // s1: SolariusLinearWrap
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: samplers.len() as u32,
            pStaticSamplers: samplers.as_ptr(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
        };
        let mut blob = None;
        let mut err = None;
        // SAFETY: `params` and `samplers` outlive `D3D12SerializeRootSignature`.
        if let Err(e) = unsafe {
            D3D12SerializeRootSignature(
                &desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut blob,
                Some(&mut err),
            )
        } {
            tracing::warn!(%e, "solarius: failed to serialize shared root signature");
            return None;
        }
        let blob = blob?;
        // SAFETY: valid serialized root signature blob.
        let rs_bytes = unsafe {
            core::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
        };
        let root_sig: ID3D12RootSignature =
            crate::pipeline::seh_guard::create_root_signature_guarded(
                "CreateRootSignature(solarius)",
                seh_on,
                // SAFETY: valid serialized bytes.
                || unsafe { host.device.CreateRootSignature(0, rs_bytes) },
            )
            .ok()?;

        let make_pso = |bytecode: &[u8], label: &str| -> Option<ID3D12PipelineState> {
            // SAFETY: `transmute_copy` borrows `root_sig` without dropping; root_sig lives below.
            let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: unsafe { core::mem::transmute_copy(&root_sig) },
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytecode.as_ptr().cast(),
                    BytecodeLength: bytecode.len(),
                },
                ..Default::default()
            };
            match crate::pipeline::seh_guard::create_pso_guarded(
                label,
                "compute-solarius",
                seh_on,
                // SAFETY: root signature and static DXIL slice outlive call.
                || unsafe {
                    host.device
                        .CreateComputePipelineState::<ID3D12PipelineState>(&pso_desc)
                },
            ) {
                Ok(pso) => Some(pso),
                Err(error) => {
                    tracing::warn!(pass = label, %error, "solarius: failed to create compute PSO");
                    None
                }
            }
        };

        let lightgrid_pso = make_pso(select_lightgrid_dxil(heap_limit), "solarius_lightgrid")?;
        let trace_gi_pso = make_pso(select_trace_gi_dxil(heap_limit), "solarius_trace_gi")?;
        let sharc_resolve_pso = make_pso(
            select_sharc_resolve_dxil(heap_limit),
            "solarius_sharc_resolve",
        )?;
        let restir_spatial_pso = make_pso(
            select_restir_spatial_dxil(heap_limit),
            "solarius_restir_spatial",
        )?;
        tracing::info!(
            heap_limit,
            "solarius: initialized single-HostHeap root signature and 4 compute PSOs"
        );
        Some(Self {
            root_sig,
            lightgrid_pso,
            trace_gi_pso,
            sharc_resolve_pso,
            restir_spatial_pso,
            heap_limit,
        })
    }
}

struct SolariusBuffers {
    lightgrid: ID3D12Resource,
    sharc_resolved: ID3D12Resource,
    sharc_staging: ID3D12Resource,
    uniform_ring: MappedUploadRing,
    table_words_ring: MappedUploadRing,
    reservoirs: [Option<ID3D12Resource>; 2],
    reservoir_parity: usize,
    reservoir_history_valid: bool,
    last_injected_frame: Option<u64>,
    reservoir_bytes: u64,
    tracker: SolariusPoolTracker,
}

// SAFETY: D3D12 committed buffers are free-threaded COM objects.
unsafe impl Send for SolariusBuffers {}
// SAFETY: as above.
unsafe impl Sync for SolariusBuffers {}

impl SolariusBuffers {
    fn create_static(host: &Host) -> Option<Self> {
        let lightgrid = host.uav_buffer(HostPool::RayTracing, lightgrid_buffer_bytes())?;
        crate::host::name(&lightgrid, || "solarius: lightgrid".to_owned());
        let sharc_bytes = sharc_buffer_bytes(SHARC_CAPACITY);
        let sharc_resolved = host.uav_buffer(HostPool::RayTracing, sharc_bytes)?;
        crate::host::name(&sharc_resolved, || "solarius: sharc_resolved".to_owned());
        let sharc_staging = host.uav_buffer(HostPool::RayTracing, sharc_bytes)?;
        crate::host::name(&sharc_staging, || "solarius: sharc_staging".to_owned());
        let uniform_ring = MappedUploadRing::create(
            &host.device,
            UNIFORM_SLOT_BYTES,
            RING_SLOTS,
            "solarius: uniforms upload ring",
        )?;
        let table_words_ring = MappedUploadRing::create(
            &host.device,
            TABLE_WORDS_SLOT_BYTES,
            RING_SLOTS,
            "solarius: table_words upload ring",
        )?;
        Some(Self {
            lightgrid,
            sharc_resolved,
            sharc_staging,
            uniform_ring,
            table_words_ring,
            reservoirs: [None, None],
            reservoir_parity: 0,
            reservoir_history_valid: false,
            last_injected_frame: None,
            reservoir_bytes: 0,
            tracker: SolariusPoolTracker::new(),
        })
    }

    fn ensure_reservoirs(&mut self, host: &Host, width: u32, height: u32) -> bool {
        if !self.tracker.ensure_for(width, height)
            && self.reservoirs[0].is_some()
            && self.reservoirs[1].is_some()
        {
            return true;
        }
        let bytes = reservoir_buffer_bytes(width, height);
        let Some(fresh_a) = host.uav_buffer(HostPool::RayTracing, bytes) else {
            self.tracker.release();
            return false;
        };
        let Some(fresh_b) = host.uav_buffer(HostPool::RayTracing, bytes) else {
            crate::host::retire(fresh_a);
            self.tracker.release();
            return false;
        };
        crate::host::name(&fresh_a, || {
            format!("solarius: reservoirs A {width}x{height}")
        });
        crate::host::name(&fresh_b, || {
            format!("solarius: reservoirs B {width}x{height}")
        });
        if let Some(old) = self.reservoirs[0].replace(fresh_a) {
            crate::host::retire(old);
        }
        if let Some(old) = self.reservoirs[1].replace(fresh_b) {
            crate::host::retire(old);
        }
        self.reservoir_parity = 0;
        self.reservoir_history_valid = false;
        self.last_injected_frame = None;
        self.reservoir_bytes = bytes;
        true
    }

    fn retire_all(self) {
        crate::host::retire(self.lightgrid);
        crate::host::retire(self.sharc_resolved);
        crate::host::retire(self.sharc_staging);
        crate::host::retire(self.uniform_ring);
        crate::host::retire(self.table_words_ring);
        for res in self.reservoirs.into_iter().flatten() {
            crate::host::retire(res);
        }
    }
}

#[derive(Clone)]
struct CapturedSlot {
    slot: u32,
    byte_base: u32,
    list_id: u64,
    res: Option<ID3D12Resource>,
    tex: Option<Arc<HostTexture>>,
    is_dynamic_non_heapview: bool,
}

// SAFETY: D3D12 resources and `Arc<HostTexture>` are free-threaded.
unsafe impl Send for CapturedSlot {}
// SAFETY: as above.
unsafe impl Sync for CapturedSlot {}

#[derive(Clone)]
struct CapturedLighting {
    seen_frame: u64,
    heap_id: usize,
    ic_table0_base: u32,
    ic_table1_base: u32,
    t12: Option<CapturedSlot>,
    light_records: Option<CapturedSlot>,
    sun_scale: Option<CapturedSlot>,
    light_colors: Option<CapturedSlot>,
    sky_cube0: Option<CapturedSlot>,
    sky_cube1: Option<CapturedSlot>,
    sun_buf: Option<CapturedSlot>,
    near_tlas_title: Option<u64>,
    far_tlas_title: Option<u64>,
}

#[derive(Clone)]
struct CapturedHits {
    seen_frame: u64,
    heap_id: usize,
    hit_table0_base: u32,
    hit_records_off: u32,
    hit_records: Option<CapturedSlot>,
    hit_secondary: Option<CapturedSlot>,
    near_tlas_title: Option<u64>,
    far_tlas_title: Option<u64>,
}

struct SolariusGpuState {
    pipelines: Option<SolariusPipelines>,
    pipeline_failed: bool,
    buffers: Option<SolariusBuffers>,
    captured_lighting: Option<CapturedLighting>,
    captured_hits: Option<CapturedHits>,
}

impl SolariusGpuState {
    const fn new() -> Self {
        Self {
            pipelines: None,
            pipeline_failed: false,
            buffers: None,
            captured_lighting: None,
            captured_hits: None,
        }
    }

    fn release_buffers_and_captures(&mut self) {
        self.captured_lighting = None;
        self.captured_hits = None;
        if let Some(buffers) = self.buffers.take() {
            buffers.retire_all();
        }
    }
}

fn resolve_host_texture_at(addr: u64) -> Option<Arc<HostTexture>> {
    let view = crate::descriptor::view(addr)?;
    let in_use = crate::descriptor::host::texture_use(&view)?;
    in_use
        .host_objects
        .shares_with
        .and_then(|written| crate::resource::host_copy_made(written as crate::object::This))
        .or(in_use.host_objects.host_copy)
}

fn resolve_table_slot(
    host_heap: &HostHeap,
    words: &[u32],
    table_handle: Option<u64>,
    byte_off: u64,
    list_id: u64,
    keep_tex_copy: bool,
) -> Option<CapturedSlot> {
    let idx = (byte_off >> 5) as usize;
    let word = *words.get(idx)?;
    let heap_view_base = host_heap.heap_view_slot_base();
    let tex = if keep_tex_copy {
        table_handle.and_then(|base| resolve_host_texture_at(base.wrapping_add(byte_off)))
    } else {
        None
    };

    if (word & pegasus_shader::emit::CONSTANTS_IN_HEAP) != 0 {
        let slot = pegasus_shader::emit::heap_view_slot();
        if slot >= host_heap.heap_capacity() {
            return None;
        }
        return Some(CapturedSlot {
            slot,
            byte_base: word.wrapping_shl(4),
            list_id,
            res: host_heap.kept_clone(slot),
            tex,
            is_dynamic_non_heapview: false,
        });
    }

    let limit = pegasus_shader::emit::view_heap_limit();
    if word >= host_heap.heap_capacity() || word == host_heap.null_slot() || word >= limit {
        return None;
    }
    Some(CapturedSlot {
        slot: word,
        byte_base: host_heap.shift_of(word),
        list_id,
        res: host_heap.kept_clone(word),
        tex,
        is_dynamic_non_heapview: host_heap.is_dynamic_slot(word) && word != heap_view_base,
    })
}

#[inline]
const fn captured_slot_is_usable(
    cap_list_id: u64,
    is_dynamic_non_heapview: bool,
    cur_list_id: u64,
) -> bool {
    !is_dynamic_non_heapview || cap_list_id == cur_list_id
}

fn usable_captured_slot(cap: &Option<CapturedSlot>, cur_list_id: u64) -> Option<&CapturedSlot> {
    let slot = cap.as_ref()?;
    captured_slot_is_usable(slot.list_id, slot.is_dynamic_non_heapview, cur_list_id).then_some(slot)
}

static SOLARIUS_SKIP_LOGGED: AtomicU32 = AtomicU32::new(0);

#[inline]
fn log_skip_once(bit: u32, reason: &'static str, hash: &str) {
    let mask = 1u32 << bit;
    if (SOLARIUS_SKIP_LOGGED.fetch_or(mask, Ordering::Relaxed) & mask) == 0 {
        tracing::info!(
            shader = hash,
            reason,
            "solarius: pre-TemporalResolve skipped"
        );
    }
}

/// Merges a freshly captured `CaptureHitRecords` dispatch with a same-frame/same-heap
/// previous capture so binned RT material shaders (`511b165e`, `4a55d212`, etc. — which
/// do not bind a TLAS) never overwrite `near_tlas_title` / `far_tlas_title` captured by
/// `CS_ScreenProbes_TraceRays` (`f22a76fc`), and vice versa for `hit_secondary`.
#[allow(clippy::too_many_arguments)]
fn merge_captured_hits(
    prev: Option<&CapturedHits>,
    seen_frame: u64,
    heap_id: usize,
    hash: &str,
    hit_off: u64,
    hit_records: Option<CapturedSlot>,
    hit_secondary: Option<CapturedSlot>,
    near_tlas_title: Option<u64>,
    far_tlas_title: Option<u64>,
) -> CapturedHits {
    let fresh_prev = prev.filter(|p| {
        p.heap_id == heap_id && seen_frame.saturating_sub(p.seen_frame) <= MAX_CAPTURE_STALE_FRAMES
    });
    let (merged_records, merged_records_off) = match hit_records {
        Some(slot) if !slot.is_dynamic_non_heapview => (Some(slot), hit_off as u32),
        Some(slot) => match fresh_prev.and_then(|p| {
            p.hit_records
                .as_ref()
                .filter(|r| !r.is_dynamic_non_heapview)
                .map(|r| (r.clone(), p.hit_records_off))
        }) {
            Some((prev_rec, prev_off)) => (Some(prev_rec), prev_off),
            None => (Some(slot), hit_off as u32),
        },
        None => match fresh_prev {
            Some(p) => (p.hit_records.clone(), p.hit_records_off),
            None => (None, hit_off as u32),
        },
    };
    let merged_secondary = if hash == TRACE_RAYS_HASH {
        fresh_prev.and_then(|p| p.hit_secondary.clone())
    } else {
        match hit_secondary {
            Some(slot) if !slot.is_dynamic_non_heapview => Some(slot),
            Some(slot) => match fresh_prev
                .and_then(|p| p.hit_secondary.as_ref())
                .filter(|s| !s.is_dynamic_non_heapview)
            {
                Some(prev_sec) => Some(prev_sec.clone()),
                None => Some(slot),
            },
            None => fresh_prev.and_then(|p| p.hit_secondary.clone()),
        }
    };
    let merged_near = near_tlas_title.or_else(|| fresh_prev.and_then(|p| p.near_tlas_title));
    let merged_far = far_tlas_title.or_else(|| fresh_prev.and_then(|p| p.far_tlas_title));
    CapturedHits {
        seen_frame,
        heap_id,
        hit_table0_base: 0,
        hit_records_off: merged_records_off,
        hit_records: merged_records,
        hit_secondary: merged_secondary,
        near_tlas_title: merged_near,
        far_tlas_title: merged_far,
    }
}

/// Returns `true` only when the ping-pong previous-frame reservoir buffer was populated on
/// the immediately preceding guest frame (`cur_frame == prev + 1`). Prevents stale temporal
/// reuse across pause/menu/cutscene/teleport frame skips or duplicate `#5046` dispatches
/// within the same frame.
#[inline]
const fn temporal_history_usable(
    history_valid: bool,
    last_injected_frame: Option<u64>,
    cur_frame: u64,
) -> bool {
    if !history_valid {
        return false;
    }
    match last_injected_frame {
        Some(prev) => matches!(cur_frame.checked_sub(prev), Some(1)),
        None => false,
    }
}

/// Resolves `(enter_from_layout, exit_to_layout)` for `table1 + 0x1e0`.
/// Never permits `LAYOUT_UNDEFINED` as the post-pass exit layout.
#[inline]
const fn resolve_gi_barrier_layouts(prev_layout: Option<u32>) -> (u32, u32) {
    match prev_layout {
        Some(layout) if layout == LAYOUT_UNDEFINED => (LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE),
        Some(layout) => (layout, layout),
        None => (LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE),
    }
}

fn keep_captured_slot(list: &HostList, slot: &CapturedSlot) {
    if let Some(res) = &slot.res {
        list.keep(res);
    }
    if let Some(tex) = &slot.tex {
        list.keep(&tex.texture);
        list.hold(Box::new(Arc::clone(tex)));
    }
}

fn read_prev_vp_delta(table1_handle: u64, cb_prev_vp_off: u64) -> [f32; 3] {
    let Some(crate::descriptor::View::Constant(addr, size)) =
        crate::descriptor::view(table1_handle.wrapping_add(cb_prev_vp_off))
    else {
        return [0.0; 3];
    };
    let end = u64::from(TEMPORAL_PREV_VP_ROW0_OFF) + 64;
    if addr == 0 || u64::from(size) < end {
        return [0.0; 3];
    }
    let ptr = addr.wrapping_add(u64::from(TEMPORAL_PREV_VP_ROW0_OFF)) as *const u8;
    if !crate::texture::committed(ptr, 64) {
        return [0.0; 3];
    }
    // SAFETY: verified committed 64-byte range inside `cb_prev_vp_buf`.
    let rows: [[f32; 4]; 4] = unsafe { ptr.cast::<[[f32; 4]; 4]>().read_unaligned() };
    extract_camera_delta_from_prev_vp(rows).unwrap_or([0.0; 3])
}

fn read_active_dims_hint(table1_handle: u64, cb_main_off: u64, full_dims: [u32; 2]) -> [u32; 2] {
    let Some(crate::descriptor::View::Constant(addr, size)) =
        crate::descriptor::view(table1_handle.wrapping_add(cb_main_off))
    else {
        return full_dims;
    };
    let end = u64::from(TEMPORAL_CB_MAIN_DIMS_OFF) + 16;
    if addr == 0 || u64::from(size) < end {
        return full_dims;
    }
    let ptr = addr.wrapping_add(u64::from(TEMPORAL_CB_MAIN_DIMS_OFF)) as *const u8;
    if !crate::texture::committed(ptr, 16) {
        return full_dims;
    }
    // SAFETY: verified committed 16-byte range inside `cb_main_buf`.
    let dims_f: [f32; 4] = unsafe { ptr.cast::<[f32; 4]>().read_unaligned() };
    if dims_f[0].is_finite() && dims_f[1].is_finite() && dims_f[0] >= 1.0 && dims_f[1] >= 1.0 {
        [
            (dims_f[0] as u32).min(full_dims[0]),
            (dims_f[1] as u32).min(full_dims[1]),
        ]
    } else {
        full_dims
    }
}

fn bound_gi_target(
    table1_handle: u64,
    in_gi_off: u64,
) -> Option<(Arc<HostTexture>, [u32; 2], DXGI_FORMAT)> {
    let addr = table1_handle.wrapping_add(in_gi_off);
    let Some(tex) = resolve_host_texture_at(addr) else {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            let view_kind = match crate::descriptor::view(addr) {
                None => "none",
                Some(crate::descriptor::View::Shader(..)) => "shader",
                Some(crate::descriptor::View::Unordered(..)) => "unordered",
                Some(crate::descriptor::View::Placed(u, r, _)) => {
                    tracing::info!(
                        addr = format_args!("{addr:#x}"),
                        uav = u,
                        dim = r[0],
                        w = r[1],
                        h = r[2],
                        fmt = r[8],
                        "solarius: bound_gi_target unresolved placed view"
                    );
                    "placed"
                }
                Some(crate::descriptor::View::Constant(..)) => "constant",
                Some(crate::descriptor::View::Sampler(..)) => "sampler",
                Some(crate::descriptor::View::ConsoleSampler(..)) => "console_sampler",
            };
            tracing::info!(
                addr = format_args!("{addr:#x}"),
                view_kind,
                "solarius: bound_gi_target failed to resolve HostTexture"
            );
        });
        return None;
    };
    // SAFETY: live host texture kept by `Arc`.
    let desc = unsafe { tex.texture.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.Width == 0
        || desc.Height == 0
        || (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) == D3D12_RESOURCE_FLAG_NONE
    {
        static LOGGED_DESC: std::sync::Once = std::sync::Once::new();
        LOGGED_DESC.call_once(|| {
            tracing::info!(
                dim = desc.Dimension.0,
                w = desc.Width,
                h = desc.Height,
                array = desc.DepthOrArraySize,
                mips = desc.MipLevels,
                samples = desc.SampleDesc.Count,
                fmt = desc.Format.0,
                flags = desc.Flags.0,
                "solarius: bound_gi_target rejected texture desc"
            );
        });
        return None;
    }
    let w = u32::try_from(desc.Width).ok()?;
    Some((tex, [w, desc.Height], desc.Format))
}

/// Post-`bind()` capture hook for `#4656` (`IC_SHADE_HASH`) and hit-record
/// shaders (`#4781`, `#4666`, etc.). Captures resolved `HostHeap` slots, byte bases,
/// and live Near/Far TLAS title names for same-frame consumption in Pass 1..4.
pub(crate) fn on_capture_compute(
    list: &HostList,
    state: &DrawState,
    host_pipeline: &HostPipeline,
    hash: &str,
) {
    if !is_active() {
        return;
    }
    let kind = classify_hook_hash(hash);
    if !matches!(
        kind,
        SolariusHookKind::CaptureLightsAndSky | SolariusHookKind::CaptureHitRecords
    ) {
        return;
    }
    let Some((heap_id, host_heap)) = state.bound_view_heap() else {
        return;
    };
    let Some(t0_words) = state.compute_table_words(list, 0) else {
        return;
    };
    let t0_handle = state.compute_table(0);
    let seen_frame = crate::frame::frame_index();
    let list_id = list.id();

    match kind {
        SolariusHookKind::CaptureLightsAndSky => {
            let t1_words = state.compute_table_words(list, 1);
            let t1_handle = state.compute_table(1);
            let capture = CapturedLighting {
                seen_frame,
                heap_id,
                ic_table0_base: 0,
                ic_table1_base: (t0_words.len().next_multiple_of(8) * 32) as u32,
                t12: resolve_table_slot(host_heap, t0_words, t0_handle, IC_T12_OFF, list_id, false),
                light_records: resolve_table_slot(
                    host_heap,
                    t0_words,
                    t0_handle,
                    IC_LIGHT_RECORDS_OFF,
                    list_id,
                    false,
                ),
                sun_scale: resolve_table_slot(
                    host_heap,
                    t0_words,
                    t0_handle,
                    IC_SUN_SCALE_T0_OFF,
                    list_id,
                    false,
                ),
                light_colors: resolve_table_slot(
                    host_heap,
                    t0_words,
                    t0_handle,
                    IC_LIGHT_COLORS_OFF,
                    list_id,
                    false,
                ),
                sky_cube0: resolve_table_slot(
                    host_heap,
                    t0_words,
                    t0_handle,
                    IC_SKY_CUBE0_OFF,
                    list_id,
                    true,
                ),
                sky_cube1: resolve_table_slot(
                    host_heap,
                    t0_words,
                    t0_handle,
                    IC_SKY_CUBE1_OFF,
                    list_id,
                    true,
                ),
                sun_buf: t1_words.and_then(|w1| {
                    resolve_table_slot(host_heap, w1, t1_handle, IC_SUN_BUF_T1_OFF, list_id, false)
                }),
                near_tlas_title: state.compute_structure_title_addr(host_pipeline, 0),
                far_tlas_title: state.compute_structure_title_addr(host_pipeline, 1),
            };
            let mut guard = SOLARIUS_GPU.lock().unwrap_or_else(|e| e.into_inner());
            if mode() == SolariusMode::Off {
                return;
            }
            guard.captured_lighting = Some(capture);
        }
        SolariusHookKind::CaptureHitRecords => {
            let hit_off = hit_records_table0_off(hash);
            let hit_records =
                resolve_table_slot(host_heap, t0_words, t0_handle, hit_off, list_id, false);
            let hit_secondary = (hash != TRACE_RAYS_HASH)
                .then(|| {
                    resolve_table_slot(
                        host_heap,
                        t0_words,
                        t0_handle,
                        HIT_RECORD_SECONDARY_TABLE_OFF,
                        list_id,
                        false,
                    )
                })
                .flatten();
            let near_tlas_title = state.compute_structure_title_addr(host_pipeline, 0);
            let far_tlas_title = state.compute_structure_title_addr(host_pipeline, 1);

            let mut guard = SOLARIUS_GPU.lock().unwrap_or_else(|e| e.into_inner());
            if mode() == SolariusMode::Off {
                return;
            }
            let merged = merge_captured_hits(
                guard.captured_hits.as_ref(),
                seen_frame,
                heap_id,
                hash,
                hit_off,
                hit_records,
                hit_secondary,
                near_tlas_title,
                far_tlas_title,
            );
            guard.captured_hits = Some(merged);
        }
        SolariusHookKind::TemporalResolve | SolariusHookKind::None => {}
    }
}

/// Post-`bind()` / pre-`Dispatch()` 4-pass compute orchestrator for all 6
/// `CS_ScreenProbes_TemporalResolve*` variants (`#5046`).
pub(crate) fn on_pre_dispatch_temporal_resolve(
    list: &HostList,
    state: &mut DrawState,
    host_pipeline: &HostPipeline,
    hash: &str,
) {
    let requested = mode();
    if requested == SolariusMode::Off
        || classify_hook_hash(hash) != SolariusHookKind::TemporalResolve
    {
        return;
    }
    let (rt_live, tier) = super::status_info();
    let active_mode = resolve_active(
        requested,
        rt_live,
        tier >= D3D12_RAYTRACING_TIER_1_1.0 as u64,
    );
    if active_mode == SolariusMode::Off {
        return;
    }

    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(pool_gpu_va) = super::pool() else {
        return;
    };
    let Some((heap_id, host_heap)) = state.bound_view_heap() else {
        return;
    };
    let Some(shifts_gpu) = host_heap.shift_table_address() else {
        return;
    };
    let Some(shifts_buf) = host_heap.shift_table_buffer() else {
        return;
    };
    let Some(strides_gpu) = host_heap.strides_gpu() else {
        return;
    };
    let Some(strides_buf) = host_heap.strides_buffer() else {
        return;
    };
    let Some(t1_handle) = state.compute_table(1) else {
        log_skip_once(0, "no_compute_table1", hash);
        return;
    };
    let in_gi_off = temporal_resolve_in_gi_offset(hash);
    let Some((gi_tex, gi_dims, gi_raw_fmt)) = bound_gi_target(t1_handle, in_gi_off) else {
        log_skip_once(1, "no_gi_target_uav_tex2d", hash);
        return;
    };
    let Some((uav_fmt, pack_9e5)) = solarius_uav_format_for_gi(gi_raw_fmt.0 as u32, |fmt| {
        crate::rr::supports_typed_uav_store(&host.device, fmt)
    }) else {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                format = gi_raw_fmt.0,
                "solarius: pre-TemporalResolve GI format does not support typed UAV store; skipping"
            );
        });
        return;
    };

    let (cb_prev_vp_off, cb_main_off) = temporal_resolve_cb_offsets(hash);
    let cam_delta = read_prev_vp_delta(t1_handle, cb_prev_vp_off);
    let active_dims = read_active_dims_hint(t1_handle, cb_main_off, gi_dims);
    let cur_frame = crate::frame::frame_index();
    let list_id = list.id();

    let (t0_len, t1_len, t1_word_off, t0_copy, t1_copy) = {
        let Some(t0_words) = state.compute_table_words(list, 0) else {
            log_skip_once(2, "no_t0_words", hash);
            return;
        };
        let Some(t1_words) = state.compute_table_words(list, 1) else {
            log_skip_once(3, "no_t1_words", hash);
            return;
        };
        let req_t0 = (TEMPORAL_DEPTH_T0_OFF >> 5) as usize;
        let req_t1 = (cb_main_off >> 5) as usize;
        if t0_words.len() <= req_t0 || t1_words.len() <= req_t1 {
            log_skip_once(4, "table_words_too_short", hash);
            return;
        }
        let t0_len = t0_words.len().min(TABLE_WORDS_MAX_PER_TABLE);
        let t1_word_off = t0_len.next_multiple_of(8);
        if t1_word_off >= TABLE_WORDS_MAX_TOTAL {
            return;
        }
        let t1_len = t1_words.len().min(TABLE_WORDS_MAX_TOTAL - t1_word_off);
        if t1_len <= req_t1 {
            return;
        }
        (
            t0_len,
            t1_len,
            t1_word_off,
            t0_words[..t0_len].to_vec(),
            t1_words[..t1_len].to_vec(),
        )
    };

    let recorded = {
        let mut guard = SOLARIUS_GPU.lock().unwrap_or_else(|e| e.into_inner());
        if mode() == SolariusMode::Off || guard.pipeline_failed {
            return;
        }
        if guard.pipelines.is_none() {
            match SolariusPipelines::create(host) {
                Some(p) => guard.pipelines = Some(p),
                None => {
                    guard.pipeline_failed = true;
                    return;
                }
            }
        }
        if guard.buffers.is_none() {
            let Some(bufs) = SolariusBuffers::create_static(host) else {
                return;
            };
            guard.buffers = Some(bufs);
            SOLARIUS_GPU_ALLOCATED.store(true, Ordering::Release);
        }

        let light_cap = guard
            .captured_lighting
            .as_ref()
            .filter(|c| {
                c.heap_id == heap_id
                    && cur_frame.saturating_sub(c.seen_frame) <= MAX_CAPTURE_STALE_FRAMES
            })
            .cloned();

        let Some(hits_cap) = guard
            .captured_hits
            .as_ref()
            .filter(|c| {
                c.heap_id == heap_id
                    && cur_frame.saturating_sub(c.seen_frame) <= MAX_CAPTURE_STALE_FRAMES
            })
            .cloned()
        else {
            log_skip_once(5, "no_captured_hits", hash);
            return;
        };
        let Some(near_name) = hits_cap
            .near_tlas_title
            .or_else(|| light_cap.as_ref().and_then(|l| l.near_tlas_title))
        else {
            log_skip_once(6, "no_near_tlas_title", hash);
            return;
        };
        let Some((near_tlas_gpu, near_inst_gpu, near_tlas_res)) =
            super::records::mark_top_read_on_list(list, near_name)
        else {
            log_skip_once(7, "mark_top_read_near_failed", hash);
            return;
        };
        let far_title = hits_cap
            .far_tlas_title
            .or_else(|| light_cap.as_ref().and_then(|l| l.far_tlas_title));
        let (has_far_tlas, far_tlas_gpu, far_inst_gpu, far_tlas_res) = match far_title
            .filter(|&far| far != near_name)
            .and_then(|far| super::records::mark_top_read_on_list(list, far))
        {
            Some((gpu, inst, res)) => (true, gpu, inst, res),
            None => {
                let Some((empty_gpu, empty_res)) = super::records::empty_top_info() else {
                    log_skip_once(8, "no_empty_top_info", hash);
                    return;
                };
                (false, empty_gpu, pool_gpu_va, empty_res)
            }
        };

        let SolariusGpuState {
            pipelines: pipelines_slot,
            buffers: buffers_slot,
            ..
        } = &mut *guard;
        let pipelines = pipelines_slot.as_ref().expect("created above");
        let buffers = buffers_slot.as_mut().expect("allocated above");
        if !buffers.ensure_reservoirs(host, gi_dims[0], gi_dims[1]) {
            return;
        }
        let cur_res_idx = buffers.reservoir_parity & 1;
        let prev_res_idx = 1 - cur_res_idx;
        let has_prev_reservoirs = temporal_history_usable(
            buffers.reservoir_history_valid,
            buffers.last_injected_frame,
            cur_frame,
        );
        let Some(reservoirs_res) = buffers.reservoirs[cur_res_idx].as_ref().cloned() else {
            return;
        };
        let Some(prev_reservoirs_res) = buffers.reservoirs[prev_res_idx].as_ref().cloned() else {
            return;
        };

        let Some(first_slot) = host_heap.dynamic(DYNAMIC_UAV_SLOT_COUNT) else {
            return;
        };
        let slot_guard = DynamicSlotGuard {
            heap_id,
            first: first_slot,
            count: DYNAMIC_UAV_SLOT_COUNT,
        };
        list.hold(Box::new(slot_guard));

        let out_gi_slot = first_slot;
        let lightgrid_slot = first_slot + 1;
        let reservoir_slot = first_slot + 2;
        let sharc_resolved_slot = first_slot + 3;
        let sharc_staging_slot = first_slot + 4;
        let prev_reservoir_slot = first_slot + 5;

        let uav_desc = crate::rr::tex2d_uav(uav_fmt);
        let gi_cpu = host_heap.cpu(out_gi_slot);
        // SAFETY: `gi_tex` allows UAV, `uav_fmt` passed `supports_typed_uav_store`,
        // and `out_gi_slot` was just claimed from `host_heap.dynamic(6)`.
        unsafe {
            host.device.CreateUnorderedAccessView(
                &gi_tex.texture,
                None::<&ID3D12Resource>,
                Some(&uav_desc),
                gi_cpu,
            );
        }
        host_heap.set_shift(out_gi_slot, 0);
        crate::shows::wrote(gi_cpu, Some(&gi_tex.texture), "pegasus Solarius out GI UAV");
        host_heap.raw_uav_at(
            lightgrid_slot,
            &buffers.lightgrid,
            0,
            lightgrid_buffer_bytes(),
        );
        host_heap.raw_uav_at(reservoir_slot, &reservoirs_res, 0, buffers.reservoir_bytes);
        let sharc_bytes = sharc_buffer_bytes(SHARC_CAPACITY);
        host_heap.raw_uav_at(sharc_resolved_slot, &buffers.sharc_resolved, 0, sharc_bytes);
        host_heap.raw_uav_at(sharc_staging_slot, &buffers.sharc_staging, 0, sharc_bytes);
        host_heap.raw_uav_at(
            prev_reservoir_slot,
            &prev_reservoirs_res,
            0,
            buffers.reservoir_bytes,
        );

        let (base_rpp, base_bounces) = active_mode.tuning();
        let max_bounces = env_max_bounces_override().unwrap_or(base_bounces);
        let debug_view = env_debug_view_override();

        let mut flags = 0u32;
        if has_far_tlas {
            flags |= UNIFORM_FLAG_HAS_FAR_TLAS;
        }
        if cb_main_off == TEMPORAL_WIDE_CB_MAIN_T1_OFF {
            flags |= UNIFORM_FLAG_TEMPORAL_WIDE_CB;
        }
        if pack_9e5 {
            flags |= UNIFORM_FLAG_OUT_GI_PACK_9E5;
        }
        if has_prev_reservoirs {
            flags |= UNIFORM_FLAG_HAS_PREV_RESERVOIRS;
        }

        let mut t12_slot = INVALID_HEAP_SLOT;
        let mut t12_byte_base = 0u32;
        let mut light_records_slot = INVALID_HEAP_SLOT;
        let mut light_records_byte_base = 0u32;
        let mut light_colors_slot = INVALID_HEAP_SLOT;
        let mut light_colors_byte_base = 0u32;
        let mut sun_buf_slot = INVALID_HEAP_SLOT;
        let mut sun_buf_byte_base = 0u32;
        let mut sun_scale_slot = INVALID_HEAP_SLOT;
        let mut sun_scale_byte_base = 0u32;
        let mut sky_cube0_slot = INVALID_HEAP_SLOT;
        let mut sky_cube1_slot = INVALID_HEAP_SLOT;
        let mut ic_table0_base = 0u32;
        let mut ic_table1_base = 0u32;

        if let Some(lc) = &light_cap {
            ic_table0_base = lc.ic_table0_base;
            ic_table1_base = lc.ic_table1_base;
            if let Some(s) = usable_captured_slot(&lc.t12, list_id) {
                t12_slot = s.slot;
                t12_byte_base = s.byte_base;
                flags |= UNIFORM_FLAG_HAS_T12;
                keep_captured_slot(list, s);
            }
            if let Some(s) = usable_captured_slot(&lc.light_records, list_id) {
                light_records_slot = s.slot;
                light_records_byte_base = s.byte_base;
                keep_captured_slot(list, s);
            }
            if let Some(s) = usable_captured_slot(&lc.light_colors, list_id) {
                light_colors_slot = s.slot;
                light_colors_byte_base = s.byte_base;
                keep_captured_slot(list, s);
            }
            if let Some(s) = usable_captured_slot(&lc.sun_buf, list_id) {
                sun_buf_slot = s.slot;
                sun_buf_byte_base = s.byte_base;
                flags |= UNIFORM_FLAG_HAS_SUN_BUF;
                keep_captured_slot(list, s);
            }
            if let Some(s) = usable_captured_slot(&lc.sun_scale, list_id) {
                sun_scale_slot = s.slot;
                sun_scale_byte_base = s.byte_base;
                flags |= UNIFORM_FLAG_HAS_SUN_SCALE;
                keep_captured_slot(list, s);
            }
            if let Some(s) = usable_captured_slot(&lc.sky_cube0, list_id) {
                sky_cube0_slot = s.slot;
                flags |= UNIFORM_FLAG_HAS_SKY_CUBE0;
                keep_captured_slot(list, s);
            }
            if let Some(s) = usable_captured_slot(&lc.sky_cube1, list_id) {
                sky_cube1_slot = s.slot;
                flags |= UNIFORM_FLAG_HAS_SKY_CUBE1;
                keep_captured_slot(list, s);
            }
        }

        let mut hit_records_slot = INVALID_HEAP_SLOT;
        let mut hit_records_byte_base = 0u32;
        let mut hit_secondary_slot = INVALID_HEAP_SLOT;
        let mut hit_secondary_byte_base = 0u32;
        if let Some(s) = usable_captured_slot(&hits_cap.hit_records, list_id) {
            hit_records_slot = s.slot;
            hit_records_byte_base = s.byte_base;
            keep_captured_slot(list, s);
        }
        if let Some(s) = usable_captured_slot(&hits_cap.hit_secondary, list_id) {
            hit_secondary_slot = s.slot;
            hit_secondary_byte_base = s.byte_base;
            flags |= UNIFORM_FLAG_HAS_HIT_SECONDARY;
            keep_captured_slot(list, s);
        }

        let ring_idx = SOLARIUS_RING_CURSOR.fetch_add(1, Ordering::Relaxed) % RING_SLOTS;
        let uniforms = SolariusFrameUniforms {
            dims: gi_dims,
            full_dims: gi_dims,
            inv_dims: [
                1.0 / (gi_dims[0].max(1) as f32),
                1.0 / (gi_dims[1].max(1) as f32),
            ],
            frame_index: cur_frame as u32,
            mode: active_mode.as_u8() as u32,
            rays_per_pixel: base_rpp,
            max_bounces,
            debug_view: debug_view as u32,
            heap_limit: pipelines.heap_limit,
            cam_origin: [0.0; 3],
            light_count: 0,
            cam_delta,
            flags,
            sun_dir_toward: [0.0, 0.0, 1.0],
            sun_scale: 0.0,
            sun_color: [0.0; 3],
            sky_blend: 0.0,
            ic_table0_base,
            ic_table1_base,
            hit_table0_base: hits_cap.hit_table0_base,
            hit_records_off: hits_cap.hit_records_off,
            temporal_table0_base: 0,
            temporal_table1_base: (t1_word_off * 32) as u32,
            temporal_prev_vp_off: cb_prev_vp_off as u32,
            temporal_cb_main_off: cb_main_off as u32,
            t12_slot,
            t12_byte_base,
            light_records_slot,
            light_records_byte_base,
            light_colors_slot,
            light_colors_byte_base,
            hit_records_slot,
            hit_records_byte_base,
            hit_secondary_slot,
            hit_secondary_byte_base,
            sun_buf_slot,
            sun_buf_byte_base,
            sky_cube0_slot,
            sky_cube1_slot,
            prev_reservoir_slot,
            tlas_far_slot: INVALID_HEAP_SLOT,
            out_gi_uav_slot: out_gi_slot,
            lightgrid_slot,
            reservoir_slot,
            sharc_resolved_slot,
            sharc_staging_slot,
            sharc_capacity: SHARC_CAPACITY,
            sharc_cell_size: SHARC_BASE_CELL_SIZE_M,
            sharc_ema_and_evict: pack_sharc_ema_evict(SHARC_EMA_MAX_FRAMES, SHARC_EVICT_FRAMES),
            lightgrid_dims: pack_lightgrid_dims(
                LIGHTGRID_DIM_X,
                LIGHTGRID_DIM_Y,
                LIGHTGRID_DIM_Z,
                LIGHTGRID_MAX_PER_CELL,
            ),
            lightgrid_cell_size: LIGHTGRID_CELL_SIZE_M,
            sun_scale_slot,
            sun_scale_byte_base,
        };

        // SAFETY: `ring_idx` selects an aligned 256-byte slot inside `uniform_ring`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                (&raw const uniforms).cast::<u8>(),
                buffers.uniform_ring.slot_ptr(ring_idx),
                size_of::<SolariusFrameUniforms>(),
            );
            let tw_dst = buffers.table_words_ring.slot_ptr(ring_idx).cast::<u32>();
            core::ptr::copy_nonoverlapping(t0_copy.as_ptr(), tw_dst, t0_len);
            core::ptr::copy_nonoverlapping(t1_copy.as_ptr(), tw_dst.add(t1_word_off), t1_len);
        }
        crate::bar_memory::flush_wc();

        let cb_gpu = buffers.uniform_ring.slot_gpu_va(ring_idx);
        let tw_gpu = buffers.table_words_ring.slot_gpu_va(ring_idx);
        let compute = list.is_compute_type();
        let (enter_layout, exit_layout) = resolve_gi_barrier_layouts(
            list.layout_now(&gi_tex)
                .or_else(|| list.layout_zero_with_source(&gi_tex).0),
        );
        let [gi_in, gi_out] = if enter_layout == LAYOUT_UNORDERED_ACCESS {
            [
                uav_texture_barrier(&gi_tex.texture, SUBRESOURCE_ZERO, compute),
                uav_texture_barrier(&gi_tex.texture, SUBRESOURCE_ZERO, compute),
            ]
        } else {
            let gi_in = around_for(
                &gi_tex.texture,
                SUBRESOURCE_ZERO,
                enter_layout,
                ACCESS_UNORDERED_ACCESS,
                compute,
            )[0];
            let gi_out = around_for(
                &gi_tex.texture,
                SUBRESOURCE_ZERO,
                exit_layout,
                ACCESS_UNORDERED_ACCESS,
                compute,
            )[1];
            [gi_in, gi_out]
        };

        let compute_rt = [SYNC_COMPUTE | SYNC_RT, SYNC_COMPUTE | SYNC_RT];
        let uav_acc = [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS];
        let preamble_bufs = [
            BufferBarrier::whole(&buffers.lightgrid, compute_rt, uav_acc, compute),
            BufferBarrier::whole(&reservoirs_res, compute_rt, uav_acc, compute),
            BufferBarrier::whole(&prev_reservoirs_res, compute_rt, uav_acc, compute),
            BufferBarrier::whole(&buffers.sharc_resolved, compute_rt, uav_acc, compute),
            BufferBarrier::whole(&buffers.sharc_staging, compute_rt, uav_acc, compute),
        ];
        let after_p1 = [BufferBarrier::whole(
            &buffers.lightgrid,
            [SYNC_COMPUTE, SYNC_COMPUTE | SYNC_RT],
            uav_acc,
            compute,
        )];
        let after_p2 = [
            BufferBarrier::whole(&buffers.sharc_staging, compute_rt, uav_acc, compute),
            BufferBarrier::whole(&buffers.sharc_resolved, compute_rt, uav_acc, compute),
            BufferBarrier::whole(&reservoirs_res, compute_rt, uav_acc, compute),
            BufferBarrier::whole(&prev_reservoirs_res, compute_rt, uav_acc, compute),
        ];

        let (lg_x, lg_y, lg_z) = lightgrid_dispatch_dims();
        let (tr_x, tr_y, tr_z) = trace_gi_dispatch_dims(gi_dims[0], gi_dims[1]);
        let (sh_x, sh_y, sh_z) = sharc_resolve_dispatch_dims(SHARC_CAPACITY);
        let (sp_x, sp_y, sp_z) = restir_spatial_dispatch_dims(gi_dims[0], gi_dims[1]);

        crate::cardzones::own(list, "layer: Solarius RT Overdrive multi-bounce GI");
        super::records::attach_live_top_keeps(list);
        let raw_list = list.d3d_list();
        let v7 = list.d3d_list_v7();

        // SAFETY: open command list already bound to the single `HostHeap` (no heap switch);
        // every root descriptor, buffer, TLAS, and texture is kept alive below.
        unsafe {
            record_buffers_raw(v7, &preamble_bufs);
            record_textures_v7(v7, &[gi_in]);

            raw_list.SetComputeRootSignature(&pipelines.root_sig);
            raw_list.SetComputeRootConstantBufferView(0, cb_gpu);
            raw_list.SetComputeRootShaderResourceView(1, near_tlas_gpu);
            raw_list.SetComputeRootShaderResourceView(2, far_tlas_gpu);
            raw_list.SetComputeRootShaderResourceView(3, tw_gpu);
            raw_list.SetComputeRootShaderResourceView(4, shifts_gpu);
            raw_list.SetComputeRootShaderResourceView(5, strides_gpu);
            raw_list.SetComputeRootUnorderedAccessView(6, near_inst_gpu);
            raw_list.SetComputeRootUnorderedAccessView(7, far_inst_gpu);
            raw_list.SetComputeRootUnorderedAccessView(8, pool_gpu_va);

            // Pass 1: LightGrid build (zero atomics).
            crate::cardzones::own(list, "layer: Solarius P1 LightGrid");
            raw_list.SetPipelineState(&pipelines.lightgrid_pso);
            raw_list.Dispatch(lg_x, lg_y, lg_z);
            record_buffers_raw(v7, &after_p1);

            // Pass 2: Multi-bounce inline path tracer + SHaRC deposit.
            crate::cardzones::own(list, "layer: Solarius P2 TraceGI");
            raw_list.SetPipelineState(&pipelines.trace_gi_pso);
            raw_list.Dispatch(tr_x, tr_y, tr_z);
            record_buffers_raw(v7, &after_p2);

            // Pass 3: SHaRC staging resolve, EMA blend, and age eviction.
            crate::cardzones::own(list, "layer: Solarius P3 SharcResolve");
            raw_list.SetPipelineState(&pipelines.sharc_resolve_pso);
            raw_list.Dispatch(sh_x, sh_y, sh_z);

            // Pass 4: Visibility-verified Rao-Blackwellized ReSTIR GI spatial integration -> pre-TemporalResolve GI input.
            crate::cardzones::own(list, "layer: Solarius P4 ReSTIRSpatial");
            raw_list.SetPipelineState(&pipelines.restir_spatial_pso);
            raw_list.Dispatch(sp_x, sp_y, sp_z);

            record_textures_v7(v7, &[gi_out]);
        }

        list.keep(&gi_tex.texture);
        list.hold(Box::new(Arc::clone(&gi_tex)));
        list.keep(&buffers.lightgrid);
        list.keep(&buffers.sharc_resolved);
        list.keep(&buffers.sharc_staging);
        list.keep(&reservoirs_res);
        list.keep(&prev_reservoirs_res);
        list.keep(&buffers.uniform_ring.resource);
        list.keep(&buffers.table_words_ring.resource);
        list.keep(shifts_buf);
        list.keep(strides_buf);
        list.keep(&near_tlas_res);
        list.keep(&far_tlas_res);
        list.keep(&host_heap.heap);

        // Pass 4 writes this frame's spatially-merged reservoir back into `prev_reservoirs_res`
        // (`prev_reservoir_slot`), so `reservoir_parity` stays fixed (`reservoirs[0]` = P2->P4
        // post-temporal scratch, `reservoirs[1]` = P4->next-frame P2 persistent spatiotemporal history).
        buffers.reservoir_history_valid = true;
        buffers.last_injected_frame = Some(cur_frame);

        let count = SOLARIUS_INJECTION_COUNT.fetch_add(1, Ordering::Relaxed);
        if count == 0 || (count + 1).is_multiple_of(TELEMETRY_INTERVAL) {
            tracing::info!(
                injection = count + 1,
                passes = 4,
                shader = hash,
                backing_dims = ?gi_dims,
                active_dims = ?active_dims,
                mode = active_mode.as_str(),
                max_bounces,
                debug_view = debug_view.as_str(),
                far_tlas = has_far_tlas,
                sky = sky_cube0_slot != INVALID_HEAP_SLOT,
                sun = sun_buf_slot != INVALID_HEAP_SLOT && sun_scale_slot != INVALID_HEAP_SLOT,
                hit_records = hit_records_slot != INVALID_HEAP_SLOT,
                t12 = t12_slot != INVALID_HEAP_SLOT,
                uav_format = uav_fmt.0,
                pack_9e5,
                "solarius: injected 4-pass multi-bounce GI ahead of TemporalResolve"
            );
        }
        true
    };

    if recorded {
        // Restore #5046 root signature, PSO, and all compute bindings after our foreign passes.
        state.after_foreign(list);
        if !state.bind(list, host_pipeline, true) {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    shader = hash,
                    "solarius: failed to restore TemporalResolve bindings after Solarius dispatch"
                );
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solarius_mode_requires_live_rt_device() {
        assert_eq!(
            resolve_active(SolariusMode::Off, false, false),
            SolariusMode::Off
        );
        assert_eq!(
            resolve_active(SolariusMode::Off, true, true),
            SolariusMode::Off
        );
        assert_eq!(status_text_for(SolariusMode::Off, false, false), None);
        assert_eq!(status_text_for(SolariusMode::Off, true, true), None);

        for req in [SolariusMode::High, SolariusMode::Overdrive] {
            assert_eq!(resolve_active(req, false, false), SolariusMode::Off);
            assert_eq!(resolve_active(req, false, true), SolariusMode::Off);
            let no_rt = status_text_for(req, false, true).expect("status when RT off");
            assert!(
                no_rt.contains("Requires Ray Tracing ON"),
                "unexpected no-RT status: {no_rt}"
            );

            assert_eq!(resolve_active(req, true, false), SolariusMode::Off);
            let no_dxr = status_text_for(req, true, false).expect("status when DXR < 1.1");
            assert!(
                no_dxr.contains("Requires DXR 1.1+"),
                "unexpected no-DXR status: {no_dxr}"
            );

            assert_eq!(resolve_active(req, true, true), req);
        }

        assert_eq!(
            status_text_for(SolariusMode::High, true, true).as_deref(),
            Some("Active (High, 2-Bounce)")
        );
        assert_eq!(
            status_text_for(SolariusMode::Overdrive, true, true).as_deref(),
            Some("Active (Overdrive, 4-Bounce)")
        );

        // Production `rt::device::status_probe()` combinations:
        for (req, active_str, armed_str) in [
            (
                SolariusMode::High,
                "Active (High, 2-Bounce)",
                "Armed (High, 2-Bounce)",
            ),
            (
                SolariusMode::Overdrive,
                "Active (Overdrive, 4-Bounce)",
                "Armed (Overdrive, 4-Bounce)",
            ),
        ] {
            // `Off` always returns None regardless of probe state.
            assert_eq!(
                status_text_for_probe(SolariusMode::Off, false, false, true, false),
                None
            );
            // User explicitly disabled RT (before or after setup, regardless of tier).
            assert_eq!(
                status_text_for_probe(req, false, true, false, false).as_deref(),
                Some("Requires Ray Tracing ON")
            );
            assert_eq!(
                status_text_for_probe(req, false, true, true, true).as_deref(),
                Some("Requires Ray Tracing ON")
            );
            // Setup ran with RT enabled, but device returned None (tier < 1.1) -> real DXR < 1.1 path!
            assert_eq!(
                status_text_for_probe(req, false, false, true, false).as_deref(),
                Some("Requires DXR 1.1+")
            );
            // Setup ran with tier >= 1.1, yet RT is still not live for this session.
            assert_eq!(
                status_text_for_probe(req, false, false, true, true).as_deref(),
                Some("Requires Ray Tracing ON")
            );
            // Before first BVH init (`!user_disabled && !setup_attempted`).
            assert_eq!(
                status_text_for_probe(req, false, false, false, false).as_deref(),
                Some(armed_str)
            );
            // Live RT + DXR 1.1+.
            assert_eq!(
                status_text_for_probe(req, true, false, true, true).as_deref(),
                Some(active_str)
            );
            // Defensive: live RT with tier < 1.1.
            assert_eq!(
                status_text_for_probe(req, true, false, true, false).as_deref(),
                Some("Requires DXR 1.1+")
            );
        }
    }

    #[test]
    fn solarius_lightgrid_dxil_1m_and_2m_valid_and_distinct() {
        assert!(
            SOLARIUS_LIGHTGRID_1M_DXIL.len() >= 20,
            "1M DXIL unexpectedly short"
        );
        assert!(
            SOLARIUS_LIGHTGRID_2M_DXIL.len() >= 20,
            "2M DXIL unexpectedly short"
        );
        assert_eq!(&SOLARIUS_LIGHTGRID_1M_DXIL[0..4], b"DXBC");
        assert_eq!(&SOLARIUS_LIGHTGRID_2M_DXIL[0..4], b"DXBC");
        assert!(
            SOLARIUS_LIGHTGRID_1M_DXIL[4..20].iter().any(|&b| b != 0),
            "1M DXIL validator hash is all zero"
        );
        assert!(
            SOLARIUS_LIGHTGRID_2M_DXIL[4..20].iter().any(|&b| b != 0),
            "2M DXIL validator hash is all zero"
        );
        assert_ne!(
            SOLARIUS_LIGHTGRID_1M_DXIL, SOLARIUS_LIGHTGRID_2M_DXIL,
            "1M and 2M DXIL must differ (PEGASUS_VIEW_HEAP_SIZE did not propagate)"
        );
        assert_eq!(select_lightgrid_dxil(1_000_000), SOLARIUS_LIGHTGRID_1M_DXIL);
        assert_eq!(select_lightgrid_dxil(999_999), SOLARIUS_LIGHTGRID_1M_DXIL);
        assert_eq!(select_lightgrid_dxil(2_097_152), SOLARIUS_LIGHTGRID_2M_DXIL);
        assert_eq!(select_lightgrid_dxil(1_000_001), SOLARIUS_LIGHTGRID_2M_DXIL);
    }

    #[test]
    fn solarius_normal_guards_and_inverse_transpose_present() {
        let common_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("shaders")
            .join("solarius")
            .join("solarius_common.hlsli");
        let src = std::fs::read_to_string(&common_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", common_path.display()));
        assert!(src.contains("#include \"../replace/view_heap_layout.hlsli\""));
        for forbidden in ["999999", "606782", "606783", "[WaveSize"] {
            assert!(
                !src.contains(forbidden),
                "solarius_common.hlsli must not contain {forbidden:?}"
            );
        }
        assert!(src.contains("0xffffffffu"));
        assert!(src.contains("1e-12f"));
        assert!(src.contains("mul(nObj, (float3x3)worldToObj)"));
        assert!(src.contains("worldToObj"));
        assert!(src.contains("SOLARIUS_HIT_EMISSIVE_UNIVERSAL_AVAILABLE = false"));
        assert!(
            !src.contains("0x6cu * 48")
                && !src.contains("0x6c * 48")
                && !src.contains("+0x6C * 48"),
            "solarius_common.hlsli must never blindly index +0x6C * 48"
        );
        // Review round 1 guards:
        assert!(src.contains("float3 perp = -toCenter - axialDist * lightDir;"));
        assert!(src.contains("sqrt(dot(perp, perp))"));
        assert!(src.contains("areaAtten * omega * avgNdl * SOLARIUS_INV_PI"));
        assert!(src.contains("bdUSmooth * bdVSmooth"));
        assert!(
            !src.contains("SolariusSrgbToLinear(sampled)"),
            "grcRtHitRecord[+0x34] SRVs are already linear *_SRGB views"
        );
        assert!(src.contains("if (!SolariusIsFinite3(posCamRel)"));
        assert!(src.contains("local.x >= 0.0f && local.x < float(SOLARIUS_LIGHTGRID_DIM_X)"));
    }

    #[test]
    fn lightgrid_dispatch_handles_zero_and_dense_lights() {
        let (gx, gy, gz) = lightgrid_dispatch_dims();
        assert_eq!((gx, gy, gz), (16, 16, 8));
        assert_eq!(gx * 4, LIGHTGRID_DIM_X);
        assert_eq!(gy * 4, LIGHTGRID_DIM_Y);
        assert_eq!(gz * 4, LIGHTGRID_DIM_Z);
        assert_eq!(lightgrid_buffer_bytes(), 6_815_808);

        let lg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("shaders")
            .join("solarius")
            .join("solarius_lightgrid.hlsl");
        let src = std::fs::read_to_string(&lg_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", lg_path.display()));
        assert!(
            !src.contains("Interlocked"),
            "solarius_lightgrid.hlsl must use zero atomics"
        );
        assert!(
            !src.contains("[WaveSize"),
            "solarius_lightgrid.hlsl must remain wave-size agnostic"
        );
        assert!(src.contains("lightCount == 0u"));
        assert!(src.contains("SOLARIUS_LIGHTGRID_MAX_PER_CELL"));
        assert!(src.contains("SOLARIUS_LIGHTGRID_FALLBACK_OFF"));
        assert!(src.contains("SOLARIUS_IC_T12_LIGHT_COUNT_OFF"));
    }

    #[test]
    fn solarius_trace_and_sharc_dxil_1m_and_2m_valid_and_distinct() {
        for (name, blob_1m, blob_2m, select_fn) in [
            (
                "trace_gi",
                SOLARIUS_TRACE_GI_1M_DXIL,
                SOLARIUS_TRACE_GI_2M_DXIL,
                select_trace_gi_dxil as fn(u32) -> &'static [u8],
            ),
            (
                "sharc_resolve",
                SOLARIUS_SHARC_RESOLVE_1M_DXIL,
                SOLARIUS_SHARC_RESOLVE_2M_DXIL,
                select_sharc_resolve_dxil as fn(u32) -> &'static [u8],
            ),
        ] {
            assert!(blob_1m.len() >= 20, "{name} 1M DXIL unexpectedly short");
            assert!(blob_2m.len() >= 20, "{name} 2M DXIL unexpectedly short");
            assert_eq!(&blob_1m[0..4], b"DXBC", "{name} 1M DXBC magic mismatch");
            assert_eq!(&blob_2m[0..4], b"DXBC", "{name} 2M DXBC magic mismatch");
            assert!(
                blob_1m[4..20].iter().any(|&b| b != 0),
                "{name} 1M DXIL validator hash is all zero"
            );
            assert!(
                blob_2m[4..20].iter().any(|&b| b != 0),
                "{name} 2M DXIL validator hash is all zero"
            );
            assert_ne!(
                blob_1m, blob_2m,
                "{name} 1M and 2M DXIL must differ (PEGASUS_VIEW_HEAP_SIZE did not propagate)"
            );
            assert_eq!(select_fn(1_000_000), blob_1m);
            assert_eq!(select_fn(999_999), blob_1m);
            assert_eq!(select_fn(2_097_152), blob_2m);
            assert_eq!(select_fn(1_000_001), blob_2m);
        }

        let shaders_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("shaders")
            .join("solarius");
        for file in ["solarius_trace_gi.hlsl", "solarius_sharc_resolve.hlsl"] {
            let path = shaders_dir.join(file);
            let src = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
            for forbidden in ["999999", "606782", "606783", "[WaveSize", "select("] {
                assert!(
                    !src.contains(forbidden),
                    "{file} must not contain {forbidden:?}"
                );
            }
        }
    }

    #[test]
    fn solarius_trace_and_sharc_invariants_and_math() {
        assert_eq!(trace_gi_dispatch_dims(0, 0), (0, 0, 1));
        assert_eq!(trace_gi_dispatch_dims(2560, 1440), (320, 180, 1));
        assert_eq!(trace_gi_dispatch_dims(1921, 1081), (241, 136, 1));

        assert_eq!(sharc_resolve_dispatch_dims(0), (0, 1, 1));
        assert_eq!(sharc_resolve_dispatch_dims(SHARC_CAPACITY), (8_192, 1, 1));
        assert_eq!(
            sharc_resolve_dispatch_dims(SHARC_CAPACITY + 1),
            (8_193, 1, 1)
        );

        assert_eq!(sharc_buffer_bytes(SHARC_CAPACITY), 16_777_216);
        assert_eq!(sharc_buffer_bytes(SHARC_CAPACITY) * 2, 33_554_432);
        assert_eq!(reservoir_buffer_bytes(2560, 1440), 2560 * 1440 * 48);

        let shaders_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("shaders")
            .join("solarius");
        let trace_src = std::fs::read_to_string(shaders_dir.join("solarius_trace_gi.hlsl"))
            .expect("read solarius_trace_gi.hlsl");
        let resolve_src = std::fs::read_to_string(shaders_dir.join("solarius_sharc_resolve.hlsl"))
            .expect("read solarius_sharc_resolve.hlsl");

        for required in [
            "TraceRayInline",
            "SOLARIUS_BOUNCE_INSTANCE_MASK",
            "SOLARIUS_BOUNCE_RAY_FLAGS",
            "sky_cube0_slot",
            "SolariusTraceShadowRay",
            "SolariusEvalLightRecord",
            "SOLARIUS_SUN_GI_DIR_OFF",
            "SOLARIUS_SUN_GI_COLOR_OFF",
            "SOLARIUS_SUN_SCALE_OFF",
            "SOLARIUS_INV_PI",
            "InterlockedCompareExchange",
            "InterlockedAdd",
            "SOLARIUS_RESERVOIR_FLAG_VALID",
            "SOLARIUS_RESERVOIR_FLAG_SKY_MISS",
            "SOLARIUS_RESERVOIR_FLAG_DEBUG",
            "SOLARIUS_DEBUG_ALBEDO",
            "SOLARIUS_DEBUG_EMISSIVE",
            "SOLARIUS_DEBUG_SKY",
            "SOLARIUS_DEBUG_DIRECT_NEE",
            "SOLARIUS_DEBUG_BOUNCE_ONLY",
            "SOLARIUS_DEBUG_SHARC",
            "SolariusDecodeRageOct12",
            "SolariusPackOct16x2",
            "SolariusPackHalf4",
        ] {
            assert!(
                trace_src.contains(required),
                "solarius_trace_gi.hlsl missing required token {required:?}"
            );
        }
        assert!(
            !trace_src.contains("stock_gi_snap"),
            "solarius_trace_gi.hlsl must never reference stock_gi_snap"
        );
        assert!(
            !trace_src.contains("0x1e0"),
            "solarius_trace_gi.hlsl must never read table1 + 0x1e0"
        );
        assert!(
            !trace_src.contains("expBuf.Store"),
            "solarius_trace_gi.hlsl must never write exposure buffer 0x2e0"
        );
        assert!(
            !trace_src.contains("0xFFFFFFFFu") && !trace_src.contains("0xffffffffu"),
            "solarius_trace_gi.hlsl must not spin-lock SHaRC slots"
        );
        assert!(
            !trace_src.contains("while (true)") && !trace_src.contains("while(true)"),
            "solarius_trace_gi.hlsl must not spin-lock"
        );
        // Task 4 review round 1 regression guards:
        assert!(
            trace_src.contains("SolariusHash32(tag.x ^ (tag.y * 0x9e3779b1u))"),
            "SHaRC primary slot must hash both tag.x and tag.y"
        );
        assert!(
            !trace_src.contains("if (w0.x == 0u && w0.y == 0u)"),
            "SolariusSharcLookup must scan all probe slots without empty-slot early-out"
        );
        assert!(
            trace_src.contains("uint2 existingKey = resolved.Load2(base);")
                && trace_src.contains("uint2 stagedKey = staging.Load2(base);"),
            "SolariusSharcDeposit must prefer existing matching resolved/staging slots"
        );
        assert!(
            trace_src.contains("SolariusNextRng(state) >> 8u")
                && trace_src.contains("selCount == 1u || SolariusRand01(rngState) * wSum < risW"),
            "RIS sampling must use strict [0, 1) RNG and never drop the first valid light"
        );
        // Solarius v1.1 quality + performance regression guards:
        for required in [
            "bool splitDominant",
            "bool isSharcRefreshRay",
            "SolariusIGN(pix, SolariusCB.frame_index)",
            "SolariusR2(",
            "for (uint tap = 0u; tap < 4u; ++tap)",
            "SOLARIUS_TEMPORAL_MAX_M = 8u",
            "SOLARIUS_TEMPORAL_MAX_W = 3.0f",
            "cachedCount >= 2u",
        ] {
            assert!(
                trace_src.contains(required),
                "solarius_trace_gi.hlsl missing Solarius v1.1 token {required:?}"
            );
        }
        assert!(
            resolve_src.contains("relDiff > 0.55f"),
            "solarius_sharc_resolve.hlsl missing reactive luminance-delta fast blend"
        );
        assert!(
            trace_src.contains("min(selMaxT - shadowBias, dist - 0.005f)"),
            "local-light shadow tMax must not double-subtract shadowBias"
        );

        for required in [
            "[numthreads(64, 1, 1)]",
            "SolariusCB.sharc_capacity",
            "SolariusCB.sharc_staging_slot",
            "SolariusCB.sharc_resolved_slot",
            "SolariusCB.sharc_ema_and_evict",
            "SOLARIUS_SHARC_INV_FIXED_SCALE",
            "SolariusCB.frame_index - res1.z",
        ] {
            assert!(
                resolve_src.contains(required),
                "solarius_sharc_resolve.hlsl missing required token {required:?}"
            );
        }
        assert!(
            !resolve_src.contains("Interlocked"),
            "solarius_sharc_resolve.hlsl should not need atomics (1 thread per slot)"
        );
    }

    #[test]
    fn solarius_target_format_probe_falls_back_cleanly() {
        use windows::Win32::Graphics::Dxgi::Common::*;

        let allow_all = |_| true;
        let deny_all = |_| false;

        assert_eq!(
            solarius_uav_format_for_gi(DXGI_FORMAT_R32_UINT.0 as u32, allow_all),
            Some((DXGI_FORMAT_R32_UINT, true))
        );
        assert_eq!(
            solarius_uav_format_for_gi(DXGI_FORMAT_R32_TYPELESS.0 as u32, allow_all),
            Some((DXGI_FORMAT_R32_UINT, true))
        );
        assert_eq!(
            solarius_uav_format_for_gi(DXGI_FORMAT_R11G11B10_FLOAT.0 as u32, allow_all),
            Some((DXGI_FORMAT_R11G11B10_FLOAT, false))
        );
        assert_eq!(
            solarius_uav_format_for_gi(DXGI_FORMAT_R16G16B16A16_FLOAT.0 as u32, allow_all),
            Some((DXGI_FORMAT_R16G16B16A16_FLOAT, false))
        );
        assert_eq!(
            solarius_uav_format_for_gi(DXGI_FORMAT_R16G16B16A16_TYPELESS.0 as u32, allow_all),
            Some((DXGI_FORMAT_R16G16B16A16_FLOAT, false))
        );
        assert_eq!(
            solarius_uav_format_for_gi(DXGI_FORMAT_R32G32B32A32_FLOAT.0 as u32, allow_all),
            Some((DXGI_FORMAT_R32G32B32A32_FLOAT, false))
        );
        assert_eq!(
            solarius_uav_format_for_gi(DXGI_FORMAT_R32G32B32A32_TYPELESS.0 as u32, allow_all),
            Some((DXGI_FORMAT_R32G32B32A32_FLOAT, false))
        );

        assert_eq!(
            solarius_uav_format_for_gi(DXGI_FORMAT_R32_UINT.0 as u32, deny_all),
            None
        );
        assert_eq!(
            solarius_uav_format_for_gi(DXGI_FORMAT_R11G11B10_FLOAT.0 as u32, deny_all),
            None
        );
        assert_eq!(
            solarius_uav_format_for_gi(DXGI_FORMAT_R16G16B16A16_TYPELESS.0 as u32, deny_all),
            None
        );
        assert_eq!(
            solarius_uav_format_for_gi(DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, allow_all),
            None
        );
        assert_eq!(
            solarius_uav_format_for_gi(DXGI_FORMAT_UNKNOWN.0 as u32, allow_all),
            None
        );
    }

    #[test]
    fn solarius_pool_resize_and_disable_clears_state() {
        let mut tracker = SolariusPoolTracker::new();
        assert!(!tracker.is_allocated());
        assert_eq!(tracker.dims(), None);
        assert_eq!(tracker.generation(), 0);

        assert!(tracker.ensure_for(2560, 1440));
        assert!(tracker.is_allocated());
        assert_eq!(tracker.dims(), Some((2560, 1440)));
        assert_eq!(tracker.generation(), 1);

        // Same dims is a no-op (no reallocation or generation bump).
        assert!(!tracker.ensure_for(2560, 1440));
        assert_eq!(tracker.generation(), 1);

        // DRS resize reallocates and bumps generation.
        assert!(tracker.ensure_for(1920, 1080));
        assert!(tracker.is_allocated());
        assert_eq!(tracker.dims(), Some((1920, 1080)));
        assert_eq!(tracker.generation(), 2);

        // Disabling releases pool state cleanly and clears dims.
        assert!(tracker.release());
        assert!(!tracker.is_allocated());
        assert_eq!(tracker.dims(), None);
        assert!(!tracker.release());

        // Re-enabling allocates a fresh generation.
        assert!(tracker.ensure_for(1920, 1080));
        assert!(tracker.is_allocated());
        assert_eq!(tracker.dims(), Some((1920, 1080)));
        assert_eq!(tracker.generation(), 3);
    }

    #[test]
    fn solarius_camera_delta_extraction_matches_prev_vp() {
        let delta = [3.25f32, -1.5, 4.75];
        // Synthetic reverse-Z perspective-like matrix where row0..2 map cur_pos -> (x, y, z, w)
        // with constant infinite-far z column (r0.z = r1.z = r2.z = 0) and w = z_cam.
        let r0 = [1.4, 0.2, 0.0, 0.1];
        let r1 = [-0.15, 2.3, 0.0, 0.05];
        let r2 = [0.05, -0.08, 0.0, 1.0];
        let r3 = [
            r0[0] * delta[0] + r1[0] * delta[1] + r2[0] * delta[2],
            r0[1] * delta[0] + r1[1] * delta[1] + r2[1] * delta[2],
            0.1,
            r0[3] * delta[0] + r1[3] * delta[1] + r2[3] * delta[2],
        ];
        let got = extract_camera_delta_from_prev_vp([r0, r1, r2, r3])
            .expect("invertible perspective prev_vp");
        for i in 0..3 {
            assert!(
                (got[i] - delta[i]).abs() < 1e-4,
                "axis {i}: got={} expected={}",
                got[i],
                delta[i]
            );
        }

        // Upper-left 3x3 orthographic/affine matrix (w column zero).
        let ortho = [
            [2.0, 0.5, 0.0, 0.0],
            [-0.25, 1.5, 0.1, 0.0],
            [0.0, 0.2, -1.25, 0.0],
            [
                2.0 * delta[0] - 0.25 * delta[1],
                0.5 * delta[0] + 1.5 * delta[1] + 0.2 * delta[2],
                0.1 * delta[1] - 1.25 * delta[2],
                1.0,
            ],
        ];
        let got_ortho = extract_camera_delta_from_prev_vp(ortho).expect("invertible ortho prev_vp");
        for i in 0..3 {
            assert!(
                (got_ortho[i] - delta[i]).abs() < 1e-4,
                "ortho axis {i}: got={} expected={}",
                got_ortho[i],
                delta[i]
            );
        }

        // Singular / zero / NaN matrices return None cleanly.
        assert_eq!(extract_camera_delta_from_prev_vp([[0.0; 4]; 4]), None);
        let mut nan_mat = [r0, r1, r2, r3];
        nan_mat[3][0] = f32::NAN;
        assert_eq!(extract_camera_delta_from_prev_vp(nan_mat), None);
    }

    #[test]
    fn solarius_zero_overhead_when_off() {
        let prev = mode();
        set_mode(SolariusMode::Off);
        assert!(!is_active());
        assert!(!is_requested());
        assert_eq!(status_text(), "");
        assert!(!SOLARIUS_GPU_ALLOCATED.load(Ordering::Relaxed));
        let tracker = SolariusPoolTracker::new();
        assert!(!tracker.is_allocated());
        set_mode(prev);
    }

    #[test]
    fn solarius_restir_spatial_dxil_1m_and_2m_valid_and_distinct() {
        assert_eq!(restir_spatial_dispatch_dims(0, 0), (0, 0, 1));
        assert_eq!(restir_spatial_dispatch_dims(2560, 1440), (320, 180, 1));
        assert_eq!(restir_spatial_dispatch_dims(1921, 1081), (241, 136, 1));

        assert!(SOLARIUS_RESTIR_SPATIAL_1M_DXIL.len() >= 20);
        assert!(SOLARIUS_RESTIR_SPATIAL_2M_DXIL.len() >= 20);
        assert_eq!(&SOLARIUS_RESTIR_SPATIAL_1M_DXIL[0..4], b"DXBC");
        assert_eq!(&SOLARIUS_RESTIR_SPATIAL_2M_DXIL[0..4], b"DXBC");
        assert!(
            SOLARIUS_RESTIR_SPATIAL_1M_DXIL[4..20]
                .iter()
                .any(|&b| b != 0)
        );
        assert!(
            SOLARIUS_RESTIR_SPATIAL_2M_DXIL[4..20]
                .iter()
                .any(|&b| b != 0)
        );
        assert_ne!(
            SOLARIUS_RESTIR_SPATIAL_1M_DXIL,
            SOLARIUS_RESTIR_SPATIAL_2M_DXIL
        );
        assert_eq!(
            select_restir_spatial_dxil(1_000_000),
            SOLARIUS_RESTIR_SPATIAL_1M_DXIL
        );
        assert_eq!(
            select_restir_spatial_dxil(999_999),
            SOLARIUS_RESTIR_SPATIAL_1M_DXIL
        );
        assert_eq!(
            select_restir_spatial_dxil(2_097_152),
            SOLARIUS_RESTIR_SPATIAL_2M_DXIL
        );
        assert_eq!(
            select_restir_spatial_dxil(1_000_001),
            SOLARIUS_RESTIR_SPATIAL_2M_DXIL
        );

        let shader_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("shaders")
            .join("solarius")
            .join("solarius_restir_spatial.hlsl");
        let src = std::fs::read_to_string(&shader_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", shader_path.display()));
        for forbidden in ["999999", "606782", "606783", "[WaveSize", "select("] {
            assert!(
                !src.contains(forbidden),
                "solarius_restir_spatial.hlsl must not contain {forbidden:?}"
            );
        }
        for required in [
            "[numthreads(8, 8, 1)]",
            "uint rowStride = SolariusCB.dims.x > 0u ? SolariusCB.dims.x : activeDims.x;",
            "TraceRayInline",
            "SOLARIUS_BOUNCE_INSTANCE_MASK",
            "SOLARIUS_BOUNCE_RAY_FLAGS",
            "SOLARIUS_FLAG_HAS_FAR_TLAS",
            "SOLARIUS_RESERVOIR_FLAG_SKY_MISS",
            "SOLARIUS_RESERVOIR_FLAG_DEBUG",
            "SolariusAcceptCandidate",
            "SolariusMedian9",
            "SolariusEvalSampleShift",
            "SolariusSampleVisible",
            "SolariusAccumSpatialTap",
            "SolariusStoreOutGi",
            "SolariusPackRgb9e5",
            "RWTexture2D<uint>",
            "RWTexture2D<float4>",
            "SolariusIGN(pix, SolariusCB.frame_index)",
            "SolariusStoreReservoir(fbBuf, centerIdx, fbRes);",
            "SolariusStoreEmptyReservoir(fbBuf, centerIdx);",
            "SOLARIUS_SPATIAL_FEEDBACK_MAX_M",
            "SOLARIUS_SPATIAL_FEEDBACK_MAX_W",
        ] {
            assert!(
                src.contains(required),
                "solarius_restir_spatial.hlsl missing required token {required:?}"
            );
        }
    }

    #[test]
    fn solarius_gi_barrier_layouts_never_exit_to_undefined() {
        let generic_read = D3D12_BARRIER_LAYOUT_GENERIC_READ.0 as u32;
        assert_eq!(
            resolve_gi_barrier_layouts(None),
            (LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE)
        );
        assert_eq!(
            resolve_gi_barrier_layouts(Some(LAYOUT_UNDEFINED)),
            (LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE)
        );
        assert_eq!(
            resolve_gi_barrier_layouts(Some(LAYOUT_SHADER_RESOURCE)),
            (LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE)
        );
        assert_eq!(
            resolve_gi_barrier_layouts(Some(generic_read)),
            (generic_read, generic_read)
        );
        assert_eq!(
            resolve_gi_barrier_layouts(Some(LAYOUT_UNORDERED_ACCESS)),
            (LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS)
        );
    }

    #[test]
    fn solarius_captured_slot_validates_own_list_id_on_carryover() {
        let dyn_from_list_a = Some(CapturedSlot {
            slot: 700_000,
            byte_base: 0,
            list_id: 100,
            res: None,
            tex: None,
            is_dynamic_non_heapview: true,
        });
        let non_dyn_from_list_a = Some(CapturedSlot {
            slot: 42,
            byte_base: 16,
            list_id: 100,
            res: None,
            tex: None,
            is_dynamic_non_heapview: false,
        });

        // Simulate TRACE_RAYS_HASH on list 200 carrying over hit_secondary captured on list 100.
        let carried_hits = CapturedHits {
            seen_frame: 1,
            heap_id: 1,
            hit_table0_base: 0,
            hit_records_off: 0x260,
            hit_records: Some(CapturedSlot {
                slot: 700_001,
                byte_base: 0,
                list_id: 200,
                res: None,
                tex: None,
                is_dynamic_non_heapview: true,
            }),
            hit_secondary: dyn_from_list_a,
            near_tlas_title: None,
            far_tlas_title: None,
        };

        assert!(usable_captured_slot(&carried_hits.hit_records, 200).is_some());
        assert!(usable_captured_slot(&carried_hits.hit_secondary, 200).is_none());
        assert!(usable_captured_slot(&carried_hits.hit_secondary, 100).is_some());
        assert!(usable_captured_slot(&non_dyn_from_list_a, 200).is_some());
    }

    #[test]
    fn solarius_capture_preserves_tlas_when_binned_shader_follows_trace_rays() {
        let trace_hits = merge_captured_hits(
            None,
            42,
            7,
            TRACE_RAYS_HASH,
            0x260,
            Some(CapturedSlot {
                slot: 100,
                byte_base: 0,
                list_id: 1,
                res: None,
                tex: None,
                is_dynamic_non_heapview: false,
            }),
            None,
            Some(0x1000_0000),
            Some(0x2000_0000),
        );
        // Binned RT shader (`511b165e`) runs after `f22a76fc` with no TLAS bindings.
        let binned_hits = merge_captured_hits(
            Some(&trace_hits),
            42,
            7,
            "511b165e8c6f13f1",
            0x480,
            Some(CapturedSlot {
                slot: 101,
                byte_base: 0,
                list_id: 1,
                res: None,
                tex: None,
                is_dynamic_non_heapview: false,
            }),
            Some(CapturedSlot {
                slot: 102,
                byte_base: 0,
                list_id: 1,
                res: None,
                tex: None,
                is_dynamic_non_heapview: false,
            }),
            None,
            None,
        );
        assert_eq!(binned_hits.near_tlas_title, Some(0x1000_0000));
        assert_eq!(binned_hits.far_tlas_title, Some(0x2000_0000));
        assert_eq!(binned_hits.hit_records_off, 0x480);
        assert!(binned_hits.hit_secondary.is_some());
    }

    #[test]
    fn solarius_capture_preserves_persistent_hit_records_over_dynamic_slot() {
        let persistent_rec = CapturedSlot {
            slot: 200,
            byte_base: 0,
            list_id: 10,
            res: None,
            tex: None,
            is_dynamic_non_heapview: false,
        };
        let persistent_sec = CapturedSlot {
            slot: 201,
            byte_base: 0,
            list_id: 10,
            res: None,
            tex: None,
            is_dynamic_non_heapview: false,
        };
        let first = merge_captured_hits(
            None,
            50,
            3,
            "511b165e8c6f13f1",
            0x480,
            Some(persistent_rec),
            Some(persistent_sec),
            Some(0x1000),
            None,
        );
        // Incoming dynamic list-scoped slot from a different list must not clobber persistent slots.
        let dynamic_rec = CapturedSlot {
            slot: 900_000,
            byte_base: 0,
            list_id: 11,
            res: None,
            tex: None,
            is_dynamic_non_heapview: true,
        };
        let dynamic_sec = CapturedSlot {
            slot: 900_001,
            byte_base: 0,
            list_id: 11,
            res: None,
            tex: None,
            is_dynamic_non_heapview: true,
        };
        let merged = merge_captured_hits(
            Some(&first),
            50,
            3,
            "4a55d212cc63c4ad",
            0x480,
            Some(dynamic_rec),
            Some(dynamic_sec),
            None,
            None,
        );
        assert_eq!(merged.hit_records.as_ref().map(|s| s.slot), Some(200));
        assert_eq!(merged.hit_secondary.as_ref().map(|s| s.slot), Some(201));
    }

    #[test]
    fn solarius_temporal_history_requires_consecutive_frame() {
        assert!(!temporal_history_usable(false, None, 0));
        assert!(!temporal_history_usable(false, Some(9), 10));
        assert!(!temporal_history_usable(true, None, 10));
        // Consecutive guest frame: valid.
        assert!(temporal_history_usable(true, Some(9), 10));
        assert!(temporal_history_usable(true, Some(0), 1));
        // Same-frame duplicate #5046 dispatch: invalid (prevents self-bleed).
        assert!(!temporal_history_usable(true, Some(10), 10));
        // Skipped frame(s) (pause/menu/cutscene/teleport): invalid.
        assert!(!temporal_history_usable(true, Some(10), 12));
        // Out-of-order / wrapped / u64::MAX boundary: invalid.
        assert!(!temporal_history_usable(true, Some(10), 9));
        assert!(!temporal_history_usable(true, Some(u64::MAX), u64::MAX));
    }

    #[test]
    fn solarius_median9_network_exact_on_all_512_binary_inputs() {
        let shader_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("shaders")
            .join("solarius")
            .join("solarius_restir_spatial.hlsl");
        let src = std::fs::read_to_string(&shader_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", shader_path.display()));
        let fn_start = src
            .find("float SolariusMedian9(")
            .expect("SolariusMedian9 definition missing");
        let fn_body = &src[fn_start..];
        let fn_end = fn_body
            .find('}')
            .expect("SolariusMedian9 closing brace missing");
        let body = &fn_body[..fn_end];

        let mut pairs: Vec<(usize, usize)> = Vec::new();
        let needle = "SolariusCompareSwap(v";
        let mut cursor = body;
        while let Some(pos) = cursor.find(needle) {
            let rest = &cursor[pos + needle.len()..];
            let a = rest.as_bytes()[0].checked_sub(b'0').expect("wire a digit") as usize;
            let comma = rest.find(", v").expect("expected ', v' in CompareSwap");
            let b = rest.as_bytes()[comma + 3]
                .checked_sub(b'0')
                .expect("wire b digit") as usize;
            assert!(a < 9 && b < 9 && a != b, "invalid wire pair ({a}, {b})");
            pairs.push((a, b));
            cursor = &rest[comma + 4..];
        }
        assert_eq!(
            pairs.len(),
            25,
            "expected exact 25-comparator 9-wire sorting network"
        );

        // Zero-one principle: exact on all 512 0-1 inputs guarantees exact sort on all real floats.
        for mask in 0u16..512 {
            let mut v = [0u8; 9];
            for (i, slot) in v.iter_mut().enumerate() {
                *slot = ((mask >> i) & 1) as u8;
            }
            let mut expected = v;
            expected.sort_unstable();
            for &(a, b) in &pairs {
                if v[a] > v[b] {
                    v.swap(a, b);
                }
            }
            assert_eq!(
                v, expected,
                "SolariusMedian9 failed full sort on mask={mask:#011b}: got={v:?} expected={expected:?}"
            );
            assert_eq!(v[4], expected[4], "median v4 mismatch on mask={mask:#011b}");
            assert_eq!(
                v[6], expected[6],
                "upper-quartile v6 mismatch on mask={mask:#011b}"
            );
        }
    }

    #[test]
    fn solarius_dominant_plus_ris_estimator_is_exact_and_unbiased() {
        // Mirrors the exact Bounce-0 dominant-light + streaming rest-RIS split in
        // `SolariusEvalDirectNee` and proves E[dom + sel * (wSum / selW)] == sum_i (vis_i * c_i)
        // across ascending, descending, single-light, duplicate-max, and dense light orders.
        fn eval_exact_expectation(lights: &[(f64, bool)]) -> (f64, f64) {
            let mut has_dom = false;
            let mut dom_w = 0.0f64;
            let mut dom_vis = false;
            let mut rest: Vec<(f64, bool)> = Vec::new();

            for &(w, vis) in lights {
                if w <= 0.0 || w.is_nan() {
                    continue;
                }
                if !has_dom {
                    has_dom = true;
                    dom_w = w;
                    dom_vis = vis;
                } else if w > dom_w {
                    rest.push((dom_w, dom_vis));
                    dom_w = w;
                    dom_vis = vis;
                } else {
                    rest.push((w, vis));
                }
            }

            let true_sum: f64 = lights.iter().filter(|(_, v)| *v).map(|(w, _)| *w).sum();
            let mut expected = if has_dom && dom_vis { dom_w } else { 0.0 };
            let w_sum: f64 = rest.iter().map(|(w, _)| *w).sum();
            if w_sum > 0.0 {
                // Streaming 1-candidate RIS selects element i with exact probability w_i / w_sum.
                for &(w_i, vis_i) in &rest {
                    if vis_i {
                        let p_i = w_i / w_sum;
                        expected += p_i * (w_i * (w_sum / w_i));
                    }
                }
            }
            (true_sum, expected)
        }

        let cases: &[&[(f64, bool)]] = &[
            &[],
            &[(4.5, true)],
            &[(4.5, false)],
            &[(1.0, true), (8.0, true)],
            &[(8.0, true), (1.0, false)],
            &[
                (1.0, true),
                (2.0, false),
                (5.0, true),
                (12.0, true),
                (20.0, false),
            ],
            &[
                (20.0, true),
                (12.0, false),
                (5.0, true),
                (2.0, true),
                (1.0, false),
            ],
            &[(7.0, true), (7.0, false), (7.0, true), (3.0, true)],
            &[
                (0.5, true),
                (4.2, false),
                (1.7, true),
                (9.8, true),
                (2.3, true),
                (0.9, false),
                (6.1, true),
                (3.4, false),
            ],
        ];
        for (idx, lights) in cases.iter().enumerate() {
            let (truth, est) = eval_exact_expectation(lights);
            assert!(
                (truth - est).abs() < 1e-12,
                "case {idx}: dominant+RIS estimator biased: truth={truth} est={est}"
            );
        }
    }
}
