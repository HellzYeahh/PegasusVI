//! Selective far-cascade raster sun-shadow staggering under Full RT directional shadows.
//!
//! When `rt_directional_shadows = on`, RAGE still rasterizes distant directional
//! sun-shadow cascades into its vertical 4-cascade depth atlas (`W x 4W`, e.g.
//! `1024x4096` or `2048x8192`, `R16_TYPELESS` / `D16_UNORM`) every frame even
//! though near cascades are handled by ray-traced sun shadows.
//!
//! This module temporally staggers only far Cascades **2 (`1/3` frames)** and
//! **3 (`1/4` frames)** while keeping Cascades **0 & 1** at `1/1` every frame:
//! - Converts the atlas's full-texture `ClearDepthStencilView` into coalesced
//!   partial `RECT` clears covering only refreshed cascades, keeping skipped
//!   far-cascade depth slices resident in VRAM.
//! - Skips raster/mesh/indirect shadow draws whose viewport falls strictly
//!   inside a skipped far cascade band (`y in [2W, 3W)` or `[3W, 4W)`).
//! - Disabled by default (full-rate `1/1` Cascade 0/1/2/3 shadow maps for console visual
//!   parity and flat frame pacing); opt in explicitly with `PEGASUS_OPT_CSM_STAGGER=1`.
//! - Immediately forces a full `1/1` refresh of all 4 cascades whenever:
//!   - `rt_directional_shadows` is OFF (strict auto-passthrough) or
//!     `PEGASUS_OPT_CSM_STAGGER` is not opted in;
//!   - the camera cuts, teleports, moves faster than a sub-texel threshold,
//!     rotates noticeably, changes FOV, or camera telemetry is unavailable;
//!   - the directional-light sun basis CBV changes angle;
//!   - shadow settings change or a new CSM atlas is allocated / warming up.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, Once};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_VIEWPORT, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT,
    DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R24G8_TYPELESS,
    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
};

use crate::dlssfg::Camera;

/// All four CSM cascades active (`bits 0..=3`).
pub(crate) const MASK_ALL: u8 = 0b1111;
/// Minimum single-cascade width (pixels) for a RAGE directional CSM atlas (`1024x4096`+).
const MIN_CASCADE_WIDTH: u32 = 1024;
/// Maximum tracked `W x 4W` depth atlases simultaneously (main + secondary/alpha CSM).
const MAX_ATLASES: usize = 4;
/// Warm-up frames required for every newly seen atlas before any cascade may stagger.
const ATLAS_WARMUP_FRAMES: u32 = 4;
/// Extra full-refresh frames forced on invalidation so both double-buffered state and
/// temporal consumers see freshly rasterized depth across all 4 cascades.
const INVALIDATE_FULL_FRAMES: u32 = 2;

/// Camera translation delta (meters/frame) above which all 4 cascades refresh immediately.
/// Kept smaller than a single Cascade 2 texel (~15 cm at 2048px) so far shadows never slide.
const CAM_POS_DELTA_MAX_SQ: f64 = 0.15 * 0.15;
/// Camera orientation axis cosine threshold (~2.0 deg/frame).
const CAM_AXIS_DOT_MIN: f64 = 0.9994;
/// Vertical FOV delta threshold (degrees).
const CAM_FOV_DELTA_MAX: f32 = 0.5;
/// Directional-light sun basis cosine threshold (~0.18 deg change).
const SUN_DIR_DOT_MIN: f64 = 0.999995;

/// Whether `rt_directional_shadows` is currently ON in the active title settings block.
static RT_DIRECTIONAL_SHADOWS: AtomicBool = AtomicBool::new(false);
/// Fast-path gate read on every graphics draw: true only when enabled, RT sun shadows
/// are active, at least one warm CSM atlas is tracked, and the current frame skips C2 or C3.
static MAY_SKIP_DRAWS: AtomicBool = AtomicBool::new(false);
/// Current frame's global active cascade bitmask (`bits 0..=3`).
static CURRENT_FRAME_MASK: AtomicU8 = AtomicU8::new(MASK_ALL);

static SKIPPED_DRAWS_C2: AtomicU64 = AtomicU64::new(0);
static SKIPPED_DRAWS_C3: AtomicU64 = AtomicU64::new(0);
static SKIPPED_CLEAR_SLICES: AtomicU64 = AtomicU64::new(0);
static FULL_REFRESH_FRAMES: AtomicU64 = AtomicU64::new(0);
static STAGGERED_FRAMES: AtomicU64 = AtomicU64::new(0);
static INVALIDATIONS_CAMERA: AtomicU64 = AtomicU64::new(0);
static INVALIDATIONS_SUN: AtomicU64 = AtomicU64::new(0);
static INVALIDATIONS_SETTINGS: AtomicU64 = AtomicU64::new(0);

static LOGGED_ACTIVE: Once = Once::new();

#[derive(Clone, Copy, Debug)]
struct CameraPose {
    right: [f64; 3],
    up: [f64; 3],
    back: [f64; 3],
    pos: [f64; 3],
    fov_deg: f32,
}

impl CameraPose {
    fn from_camera(cam: &Camera) -> Option<Self> {
        let m = cam.matrix;
        let row = |r: usize| [f64::from(m[r][0]), f64::from(m[r][1]), f64::from(m[r][2])];
        let (right, up, back, pos) = (row(0), row(1), row(2), row(3));
        if ![right, up, back, pos]
            .iter()
            .flatten()
            .all(|v| v.is_finite())
            || !cam.fov_degrees.is_finite()
        {
            return None;
        }
        let len_sq = |v: [f64; 3]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if (len_sq(right) - 1.0).abs() > 0.05
            || (len_sq(up) - 1.0).abs() > 0.05
            || (len_sq(back) - 1.0).abs() > 0.05
        {
            return None;
        }
        Some(Self {
            right,
            up,
            back,
            pos,
            fov_deg: cam.fov_degrees,
        })
    }

    fn moved_significantly(&self, prev: &Self) -> bool {
        let dx = self.pos[0] - prev.pos[0];
        let dy = self.pos[1] - prev.pos[1];
        let dz = self.pos[2] - prev.pos[2];
        if dx * dx + dy * dy + dz * dz > CAM_POS_DELTA_MAX_SQ {
            return true;
        }
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        if dot(self.back, prev.back) < CAM_AXIS_DOT_MIN
            || dot(self.right, prev.right) < CAM_AXIS_DOT_MIN
            || dot(self.up, prev.up) < CAM_AXIS_DOT_MIN
        {
            return true;
        }
        (self.fov_deg - prev.fov_deg).abs() > CAM_FOV_DELTA_MAX
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct AtlasSlot {
    resource: usize,
    width: u32,
    warm_frames: u32,
    last_frame: u64,
    /// Exact active-cascade mask applied by `clear_dsv` for `last_frame`.
    /// Both `clear_dsv` and `should_skip_draw` read this same value so cleared
    /// slices and drawn slices can never disagree within a frame.
    frame_mask: u8,
}

#[derive(Debug)]
struct StaggerState {
    frame_idx: u64,
    stagger_tick: u64,
    force_full_frames: u32,
    frame_mask: u8,
    prev_cam: Option<CameraPose>,
    sun_checked_frame: u64,
    prev_sun_dir: Option<[f64; 3]>,
    atlases: [AtlasSlot; MAX_ATLASES],
    next_evict: usize,
}

impl Default for StaggerState {
    fn default() -> Self {
        Self {
            frame_idx: 0,
            stagger_tick: 0,
            force_full_frames: ATLAS_WARMUP_FRAMES,
            frame_mask: MASK_ALL,
            prev_cam: None,
            sun_checked_frame: u64::MAX,
            prev_sun_dir: None,
            atlases: [AtlasSlot::default(); MAX_ATLASES],
            next_evict: 0,
        }
    }
}

static STATE: Mutex<StaggerState> = Mutex::new(StaggerState {
    frame_idx: 0,
    stagger_tick: 0,
    force_full_frames: ATLAS_WARMUP_FRAMES,
    frame_mask: MASK_ALL,
    prev_cam: None,
    sun_checked_frame: u64::MAX,
    prev_sun_dir: None,
    atlases: [AtlasSlot {
        resource: 0,
        width: 0,
        warm_frames: 0,
        last_frame: 0,
        frame_mask: MASK_ALL,
    }; MAX_ATLASES],
    next_evict: 0,
});

fn lock_state() -> std::sync::MutexGuard<'static, StaggerState> {
    STATE.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// Coalesced clear instruction for `ClearDepthStencilView`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ClearPlan {
    /// Not a staggered CSM clear, or all 4 cascades refresh this frame.
    Full,
    /// Clear only the active cascade rectangles (1 or 2 `RECT`s), preserving
    /// skipped Cascade 2 / Cascade 3 slices resident in VRAM.
    Partial { rects: [RECT; 2], count: usize },
}

/// Whether the optimization flag and `rt_directional_shadows = on` are both active.
#[inline]
pub fn enabled() -> bool {
    crate::perf_flags::opt_csm_stagger() && RT_DIRECTIONAL_SHADOWS.load(Ordering::Acquire)
}

/// Ultra-cheap per-draw fast-path gate (1 `Relaxed` atomic load when inactive).
#[inline]
pub(crate) fn may_skip_draws() -> bool {
    MAY_SKIP_DRAWS.load(Ordering::Relaxed)
}

/// Updates whether the title's `rt_directional_shadows` setting is currently ON.
/// Automatically forces a clean full-refresh transition on state change.
pub fn set_rt_directional_shadows(on: bool) {
    let prev = RT_DIRECTIONAL_SHADOWS.swap(on, Ordering::AcqRel);
    if prev != on {
        let mut st = lock_state();
        st.force_full_frames = st.force_full_frames.max(ATLAS_WARMUP_FRAMES);
        st.frame_mask = MASK_ALL;
        for slot in &mut st.atlases {
            slot.frame_mask = MASK_ALL;
        }
        CURRENT_FRAME_MASK.store(MASK_ALL, Ordering::Release);
        MAY_SKIP_DRAWS.store(false, Ordering::Release);
        tracing::info!(
            rt_directional_shadows = on,
            opt_enabled = crate::perf_flags::opt_csm_stagger(),
            "csm_stagger: rt_directional_shadows state updated"
        );
    }
}

/// Forces an immediate full `1/1` refresh of all 4 cascades (e.g. shadow setting reset).
pub fn invalidate() {
    INVALIDATIONS_SETTINGS.fetch_add(1, Ordering::Relaxed);
    let mut st = lock_state();
    st.force_full_frames = st.force_full_frames.max(INVALIDATE_FULL_FRAMES);
    st.frame_mask = MASK_ALL;
    for slot in &mut st.atlases {
        slot.frame_mask = MASK_ALL;
    }
    CURRENT_FRAME_MASK.store(MASK_ALL, Ordering::Release);
    MAY_SKIP_DRAWS.store(false, Ordering::Release);
}

/// Pure cadence function for unit testing and frame scheduling:
/// - Cascade 0 & 1: always `1/1`
/// - Cascade 2: `1/3` (`tick % 3 == 0`)
/// - Cascade 3: `1/4` (`tick % 4 == 0`)
#[inline]
pub(crate) fn mask_for_tick(tick: u64) -> u8 {
    let c2 = u8::from(tick.is_multiple_of(3));
    let c3 = u8::from(tick.is_multiple_of(4));
    0b0011 | (c2 << 2) | (c3 << 3)
}

/// Coalesces active cascade bits (`0..=3`) into minimal non-overlapping `RECT`s
/// for a vertical `width x (4 * width)` CSM atlas.
pub(crate) fn clear_rects_for_mask(width: u32, active_mask: u8) -> ClearPlan {
    let mask = active_mask & MASK_ALL;
    if mask == MASK_ALL {
        return ClearPlan::Full;
    }
    let w = width as i32;
    let mut rects = [RECT::default(); 2];
    let mut count = 0usize;
    let mut k = 0usize;
    while k < 4 {
        if (mask & (1u8 << k)) != 0 {
            let start = k;
            while k < 4 && (mask & (1u8 << k)) != 0 {
                k += 1;
            }
            if count < rects.len() {
                rects[count] = RECT {
                    left: 0,
                    top: (start as i32) * w,
                    right: w,
                    bottom: (k as i32) * w,
                };
                count += 1;
            }
        } else {
            k += 1;
        }
    }
    if count == 0 {
        ClearPlan::Full
    } else {
        ClearPlan::Partial { rects, count }
    }
}

/// Advances the per-frame stagger decision at origin frame start (`frame.rs`),
/// reading the live camera pose once per frame before command lists record.
pub(crate) fn begin_frame(frame_idx: u64) {
    if !enabled() {
        CURRENT_FRAME_MASK.store(MASK_ALL, Ordering::Release);
        MAY_SKIP_DRAWS.store(false, Ordering::Release);
        return;
    }
    let cam_pose = crate::dlssfg::read_camera().and_then(|c| CameraPose::from_camera(&c));
    let mut st = lock_state();
    let mask = advance_frame_locked(&mut st, frame_idx, cam_pose);
    let any_warm = st
        .atlases
        .iter()
        .any(|s| s.resource != 0 && s.warm_frames >= ATLAS_WARMUP_FRAMES);
    CURRENT_FRAME_MASK.store(mask, Ordering::Release);
    MAY_SKIP_DRAWS.store(mask != MASK_ALL && any_warm, Ordering::Release);
}

fn advance_frame_locked(st: &mut StaggerState, frame_idx: u64, cam_pose: Option<CameraPose>) -> u8 {
    if st.frame_idx == frame_idx && frame_idx != 0 {
        return st.frame_mask;
    }
    st.frame_idx = frame_idx;

    match (cam_pose, st.prev_cam) {
        (None, _) => {
            // Camera hook unavailable: stay 100% full-refresh.
            st.force_full_frames = st.force_full_frames.max(INVALIDATE_FULL_FRAMES);
            st.prev_cam = None;
        }
        (Some(cur), None) => {
            st.prev_cam = Some(cur);
            st.force_full_frames = st.force_full_frames.max(ATLAS_WARMUP_FRAMES);
        }
        (Some(cur), Some(prev)) => {
            if cur.moved_significantly(&prev) {
                st.force_full_frames = st.force_full_frames.max(INVALIDATE_FULL_FRAMES);
                INVALIDATIONS_CAMERA.fetch_add(1, Ordering::Relaxed);
            }
            st.prev_cam = Some(cur);
        }
    }

    let mask = if st.force_full_frames > 0 {
        st.force_full_frames -= 1;
        st.stagger_tick = 0;
        FULL_REFRESH_FRAMES.fetch_add(1, Ordering::Relaxed);
        MASK_ALL
    } else {
        st.stagger_tick = st.stagger_tick.wrapping_add(1);
        let m = mask_for_tick(st.stagger_tick);
        if m == MASK_ALL {
            FULL_REFRESH_FRAMES.fetch_add(1, Ordering::Relaxed);
        } else {
            STAGGERED_FRAMES.fetch_add(1, Ordering::Relaxed);
        }
        m
    };
    st.frame_mask = mask;
    // Propagate the frame mask to warm tracked atlases so multi-threaded draw
    // recording always agrees with `plan_clear` even if lists record out-of-order.
    for slot in &mut st.atlases {
        if slot.resource != 0 {
            slot.frame_mask = if slot.warm_frames >= ATLAS_WARMUP_FRAMES {
                mask
            } else {
                MASK_ALL
            };
        }
    }
    mask
}

/// Whether `format` is a depth or depth-typeless DXGI format used by CSM depth atlases.
#[inline]
fn is_depth_format(format: DXGI_FORMAT) -> bool {
    matches!(
        format,
        DXGI_FORMAT_R16_TYPELESS
            | DXGI_FORMAT_D16_UNORM
            | DXGI_FORMAT_R32_TYPELESS
            | DXGI_FORMAT_D32_FLOAT
            | DXGI_FORMAT_R24G8_TYPELESS
            | DXGI_FORMAT_D24_UNORM_S8_UINT
            | DXGI_FORMAT_R32G8X24_TYPELESS
            | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
    )
}

/// Checks if a `ClearDepthStencilView` with `rects == None` targets a vertical
/// 4-cascade CSM depth atlas (`W x 4W`, `W >= 1024`) and returns either a full
/// clear or coalesced partial rects covering only refreshed cascades.
pub(crate) fn plan_clear(resource: usize, texture: &ID3D12Resource) -> ClearPlan {
    if !enabled() || resource == 0 {
        return ClearPlan::Full;
    }
    // SAFETY: `texture` is a live host D3D12 resource.
    let desc = unsafe { texture.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.SampleDesc.Count != 1
        || desc.DepthOrArraySize != 1
        || desc.Width < u64::from(MIN_CASCADE_WIDTH)
        || desc.Width > 8192
        || desc.Height != (desc.Width as u32).saturating_mul(4)
        || !is_depth_format(desc.Format)
    {
        return ClearPlan::Full;
    }
    let width = desc.Width as u32;
    if crate::diag_snapshot::is_recording()
        && let Some(copy) = crate::resource::host_copy_made(resource as crate::object::This)
    {
        crate::diag_snapshot::targets::note_csm_atlas(copy);
    }
    let frame_idx = crate::frame::frame_index();
    let mut st = lock_state();

    // Find or allocate slot for `(resource, width)`.
    let slot_idx = if let Some(idx) = st.atlases.iter().position(|s| s.resource == resource) {
        if st.atlases[idx].width != width {
            st.atlases[idx] = AtlasSlot {
                resource,
                width,
                warm_frames: 0,
                last_frame: 0,
                frame_mask: MASK_ALL,
            };
        }
        idx
    } else {
        let idx = st
            .atlases
            .iter()
            .position(|s| s.resource == 0)
            .unwrap_or_else(|| {
                let evict = st.next_evict % MAX_ATLASES;
                st.next_evict = st.next_evict.wrapping_add(1);
                evict
            });
        st.atlases[idx] = AtlasSlot {
            resource,
            width,
            warm_frames: 0,
            last_frame: 0,
            frame_mask: MASK_ALL,
        };
        idx
    };

    let mask_for_frame = st.frame_mask;
    let slot = &mut st.atlases[slot_idx];
    let mask = if slot.warm_frames < ATLAS_WARMUP_FRAMES {
        if slot.last_frame != frame_idx || frame_idx == 0 {
            slot.warm_frames = slot.warm_frames.saturating_add(1);
            slot.last_frame = frame_idx;
        }
        slot.frame_mask = MASK_ALL;
        MASK_ALL
    } else {
        slot.last_frame = frame_idx;
        slot.frame_mask = mask_for_frame;
        mask_for_frame
    };

    if mask != MASK_ALL {
        LOGGED_ACTIVE.call_once(|| {
            tracing::info!(
                resource = format_args!("{resource:#x}"),
                width,
                height = width * 4,
                "csm_stagger: active on directional CSM atlas (C2=1/3, C3=1/4; C0/C1=1/1)"
            );
        });
        let skipped_slices = u64::from((MASK_ALL ^ mask).count_ones());
        SKIPPED_CLEAR_SLICES.fetch_add(skipped_slices, Ordering::Relaxed);
        MAY_SKIP_DRAWS.store(true, Ordering::Release);
    }

    clear_rects_for_mask(width, mask)
}

/// Maps a viewport on a vertical `width x (4 * width)` CSM atlas to its cascade
/// index (`0..=3`) if the viewport lies strictly inside one cascade band.
pub(crate) fn cascade_for_viewport(
    width: u32,
    vp: &D3D12_VIEWPORT,
    scissor: Option<&RECT>,
) -> Option<u8> {
    if width < MIN_CASCADE_WIDTH || !vp.TopLeftY.is_finite() || !vp.Height.is_finite() {
        return None;
    }
    if vp.Width <= 0.0 || vp.Height <= 0.0 {
        return None;
    }
    let w = f32::from_bits((width as f32).to_bits());
    if vp.TopLeftY < -0.5 || vp.TopLeftY + vp.Height > 4.0 * w + 0.5 {
        return None;
    }
    let k = (vp.TopLeftY.max(0.0) / w).floor() as u32;
    if k >= 4 {
        return None;
    }
    let band_top = (k as f32) * w;
    let band_bottom = ((k + 1) as f32) * w;
    if vp.TopLeftY < band_top - 0.5 || vp.TopLeftY + vp.Height > band_bottom + 0.5 {
        return None;
    }
    // If a scissor is bound, verify it does not somehow span outside this cascade's
    // vertical band when clipping (if scissor is wider than viewport, hardware still
    // clips to viewport, so only guard against degenerate negative/empty scissors).
    if let Some(sc) = scissor
        && (sc.right <= sc.left || sc.bottom <= sc.top)
    {
        return None;
    }
    Some(k as u8)
}

/// Checks if the directional-light basis vector in the pass CBV rotated beyond
/// [`SUN_DIR_DOT_MIN`], arming an immediate full refresh for the next frame.
fn check_sun_direction(st: &mut StaggerState, sun_dir: [f32; 3]) {
    let x = f64::from(sun_dir[0]);
    let y = f64::from(sun_dir[1]);
    let z = f64::from(sun_dir[2]);
    let len_sq = x * x + y * y + z * z;
    if !len_sq.is_finite() || len_sq < 0.25 || len_sq > 4.0 {
        return;
    }
    let inv_len = len_sq.sqrt().recip();
    let unit = [x * inv_len, y * inv_len, z * inv_len];
    if let Some(prev) = st.prev_sun_dir {
        let dot = prev[0] * unit[0] + prev[1] * unit[1] + prev[2] * unit[2];
        if dot < SUN_DIR_DOT_MIN {
            st.force_full_frames = st.force_full_frames.max(INVALIDATE_FULL_FRAMES);
            INVALIDATIONS_SUN.fetch_add(1, Ordering::Relaxed);
        }
    }
    st.prev_sun_dir = Some(unit);
}

/// Inspects a graphics root descriptor table (`s1`) for RAGE's directional-light
/// pass CBV (`Constant(addr, 480 | 656)`) and reads its leading 3-float direction
/// vector safely from committed title memory.
fn peek_sun_cbv_from_table(table_handle: u64) -> Option<[f32; 3]> {
    if table_handle == 0 {
        return None;
    }
    // RAGE packs per-view CBVs within the first 8 slots (stride 32 bytes/slot) of s1.
    for slot in 0u64..8 {
        let addr = table_handle.wrapping_add(slot * 32);
        let Some(view) = crate::descriptor::view(addr) else {
            continue;
        };
        if let crate::descriptor::View::Constant(address, size) = view
            && (size == 480 || size == 656)
            && address != 0
        {
            let ptr = address as *const u8;
            if crate::texture::committed(ptr, 16) {
                // SAFETY: verified committed 16-byte range in title memory.
                let vec = unsafe { (ptr as *const [f32; 4]).read_unaligned() };
                if vec[0].is_finite() && vec[1].is_finite() && vec[2].is_finite() {
                    return Some([vec[0], vec[1], vec[2]]);
                }
            }
        }
    }
    None
}

/// Returns `true` if a depth-only draw targeting `depth_resource` with `viewport`
/// falls strictly inside a skipped far cascade (`k == 2` or `k == 3`) this frame.
pub(crate) fn should_skip_draw(
    depth_resource: usize,
    viewport: &D3D12_VIEWPORT,
    scissor: Option<&RECT>,
    graphics_table_1: Option<u64>,
) -> bool {
    if !may_skip_draws() || depth_resource == 0 {
        return false;
    }
    let mut st = lock_state();
    let Some(slot) = st
        .atlases
        .iter()
        .copied()
        .find(|s| s.resource == depth_resource)
    else {
        return false;
    };
    let Some(cascade) = cascade_for_viewport(slot.width, viewport, scissor) else {
        return false;
    };
    if cascade < 2 {
        return false;
    }
    // Sample the directional-light CBV once per frame on far-cascade draws so
    // any time-of-day jump or sun-angle step triggers an immediate full refresh.
    let frame_idx = st.frame_idx;
    if st.sun_checked_frame != frame_idx {
        st.sun_checked_frame = frame_idx;
        if let Some(table) = graphics_table_1
            && let Some(dir) = peek_sun_cbv_from_table(table)
        {
            check_sun_direction(&mut st, dir);
        }
    }
    if (slot.frame_mask & (1u8 << cascade)) != 0 {
        return false;
    }
    if cascade == 2 {
        SKIPPED_DRAWS_C2.fetch_add(1, Ordering::Relaxed);
    } else {
        SKIPPED_DRAWS_C3.fetch_add(1, Ordering::Relaxed);
    }
    true
}

/// Non-destructive telemetry snapshot for `F10` forensic diagnostics.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StaggerSnapshot {
    pub(crate) enabled: bool,
    pub(crate) rt_directional_shadows: bool,
    pub(crate) current_mask: u8,
    pub(crate) skipped_c2: u64,
    pub(crate) skipped_c3: u64,
    pub(crate) skipped_clear_slices: u64,
    pub(crate) staggered_frames: u64,
    pub(crate) full_refresh_frames: u64,
    pub(crate) inv_camera: u64,
    pub(crate) inv_sun: u64,
    pub(crate) inv_settings: u64,
}

/// Returns a non-destructive snapshot of CSM stagger state and cumulative counters.
pub(crate) fn snapshot() -> StaggerSnapshot {
    StaggerSnapshot {
        enabled: enabled(),
        rt_directional_shadows: RT_DIRECTIONAL_SHADOWS.load(Ordering::Relaxed),
        current_mask: CURRENT_FRAME_MASK.load(Ordering::Relaxed),
        skipped_c2: SKIPPED_DRAWS_C2.load(Ordering::Relaxed),
        skipped_c3: SKIPPED_DRAWS_C3.load(Ordering::Relaxed),
        skipped_clear_slices: SKIPPED_CLEAR_SLICES.load(Ordering::Relaxed),
        staggered_frames: STAGGERED_FRAMES.load(Ordering::Relaxed),
        full_refresh_frames: FULL_REFRESH_FRAMES.load(Ordering::Relaxed),
        inv_camera: INVALIDATIONS_CAMERA.load(Ordering::Relaxed),
        inv_sun: INVALIDATIONS_SUN.load(Ordering::Relaxed),
        inv_settings: INVALIDATIONS_SETTINGS.load(Ordering::Relaxed),
    }
}

/// Periodic telemetry line emitted alongside `host::frame_meter` reports.
pub(crate) fn report_line() {
    let c2 = SKIPPED_DRAWS_C2.load(Ordering::Relaxed);
    let c3 = SKIPPED_DRAWS_C3.load(Ordering::Relaxed);
    let clears = SKIPPED_CLEAR_SLICES.load(Ordering::Relaxed);
    let full = FULL_REFRESH_FRAMES.load(Ordering::Relaxed);
    let stag = STAGGERED_FRAMES.load(Ordering::Relaxed);
    let inv_cam = INVALIDATIONS_CAMERA.load(Ordering::Relaxed);
    let inv_sun = INVALIDATIONS_SUN.load(Ordering::Relaxed);
    let inv_set = INVALIDATIONS_SETTINGS.load(Ordering::Relaxed);
    if c2 == 0 && c3 == 0 && clears == 0 && stag == 0 {
        return;
    }
    tracing::info!(
        skipped_draws = c2 + c3,
        skipped_c2 = c2,
        skipped_c3 = c3,
        skipped_clear_slices = clears,
        staggered_frames = stag,
        full_refresh_frames = full,
        inv_camera = inv_cam,
        inv_sun = inv_sun,
        inv_settings = inv_set,
        "csm_stagger: far-cascade shadow stagger telemetry"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn static_camera(pos: [f32; 3], yaw_rad: f32) -> CameraPose {
        let (s, c) = yaw_rad.sin_cos();
        CameraPose {
            right: [f64::from(c), f64::from(s), 0.0],
            up: [0.0, 0.0, 1.0],
            back: [f64::from(-s), f64::from(c), 0.0],
            pos: [f64::from(pos[0]), f64::from(pos[1]), f64::from(pos[2])],
            fov_deg: 60.0,
        }
    }

    #[test]
    fn cadence_matches_1_1_3_4_and_never_skips_near_cascades() {
        let mut c2_hits = 0u32;
        let mut c3_hits = 0u32;
        for tick in 0..12u64 {
            let m = mask_for_tick(tick);
            assert_eq!(m & 0b0011, 0b0011, "C0 and C1 must always refresh");
            if (m & 0b0100) != 0 {
                c2_hits += 1;
            }
            if (m & 0b1000) != 0 {
                c3_hits += 1;
            }
        }
        assert_eq!(c2_hits, 4, "C2 refreshes 1/3 frames (4 of 12)");
        assert_eq!(c3_hits, 3, "C3 refreshes 1/4 frames (3 of 12)");
    }

    #[test]
    fn partial_clear_rects_coalesce_every_cascade_mask() {
        assert_eq!(clear_rects_for_mask(2048, 0b1111), ClearPlan::Full);

        let ClearPlan::Partial { rects, count } = clear_rects_for_mask(2048, 0b0011) else {
            panic!("expected partial clear for 0b0011");
        };
        assert_eq!(count, 1);
        assert_eq!(
            (rects[0].left, rects[0].top, rects[0].right, rects[0].bottom),
            (0, 0, 2048, 4096)
        );

        let ClearPlan::Partial { rects, count } = clear_rects_for_mask(1024, 0b0111) else {
            panic!("expected partial clear for 0b0111");
        };
        assert_eq!(count, 1);
        assert_eq!(
            (rects[0].left, rects[0].top, rects[0].right, rects[0].bottom),
            (0, 0, 1024, 3072)
        );

        let ClearPlan::Partial { rects, count } = clear_rects_for_mask(1024, 0b1011) else {
            panic!("expected partial clear for 0b1011");
        };
        assert_eq!(count, 2);
        assert_eq!(
            (rects[0].left, rects[0].top, rects[0].right, rects[0].bottom),
            (0, 0, 1024, 2048)
        );
        assert_eq!(
            (rects[1].left, rects[1].top, rects[1].right, rects[1].bottom),
            (0, 3072, 1024, 4096)
        );
    }

    #[test]
    fn viewport_maps_cleanly_to_csm_cascade_bands() {
        let vp = |y: f32, size: f32| D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: y,
            Width: size,
            Height: size,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        assert_eq!(cascade_for_viewport(1024, &vp(0.0, 1024.0), None), Some(0));
        assert_eq!(
            cascade_for_viewport(1024, &vp(1024.0, 1024.0), None),
            Some(1)
        );
        assert_eq!(
            cascade_for_viewport(1024, &vp(2048.0, 1024.0), None),
            Some(2)
        );
        assert_eq!(
            cascade_for_viewport(1024, &vp(3072.0, 1024.0), None),
            Some(3)
        );
        assert_eq!(
            cascade_for_viewport(2048, &vp(4096.0, 2048.0), None),
            Some(2)
        );
        assert_eq!(
            cascade_for_viewport(2048, &vp(6144.0, 2048.0), None),
            Some(3)
        );
        // Spanning across two cascades must never be classified as a single cascade.
        assert_eq!(cascade_for_viewport(1024, &vp(0.0, 4096.0), None), None);
        assert_eq!(cascade_for_viewport(1024, &vp(2000.0, 1024.0), None), None);
    }

    #[test]
    fn camera_cut_move_rotation_and_sun_shift_trigger_instant_full_refresh() {
        let mut st = StaggerState::default();
        let cam0 = static_camera([0.0, 0.0, 10.0], 0.0);
        // First 4 frames warm up at 1/1.
        for f in 1..=5 {
            let m = advance_frame_locked(&mut st, f, Some(cam0));
            if f <= 4 {
                assert_eq!(m, MASK_ALL, "warmup frame {f} must be full refresh");
            }
        }
        // Static camera staggers on frame 5 (tick 1 -> mask 0b0011).
        assert_eq!(st.frame_mask, 0b0011);

        // Teleport / camera move > 0.15m forces immediate full refresh.
        let cam_moved = static_camera([0.5, 0.0, 10.0], 0.0);
        assert_eq!(advance_frame_locked(&mut st, 6, Some(cam_moved)), MASK_ALL);
        assert_eq!(advance_frame_locked(&mut st, 7, Some(cam_moved)), MASK_ALL);
        // Static again resumes staggering on frame 8.
        assert_eq!(advance_frame_locked(&mut st, 8, Some(cam_moved)), 0b0011);

        // Fast camera yaw rotation (~5 deg) forces immediate full refresh.
        let cam_rot = static_camera([0.5, 0.0, 10.0], 5.0f32.to_radians());
        assert_eq!(advance_frame_locked(&mut st, 9, Some(cam_rot)), MASK_ALL);

        // Sun direction shift forces immediate full refresh on next frame.
        check_sun_direction(&mut st, [-0.78, -0.40, 0.47]);
        check_sun_direction(&mut st, [-0.75, -0.45, 0.48]);
        assert!(st.force_full_frames >= INVALIDATE_FULL_FRAMES);
        assert_eq!(advance_frame_locked(&mut st, 10, Some(cam_rot)), MASK_ALL);

        // Missing camera hook safely falls back to full 1/1 refresh.
        assert_eq!(advance_frame_locked(&mut st, 11, None), MASK_ALL);
    }

    #[test]
    fn rt_off_auto_passthrough_keeps_stagger_disabled() {
        set_rt_directional_shadows(false);
        assert!(!enabled());
        assert!(!may_skip_draws());
    }

    #[test]
    fn csm_stagger_defaults_off_even_with_rt_directional_shadows_on() {
        if std::env::var_os("PEGASUS_OPT_CSM_STAGGER").is_some() {
            return;
        }
        set_rt_directional_shadows(true);
        assert!(!crate::perf_flags::opt_csm_stagger());
        assert!(!enabled());
        assert!(!may_skip_draws());
        set_rt_directional_shadows(false);
    }
}
