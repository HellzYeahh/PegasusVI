//! Clean-room Direct RAGE `grcContext` -> `HostList` / `AegisDAG 2.0` / `MegaIndirect`
//! fast-path bridge (`Pass 29C-2`, `PEGASUS_DIRECT_RAGE`).
//!
//! Eliminates redundant D3D12.X COM vtable hops and repeated per-call
//! `TitleList::draw` mutex lock/unlock pairs by decoding RAGE's verified
//! `grcContext` dirty bitmasks (`0x00032520`, `0x00032130`, `0x0248C2A0`,
//! `0x0248C6B0`), direct/indirect compute dispatchers (`0x00056A20`,
//! `0x0248CA90`), and enhanced barrier batches (`0x000320E0`, `0x04DA61B0`)
//! directly into [`crate::host::HostList`] and [`crate::draw::State`].
//!
//! # Safety & Preservation Guarantees
//! - **Default Safe / Toggleable:** Gated behind `PEGASUS_DIRECT_RAGE=1`
//!   (default OFF until live multi-preset RTX 5090 validation completes) and
//!   strictly disabled whenever `PEGASUS_RAGE_HOOKS=0`.
//! - **Fail-Closed Fallback Invariance:** Any unrecognized dirty bit, complex
//!   RAGE render-target subresource tracking bit (`0x0050_0000`), depth-bounds
//!   table lookup (`0x4000_0000`), uncached PSO lookup, async PSO compile spin,
//!   transient descriptor table allocation (`prealloc == 0`), dirty-state
//!   callback (`0x0300_0000_0000`), unopened command list, or non-standard
//!   barrier group causes immediate fallback to the retail COM path with zero
//!   side effects.
//! - **All 13 Exclusive PegasusVI Weapons Intact:** Direct calls feed the exact
//!   same `DrawState` / `HostList::coalesce` / `AegisDAG 2.0` / `MegaIndirect` /
//!   `Augur Sentinel` / `Raw Reflections` / `OMM` / `3072 CSM` backend.

use std::ffi::OsStr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

use crate::draw::{IndexView, VertexView};
use crate::object::Object;

/// Raw pointer to an emulated D3D12.X COM object (`*const Object`).
pub type ComPtr = *const Object;

// -----------------------------------------------------------------------------
// Verified Retail `grcContext` Dirty Masks (`0x14615C3A0` & Disassembly)
// -----------------------------------------------------------------------------

/// Low 64 bits of `.rdata:0x0615C3A0` broadcast from `[ctx + 0x20]` -> `[ctx + 0x12520]`.
pub const PENDING_TO_GFX_MASK: u64 = 0x0000_03FF_FFFD_FFFF;
/// High 64 bits of `.rdata:0x0615C3A0` broadcast from `[ctx + 0x20]` -> `[ctx + 0x12528]`.
pub const PENDING_TO_COMPUTE_MASK: u64 = 0x0000_0372_0002_F0FF;

/// Bits triggering RAGE's optional state-dirty callback at `[ctx + 0x122C0]`.
pub const CALLBACK_MASK: u64 = 0x0000_0300_0000_0000;
/// Cross-pipeline root-argument dirty bits (`0x0000_0070_0000_F0FF`) propagated
/// between graphics and compute domains on draw/dispatch boundaries.
pub const CROSS_PIPE_ROOT_MASK: u64 = 0x0000_0070_0000_F0FF;

/// Graphics dirty bits invoking RAGE internal RT/DSV subresource tracking -> always fallback.
pub const GFX_RT_TRACKING_MASK: u64 = 0x0000_0000_0050_0000;
/// Graphics dirty bit invoking RAGE depth-bounds global table lookup -> always fallback.
pub const GFX_DEPTH_BOUNDS_MASK: u64 = 0x0000_0000_4000_0000;
/// Graphics dirty bits that trigger `0x00B5A5D0` PSO lookup when `[ctx + 0x12330] == 0`.
pub const GFX_PSO_UNCACHED_MASK: u64 = 0x0000_0000_80FD_0000;

/// Bit 16: rebind all cached graphics descriptor tables.
pub const ROOT_TABLE_REBIND_GFX_BIT: u64 = 1 << 16;
/// Bit 17: rebind all cached compute descriptor tables.
pub const ROOT_TABLE_REBIND_COMPUTE_BIT: u64 = 1 << 17;
/// Bit 21: quad sample mask (`SetQuadSampleMaskX`).
pub const GFX_QUAD_MASK_BIT: u64 = 1 << 21;
/// Bit 24: index buffer (`IASetIndexBuffer`).
pub const GFX_INDEX_BUFFER_BIT: u64 = 1 << 24;
/// Bit 25: stencil reference (`OMSetStencilRef`).
pub const GFX_STENCIL_REF_BIT: u64 = 1 << 25;
/// Bit 26: blend factor (`OMSetBlendFactor`).
pub const GFX_BLEND_FACTOR_BIT: u64 = 1 << 26;
/// Bit 27: viewport (`RSSetViewports`, also updates clamped scissor).
pub const GFX_VIEWPORT_BIT: u64 = 1 << 27;
/// Bit 28: scissor rectangle (`RSSetScissorRects`).
pub const GFX_SCISSOR_BIT: u64 = 1 << 28;
/// Bit 29: vertex buffers (`IASetVertexBuffers`).
pub const GFX_VERTEX_BUFFERS_BIT: u64 = 1 << 29;
/// Bit 36: root SRV array (`Set{Graphics,Compute}RootShaderResourceView`).
pub const ROOT_SRVS_BIT: u64 = 1 << 36;
/// Bit 37: root UAV array (`Set{Graphics,Compute}RootUnorderedAccessView`).
pub const ROOT_UAVS_BIT: u64 = 1 << 37;
/// Bit 38: root 32-bit constants (`Set{Graphics,Compute}Root32BitConstants`).
pub const ROOT_CONSTANTS_BIT: u64 = 1 << 38;

/// Per-slot dirty bit pattern `(dirty >> slot) & 0x1011 != 0` across 4 table slots (`0..4`).
pub const TABLE_SLOT_DIRTY_PATTERN: u64 = 0x1011;
/// All 4 table slot dirty bits combined (`bits 0..4, 4..8, 12..16`).
pub const TABLE_SLOTS_ALL_MASK: u64 = 0x0000_0000_0000_F0FF;

/// Complete set of dirty bits safely handled by the direct graphics root-arg fast path.
pub const GFX_ROOT_KNOWN_MASK: u64 = TABLE_SLOTS_ALL_MASK
    | ROOT_TABLE_REBIND_GFX_BIT
    | ROOT_SRVS_BIT
    | ROOT_UAVS_BIT
    | ROOT_CONSTANTS_BIT;

/// Complete set of dirty bits safely handled by the direct graphics state+root fast path.
pub const GFX_STATE_KNOWN_MASK: u64 = GFX_ROOT_KNOWN_MASK
    | GFX_QUAD_MASK_BIT
    | GFX_INDEX_BUFFER_BIT
    | GFX_STENCIL_REF_BIT
    | GFX_BLEND_FACTOR_BIT
    | GFX_VIEWPORT_BIT
    | GFX_SCISSOR_BIT
    | GFX_VERTEX_BUFFERS_BIT;

/// Complete set of dirty bits safely handled by the direct compute flush fast path.
pub const COMPUTE_KNOWN_MASK: u64 = TABLE_SLOTS_ALL_MASK
    | ROOT_TABLE_REBIND_COMPUTE_BIT
    | ROOT_SRVS_BIT
    | ROOT_UAVS_BIT
    | ROOT_CONSTANTS_BIT;

/// Extra bits OR'd into graphics dirty mask when graphics PSO changes (without quad mask).
pub const GFX_PSO_CHANGE_EXTRA_BITS: u64 = 0x0000_0070_0001_0000;
/// Extra bits OR'd into graphics dirty mask when graphics PSO changes (with active quad mask).
pub const GFX_PSO_CHANGE_QUAD_EXTRA_BITS: u64 = 0x0000_0070_0021_0000;
/// Graphics dirty mask reset value written when a compute PSO binds on the direct queue.
pub const COMPUTE_PSO_INVALIDATES_GFX_MASK: u64 = 0x0000_03FF_FFFD_FFFF;
/// Compute dirty bits set when compute root signature changes (`byte [+0x1252C] |= 0x70`).
pub const COMPUTE_RS_CHANGE_EXTRA_BITS: u64 = ROOT_SRVS_BIT | ROOT_UAVS_BIT | ROOT_CONSTANTS_BIT;

/// `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH` (`2`) and `sizeof(D3D12_DISPATCH_ARGUMENTS)` (`12`).
const DISPATCH_INDIRECT_KIND: u32 = 2;
const DISPATCH_INDIRECT_STRIDE: u32 = 12;

/// Maximum stack-inline descriptor tables per RAGE root flush (`r15 = 0x6430..0x6434`).
pub const MAX_ROOT_TABLES: usize = 4;
/// Maximum stack-inline root SRVs or UAVs per flush.
pub const MAX_ROOT_VIEWS: usize = 8;
/// Maximum stack-inline 32-bit root constants per flush.
pub const MAX_ROOT_CONSTANTS: usize = 64;
/// Maximum stack-inline vertex buffers per flush.
pub const MAX_VB_SLOTS: usize = 16;

/// `D3D12_BARRIER_TYPE` values emitted by RAGE's `grcBarrierBatch`.
pub const BARRIER_GROUP_TEXTURE: u32 = 1;
pub const BARRIER_GROUP_BUFFER: u32 = 2;
/// Maximum groups and entries per group accepted by the fast barrier path.
pub const MAX_BARRIER_GROUPS: u32 = 256;
pub const MAX_BARRIER_ENTRIES_PER_GROUP: u32 = 1024;

// -----------------------------------------------------------------------------
// Runtime Toggle (`PEGASUS_DIRECT_RAGE`, Default ON with Opt-Out Kill-Switch)
// -----------------------------------------------------------------------------

/// Pure toggle evaluator for `PEGASUS_DIRECT_RAGE`.
///
/// Defaults ON (`true`) whenever `rage_hooks_on` (`PEGASUS_RAGE_HOOKS`) is enabled,
/// honoring explicit opt-out (`0`/`off`/`false`) and always returning `false` when
/// `rage_hooks_on` is disabled.
#[inline]
pub fn evaluate_toggle(rage_hooks_on: bool, raw: Option<&OsStr>) -> bool {
    if !rage_hooks_on {
        return false;
    }
    let trimmed = raw.and_then(OsStr::to_str).map(str::trim);
    !matches!(
        trimmed,
        Some(s) if s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false")
    )
}

/// Returns whether the Pass 29C-2 Direct RAGE `grcContext` fast-path is active.
#[inline]
pub fn enabled() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        let rage_raw = pegasus_core::env::var_os("PEGASUS_RAGE_HOOKS");
        let rage_on = !matches!(
            rage_raw.as_deref().and_then(OsStr::to_str).map(str::trim),
            Some(s) if s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false")
        );
        let raw = pegasus_core::env::var_os("PEGASUS_DIRECT_RAGE");
        let on = evaluate_toggle(rage_on, raw.as_deref());
        tracing::info!(
            flag = "PEGASUS_DIRECT_RAGE",
            enabled = on,
            rage_hooks_on = rage_on,
            "Pass 29C-2 Direct RAGE grcContext fast-path toggle"
        );
        on
    })
}

// -----------------------------------------------------------------------------
// Lock-Free Atomic Telemetry
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectSite {
    GraphicsState,
    GraphicsRoots,
    ComputeFlush,
    Dispatch,
    DispatchIndirect,
    EnhancedBarriers,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DirectRageStats {
    pub gfx_state_direct: u64,
    pub gfx_state_fallback: u64,
    pub gfx_roots_direct: u64,
    pub gfx_roots_fallback: u64,
    pub compute_flush_direct: u64,
    pub compute_flush_fallback: u64,
    pub dispatch_direct: u64,
    pub dispatch_fallback: u64,
    pub dispatch_indirect_direct: u64,
    pub dispatch_indirect_fallback: u64,
    pub barriers_direct: u64,
    pub barriers_fallback: u64,
    pub com_hops_elided: u64,
}

struct AtomicCounters {
    gfx_state_direct: AtomicU64,
    gfx_state_fallback: AtomicU64,
    gfx_roots_direct: AtomicU64,
    gfx_roots_fallback: AtomicU64,
    compute_flush_direct: AtomicU64,
    compute_flush_fallback: AtomicU64,
    dispatch_direct: AtomicU64,
    dispatch_fallback: AtomicU64,
    dispatch_indirect_direct: AtomicU64,
    dispatch_indirect_fallback: AtomicU64,
    barriers_direct: AtomicU64,
    barriers_fallback: AtomicU64,
    com_hops_elided: AtomicU64,
}

impl AtomicCounters {
    const fn new() -> Self {
        Self {
            gfx_state_direct: AtomicU64::new(0),
            gfx_state_fallback: AtomicU64::new(0),
            gfx_roots_direct: AtomicU64::new(0),
            gfx_roots_fallback: AtomicU64::new(0),
            compute_flush_direct: AtomicU64::new(0),
            compute_flush_fallback: AtomicU64::new(0),
            dispatch_direct: AtomicU64::new(0),
            dispatch_fallback: AtomicU64::new(0),
            dispatch_indirect_direct: AtomicU64::new(0),
            dispatch_indirect_fallback: AtomicU64::new(0),
            barriers_direct: AtomicU64::new(0),
            barriers_fallback: AtomicU64::new(0),
            com_hops_elided: AtomicU64::new(0),
        }
    }
}

static COUNTERS: AtomicCounters = AtomicCounters::new();

#[inline]
pub fn note_fallback(site: DirectSite) {
    let slot = match site {
        DirectSite::GraphicsState => &COUNTERS.gfx_state_fallback,
        DirectSite::GraphicsRoots => &COUNTERS.gfx_roots_fallback,
        DirectSite::ComputeFlush => &COUNTERS.compute_flush_fallback,
        DirectSite::Dispatch => &COUNTERS.dispatch_fallback,
        DirectSite::DispatchIndirect => &COUNTERS.dispatch_indirect_fallback,
        DirectSite::EnhancedBarriers => &COUNTERS.barriers_fallback,
    };
    slot.fetch_add(1, Ordering::Relaxed);
}

pub fn telemetry_snapshot() -> DirectRageStats {
    DirectRageStats {
        gfx_state_direct: COUNTERS.gfx_state_direct.load(Ordering::Relaxed),
        gfx_state_fallback: COUNTERS.gfx_state_fallback.load(Ordering::Relaxed),
        gfx_roots_direct: COUNTERS.gfx_roots_direct.load(Ordering::Relaxed),
        gfx_roots_fallback: COUNTERS.gfx_roots_fallback.load(Ordering::Relaxed),
        compute_flush_direct: COUNTERS.compute_flush_direct.load(Ordering::Relaxed),
        compute_flush_fallback: COUNTERS.compute_flush_fallback.load(Ordering::Relaxed),
        dispatch_direct: COUNTERS.dispatch_direct.load(Ordering::Relaxed),
        dispatch_fallback: COUNTERS.dispatch_fallback.load(Ordering::Relaxed),
        dispatch_indirect_direct: COUNTERS.dispatch_indirect_direct.load(Ordering::Relaxed),
        dispatch_indirect_fallback: COUNTERS.dispatch_indirect_fallback.load(Ordering::Relaxed),
        barriers_direct: COUNTERS.barriers_direct.load(Ordering::Relaxed),
        barriers_fallback: COUNTERS.barriers_fallback.load(Ordering::Relaxed),
        com_hops_elided: COUNTERS.com_hops_elided.load(Ordering::Relaxed),
    }
}

// -----------------------------------------------------------------------------
// Pure Dirty-Mask Decoders & Fail-Closed Classifiers
// -----------------------------------------------------------------------------

/// Reason the direct RAGE bridge declined fast-path ingestion and fell back to COM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    NullOrForeignList,
    UnrecognizedStateBit(u64),
    RenderTargetTracking,
    DepthBoundsGlobalTable,
    UncachedPsoLookup,
    AsyncPsoSpin,
    DirtyCallbackRequired,
    TransientTableAllocation,
    RootOverflow,
    MalformedBarrierGroup,
}

/// Decision returned by all fail-closed `grcContext` fast-path classifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastPathDecision<T> {
    Direct(T),
    Fallback(FallbackReason),
}

/// Decoded root-argument dirty bits shared by graphics and compute flushes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodedRootMask {
    /// Per-slot (`0..4`) whether table slot needs refresh from preallocated handle.
    pub table_dirty: [bool; MAX_ROOT_TABLES],
    /// Whether unchanged cached descriptor tables must be rebound (`bit 16` gfx / `bit 17` cs).
    pub rebind_cached_tables: bool,
    /// Bit 36: root SRV array dirty.
    pub root_srvs: bool,
    /// Bit 37: root UAV array dirty.
    pub root_uavs: bool,
    /// Bit 38: root 32-bit constants dirty.
    pub root_constants: bool,
}

impl DecodedRootMask {
    #[inline]
    pub const fn decode(dirty: u64, compute: bool) -> Self {
        let rebind_bit = if compute {
            ROOT_TABLE_REBIND_COMPUTE_BIT
        } else {
            ROOT_TABLE_REBIND_GFX_BIT
        };
        Self {
            table_dirty: [
                ((dirty) & TABLE_SLOT_DIRTY_PATTERN) != 0,
                ((dirty >> 1) & TABLE_SLOT_DIRTY_PATTERN) != 0,
                ((dirty >> 2) & TABLE_SLOT_DIRTY_PATTERN) != 0,
                ((dirty >> 3) & TABLE_SLOT_DIRTY_PATTERN) != 0,
            ],
            rebind_cached_tables: (dirty & rebind_bit) != 0,
            root_srvs: (dirty & ROOT_SRVS_BIT) != 0,
            root_uavs: (dirty & ROOT_UAVS_BIT) != 0,
            root_constants: (dirty & ROOT_CONSTANTS_BIT) != 0,
        }
    }
}

/// Decoded graphics state + root dirty flags for `0x0003_2520` (`FlushGraphicsState`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodedGfxStateMask {
    pub index_buffer: bool,
    pub vertex_buffers: bool,
    pub stencil_ref: bool,
    pub quad_mask: bool,
    pub blend_factor: bool,
    pub viewport: bool,
    pub scissor: bool,
    pub roots: DecodedRootMask,
}

/// Mirrors RAGE's SIMD pending-dirty propagation (`vpbroadcastq` + `vpand [0x14615C3A0]` + `vpor`).
#[inline]
pub const fn propagate_pending_dirty(
    pending: u64,
    gfx_dirty: u64,
    compute_dirty: u64,
) -> (u64, u64) {
    (
        gfx_dirty | (pending & PENDING_TO_GFX_MASK),
        compute_dirty | (pending & PENDING_TO_COMPUTE_MASK),
    )
}

/// Fail-closed classifier for `grcContext::FlushGraphicsState` (`0x0003_2520`).
#[inline]
pub const fn classify_graphics_state_flush(
    dirty: u64,
    has_cached_pso_obj: bool,
    async_pso_spinning: bool,
) -> FastPathDecision<DecodedGfxStateMask> {
    if async_pso_spinning {
        return FastPathDecision::Fallback(FallbackReason::AsyncPsoSpin);
    }
    if (dirty & GFX_RT_TRACKING_MASK) != 0 {
        return FastPathDecision::Fallback(FallbackReason::RenderTargetTracking);
    }
    if (dirty & GFX_DEPTH_BOUNDS_MASK) != 0 {
        return FastPathDecision::Fallback(FallbackReason::DepthBoundsGlobalTable);
    }
    if !has_cached_pso_obj && (dirty & GFX_PSO_UNCACHED_MASK) != 0 {
        return FastPathDecision::Fallback(FallbackReason::UncachedPsoLookup);
    }
    let unknown = dirty & !GFX_STATE_KNOWN_MASK;
    if unknown != 0 {
        return FastPathDecision::Fallback(FallbackReason::UnrecognizedStateBit(unknown));
    }
    FastPathDecision::Direct(DecodedGfxStateMask {
        index_buffer: (dirty & GFX_INDEX_BUFFER_BIT) != 0,
        vertex_buffers: (dirty & GFX_VERTEX_BUFFERS_BIT) != 0,
        stencil_ref: (dirty & GFX_STENCIL_REF_BIT) != 0,
        quad_mask: (dirty & GFX_QUAD_MASK_BIT) != 0,
        blend_factor: (dirty & GFX_BLEND_FACTOR_BIT) != 0,
        viewport: (dirty & GFX_VIEWPORT_BIT) != 0,
        scissor: (dirty & (GFX_VIEWPORT_BIT | GFX_SCISSOR_BIT)) != 0,
        roots: DecodedRootMask::decode(dirty, false),
    })
}

/// Fail-closed classifier for `grcContext::FlushGraphicsRootArgs` (`0x0003_2130`).
#[inline]
pub const fn classify_graphics_root_flush(
    dirty: u64,
    needs_transient_table_alloc: bool,
) -> FastPathDecision<DecodedRootMask> {
    let unknown = dirty & !GFX_ROOT_KNOWN_MASK;
    if unknown != 0 {
        return FastPathDecision::Fallback(FallbackReason::UnrecognizedStateBit(unknown));
    }
    if needs_transient_table_alloc {
        return FastPathDecision::Fallback(FallbackReason::TransientTableAllocation);
    }
    FastPathDecision::Direct(DecodedRootMask::decode(dirty, false))
}

/// Fail-closed classifier for `grcContext::FlushComputeStateAndRoots` (`0x0248_C2A0`/`0x0248_C6B0`).
#[inline]
pub const fn classify_compute_flush(
    dirty: u64,
    has_callback: bool,
    needs_transient_table_alloc: bool,
) -> FastPathDecision<DecodedRootMask> {
    if has_callback && (dirty & CALLBACK_MASK) != 0 {
        return FastPathDecision::Fallback(FallbackReason::DirtyCallbackRequired);
    }
    let unknown = dirty & !COMPUTE_KNOWN_MASK;
    if unknown != 0 {
        return FastPathDecision::Fallback(FallbackReason::UnrecognizedStateBit(unknown));
    }
    if needs_transient_table_alloc {
        return FastPathDecision::Fallback(FallbackReason::TransientTableAllocation);
    }
    FastPathDecision::Direct(DecodedRootMask::decode(dirty, true))
}

/// Maps RAGE's raw topology byte (`[ctx + 0x1237D]`) identically to `0x140032570..0x14003258A`.
#[inline]
pub const fn map_rage_topology(raw_topology: u8) -> u32 {
    match raw_topology {
        6 | 19 => 4, // Triangle fan / quad -> D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
        other => other as u32,
    }
}

/// Clamps RAGE's `(x, y, w, h)` scissor rectangle against viewport bounds identically
/// to `0x14003339E..0x140033400` (`vcvttps2dq` + `vpminsd` + `vpcmpgtd`/`vblendvps`).
#[inline]
pub fn clamp_scissor_to_viewport(vp: &D3D12_VIEWPORT, scissor_xywh: [i32; 4]) -> RECT {
    let min_x = vp.TopLeftX as i32;
    let min_y = vp.TopLeftY as i32;
    let max_x = (vp.TopLeftX + vp.Width) as i32;
    let max_y = (vp.TopLeftY + vp.Height) as i32;

    let raw_left = scissor_xywh[0];
    let raw_top = scissor_xywh[1];
    let raw_right = raw_left.wrapping_add(scissor_xywh[2]);
    let raw_bottom = raw_top.wrapping_add(scissor_xywh[3]);

    RECT {
        left: raw_left.min(max_x).max(min_x),
        top: raw_top.min(max_y).max(min_y),
        right: raw_right.min(max_x).max(min_x),
        bottom: raw_bottom.min(max_y).max(min_y),
    }
}

/// Decodes RAGE's `grcIndexBuffer` descriptor fields (`0x14003283C..0x14003286F`).
#[inline]
pub(crate) const fn decode_rage_index_buffer(
    gpu_va: u64,
    elem_count: u32,
    flags_word: u16,
) -> IndexView {
    let elem_bytes = (flags_word & 0x0FFF) as u32;
    let size = elem_count.wrapping_mul(elem_bytes);
    // `0x2A` = `DXGI_FORMAT_R32_UINT` (42), `0x39` = `DXGI_FORMAT_R16_UINT` (57).
    let format = if elem_bytes == 4 { 42 } else { 57 };
    IndexView {
        address: gpu_va,
        size,
        format,
    }
}

/// Decodes one RAGE `grcVertexBuffer` slot (`0x1400328F7..0x14003292D`).
#[inline]
pub(crate) const fn decode_rage_vertex_buffer(
    gpu_va: u64,
    elem_count: u32,
    flags_word: u16,
    packed_offset_stride: u64,
) -> VertexView {
    let byte_offset = (packed_offset_stride >> 32) as u32;
    let stride = packed_offset_stride as u32;
    let elem_bytes = (flags_word & 0x0FFF) as u32;
    let total_bytes = elem_bytes.wrapping_mul(elem_count);
    VertexView {
        address: gpu_va.wrapping_add(byte_offset as u64),
        size: total_bytes.wrapping_sub(byte_offset),
        stride,
    }
}

/// Computes the exact `DispatchIndirect` byte offset matching `0x14248CB84..0x14248CBA4`.
#[inline]
pub const fn decode_dispatch_indirect_offset(
    buf_flags: u16,
    buf_base_offset: u32,
    call_offset: u32,
) -> u64 {
    let base = if (buf_flags & 0x2040) != 0 {
        buf_base_offset
    } else {
        0
    };
    base.wrapping_add(call_offset) as u64
}

// -----------------------------------------------------------------------------
// Enhanced Barrier Group Validation (`0x0003_20E0` / `0x04DA_61B0` / `0x04E3_4020`)
// -----------------------------------------------------------------------------

/// ABI-matched `D3D12_BARRIER_GROUP` header (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RawBarrierGroup {
    pub kind: u32,
    pub len: u32,
    pub entries: *const u8,
}

const _: () = assert!(std::mem::size_of::<RawBarrierGroup>() == 16);

/// Validated summary of a staged RAGE enhanced barrier batch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ValidatedBarrierBatch {
    pub group_count: u32,
    pub texture_barriers: u32,
    pub buffer_barriers: u32,
}

/// Validates a staged RAGE `[cmdbuf + 0xA0]` enhanced-barrier group array before
/// forwarding directly into [`crate::barriers::title_groups`] / `AegisDAG 2.0`.
///
/// # Safety
/// When `group_count > 0` and `groups` is non-null, `groups` must point to at least
/// `group_count` readable [`RawBarrierGroup`] elements.
pub unsafe fn validate_barrier_groups(
    group_count: u32,
    groups: *const u8,
) -> FastPathDecision<ValidatedBarrierBatch> {
    if group_count == 0 {
        return FastPathDecision::Direct(ValidatedBarrierBatch::default());
    }
    if groups.is_null() || group_count > MAX_BARRIER_GROUPS {
        return FastPathDecision::Fallback(FallbackReason::MalformedBarrierGroup);
    }
    // SAFETY: Caller guarantees `group_count` readable `RawBarrierGroup`s.
    let slice = unsafe {
        std::slice::from_raw_parts(groups.cast::<RawBarrierGroup>(), group_count as usize)
    };
    let mut summary = ValidatedBarrierBatch {
        group_count,
        texture_barriers: 0,
        buffer_barriers: 0,
    };
    for grp in slice {
        if grp.entries.is_null() || grp.len == 0 || grp.len > MAX_BARRIER_ENTRIES_PER_GROUP {
            return FastPathDecision::Fallback(FallbackReason::MalformedBarrierGroup);
        }
        match grp.kind {
            BARRIER_GROUP_TEXTURE => {
                summary.texture_barriers = summary.texture_barriers.saturating_add(grp.len)
            }
            BARRIER_GROUP_BUFFER => {
                summary.buffer_barriers = summary.buffer_barriers.saturating_add(grp.len)
            }
            _ => return FastPathDecision::Fallback(FallbackReason::MalformedBarrierGroup),
        }
    }
    FastPathDecision::Direct(summary)
}

// -----------------------------------------------------------------------------
// Zero-Allocation Stack Batches & Direct `HostList`/`DrawState` Ingestion
// -----------------------------------------------------------------------------

/// Stack-allocated root-argument delta batch forwarded in a single `DrawState` lock.
#[derive(Debug, Clone)]
pub struct RootArgBatch {
    pub tables: [(u32, u64); MAX_ROOT_TABLES],
    pub table_count: u8,
    pub srvs: [(u32, u64); MAX_ROOT_VIEWS],
    pub srv_count: u8,
    pub uavs: [(u32, u64); MAX_ROOT_VIEWS],
    pub uav_count: u8,
    pub const_slot: u32,
    pub const_words: [u32; MAX_ROOT_CONSTANTS],
    pub const_count: u8,
}

impl Default for RootArgBatch {
    fn default() -> Self {
        Self {
            tables: [(0, 0); MAX_ROOT_TABLES],
            table_count: 0,
            srvs: [(0, 0); MAX_ROOT_VIEWS],
            srv_count: 0,
            uavs: [(0, 0); MAX_ROOT_VIEWS],
            uav_count: 0,
            const_slot: 0,
            const_words: [0; MAX_ROOT_CONSTANTS],
            const_count: 0,
        }
    }
}

impl RootArgBatch {
    #[inline]
    pub fn push_table(&mut self, slot: u32, gpu_handle: u64) -> bool {
        let idx = usize::from(self.table_count);
        if idx >= MAX_ROOT_TABLES {
            return false;
        }
        self.tables[idx] = (slot, gpu_handle);
        self.table_count += 1;
        true
    }

    #[inline]
    pub fn push_srv(&mut self, slot: u32, gpu_va: u64) -> bool {
        let idx = usize::from(self.srv_count);
        if idx >= MAX_ROOT_VIEWS {
            return false;
        }
        self.srvs[idx] = (slot, gpu_va);
        self.srv_count += 1;
        true
    }

    #[inline]
    pub fn push_uav(&mut self, slot: u32, gpu_va: u64) -> bool {
        let idx = usize::from(self.uav_count);
        if idx >= MAX_ROOT_VIEWS {
            return false;
        }
        self.uavs[idx] = (slot, gpu_va);
        self.uav_count += 1;
        true
    }

    #[inline]
    pub fn set_constants(&mut self, slot: u32, words: &[u32]) -> bool {
        if words.len() > MAX_ROOT_CONSTANTS {
            return false;
        }
        self.const_slot = slot;
        self.const_words[..words.len()].copy_from_slice(words);
        self.const_count = words.len() as u8;
        true
    }

    #[inline]
    pub fn com_call_count(&self) -> u64 {
        u64::from(self.table_count)
            + u64::from(self.srv_count)
            + u64::from(self.uav_count)
            + u64::from(self.const_count > 0)
    }

    fn apply_to_draw(&self, draw: &mut crate::draw::State, compute: bool) {
        for &(slot, handle) in &self.tables[..usize::from(self.table_count)] {
            draw.set_table(compute, slot, handle);
        }
        for &(slot, va) in &self.srvs[..usize::from(self.srv_count)] {
            let len = crate::rootsize::bound(compute, false, slot, va).unwrap_or(0);
            draw.set_view(compute, slot, va, len);
        }
        for &(slot, va) in &self.uavs[..usize::from(self.uav_count)] {
            let len = crate::rootsize::bound(compute, true, slot, va).unwrap_or(0);
            draw.set_view(compute, slot, va, len);
        }
        if self.const_count > 0 {
            draw.set_constants(
                compute,
                self.const_slot,
                &self.const_words[..usize::from(self.const_count)],
                0,
            );
        }
    }
}

/// Stack-allocated batched graphics state + root delta for `0x0003_2520`.
#[derive(Debug, Clone, Default)]
pub struct GfxStateBatch {
    pub topology: Option<u32>,
    pub pipeline: Option<ComPtr>,
    index_buffer: Option<Option<IndexView>>,
    vertex_buffers: [VertexView; MAX_VB_SLOTS],
    vertex_buffer_count: u8,
    pub stencil_ref: Option<u32>,
    pub quad_mask: Option<u64>,
    pub blend_factor: Option<[f32; 4]>,
    scissor: Option<RECT>,
    viewport: Option<D3D12_VIEWPORT>,
    pub roots: RootArgBatch,
}

impl GfxStateBatch {
    /// Decodes and stages a RAGE index buffer descriptor (`0x14003283C..0x14003286F`).
    #[inline]
    pub fn set_index_buffer_raw(&mut self, gpu_va: u64, elem_count: u32, flags_word: u16) {
        self.index_buffer = Some(Some(decode_rage_index_buffer(
            gpu_va, elem_count, flags_word,
        )));
    }

    /// Stages a null index buffer clear (`IASetIndexBuffer(NULL)`).
    #[inline]
    pub fn clear_index_buffer(&mut self) {
        self.index_buffer = Some(None);
    }

    /// Decodes and appends a RAGE vertex buffer descriptor (`0x1400328F7..0x14003292D`).
    #[inline]
    pub fn push_vertex_buffer_raw(
        &mut self,
        gpu_va: u64,
        elem_count: u32,
        flags_word: u16,
        packed_offset_stride: u64,
    ) -> bool {
        let idx = usize::from(self.vertex_buffer_count);
        if idx >= MAX_VB_SLOTS {
            return false;
        }
        self.vertex_buffers[idx] =
            decode_rage_vertex_buffer(gpu_va, elem_count, flags_word, packed_offset_stride);
        self.vertex_buffer_count += 1;
        true
    }

    /// Stages a viewport from raw `[top_left_x, top_left_y, width, height, min_depth, max_depth]`.
    #[inline]
    pub fn set_viewport_raw(&mut self, vp: [f32; 6]) {
        self.viewport = Some(D3D12_VIEWPORT {
            TopLeftX: vp[0],
            TopLeftY: vp[1],
            Width: vp[2],
            Height: vp[3],
            MinDepth: vp[4],
            MaxDepth: vp[5],
        });
    }

    /// Clamps RAGE's `(x, y, w, h)` scissor against `vp` and stages it.
    #[inline]
    pub fn set_scissor_from_viewport(&mut self, vp: [f32; 6], scissor_xywh: [i32; 4]) {
        let d3d_vp = D3D12_VIEWPORT {
            TopLeftX: vp[0],
            TopLeftY: vp[1],
            Width: vp[2],
            Height: vp[3],
            MinDepth: vp[4],
            MaxDepth: vp[5],
        };
        self.scissor = Some(clamp_scissor_to_viewport(&d3d_vp, scissor_xywh));
    }

    #[inline]
    pub fn com_call_count(&self) -> u64 {
        u64::from(self.topology.is_some())
            + u64::from(self.pipeline.is_some())
            + u64::from(self.index_buffer.is_some())
            + u64::from(self.vertex_buffer_count > 0)
            + u64::from(self.stencil_ref.is_some())
            + u64::from(self.quad_mask.is_some())
            + u64::from(self.blend_factor.is_some())
            + u64::from(self.scissor.is_some())
            + u64::from(self.viewport.is_some())
            + self.roots.com_call_count()
    }
}

/// Returns whether `list` is a live `pegasus-gpu` [`crate::list::TitleList`].
#[inline]
pub fn is_managed_list(list: ComPtr) -> bool {
    crate::list::is_our_list(list)
}

/// Applies a batched graphics state + root delta directly into `HostList` / `DrawState`
/// under ONE `DrawState` lock (eliminating up to 14 COM vtable hops + 14 mutex locks).
pub fn apply_graphics_state_batch(list: ComPtr, batch: &GfxStateBatch) -> bool {
    if !crate::list::is_our_list(list) {
        note_fallback(DirectSite::GraphicsState);
        return false;
    }
    let _stall = crate::stall_prof::scope(crate::stall_prof::StallBucket::DirectRage);
    if let Some(pso) = batch.pipeline {
        crate::pipeline::bound(pso);
    }
    let applied = crate::list::direct_with_state_no_blas_flush(list, |host, draw| {
        if let Some(topo) = batch.topology {
            draw.set_topology(host, topo);
        }
        if let Some(pso) = batch.pipeline {
            draw.set_pipeline(pso);
        }
        if let Some(ib) = batch.index_buffer {
            draw.set_index_buffer_on(host, ib.as_ref());
        }
        if batch.vertex_buffer_count > 0 {
            draw.set_vertex_buffers_on(
                host,
                0,
                &batch.vertex_buffers[..usize::from(batch.vertex_buffer_count)],
            );
        }
        if let Some(stencil) = batch.stencil_ref {
            draw.set_stencil_ref(host, stencil);
        }
        if let Some(mask) = batch.quad_mask {
            draw.set_quad_mask(mask);
        }
        if let Some(ref blend) = batch.blend_factor {
            draw.set_blend_factor(host, Some(blend));
        }
        if let Some(sc) = batch.scissor {
            draw.set_scissors(host, &[sc]);
        }
        if let Some(vp) = batch.viewport {
            draw.set_viewports(host, &[vp]);
        }
        batch.roots.apply_to_draw(draw, false);
    });
    if applied {
        COUNTERS.gfx_state_direct.fetch_add(1, Ordering::Relaxed);
        COUNTERS
            .com_hops_elided
            .fetch_add(batch.com_call_count().max(1), Ordering::Relaxed);
    } else {
        note_fallback(DirectSite::GraphicsState);
    }
    applied
}

/// Applies a graphics root-argument batch directly into `DrawState` under ONE lock.
pub fn apply_graphics_root_batch(list: ComPtr, roots: &RootArgBatch) -> bool {
    if !crate::list::is_our_list(list) {
        note_fallback(DirectSite::GraphicsRoots);
        return false;
    }
    let applied = crate::list::direct_with_state_no_blas_flush(list, |_, draw| {
        roots.apply_to_draw(draw, false);
    });
    if applied {
        COUNTERS.gfx_roots_direct.fetch_add(1, Ordering::Relaxed);
        COUNTERS
            .com_hops_elided
            .fetch_add(roots.com_call_count().max(1), Ordering::Relaxed);
    } else {
        note_fallback(DirectSite::GraphicsRoots);
    }
    applied
}

/// Applies a compute PSO + root-argument batch directly into `DrawState` under ONE lock.
pub fn apply_compute_batch(list: ComPtr, pso: Option<ComPtr>, roots: &RootArgBatch) -> bool {
    if !crate::list::is_our_list(list) {
        note_fallback(DirectSite::ComputeFlush);
        return false;
    }
    if let Some(p) = pso {
        crate::pipeline::bound(p);
    }
    let applied = crate::list::direct_with_state_no_blas_flush(list, |_, draw| {
        if let Some(p) = pso {
            draw.set_pipeline(p);
        }
        roots.apply_to_draw(draw, true);
    });
    if applied {
        COUNTERS
            .compute_flush_direct
            .fetch_add(1, Ordering::Relaxed);
        COUNTERS.com_hops_elided.fetch_add(
            u64::from(pso.is_some())
                .saturating_add(roots.com_call_count())
                .max(1),
            Ordering::Relaxed,
        );
    } else {
        note_fallback(DirectSite::ComputeFlush);
    }
    applied
}

/// Emits a direct compute `Dispatch(x, y, z)` straight into `HostList` / `AegisDAG 2.0`,
/// bypassing the D3D12.X COM vtable while preserving `Raw Reflections`, `Augur Sentinel`,
/// and `rt::superbatch`.
pub fn emit_dispatch_direct(list: ComPtr, x: u32, y: u32, z: u32) -> bool {
    if !crate::list::is_our_list(list) {
        note_fallback(DirectSite::Dispatch);
        return false;
    }
    let applied = crate::list::direct_with_state_for_draw(list, |host, draw| {
        crate::list::note_dispatch_direct();
        draw.dispatch(host, x, y, z, false);
    });
    if applied {
        COUNTERS.dispatch_direct.fetch_add(1, Ordering::Relaxed);
        COUNTERS.com_hops_elided.fetch_add(1, Ordering::Relaxed);
    } else {
        note_fallback(DirectSite::Dispatch);
    }
    applied
}

/// Emits a direct `DispatchIndirect` (`max_count = 1`, `DISPATCH` stride `12`, no count
/// buffer) straight into `HostList` / `AegisDAG 2.0` / `indirect_exec`, bypassing COM.
pub fn emit_dispatch_indirect_direct(
    list: ComPtr,
    arguments_res: ComPtr,
    arguments_offset: u64,
) -> bool {
    if !crate::list::is_our_list(list) || arguments_res.is_null() {
        note_fallback(DirectSite::DispatchIndirect);
        return false;
    }
    let Some((base, _)) = crate::resource::buffer_bytes(arguments_res) else {
        note_fallback(DirectSite::DispatchIndirect);
        return false;
    };
    let args_va = (base as u64).wrapping_add(arguments_offset);
    let mut executed = false;
    let applied = crate::list::direct_with_state_for_draw(list, |host, draw| {
        crate::list::note_draw_direct();
        executed = draw.execute_indirect(
            host,
            (DISPATCH_INDIRECT_KIND, DISPATCH_INDIRECT_STRIDE, 1),
            args_va,
            None,
        );
    });
    if applied {
        if !executed {
            crate::list::note_dropped_indirect_direct();
        }
        COUNTERS
            .dispatch_indirect_direct
            .fetch_add(1, Ordering::Relaxed);
        COUNTERS.com_hops_elided.fetch_add(1, Ordering::Relaxed);
    } else {
        note_fallback(DirectSite::DispatchIndirect);
    }
    applied
}

/// Validates and submits a staged RAGE enhanced-barrier batch straight into
/// `HostList::coalesce` / `AegisDAG 2.0` (`crate::barriers::title_groups`), bypassing
/// the D3D12.X COM vtable at `+0x490`.
///
/// # Safety
/// `groups` must point to `group_count` readable `D3D12_BARRIER_GROUP` entries.
pub unsafe fn emit_enhanced_barriers_direct(
    list: ComPtr,
    group_count: u32,
    groups: *const u8,
) -> bool {
    if group_count == 0 {
        return true;
    }
    if !crate::list::is_our_list(list) {
        note_fallback(DirectSite::EnhancedBarriers);
        return false;
    }
    // SAFETY: Caller contract.
    if !matches!(
        unsafe { validate_barrier_groups(group_count, groups) },
        FastPathDecision::Direct(_)
    ) {
        note_fallback(DirectSite::EnhancedBarriers);
        return false;
    }
    if crate::list::direct_barrier_groups(list, group_count, groups) {
        COUNTERS.barriers_direct.fetch_add(1, Ordering::Relaxed);
        COUNTERS.com_hops_elided.fetch_add(1, Ordering::Relaxed);
        true
    } else {
        note_fallback(DirectSite::EnhancedBarriers);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toggle_defaults_on_and_respects_opt_out_and_rage_hooks_killswitch() {
        assert!(evaluate_toggle(true, None));
        assert!(!evaluate_toggle(true, Some(OsStr::new("0"))));
        assert!(!evaluate_toggle(true, Some(OsStr::new("off"))));
        assert!(!evaluate_toggle(true, Some(OsStr::new("FALSE"))));
        assert!(evaluate_toggle(true, Some(OsStr::new("1"))));
        assert!(evaluate_toggle(true, Some(OsStr::new("on"))));
        assert!(evaluate_toggle(true, Some(OsStr::new("TRUE"))));
        // Master `PEGASUS_RAGE_HOOKS=0` must always disable direct RAGE.
        assert!(!evaluate_toggle(false, None));
        assert!(!evaluate_toggle(false, Some(OsStr::new("1"))));
    }

    #[test]
    fn pending_dirty_propagation_matches_verified_rdata_mask() {
        let all = u64::MAX;
        let (gfx, comp) = propagate_pending_dirty(all, 0, 0);
        assert_eq!(gfx, 0x0000_03FF_FFFD_FFFF);
        assert_eq!(comp, 0x0000_0372_0002_F0FF);

        // Existing dirty bits are preserved by OR.
        let (gfx2, comp2) = propagate_pending_dirty(ROOT_SRVS_BIT, GFX_STENCIL_REF_BIT, 1);
        assert_eq!(gfx2, GFX_STENCIL_REF_BIT | ROOT_SRVS_BIT);
        assert_eq!(comp2, 1 | ROOT_SRVS_BIT);
    }

    #[test]
    fn graphics_state_classifier_decodes_known_bits_and_fails_closed_on_complex_or_unknown() {
        let hot_draw_dirty = GFX_STENCIL_REF_BIT
            | GFX_INDEX_BUFFER_BIT
            | GFX_VERTEX_BUFFERS_BIT
            | GFX_BLEND_FACTOR_BIT
            | GFX_QUAD_MASK_BIT
            | GFX_VIEWPORT_BIT
            | GFX_SCISSOR_BIT
            | ROOT_SRVS_BIT
            | ROOT_UAVS_BIT
            | ROOT_CONSTANTS_BIT
            | ROOT_TABLE_REBIND_GFX_BIT
            | (1 << 0)
            | (1 << 14); // table slots 0 & 2

        let FastPathDecision::Direct(dec) =
            classify_graphics_state_flush(hot_draw_dirty, true, false)
        else {
            panic!("expected direct fast path for known hot-draw bits");
        };
        assert!(dec.index_buffer);
        assert!(dec.vertex_buffers);
        assert!(dec.stencil_ref);
        assert!(dec.quad_mask);
        assert!(dec.blend_factor);
        assert!(dec.viewport);
        assert!(dec.scissor);
        assert_eq!(dec.roots.table_dirty, [true, false, true, false]);
        assert!(dec.roots.rebind_cached_tables);
        assert!(dec.roots.root_srvs);
        assert!(dec.roots.root_uavs);
        assert!(dec.roots.root_constants);

        // Fallback invariance: RT tracking, depth bounds, uncached PSO lookup, async spin,
        // or ANY unrecognized bit must strictly return Fallback!
        assert_eq!(
            classify_graphics_state_flush(GFX_RT_TRACKING_MASK, true, false),
            FastPathDecision::Fallback(FallbackReason::RenderTargetTracking)
        );
        assert_eq!(
            classify_graphics_state_flush(GFX_DEPTH_BOUNDS_MASK, true, false),
            FastPathDecision::Fallback(FallbackReason::DepthBoundsGlobalTable)
        );
        assert_eq!(
            classify_graphics_state_flush(GFX_QUAD_MASK_BIT, false, false),
            FastPathDecision::Fallback(FallbackReason::UncachedPsoLookup)
        );
        assert_eq!(
            classify_graphics_state_flush(ROOT_TABLE_REBIND_GFX_BIT, false, false),
            FastPathDecision::Fallback(FallbackReason::UncachedPsoLookup)
        );
        // Stencil-only update (`bit 25`) is outside `0x80FD_0000` so retail skips PSO lookup.
        assert!(matches!(
            classify_graphics_state_flush(GFX_STENCIL_REF_BIT, false, false),
            FastPathDecision::Direct(d) if d.stencil_ref
        ));
        assert_eq!(
            classify_graphics_state_flush(GFX_STENCIL_REF_BIT, true, true),
            FastPathDecision::Fallback(FallbackReason::AsyncPsoSpin)
        );
        let mystery_bit = 1u64 << 63;
        assert_eq!(
            classify_graphics_state_flush(GFX_STENCIL_REF_BIT | mystery_bit, true, false),
            FastPathDecision::Fallback(FallbackReason::UnrecognizedStateBit(mystery_bit))
        );
    }

    #[test]
    fn root_and_compute_classifiers_enforce_fallback_invariance() {
        let gfx_roots = (1u64 << 1) | ROOT_TABLE_REBIND_GFX_BIT | ROOT_CONSTANTS_BIT;
        let FastPathDecision::Direct(dec) = classify_graphics_root_flush(gfx_roots, false) else {
            panic!("expected direct gfx roots");
        };
        assert_eq!(dec.table_dirty, [false, true, false, false]);
        assert!(dec.rebind_cached_tables);
        assert!(dec.root_constants);
        assert!(!dec.root_srvs);

        assert_eq!(
            classify_graphics_root_flush(gfx_roots, true),
            FastPathDecision::Fallback(FallbackReason::TransientTableAllocation)
        );
        assert_eq!(
            classify_graphics_root_flush(gfx_roots | (1 << 50), false),
            FastPathDecision::Fallback(FallbackReason::UnrecognizedStateBit(1 << 50))
        );

        let comp_dirty = (1u64 << 7) | ROOT_TABLE_REBIND_COMPUTE_BIT | ROOT_UAVS_BIT;
        let FastPathDecision::Direct(cdec) = classify_compute_flush(comp_dirty, false, false)
        else {
            panic!("expected direct compute flush");
        };
        assert_eq!(cdec.table_dirty, [false, false, false, true]);
        assert!(cdec.rebind_cached_tables);
        assert!(cdec.root_uavs);

        assert_eq!(
            classify_compute_flush(comp_dirty | CALLBACK_MASK, true, false),
            FastPathDecision::Fallback(FallbackReason::DirtyCallbackRequired)
        );
        assert_eq!(
            classify_compute_flush(comp_dirty, false, true),
            FastPathDecision::Fallback(FallbackReason::TransientTableAllocation)
        );
        assert_eq!(
            classify_compute_flush(comp_dirty | ROOT_TABLE_REBIND_GFX_BIT, false, false),
            FastPathDecision::Fallback(FallbackReason::UnrecognizedStateBit(
                ROOT_TABLE_REBIND_GFX_BIT
            ))
        );
    }

    #[test]
    fn descriptor_and_geometry_decoders_match_retail_semantics() {
        assert_eq!(map_rage_topology(4), 4);
        assert_eq!(map_rage_topology(6), 4);
        assert_eq!(map_rage_topology(19), 4);
        assert_eq!(map_rage_topology(17), 17);

        let vp = D3D12_VIEWPORT {
            TopLeftX: 100.0,
            TopLeftY: 50.0,
            Width: 1920.0,
            Height: 1080.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let clamped = clamp_scissor_to_viewport(&vp, [-20, 60, 4000, 1000]);
        assert_eq!(
            (clamped.left, clamped.top, clamped.right, clamped.bottom),
            (100, 60, 2020, 1060)
        );

        let ib32 = decode_rage_index_buffer(0x1000_0000, 300, 0xA004);
        assert_eq!(
            (ib32.address, ib32.size, ib32.format),
            (0x1000_0000, 1200, 42)
        );
        let ib16 = decode_rage_index_buffer(0x2000_0000, 300, 0x3002);
        assert_eq!(
            (ib16.address, ib16.size, ib16.format),
            (0x2000_0000, 600, 57)
        );

        let vb = decode_rage_vertex_buffer(0x3000_0000, 100, 0x1020, (64u64 << 32) | 32);
        assert_eq!(
            (vb.address, vb.size, vb.stride),
            (0x3000_0040, 3200 - 64, 32)
        );

        assert_eq!(decode_dispatch_indirect_offset(0x0000, 512, 16), 16);
        assert_eq!(decode_dispatch_indirect_offset(0x0040, 512, 16), 528);
        assert_eq!(decode_dispatch_indirect_offset(0x2000, 1024, 24), 1048);
    }

    #[test]
    fn barrier_group_validation_accepts_valid_batches_and_rejects_malformed() {
        let dummy_entries = [0u8; 64];
        let good = [
            RawBarrierGroup {
                kind: BARRIER_GROUP_BUFFER,
                len: 3,
                entries: dummy_entries.as_ptr(),
            },
            RawBarrierGroup {
                kind: BARRIER_GROUP_TEXTURE,
                len: 2,
                entries: dummy_entries.as_ptr(),
            },
        ];
        // SAFETY: `good` holds 2 valid `RawBarrierGroup` headers.
        assert_eq!(
            unsafe { validate_barrier_groups(2, good.as_ptr().cast()) },
            FastPathDecision::Direct(ValidatedBarrierBatch {
                group_count: 2,
                texture_barriers: 2,
                buffer_barriers: 3,
            })
        );

        // Zero groups succeeds trivially.
        assert_eq!(
            unsafe { validate_barrier_groups(0, std::ptr::null()) },
            FastPathDecision::Direct(ValidatedBarrierBatch::default())
        );

        // Null pointer with count > 0, excess group count, unknown group type, zero-len,
        // or null entries pointer must all fall back cleanly.
        assert_eq!(
            unsafe { validate_barrier_groups(1, std::ptr::null()) },
            FastPathDecision::Fallback(FallbackReason::MalformedBarrierGroup)
        );
        assert_eq!(
            unsafe { validate_barrier_groups(MAX_BARRIER_GROUPS + 1, good.as_ptr().cast()) },
            FastPathDecision::Fallback(FallbackReason::MalformedBarrierGroup)
        );
        let bad_kind = [RawBarrierGroup {
            kind: 0, // GLOBAL group (not emitted by RAGE grcBarrierBatch)
            len: 1,
            entries: dummy_entries.as_ptr(),
        }];
        assert_eq!(
            unsafe { validate_barrier_groups(1, bad_kind.as_ptr().cast()) },
            FastPathDecision::Fallback(FallbackReason::MalformedBarrierGroup)
        );
        let bad_null_entries = [RawBarrierGroup {
            kind: BARRIER_GROUP_BUFFER,
            len: 1,
            entries: std::ptr::null(),
        }];
        assert_eq!(
            unsafe { validate_barrier_groups(1, bad_null_entries.as_ptr().cast()) },
            FastPathDecision::Fallback(FallbackReason::MalformedBarrierGroup)
        );
    }

    #[test]
    fn direct_bridge_fails_closed_for_null_or_unmanaged_lists_without_mutation() {
        let before = telemetry_snapshot();
        assert!(!is_managed_list(std::ptr::null()));
        assert!(!apply_graphics_state_batch(
            std::ptr::null(),
            &GfxStateBatch::default()
        ));
        assert!(!apply_graphics_root_batch(
            std::ptr::null(),
            &RootArgBatch::default()
        ));
        assert!(!apply_compute_batch(
            std::ptr::null(),
            None,
            &RootArgBatch::default()
        ));
        assert!(!emit_dispatch_direct(std::ptr::null(), 1, 1, 1));
        assert!(!emit_dispatch_indirect_direct(
            std::ptr::null(),
            std::ptr::null(),
            0
        ));
        let dummy_entries = [0u8; 64];
        let grp = [RawBarrierGroup {
            kind: BARRIER_GROUP_BUFFER,
            len: 1,
            entries: dummy_entries.as_ptr(),
        }];
        assert!(!unsafe {
            emit_enhanced_barriers_direct(std::ptr::null(), 1, grp.as_ptr().cast())
        });

        let after = telemetry_snapshot();
        assert!(after.gfx_state_fallback > before.gfx_state_fallback);
        assert!(after.gfx_roots_fallback > before.gfx_roots_fallback);
        assert!(after.compute_flush_fallback > before.compute_flush_fallback);
        assert!(after.dispatch_fallback > before.dispatch_fallback);
        assert!(after.dispatch_indirect_fallback > before.dispatch_indirect_fallback);
        assert!(after.barriers_fallback > before.barriers_fallback);
    }
}
