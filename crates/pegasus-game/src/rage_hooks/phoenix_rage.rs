//! Byte-verified retail RAGE `grcContext` flush/emit hook catalog (`Pass 29C-2`).
//!
//! Covers the compact `grcContext` graphics state flush, graphics root-arg flush,
//! direct/async compute flushes, direct dispatch (`352` callers), dispatch-indirect
//! (`111` callers), and enhanced barrier staging/emission boundaries verified
//! directly against retail `game_scarlett_master.exe` v1.0.2.1.

use super::{ByteSlice, DetourTarget, ImgRva, StructOff};

/// Verified byte-exact offsets inside RAGE's per-thread `grcContext` structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrcContextLayout {
    /// Active compute pipeline/root state object (`*mut GrcComputeState`).
    pub compute_state_ptr: StructOff,
    /// Pending dirty bits broadcast onto `+0x12520` / `+0x12528` before dispatch/draw.
    pub pending_dirty_bits: StructOff,
    /// Graphics root SRV GPU virtual addresses (`[u64; 8]`).
    pub gfx_root_srv_vas: StructOff,
    /// Graphics root UAV GPU virtual addresses (`[u64; 8]`).
    pub gfx_root_uav_vas: StructOff,
    /// Compute root SRV GPU virtual addresses (`[u64; 8]`).
    pub compute_root_srv_vas: StructOff,
    /// Compute root UAV GPU virtual addresses (`[u64; 8]`).
    pub compute_root_uav_vas: StructOff,
    /// Optional dirty-state callback pointer (`fn(ctx, dirty, user)` when `dirty & 0x300_0000_0000 != 0`).
    pub dirty_callback_ptr: StructOff,
    /// Embedded async-compute `grcCmdBuf` sub-object.
    pub async_cmdbuf: StructOff,
    /// Desired blend factor `[f32; 4]`.
    pub gfx_blend_factor: StructOff,
    /// Active graphics pipeline/root state descriptor (`*mut GrcGraphicsState`).
    pub gfx_state_ptr: StructOff,
    /// Desired graphics PSO wrapper object (`*mut GrcPipelineObj`).
    pub gfx_pso_obj: StructOff,
    /// Desired viewport (`D3D12_VIEWPORT`, 24 bytes).
    pub gfx_viewport: StructOff,
    /// Active async-compute `ID3D12GraphicsCommandListX*` (`async_cmdbuf + 0x48`).
    pub async_cmdlist: StructOff,
    /// Desired scissor rect `[i32; 4]` (`left, top, width, height` before clamp).
    pub gfx_scissor: StructOff,
    /// Desired quad sample mask (`u64`).
    pub gfx_quad_mask: StructOff,
    /// Desired stencil reference (`u32`).
    pub gfx_stencil_ref: StructOff,
    /// Desired primitive topology byte (`u8`).
    pub gfx_topology: StructOff,
    /// Desired shading rate packed word (`u32`).
    pub gfx_shading_rate: StructOff,
    /// Cached blend factor `[f32; 4]`.
    pub gfx_blend_factor_cached: StructOff,
    /// Cached graphics PSO wrapper object.
    pub gfx_pso_obj_cached: StructOff,
    /// Cached viewport (`24` bytes).
    pub gfx_viewport_cached: StructOff,
    /// Cached scissor rect (`16` bytes).
    pub gfx_scissor_cached: StructOff,
    /// Cached quad sample mask (`u64`).
    pub gfx_quad_mask_cached: StructOff,
    /// Cached stencil reference (`u32`).
    pub gfx_stencil_ref_cached: StructOff,
    /// Cached primitive topology byte (`u8`).
    pub gfx_topology_cached: StructOff,
    /// Cached shading rate packed word (`u32`).
    pub gfx_shading_rate_cached: StructOff,
    /// Bound vertex buffer object pointers (`[*const GrcBuffer; 16]`).
    pub gfx_vb_ptrs: StructOff,
    /// Graphics dirty bitmask (`u64`).
    pub gfx_dirty_mask: StructOff,
    /// Compute dirty bitmask (`u64`, immediately following `gfx_dirty_mask`).
    pub compute_dirty_mask: StructOff,
    /// Active vertex buffer slot count (`u32`).
    pub gfx_vb_count: StructOff,
    /// Packed `(byte_offset << 32) | stride` entries per vertex buffer slot.
    pub gfx_vb_strides_offsets: StructOff,
    /// Bound index buffer object pointer (`*const GrcBuffer`).
    pub gfx_ib_ptr: StructOff,
    /// Non-zero when PSO wrapper async compilation requires spin wait (`[pso + 0x1D]`).
    pub async_pso_wait_flag: StructOff,
    /// Embedded direct-queue `grcCmdBuf` sub-object.
    pub direct_cmdbuf: StructOff,
    /// Active direct-queue `ID3D12GraphicsCommandListX*` (`direct_cmdbuf + 0x48`).
    pub direct_cmdlist: StructOff,
    /// Cached async-compute `ID3D12PipelineState*`.
    pub async_pso_cached: StructOff,
    /// Cached async-compute `ID3D12RootSignature*`.
    pub async_rs_cached: StructOff,
    /// Pre-allocated async-compute descriptor table GPU handles (`[u64; 4]`).
    pub async_table_prealloc: StructOff,
    /// Last-bound async-compute descriptor table GPU handles (`[u64; 4]`).
    pub async_table_cached: StructOff,
    /// Cached direct-queue `ID3D12PipelineState*` (shared by graphics & direct compute).
    pub direct_pso_cached: StructOff,
    /// Cached direct-compute `ID3D12RootSignature*`.
    pub direct_rs_cached: StructOff,
    /// Pre-allocated direct-queue descriptor table GPU handles (`[u64; 4]`).
    pub direct_table_prealloc: StructOff,
    /// Last-bound graphics descriptor table GPU handles (`[u64; 4]`).
    pub gfx_table_cached: StructOff,
    /// Async-compute root 32-bit constants staging array.
    pub async_compute_consts: StructOff,
    /// Direct-compute root 32-bit constants staging array.
    pub direct_compute_consts: StructOff,
    /// Last-bound direct-compute descriptor table GPU handles (`[u64; 4]`).
    pub direct_compute_table_cached: StructOff,
    /// Graphics root 32-bit constants staging array.
    pub gfx_consts: StructOff,
    /// Cached depth-order hint byte (`u8`).
    pub gfx_depth_order_cached: StructOff,
}

/// Verified byte-exact offsets inside RAGE's embedded `grcCmdBuf` structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrcCmdBufLayout {
    /// Active `ID3D12GraphicsCommandListX*` pointer.
    pub cmdlist_off: StructOff,
    /// Inline array of up to `256` `D3D12_BARRIER_GROUP` entries (`16` bytes each).
    pub barrier_groups_off: StructOff,
    /// Staged `D3D12_BARRIER_GROUP` count (`u32`, cap `256`).
    pub group_count_off: StructOff,
    /// Total staged barrier-count/cursor tail zeroed after `Barrier()` (`24` bytes from `group_count_off`).
    pub clear_tail_bytes: usize,
}

/// Verified retail `Pass 29C-2` Direct RAGE `grcContext` hook specification.
#[derive(Debug, Clone, Copy)]
pub struct PhoenixRageSpec {
    /// `0x0003_2520`: `grcContext::FlushGraphicsState(ctx, dirty_mask)`.
    pub flush_graphics_state: DetourTarget,
    /// `0x0003_2130`: `grcContext::FlushGraphicsRootArgs(ctx, dirty_mask)`.
    pub flush_graphics_root_args: DetourTarget,
    /// `0x0248_C2A0`: `grcContext::FlushComputeStateAndRoots(ctx)` (direct queue).
    pub flush_compute_direct: DetourTarget,
    /// `0x0248_C6B0`: `grcContext::FlushComputeStateAndRoots(ctx)` (async queue).
    pub flush_compute_async: DetourTarget,
    /// `0x0005_6A20`: `grcContext::Dispatch(ctx, x, y, z)` (direct queue, 352 callers).
    pub dispatch_direct: DetourTarget,
    /// `0x0248_CA90`: `grcContext::DispatchIndirect(ctx, buf, offset)` (direct queue, 111 callers).
    pub dispatch_indirect_direct: DetourTarget,
    /// `0x04E3_4020`: `grcCmdBuf::FlushEnhancedBarriers(cmdbuf)` fast-check leaf.
    pub flush_enhanced_barriers: DetourTarget,
    /// Full 14-byte body of `0x04E3_4020` verifying its `jne` target reaches `0x0003_20E0`.
    pub flush_enhanced_barriers_full_bytes: ByteSlice,
    /// `0x0003_20E0`: `grcCmdBuf::EmitEnhancedBarriers(cmdbuf)` (direct queue).
    pub emit_enhanced_barriers_direct: DetourTarget,
    /// `0x04DA_61B0`: `grcCmdBuf::EmitEnhancedBarriers(cmdbuf)` (async queue).
    pub emit_enhanced_barriers_async: DetourTarget,
    /// `.rdata` 16-byte SIMD dirty-bit broadcast mask (`[gfx_mask, compute_mask]`).
    pub dirty_mask_rva: ImgRva,
    pub dirty_mask_expected: [u8; 16],
    /// `.data` global `ID3D12CommandSignature*` used by `DispatchIndirect`.
    pub dispatch_indirect_sig_rva: ImgRva,
    pub ctx: GrcContextLayout,
    pub cmdbuf: GrcCmdBufLayout,
}

impl PhoenixRageSpec {
    /// Expected `[gfx_pending_mask, compute_pending_mask]` decoded from `.rdata`.
    pub const fn expected_dirty_masks(&self) -> (u64, u64) {
        let b = self.dirty_mask_expected;
        let gfx = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let comp = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
        (gfx, comp)
    }

    /// Resolves the `jne rel32` target encoded at bytes `7..13` of `0x04E3_4020`.
    pub fn flush_barriers_jne_target(&self) -> Option<ImgRva> {
        let bytes = self.flush_enhanced_barriers_full_bytes;
        if bytes.len() < 13 || bytes[7] != 0x0F || bytes[8] != 0x85 {
            return None;
        }
        let disp = i32::from_le_bytes([bytes[9], bytes[10], bytes[11], bytes[12]]) as i64;
        let next_ip = self.flush_enhanced_barriers.rva as i64 + 13;
        usize::try_from(next_ip + disp).ok()
    }
}
