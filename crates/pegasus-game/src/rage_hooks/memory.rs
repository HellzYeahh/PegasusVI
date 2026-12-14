//! Memory-subsystem hook specifications: GPU buffer pieces, streaming pager,
//! write-combined heap tracking, console pool capacities, and range allocator fixes.

use super::{ByteRewrite, DetourTarget, ImgRva, IndexSlice, StructOff};

/// Helper function RVAs called by our GPU buffer-piece replacements (`apps/pegasus/src/pieces.rs`).
#[derive(Debug, Clone, Copy)]
pub struct BufferPiecesCalls {
    pub alloc_gpu_memory: ImgRva,
    pub free_gpu_memory: ImgRva,
    pub wants_d3d_resource: ImgRva,
    pub check_hresult: ImgRva,
    pub view_pool_alloc: ImgRva,
    pub transient_page_release: ImgRva,
    pub plane_layout: ImgRva,
    pub bits_per_element: ImgRva,
    pub new_rw: ImgRva,
    pub alias_make_views: ImgRva,
    pub alias_views_release: ImgRva,
    pub buffer_release: ImgRva,
}

/// Static global RVAs read by GPU buffer-piece replacements.
#[derive(Debug, Clone, Copy)]
pub struct BufferPiecesGlobals {
    pub device: ImgRva,
    pub device_main: ImgRva,
    pub resource_iid: ImgRva,
    pub buffer_desc: ImgRva,
    pub window_a: ImgRva,
    pub window_size: ImgRva,
    pub window_b: ImgRva,
    pub placed_vtable: ImgRva,
    pub vertex_vtable: ImgRva,
}

/// GPU-resident buffer sub-allocation hook specification (`pegasus_gpu::pieces`).
#[derive(Debug, Clone, Copy)]
pub struct BufferPiecesSpec {
    pub create: DetourTarget,
    pub lock: DetourTarget,
    pub graphics_root_view: DetourTarget,
    pub compute_root_view: DetourTarget,
    pub bvh_geometry: DetourTarget,
    pub uav_alias: DetourTarget,
    pub loads: &'static [ByteRewrite],
    pub calls: BufferPiecesCalls,
    pub globals: BufferPiecesGlobals,
    pub graphics_address_at: StructOff,
    pub graphics_size_at: StructOff,
    pub graphics_dirty_at: StructOff,
    pub graphics_page_at: StructOff,
    pub compute_address_at: StructOff,
    pub compute_size_at: StructOff,
    pub compute_dirty_at: StructOff,
}

/// Streaming pager physical chunk placement and release notifications.
#[derive(Debug, Clone, Copy)]
pub struct StreamedChunksSpec {
    pub place: DetourTarget,
    pub release: DetourTarget,
    pub release_map: DetourTarget,
    pub window_a: ImgRva,
    pub window_size: ImgRva,
    pub window_b: ImgRva,
    pub vertex_copy_fills: [DetourTarget; 3],
}

/// Title helpers called by the readback destination allocator replacement.
#[derive(Debug, Clone, Copy)]
pub struct PagerReadbackCalls {
    pub substitute: ImgRva,
    pub blocks: ImgRva,
    pub bits: ImgRva,
    pub getter: ImgRva,
    pub set_getter: ImgRva,
    pub copy_wanted: ImgRva,
    pub new16: ImgRva,
    pub plain_size: ImgRva,
}

/// Streaming pager replacement entry points and pool globals (`pegasus_gpu::pager`).
#[derive(Debug, Clone, Copy)]
pub struct StreamPagerSpec {
    pub init: DetourTarget,
    pub alloc_map: DetourTarget,
    pub free_map: DetourTarget,
    pub span_encode: DetourTarget,
    pub readback_dest: DetourTarget,
    pub readback_calls: PagerReadbackCalls,
    pub lock: ImgRva,
    pub lock_fn: ImgRva,
    pub unlock_fn: ImgRva,
    pub used: ImgRva,
    pub budget: ImgRva,
    pub starved: ImgRva,
    pub peak: ImgRva,
    pub categories: ImgRva,
    pub prereserved: ImgRva,
    pub prereserved_size: ImgRva,
    pub window_a: ImgRva,
    pub window_size: ImgRva,
    pub window_b: ImgRva,
}

type FlagMask8 = u8;

/// Open-lock ring diagnostics globals for WC-heap buffer rings.
#[derive(Debug, Clone, Copy)]
pub struct WatchedRingSpec {
    pub rings: IndexSlice,
    pub thread_flags: StructOff,
    pub thread_mask: FlagMask8,
    pub live_counter: ImgRva,
    pub snapshot_counter: ImgRva,
}

/// Write-combined heap CPU write-window hooks (`pegasus_gpu::wcheap`).
#[derive(Debug, Clone, Copy)]
pub struct WcHeapSpec {
    pub ring_lock: DetourTarget,
    pub unlock: DetourTarget,
    pub release: DetourTarget,
    pub ring_fill: DetourTarget,
    pub taken_rings: [DetourTarget; 4],
    pub object_rings: [DetourTarget; 1],
    pub buffer_release: DetourTarget,
    pub watched_rings: WatchedRingSpec,
}

/// Console render-target WC-heap and alias-pool capacity expansion targets.
#[derive(Debug, Clone, Copy)]
pub struct MemoryCapacitiesSpec {
    pub wc_heap: [(ImgRva, u64); 2],
    pub wc_heap_allocator: ImgRva,
    pub wc_heap_alloc: DetourTarget,
    pub wc_heap_free: DetourTarget,
    pub alias_pages: [(ImgRva, u8, u32); 2],
    pub alias_page_table: ImgRva,
    pub alias_page_table_uses: [(ImgRva, [u8; 3]); 4],
}

/// 16-bit range allocator lock-wrap and sentinel-index (`-1`) hardening specification.
#[derive(Debug, Clone, Copy)]
pub struct RangeAllocatorSpec {
    pub slot_ensure: DetourTarget,
    pub lock_object: ImgRva,
    pub lock: ImgRva,
    pub unlock: ImgRva,
    pub is_free_node_head: ByteRewrite,
    pub capacity: ImgRva,
    pub watermark: ImgRva,
    pub head_a: ImgRva,
    pub head_b: ImgRva,
}

/// TTDB per-frame texture streaming budget setter (`0x143BDD9B0` -> `0x149C3E1C0/C4/C8`).
#[derive(Debug, Clone, Copy)]
pub struct TtdbBudgetSpec {
    /// Mode setter writing gameplay (`ecx == 0`: `128/512/1024`) or load (`ecx == 1`: `1048576`) budgets.
    pub set_mode: DetourTarget,
    /// Base RVA of the three contiguous `u32` per-frame budget globals (`+0`, `+4`, `+8`).
    pub limits: ImgRva,
}
