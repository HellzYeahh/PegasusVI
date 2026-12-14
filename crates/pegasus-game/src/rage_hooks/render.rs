//! Render-pipeline hook specifications: render phases, descriptor tables,
//! viewports, upscaler mode, CPU copy-back textures, video planes, mip counters,
//! and GPU-resident heap-feed write notifications.

use super::{DetourTarget, ImgRva, IndexSlice, StructOff};
use crate::mip_catalog::DirectCallSite;

type PhaseNameMap = &'static [(u32, &'static str)];
type SlotCount = usize;
type FlagByte = u8;
type BitShift32 = u32;
type Mask32 = u32;
type Mask64 = u64;
type Count32 = u32;
type HeapSlot = usize;

/// Frame render-phase dispatch instrumentation (`frame_render_phase_invoke`).
#[derive(Debug, Clone, Copy)]
pub struct RenderPhasesSpec {
    pub invoke: DetourTarget,
    pub id: StructOff,
    pub names: PhaseNameMap,
}

/// Shared per-frame global shader binding table hooks (`g_desc_global_tables`).
#[derive(Debug, Clone, Copy)]
pub struct GlobalTablesSpec {
    pub binds: [DetourTarget; 2],
    pub written: ImgRva,
    pub blocks: SlotCount,
}

/// Transient and persistent descriptor-table fill hooks (`pegasus_gpu::tablefill`).
#[derive(Debug, Clone, Copy)]
pub struct DescriptorTablesSpec {
    pub fills: [DetourTarget; 2],
    pub objects: ImgRva,
    pub count: SlotCount,
    pub made: ImgRva,
    pub layout_at: StructOff,
    pub table_at: StructOff,
}

/// Active camera viewport table layout read by frame generation (`pegasus_gpu::dlssfg`).
#[derive(Debug, Clone, Copy)]
pub struct ViewportTableSpec {
    pub table: ImgRva,
    pub record: StructOff,
    pub index: [ImgRva; 2],
    pub thread_flags: StructOff,
    pub thread_mask: Mask32,
    pub camera: StructOff,
    pub perspective: StructOff,
}

/// Title upscaler backend selection and live frame-reset hooks (`pegasus_gpu::dlss`).
#[derive(Debug, Clone, Copy)]
pub struct UpscalerModeSpec {
    pub pick: DetourTarget,
    pub caps: ImgRva,
    pub render_size: DetourTarget,
    pub reset_sizes: DetourTarget,
    pub reset_request: ImgRva,
}

/// Title helper RVAs invoked by GPU-to-CPU copy-back replacements.
#[derive(Debug, Clone, Copy)]
pub struct CopyBackTitleCalls {
    pub bits_per_element: ImgRva,
    pub thread_id: ImgRva,
    pub uav_target_create: ImgRva,
    pub uav_target_create_square: ImgRva,
    pub query_item_buffer: ImgRva,
    pub fill_watersystemheightmap: ImgRva,
    pub fill_heightmap_bc7: ImgRva,
    pub fill_rgba8_256x128: ImgRva,
    pub gpu_address: ImgRva,
    pub cmdlist_begin: ImgRva,
    pub free: ImgRva,
}

/// Static global RVAs and context/TLS offsets read by copy-back replacements.
#[derive(Debug, Clone, Copy)]
pub struct CopyBackTitleGlobals {
    pub region_map_layout: ImgRva,
    pub views: [ImgRva; 3],
    pub query_sampler: ImgRva,
    pub query_scale: ImgRva,
    pub context_list: StructOff,
    pub context_begin: StructOff,
    pub tls_thread_id: StructOff,
    pub tls_thread_id_set: StructOff,
}

/// Water query set-B triple-buffered ring layout read by CPU samplers.
#[derive(Debug, Clone, Copy)]
pub struct WaterSetBSpec {
    pub slot: ImgRva,
    pub kinds: [(ImgRva, StructOff, usize); 3],
    pub record: StructOff,
    pub pointers: [StructOff; 2],
    pub written: StructOff,
}

/// GPU-written, CPU-sampled texture copy-back hook table (`apps/pegasus/src/copyback.rs`).
#[derive(Debug, Clone, Copy)]
pub struct CopyBackSpec {
    pub view_init: DetourTarget,
    pub views_setup: DetourTarget,
    pub target_create: DetourTarget,
    pub targets_a_clear: DetourTarget,
    pub copy_from_texture: DetourTarget,
    pub free_copy_dest: DetourTarget,
    pub query_item_create: DetourTarget,
    pub query_read: DirectCallSite,
    pub calls: CopyBackTitleCalls,
    pub globals: CopyBackTitleGlobals,
    pub region_sample: DetourTarget,
    pub set_b_sample: DetourTarget,
    pub set_b: WaterSetBSpec,
    pub set_a_sample: DetourTarget,
    pub set_a_pointers: IndexSlice,
}

/// Bink software video decoder plane-completion notification hook.
#[derive(Debug, Clone, Copy)]
pub struct VideoPlanesSpec {
    pub writeback: DetourTarget,
    pub no_textures_at: StructOff,
    pub state_at: StructOff,
    pub playing: FlagByte,
    pub set_at: StructOff,
    pub sets_at: StructOff,
    pub set_stride: StructOff,
    pub plane_stride: StructOff,
    pub sets: Count32,
    pub planes: Count32,
}

/// Diagnostic mip-streaming decision counters (`pegasus_gpu::texevents`).
#[derive(Debug, Clone, Copy)]
pub struct MipCountersSpec {
    pub add_entry: DetourTarget,
    pub eligible: DetourTarget,
    pub lower_caps: DetourTarget,
    pub expire: DetourTarget,
    pub release: DetourTarget,
    pub record_init: DetourTarget,
    pub set_band: DetourTarget,
    pub slots: ImgRva,
    pub classes: ImgRva,
    pub limits: ImgRva,
    pub starved: ImgRva,
    pub pressure: ImgRva,
    pub reserve: ImgRva,
    pub used: ImgRva,
    pub budget: ImgRva,
    pub step: ImgRva,
    pub view: ImgRva,
    pub scales: ImgRva,
    pub mip_bias: ImgRva,
    pub motion: ImgRva,
}

/// Per-view CPU instance-list layout populated in frame heap 5 during view finish.
#[derive(Debug, Clone, Copy)]
pub struct ViewItemsSpec {
    pub view_at: StructOff,
    pub lists: ImgRva,
    pub list_stride: StructOff,
    pub count_at: StructOff,
    pub entries_at: StructOff,
    pub entry: StructOff,
    pub entry_entity_at: StructOff,
    pub skip_at: StructOff,
    pub skip_bit: FlagByte,
    pub item_count_at: StructOff,
    pub items_at: StructOff,
    pub items_most: SlotCount,
    pub item_key_at: StructOff,
    pub view_shift: BitShift32,
    pub sub_shift: BitShift32,
    pub sub_mask: Mask32,
    pub lod_lists_at: StructOff,
    pub lods: SlotCount,
    pub list_entry: StructOff,
    pub record_count_at: StructOff,
    pub map: ImgRva,
    pub map_group: StructOff,
    pub entry_object_at: StructOff,
    pub pool_at: StructOff,
    pub pools: ImgRva,
    pub pool_stride_at: StructOff,
    pub pool_generations_at: StructOff,
}

/// Frame-heap base, atomic cursor state, and gpupool globals (`frameheap_init_layout`).
#[derive(Debug, Clone, Copy)]
pub struct FrameHeapSpec {
    pub base: ImgRva,
    pub state: ImgRva,
    pub buffers: ImgRva,
    pub buffer_stride: StructOff,
    pub buffer_slots: SlotCount,
    pub sizes: ImgRva,
    pub counts: ImgRva,
    pub written_back: [HeapSlot; 3],
    pub cards: [HeapSlot; 1],
    pub gpupool: ImgRva,
    pub gpupool_size: ImgRva,
}

/// Transient command-buffer page pool globals and linked-list offsets (R2).
#[derive(Debug, Clone, Copy)]
pub struct TransientPoolSpec {
    pub pool_base: ImgRva,
    pub pool_size: ImgRva,
    pub page_count: ImgRva,
    pub page_size: ImgRva,
    pub batch_entries_at: StructOff,
    pub entry_next_at: StructOff,
    pub entry_freed_at: StructOff,
    pub page_next_at: StructOff,
    pub page_memory_at: StructOff,
    pub entry_taken_at: StructOff,
    pub page_next_taken_at: StructOff,
    pub page_at: StructOff,
    pub cursor_at: StructOff,
    pub left_at: StructOff,
    pub trim: StructOff,
    pub context_cmdbuf_at: StructOff,
    pub submit_flag_at: StructOff,
    pub submit_flag: FlagByte,
}

/// Material constant-buffer handle & descriptor-table metadata inside the matcb pool (R3).
#[derive(Debug, Clone, Copy)]
pub struct MaterialInstSpec {
    pub handles_at: StructOff,
    pub handle: StructOff,
    pub stamp_at: StructOff,
    pub block_count_at: StructOff,
    pub block_sizes_at: StructOff,
    pub params_at: StructOff,
    pub param_stride: StructOff,
    pub param_block_at: StructOff,
    pub param_kind_at: StructOff,
    pub param_constant: FlagByte,
    pub table_slots_at: StructOff,
    pub table_slot: StructOff,
    pub view_index_base: ImgRva,
    pub bind_root_at: StructOff,
    pub bind_view_at: StructOff,
    pub bind_textures_at: StructOff,
    pub no_root_constant: FlagByte,
}

/// 48-byte GPU record pool metadata (R3, `gpupool_record48_rebuild_q`).
#[derive(Debug, Clone, Copy)]
pub struct RecordPoolSpec {
    pub rebuild_at: StructOff,
    pub index_mask: Mask64,
    pub pool: ImgRva,
    pub records_at: StructOff,
    pub stride_at: StructOff,
    pub record: StructOff,
}

/// Complete graphics-heap write-notification hook catalog (`pegasus_gpu::heapfeed`).
#[derive(Debug, Clone, Copy)]
pub struct HeapEventsSpec {
    pub writeback: DetourTarget,
    pub flip: DetourTarget,
    pub enqueue_lists: DetourTarget,
    pub enqueue_batch: DetourTarget,
    pub discard_batch: DetourTarget,
    pub kick: DetourTarget,
    pub kick_async: DetourTarget,
    pub end_phase_submit: DetourTarget,
    pub material_create: DetourTarget,
    pub material_set_param: DetourTarget,
    pub material_copy_param: DetourTarget,
    pub material_set_texture: DetourTarget,
    pub material_rebuild_textures: DetourTarget,
    pub material_bind: DetourTarget,
    pub hit_record: DetourTarget,
    pub hit_table_at: StructOff,
    /// RVA of the global `grcRtHitRecord*` table pointer (`0x0840_63D8` on retail).
    pub hit_record_table_ptr: ImgRva,
    /// RVA of the global `u16` hit-record entry count (`0x0840_D918` on retail).
    pub hit_record_table_count: ImgRva,
    pub record_rebuild: DetourTarget,
    pub drawpacket_build: DetourTarget,
    pub view_finish: DetourTarget,
    pub view_items: ViewItemsSpec,
    pub frame_heaps: FrameHeapSpec,
    pub transient: TransientPoolSpec,
    pub materials: MaterialInstSpec,
    pub record_pool: RecordPoolSpec,
    pub draw_record_at: StructOff,
    pub draw_record: StructOff,
}
