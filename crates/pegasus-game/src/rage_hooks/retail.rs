//! Verified hook catalog for retail `game_scarlett_master.exe` (Xbox Series 1.0.2.1).
//!
//! All image RVAs are formatted as 8-digit hex offsets from image base (`0x0000_0000`)
//! and every displaced prologue or byte rewrite is checked byte-for-byte before patching.

use super::crash_shields::{
    CrashShieldsSpec, DrawRecordPoolShieldSpec, FrameYieldGuardSpec, ScriptVmGuardSpec,
    VisibleObjectListGuardSpec,
};
use super::gameplay::{
    AudioMixUnlockSpec, CpuTurboSpec, CsmQualitySpec, GiProbeLatchSpec, GiUltraFixSpec,
    HairTileShadowsSpec, LodScalePersistSpec, MipStreamingSpec, PostFxSpec, RainHeightSpec,
    RtDistantFullSpec, SamplerRebuildSpec, SettingsMgrSpec, SharpenMirrorSpec, SpeechDiagSpec,
    TimecycleHookSpec, TreeLodClampSpec,
};
use super::memory::{
    BufferPiecesCalls, BufferPiecesGlobals, BufferPiecesSpec, MemoryCapacitiesSpec,
    PagerReadbackCalls, RangeAllocatorSpec, StreamPagerSpec, StreamedChunksSpec, TtdbBudgetSpec,
    WatchedRingSpec, WcHeapSpec,
};
use super::phoenix_clwb::RETAIL_PHOENIX_CLWB;
use super::phoenix_rage::{GrcCmdBufLayout, GrcContextLayout, PhoenixRageSpec};
use super::render::{
    CopyBackSpec, CopyBackTitleCalls, CopyBackTitleGlobals, DescriptorTablesSpec, FrameHeapSpec,
    GlobalTablesSpec, HeapEventsSpec, MaterialInstSpec, MipCountersSpec, RecordPoolSpec,
    RenderPhasesSpec, TransientPoolSpec, UpscalerModeSpec, VideoPlanesSpec, ViewItemsSpec,
    ViewportTableSpec, WaterSetBSpec,
};
use super::{
    BuildHookCatalog, ByteRewrite, CallSite, DetourTarget, byte_rewrite, fn_detour, fn_detour_rip,
};

// Shared canonical x86-64 Win64 prologue byte patterns verified across retail build.
const PRO_R15_R14_R13_R12: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
const PRO_R15_R14_R13: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
const PRO_R15_R14_R12: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54];
const PRO_R15_R14_RSI: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x56];
const PRO_R15_R14_RSI_RDI: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57];
const PRO_R14_RSI_RDI_RBX: &[u8] = &[0x41, 0x56, 0x56, 0x57, 0x53];
const PRO_R14_RSI_RDI_RBP_RBX: &[u8] = &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53];
const PRO_RSI_SUB20: &[u8] = &[0x56, 0x48, 0x83, 0xEC, 0x20];
const PRO_RSI_RDI_RBX_SUB20: &[u8] = &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20];
const PRO_RSI_RDI_RBX_SUB30: &[u8] = &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30];

const CB_ALIGN_SITES: &[usize] = &[
    0x04D9_F530,
    0x04EE_CCD0,
    0x0003_78DD,
    0x0004_C11D,
    0x0248_D6ED,
    0x0248_D79D,
];

const fn phase_entry(phase_id: u32, label: &'static str) -> (u32, &'static str) {
    (phase_id, label)
}

/// Retail RAGE render phase index-to-label catalog grouped by pipeline stage.
const RENDER_PHASE_NAMES: &[(u32, &str)] = &[
    // Frame orchestration & preamble
    phase_entry(32, "preamble"),
    phase_entry(62, "begin of the frame's draws"),
    phase_entry(64, "end of the frame's draws"),
    phase_entry(45, "meshlet flush"),
    // G-Buffer & geometry rasterization
    phase_entry(35, "g-buffer"),
    phase_entry(65, "g-buffer, depth prepass"),
    phase_entry(66, "g-buffer, first"),
    phase_entry(69, "g-buffer, batch lod"),
    phase_entry(70, "g-buffer, lod"),
    phase_entry(73, "g-buffer, cutout"),
    phase_entry(74, "g-buffer, decals"),
    phase_entry(76, "g-buffer, trees"),
    phase_entry(77, "g-buffer, grass"),
    phase_entry(79, "g-buffer, hair"),
    phase_entry(82, "g-buffer, last"),
    phase_entry(9, "trees"),
    // Shadow maps & ray-traced shadows
    phase_entry(21, "paraboloid shadows"),
    phase_entry(22, "cascade shadows"),
    phase_entry(23, "cascade shadows 0"),
    phase_entry(24, "cascade shadows 1"),
    phase_entry(25, "cascade shadows 2"),
    phase_entry(26, "cascade shadows 3"),
    phase_entry(46, "ray-traced local shadows"),
    phase_entry(47, "ray-traced directional shadows"),
    phase_entry(48, "hair cascade shadows"),
    // Lighting, reflections, water & scene composite
    phase_entry(1, "lighting"),
    phase_entry(19, "indirect lighting"),
    phase_entry(18, "reflection map"),
    phase_entry(43, "mirror reflection"),
    phase_entry(17, "water surface"),
    phase_entry(10, "scene"),
    phase_entry(11, "scene, water"),
    phase_entry(15, "scene, post effects"),
    // World simulation, terrain & camera post
    phase_entry(33, "terrain virtual texture"),
    phase_entry(34, "height map"),
    phase_entry(38, "ped damage"),
    phase_entry(40, "rain update"),
    phase_entry(41, "rain collision map"),
    phase_entry(44, "trail map"),
    phase_entry(59, "lens distortion"),
    // HUD, UI, video & script overlays
    phase_entry(2, "radar"),
    phase_entry(6, "video"),
    phase_entry(7, "script"),
    phase_entry(29, "phone"),
    phase_entry(30, "hud"),
    phase_entry(31, "front end"),
];

const PIECE_LOAD_REWRITES: &[ByteRewrite] = &[
    byte_rewrite(
        0x0003_3EF9,
        &[0x48, 0x8B, 0x50, 0x18],
        &[0x48, 0x8B, 0x50, 0x38],
    ),
    byte_rewrite(
        0x0003_433E,
        &[0x49, 0x8B, 0x51, 0x18],
        &[0x49, 0x8B, 0x51, 0x38],
    ),
    byte_rewrite(
        0x009D_3995,
        &[0x48, 0x8B, 0x50, 0x18],
        &[0x48, 0x8B, 0x50, 0x38],
    ),
    byte_rewrite(
        0x00EF_5F6F,
        &[0x48, 0x8B, 0x50, 0x18],
        &[0x48, 0x8B, 0x50, 0x38],
    ),
    byte_rewrite(
        0x0142_01C5,
        &[0x48, 0x8B, 0x56, 0x18],
        &[0x48, 0x8B, 0x56, 0x38],
    ),
    byte_rewrite(
        0x039D_B069,
        &[0x49, 0x8B, 0x57, 0x18],
        &[0x49, 0x8B, 0x57, 0x38],
    ),
    byte_rewrite(
        0x039D_B2F6,
        &[0x48, 0x8B, 0x57, 0x18],
        &[0x48, 0x8B, 0x57, 0x38],
    ),
    byte_rewrite(
        0x03A0_0EFC,
        &[0x48, 0x8B, 0x50, 0x18],
        &[0x48, 0x8B, 0x50, 0x38],
    ),
    byte_rewrite(
        0x043C_5937,
        &[0x49, 0x8B, 0x54, 0x24, 0x18],
        &[0x49, 0x8B, 0x54, 0x24, 0x38],
    ),
    byte_rewrite(
        0x04B9_5C27,
        &[0x48, 0x8B, 0x57, 0x18],
        &[0x48, 0x8B, 0x57, 0x38],
    ),
    byte_rewrite(
        0x04E9_6CBB,
        &[0x48, 0x8B, 0x50, 0x18],
        &[0x48, 0x8B, 0x50, 0x38],
    ),
    byte_rewrite(
        0x04F8_01C6,
        &[0x48, 0x8B, 0x50, 0x18],
        &[0x48, 0x8B, 0x50, 0x38],
    ),
    byte_rewrite(
        0x0325_A33B,
        &[0x48, 0x8B, 0x50, 0x18],
        &[0x48, 0x8B, 0x50, 0x38],
    ),
];

const RETAIL_PIECES: BufferPiecesSpec = BufferPiecesSpec {
    create: fn_detour(0x0006_DC20, PRO_R15_R14_RSI),
    lock: fn_detour(0x0512_1690, PRO_R15_R14_R13),
    graphics_root_view: fn_detour(0x04F8_0240, PRO_RSI_RDI_RBX_SUB20),
    compute_root_view: fn_detour_rip(
        0x0248_FF90,
        &[0x4C, 0x8B, 0x0D, 0x29, 0xDB, 0x98, 0x07],
        &[3],
    ),
    bvh_geometry: fn_detour(0x04EE_0430, PRO_R15_R14_RSI),
    uav_alias: fn_detour(0x006E_B570, PRO_R14_RSI_RDI_RBX),
    loads: PIECE_LOAD_REWRITES,
    calls: BufferPiecesCalls {
        alloc_gpu_memory: 0x0247_4690,
        free_gpu_memory: 0x0010_86B0,
        wants_d3d_resource: 0x055A_C2B0,
        check_hresult: 0x04E9_B660,
        view_pool_alloc: 0x0006_DE60,
        transient_page_release: 0x04DA_9F50,
        plane_layout: 0x0512_1980,
        bits_per_element: 0x04D9_F3C0,
        new_rw: 0x006E_BAA0,
        alias_make_views: 0x006E_B6B0,
        alias_views_release: 0x0119_0230,
        buffer_release: 0x04FA_F600,
    },
    globals: BufferPiecesGlobals {
        device: 0x075D_F048,
        device_main: 0x0875_9D00,
        resource_iid: 0x063F_A690,
        buffer_desc: 0x0615_C080,
        window_a: 0x09E1_DAC0,
        window_size: 0x09E1_DAC8,
        window_b: 0x09E1_DAD0,
        placed_vtable: 0x061E_0350,
        vertex_vtable: 0x065F_6FB0,
    },
    graphics_address_at: 0x0000_DA40,
    graphics_size_at: 0x0000_DA60,
    graphics_dirty_at: 0x0000_0024,
    graphics_page_at: 0x0004_7A00,
    compute_address_at: 0x0000_DAC0,
    compute_size_at: 0x0000_DAE0,
    compute_dirty_at: 0x0001_252C,
};

const VERTEX_COPY_HOOKS: [DetourTarget; 3] = [
    fn_detour(0x009B_1CC0, PRO_R15_R14_R13_R12),
    fn_detour(0x00F8_33E0, PRO_R15_R14_R13_R12),
    fn_detour(0x0336_1680, PRO_R15_R14_R13_R12),
];

const RETAIL_STREAMED: StreamedChunksSpec = StreamedChunksSpec {
    place: fn_detour_rip(
        0x050F_75C0,
        &[0x48, 0x8B, 0x05, 0xF9, 0x64, 0xD2, 0x04],
        &[3],
    ),
    release: fn_detour(0x04F8_EB60, &[0x48, 0x81, 0xEC, 0x98, 0x00, 0x00, 0x00]),
    release_map: fn_detour(0x04F8_EA40, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53]),
    window_a: 0x09E1_DAC0,
    window_size: 0x09E1_DAC8,
    window_b: 0x09E1_DAD0,
    vertex_copy_fills: VERTEX_COPY_HOOKS,
};

const RETAIL_PAGER: StreamPagerSpec = StreamPagerSpec {
    init: fn_detour(0x01E6_C110, PRO_R15_R14_R13_R12),
    alloc_map: fn_detour(0x0014_C640, PRO_R14_RSI_RDI_RBX),
    free_map: fn_detour(0x04F8_ED40, PRO_R15_R14_R13),
    span_encode: fn_detour(0x04FF_D920, PRO_R14_RSI_RDI_RBX),
    readback_dest: fn_detour(
        0x0097_99E0,
        &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53],
    ),
    readback_calls: PagerReadbackCalls {
        substitute: 0x0248_4B20,
        blocks: 0x0515_1F10,
        bits: 0x04D9_F3C0,
        getter: 0x0097_9BC0,
        set_getter: 0x0019_C380,
        copy_wanted: 0x04F6_68F0,
        new16: 0x04F9_7130,
        plain_size: 0x0097_9820,
    },
    lock: 0x071B_FAD8,
    lock_fn: 0x0000_4B40,
    unlock_fn: 0x04D9_DAB0,
    used: 0x098D_26D8,
    budget: 0x09C3_E060,
    starved: 0x098D_26D0,
    peak: 0x075D_DB98,
    categories: 0x098D_26E0,
    prereserved: 0x071B_F970,
    prereserved_size: 0x071B_F980,
    window_a: 0x09E1_DAC0,
    window_size: 0x09E1_DAC8,
    window_b: 0x09E1_DAD0,
};

const TAKEN_RING_HOOKS: [DetourTarget; 4] = [
    fn_detour(
        0x05D1_58A0,
        &[0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00],
    ),
    fn_detour(0x0022_C990, PRO_R15_R14_R13_R12),
    fn_detour(0x015E_1170, &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x60]),
    fn_detour(0x00CB_C970, &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x50]),
];

const RETAIL_WCHEAP: WcHeapSpec = WcHeapSpec {
    ring_lock: fn_detour(0x0512_1550, PRO_RSI_RDI_RBX_SUB20),
    unlock: fn_detour(0x04E8_ABE0, &[0x49, 0x89, 0xC8, 0x48, 0x8B, 0x49, 0x10]),
    release: fn_detour(0x04FA_FE10, PRO_RSI_SUB20),
    ring_fill: fn_detour(0x0249_59D0, PRO_R15_R14_R12),
    taken_rings: TAKEN_RING_HOOKS,
    object_rings: [fn_detour(
        0x00CB_BFE0,
        &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x58],
    )],
    buffer_release: fn_detour(0x04FA_FDB0, &[0x56, 0x48, 0x83, 0xEC, 0x40]),
    watched_rings: WatchedRingSpec {
        rings: &[0x07BE_0328, 0x0AB5_6208],
        thread_flags: 0x0000_12D8,
        thread_mask: 0x06,
        live_counter: 0x0ABC_E29C,
        snapshot_counter: 0x0ABC_E2A8,
    },
};

const RETAIL_COPYBACK: CopyBackSpec = CopyBackSpec {
    view_init: fn_detour(0x01FE_2E30, PRO_RSI_RDI_RBX_SUB20),
    views_setup: fn_detour(
        0x04F4_1850,
        &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53],
    ),
    target_create: fn_detour(0x0291_3410, &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x38]),
    targets_a_clear: fn_detour(
        0x05EB_EA10,
        &[
            0x48, 0x83, 0xEC, 0x28, 0x48, 0x63, 0x05, 0xBD, 0x57, 0x7F, 0x01,
        ],
    ),
    copy_from_texture: fn_detour(0x0097_9650, PRO_RSI_RDI_RBX_SUB30),
    free_copy_dest: fn_detour(0x01F7_9130, PRO_RSI_SUB20),
    query_item_create: fn_detour(0x0292_60E0, PRO_RSI_RDI_RBX_SUB30),
    query_read: CallSite {
        rva: 0x0149_1356,
        bytes: [0xE8, 0xE5, 0x15, 0xB4, 0x03],
    },
    calls: CopyBackTitleCalls {
        bits_per_element: 0x04D9_F3C0,
        thread_id: 0x0000_63F0,
        uav_target_create: 0x0291_34E0,
        uav_target_create_square: 0x0291_34B0,
        query_item_buffer: 0x01FB_66C0,
        fill_watersystemheightmap: 0x000B_4760,
        fill_heightmap_bc7: 0x000B_46E0,
        fill_rgba8_256x128: 0x000B_4670,
        gpu_address: 0x04EC_C8F0,
        cmdlist_begin: 0x0018_8430,
        free: 0x04D9_C130,
    },
    globals: CopyBackTitleGlobals {
        region_map_layout: 0x07EC_8940,
        views: [0x07ED_03D0, 0x07EC_8950, 0x07ED_0410],
        query_sampler: 0x07EC_8678,
        query_scale: 0x0A91_D740,
        context_list: 0x0001_27C8,
        context_begin: 0x0001_2780,
        tls_thread_id: 0x0000_1438,
        tls_thread_id_set: 0x0000_1440,
    },
    region_sample: fn_detour(0x051D_CFF0, PRO_R15_R14_R13_R12),
    set_b_sample: fn_detour(0x0004_7640, PRO_R14_RSI_RDI_RBP_RBX),
    set_b: WaterSetBSpec {
        slot: 0x07B9_9A38,
        kinds: [
            (0x07B9_96B0, 0x40, 1),
            (0x07B9_9770, 0x78, 2),
            (0x07B9_98D8, 0x40, 1),
        ],
        record: 0x0038,
        pointers: [0x0010, 0x0028],
        written: 0x0030,
    },
    set_a_sample: fn_detour(0x0124_E100, PRO_R15_R14_R13),
    set_a_pointers: &[0x0020, 0x0038, 0x0060, 0x0078, 0x00A0, 0x00B8],
};

const RETAIL_MIP_COUNTS: MipCountersSpec = MipCountersSpec {
    add_entry: fn_detour(0x000F_CFB0, PRO_R15_R14_R13),
    eligible: fn_detour(
        0x000F_CF00,
        &[0x56, 0x57, 0x81, 0xE1, 0xFF, 0x0F, 0x00, 0x00],
    ),
    lower_caps: fn_detour(0x03E4_5000, PRO_R15_R14_R13),
    expire: fn_detour(0x04E4_63F0, PRO_R15_R14_R13),
    release: fn_detour(0x04E3_AF50, PRO_RSI_SUB20),
    record_init: fn_detour(0x051A_C1F0, &[0x41, 0x56, 0x56, 0x57, 0x55]),
    set_band: fn_detour(0x04DA_C230, PRO_R15_R14_RSI_RDI),
    slots: 0x09C3_E108,
    classes: 0x09C3_E1D0,
    limits: 0x09C3_E1C0,
    starved: 0x098D_26D0,
    pressure: 0x098C_C2A6,
    reserve: 0x098C_C298,
    used: 0x098D_26D8,
    budget: 0x09C3_E060,
    step: 0x0AB5_D020,
    view: 0x0712_8818,
    scales: 0x0712_8834,
    mip_bias: 0x075B_3120,
    motion: 0x098D_7800,
};

const RETAIL_HEAP_EVENTS: HeapEventsSpec = HeapEventsSpec {
    writeback: fn_detour(0x04E4_B670, &[0x48, 0x8D, 0x44, 0x0A, 0xFF]),
    flip: fn_detour_rip(
        0x0267_84B0,
        &[0x0F, 0xB6, 0x05, 0x4D, 0x5E, 0x13, 0x05],
        &[3],
    ),
    enqueue_lists: fn_detour(0x002A_42D0, PRO_R15_R14_R13),
    enqueue_batch: fn_detour(0x0060_7530, PRO_R15_R14_R13),
    discard_batch: fn_detour(0x001F_6130, PRO_R15_R14_R13),
    kick: fn_detour(0x0005_7300, PRO_R15_R14_RSI),
    kick_async: fn_detour(0x0009_4460, PRO_R15_R14_RSI),
    end_phase_submit: fn_detour(0x0006_0780, &[0x56, 0x53, 0x48, 0x83, 0xEC, 0x28]),
    material_create: fn_detour(0x04F9_66A0, PRO_R15_R14_R13),
    material_set_param: fn_detour(0x04F9_6890, PRO_R15_R14_R13),
    material_copy_param: fn_detour(0x0128_08C0, PRO_R15_R14_R12),
    material_set_texture: fn_detour(0x04F6_69B0, PRO_R15_R14_R12),
    material_rebuild_textures: fn_detour(0x0249_A790, &[0x55, 0x41, 0x57, 0x41, 0x56]),
    material_bind: fn_detour(0x04DA_8BD0, PRO_R15_R14_R13),
    hit_record: fn_detour(0x04EE_0570, PRO_R15_R14_R13),
    hit_table_at: 0x0040,
    hit_record_table_ptr: 0x0840_63D8,
    hit_record_table_count: 0x0840_D918,
    record_rebuild: fn_detour(0x04F3_F640, PRO_R14_RSI_RDI_RBX),
    drawpacket_build: fn_detour(0x035A_3B80, PRO_R15_R14_R13),
    view_finish: fn_detour(0x0003_1890, PRO_R15_R14_R13),
    view_items: ViewItemsSpec {
        view_at: 0x0184,
        lists: 0x0856_3F08,
        list_stride: 0x0010,
        count_at: 0x0004,
        entries_at: 0x0008,
        entry: 0x0018,
        entry_entity_at: 0x0008,
        skip_at: 0x033C,
        skip_bit: 0x04,
        item_count_at: 0x02B0,
        items_at: 0x0160,
        items_most: 0x0017,
        item_key_at: 0x00A0,
        view_shift: 25u32,
        sub_shift: 23u32,
        sub_mask: 0x3,
        lod_lists_at: 0x0028,
        lods: 0x0004,
        list_entry: 0x0004,
        record_count_at: 0x0020,
        map: 0x0876_FC48,
        map_group: 0x0090,
        entry_object_at: 0x0000,
        pool_at: 0x0030,
        pools: 0x0ABB_E7C0,
        pool_stride_at: 0x0008,
        pool_generations_at: 0x0028,
    },
    frame_heaps: FrameHeapSpec {
        base: 0x077A_E310,
        state: 0x077A_E340,
        buffers: 0x077A_E1D0,
        buffer_stride: 0x0018,
        buffer_slots: 0x0003,
        sizes: 0x077A_E260,
        counts: 0x077A_E280,
        written_back: [1usize, 2, 3],
        cards: [4usize],
        gpupool: 0x077A_E390,
        gpupool_size: 0x077A_E398,
    },
    transient: TransientPoolSpec {
        pool_base: 0x075D_F1B8,
        pool_size: 0x075D_F1D0,
        page_count: 0x075D_F1C8,
        page_size: 0x075D_F1CC,
        batch_entries_at: 0x0058,
        entry_next_at: 0x0070,
        entry_freed_at: 0x0068,
        page_next_at: 0x0038,
        page_memory_at: 0x0010,
        entry_taken_at: 0x0060,
        page_next_taken_at: 0x0030,
        page_at: 0x0088,
        cursor_at: 0x0090,
        left_at: 0x0098,
        trim: 0x0080,
        context_cmdbuf_at: 0x0001_2780,
        submit_flag_at: 0x000C,
        submit_flag: 0x01,
    },
    materials: MaterialInstSpec {
        handles_at: 0x0030,
        handle: 0x0010,
        stamp_at: 0x0008,
        block_count_at: 0x0000,
        block_sizes_at: 0x0018,
        params_at: 0x0050,
        param_stride: 0x0010,
        param_block_at: 0x0008,
        param_kind_at: 0x000C,
        param_constant: 0x03,
        table_slots_at: 0x0CFD,
        table_slot: 0x0004,
        view_index_base: 0x0A94_3AA8,
        bind_root_at: 0x0000,
        bind_view_at: 0x0001,
        bind_textures_at: 0x0002,
        no_root_constant: 0xFFu8,
    },
    record_pool: RecordPoolSpec {
        rebuild_at: 0x0010,
        index_mask: 0x003F_FFFF,
        pool: 0x08F2_37C8,
        records_at: 0x0010,
        stride_at: 0x0020,
        record: 0x0030,
    },
    draw_record_at: 0x0060,
    draw_record: 0x005C,
};

const GLOBAL_TABLE_BINDS: [DetourTarget; 2] = [
    fn_detour(0x004D_5880, PRO_R15_R14_R13_R12),
    fn_detour(0x0010_2830, PRO_R15_R14_R13_R12),
];

const DESC_TABLE_FILLS: [DetourTarget; 2] = [
    fn_detour(0x04D9_EFD0, PRO_R15_R14_R13_R12),
    fn_detour(0x04EE_C8E0, PRO_R15_R14_R13_R12),
];

const ALIAS_PAGE_TABLE_REFS: [(usize, [u8; 3]); 4] = [
    (0x0247_3FA1, [0x4C, 0x8D, 0x1D]),
    (0x0247_4079, [0x4C, 0x8D, 0x1D]),
    (0x0247_40EC, [0x4C, 0x8D, 0x1D]),
    (0x05EB_278D, [0x4C, 0x8D, 0x05]),
];

const RAIN_READ_CALLS: [CallSite; 2] = [
    CallSite {
        rva: 0x0359_DEFD,
        bytes: [0xE8, 0x2E, 0xB5, 0xC0, 0xFD],
    },
    CallSite {
        rva: 0x0359_DF10,
        bytes: [0xE8, 0x1B, 0xB5, 0xC0, 0xFD],
    },
];

const AUDIO_MIX_JE_ORIG: [u8; 6] = [0x0F, 0x84, 0xAE, 0x05, 0x00, 0x00];
const AUDIO_MIX_UNLOCK_TAIL: [u8; 30] = [
    0x48, 0x89, 0xF9, 0x48, 0x81, 0xC4, 0x68, 0x04, 0x00, 0x00, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C,
    0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F, 0xC5, 0xF8, 0x77, 0xE9, 0x13, 0x5E, 0xB3, 0xFF,
];

pub(super) const RETAIL_SCARLETT_HOOKS: BuildHookCatalog = BuildHookCatalog {
    blake3: crate::RETAIL_SCARLETT_BLAKE3,
    constant_alignments: CB_ALIGN_SITES,
    pieces: Some(RETAIL_PIECES),
    streamed: Some(RETAIL_STREAMED),
    stream_pager: Some(RETAIL_PAGER),
    render_phases_create: Some(fn_detour(0x01D8_7EF0, PRO_R15_R14_RSI_RDI)),
    ingame_tick: Some(fn_detour(0x0081_2620, &[0x56, 0x48, 0x83, 0xEC, 0x30])),
    post_frame_token: Some(fn_detour_rip(
        0x0248_44D0,
        &[
            0x48, 0x83, 0xEC, 0x58, 0x48, 0x8B, 0x05, 0x2D, 0x9E, 0x86, 0x04,
        ],
        &[7],
    )),
    render_phases: Some(RenderPhasesSpec {
        invoke: fn_detour(0x043C_3890, &[0x8B, 0x51, 0x18, 0x48, 0x8B, 0x41, 0x08]),
        id: 0x001C,
        names: RENDER_PHASE_NAMES,
    }),
    global_tables: Some(GlobalTablesSpec {
        binds: GLOBAL_TABLE_BINDS,
        written: 0x0765_1190,
        blocks: 0x3E,
    }),
    descriptor_tables: Some(DescriptorTablesSpec {
        fills: DESC_TABLE_FILLS,
        objects: 0x0765_0D90,
        count: 0x7C,
        made: 0x0765_118C,
        layout_at: 0x0008,
        table_at: 0x0010,
    }),
    wcheap: Some(RETAIL_WCHEAP),
    viewports: Some(ViewportTableSpec {
        table: 0x0A94_BBB0,
        record: 0x0730,
        index: [0x0A21_0D10, 0x0A21_0D14],
        thread_flags: 0x0000_12D8,
        thread_mask: 0x0026,
        camera: 0x00C0,
        perspective: 0x06D0,
    }),
    subrender: Some(&crate::worker_scaling::RETAIL_SUBRENDER),
    capacities: Some(MemoryCapacitiesSpec {
        wc_heap: [(0x0618_6268, 0x4FD0_0000), (0x0618_62B8, 0x8970_0000)],
        wc_heap_allocator: 0x071C_2808,
        wc_heap_alloc: fn_detour(
            0x0221_A620,
            &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
        ),
        wc_heap_free: fn_detour(0x053E_A000, PRO_RSI_RDI_RBX_SUB20),
        alias_pages: [(0x01D4_88AC, 0xB8, 0x1290), (0x01D4_88B1, 0xBE, 0x2C60)],
        alias_page_table: 0x075E_AEE0,
        alias_page_table_uses: ALIAS_PAGE_TABLE_REFS,
    }),
    range_allocator: Some(RangeAllocatorSpec {
        slot_ensure: fn_detour(
            0x00BC_0380,
            &[
                0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x41, 0x8B, 0x68, 0x04, 0x4C, 0x89,
                0xC7,
            ],
        ),
        lock_object: 0x076B_8E70,
        lock: 0x0000_4B40,
        unlock: 0x04D9_DAB0,
        is_free_node_head: byte_rewrite(
            0x00AD_52DB,
            &[0x66, 0x39, 0x0D, 0x4E, 0x9D, 0x5B, 0x08, 0x74, 0x0A],
            &[0x66, 0x39, 0x0D, 0x4E, 0x9D, 0x5B, 0x08, 0x76, 0x0A],
        ),
        capacity: 0x0908_F01C,
        watermark: 0x0908_F02E,
        head_a: 0x0908_F030,
        head_b: 0x0908_F032,
    }),
    ttdb_budget: Some(TtdbBudgetSpec {
        set_mode: fn_detour(
            0x03BD_D9B0,
            &[
                0x83, 0xF9, 0x01, // cmp ecx, 1
                0xB8, 0x00, 0x00, 0x10, 0x00, // mov eax, 0x00100000
                0x41, 0xB9, 0x00, 0x04, 0x00, 0x00, // mov r9d, 0x00000400
            ],
        ),
        limits: 0x09C3_E1C0,
    }),
    upscaler_mode: Some(UpscalerModeSpec {
        pick: fn_detour_rip(
            0x007E_93F0,
            &[
                0x48, 0x83, 0xEC, 0x28, 0x80, 0x3D, 0x6D, 0xF0, 0x3A, 0x07, 0x00,
            ],
            &[6],
        ),
        caps: 0x07B9_846C,
        render_size: fn_detour(0x028E_F680, PRO_R14_RSI_RDI_RBX),
        reset_sizes: fn_detour(
            0x0261_92A0,
            &[0x56, 0x48, 0x81, 0xEC, 0x10, 0x02, 0x00, 0x00],
        ),
        reset_request: 0x075D_E420,
    }),
    bvh_alloc: Some(fn_detour(
        0x056A_BF90,
        &[0x48, 0x83, 0xEC, 0x28, 0xB2, 0x01],
    )),
    bvh_free: Some(fn_detour(0x00BF_AFB0, PRO_RSI_SUB20)),
    bvh_arena: Some(0x0842_0808),
    bvh_alloc_fail: Some(0x0840_DB20),
    view_pool_free: Some(fn_detour_rip(
        0x04FB_0580,
        &[0x48, 0x89, 0xC8, 0x48, 0x2B, 0x05, 0x5E, 0x6F, 0x63, 0x02],
        &[6],
    )),
    stream_band: Some(fn_detour(0x04F5_0520, &[0x45, 0x85, 0xC0, 0x74, 0x2C])),
    settings: Some(SettingsMgrSpec {
        apply: fn_detour(
            0x01D7_0C40,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
            ],
        ),
        update: fn_detour(0x00CA_B420, PRO_RSI_SUB20),
        needs_update: fn_detour(
            0x004F_6C90,
            &[0x8B, 0x91, 0x40, 0x08, 0x00, 0x00, 0xB0, 0x01],
        ),
        target_fps: fn_detour(0x0224_1FD0, &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x28]),
        current_at: 0x0000_0848,
        pending_flag_at: 0x0000_2488,
        restart_flag_at: 0x0000_248B,
        set_slot: 0x0000_0040,
        sharpen_mirror: Some(SharpenMirrorSpec {
            verify_rva: 0x0045_0701,
            verify_bytes: &[
                0xC5, 0xFA, 0x10, 0x80, 0xC8, 0x02, 0x00, 0x00, // vmovss xmm0, [rax+0x2c8]
                0xC5, 0xFA, 0x11, 0x05, 0xF3, 0x60, 0x6F,
                0x0A, // vmovss [rip+0xa6f60f3], xmm0
            ],
            global_rva: 0x0AB4_6804,
        }),
    }),
    copy_back: Some(RETAIL_COPYBACK),
    mip_counts: Some(RETAIL_MIP_COUNTS),
    video_planes: Some(VideoPlanesSpec {
        writeback: fn_detour(0x0532_F140, PRO_RSI_RDI_RBX_SUB20),
        no_textures_at: 0x0198,
        state_at: 0x01C4,
        playing: 0x09,
        set_at: 0x006C,
        sets_at: 0x0070,
        set_stride: 0x0050,
        plane_stride: 0x0010,
        sets: 3u32,
        planes: 5u32,
    }),
    heap_events: Some(RETAIL_HEAP_EVENTS),
    rain_height_range: Some(RainHeightSpec {
        prepare: fn_detour(0x0200_E050, &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x38]),
        reads: RAIN_READ_CALLS,
        range_at: 0x0000_0F50,
    }),
    speech: Some(SpeechDiagSpec {
        line_play: fn_detour(0x01AA_9BB0, PRO_R15_R14_R13),
        prepare_sound: fn_detour(0x02A9_B810, PRO_R15_R14_R12),
        prepare_with_dsp: fn_detour(0x02A9_C100, PRO_R14_RSI_RDI_RBP_RBX),
    }),
    audio_mix_unlock: Some(AudioMixUnlockSpec {
        rva: 0x0526_7747,
        bytes: AUDIO_MIX_JE_ORIG,
        tail: 0x0526_7C7F,
        tail_bytes: AUDIO_MIX_UNLOCK_TAIL,
        no_output: fn_detour(0x05A6_5430, PRO_RSI_RDI_RBX_SUB20),
    }),
    sphere_cull: Some(fn_detour(
        0x054C_03E0,
        &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x48],
    )),
    timecycle: Some(TimecycleHookSpec {
        // `TC_ApplyAllModifiers` (`0x140494CA0`, `extern "system" fn()`):
        // `push rsi; sub rsp, 0x20` (5 bytes, zero RIP-relative operands).
        apply_modifiers: fn_detour(0x0049_4CA0, PRO_RSI_SUB20),
        // `TC_CopyUpdateToRender` (`0x140229B00`):
        // `sub rsp, 0x28; lea rcx, [0x14AB4A400]; lea rdx, [0x14AB48D40]; mov r8d, 0x16C0`
        copy_verify_rva: 0x0022_9B00,
        copy_verify_bytes: &[
            0x48, 0x83, 0xEC, 0x28, 0x48, 0x8D, 0x0D, 0xF5, 0x08, 0x92, 0x0A, 0x48, 0x8D, 0x15,
            0x2E, 0xF2, 0x91, 0x0A, 0x41, 0xB8, 0xC0, 0x16, 0x00, 0x00,
        ],
        update_frame_rva: 0x0AB4_8D40,
        render_frame_rva: 0x0AB4_A400,
        frame_bytes: crate::timecycle::TIMECYCLE_FRAME_BYTES,
        var_info_table_rva: 0x065D_9A20,
        var_count: crate::timecycle::TIMECYCLE_VAR_COUNT,
        refl_rough_cap_rva: 0x06B4_DF60,
        // `vmovsd xmm0, qword ptr [rip + 0x035BF87D]` -> `0x146B4DF60`
        refl_rough_load_verify_rva: 0x0358_E6DB,
        refl_rough_load_verify_bytes: &[0xC5, 0xFB, 0x10, 0x05, 0x7D, 0xF8, 0x5B, 0x03],
        // `vmovaps xmmword ptr [rip + 0x04C608B4], xmm0` -> `0x146B4DF60`
        refl_rough_store_verify_rva: 0x01EE_D6A4,
        refl_rough_store_verify_bytes: &[0xC5, 0xF8, 0x29, 0x05, 0xB4, 0x08, 0xC6, 0x04],
    }),
    hair_tile_shadows: Some(HairTileShadowsSpec {
        // Verified retail 40-byte gate at `0x1403B10A5..0x1403B10CD`:
        // `cmp [0x148D7AAE0], 0; je +0x1a; mov cl, [0x148D59C29]; or cl, [0x148D59C28];
        //  mov eax, [rbp-0x10]; movzx ecx, cl; and ecx, 1; shl ecx, 0x1c; jmp +5;
        //  mov eax, [rbp-0x10]; xor ecx, ecx`
        rva: 0x003B_10A5,
        orig_bytes: [
            0x80, 0x3D, 0x34, 0x9A, 0x9C, 0x08, 0x00, 0x74, 0x1A, 0x8A, 0x0D, 0x75, 0x8B, 0x9A,
            0x08, 0x0A, 0x0D, 0x6E, 0x8B, 0x9A, 0x08, 0x8B, 0x45, 0xF0, 0x0F, 0xB6, 0xC9, 0x83,
            0xE1, 0x01, 0xC1, 0xE1, 0x1C, 0xEB, 0x05, 0x8B, 0x45, 0xF0, 0x31, 0xC9,
        ],
    }),
    tree_lod_clamp: Some(TreeLodClampSpec {
        // `0x140DC5580`: `push rsi; sub rsp, 0x70; vmovaps [rsp+0x60], xmm9` (11B, non-RIP)
        frame_update: fn_detour(
            0x00DC_5580,
            &[
                0x56, 0x48, 0x83, 0xEC, 0x70, 0xC5, 0x78, 0x29, 0x4C, 0x24, 0x60,
            ],
        ),
        // `0x140DC576F`: `vmulss xmm0, xmm0, dword ptr [rip + 0x5AF79C1]` -> `0x1468BD138`
        scale_mul_verify_rva: 0x00DC_576F,
        scale_mul_verify_bytes: &[0xC5, 0xFA, 0x59, 0x05, 0xC1, 0x79, 0xAF, 0x05],
        // `0x140DC577D`: `vmovss dword ptr [rip + 0x68B0FB3], xmm0` -> `0x147676738`
        mult_store_verify_rva: 0x00DC_577D,
        mult_store_verify_bytes: &[0xC5, 0xFA, 0x11, 0x05, 0xB3, 0x0F, 0x8B, 0x06],
        // `0x144E67210`: `sub rsp, 0x38; vmovaps [rsp+0x20], xmm6` (10B, non-RIP)
        switch_dist_fn: fn_detour(
            0x04E6_7210,
            &[0x48, 0x83, 0xEC, 0x38, 0xC5, 0xF8, 0x29, 0x74, 0x24, 0x20],
        ),
        // `0x144E671E0`: `test rcx,rcx; je +0x13; cmp word [rcx+0x2e], -1; je +0x0c;
        //  cmp byte [rcx+0x24], 0; je +6; vmovss xmm0, [rcx+0x30]; ret`
        far_dist_verify_rva: 0x04E6_71E0,
        far_dist_verify_bytes: &[
            0x48, 0x85, 0xC9, 0x74, 0x13, 0x66, 0x83, 0x79, 0x2E, 0xFF, 0x74, 0x0C, 0x80, 0x79,
            0x24, 0x00, 0x74, 0x06, 0xC5, 0xFA, 0x10, 0x41, 0x30, 0xC3,
        ],
        tree_lod_scale_rva: 0x068B_D138,
        scaled_dist_mult_rva: 0x0767_6738,
        soa_count_rva: 0x0767_66F4,
        soa_far_ptr_rva: 0x0767_66B8,
        soa_near_ptr_rva: 0x0767_66C8,
        arch_has_imposter_at: 0x24,
        arch_imposter_slot_at: 0x2E,
        arch_imposter_far_at: 0x30,
        arch_base_switch_at: 0x58,
    }),
    csm_quality: Some(CsmQualitySpec {
        // `CSM_GetRes` (`0x141CE8BB0`): `push rsi; push rdi; push rbx; sub rsp, 0x20` (7B, non-RIP)
        get_res_fn: fn_detour(0x01CE_8BB0, PRO_RSI_RDI_RBX_SUB20),
        // `0x141CE8BD8`: `shr esi, 1; test r8d, r8d; je +0xe; cmp esi, 0x401; mov eax, ...`
        halving_verify_rva: 0x01CE_8BD8,
        halving_verify_bytes: &[
            0xD1, 0xEE, 0x45, 0x85, 0xC0, 0x74, 0x0E, 0x81, 0xFE, 0x01, 0x04, 0x00, 0x00, 0xB8,
        ],
        // `.rdata` LUT `[1536, 1280, 2048, 4096]` at `0x1463DEFF8`
        res_lut_rva: 0x063D_EFF8,
        res_lut_expected_bytes: &[
            0x00, 0x06, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x10,
            0x00, 0x00,
        ],
        // `0x145AD0AAE`: `call 0x141CE8BB0` inside `CSM_ApplySettings`
        texel_scale_call_rva: 0x05AD_0AAE,
        texel_scale_call_bytes: &[0xE8, 0xFD, 0x80, 0x21, 0xFC],
        // `ApplyPssmSplitLambda` (`0x140CC1690`): `push r14; push rsi; push rdi; push rbx; sub rsp, 0x1c8` (12B)
        pssm_split_fn: fn_detour(
            0x00CC_1690,
            &[
                0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xC8, 0x01, 0x00, 0x00,
            ],
        ),
        // `0x14146E065`: `call 0x140CC1690` inside per-frame CSM cascade update
        pssm_call_verify_rva: 0x0146_E065,
        pssm_call_verify_bytes: &[0xE8, 0x26, 0x36, 0x85, 0xFF],
    }),
    gi_ultra_fix: Some(GiUltraFixSpec {
        q3_config_rva: 0x06B4_DA60,
        q2_config_rva: 0x06B4_D960,
        sr_upscale_rva: 0x06B4_DF58,
        sr_temporal_enable_rva: 0x06B4_DF28,
        sr_spatial_alpha_rva: 0x06B4_E020,
        // `GI_CREATE` (`0x141EE7BC0`): 12B non-RIP push prologue
        gi_create: fn_detour(
            0x01EE_7BC0,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
            ],
        ),
        get_render_width_rva: 0x007B_4DC0,
        get_render_height_rva: 0x007B_4D80,
        gi_probe_clamp_rva: 0x06B4_DC88,
        // `0x141EE803F`: `mov r15d, dword ptr [rip + 0x04C65C42]` -> `0x146B4DC88`
        gi_probe_clamp_load_verify_rva: 0x01EE_803F,
        gi_probe_clamp_load_verify_bytes: &[0x44, 0x8B, 0x3D, 0x42, 0x5C, 0xC6, 0x04],
        // `0x141EE805E`: `cmp r15d, esi; cmovae r15d, esi`
        gi_probe_clamp_cmov_verify_rva: 0x01EE_805E,
        gi_probe_clamp_cmov_verify_bytes: &[0x41, 0x39, 0xF7, 0x44, 0x0F, 0x43, 0xFE],
        // `0x141EEA8C7`: `mov dword ptr [rip + 0x04C633BB], eax` -> `0x146B4DC88`
        gi_probe_clamp_store_verify_rva: 0x01EE_A8C7,
        gi_probe_clamp_store_verify_bytes: &[0x89, 0x05, 0xBB, 0x33, 0xC6, 0x04],
        // `SR_CREATE` (`0x141EEA9E0`): 12B non-RIP push prologue
        sr_create: fn_detour(
            0x01EE_A9E0,
            &[
                0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53,
            ],
        ),
        // `SR_DESTROY` (`0x14358D170`): 12B non-RIP push prologue
        sr_destroy: fn_detour(
            0x0358_D170,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
            ],
        ),
        // `SR_UPSCALE_UPDATE` (`0x1415EB440`): 11B non-RIP prologue
        sr_upscale_update: fn_detour(
            0x015E_B440,
            &[
                0x56, 0x48, 0x83, 0xEC, 0x70, 0xC5, 0x78, 0x29, 0x44, 0x24, 0x60,
            ],
        ),
        // `SR_UPSCALE_GET` (`0x144F942D0`): `mov al, [rip + 0x01BB9C82]; ret` -> `0x146B4DF58`
        sr_upscale_get_verify_rva: 0x04F9_42D0,
        sr_upscale_get_verify_bytes: &[0x8A, 0x05, 0x82, 0x9C, 0xBB, 0x01, 0xC3],
        // `SR_CREATE` tile-list 2 alias branch (`0x141EECE61`): lea rax,[E680]; lea rcx,[E640]; lea rsi,[E660]
        sr_tile_list2_alias_verify_rva: 0x01EE_CE61,
        sr_tile_list2_alias_verify_bytes: &[
            0x48, 0x8D, 0x05, 0x18, 0x18, 0x88, 0x06, 0x48, 0x8D, 0x0D, 0xD1, 0x17, 0x88, 0x06,
            0x48, 0x8D, 0x35, 0xEA, 0x17, 0x88, 0x06, 0x48, 0xBB, 0x00, 0x00, 0x00, 0x00,
        ],
        // `SR_CREATE` Q3 full-res aliasing copy (`0x141EECE80`): copies E680->E640 & E6A0->E660
        sr_alias_copy_verify_rva: 0x01EE_CE80,
        sr_alias_copy_verify_bytes: &[
            0x49, 0x8B, 0x44, 0x05, 0x00, 0x49, 0x89, 0x44, 0x0D, 0x00, 0x48, 0x8D, 0x05, 0x0F,
            0x18, 0x88, 0x06, 0x49, 0x8B, 0x44, 0x05, 0x00, 0x49, 0x89, 0x44, 0x35, 0x00,
        ],
        // `SR_CREATE` flag stores (`0x141EED72C`): writes `0x146B4E020` and `0x146B4DF28`
        sr_create_flags_verify_rva: 0x01EE_D72C,
        sr_create_flags_verify_bytes: &[
            0x88, 0x15, 0xEE, 0x08, 0xC6, 0x04, 0x88, 0x1D, 0xF0, 0x07, 0xC6, 0x04, 0x89, 0x05,
        ],
        sr_tile_list2_buf_rva: 0x0876_E640,
        sr_tile_list1_buf_rva: 0x0876_E680,
        sr_tile_list2_view_rva: 0x0876_E660,
        sr_tile_list1_view_rva: 0x0876_E6A0,
        // Verified pointer slot arrays released in `SR_DESTROY` (`0x14358D170`), ordered with
        // primary Q3-aliased resource/view pairs first (`E640`/`E680`, `E660`/`E6A0`).
        sr_destroy_slot_arrays: &[
            (0x0876_E640, 4),
            (0x0876_E680, 4),
            (0x0876_E660, 4),
            (0x0876_E6A0, 4),
            (0x0876_E6C0, 4),
            (0x0876_E6E0, 4),
            (0x0876_E7A0, 4),
            (0x0876_E7C0, 4),
            (0x0876_E3E0, 4),
            (0x0876_E400, 4),
            (0x0876_E210, 4),
            (0x0876_E230, 4),
            (0x0876_E250, 4),
            (0x0876_E270, 4),
            (0x0876_E290, 4),
            (0x0876_E2B0, 4),
            (0x0876_E2D0, 4),
            (0x0876_E2F0, 4),
            (0x0876_E310, 4),
            (0x0876_E330, 4),
            (0x0876_E3A0, 4),
            (0x0876_E3C0, 4),
            (0x0876_E420, 4),
            (0x0876_E440, 4),
            (0x0876_E7E0, 6),
            (0x0876_E810, 6),
            (0x0876_E840, 4),
            (0x0876_E860, 4),
        ],
    }),
    phoenix_clwb: Some(RETAIL_PHOENIX_CLWB),
    phoenix_rage: Some(PhoenixRageSpec {
        // `grcContext::FlushGraphicsState` (`0x140032520`): 19B non-RIP prologue
        flush_graphics_state: fn_detour(
            0x0003_2520,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81,
                0xEC, 0x18, 0x03, 0x00, 0x00,
            ],
        ),
        // `grcContext::FlushGraphicsRootArgs` (`0x140032130`): 16B non-RIP prologue
        flush_graphics_root_args: fn_detour(
            0x0003_2130,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83,
                0xEC, 0x38,
            ],
        ),
        // `grcContext::FlushComputeStateAndRoots` Direct (`0x14248C2A0`): 16B non-RIP prologue
        flush_compute_direct: fn_detour(
            0x0248_C2A0,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83,
                0xEC, 0x38,
            ],
        ),
        // `grcContext::FlushComputeStateAndRoots` Async (`0x14248C6B0`): 16B non-RIP prologue
        flush_compute_async: fn_detour(
            0x0248_C6B0,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83,
                0xEC, 0x38,
            ],
        ),
        // `grcContext::Dispatch` Direct (`0x140056A20`, 352 callers): 16B non-RIP prologue
        dispatch_direct: fn_detour(
            0x0005_6A20,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83,
                0xEC, 0x28,
            ],
        ),
        // `grcContext::DispatchIndirect` Direct (`0x14248CA90`, 111 callers): 15B non-RIP prologue
        dispatch_indirect_direct: fn_detour(
            0x0248_CA90,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC,
                0x40,
            ],
        ),
        // `grcCmdBuf::FlushEnhancedBarriers` (`0x144E34020`): `cmp dword ptr [rcx+0x1b1a0], 0` (7B)
        flush_enhanced_barriers: fn_detour(
            0x04E3_4020,
            &[0x83, 0xB9, 0xA0, 0xB1, 0x01, 0x00, 0x00],
        ),
        flush_enhanced_barriers_full_bytes: &[
            0x83, 0xB9, 0xA0, 0xB1, 0x01, 0x00, 0x00, 0x0F, 0x85, 0xB3, 0xE0, 0x1F, 0xFB, 0xC3,
        ],
        // `grcCmdBuf::EmitEnhancedBarriers` Direct (`0x1400320E0`): `push rsi; sub rsp,0x20; mov rsi,rcx` (8B)
        emit_enhanced_barriers_direct: fn_detour(
            0x0003_20E0,
            &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCE],
        ),
        // `grcCmdBuf::EmitEnhancedBarriers` Async (`0x144DA61B0`): `push rsi; sub rsp,0x20; mov rsi,rcx` (8B)
        emit_enhanced_barriers_async: fn_detour(
            0x04DA_61B0,
            &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCE],
        ),
        dirty_mask_rva: 0x0615_C3A0,
        dirty_mask_expected: [
            0xFF, 0xFF, 0xFD, 0xFF, 0xFF, 0x03, 0x00, 0x00, 0xFF, 0xF0, 0x02, 0x00, 0x72, 0x03,
            0x00, 0x00,
        ],
        dispatch_indirect_sig_rva: 0x075E_75F0,
        ctx: GrcContextLayout {
            compute_state_ptr: 0x00010,
            pending_dirty_bits: 0x00020,
            gfx_root_srv_vas: 0x0DA40,
            gfx_root_uav_vas: 0x0DA80,
            compute_root_srv_vas: 0x0DAC0,
            compute_root_uav_vas: 0x0DB00,
            dirty_callback_ptr: 0x122C0,
            async_cmdbuf: 0x12300,
            gfx_blend_factor: 0x12310,
            gfx_state_ptr: 0x12328,
            gfx_pso_obj: 0x12330,
            gfx_viewport: 0x12338,
            async_cmdlist: 0x12348,
            gfx_scissor: 0x12350,
            gfx_quad_mask: 0x12360,
            gfx_stencil_ref: 0x12368,
            gfx_topology: 0x1237D,
            gfx_shading_rate: 0x12380,
            gfx_blend_factor_cached: 0x12390,
            gfx_pso_obj_cached: 0x123B0,
            gfx_viewport_cached: 0x123B8,
            gfx_scissor_cached: 0x123D0,
            gfx_quad_mask_cached: 0x123E0,
            gfx_stencil_ref_cached: 0x123E8,
            gfx_topology_cached: 0x123FD,
            gfx_shading_rate_cached: 0x12400,
            gfx_vb_ptrs: 0x12420,
            gfx_dirty_mask: 0x12520,
            compute_dirty_mask: 0x12528,
            gfx_vb_count: 0x12530,
            gfx_vb_strides_offsets: 0x12538,
            gfx_ib_ptr: 0x12638,
            async_pso_wait_flag: 0x126E2,
            direct_cmdbuf: 0x12780,
            direct_cmdlist: 0x127C8,
            async_pso_cached: 0x31CC8,
            async_rs_cached: 0x31CD0,
            async_table_prealloc: 0x31CE0,
            async_table_cached: 0x31D00,
            direct_pso_cached: 0x32148,
            direct_rs_cached: 0x32150,
            direct_table_prealloc: 0x32160,
            gfx_table_cached: 0x32180,
            async_compute_consts: 0x47120,
            direct_compute_consts: 0x475A0,
            direct_compute_table_cached: 0x479E0,
            gfx_consts: 0x47A48,
            gfx_depth_order_cached: 0x47A88,
        },
        cmdbuf: GrcCmdBufLayout {
            cmdlist_off: 0x48,
            barrier_groups_off: 0xA0,
            group_count_off: 0x1B1A0,
            clear_tail_bytes: 24,
        },
    }),
    crash_shields: Some(CrashShieldsSpec {
        visible_objects: VisibleObjectListGuardSpec {
            // `0x1425E6310`: `push rsi; push rdi; push rbx; mov eax, 0x20; vxorps xmm0, xmm0, xmm0`
            push_record: fn_detour(
                0x025E_6310,
                &[
                    0x56, 0x57, 0x53, 0xB8, 0x20, 0x00, 0x00, 0x00, 0xC5, 0xF8, 0x57, 0xC0,
                ],
            ),
            // `0x1425E6326`: `lock xadd qword ptr [rip + 0x06F98E41], rax` -> `0x14957F170`
            xadd_verify_rva: 0x025E_6326,
            xadd_verify_bytes: &[0xF0, 0x48, 0x0F, 0xC1, 0x05, 0x41, 0x8E, 0xF9, 0x06],
            records_base_rva: 0x0940_BFF0,
            records_cursor_rva: 0x0957_F170,
            records_cap: 47_500,
            record_stride: 32,
            batches_count_rva: 0x0940_BFE0,
            batches_cap: 5_500,
        },
        draw_record_pool: DrawRecordPoolShieldSpec {
            // `0x140CC8170`: 12B non-RIP push prologue
            cfg_init: fn_detour(
                0x00CC_8170,
                &[
                    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
                ],
            ),
            // `0x140CC83EC`: `mov eax,[rax+0x18]; shl eax,4; lea ebx,[rax+2*rax]; mov [0x1477AE300],ebx`
            cfg_size_verify_rva: 0x00CC_83EC,
            cfg_size_verify_bytes: &[
                0x8B, 0x40, 0x18, 0xC1, 0xE0, 0x04, 0x8D, 0x1C, 0x40, 0x89, 0x1D, 0x05, 0x5F, 0xAE,
                0x06,
            ],
            // `0x140CC133D`: `cmp edi, 0x5FFFFF`
            pool_max_verify_rva: 0x00CC_133D,
            pool_max_verify_bytes: &[0x81, 0xFF, 0xFF, 0xFF, 0x5F, 0x00],
            gfx_heap_limit_rva: 0x077A_EB18,
            // `0x144F3FAD0`: `push r14; push rsi; push rdi; push rbx; sub rsp, 0x28`
            alloc_record: fn_detour(
                0x04F3_FAD0,
                &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
            ),
            // `0x144F3FC13`: `vmovups ymmword ptr [rdi + 0x10], ymm0`
            crash_store_verify_rva: 0x04F3_FC13,
            crash_store_verify_bytes: &[0xC5, 0xFC, 0x11, 0x47, 0x10],
            pool_ptr_rva: 0x08F2_37C8,
            default_template_rva: 0x08FC_0180,
            record_stride: 48,
        },
        frame_yield: FrameYieldGuardSpec {
            // `0x1408F65B0`: 16B non-RIP push + `sub rsp, 0x28`
            frame_ctx_alloc: fn_detour(
                0x008F_65B0,
                &[
                    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48,
                    0x83, 0xEC, 0x28,
                ],
            ),
            // `0x1408F6612`: `cmp eax, 0x1FFFE; je 0x1408F67E7`
            frame_ctx_cmp_verify_rva: 0x008F_6612,
            frame_ctx_cmp_verify_bytes: &[
                0x3D, 0xFE, 0xFF, 0x01, 0x00, 0x0F, 0x84, 0xCA, 0x01, 0x00, 0x00,
            ],
            frame_ctx_int3_rva: 0x008F_67E7,
            frame_ctx_pool_rva: 0x099A_AD38,
            // `0x140031E30`: 16B non-RIP push + `sub rsp, 0x38`
            frame_pool_alloc: fn_detour(
                0x0003_1E30,
                &[
                    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48,
                    0x83, 0xEC, 0x38,
                ],
            ),
            frame_pool_int3_top_rva: 0x0003_1F50,
            frame_pool_int3_bottom_rva: 0x0003_202C,
            frame_heaps_state_rva: 0x077A_E340,
            frame_heap_count: 6,
        },
        script_vm: ScriptVmGuardSpec {
            // `0x143DE5CEA`: `mov rdi, qword ptr [r15]; mov rcx, rdi` (6B)
            null_obj_site_rva: 0x03DE_5CEA,
            null_obj_site_bytes: &[0x49, 0x8B, 0x3F, 0x48, 0x89, 0xF9],
            // `0x1453F3510`: 14B non-RIP prologue
            null_obj_lookup: fn_detour(
                0x053F_3510,
                &[
                    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC,
                    0x20,
                ],
            ),
            // `0x143DE5028`: `mov rcx,[r13]; mov rdx,[rcx-8]; mov edx,[rdx]` (10B, covers `+0x03DE_5030`)
            handle_deref_site_rva: 0x03DE_5028,
            handle_deref_site_bytes: &[0x49, 0x8B, 0x4D, 0x00, 0x48, 0x8B, 0x51, 0xF8, 0x8B, 0x12],
        },
    }),
    cpu_turbo: Some(CpuTurboSpec {
        // `0x144FB0A90`: `sub rsp, 0x48; mov r9d, r8d; lea r8, [rsp + 0x28]` (12B non-RIP)
        fence_wait: fn_detour(
            0x04FB_0A90,
            &[
                0x48, 0x83, 0xEC, 0x48, 0x45, 0x89, 0xC1, 0x4C, 0x8D, 0x44, 0x24, 0x28,
            ],
        ),
        // `0x144FB0AD0`: inner `monitorx`/`mwaitx` waiter prologue (16B)
        fence_wait_inner_verify_rva: 0x04FB_0AD0,
        fence_wait_inner_verify_bytes: &[
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83,
            0xEC, 0x58,
        ],
        // `0x14221C3A0`: `call 0x144D9D9F0` (`try_pop_job(pool)`) before worker sleep
        job_worker_pop_call: CallSite {
            rva: 0x0221_C3A0,
            bytes: [0xE8, 0x4B, 0x16, 0xB8, 0x02],
        },
        // `0x14221C3BD`: `call 0x1401784D0` (`WaitForSingleObject`)
        job_worker_wait_verify_rva: 0x0221_C3BD,
        job_worker_wait_verify_bytes: &[0xE8, 0x0E, 0xC1, 0xF5, 0xFD],
        // `0x1455EA1B0`: `XblInitialize` (11B non-RIP prologue)
        xbl_initialize: fn_detour(
            0x055E_A1B0,
            &[
                0x48, 0x89, 0x5C, 0x24, 0x10, 0x48, 0x89, 0x74, 0x24, 0x18, 0x57,
            ],
        ),
        // `0x141D4010C`: `call 0x1455EA1B0`
        xbl_init_caller_verify_rva: 0x01D4_010C,
        xbl_init_caller_verify_bytes: &[0xE8, 0x9F, 0xA0, 0x8A, 0x03],
    }),
    mip_streaming: Some(MipStreamingSpec {
        // `0x140B18F20`: `push rsi; push rdi; sub rsp, 0x28; mov ecx, 0x80000` (11B non-RIP)
        mip_update: fn_detour(
            0x00B1_8F20,
            &[
                0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0xB9, 0x00, 0x00, 0x08, 0x00,
            ],
        ),
        // `0x140B18FB5`: `vmovss dword ptr [rip + 0x0660F87F], xmm0` -> `0x14712883C`
        mip_scale_store_verify_rva: 0x00B1_8FB5,
        mip_scale_store_verify_bytes: &[0xC5, 0xFA, 0x11, 0x05, 0x7F, 0xF8, 0x60, 0x06],
        mip_scale_rva: 0x0712_883C,
        mip_scale_sq_rva: 0x0712_8840,
        // `0x142742780`: `sub rsp, 0x28; mov byte ptr [rip+0x07195045], 0` (11B, RIP fixup @ +6)
        speed_init: fn_detour_rip(
            0x0274_2780,
            &[
                0x48, 0x83, 0xEC, 0x28, 0xC6, 0x05, 0x45, 0x50, 0x19, 0x07, 0x00,
            ],
            &[6],
        ),
        // `.rdata` `0x1461619B0`: `(28.0f, 100.0f)`
        speed_const_verify_rva: 0x0616_19B0,
        speed_const_verify_bytes: &[0x00, 0x00, 0xE0, 0x41, 0x00, 0x00, 0xC8, 0x42],
        speed_threshold_rva: 0x098D_7830,
    }),
    postfx: Some(PostFxSpec {
        // `0x14067E110`: `push rsi; push rdi; push rbx; sub rsp, 0xa0` (10B non-RIP)
        vignette: fn_detour(
            0x0067_E110,
            &[0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xA0, 0x00, 0x00, 0x00],
        ),
        // `0x1425F2A60`: `sub rsp, 0xd8; vmovaps [rsp+0xc0], xmm15` (16B non-RIP)
        dark_edges: fn_detour(
            0x025F_2A60,
            &[
                0x48, 0x81, 0xEC, 0xD8, 0x00, 0x00, 0x00, 0xC5, 0x78, 0x29, 0xBC, 0x24, 0xC0, 0x00,
                0x00, 0x00,
            ],
        ),
        // `0x140494DCB`: `call 0x140494EB0`
        lens_flare_call: CallSite {
            rva: 0x0049_4DCB,
            bytes: [0xE8, 0xE0, 0x00, 0x00, 0x00],
        },
        // `0x140494EB0`: `push rsi; sub rsp, 0x30; vmovaps [rsp+0x20], xmm6` (11B)
        lens_flare_fn_verify_rva: 0x0049_4EB0,
        lens_flare_fn_verify_bytes: &[
            0x56, 0x48, 0x83, 0xEC, 0x30, 0xC5, 0xF8, 0x29, 0x74, 0x24, 0x20,
        ],
        // `0x140AA1290`: `push rsi; sub rsp, 0x20; mov rsi, rcx` (8B non-RIP)
        heat_haze: fn_detour(
            0x00AA_1290,
            &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCE],
        ),
        // `0x141914670`: `push rsi; push rbx; sub rsp, 0x68; vmovaps [rsp+0x50], xmm9` (12B non-RIP)
        cutscene_black_bars: fn_detour(
            0x0191_4670,
            &[
                0x56, 0x53, 0x48, 0x83, 0xEC, 0x68, 0xC5, 0x78, 0x29, 0x4C, 0x24, 0x50,
            ],
        ),
        letterbox_active_rva: 0x098C_16D5,
        letterbox_amount_rva: 0x098C_16CC,
        letterbox_heights_rva: 0x098C_16D8,
        letterbox_flag_rva: 0x0801_2A2A,
    }),
    lod_scale_persist: Some(LodScalePersistSpec {
        // `0x141DF5040` (`CLodScale::ResetSession`):
        // `sub rsp, 0x28` (4B) + `vbroadcastss xmm0, dword ptr [rip + 0x041D1E8B]` (9B, disp @ +9 -> `0x145FC6ED8`)
        reset_session: fn_detour_rip(
            0x01DF_5040,
            &[
                0x48, 0x83, 0xEC, 0x28, 0xC4, 0xE2, 0x79, 0x18, 0x05, 0x8B, 0x1E, 0x1D, 0x04,
            ],
            &[9],
        ),
        // `0x141DF504D`: `vmovups xmmword ptr [rip + 0x083691AB], xmm0` -> `0x14A15E200`
        store_verify_rva: 0x01DF_504D,
        store_verify_bytes: &[0xC5, 0xF8, 0x11, 0x05, 0xAB, 0x91, 0x36, 0x08],
        lod_scale_rva: 0x0A15_E200,
    }),
    sampler_rebuild: Some(SamplerRebuildSpec {
        // `0x142475F80` (`sampler_rebuild_all()`):
        // `push rsi; push rdi; push rbx; sub rsp, 0x50; lea rbx, [rip + 0x0513BF5A]; xor esi, esi`
        rebuild_all_rva: 0x0247_5F80,
        rebuild_verify_bytes: &[
            0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x50, 0x48, 0x8D, 0x1D, 0x5A, 0xBF, 0x13, 0x05,
            0x31, 0xF6,
        ],
        table_base_rva: 0x075B_1EE8,
        table_slots: 0x80,
        slot_stride: 0x24,
    }),
    rt_distant_full: Some(RtDistantFullSpec {
        // `0x140CD0DA0` (`rt_shadow_targets_create(graphics_settings)`): 12B non-RIP push prologue
        targets_create: fn_detour(
            0x00CD_0DA0,
            &[
                0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53,
            ],
        ),
        // `0x140CD1F16`: `mov r12d, dword ptr [r14 + 0x13c]` (sole read of `rt_directional_shadows`)
        rt_dir_load_verify_rva: 0x00CD_1F16,
        rt_dir_load_verify_bytes: &[0x45, 0x8B, 0xA6, 0x3C, 0x01, 0x00, 0x00],
        // `0x140CD2221`: `test esi, esi; sete byte ptr [rip + 0x05E80FDE]` -> `0x146B53208`
        half_rate_store_verify_rva: 0x00CD_2221,
        half_rate_store_verify_bytes: &[0x85, 0xF6, 0x0F, 0x94, 0x05, 0xDE, 0x0F, 0xE8, 0x05],
        // `0x1435D7DA0` (`rt_shadow_stride()`): `{1, 1}` when `[0x146B53208]==0`, else `{2, 1}`
        stride_verify_rva: 0x035D_7DA0,
        stride_verify_bytes: &[
            0x80, 0x3D, 0x61, 0xB4, 0x57, 0x03, 0x00, 0x48, 0xB9, 0x01, 0x00, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00, 0x48, 0x8D, 0x41, 0x01, 0x48, 0x0F, 0x44, 0xC1, 0xC3,
        ],
        // `0x1435D8D74`: `movzx eax, byte ptr [rip + 0x0357A48D]` -> `0x146B53208`
        dispatch_verify_rva: 0x035D_8D74,
        dispatch_verify_bytes: &[0x0F, 0xB6, 0x05, 0x8D, 0xA4, 0x57, 0x03],
        // `0x14142B8D6`: `movzx eax, byte ptr [rip + 0x0572792B]` -> `0x146B53208`
        resolve_verify_rva: 0x0142_B8D6,
        resolve_verify_bytes: &[0x0F, 0xB6, 0x05, 0x2B, 0x79, 0x72, 0x05],
        half_rate_flag_rva: 0x06B5_3208,
        rt_dir_field_off: 0x13C,
    }),
    gi_probe_latch: Some(GiProbeLatchSpec {
        probe_base_spacing_rva: 0x06B4_DC84,
        probe_clamp_rva: 0x06B4_DC88,
        // `0x141EEA8A0`: `mov dword ptr [rip + 0x04C633DE], eax` -> `0x146B4DC84`
        base_store_verify_rva: 0x01EE_A8A0,
        base_store_verify_bytes: &[0x89, 0x05, 0xDE, 0x33, 0xC6, 0x04],
        // `0x1453C8F10` (`gi_probe_is_hires()`): `mov eax,[0x146B4DC88]; cmp eax,[0x146B4DC84]; setb al; ret`
        is_hires_verify_rva: 0x053C_8F10,
        is_hires_verify_bytes: &[
            0x8B, 0x05, 0x72, 0x4D, 0x78, 0x01, 0x3B, 0x05, 0x68, 0x4D, 0x78, 0x01, 0x0F, 0x92,
            0xC0, 0xC3,
        ],
        // `0x143567216`: `mov ecx, dword ptr [rip + 0x035E6A68]` -> `0x146B4DC84`
        cb_read_verify_rva: 0x0356_7216,
        cb_read_verify_bytes: &[0x8B, 0x0D, 0x68, 0x6A, 0x5E, 0x03],
    }),
};
