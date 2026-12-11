// @pegasus-shader-data
// Multi-wave compute shaders where console `s_barrier` placement already enforces
// all inter-lane LDS ordering under Wave32 local-wave lowering. Each value gives
// the shader's exact LDS footprint in dwords so `wave_base` fits within 32 KiB.
hash_kv_table![
    // 1024x1x1 triangle compaction (32 KiB allocated): dwords 0..4 hold counters
    // and base indices; dwords 4..8187 hold 0x1ff7 visibility bitmask words. All
    // inter-barrier writes are atomics or single-thread updates, and wave appends
    // reserve slots via `ds_add_rtn_u32` on dword 1.
    0x6b82_bc7d_2201_6cb5 => 8187 ; "CS_CollectTriangles_Meshlets",
    // Alternate build of triangle compaction sharing the exact 8187-dword layout,
    // barrier schedule, and LDS atomic compaction pattern.
    0x6832_a9da_15c2_e584 => 8187 ; "CS_CollectTriangles",
    // 512x1x1 projected decal trail builder (5248 dwords allocated): 1024 keys at
    // 0..1024, metadata at 1024..1027, and four 1024-dword payload arrays ending
    // at dword 5123. Compaction uses LDS atomics on dwords 1025/1026 followed by
    // barrier-synchronized bitonic sorting.
    0x1d43_4307_d981_352a => 5123 ; "CS_BuildProjDecalTrailVertexBufferFromNodes",
    // Companion projection-box instance builder with matching 5123-dword footprint
    // (keys 0..1024, counts 1024..1026, four 1024-dword payloads, base at 5122).
    0x3b02_415f_67c6_b0d8 => 5123 ; "CS_BuildProjDecalTrailProjectionBoxInstances",
]
