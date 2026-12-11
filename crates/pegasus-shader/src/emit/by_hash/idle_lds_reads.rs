// @pegasus-shader-data
// Wave32-translated compute shaders whose stripped or widened control flow
// allows inactive (EXEC == 0) lanes to execute `ds_read` instructions with
// stale VGPR addresses (e.g. previously gathered texel floats). Enabling
// `with_idle_lds_reads` clamps or masks those reads inside group memory bounds
// to avoid GPU out-of-range shared-memory faults.
hash_set![
    // 2x2 mip-scan reductions where inactive odd lanes hold stale gather values
    0x3c19_6d81_eca7_ff15 => "CS_ScanMip0",
    0xacf1_4a70_f37f_b012 => "CS_ScanMip1",
    0xf798_2472_4d8e_2daf => "CS_ScanMip2",
    0xf0aa_2b1e_7927_5592 => "CS_ScanMip3",
    // 8x8 sample-cache reads under skipped work-mask guard
    0x7188_3e40_620a_567a => "CS_TemporalResolve2_Opaque_FrameStatistics",
    // WaveWide shadow-mask passes with guarded trailing `ds_read`
    0x0a5e_cfee_6b79_e13b => "CS_GenerateShadowMasks_HairOnly",
    0x12b0_005a_30bc_18a9 => "CS_GenerateShadowMasks_Raytraced",
    0xbc76_c37f_9fa3_672b => "CS_GenerateShadowMasks",
    0x2889_c213_28c6_9e58 => "CS_GenerateShadowMasks_VariantA",
    0x888a_f37a_584a_cf98 => "CS_GenerateShadowMasks_VariantB",
    0xeb9a_057a_81d1_8c42 => "CS_GenerateShadowMasks_VariantC",
    // Tile classification loop reading LDS[0] with inactive lanes
    0x2cc4_c197_ee29_e291 => "CS_Tiling_Generate_Opaque",
    // Three EXEC-narrowed LDS reductions with uninitialized float bits in idle lanes
    0x5b2c_e592_c3a5_dd09 => "CS_DensityShadowMapMips",
    // Water transmission tiled passes reading LDS[0..1] after lane-zero address init
    0x5dc3_b259_8662_2949 => "CS_TV_Tiled",
    0x6f22_5b64_1c5b_0708 => "TV_Tiled_LocalLights",
    // Additional compute passes with guarded `ds_read` sites under stripped branches
    0x03e3_e267_83a5_799b => "CS_RayBudgeting_Cull_RayBinning",
    0x119e_e96f_602f_1668 => "CS_MergeQuads",
    0x5567_9a05_4764_9d0b => "CS_Tree_BatchCull",
    0x6474_43e8_b7b6_8415 => "CS_GeneratePowerOfTwoMips",
    0x7168_dd78_1ca7_efb9 => "CS_RayPrePass_Opaque_SSR",
    0x78c0_4f8d_197a_2904 => "CS_AmbientMapSkyClassified32",
    0x7c40_02c5_baa2_8f33 => "CS_GenerateNonPowerOfTwoAlongYMips",
    0x89d0_8e56_1897_d4e5 => "CS_Tree_BatchCull_ImposterOnly",
    0xd2b1_69b8_2f67_ec5b => "CS_RayPrePass_Alpha",
    0xdd41_1d22_d78b_3625 => "CS_GenerateRayBins",
    0xdf3c_f10a_274e_26ca => "CS_Emit_Static_Cylinder",
    0xe24d_ff38_7942_41ab => "CS_AmbientMapSkyClassified16",
    0xeae3_498e_6553_afa8 => "CS_CalcRasterClassificationListCounts",
    0xe798_cc38_df9d_abc0 => "CS_LightMapPropagate",
    0xf8f5_0ab8_5e7b_10bb => "CS_DrawBatch",
]
