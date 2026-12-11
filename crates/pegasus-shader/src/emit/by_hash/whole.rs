// @pegasus-shader-data
// Whole-shader Wave64-on-Wave32 emulation strategies keyed by container hash.
// Selected only where a shader relies on true 64-lane wave coherence (tile
// reductions, 64-worker ballots, prefix sums, or driver-sensitive exchanges)
// that independent Wave32 half-waves cannot approximate accurately.
hash_kv_table![
    // 8x16 checkerboarded tiled local-light shadow pass: packing 2 console lanes
    // per thread keeps 64-lane ballot/tile-word decisions exact without LDS
    // exchanges and avoids 16x16 staircase artifacts seen under stripped exchanges.
    0x804b_342c_b4b9_d1e9 => Rule::LanePairs ; "CS_ShadowRenderTiledMiscCB",

    // 8x8 single-wave tile shadow-mask generators: 64-lane min/max bounding box,
    // mean/variance DPP reductions, worker-loop culling, and LDS[0] atlas slot
    // sharing require all 64 tile lanes to vote and reduce together.
    0x0a5e_cfee_6b79_e13b => Rule::WaveWide ; "CS_GenerateShadowMasks_HairOnly",
    0x12b0_005a_30bc_18a9 => Rule::WaveWide ; "CS_GenerateShadowMasks_Raytraced",
    0xbc76_c37f_9fa3_672b => Rule::WaveWide ; "CS_GenerateShadowMasks",
    0x2889_c213_28c6_9e58 => Rule::WaveWide ; "CS_GenerateShadowMasks_VariantA",
    0x888a_f37a_584a_cf98 => Rule::WaveWide ; "CS_GenerateShadowMasks_VariantB",
    0xeb9a_057a_81d1_8c42 => Rule::WaveWide ; "CS_GenerateShadowMasks_VariantC",

    // Multi-wave tiled shadow passes (8x16 / 16x16, zero LDS): per-cascade wave
    // ballots and depth-ratio reductions pick narrow vs. wide filter paths per
    // 64-lane block; lane-pairing keeps both halves on one filter without barriers.
    0xf133_e35e_fed2_a48a => Rule::LanePairs ; "CS_ShadowRenderTiledCascadesAlphaCBPPPC",
    0x20b7_8ee1_2ecd_b57d => Rule::LanePairs ; "CS_ShadowRenderTiledCascadesCBPPPC",
    0xce79_e9eb_a7ae_0348 => Rule::LanePairs ; "CS_ShadowRenderTiledCascadesPPPC",
    0xfa0b_d10a_35bf_ef3c => Rule::LanePairs ; "CS_ShadowRenderTiledMiscAlphaPPPC",
    0x922e_1d0e_e1e1_9a85 => Rule::LanePairs ; "CS_ShadowRenderTiledCascadesAlphaCB",
    0xbe6c_e5d8_49d5_1127 => Rule::LanePairs ; "CS_ShadowRenderTiledCascadesCB",

    // Single-wave 64x1x1 / 4x4x4 passes needing intact skips and console-branch
    // lowering for exact 64-lane decal uniformity, voxel light ORs, and 64-lane
    // exclusive prefix sums (lane 63 counter addition).
    0xc418_3d3c_bee2_8e8e => Rule::ConsoleBranches ; "CS_ProjDecalResolve_Vectorized",
    0xe4a9_f58e_3acf_cf7b => Rule::ConsoleBranches ; "CS_ProjDecalResolve_Scalarized",
    0x1369_8681_2880_cead => Rule::ConsoleBranches ; "CS_GatherDensityAreaForReadBack",
    0x8dd8_d739_047f_e557 => Rule::ConsoleBranches ; "CS_GenerateShaderBinOffsets",
    0xce23_78e5_e871_1aad => Rule::ConsoleBranches ; "CS_GatherDiffusion",

    // Single-wave light/probe passes with 64-lane min/max/OR reductions whose
    // other first-lane reads come purely from scalar-derived records (`with_made`).
    // Keeping skips intact avoids empty-EXEC infinite VCC loops.
    0x2561_af95_77c4_7289 => Rule::WaveWideMade ; "ptfx_CS_lightAtlas_Sprite",
    0xb795_3a05_b189_dfc1 => Rule::WaveWideMade ; "CS_DeferredFallbacksAlpha_SkyProbe",
    0x40bc_5fd0_52ac_fdf4 => Rule::WaveWideMade ; "CS_DeferredFallback_Fallback",
    0xf8f7_1293_0c60_6707 => Rule::WaveWideMade ; "CS_DeferredFallback_BVH",
    0x294e_7cdd_91eb_d1f1 => Rule::WaveWideMade ; "CS_DeferredFallback_Voxels",

    // Single-wave GI gather and voxel resolve passes: every active lane blends
    // all probes discovered by the 64-lane wave OR over 3D cell masks.
    0xb271_1644_ca55_66cc => Rule::WaveWide ; "CS_Gather",
    0x0903_8027_4598_5664 => Rule::WaveWide ; "CS_Gather_Reference",
    0xa893_b565_f109_94b2 => Rule::WaveWide ; "CS_ResolveVBuffer_Voxels",

    // 4x4x4 clustered light culling: 64 lanes test 64 candidate lights in parallel
    // and combine results into a single 64-bit mask consumed by every lane.
    0xd3e5_b737_ea7c_c150 => Rule::WaveWideMade ; "CS_ClusterLightsWorldSpace",
    0x55d2_bce9_1ec9_abcc => Rule::WaveWideMade ; "CS_ClusterLightsWorldSpaceIntensityBased",

    // 64x1x1 irradiance-cache probe shading: 64-lane wave ORs over volume and
    // light cell masks inside bounded loops where every lane blends all bits.
    0xa53a_7977_fe76_2268 => Rule::WaveWide ; "CS_IrradianceCache_Shade",
    0xbe14_e72d_8636_2031 => Rule::WaveWide ; "CS_IrradianceCache_ShadeSecondary",

    // 64x1x1 opaque tile classifier: bounded 4-round loop exchanging class flag
    // through LDS[0] requires console-branch lowering so both halves converge
    // identically at post-loop append exchanges.
    0x2cc4_c197_ee29_e291 => Rule::ConsoleBranches ; "CS_Tiling_Generate_Opaque",

    // 8x8 water transmission local-light pass: 64-lane tile float sums plus
    // EXEC-guarded loops that require intact skips to prevent empty-wave stalls.
    0x6f22_5b64_1c5b_0708 => Rule::WaveWide ; "TV_Tiled_LocalLights",

    // 8x8 water tile generator: only wave-wide ops are two append reservations;
    // running independent Wave32 local waves avoids dropped half-wave tiles on
    // native Windows D3D12.
    0x1aa2_47ed_3653_b616 => Rule::LocalWaves ; "TV_GenerateTiles",
]
