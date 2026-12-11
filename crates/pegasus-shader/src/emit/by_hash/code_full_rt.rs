// @pegasus-shader-data
// Optional Full-RT GFX10 binary patches gated by `set_full_rt` feature bits.
// When Full RT is disabled (mask 0), no entry applies and shader cache keys
// remain identical to stock translation.
full_rt_patch_table![
    // Part bit 1: Bypass reflection ray-budget and view-angle downsampling in
    // `CS_RayBudgeting_Cull_RayBinning` (03e3e26783a5799b) so wanted reflection
    // texels stay at trace level 3 while retaining opaque surface masks.
    part 1 => "CS_RayBudgeting_Cull_RayBinning: pin budget tier to 3" {
        program: (3456, 0xeb2a_d04b_8505_73f6),
        span: 0x06c8 .. 0x06cc,
        scope: all_hosts,
        body: gfx10_stream![
            0x06c8 => [0x7E18_0283] "v_mov_b32 v12, 3 (was v_min_u32 v12, 3, v12)",
        ],
    },
    part 1 => "CS_RayBudgeting_Cull_RayBinning: drop view-angle cull min" {
        program: (3456, 0xeb2a_d04b_8505_73f6),
        span: 0x07a0 .. 0x07a4,
        scope: all_hosts,
        body: &[],
    },

    // Part bit 2: Disable fractional local-light shadow ray rate downgrades in
    // `CS_RTConstantCostShadowsTileClassificationNormalCones` (2620618869072a85)
    // by lowering the `v_cmpx_gt_f32` share threshold from 0.75f to 0.0f so all
    // selected lights stay at full 1-ray-per-pixel rate.
    part 2 => "CS_RTConstantCostShadowsTileClassificationNormalCones: full-rate shadow rays" {
        program: (12544, 0xb65c_23c4_01d0_60aa),
        span: 0x2718 .. 0x271c,
        scope: all_hosts,
        body: gfx10_stream![
            0x2718 => [0x0000_0000] "0.0f literal (was 0.75f / 0x3f40068e)",
        ],
    },
]
