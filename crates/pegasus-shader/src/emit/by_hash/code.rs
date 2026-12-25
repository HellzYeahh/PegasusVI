// @pegasus-shader-data
// Unconditional pre-decode GFX10 machine-code patches applied by `replace_code`
// before IR lifting. Keyed by `(byte_len, fnv1a_64)` of the raw instruction
// stream; `scope: wave32_only` restricts Wave64-only rewrites to Wave32 hosts.
{
    // POPS critical-section bypass shared by all 10 `PS_PedTexturedCutOutTint_Zero`
    // builds: substitutes synthetic non-overlapping collision metadata (wave id 1,
    // packer 0, overlap bit 0) and exiting wave id 1 so the spin-wait loop is
    // bypassed while host ROV declarations (`ordered_views.rs`) enforce primitive
    // ordering across overlapping pixel fragments.
    const POPS_BYPASS_SEQ: &[u32] = gfx10_stream![
        0x00 => [0xBE81_0380] "s_mov_b32 s1, 0 (packer = 0)",
        0x04 => [0xBF80_0000] "s_nop 0",
        0x08 => [0x7E18_0F0C] "v_cvt_u32_f32 v12, v12",
        0x0c => [0x7E1C_0F0E] "v_cvt_u32_f32 v14, v14",
        0x10 => [0xBE82_0381] "s_mov_b32 s2, 1 (wave id = 1)",
        0x14 => [0xBF80_0000] "s_nop 0",
        0x18 => [0x7E16_0F0B] "v_cvt_u32_f32 v11, v11",
        0x1c => [0x8F01_8101] "s_lshl_b32 s1, s1, 1",
        0x20 => [0x3418_1886] "v_lshlrev_b32 v12, 6, v12",
        0x24 => [0x341C_1C8B] "v_lshlrev_b32 v14, 11, v14",
        0x28 => [0xBE85_0380] "s_mov_b32 s5, 0 (overlapped wave id = 0)",
        0x2c => [0xBF80_0000] "s_nop 0",
        0x30 => [0xBE84_0702] "s_not_b32 s4, s2",
        0x34 => [0xBE80_0380] "s_mov_b32 s0, 0 (overlap flag = 0)",
        0x38 => [0x8801_8101] "s_or_b32 s1, s1, 1",
        0x3c => [0x8105_0405] "s_add_i32 s5, s5, s4",
        0x40 => [0xD772_000B, 0x043A_170C] "v_or3_b32 v11, v12, v11, v14",
        0x48 => [0x7E08_0F04] "v_cvt_u32_f32 v4, v4",
        0x4c => [0xBF06_8000] "s_cmp_eq_u32 s0, 0",
        0x50 => [0xB981_1019] "s_setreg_b32 hwreg(POPS_PACKER), s1",
        0x54 => [0x8580_807E] "s_cselect_b64 s[0:1], exec, 0",
        0x58 => [0x8102_0481] "s_add_i32 s2, 1, s4 (exiting wave = 1)",
        0x5c => [0x3418_1690] "v_lshlrev_b32 v12, 16, v11",
        0x60 => [0x3616_08FF, 0x0000_FFFF] "v_and_b32 v11, 0xffff, v4",
        0x68 => [0xBF08_0502] "s_cmp_gt_u32 s2, s5",
        0x6c => [0x8582_807E] "s_cselect_b64 s[2:3], exec, 0",
        0x70 => [0xD76F_0004, 0x023D_090B] "v_lshl_or_b32 v4, v11, 4, 15",
        0x78 => [0x8880_0200] "s_or_b64 s[0:1], s[0:1], s[2:3]",
        0x7c => [0x87EA_007E] "s_and_b64 vcc, exec, s[0:1]",
        0x80 => [0xBF87_0004] "s_cbranch_vccnz +0x04 -> skip wait",
        0x84 => [0xBF8E_FFFF] "s_sleep 0xffff",
        0x88 => [0x8100_0481] "s_add_i32 s0, 1, s4 (exiting wave = 1)",
    ];

    gfx10_patch_table![
        // `CS_DefragHeap_ComputeRelocations` (128x1x1, two Wave64 groups):
        // Replaces the Wave64-dependent heap block scan (0x0cc..0x5dc) on Wave32
        // hosts with single-lane-per-wave walks (`DEFRAG_SCAN_SEQ`) that produce
        // identical LDS lists and counts without cross-half barriers.
        patch "CS_DefragHeap_ComputeRelocations#0 (02384a60fda6f2d0)" {
            program: (2880, 0xbb0a_7864_d480_5479),
            span: 0x00cc .. 0x05dc,
            scope: wave32_only,
            body: DEFRAG_SCAN_SEQ,
        },
        patch "CS_DefragHeap_ComputeRelocations#1 (22338086ea4c5364)" {
            program: (2880, 0xd18d_1f34_9527_02ae),
            span: 0x00cc .. 0x05dc,
            scope: wave32_only,
            body: DEFRAG_SCAN_SEQ,
        },

        // `CalcChunkOffsets` (792af18f4ca4c474):
        // Console indirect mesh dispatch ignores Y/Z counts, so the title wrote
        // (groups, 0, 0, 0). Host D3D12 `DispatchMesh` multiplies X*Y*Z, making
        // tessellated draws empty unless Y and Z (v5, v6) are initialized to 1.
        patch "CalcChunkOffsets: fix indirect DispatchMesh Y/Z dimensions" {
            program: (768, 0x89a2_528d_b866_59d0),
            span: 0x01c4 .. 0x01cc,
            scope: all_hosts,
            body: gfx10_stream![
                0x01c4 => [0x7E0A_0281] "v_mov_b32 v5, 1 (was 0)",
                0x01c8 => [0x7E0C_0281] "v_mov_b32 v6, 1 (was 0)",
            ],
        },

        // `PS_PedTexturedCutOutTint_Zero` (10 builds):
        // Replaces `LOAD_COLLISION_WAVEID` (s18) / `src_pops_exiting_wave_id`
        // wait loops with `POPS_BYPASS_SEQ`; host primitive ordering is enforced
        // via ROV UAV handles declared in `ordered_views.rs`.
        patch "PS_PedTexturedCutOutTint_Zero#0 (8c5ae9ea0f2158eb)" {
            program: (12544, 0xc0b5_fee4_8189_eac6),
            span: 0x2d3c .. 0x2dc8,
            scope: all_hosts,
            body: POPS_BYPASS_SEQ,
        },
        patch "PS_PedTexturedCutOutTint_Zero#1 (a76619e2dcb45652)" {
            program: (12544, 0x0d3d_a701_c314_2bfc),
            span: 0x2d3c .. 0x2dc8,
            scope: all_hosts,
            body: POPS_BYPASS_SEQ,
        },
        patch "PS_PedTexturedCutOutTint_Zero#2 (aafcf40b30b9df18)" {
            program: (12544, 0x9dae_2159_b3ba_f2da),
            span: 0x2d3c .. 0x2dc8,
            scope: all_hosts,
            body: POPS_BYPASS_SEQ,
        },
        patch "PS_PedTexturedCutOutTint_Zero#3 (c1dacd75698a5db8)" {
            program: (12544, 0x360c_f888_fda3_ba53),
            span: 0x2d3c .. 0x2dc8,
            scope: all_hosts,
            body: POPS_BYPASS_SEQ,
        },
        patch "PS_PedTexturedCutOutTint_Zero#4 (c94ff21793ffd81e)" {
            program: (12544, 0xb9e3_5213_7512_6957),
            span: 0x2d3c .. 0x2dc8,
            scope: all_hosts,
            body: POPS_BYPASS_SEQ,
        },
        patch "PS_PedTexturedCutOutTint_Zero#5 (f0296ce9fbe481cb)" {
            program: (12544, 0x6e52_c079_642e_05b6),
            span: 0x2d3c .. 0x2dc8,
            scope: all_hosts,
            body: POPS_BYPASS_SEQ,
        },
        patch "PS_PedTexturedCutOutTint_Zero#6 (09cee52e3ebbdf51)" {
            program: (13120, 0xafe8_a8de_c021_bf16),
            span: 0x2f94 .. 0x3020,
            scope: all_hosts,
            body: POPS_BYPASS_SEQ,
        },
        patch "PS_PedTexturedCutOutTint_Zero#7 (1b1bee1ab00a82b5)" {
            program: (13120, 0x666d_e27d_4f9d_bbb1),
            span: 0x2f94 .. 0x3020,
            scope: all_hosts,
            body: POPS_BYPASS_SEQ,
        },
        patch "PS_PedTexturedCutOutTint_Zero#8 (5ac9e7769a54e90c)" {
            program: (13120, 0x05f9_7ee1_33cf_94b3),
            span: 0x2f94 .. 0x3020,
            scope: all_hosts,
            body: POPS_BYPASS_SEQ,
        },
        patch "PS_PedTexturedCutOutTint_Zero#9 (bb3f113d13bd2788)" {
            program: (13120, 0x3865_f318_9dcb_baa7),
            span: 0x2f94 .. 0x3020,
            scope: all_hosts,
            body: POPS_BYPASS_SEQ,
        },

        // `PS_VoxelizeVisiblity` (405bfb31f54125ae):
        // Relocates scalar spill of s59 in VGPR v56 from lane 3 (previously used
        // for lane-mask low word s34) to unused lane 5 at 0x2df8 and 0x3184 so
        // the post-block join no longer merges a lane mask with an opaque scalar.
        patch "PS_VoxelizeVisiblity: move s59 spill from v56 lane 3 to lane 5" {
            program: (17024, 0xa936_ffd2_ae90_59be),
            span: 0x2df8 .. 0x318c,
            scope: all_hosts,
            body: gfx10_stream![
                0x2df8 => [0xD761_0038, 0x0001_0A3B] "v_writelane_b32 v56, s59, 5 (was lane 3)",
                0x2e00 => [0xF408_1504, 0xFA00_0060] "s_load_dwordx4 s[84:87], s[8:9], 0x60",
                0x2e08 => [0x812E_FF68, 0x0000_0850] "s_add_i32 s46, s104, 0x850",
                0x2e10 => [0xBE80_045E] "s_mov_b64 s[0:1], s[94:95]",
                0x2e14 => [0xBF8C_C07F] "s_waitcnt lgkmcnt(0)",
                0x2e18 => [0xF430_052A, 0x3E00_0000] "s_buffer_load_dwordx16 s[20:35], s[84:87], s31",
                0x2e20 => [0xF430_0C2A, 0xB800_0000] "s_buffer_load_dwordx16 s[48:63], s[84:87], s92",
                0x2e28 => [0xBF8C_C07F] "s_waitcnt lgkmcnt(0)",
                0x2e2c => [0x7E10_0218] "v_mov_b32 v8, s24",
                0x2e30 => [0x0210_1014] "v_cndmask_b32 v8, s20, v8, vcc",
                0x2e34 => [0xD501_0008, 0x0008_3908] "v_cndmask_b32 v8, v8, s28, s[2:3]",
                0x2e3c => [0xD501_0008, 0x0010_4108] "v_cndmask_b32 v8, v8, s32, s[4:5]",
                0x2e44 => [0xD501_0008, 0x0018_6108] "v_cndmask_b32 v8, v8, s48, s[6:7]",
                0x2e4c => [0xF430_092A, 0x5C00_0000] "s_buffer_load_dwordx16 s[36:51], s[84:87], s46",
                0x2e54 => [0xD501_0008, 0x0048_6908] "v_cndmask_b32 v8, v8, s52, s[18:19]",
                0x2e5c => [0xD501_0008, 0x0030_7108] "v_cndmask_b32 v8, v8, s56, s[12:13]",
                0x2e64 => [0xD501_0008, 0x0040_7908] "v_cndmask_b32 v8, v8, s60, s[16:17]",
                0x2e6c => [0xF430_0D2A, 0xB000_0000] "s_buffer_load_dwordx16 s[52:67], s[84:87], s88",
                0x2e74 => [0xBF8C_C07F] "s_waitcnt lgkmcnt(0)",
                0x2e78 => [0xBEC2_047E] "s_mov_b64 s[66:67], exec",
                0x2e7c => [0x3412_1084] "v_lshlrev_b32 v9, 4, v8",
                0x2e80 => [0x7E10_0238] "v_mov_b32 v8, s56",
                0x2e84 => [0x0210_1034] "v_cndmask_b32 v8, s52, v8, vcc",
                0x2e88 => [0xD501_0008, 0x0008_7908] "v_cndmask_b32 v8, v8, s60, s[2:3]",
                0x2e90 => [0xD501_0008, 0x0010_8108] "v_cndmask_b32 v8, v8, s64, s[4:5]",
                0x2e98 => [0xBEC0_047E] "s_mov_b64 s[64:65], exec",
                0x2e9c => [0xD501_0008, 0x0018_4908] "v_cndmask_b32 v8, v8, s36, s[6:7]",
                0x2ea4 => [0xD501_0008, 0x0048_5108] "v_cndmask_b32 v8, v8, s40, s[18:19]",
                0x2eac => [0xD501_0008, 0x0030_5908] "v_cndmask_b32 v8, v8, s44, s[12:13]",
                0x2eb4 => [0xD501_0008, 0x0040_6108] "v_cndmask_b32 v8, v8, s48, s[16:17]",
                0x2ebc => [0x341C_1085] "v_lshlrev_b32 v14, 5, v8",
                0x2ec0 => [0x7E28_0509] "v_readfirstlane_b32 s20, v9",
                0x2ec4 => [0x7DA4_1214] "v_cmpx_eq_u32 exec, s20, v9",
                0x2ec8 => [0xBEC4_047E] "s_mov_b64 s[68:69], exec",
                0x2ecc => [0xBEC6_047E] "s_mov_b64 s[70:71], exec",
                0x2ed0 => [0x7E30_050E] "v_readfirstlane_b32 s24, v14",
                0x2ed4 => [0x7DA4_1C18] "v_cmpx_eq_u32 exec, s24, v14",
                0x2ed8 => [0xF408_0F07, 0x2800_0000] "s_load_dwordx4 s[60:63], s[14:15], s20",
                0x2ee0 => [0xF40C_0D31, 0x3000_0000] "s_load_dwordx8 s[52:59], s[98:99], s24",
                0x2ee8 => [0xBF8C_C07F] "s_waitcnt lgkmcnt(0)",
                0x2eec => [0xBF80_0000] "s_nop 0",
                0x2ef0 => [0xBF80_0000] "s_nop 0",
                0x2ef4 => [0xF080_010A, 0x01ED_081C, 0x0000_001D] "image_sample v8, [v28,v29], s[52:59], s[60:63] 2D",
                0x2f00 => [0xBEC6_3A46] "s_andn2_wrexec_b64 s[70:71], s[70:71]",
                0x2f04 => [0xBF89_FFF2] "s_cbranch_execnz 0x2ed0",
                0x2f08 => [0xBEFE_0444] "s_mov_b64 exec, s[68:69]",
                0x2f0c => [0xBEC2_3A42] "s_andn2_wrexec_b64 s[66:67], s[66:67]",
                0x2f10 => [0xBF89_FFEB] "s_cbranch_execnz 0x2ec0",
                0x2f14 => [0xBEFE_0440] "s_mov_b64 exec, s[64:65]",
                0x2f18 => [0xF430_112A, 0xB000_0000] "s_buffer_load_dwordx16 s[68:83], s[84:87], s88",
                0x2f20 => [0x7E12_0219] "v_mov_b32 v9, s25",
                0x2f24 => [0xF430_0D2A, 0xB800_0000] "s_buffer_load_dwordx16 s[52:67], s[84:87], s92",
                0x2f2c => [0xBE98_047E] "s_mov_b64 s[24:25], exec",
                0x2f30 => [0x0212_1215] "v_cndmask_b32 v9, s21, v9, vcc",
                0x2f34 => [0xBE94_047E] "s_mov_b64 s[20:21], exec",
                0x2f38 => [0xD501_0009, 0x0008_3B09] "v_cndmask_b32 v9, v9, s29, s[2:3]",
                0x2f40 => [0xD501_0009, 0x0010_4309] "v_cndmask_b32 v9, v9, s33, s[4:5]",
                0x2f48 => [0xBF8C_C07F] "s_waitcnt lgkmcnt(0)",
                0x2f4c => [0x7E1C_0249] "v_mov_b32 v14, s73",
                0x2f50 => [0xD501_0009, 0x0018_6B09] "v_cndmask_b32 v9, v9, s53, s[6:7]",
                0x2f58 => [0x021C_1C45] "v_cndmask_b32 v14, s69, v14, vcc",
                0x2f5c => [0xD501_0009, 0x0048_7309] "v_cndmask_b32 v9, v9, s57, s[18:19]",
                0x2f64 => [0xD501_000E, 0x0008_9B0E] "v_cndmask_b32 v14, v14, s77, s[2:3]",
                0x2f6c => [0xD501_0009, 0x0030_7B09] "v_cndmask_b32 v9, v9, s61, s[12:13]",
                0x2f74 => [0xD501_000E, 0x0010_A30E] "v_cndmask_b32 v14, v14, s81, s[4:5]",
                0x2f7c => [0xD501_0009, 0x0040_8309] "v_cndmask_b32 v9, v9, s65, s[16:17]",
                0x2f84 => [0xD501_000E, 0x0018_4B0E] "v_cndmask_b32 v14, v14, s37, s[6:7]",
                0x2f8c => [0xD501_000E, 0x0048_530E] "v_cndmask_b32 v14, v14, s41, s[18:19]",
                0x2f94 => [0xD501_000E, 0x0030_5B0E] "v_cndmask_b32 v14, v14, s45, s[12:13]",
                0x2f9c => [0xD501_000F, 0x0040_630E] "v_cndmask_b32 v15, v14, s49, s[16:17]",
                0x2fa4 => [0x341C_1284] "v_lshlrev_b32 v14, 4, v9",
                0x2fa8 => [0x341E_1E85] "v_lshlrev_b32 v15, 5, v15",
                0x2fac => [0xBF80_0000] "s_nop 0",
                0x2fb0 => [0x7E38_050E] "v_readfirstlane_b32 s28, v14",
                0x2fb4 => [0x7DA4_1C1C] "v_cmpx_eq_u32 exec, s28, v14",
                0x2fb8 => [0xF408_0F07, 0x3800_0000] "s_load_dwordx4 s[60:63], s[14:15], s28",
                0x2fc0 => [0xBE9C_047E] "s_mov_b64 s[28:29], exec",
                0x2fc4 => [0xBEA0_047E] "s_mov_b64 s[32:33], exec",
                0x2fc8 => [0x7E48_050F] "v_readfirstlane_b32 s36, v15",
                0x2fcc => [0x7DA4_1E24] "v_cmpx_eq_u32 exec, s36, v15",
                0x2fd0 => [0xF40C_0D31, 0x4800_0000] "s_load_dwordx8 s[52:59], s[98:99], s36",
                0x2fd8 => [0xBF8C_C07F] "s_waitcnt lgkmcnt(0)",
                0x2fdc => [0xBF80_0000] "s_nop 0",
                0x2fe0 => [0xBF80_0000] "s_nop 0",
                0x2fe4 => [0xBF80_0000] "s_nop 0",
                0x2fe8 => [0xF080_010A, 0x01ED_091A, 0x0000_001B] "image_sample v9, [v26,v27], s[52:59], s[60:63] 2D",
                0x2ff4 => [0xBEA0_3A20] "s_andn2_wrexec_b64 s[32:33], s[32:33]",
                0x2ff8 => [0xBF89_FFF3] "s_cbranch_execnz 0x2fc8",
                0x2ffc => [0xBF80_0000] "s_nop 0",
                0x3000 => [0xBEFE_041C] "s_mov_b64 exec, s[28:29]",
                0x3004 => [0xBE98_3A18] "s_andn2_wrexec_b64 s[24:25], s[24:25]",
                0x3008 => [0xBF89_FFE9] "s_cbranch_execnz 0x2fb0",
                0x300c => [0xBEFE_0414] "s_mov_b64 exec, s[20:21]",
                0x3010 => [0xF430_112A, 0xB000_0000] "s_buffer_load_dwordx16 s[68:83], s[84:87], s88",
                0x3018 => [0x7E1C_021A] "v_mov_b32 v14, s26",
                0x301c => [0xF430_0D2A, 0xB800_0000] "s_buffer_load_dwordx16 s[52:67], s[84:87], s92",
                0x3024 => [0xBE94_047E] "s_mov_b64 s[20:21], exec",
                0x3028 => [0xBE98_047E] "s_mov_b64 s[24:25], exec",
                0x302c => [0x021C_1C16] "v_cndmask_b32 v14, s22, v14, vcc",
                0x3030 => [0xD501_000E, 0x0008_3D0E] "v_cndmask_b32 v14, v14, s30, s[2:3]",
                0x3038 => [0xD501_000E, 0x0010_450E] "v_cndmask_b32 v14, v14, s34, s[4:5]",
                0x3040 => [0xBF8C_C07F] "s_waitcnt lgkmcnt(0)",
                0x3044 => [0x7E1E_024A] "v_mov_b32 v15, s74",
                0x3048 => [0xD501_000E, 0x0018_6D0E] "v_cndmask_b32 v14, v14, s54, s[6:7]",
                0x3050 => [0x021E_1E46] "v_cndmask_b32 v15, s70, v15, vcc",
                0x3054 => [0xD501_000E, 0x0048_750E] "v_cndmask_b32 v14, v14, s58, s[18:19]",
                0x305c => [0xD501_000F, 0x0008_9D0F] "v_cndmask_b32 v15, v15, s78, s[2:3]",
                0x3064 => [0xD501_000E, 0x0030_7D0E] "v_cndmask_b32 v14, v14, s62, s[12:13]",
                0x306c => [0xD501_000F, 0x0010_A50F] "v_cndmask_b32 v15, v15, s82, s[4:5]",
                0x3074 => [0xD501_000E, 0x0040_850E] "v_cndmask_b32 v14, v14, s66, s[16:17]",
                0x307c => [0xD501_000F, 0x0018_4D0F] "v_cndmask_b32 v15, v15, s38, s[6:7]",
                0x3084 => [0xD501_000F, 0x0048_550F] "v_cndmask_b32 v15, v15, s42, s[18:19]",
                0x308c => [0xD501_000F, 0x0030_5D0F] "v_cndmask_b32 v15, v15, s46, s[12:13]",
                0x3094 => [0xD501_0010, 0x0040_650F] "v_cndmask_b32 v16, v15, s50, s[16:17]",
                0x309c => [0x341E_1C84] "v_lshlrev_b32 v15, 4, v14",
                0x30a0 => [0x3420_2085] "v_lshlrev_b32 v16, 5, v16",
                0x30a4 => [0xBF80_0000] "s_nop 0",
                0x30a8 => [0x7E2C_050F] "v_readfirstlane_b32 s22, v15",
                0x30ac => [0x7DA4_1E16] "v_cmpx_eq_u32 exec, s22, v15",
                0x30b0 => [0xF408_1707, 0x2C00_0000] "s_load_dwordx4 s[92:95], s[14:15], s22",
                0x30b8 => [0xBE9C_047E] "s_mov_b64 s[28:29], exec",
                0x30bc => [0xBEA0_047E] "s_mov_b64 s[32:33], exec",
                0x30c0 => [0x7E2C_0510] "v_readfirstlane_b32 s22, v16",
                0x30c4 => [0x7DA4_2016] "v_cmpx_eq_u32 exec, s22, v16",
                0x30c8 => [0xF40C_1531, 0x2C00_0000] "s_load_dwordx8 s[84:91], s[98:99], s22",
                0x30d0 => [0xBF8C_C07F] "s_waitcnt lgkmcnt(0)",
                0x30d4 => [0xBF80_0000] "s_nop 0",
                0x30d8 => [0xBF80_0000] "s_nop 0",
                0x30dc => [0xBF80_0000] "s_nop 0",
                0x30e0 => [0xF080_0108, 0x02F5_0E0C] "image_sample v14, v[12:13], s[84:91], s[92:95] 2D",
                0x30e8 => [0xBEA0_3A20] "s_andn2_wrexec_b64 s[32:33], s[32:33]",
                0x30ec => [0xBF89_FFF4] "s_cbranch_execnz 0x30c0",
                0x30f0 => [0xBEFE_041C] "s_mov_b64 exec, s[28:29]",
                0x30f4 => [0xBE98_3A18] "s_andn2_wrexec_b64 s[24:25], s[24:25]",
                0x30f8 => [0xBF89_FFEB] "s_cbranch_execnz 0x30a8",
                0x30fc => [0xBEFE_0414] "s_mov_b64 exec, s[20:21]",
                0x3100 => [0x7E18_021B] "v_mov_b32 v12, s27",
                0x3104 => [0x7E1A_024B] "v_mov_b32 v13, s75",
                0x3108 => [0xBEDE_0400] "s_mov_b64 s[94:95], s[0:1]",
                0x310c => [0x0218_1817] "v_cndmask_b32 v12, s23, v12, vcc",
                0x3110 => [0x021A_1A47] "v_cndmask_b32 v13, s71, v13, vcc",
                0x3114 => [0xD501_000C, 0x0008_3F0C] "v_cndmask_b32 v12, v12, s31, s[2:3]",
                0x311c => [0xD501_000D, 0x0008_9F0D] "v_cndmask_b32 v13, v13, s79, s[2:3]",
                0x3124 => [0xBE82_047E] "s_mov_b64 s[2:3], exec",
                0x3128 => [0xD501_000C, 0x0010_470C] "v_cndmask_b32 v12, v12, s35, s[4:5]",
                0x3130 => [0xD501_000D, 0x0010_A70D] "v_cndmask_b32 v13, v13, s83, s[4:5]",
                0x3138 => [0xD501_000C, 0x0018_6F0C] "v_cndmask_b32 v12, v12, s55, s[6:7]",
                0x3140 => [0xD501_000D, 0x0018_4F0D] "v_cndmask_b32 v13, v13, s39, s[6:7]",
                0x3148 => [0xD501_000C, 0x0048_770C] "v_cndmask_b32 v12, v12, s59, s[18:19]",
                0x3150 => [0xD501_000D, 0x0048_570D] "v_cndmask_b32 v13, v13, s43, s[18:19]",
                0x3158 => [0xD501_000C, 0x0030_7F0C] "v_cndmask_b32 v12, v12, s63, s[12:13]",
                0x3160 => [0xD501_000D, 0x0030_5F0D] "v_cndmask_b32 v13, v13, s47, s[12:13]",
                0x3168 => [0xBE8C_047E] "s_mov_b64 s[12:13], exec",
                0x316c => [0xD501_000C, 0x0040_870C] "v_cndmask_b32 v12, v12, s67, s[16:17]",
                0x3174 => [0xD501_000F, 0x0040_670D] "v_cndmask_b32 v15, v13, s51, s[16:17]",
                0x317c => [0x341A_1884] "v_lshlrev_b32 v13, 4, v12",
                0x3180 => [0x341E_1E85] "v_lshlrev_b32 v15, 5, v15",
                0x3184 => [0xD760_003B, 0x0001_0B38] "v_readlane_b32 s59, v56, 5 (was lane 3)",
            ],
        },

        // Water transmission tiled passes (`CS_TV_Tiled`, `TV_Tiled_LocalLights`,
        // `CS_TransmissionVolumetrics`, `_VolumePortalsOnly`):
        // NOPs the thread-0-only `v_cmpx_eq_u32` guard before `ds_write2_b32` of
        // LDS[0]=0 / LDS[4]=-1 so every active water lane initializes the shared
        // min/max identities even when thread 0 is a masked-out dry pixel.
        patch "CS_TV_Tiled (5dc3b25986622949): unguarded LDS min/max init" {
            program: (14528, 0xdd96_a4a9_16a1_62b7),
            span: 0x0224 .. 0x0228,
            scope: all_hosts,
            body: gfx10_stream![
                0x0224 => [0xBF80_0000] "s_nop 0 (was v_cmpx_eq_u32 exec, 0, v19)",
            ],
        },
        patch "TV_Tiled_LocalLights (6f225b641c5b0708): unguarded LDS min/max init" {
            program: (22592, 0x8ea4_3934_218a_8a8f),
            span: 0x0238 .. 0x023c,
            scope: all_hosts,
            body: gfx10_stream![
                0x0238 => [0xBF80_0000] "s_nop 0 (was v_cmpx_eq_u32 exec, 0, v19)",
            ],
        },
        // `TV_Tiled_LocalLights` light-bit loop on Wave32 hosts:
        // Keeps the loop's remaining-bit mask in SGPR s88 directly instead of
        // bouncing s0/s6 through VGPR v105 + `v_readfirstlane_b32`, preventing
        // an inactive Wave32 half from spinning to the loop limit on stale v105.
        patch "TV_Tiled_LocalLights (6f225b641c5b0708): keep bit-walk mask scalar" {
            program: (22592, 0x8ea4_3934_218a_8a8f),
            span: 0x3030 .. 0x3044,
            scope: wave32_only,
            body: gfx10_stream![
                0x3030 => [0xBED8_0300] "s_mov_b32 s88, s0 (was v_mov_b32 v105, s0)",
                0x3034 => [0xBF82_0002] "s_branch +2 -> 0x3040",
                0x3038 => [0xBED8_0306] "s_mov_b32 s88, s6 (was v_mov_b32 v105, s6)",
            ],
        },
        patch "CS_TransmissionVolumetrics (6871d6e4b3ac9a10): copy 0 LDS init" {
            program: (44800, 0x19f9_5310_bb6c_3a94),
            span: 0x01c0 .. 0x01c4,
            scope: all_hosts,
            body: gfx10_stream![
                0x01c0 => [0xBF80_0000] "s_nop 0 (was v_cmpx_eq_u32 exec, 0, v20)",
            ],
        },
        patch "CS_TransmissionVolumetrics (6871d6e4b3ac9a10): copy 1 LDS init" {
            program: (44800, 0x19f9_5310_bb6c_3a94),
            span: 0x58b8 .. 0x58bc,
            scope: all_hosts,
            body: gfx10_stream![
                0x58b8 => [0xBF80_0000] "s_nop 0 (was v_cmpx_eq_u32 exec, 0, v20)",
            ],
        },
        patch "CS_TransmissionVolumetrics_VolumePortalsOnly (a10179ab7eda0dc3): copy 0 LDS init" {
            program: (44032, 0x3167_8bb5_96b1_579e),
            span: 0x01c0 .. 0x01c4,
            scope: all_hosts,
            body: gfx10_stream![
                0x01c0 => [0xBF80_0000] "s_nop 0 (was v_cmpx_eq_u32 exec, 0, v19)",
            ],
        },
        patch "CS_TransmissionVolumetrics_VolumePortalsOnly (a10179ab7eda0dc3): copy 1 LDS init" {
            program: (44032, 0x3167_8bb5_96b1_579e),
            span: 0x5728 .. 0x572c,
            scope: all_hosts,
            body: gfx10_stream![
                0x5728 => [0xBF80_0000] "s_nop 0 (was v_cmpx_eq_u32 exec, 0, v19)",
            ],
        },

        // `VS_WaterResolveTiled_Variant` (24abbd85477b8da6):
        // Computes the second-triangle corner offset `((place + 1) >> 1) & 2`
        // arithmetically without VCC so translated water-tile triangles never
        // cross diagonally and leave diamond holes on host drivers.
        patch "VS_WaterResolveTiled_Variant: branchless tile corner offset" {
            program: (704, 0x38bf_6bf8_a176_2414),
            span: 0x01a4 .. 0x01dc,
            scope: all_hosts,
            body: gfx10_stream![
                0x01a4 => [0x7E0A_540F] "v_rcp_f32 v5, s15",
                0x01a8 => [0x7E02_0D01] "v_cvt_f32_u32 v1, v1",
                0x01ac => [0x7E04_0D02] "v_cvt_f32_u32 v2, v2",
                0x01b0 => [0x2C06_0682] "v_lshrrev_b32 v3, 2, v3 (block index)",
                0x01b4 => [0x1608_0686] "v_mul_u32_u24 v4, 6, v3 (6 * block)",
                0x01b8 => [0x4C06_0900] "v_sub_nc_u32 v3, v0, v4 (vertex in block)",
                0x01bc => [0x7E08_540E] "v_rcp_f32 v4, s14",
                0x01c0 => [0x4A06_0681] "v_add_nc_u32 v3, 1, v3",
                0x01c4 => [0x2C06_0681] "v_lshrrev_b32 v3, 1, v3",
                0x01c8 => [0x3606_0682] "v_and_b32 v3, 2, v3",
                0x01cc => [0x4A00_0700] "v_add_nc_u32 v0, v0, v3",
                0x01d0 => [0x0E08_08FF, 0x4380_0000] "v_mul_legacy_f32 v4, 256.0f, v4",
            ],
        },

        // `CS_TemporalResolve1_Alpha` (34992f2b65a789a5):
        // At full-resolution GI trace (output/trace ratio == 1.0), zeroes the
        // traced-sample count via bit 30 of the rounded ratio float so tiles
        // select wider stride (`s30 = 2`) instead of reading past the 8x8 LDS
        // cache in columns/rows 6..7.
        patch "CS_TemporalResolve1_Alpha: select wide cache stride at 1:1 trace ratio" {
            program: (9728, 0x4a91_3b36_d8c4_f41d),
            span: 0x014c .. 0x0180,
            scope: all_hosts,
            body: gfx10_stream![
                0x014c => [0x7E14_5406] "v_rcp_f32 v10, s6",
                0x0150 => [0xF420_025E, 0xFA00_0090] "s_buffer_load_dword s9, s[60:63], 0x90",
                0x0158 => [0xF000_1108, 0x4005_0B06] "image_load v11, v6, s[20:27]",
                0x0160 => [0x0E14_142C] "v_mul_legacy_f32 v10, s44, v10",
                0x0164 => [0xD8D8_0000, 0x0600_0006] "ds_read_b32 v6, v6",
                0x016c => [0xD764_000D, 0x0001_0106] "v_bcnt_u32_b32 v13, v6, 0",
                0x0174 => [0x7E0C_470A] "v_rndne_f32 v6, v10",
                0x0178 => [0x2C14_0C9E] "v_lshrrev_b32 v10, 30, v6 (1 if ratio >= 2.0 else 0)",
                0x017c => [0x161A_150D] "v_mul_u32_u24 v13, v13, v10",
            ],
        },

        // `CS_TemporalResolve2_Opaque_FrameStatistics` (71883e40620a567a):
        // Clamps thread cache column (v12) and row (v11) to <= 7 at 1:1 GI trace
        // resolution so lookups stay inside the 8x8 LDS sample cache (paired with
        // `unwritten_lds.rs` boundary 1028).
        patch "CS_TemporalResolve2_Opaque_FrameStatistics: clamp cache column <= 7" {
            program: (8512, 0x425f_4f8e_ab8c_7578),
            span: 0x0644 .. 0x0648,
            scope: all_hosts,
            body: gfx10_stream![
                0x0644 => [0x2618_1887] "v_min_u32 v12, 7, v12 (was s_waitcnt vmcnt(1))",
            ],
        },
        patch "CS_TemporalResolve2_Opaque_FrameStatistics: clamp cache row <= 7" {
            program: (8512, 0x425f_4f8e_ab8c_7578),
            span: 0x0654 .. 0x0658,
            scope: all_hosts,
            body: gfx10_stream![
                0x0654 => [0x2616_1687] "v_min_u32 v11, 7, v11 (was s_waitcnt vmcnt(0))",
            ],
        },

        // `CS_Tiling_Generate_Water` (5e7cd6d3557a6c35):
        // At 1:1 GI trace resolution, still populates the third indirect dispatch
        // argument (+64) with 4 groups per tile (shift s70 = 2) before branching
        // past the half-res-only fourth argument so water reflection resolve runs.
        patch "CS_Tiling_Generate_Water: compute 1:1 trace shift s70" {
            program: (1344, 0x837b_25ca_afc3_cdd5),
            span: 0x0174 .. 0x0188,
            scope: all_hosts,
            body: gfx10_stream![
                0x0174 => [0xBF09_1802] "s_cmp_ge_u32 s2, s24",
                0x0178 => [0x8546_8082] "s_cselect_b32 s70, 2, 0",
                0x017c => [0xD406_0002, 0x0000_3002] "v_cmp_ge_f32 s[2:3], s2, s24",
                0x0184 => [0x87EA_027E] "s_and_b64 vcc, exec, s[2:3]",
            ],
        },
        patch "CS_Tiling_Generate_Water: scale third dispatch group count by s70" {
            program: (1344, 0x837b_25ca_afc3_cdd5),
            span: 0x01bc .. 0x01c4,
            scope: all_hosts,
            body: gfx10_stream![
                0x01bc => [0x8F02_4602] "s_lshl_b32 s2, s2, s70",
                0x01c0 => [0x7E08_0202] "v_mov_b32 v4, s2",
            ],
        },
        patch "CS_Tiling_Generate_Water: skip remaining half-res counts after +64 add" {
            program: (1344, 0x837b_25ca_afc3_cdd5),
            span: 0x01d4 .. 0x01d8,
            scope: all_hosts,
            body: gfx10_stream![
                0x01d4 => [0xBF87_001C] "s_cbranch_vccnz +0x1c -> 0x248",
            ],
        },

        // `CS_TemporalResolve2_Water` (9a33a94e28209a2f):
        // Replaces hardcoded 2x pixel-coordinate scaling (half-res trace -> full
        // output) with dynamic shift `s70 = 2 - s75` (1 at half-res, 0 at 1:1
        // trace) and offset stride `s71 = 2 * s70` so 1:1 Ultra GI writes directly
        // to each thread's own output pixel instead of overflowing 2x out of bounds.
        patch "CS_TemporalResolve2_Water: derive dynamic coordinate shift s70" {
            program: (78528, 0x50dd_1599_dd20_8467),
            span: 0x00fc .. 0x0100,
            scope: all_hosts,
            body: gfx10_stream![
                0x00fc => [0x81C6_4B82] "s_sub_i32 s70, 2, s75 (was v_nop)",
            ],
        },
        patch "CS_TemporalResolve2_Water: derive table offset multiplier s71" {
            program: (78528, 0x50dd_1599_dd20_8467),
            span: 0x0114 .. 0x0118,
            scope: all_hosts,
            body: gfx10_stream![
                0x0114 => [0x8F47_8146] "s_lshl_b32 s71, s70, 1 (was v_nop)",
            ],
        },
        patch "CS_TemporalResolve2_Water: apply dynamic shift to G-buffer coordinates" {
            program: (78528, 0x50dd_1599_dd20_8467),
            span: 0x01d0 .. 0x01dc,
            scope: all_hosts,
            body: gfx10_stream![
                0x01d0 => [0x3402_1646] "v_lshlrev_b32 v1, s70, v11",
                0x01d4 => [0x3400_1446] "v_lshlrev_b32 v0, s70, v10",
                0x01d8 => [0x9302_474A] "s_mul_i32 s2, s74, s71",
            ],
        },
        patch "CS_TemporalResolve2_Water: dynamic X store step (+s70)" {
            program: (78528, 0x50dd_1599_dd20_8467),
            span: 0x12f90 .. 0x12f94,
            scope: all_hosts,
            body: gfx10_stream![
                0x12f90 => [0x4A0C_0046] "v_add_nc_u32 v6, s70, v0",
            ],
        },
        patch "CS_TemporalResolve2_Water: dynamic Y store step (+s70)" {
            program: (78528, 0x50dd_1599_dd20_8467),
            span: 0x13058 .. 0x1305c,
            scope: all_hosts,
            body: gfx10_stream![
                0x13058 => [0x4A02_0246] "v_add_nc_u32 v1, s70, v1",
            ],
        },

        // Volumetric cloud/fog depth-tile list builder (`022eb4531da1421b`, #3111):
        // Each 8x8 workgroup emits 2x2 recon tiles `(gid.x*2 + (tid.x>>2), gid.y*2 + (tid.y>>2))`.
        // On odd-tile resolutions (e.g. PS5 Pro 2224x1248 -> 105x59 recon tiles dispatched as
        // [53, 30, 1]), stock omits bounds checks against `(tiles_x, tiles_y)` (`CB+0x0B90`),
        // appending 165 OOB tiles and overflowing list 0 into list 1. Hoisting the CB+0x0B90
        // load and masking `exec_lo` with `(tile_x < tiles_x && tile_y < tiles_y)` before
        // `buffer_atomic_add` and `buffer_store_format_xyzw` eliminates all OOB appends while
        // keeping even-grid dispatches bit-for-bit identical.
        patch "Volumetrics 022eb4531da1421b: guard odd-grid tile appends against CB+0x0B90" {
            program: (2240, 0x344d_95a2_00f6_26b7),
            span: 0x0700 .. 0x07b8,
            scope: all_hosts,
            body: gfx10_stream![
                0x0700 => [0x3604_0483] "v_and_b32 v2, 3, v2",
                0x0704 => [0x7DA4_0480] "v_cmpx_eq_u32 exec_lo, 0, v2",
                0x0708 => [0xBF88_002A] "s_cbranch_execz +0x2a -> 0x07b4 (s_endpgm)",
                0x070c => [0xF424_0118, 0xFA00_0B90] "s_buffer_load_dwordx2 s[4:5], s[48:51], 0x000b90 (tiles_x, tiles_y)",
                0x0714 => [0xF408_001C, 0xFA00_0060] "s_load_dwordx4 s[0:3], s[56:57], 0x000060 (tile_list UAV)",
                0x071c => [0xF408_021C, 0xFA00_0080] "s_load_dwordx4 s[8:11], s[56:57], 0x000080 (indirect_args UAV)",
                0x0724 => [0x7E04_0280] "v_mov_b32 v2, 0",
                0x0728 => [0xD8D8_0000, 0x0200_0002] "ds_read_b32 v2, v2 (tile min-depth)",
                0x0730 => [0x2C00_0082] "v_lshrrev_b32 v0, 2, v0",
                0x0734 => [0x2C02_0282] "v_lshrrev_b32 v1, 2, v1",
                0x0738 => [0xD746_0000, 0x0401_0206] "v_lshl_add_u32 v0, s6, 1, v0 (tile_x)",
                0x0740 => [0xD746_0005, 0x0405_0207] "v_lshl_add_u32 v5, s7, 1, v1 (tile_y)",
                0x0748 => [0xBF8C_C07F] "s_waitcnt lgkmcnt(0)",
                0x074c => [0x7DA8_0004] "v_cmpx_gt_u32 exec_lo, s4, v0 (tile_x < tiles_x)",
                0x0750 => [0x7DA8_0A05] "v_cmpx_gt_u32 exec_lo, s5, v5 (tile_y < tiles_y)",
                0x0754 => [0xBF88_0017] "s_cbranch_execz +0x17 -> 0x07b4 (s_endpgm)",
                0x0758 => [0x7E08_0281] "v_mov_b32 v4, 1",
                0x075c => [0x7E02_0280] "v_mov_b32 v1, 0",
                0x0760 => [0xD76F_0000, 0x0415_2100] "v_lshl_or_b32 v0, v0, 16, v5",
                0x0768 => [0xD488_0006, 0x0001_FF02, 0x0000_01F8] "v_cmp_class_f32 s6, v2, lit(0x1f8) (preserve s[4:5])",
                0x0774 => [0xD501_0002, 0x0019_0280] "v_cndmask_b32 v2, 0, 1, s6",
                0x077c => [0x3A04_0481] "v_xor_b32 v2, 1, v2",
                0x0780 => [0x3406_0485] "v_lshlrev_b32 v3, 5, v2",
                0x0784 => [0x4C04_0480] "v_sub_nc_u32 v2, 0, v2",
                0x0788 => [0xE0C8_5000, 0x8002_0403] "buffer_atomic_add v4, v3, s[8:11], 0 offen glc",
                0x0790 => [0x7E06_0280] "v_mov_b32 v3, 0",
                0x0794 => [0x9304_0405] "s_mul_i32 s4, s5, s4",
                0x0798 => [0x360C_0404] "v_and_b32 v6, s4, v2",
                0x079c => [0x7E04_0280] "v_mov_b32 v2, 0",
                0x07a0 => [0xBF8C_3F70] "s_waitcnt vmcnt(0)",
                0x07a4 => [0x4A08_0906] "v_add_nc_u32 v4, v6, v4",
                0x07a8 => [0xE01C_2000, 0x8000_0004] "buffer_store_format_xyzw v[0:3], v4, s[0:3], 0 idxen",
                0x07b0 => [0xBF80_0000] "s_nop 0",
                0x07b4 => [0xBF81_0000] "s_endpgm",
            ],
        },
    ]
}
