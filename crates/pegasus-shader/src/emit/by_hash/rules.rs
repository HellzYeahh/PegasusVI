// @pegasus-shader-data
// DXIL-chunk BLAKE3 overrides for `ds_swizzle_b32` inactive-lane zeroing and
// provably dead phi incoming edges where console register reuse carries opaque
// descriptors or masks along edges guarded by a false VGPR validity flag.
dxil_rule_table![
    // Quad-to-wave mip reduction: swizzles v0 (thread id) at 0x748 across image
    // boundary lanes where EXEC == 0; console hardware returns 0 rather than
    // the inactive lane's thread id.
    0xcdbe_f7a4_c5a6_bfb2 => "2da4beb386509b77 CS_AlphTransmissionPrefilterMip" {
        exec_swizzle: true,
        dead_edges: [],
    },

    // Raytracing material-layer resolve variants: when layer index < 0, the
    // shader sets the VGPR validity flag to 0 and skips loading the layer record,
    // so SGPRs holding prior descriptors/masks along the skip edge are never read
    // after the join's validity test.
    0x1009_d116_6a92_7375 => "0ae69044bfd15035 CS_RaytracingResolve_ae7b7f3c_Wrapped" {
        exec_swizzle: false,
        dead_edges: [
            0x4318 <- 0x4314 : [Reg::S(1), Reg::S(7)],
        ],
    },
    0x49d4_2693_dffe_5a15 => "be85f65a58656cec CS_RaytracingResolve_ae7b7f3c_Wrapped" {
        exec_swizzle: false,
        dead_edges: [
            0x4320 <- 0x431c : [Reg::S(1), Reg::S(7)],
        ],
    },
    0xc025_2be5_3697_3bb0 => "4e69dc8770bf27fc CS_RaytracingResolve_ae7b7f3c_Wrapped" {
        exec_swizzle: false,
        dead_edges: [
            0x4020 <- 0x3fb0 : [Reg::S(1)],
            0x4b98 <- 0x4b18 : [Reg::S(1), Reg::S(6)],
        ],
    },
    0x3e83_7834_7ebf_d6ef => "a73284b60aa303ed CS_RaytracingResolve_ae7b7f3c_Wrapped" {
        exec_swizzle: false,
        dead_edges: [
            0x4198 <- 0x4128 : [Reg::S(1)],
            0x4d10 <- 0x4c90 : [Reg::S(1), Reg::S(6)],
        ],
    },
    0x2888_ef21_2561_3a27 => "f018c205b5199d39 CS_RaytracingResolve_ae7b7f3c_Wrapped" {
        exec_swizzle: false,
        dead_edges: [
            0x4168 <- 0x40f8 : [Reg::S(1)],
            0x4cd8 <- 0x4c60 : [Reg::S(1)],
        ],
    },
    0xf2e4_d715_aed9_aaa5 => "203f78efece5bbdf CS_RaytracingResolve_b1139868_Wrapped" {
        exec_swizzle: false,
        dead_edges: [
            0x3be0 <- 0x3b70 : [Reg::S(1)],
            0x4758 <- 0x4754 : [Reg::S(1)],
        ],
    },
    0x3c89_2f75_2a0e_c7b1 => "52ab310c43b9f99c CS_RaytracingResolve_b1139868_Wrapped" {
        exec_swizzle: false,
        dead_edges: [
            0x3d20 <- 0x3cb0 : [Reg::S(1)],
            0x4890 <- 0x4818 : [Reg::S(1), Reg::S(9)],
        ],
    },
    0xa9b1_6f07_d49b_0865 => "a1266cc7391ae0d6 CS_RaytracingResolve_b1139868_Wrapped" {
        exec_swizzle: false,
        dead_edges: [
            0x3d30 <- 0x3cc0 : [Reg::S(1)],
            0x48a8 <- 0x48a4 : [Reg::S(1)],
        ],
    },
    0x21f4_14fc_a24d_aada => "3d10c5ac254b9a3d CS_RaytracingResolve_b1139868_Wrapped" {
        exec_swizzle: false,
        dead_edges: [
            0x2780 <- 0x277c : [Reg::S(12)],
        ],
    },

    // Depth-bin bitmask array v3..v14 indexed by M0 clamped to 0..=11 via
    // `v_med3_u32`: pre-loop bulk copy touches v15..v18 with UAV descriptor
    // dwords, but dynamic indexing never reaches past v14 before v15..v18
    // are overwritten after the loop.
    0x7dbc_0571_bb32_c1b7 => "11eeb27c2d15980d CS_PrescalarizeLightLoop_68be7063_Wrapped" {
        exec_swizzle: false,
        dead_edges: [
            0x280 <- 0xe4 : [Reg::V(15), Reg::V(16), Reg::V(17), Reg::V(18)],
        ],
    },
]
