// @pegasus-shader-data
//
// Static catalog of the title's wave32 inline BVH traversal sites lowered to host
// DXIL RayQuery instructions by `emit::sites`. Excluded from the global
// `pegasus_shader::sources()` fingerprint; per-shader invalidation is hashed
// structurally by `emit::sites::feed`.
&[
    // IrradianceCache_ShadowTrace_WithFar: Wave32 64-bit BVH shadow probes: near TLAS query followed by far TLAS fallback on miss.
    rt_shader!(0xf607_780a_a8e5_02d0 => [
        // [0] Near TLAS shadow ray (force-opaque, accept-first-hit, mask 0x40)
        rt_opaque_bvh64! {
            span: 0x438 => 0xb38, bvh: 0x688,
            ray: tmax(14), orig(16, 47, 17), dir(19, 21, 5),
            tlas: 0x5c, roots: [0x384],
            flags: RF_FORCE_OPAQUE | RF_ACCEPT_FIRST_HIT, mask: 0x40, tmin: fixed(0.0),
            out: [7 => Hit],
        },
        // [1] Far TLAS fallback ray (force-opaque, accept-first-hit, front-face cull, mask 0x40)
        rt_opaque_bvh64! {
            span: 0xc30 => 0x1340, bvh: 0xe80,
            ray: tmax(46), orig(14, 15, 9), dir(17, 18, 13),
            tlas: 0xb58, roots: [0xbc4],
            flags: RF_FORCE_OPAQUE | RF_ACCEPT_FIRST_HIT | RF_CULL_FRONT, mask: 0x40, tmin: fixed(0.0),
            out: [7 => Hit],
        },
    ]),
    // CS_RaytraceShadows_Mixed: Wave32 64-bit BVH mixed shadow pass with dynamic per-lane t_min in v7 across two TLAS views.
    rt_shader!(0x0873_f80d_d84a_3c5c => [
        // [0] Primary TLAS shadow query (mask 0x80, dynamic t_min = v7)
        rt_opaque_bvh64! {
            span: 0x6e0 => 0xde0, bvh: 0x930,
            ray: tmax(18), orig(21, 23, 26), dir(19, 22, 24),
            tlas: 0x62c, roots: [0x6b0],
            flags: RF_FORCE_OPAQUE | RF_ACCEPT_FIRST_HIT, mask: 0x80, tmin: vgpr(7, 0xc80),
            out: [15 => Hit],
        },
        // [1] Secondary TLAS standalone path (mask 0x40, back-face cull, dynamic t_min = v7)
        rt_opaque_bvh64! {
            span: 0xf30 => 0x1630, bvh: 0x1180,
            ray: tmax(8), orig(18, 20, 12), dir(44, 19, 25),
            tlas: 0x5dc, roots: [0xec0],
            flags: RF_FORCE_OPAQUE | RF_ACCEPT_FIRST_HIT | RF_CULL_BACK, mask: 0x40, tmin: vgpr(7, 0x14d0),
            out: [14 => Hit],
        },
        // [2] Secondary TLAS continuation after primary miss (mask 0x40, back-face cull, dynamic t_min = v7)
        rt_opaque_bvh64! {
            span: 0x1660 => 0x1d70, bvh: 0x18b0,
            ray: tmax(8), orig(21, 22, 23), dir(24, 25, 44),
            tlas: 0x5dc, roots: [0xe30],
            flags: RF_FORCE_OPAQUE | RF_ACCEPT_FIRST_HIT | RF_CULL_BACK, mask: 0x40, tmin: vgpr(7, 0x1c10),
            out: [14 => Hit],
        },
    ]),
    // LaserLightShadowRaytracing: Wave32 split 32-bit BVH walk (wave-shared TLAS traversal + per-lane BLAS closest-hit).
    rt_shader!(0x32ed_072b_9f84_5048 => [
        // [0] Split 32-bit closest-hit walk (force-opaque, back-face cull, mask 0xd5)
        rt_opaque_bvh32! {
            span: 0x170 => 0xcc8, top: 0x1c8, bottom: 0x880,
            ray: tmax(4), orig(1, 2, 3), dir(6, 9, 11),
            tlas: 0x74, roots: [0xc4],
            flags: RF_FORCE_OPAQUE | RF_CULL_BACK, mask: 0xd5, tmin: fixed(0.0),
            out: [7 => Hit, 14 => Zero, 4 => TMax],
        },
    ]),
    // CS_GatherAlphaVBuffer_WithFar: Wave32 64-bit BVH alpha-tested V-buffer gather with near/far sphere split plus upward probe.
    rt_shader!(0x36f0_4a4e_d0ad_1d9b => [
        // [0] Outside-sphere standalone trace against view 0 (force-non-opaque, mask 0x48)
        rt_alpha_bvh64! {
            span: 0x518 => 0xef0, bvh: 0x780,
            ray: tmax(11), orig(25, 27, 30), dir(24, 26, 28),
            tlas: 0x260, roots: [0x470],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x48,
            out: [18 => Hit, 15 => Inst, 11 => TMax, 16 => Kind, 6 => BaryI, 5 => BaryJ, 39 => Zero],
            committed_loads: [
                0xf84 => Contrib, 0xfb0 => Base, 0xfe0 => Geom, 0x1028 => Base,
                0x1058 => Geom, 0x109c => InstIdx, 0x10cc => Base, 0x1114 => Prim,
            ],
            loop_body: 0xb4c => 0xd7c, commit: eq(53, u32::MAX),
            cand: [37 => CandT, 48 => Kind, 19 => Hit, 21 => Inst],
            cand_loads: [0xb84 => Contrib, 0xbb0 => Base, 0xbe0 => Geom, 0xce4 => InstId],
            link: solo,
        },
        // [1] Inside-sphere primary trace against view 1 (paired with continuation site 2)
        rt_alpha_bvh64! {
            span: 0x1418 => 0x1ee8, bvh: 0x1670,
            ray: tmax(28), orig(33, 35, 37), dir(31, 34, 36),
            tlas: 0x248, roots: [0x1360],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x48,
            out: [22 => Hit, 23 => Inst, 28 => TMax, 20 => Kind, 6 => BaryI, 5 => BaryJ, 25 => Zero],
            committed_loads: [
                0x2aa0 => Contrib, 0x2acc => Base, 0x2afc => Geom, 0x2b44 => Base,
                0x2b74 => Geom, 0x2bc4 => InstIdx, 0x2bf0 => Base, 0x2c38 => Prim,
            ],
            loop_body: 0x1a3c => 0x1d74, commit: eq(62, u32::MAX),
            cand: [45 => CandT, 55 => Kind, 10 => Hit, 29 => Inst],
            cand_loads: [
                0x1a74 => Contrib, 0x1aa0 => Base, 0x1ad0 => Geom, 0x1bd4 => InstId,
                0x1c54 => Base, 0x1ca0 => Prim, 0x1d0c => InstId,
            ],
            link: pair(2),
        },
        // [2] Post-sphere continuation against view 0 on site 1 misses (paired with site 1)
        rt_alpha_bvh64! {
            span: 0x2020 => 0x29e0, bvh: 0x2278,
            ray: tmax(27), orig(37, 38, 39), dir(40, 41, 42),
            tlas: 0x260, roots: [0x1fb0],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x48,
            out: [22 => Hit, 23 => Inst, 27 => TMax, 20 => Kind, 6 => BaryI, 5 => BaryJ, 25 => Zero],
            committed_loads: [],
            loop_body: 0x2644 => 0x286c, commit: eq(57, u32::MAX),
            cand: [45 => CandT, 55 => Kind, 31 => Hit, 32 => Inst],
            cand_loads: [0x267c => Contrib, 0x26a8 => Base, 0x26d8 => Geom, 0x281c => InstId],
            link: pair(1),
        },
        // [3] Vertical skyward trace against view 1 (hardware opacity, back-face cull, mask 0x58)
        rt_alpha_bvh64! {
            span: 0x3a58 => 0x4348, bvh: 0x3cb8,
            ray: tmax(4), orig(26, 27, 29), dir(13, 8, 28),
            tlas: 0x248, roots: [0x39cc],
            flags: RF_CULL_BACK, mask: 0x58,
            out: [23 => Hit, 4 => TMax],
            committed_loads: [],
            loop_body: 0x4040 => 0x41f4, commit: eq(48, u32::MAX),
            cand: [37 => CandT, 7 => Hit, 12 => Inst],
            cand_loads: [0x4074 => Contrib, 0x40a0 => Base, 0x40d0 => Geom, 0x416c => InstId],
            link: solo,
        },
    ]),
    // CS_Primary_GatherVBuffer_WithFar: Wave32 64-bit BVH primary probe gather: two-phase near/far alpha-tested traces plus auxiliary view.
    rt_shader!(0x3592_426e_3e91_42d8 => [
        // [0] Phase 1 standalone near-TLAS trace (mask 0x58)
        rt_alpha_bvh64! {
            span: 0xe60 => 0x1940, bvh: 0x10c8,
            ray: tmax(20), orig(30, 32, 35), dir(29, 31, 33),
            tlas: 0x34c, roots: [0x8d8],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x58,
            out: [22 => Hit, 21 => Inst, 20 => TMax, 12 => Kind, 13 => BaryI, 14 => BaryJ, 44 => Zero],
            committed_loads: [
                0x19ec => Contrib, 0x1a18 => Base, 0x1a48 => Geom, 0x1a90 => Base,
                0x1ac0 => Geom, 0x1b08 => InstIdx, 0x1b3c => Base, 0x1b80 => Prim,
            ],
            loop_body: 0x1494 => 0x17cc, commit: eq(60, u32::MAX),
            cand: [42 => CandT, 53 => Kind, 10 => Hit, 27 => Inst],
            cand_loads: [
                0x14cc => Contrib, 0x14f8 => Base, 0x1528 => Geom, 0x162c => InstId,
                0x16ac => Base, 0x16f8 => Prim, 0x1764 => InstId,
            ],
            link: solo,
        },
        // [1] Phase 1 standalone far-TLAS trace (mask 0x58)
        rt_alpha_bvh64! {
            span: 0x1c18 => 0x25f0, bvh: 0x1e80,
            ray: tmax(20), orig(26, 28, 31), dir(25, 27, 29),
            tlas: 0x344, roots: [0xb38],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x58,
            out: [11 => Hit, 16 => Inst, 20 => TMax, 12 => Kind, 13 => BaryI, 14 => BaryJ, 40 => Zero],
            committed_loads: [
                0x2684 => Contrib, 0x26b0 => Base, 0x26e0 => Geom, 0x2728 => Base,
                0x2758 => Geom, 0x27a0 => InstIdx, 0x27d0 => Base, 0x2814 => Prim,
            ],
            loop_body: 0x224c => 0x247c, commit: eq(54, u32::MAX),
            cand: [38 => CandT, 49 => Kind, 19 => Hit, 22 => Inst],
            cand_loads: [0x2284 => Contrib, 0x22b0 => Base, 0x22e0 => Geom, 0x23e4 => InstId],
            link: solo,
        },
        // [2] Phase 2 standalone far-TLAS trace after relocated origin (mask 0x58)
        rt_alpha_bvh64! {
            span: 0x2b48 => 0x3520, bvh: 0x2db0,
            ray: tmax(17), orig(32, 34, 41), dir(31, 33, 35),
            tlas: 0x344, roots: [0x2ab4],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x58,
            out: [20 => Hit, 21 => Inst, 17 => TMax, 12 => Kind, 13 => BaryI, 14 => BaryJ, 46 => Zero],
            committed_loads: [
                0x35b4 => Contrib, 0x35e0 => Base, 0x3610 => Geom, 0x3658 => Base,
                0x3688 => Geom, 0x36cc => InstIdx, 0x36f8 => Base, 0x3744 => Prim,
            ],
            loop_body: 0x317c => 0x33ac, commit: eq(60, u32::MAX),
            cand: [44 => CandT, 55 => Kind, 23 => Hit, 26 => Inst],
            cand_loads: [0x31b4 => Contrib, 0x31e0 => Base, 0x3210 => Geom, 0x3314 => InstId],
            link: solo,
        },
        // [3] Phase 2 near-TLAS trace (paired with far continuation site 5)
        rt_alpha_bvh64! {
            span: 0x3a50 => 0x4520, bvh: 0x3ca8,
            ray: tmax(36), orig(40, 43, 46), dir(39, 41, 45),
            tlas: 0x34c, roots: [0x39a8],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x58,
            out: [20 => Hit, 30 => Inst, 36 => TMax, 12 => Kind, 13 => BaryI, 14 => BaryJ, 32 => Zero],
            committed_loads: [
                0x5cd8 => Contrib, 0x5d04 => Base, 0x5d34 => Geom, 0x5d7c => Base,
                0x5dac => Geom, 0x5df8 => InstIdx, 0x5e2c => Base, 0x5e70 => Prim,
            ],
            loop_body: 0x4074 => 0x43ac, commit: eq(70, u32::MAX),
            cand: [53 => CandT, 63 => Kind, 22 => Hit, 34 => Inst],
            cand_loads: [
                0x40ac => Contrib, 0x40d8 => Base, 0x4108 => Geom, 0x420c => InstId,
                0x4290 => Base, 0x42d8 => Prim, 0x4344 => InstId,
            ],
            link: pair(5),
        },
        // [4] Phase 1 near-TLAS trace (paired with far continuation site 7)
        rt_alpha_bvh64! {
            span: 0x4650 => 0x5120, bvh: 0x48a8,
            ray: tmax(28), orig(33, 36, 39), dir(32, 35, 37),
            tlas: 0x34c, roots: [0xd48],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x58,
            out: [20 => Hit, 25 => Inst, 28 => TMax, 12 => Kind, 13 => BaryI, 14 => BaryJ, 27 => Zero],
            committed_loads: [
                0x97a8 => Contrib, 0x97d4 => Base, 0x9804 => Geom, 0x984c => Base,
                0x987c => Geom, 0x98c8 => InstIdx, 0x98f4 => Base, 0x9940 => Prim,
            ],
            loop_body: 0x4c74 => 0x4fac, commit: eq(63, u32::MAX),
            cand: [46 => CandT, 56 => Kind, 10 => Hit, 30 => Inst],
            cand_loads: [
                0x4cac => Contrib, 0x4cd8 => Base, 0x4d08 => Geom, 0x4e0c => InstId,
                0x4e90 => Base, 0x4ed8 => Prim, 0x4f44 => InstId,
            ],
            link: pair(7),
        },
        // [5] Phase 2 far-TLAS continuation on site 3 misses (paired with site 3)
        rt_alpha_bvh64! {
            span: 0x5258 => 0x5c18, bvh: 0x54b0,
            ray: tmax(17), orig(36, 38, 39), dir(40, 41, 42),
            tlas: 0x344, roots: [0x45d4],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x58,
            out: [20 => Hit, 30 => Inst, 17 => TMax, 12 => Kind, 13 => BaryI, 14 => BaryJ, 32 => Zero],
            committed_loads: [],
            loop_body: 0x587c => 0x5aa4, commit: eq(61, u32::MAX),
            cand: [49 => CandT, 59 => Kind, 22 => Hit, 35 => Inst],
            cand_loads: [0x58b4 => Contrib, 0x58e0 => Base, 0x5910 => Geom, 0x5a54 => InstId],
            link: pair(3),
        },
        // [6] Auxiliary view 2 back-face commit loop (mask 0xff, commits hit_kind != 0xfe)
        rt_alpha_bvh64! {
            span: 0x77e8 => 0x7f68, bvh: 0x7a50,
            ray: tmax(14), orig(31, 33, 40), dir(30, 32, 35),
            tlas: 0x7724, roots: [0x779c],
            flags: RF_FORCE_NON_OPAQUE, mask: 0xff,
            out: [19 => Hit, 14 => TMax, 46 => Zero],
            committed_loads: [],
            loop_body: 0x7e04 => 0x7e18, commit: ne(47, 0xfe),
            cand: [43 => CandT, 47 => Kind, 49 => Zero, 18 => Hit],
            cand_loads: [],
            link: solo,
        },
        // [7] Phase 1 far-TLAS continuation on site 4 misses (paired with site 4)
        rt_alpha_bvh64! {
            span: 0x8d28 => 0x96e8, bvh: 0x8f80,
            ray: tmax(29), orig(34, 35, 36), dir(37, 38, 39),
            tlas: 0x344, roots: [0x51d8],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x58,
            out: [20 => Hit, 25 => Inst, 29 => TMax, 12 => Kind, 13 => BaryI, 14 => BaryJ, 27 => Zero],
            committed_loads: [],
            loop_body: 0x934c => 0x9574, commit: eq(58, u32::MAX),
            cand: [46 => CandT, 56 => Kind, 32 => Hit, 33 => Inst],
            cand_loads: [0x9384 => Contrib, 0x93b0 => Base, 0x93e0 => Geom, 0x9524 => InstId],
            link: pair(4),
        },
    ]),
    // ProbeGather_VBuffer_Variant: Wave32 64-bit BVH two-phase near/far probe gather variant mirroring the 8-site layout across 3 TLAS views.
    rt_shader!(0xb58e_b3ca_6ee4_6427 => [
        // [0] Phase 1 standalone near-TLAS trace (mask 0x58)
        rt_alpha_bvh64! {
            span: 0xd80 => 0x1860, bvh: 0xfe8,
            ray: tmax(21), orig(31, 33, 36), dir(30, 32, 34),
            tlas: 0x98, roots: [0x7f0],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x58,
            out: [23 => Hit, 22 => Inst, 21 => TMax, 12 => Kind, 13 => BaryI, 14 => BaryJ, 45 => Zero],
            committed_loads: [
                0x190c => Contrib, 0x1938 => Base, 0x1968 => Geom, 0x19b0 => Base,
                0x19e0 => Geom, 0x1a28 => InstIdx, 0x1a50 => Base, 0x1aa0 => Prim,
            ],
            loop_body: 0x13b4 => 0x16ec, commit: eq(61, u32::MAX),
            cand: [43 => CandT, 54 => Kind, 15 => Hit, 28 => Inst],
            cand_loads: [
                0x13ec => Contrib, 0x1418 => Base, 0x1448 => Geom, 0x154c => InstId,
                0x15cc => Base, 0x1618 => Prim, 0x1684 => InstId,
            ],
            link: solo,
        },
        // [1] Phase 1 standalone far-TLAS trace (mask 0x58)
        rt_alpha_bvh64! {
            span: 0x1b38 => 0x2510, bvh: 0x1da0,
            ray: tmax(21), orig(27, 29, 32), dir(26, 28, 30),
            tlas: 0x7c, roots: [0xa54],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x58,
            out: [15 => Hit, 17 => Inst, 21 => TMax, 12 => Kind, 13 => BaryI, 14 => BaryJ, 41 => Zero],
            committed_loads: [
                0x25a4 => Contrib, 0x25d0 => Base, 0x2600 => Geom, 0x2648 => Base,
                0x2678 => Geom, 0x26c0 => InstIdx, 0x26f0 => Base, 0x2734 => Prim,
            ],
            loop_body: 0x216c => 0x239c, commit: eq(55, u32::MAX),
            cand: [39 => CandT, 50 => Kind, 20 => Hit, 24 => Inst],
            cand_loads: [0x21a4 => Contrib, 0x21d0 => Base, 0x2200 => Geom, 0x2304 => InstId],
            link: solo,
        },
        // [2] Phase 2 standalone far-TLAS trace (mask 0x58)
        rt_alpha_bvh64! {
            span: 0x2a68 => 0x3440, bvh: 0x2cd0,
            ray: tmax(18), orig(33, 35, 42), dir(32, 34, 36),
            tlas: 0x7c, roots: [0x29d4],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x58,
            out: [21 => Hit, 22 => Inst, 18 => TMax, 12 => Kind, 13 => BaryI, 14 => BaryJ, 47 => Zero],
            committed_loads: [
                0x34d4 => Contrib, 0x3500 => Base, 0x3530 => Geom, 0x3578 => Base,
                0x35a8 => Geom, 0x35ec => InstIdx, 0x3618 => Base, 0x3664 => Prim,
            ],
            loop_body: 0x309c => 0x32cc, commit: eq(61, u32::MAX),
            cand: [45 => CandT, 56 => Kind, 24 => Hit, 27 => Inst],
            cand_loads: [0x30d4 => Contrib, 0x3100 => Base, 0x3130 => Geom, 0x3234 => InstId],
            link: solo,
        },
        // [3] Phase 2 near-TLAS trace (paired with far continuation site 5)
        rt_alpha_bvh64! {
            span: 0x3970 => 0x4440, bvh: 0x3bc8,
            ray: tmax(37), orig(41, 43, 47), dir(40, 42, 45),
            tlas: 0x98, roots: [0x38c8],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x58,
            out: [21 => Hit, 31 => Inst, 37 => TMax, 12 => Kind, 13 => BaryI, 14 => BaryJ, 33 => Zero],
            committed_loads: [
                0x5bf8 => Contrib, 0x5c24 => Base, 0x5c54 => Geom, 0x5c9c => Base,
                0x5ccc => Geom, 0x5d18 => InstIdx, 0x5d48 => Base, 0x5d90 => Prim,
            ],
            loop_body: 0x3f94 => 0x42cc, commit: eq(72, u32::MAX),
            cand: [54 => CandT, 64 => Kind, 23 => Hit, 38 => Inst],
            cand_loads: [
                0x3fcc => Contrib, 0x3ff8 => Base, 0x4028 => Geom, 0x412c => InstId,
                0x41ac => Base, 0x41f8 => Prim, 0x4264 => InstId,
            ],
            link: pair(5),
        },
        // [4] Phase 1 near-TLAS trace (paired with far continuation site 7)
        rt_alpha_bvh64! {
            span: 0x4570 => 0x5040, bvh: 0x47c8,
            ray: tmax(29), orig(34, 37, 40), dir(33, 35, 39),
            tlas: 0x98, roots: [0xc64],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x58,
            out: [21 => Hit, 26 => Inst, 29 => TMax, 12 => Kind, 13 => BaryI, 14 => BaryJ, 28 => Zero],
            committed_loads: [
                0x8f70 => Contrib, 0x8f9c => Base, 0x8fcc => Geom, 0x9014 => Base,
                0x9044 => Geom, 0x9090 => InstIdx, 0x90c4 => Base, 0x9108 => Prim,
            ],
            loop_body: 0x4b94 => 0x4ecc, commit: eq(64, u32::MAX),
            cand: [47 => CandT, 57 => Kind, 11 => Hit, 17 => Inst],
            cand_loads: [
                0x4bcc => Contrib, 0x4bf8 => Base, 0x4c28 => Geom, 0x4d2c => InstId,
                0x4dac => Base, 0x4df8 => Prim, 0x4e64 => InstId,
            ],
            link: pair(7),
        },
        // [5] Phase 2 far-TLAS continuation on site 3 misses (paired with site 3)
        rt_alpha_bvh64! {
            span: 0x5178 => 0x5b38, bvh: 0x53d0,
            ray: tmax(18), orig(37, 39, 40), dir(41, 42, 43),
            tlas: 0x7c, roots: [0x44f4],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x58,
            out: [21 => Hit, 31 => Inst, 18 => TMax, 12 => Kind, 13 => BaryI, 14 => BaryJ, 33 => Zero],
            committed_loads: [],
            loop_body: 0x579c => 0x59c4, commit: eq(62, u32::MAX),
            cand: [50 => CandT, 60 => Kind, 23 => Hit, 36 => Inst],
            cand_loads: [0x57d4 => Contrib, 0x5800 => Base, 0x5830 => Geom, 0x5974 => InstId],
            link: pair(3),
        },
        // [6] Auxiliary view 2 back-face commit loop (mask 0xff, commits hit_kind != 0xfe)
        rt_alpha_bvh64! {
            span: 0x7050 => 0x77d0, bvh: 0x72b8,
            ray: tmax(18), orig(33, 35, 42), dir(32, 34, 37),
            tlas: 0x6f90, roots: [0x7010],
            flags: RF_FORCE_NON_OPAQUE, mask: 0xff,
            out: [29 => Hit, 18 => TMax, 48 => Zero],
            committed_loads: [],
            loop_body: 0x766c => 0x7680, commit: ne(49, 0xfe),
            cand: [45 => CandT, 49 => Kind, 51 => Zero, 20 => Hit],
            cand_loads: [],
            link: solo,
        },
        // [7] Phase 1 far-TLAS continuation on site 4 misses (paired with site 4)
        rt_alpha_bvh64! {
            span: 0x84f0 => 0x8eb0, bvh: 0x8748,
            ray: tmax(30), orig(35, 36, 37), dir(38, 39, 40),
            tlas: 0x7c, roots: [0x50f8],
            flags: RF_FORCE_NON_OPAQUE, mask: 0x58,
            out: [21 => Hit, 26 => Inst, 30 => TMax, 12 => Kind, 13 => BaryI, 14 => BaryJ, 28 => Zero],
            committed_loads: [],
            loop_body: 0x8b14 => 0x8d3c, commit: eq(59, u32::MAX),
            cand: [47 => CandT, 57 => Kind, 33 => Hit, 34 => Inst],
            cand_loads: [0x8b4c => Contrib, 0x8b78 => Base, 0x8ba8 => Geom, 0x8cec => InstId],
            link: pair(4),
        },
    ]),
    // CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar: Wave32 64-bit BVH binned screen-probe traces: hardware-opacity near/far traces plus two auxiliary back-face passes.
    rt_shader!(0xf22a_76fc_b967_ee59 => [
        // [0] Outside-sphere standalone trace against view 0 (back-face cull, mask 0xda)
        rt_alpha_bvh64! {
            span: 0x8b0 => 0x1210, bvh: 0xb1c,
            ray: tmax(28), orig(33, 35, 41), dir(26, 32, 36),
            tlas: 0x600, roots: [0x7e8],
            flags: RF_CULL_BACK, mask: 0xda,
            out: [30 => Hit, 31 => Inst, 28 => TMax, 29 => Kind, 17 => BaryI, 27 => BaryJ, 45 => Zero],
            committed_loads: [
                0x12ac => Contrib, 0x12d8 => Base, 0x1308 => Geom, 0x1354 => Base,
                0x1384 => Geom, 0x13d0 => InstIdx, 0x1404 => Base, 0x1444 => Prim,
            ],
            loop_body: 0xee4 => 0x109c, commit: eq(59, u32::MAX),
            cand: [44 => CandT, 20 => Hit, 22 => Inst],
            cand_loads: [0xf1c => Contrib, 0xf48 => Base, 0xf78 => Geom, 0x1014 => InstId],
            link: solo,
        },
        // [1] Inside-sphere primary trace against view 1 (back-face cull, paired with site 2)
        rt_alpha_bvh64! {
            span: 0x1738 => 0x21b0, bvh: 0x1994,
            ray: tmax(37), orig(29, 42, 43), dir(44, 45, 46),
            tlas: 0x1620, roots: [0x16c4],
            flags: RF_CULL_BACK, mask: 0xda,
            out: [35 => Hit, 36 => Inst, 37 => TMax, 30 => Kind, 33 => BaryI, 34 => BaryJ, 25 => Zero],
            committed_loads: [
                0x2d10 => Contrib, 0x2d3c => Base, 0x2d70 => Geom, 0x2db8 => Base,
                0x2dec => Geom, 0x2e38 => InstIdx, 0x2e6c => Base, 0x2eac => Prim,
            ],
            loop_body: 0x1d64 => 0x203c, commit: eq(68, u32::MAX),
            cand: [52 => CandT, 17 => Hit, 26 => Inst],
            cand_loads: [
                0x1d9c => Contrib, 0x1dc8 => Base, 0x1df8 => Geom, 0x1e94 => InstId,
                0x1f14 => Base, 0x1f60 => Prim, 0x1fdc => InstId,
            ],
            link: pair(2),
        },
        // [2] Post-sphere continuation against view 0 on site 1 misses (paired with site 1)
        rt_alpha_bvh64! {
            span: 0x22e8 => 0x2c40, bvh: 0x2544,
            ray: tmax(26), orig(29, 37, 43), dir(44, 45, 46),
            tlas: 0x600, roots: [0x2280],
            flags: RF_CULL_BACK, mask: 0xda,
            out: [35 => Hit, 36 => Inst, 26 => TMax, 30 => Kind, 33 => BaryI, 34 => BaryJ, 25 => Zero],
            committed_loads: [],
            loop_body: 0x2914 => 0x2acc, commit: eq(60, u32::MAX),
            cand: [49 => CandT, 27 => Hit, 28 => Inst],
            cand_loads: [0x294c => Contrib, 0x2978 => Base, 0x29a8 => Geom, 0x2a84 => InstId],
            link: pair(1),
        },
        // [3] Auxiliary view 2 trace on primary misses (mask 0xff, commits hit_kind != 0xfe)
        rt_alpha_bvh64! {
            span: 0x2ff0 => 0x3818, bvh: 0x329c,
            ray: tmax(16), orig(34, 36, 43), dir(33, 35, 38),
            tlas: 0x2ef4, roots: [0x2f6c],
            flags: RF_FORCE_NON_OPAQUE, mask: 0xff,
            out: [31 => Hit, 16 => TMax, 49 => Zero],
            committed_loads: [],
            loop_body: 0x3694 => 0x36b0, commit: ne(50, 0xfe),
            cand: [46 => CandT, 50 => Kind, 52 => Zero, 29 => Hit],
            cand_loads: [],
            link: solo,
        },
        // [4] Auxiliary view 2 trace on site 1 hits (mask 0xff, commits hit_kind != 0xfe)
        rt_alpha_bvh64! {
            span: 0x39f8 => 0x4220, bvh: 0x3ca4,
            ray: tmax(28), orig(36, 38, 45), dir(35, 37, 40),
            tlas: 0x2ef4, roots: [0x3974],
            flags: RF_FORCE_NON_OPAQUE, mask: 0xff,
            out: [33 => Hit, 28 => TMax, 51 => Zero],
            committed_loads: [],
            loop_body: 0x409c => 0x40b8, commit: ne(52, 0xfe),
            cand: [48 => CandT, 52 => Kind, 54 => Zero, 31 => Hit],
            cand_loads: [],
            link: solo,
        },
    ]),
]
