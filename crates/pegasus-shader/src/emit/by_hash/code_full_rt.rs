// The entries of `by_hash::CODE_FULL_RT`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`), and none of these
// applies while Full RT is off. Each entry: the part of Full RT it belongs to (a bit of
// `by_hash::set_full_rt`'s mask, named in `pegasus-gpu` `fullrt`), and the stretch replaced.
&[
    // Part 1, the reflections' ray budget: CS_RayBudgeting_Cull_RayBinning (03e3e26783a5799b).
    // The program gives each reflection texel that wants a ray a level, 0 to 3: at 3 the
    // texel is traced, at 2 three texels of four are ((x | y) & 1), at 1 a checkerboard, at 0
    // one of four, the pattern moving with the frame; a texel left out gets bit 29 in its
    // trace word (0xb84) and is filled from its neighbours and the last frames
    // (CS_RayBudgeting_Fill, the temporal resolve). The level is the least of:
    // - the budget's, min(3, 4 * sat(S * sat(B / T) / C)) (0x688-0x6c8): B and S the budget
    //   and its scale for the kind of surface (the reflection constants' floats at
    //   (kind + 35) * 16), T the frame's wanted rays (CS_RayBudgeting_Accumulate's sum), C
    //   those of the texel's screen region (one of 24). Measured at half-size traces: it
    //   leaves out 12 to 38 % of the wanted rays on glass (the alpha kind) indoors, under
    //   1 % elsewhere.
    // - a level from the view angle, 3 * sat(scale * (n.v / 2 + 0.5) + bias) rounded at
    //   random (0x738-0x7a0; scale and bias the constants' floats at (kind + 13) * 16, the
    //   term on when the dword at 0x2b8 is set). With the trace as large as the output
    //   (global illumination at ultra) this level is 0 for every texel of every kind: three
    //   of four wanted rays are left out (74.4 to 75.1 % measured) and as many are traced as
    //   at half size, a quarter of each quad a frame.
    // - for opaque surfaces a quarter-size mask's level (0x6d0-0x728) and two material
    //   classes (0x7a8-0x808); opaque texels the last frame has nothing for go back to 3
    //   (0x80c-0x988).
    // Here the first is 3 and the second is not taken: no wanted ray is left out for the
    // budget or the quality level, the opaque surfaces' own terms stay.
    (
        1,
        Code {
            len: 3456,
            fnv: 0xeb2a_d04b_8505_73f6,
            from: 0x6c8,
            to: 0x6cc,
            every_host: true,
            words: &[
                0x7E18_0283, // 6c8 v_mov_b32 v12, 3 (v_min_u32 v12, 3, v12 in the title's code)
            ],
        },
    ),
    (
        1,
        Code {
            len: 3456,
            fnv: 0xeb2a_d04b_8505_73f6,
            from: 0x7a0,
            to: 0x7a4,
            every_host: true,
            words: &[], // 7a0 s_nop (v_min_u32 v12, v12, v13: the angle's level)
        },
    ),
    // Part 2, the local lights' shadow rays: CS_RTConstantCostShadowsTileClassificationNormalCones
    // (2620618869072a85). For each light of a tile the program takes the light's share of
    // the tile's lighting (v44 at 0x26e8) and gives it a trace rate: a ray a pixel from a
    // share of 0.75 (v46 = 1 at 0x2708), one in two pixels from 0.5, one in four from 0.25,
    // one in eight below (0x2714-0x2740, run by the lanes whose share is under the literal
    // of the `v_cmpx_gt_f32` at 0x2714); the rate picks the list the tile goes to and so the
    // trace that runs it (CS_TraceShadowRays_{FullAdaptive,Half,Quarter,Eighth}). The literal
    // becomes 0.0: no lane runs the stretch (a share is not negative), every traced light
    // keeps a ray a pixel. Which lights are traced at all (0x2754-0x2788) is as it was.
    (
        2,
        Code {
            len: 12544,
            fnv: 0xb65c_23c4_01d0_60aa,
            from: 0x2718,
            to: 0x271c,
            every_host: true,
            words: &[
                0x0000_0000, // 2718 the literal of v_cmpx_gt_f32 exec, lit, v44 (0x3f40068e, 0.75)
            ],
        },
    ),
]
