// @pegasus-shader-data
// Pixel shaders whose UAV handles participate in a console POPS
// (primitive-ordered pixel shading) critical section and must be declared as
// Rasterizer-Ordered Views (ROVs) on host D3D12. Paired with the POPS wait
// bypass patches in `code.rs`.
hash_set![
    // Ten builds of `PS_PedTexturedCutOutTint_Zero` (six 12544-byte builds and
    // four 13120-byte builds). Each accesses three GLC/DLC UAV textures at table
    // offsets 0x1de0, 0x1e00, and 0x1e60 inside the ordered section.
    0x8c5a_e9ea_0f21_58eb => "PS_PedTexturedCutOutTint_Zero#0 (12544B)",
    0xa766_19e2_dcb4_5652 => "PS_PedTexturedCutOutTint_Zero#1 (12544B)",
    0xaafc_f40b_30b9_df18 => "PS_PedTexturedCutOutTint_Zero#2 (12544B)",
    0xc1da_cd75_698a_5db8 => "PS_PedTexturedCutOutTint_Zero#3 (12544B)",
    0xc94f_f217_93ff_d81e => "PS_PedTexturedCutOutTint_Zero#4 (12544B)",
    0xf029_6ce9_fbe4_81cb => "PS_PedTexturedCutOutTint_Zero#5 (12544B)",
    0x09ce_e52e_3ebb_df51 => "PS_PedTexturedCutOutTint_Zero#6 (13120B)",
    0x1b1b_ee1a_b00a_82b5 => "PS_PedTexturedCutOutTint_Zero#7 (13120B)",
    0x5ac9_e776_9a54_e90c => "PS_PedTexturedCutOutTint_Zero#8 (13120B)",
    0xbb3f_113d_13bd_2788 => "PS_PedTexturedCutOutTint_Zero#9 (13120B)",
]
