// @pegasus-shader-data
// Shaders whose immediate 4-dword sampler descriptor is chosen by a scalar
// branch (typically clamp vs. wrap depending on a material constant). Because
// DXIL disallows control-flow phi/select on sampler handles, lowering emits
// dual static samplers and selects the sampled channels post-join.
hash_set![
    // Domain shader terrain/cascade-shadow variants
    0x925d_917c_e786_62eb => "MST_DS_CascadeShadows_PNTriTexture [0x1800->0x182c]",
    0xefce_39ec_51c4_43c0 => "MST_DS_TerrainTransform [0x15b4->0x15e8]",
    0xf4fd_42dc_10eb_d74d => "MST_DS_TerrainTransform [0x15b4->0x15e8]",
    // Mirror reflection deferred pixel shaders
    0x0281_9821_9db4_3888 => "PS_MirrorReflectionTexturedDeferred [0x2e8->0x318]",
    0x3867_7130_6a52_6f9e => "PS_MirrorReflectionTexturedDeferred [0x23c->0x26c]",
    0x433f_b2ae_ec8a_63f2 => "PS_MirrorReflectionTexturedDeferred [0x270->0x29c]",
    0x4909_ccd6_9ef2_9ded => "PS_MirrorReflectionTexturedDeferred [0x344->0x374]",
    0x6c3a_24ab_3406_c760 => "PS_MirrorReflectionTexturedDeferred [0x26c->0x2a8]",
    0x95d1_4fac_2a5b_5840 => "PS_MirrorReflectionTexturedDeferred [0x23c->0x26c]",
    0xcbfe_ba8f_ce1d_d1ae => "PS_MirrorReflectionTexturedDeferred [0x23c->0x268]",
    // Puddle detection pixel shaders
    0x023e_53b0_8ce0_1357 => "PS_PuddleDetect [0x1dc->0x210]",
    0x5a94_c88f_2ee4_0bc8 => "PS_PuddleDetect [0x208->0x244]",
    0x86c2_1440_5bf2_2736 => "PS_PuddleDetect [0x1f0->0x218, 0xe40->0xe70]",
    0xa7dc_32bf_2185_e215 => "PS_PuddleDetect [0x214->0x248, 0xe24->0xe58]",
    0xbc78_a82b_a238_2a71 => "PS_PuddleDetect [0x1f0->0x218, 0xe40->0xe70]",
    0xd54b_a0ff_001d_abdd => "PS_PuddleDetect [0x210->0x24c]",
    // Textured deferred pixel shaders
    0x0062_6745_1f43_e7de => "PS_TexturedDeferred [0x23c->0x26c]",
    0x103e_e468_bb36_e9f7 => "PS_TexturedDeferred [0x2e8->0x318]",
    0x45fa_7619_1e66_c3ce => "PS_TexturedDeferred [0x23c->0x26c]",
    0x481a_b63a_1473_061d => "PS_TexturedDeferred [0x344->0x374]",
    0x54fa_c5d3_e86f_9aa3 => "PS_TexturedDeferred [0x26c->0x2a8]",
    0x70b1_e733_c912_c8e9 => "PS_TexturedDeferred [0x344->0x374]",
    0x7da1_402a_bc1d_4af4 => "PS_TexturedDeferred [0x23c->0x268]",
    0x9132_1f99_4843_5001 => "PS_TexturedDeferred [0x270->0x29c]",
    0xce86_cdee_a9f1_b2c7 => "PS_TexturedDeferred [0x23c->0x26c]",
    0xf70d_4e2a_8eb3_54a6 => "PS_TexturedDeferred [0x2e8->0x318]",
    // Forward textured-lit pixel shaders
    0x17cb_5f10_75a0_0ef9 => "PS_TexturedLit_8 [0x378->0x3a0, 0x73c->0x768, 0xe34->0xe68]",
    0x5ff5_fd06_11b0_44d1 => "PS_TexturedLit_8 [0x224->0x250]",
    0x70cb_520e_f827_5799 => "PS_TexturedLit_8 [0x254->0x290]",
    0x71f3_18de_cc12_33b0 => "PS_TexturedLit_8 [0x224->0x258]",
    0xbb23_eaac_564f_1d86 => "PS_TexturedLit_8 [0x23c->0x26c]",
    0xc8bf_259e_9873_6faf => "PS_TexturedLit_8 [0x360->0x39c, 0xe44->0xe78]",
    0xd7f8_7775_f42f_ab9f => "PS_TexturedLit_8 [0x250->0x27c]",
    // Reflection-map lit pixel shaders
    0x36fc_fa1f_850b_dcf1 => "PS_TexturedLit_ReflectionMap [0x1b0->0x1d8, 0x264->0x290]",
    0x4336_a359_92d1_fa4b => "PS_TexturedLit_ReflectionMap [0x2b4->0x2e0, 0x3dc->0x40c]",
    0x5889_9977_d59e_95c9 => "PS_TexturedLit_ReflectionMap [0x24c->0x278, 0x358->0x384]",
    0x676c_77fe_81c7_3ce6 => "PS_TexturedLit_ReflectionMap [0x1d8->0x200, 0x2d8->0x304]",
    0x8f08_7112_9b4f_3061 => "PS_TexturedLit_ReflectionMap [0x1d8->0x200, 0x2d8->0x304]",
    0xcbf2_f85a_3c0e_5043 => "PS_TexturedLit_ReflectionMap [0x1d8->0x200, 0x2d8->0x304]",
    0xe2f9_5452_ecae_b5e6 => "PS_TexturedLit_ReflectionMap [0x1e8->0x210, 0x350->0x37c]",
]
